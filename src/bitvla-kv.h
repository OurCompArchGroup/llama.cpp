#pragma once

#include "ggml.h"
#include "ggml-backend.h"
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cfloat>

// Skip holes before reading their content. Keep the original sum_rows
// rounding (FP64 sum, FP32 divide) for ordinary finite rows.
inline void bitvla_occupied_scale(ggml_tensor * dst, int ith, int nth, void *) {
    const auto * x = dst->src[0];
    const auto * live = static_cast<const float *>(dst->src[1]->data);
    const int64_t width = x->ne[0];
    const int64_t rows = x->ne[1] * x->ne[2];
    for (int64_t i = ith; i < ggml_nrows(x); i += nth) {
        const auto * row = static_cast<const float *>(x->data) + i*width;
        const auto * mask = live + (i/rows)*width;
        double sum = 0;
        int64_t count = 0;
        for (int64_t j = 0; j < width; ++j) {
            if (mask[j] != 0) {
                sum += std::fabs(row[j]);
                ++count;
            }
        }
        auto & scale = static_cast<float *>(dst->data)[i];
        if (!count || !std::isfinite(sum)) {
            std::fprintf(stderr, "BitVLA: empty or nonfinite occupied V row\n");
            scale = NAN;
            continue;
        }
        const float mean = sum > FLT_MAX ? float(sum / count) : float(sum) / count;
        scale = mean < 1.e-5f ? 1.e-5f : mean;
    }
}

// The reduction axis is contiguous (ne[0]). Keep the 0921 head_dim
// accumulation order. For cached V, count occupied slots, not the padded
// capacity or the keys visible to any particular query.
inline ggml_tensor * bitvla_kv_sign_quant(
        ggml_context * ctx, ggml_tensor * x, ggml_tensor * & scale, ggml_tensor * occupied = nullptr) {
    GGML_ASSERT(x->type == GGML_TYPE_F32 && ggml_is_contiguous(x));
    const int width = (int) x->ne[0];
    if (occupied) {
        GGML_ASSERT(occupied->ne[0] == width && occupied->ne[3] == x->ne[3]);
        ggml_tensor * inputs[] = { x, occupied };
        scale = ggml_custom_4d(ctx, GGML_TYPE_F32, 1, x->ne[1], x->ne[2], x->ne[3],
                               inputs, 2, bitvla_occupied_scale, GGML_N_TASKS_MAX, nullptr);
    } else {
        auto * mean = ggml_pool_1d(ctx, ggml_abs(ctx, x), GGML_OP_POOL_AVG, width, width, 0);
        scale = ggml_clamp(ctx, mean, 1e-5f, FLT_MAX);
    }
    // step(-x) maps both +0 and -0 to a positive sign.
    auto * sign = ggml_scale_bias(ctx, ggml_step(ctx, ggml_neg(ctx, x)), -2.0f, 1.0f);
    return ggml_mul(ctx, sign, scale);
}

// Input is [D,H,S,B] in ggml order, or [S,H,D,B] for the transposed cache.
// Reduce [S,D,H,B] and return the original logical layout and stride order.
inline ggml_tensor * bitvla_sequence_v(ggml_context * ctx, ggml_tensor * v, bool transposed,
        ggml_tensor * & scale, ggml_tensor * occupied = nullptr) {
    auto * rows = transposed ? ggml_permute(ctx, v, 0, 2, 1, 3) : ggml_permute(ctx, v, 1, 2, 0, 3);
    rows = rows->type == GGML_TYPE_F32 ? ggml_cont(ctx, rows) : ggml_cast(ctx, rows, GGML_TYPE_F32);
    auto * quant = bitvla_kv_sign_quant(ctx, rows, scale, occupied);
    if (transposed) {
        return ggml_permute(ctx, quant, 0, 2, 1, 3);
    }
    return ggml_cont(ctx, ggml_permute(ctx, quant, 2, 0, 1, 3));
}

// Only build a raw-KV node for a scheduler that can explicitly place it on
// XSAI. Generic FA would consume unquantized K and V and change the model.
inline ggml_backend_t bitvla_xsai_backend(ggml_backend_sched_t sched) {
    for (int i = 0; sched && i < ggml_backend_sched_get_n_backends(sched); ++i) {
        auto backend = ggml_backend_sched_get_backend(sched, i);
        if (std::strcmp(ggml_backend_name(backend), "XSAI") == 0) {
            return backend;
        }
    }
    return nullptr;
}

inline ggml_tensor * bitvla_direct_attention(
        ggml_context * ctx, ggml_backend_sched_t sched, ggml_tensor * q, ggml_tensor * k, ggml_tensor * v,
        ggml_tensor * mask, ggml_tensor * occupied, float scale) {
    auto backend = bitvla_xsai_backend(sched);
    if (!backend || k->ne[3] != 1 || v->ne[3] != 1 || q->ne[3] != 1 || k->ne[0] != v->ne[0]) {
        return nullptr;
    }
    auto permute = [ctx](ggml_tensor * t) { return ggml_permute(ctx, t, 0, 2, 1, 3); };
    auto * op = ggml_flash_attn_ext(ctx, permute(q), permute(k), permute(v), mask, scale, 0.f, 0.f);
    ggml_flash_attn_ext_set_mode(op, GGML_FLASH_ATTN_BINARY_RAW);
    ggml_flash_attn_ext_set_prec(op, GGML_PREC_F32);
    op->src[5] = occupied;
    if (!ggml_backend_supports_op(backend, op)) {
        return nullptr;
    }
    ggml_backend_sched_set_tensor_backend(sched, op, backend);
    return op;
}
