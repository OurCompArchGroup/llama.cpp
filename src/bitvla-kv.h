#pragma once

#include "ggml.h"
#include "ggml-backend.h"
#include <cstring>
#include <cfloat>

// The reduction axis is contiguous (ne[0]). Keep the 0921 head_dim
// accumulation order. For cached V, count occupied slots, not the padded
// capacity or the keys visible to any particular query.
inline ggml_tensor * bitvla_kv_sign_quant(
        ggml_context * ctx, ggml_tensor * x, ggml_tensor * & scale, ggml_tensor * occupied = nullptr) {
    GGML_ASSERT(x->type == GGML_TYPE_F32 && ggml_is_contiguous(x));
    const int width = (int) x->ne[0];
    ggml_tensor * ax = ggml_abs(ctx, x);
    ggml_tensor * mean;
    if (occupied) {
        GGML_ASSERT(occupied->ne[0] == width && occupied->ne[3] == x->ne[3]);
        mean = ggml_div(ctx, ggml_sum_rows(ctx, ggml_mul(ctx, ax, occupied)), ggml_sum_rows(ctx, occupied));
    } else {
        mean = ggml_pool_1d(ctx, ax, GGML_OP_POOL_AVG, width, width, 0);
    }
    scale = ggml_clamp(ctx, mean, 1e-5f, FLT_MAX);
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
