#pragma once

#include "ggml.h"

#include <algorithm>
#include <cmath>

// Floating-point controls have no packed GEMM to perform ActQuant.
template<int bits>
static void bitvla_fake_quant(ggml_tensor * dst, const ggml_tensor * x, int ith, int nth, void *) {
    const int64_t k = x->ne[0];
    for (int64_t r = ith; r < ggml_nrows(x); r += nth) {
        const auto * row = static_cast<const float *>(x->data) + r*k;
        auto * out = static_cast<float *>(dst->data) + r*k;
        double norm = 0;
        for (int64_t i = 0; i < k; ++i) {
            const double v = std::fabs(row[i]);
            norm = bits == 4 ? norm + v : std::max(norm, v);
        }
        const float scale = bits == 4 ? float(std::sqrt(7.0) / std::max(norm / k, 1.e-5))
                                      : (1.f / std::max(float(norm), 1.e-5f)) * 127.f;
        const float bound = float(1 << (bits - 1));
        for (int64_t i = 0; i < k; ++i) {
            out[i] = std::clamp(std::nearbyint(row[i] * scale), -bound, bound - 1) / scale;
        }
    }
}

inline ggml_tensor * bitvla_linear(ggml_context * ctx, ggml_tensor * w, ggml_tensor * x, int bits) {
    if (!bits) {
        return ggml_mul_mat(ctx, w, x);
    }
    if (w->type == GGML_TYPE_I1_S || w->type == GGML_TYPE_I2_S) {
        // CPU and XSAI both quantize the raw row once inside the product.
        auto * mm = ggml_mul_mat(ctx, w, x);
        if (bits == 8) {
            ggml_mul_mat_set_a8_reciprocal(mm);
        } else {
            ggml_mul_mat_set_act_bits(mm, bits);
        }
        return mm;
    }
    if (x->type != GGML_TYPE_F32) {
        x = ggml_cast(ctx, x, GGML_TYPE_F32);
    } else if (!ggml_is_contiguous(x)) {
        x = ggml_cont(ctx, x);
    }
    auto * q = ggml_map_custom1(ctx, x, bits == 4 ? bitvla_fake_quant<4> : bitvla_fake_quant<8>,
                                GGML_N_TASKS_MAX, nullptr);
    return ggml_mul_mat(ctx, w, q);
}
