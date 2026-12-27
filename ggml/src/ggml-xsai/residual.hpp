#pragma once
#include <riscv_vector.h>

namespace ggml::xsai_backend {
inline bool residual_squares(const float *left, const float *right, float *output, float *sums) {
    constexpr size_t lanes = 32;
    constexpr size_t width = 1024;
    if (__riscv_vsetvlmax_e32m8() != lanes || __builtin_flt_rounds() != 1) {
        return false;
    }
    for (size_t row = 0; row < 256; ++row) {
        const auto add = [&](size_t offset) {
            const auto first = __riscv_vle32_v_f32m8(left + offset, lanes);
            const auto second = __riscv_vle32_v_f32m8(right + offset, lanes);
            const auto result = __riscv_vfadd_vv_f32m8(first, second, lanes);
            __riscv_vse32_v_f32m8(output + offset, result, lanes);
            return result;
        };
        const auto first = add(0);
        auto squares = __riscv_vfmul_vv_f32m8(first, first, lanes);
#pragma clang loop unroll(disable)
        for (size_t offset = lanes; offset != width; offset += lanes) {
            const auto values = add(offset);
            squares = __riscv_vfmacc_vv_f32m8(squares, values, values, lanes);
        }
        const auto zero = __riscv_vfmv_v_f_f32m1(0.f, 1);
        const auto sum = __riscv_vfredusum_vs_f32m8_f32m1(squares, zero, lanes);
        sums[row] = __riscv_vfmv_f_s_f32m1_f32(sum);
        left += width;
        right += width;
        output += width;
    }
    return true;
}
}
