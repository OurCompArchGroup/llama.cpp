#pragma once

#include <xsai/gemm.hpp>

namespace ggml::xsai_backend {

// CUTE aligns each BF16 product to the running FP32 accumulator exponent.
// Limit the number of consecutive reductions before combining partial sums.
inline bool patch_split_gemm(float * input, uint16_t * weight, float * output,
                             float * partial, double * sum) {
    constexpr int64_t m = 256, n = 1152, k = 608, split = 192;
    xsai::GemmOptions options;
    options.backend = xsai::Backend::ame;
    options.atom = {128, 128, 32};
    options.context.threads = 1;
    const xsai::TensorView c(partial, {m, n}, xsai::DType::fp32());
    for (int64_t offset = 0; offset < k; offset += split) {
        const int64_t width = k - offset < split ? k - offset : split;
        const xsai::TensorView a(input + offset, {m, width}, xsai::DType::fp32(), xsai::Layout::row_major(k));
        const xsai::TensorView b(weight + offset, {width, n}, xsai::DType::bf16(), xsai::Layout::column_major(k));
        xsai::Gemm gemm(a, b, c, options);
        if (!gemm || gemm.run(a, b, c) != xsai::Status::success) {
            return false;
        }
        for (int64_t i = 0; i < m * n; ++i) {
            sum[i] = offset ? sum[i] + partial[i] : partial[i];
        }
    }
    for (int64_t i = 0; i < m * n; ++i) {
        output[i] = float(sum[i]);
    }
    return true;
}

}
