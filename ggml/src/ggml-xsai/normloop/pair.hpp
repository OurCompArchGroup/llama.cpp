namespace ggml::xsai_backend {

static void normalize_pair(const float *input, const float *weight, float *output, float epsilon) {
    constexpr size_t width = 1024;
    constexpr size_t lanes = 32;
    const auto first = __riscv_vle32_v_f32m8(input, lanes);
    const auto second = __riscv_vle32_v_f32m8(input + width, lanes);
    auto top = __riscv_vfmul_vv_f32m8(first, first, lanes);
    auto bottom = __riscv_vfmul_vv_f32m8(second, second, lanes);
#pragma clang loop unroll(disable)
    for (size_t offset = lanes; offset < width; offset += lanes) {
        const auto left = __riscv_vle32_v_f32m8(input + offset, lanes);
        const auto right = __riscv_vle32_v_f32m8(input + width + offset, lanes);
        top = __riscv_vfmacc_vv_f32m8(top, left, left, lanes);
        bottom = __riscv_vfmacc_vv_f32m8(bottom, right, right, lanes);
    }
    const auto reduce = [](vfloat32m8_t squares) {
        const auto zero = __riscv_vfmv_v_f_f32m1(0.f, 1);
        const auto sum = __riscv_vfredusum_vs_f32m8_f32m1(squares, zero, lanes);
        return __riscv_vfmv_f_s_f32m1_f32(sum);
    };
    const float top_sum = reduce(top);
    volatile const float bottom_sum = reduce(bottom);
    const float upper = 1.f / __builtin_sqrtf(top_sum / 1024.f + epsilon);
    const float lower = 1.f / __builtin_sqrtf(bottom_sum / 1024.f + epsilon);
#pragma clang loop unroll(disable)
    for (size_t offset = 0; offset < width; offset += lanes) {
        const auto gamma = __riscv_vle32_v_f32m8(weight + offset, lanes);
        const auto left = __riscv_vle32_v_f32m8(input + offset, lanes);
        const auto right = __riscv_vle32_v_f32m8(input + width + offset, lanes);
        const auto scaled_left = __riscv_vfmul_vf_f32m8(left, upper, lanes);
        const auto scaled_right = __riscv_vfmul_vf_f32m8(right, lower, lanes);
        __riscv_vse32_v_f32m8(output + offset, __riscv_vfmul_vv_f32m8(scaled_left, gamma, lanes), lanes);
        __riscv_vse32_v_f32m8(output + width + offset, __riscv_vfmul_vv_f32m8(scaled_right, gamma, lanes), lanes);
    }
}

}
