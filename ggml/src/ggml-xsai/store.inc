    constexpr size_t chunk = lanes / 2;
    const auto store = [](const float *src, float factor, vfloat32m4_t gamma, float *dst, vuint32m4_t peak) {
        const auto input_row = __riscv_vle32_v_f32m4(src, chunk);
        const auto scaled = __riscv_vfmul_vf_f32m4(input_row, factor, chunk);
        const auto result = __riscv_vfmul_vv_f32m4(scaled, gamma, chunk);
        __riscv_vse32_v_f32m4(dst, result, chunk);
        const auto bits = __riscv_vreinterpret_v_f32m4_u32m4(result);
        return __riscv_vmaxu_vv_u32m4(peak, __riscv_vsll_vx_u32m4(bits, 1, chunk), chunk);
    };
    auto left_peak = __riscv_vmv_v_x_u32m4(0, chunk);
    auto right_peak = left_peak;
#pragma clang loop unroll(disable)
    for (size_t offset = 0; offset < width; offset += chunk) {
        const auto gamma = __riscv_vle32_v_f32m4(weight + offset, chunk);
        left_peak = store(input + offset, upper, gamma, output + offset, left_peak);
        right_peak = store(input + width + offset, lower, gamma, output + width + offset, right_peak);
    }
    const auto maximum = [](vuint32m4_t peaks) {
        const auto zero = __riscv_vmv_v_x_u32m1(0, 1);
        const auto result = __riscv_vredmaxu_vs_u32m4_u32m1(peaks, zero, chunk);
        return __riscv_vmv_x_s_u32m1_u32(result) >> 1;
    };
    const auto left_bits = maximum(left_peak);
    const auto right_bits = maximum(right_peak);
    encode_normalized(output, codes, scales, left_bits);
    encode_normalized(output + width, codes + width, scales + 1, right_bits);
}
