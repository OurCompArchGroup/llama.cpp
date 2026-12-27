namespace xsai::kernel::rvv {
void rms_norm_fp32(const float *, const float *, float *, int64_t, float) noexcept;
}

namespace ggml::xsai_backend {

static bool batch_eligible(ggml_tensor *norm, ggml_tensor *mul) {
    auto *input = norm->src[0];
    auto *gamma = mul->src[1];
    if (!compact(input, GGML_TYPE_F32) || !compact(gamma, GGML_TYPE_F32) ||
        !compact(mul, GGML_TYPE_F32) || !input->data || !gamma->data || !mul->data ||
        input->ne[0] != 1024 || ggml_nrows(input) != 256 || !ggml_are_same_shape(input, mul) ||
        ggml_nelements(gamma) != 1024) {
        return false;
    }
    const auto epsilon = ggml_get_op_params_f32(norm, 0);
    const auto separate = [mul](const ggml_tensor *tensor) {
        const auto from = reinterpret_cast<uintptr_t>(tensor->data);
        const auto to = reinterpret_cast<uintptr_t>(mul->data);
        return from < to ? to - from >= ggml_nbytes(tensor) : from - to >= ggml_nbytes(mul);
    };
    return epsilon >= 0 && std::isfinite(epsilon) && separate(gamma) &&
           (input->data == mul->data || separate(input));
}

static bool batch_rms(ggml_tensor *norm, ggml_tensor *mul) {
    const auto *src = static_cast<const float *>(norm->src[0]->data);
    auto *dst = static_cast<float *>(mul->data);
    auto *weight = static_cast<float *>(mul->src[1]->data);
    const auto epsilon = ggml_get_op_params_f32(norm, 0);
    const bool paired = __riscv_vsetvlmax_e32m8() == 32;
    for (int offset = 0; offset < 256 * 1024; offset += 2048) {
#ifdef CHECK_COMPACT
        alignas(64) float reference[2048];
        for (int row = 0; row < 2048; row += 1024) {
            if (xsai::rms_norm({const_cast<float *>(src) + offset + row, {1024}}, {weight, {1024}},
                               {reference + row, {1024}}, epsilon) != Status::success) {
                return false;
            }
        }
#endif
        if (paired) {
            normalize_pair(src + offset, weight, dst + offset, epsilon);
        } else {
            for (int row = 0; row < 2048; row += 1024) {
                xsai::kernel::rvv::rms_norm_fp32(src + offset + row, weight, dst + offset + row, 1024, epsilon);
            }
        }
#ifdef CHECK_COMPACT
        for (int lane = 0; lane < 2048; ++lane) {
            if (__builtin_bit_cast(uint32_t, reference[lane]) !=
                __builtin_bit_cast(uint32_t, dst[offset + lane])) {
                return false;
            }
        }
#endif
    }
#ifdef CHECK_COMPACT
    printf_("RMS_BITS rows=256 width=1024 inplace=%u errors=0\n", unsigned(src == dst));
#endif
    return true;
}

}
