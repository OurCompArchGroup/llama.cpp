namespace xsai::rvv {
inline float fixed_scale(const float *src, size_t width, float epsilon) noexcept {
  constexpr size_t lanes = 32;
  if (width != 128 || __riscv_vsetvlmax_e32m8() != lanes) {
    return detail::rope_scale(src, width, epsilon);
  }
  const auto first = __riscv_vle32_v_f32m8(src, lanes);
  auto squares = __riscv_vfmul_vv_f32m8(first, first, lanes);
  for (size_t offset = lanes; offset < 128; offset += lanes) {
    const auto values = __riscv_vle32_v_f32m8(src + offset, lanes);
    squares = __riscv_vfmacc_vv_f32m8(squares, values, values, lanes);
  }
  const auto seed = __riscv_vfmv_v_f_f32m1(0.f, 1);
  const auto sum = __riscv_vfredusum_vs_f32m8_f32m1(squares, seed, lanes);
  const float mean = __riscv_vfmv_f_s_f32m1_f32(sum) / 128.f;
  return 1.f / __builtin_sqrtf(mean + epsilon);
}
inline void fixed_normalize(const float *src,
                                const float *gamma,
                                float epsilon,
                                const float *cosine,
                                const float *sine,
                                uint16_t *dst,
                                size_t heads,
                                size_t half) noexcept {
  if (!half) {
    return;
  }
  const size_t width = 2 * half;
  constexpr size_t group = 8;
  for (size_t first = 0; first < heads;) {
    const size_t count = heads - first < group ? heads - first : group;
    float scales[group];
    if (width == 128 && count == group && __riscv_vsetvlmax_e32m8() == 32) {
      constexpr size_t lanes = 32;
#pragma clang loop unroll(disable) vectorize(disable) interleave(disable)
      for (size_t head = 0; head < group; ++head) {
        const auto *values = src + (first + head) * 128;
        const auto initial = __riscv_vle32_v_f32m8(values, lanes);
        auto squares = __riscv_vfmul_vv_f32m8(initial, initial, lanes);
        for (size_t offset = lanes; offset < 128; offset += lanes) {
          const auto part = __riscv_vle32_v_f32m8(values + offset, lanes);
          squares = __riscv_vfmacc_vv_f32m8(squares, part, part, lanes);
        }
        const auto seed = __riscv_vfmv_v_f_f32m1(0.f, 1);
        const auto sum = __riscv_vfredusum_vs_f32m8_f32m1(squares, seed, lanes);
        scales[head] = __riscv_vfmv_f_s_f32m1_f32(sum);
      }
#pragma clang loop unroll(disable) vectorize(disable) interleave(disable)
      for (size_t head = 0; head < group; ++head) {
        const float mean = scales[head] / 128.f;
        scales[head] = 1.f / __builtin_sqrtf(mean + epsilon);
      }
    } else {
      for (size_t head = 0; head < count; ++head) {
        scales[head] = fixed_scale(src + (first + head) * width, width, epsilon);
      }
    }

    for (size_t offset = 0; offset < half;) {
      const auto lanes = __riscv_vsetvl_e32m4(half - offset);
      const auto left_weight = __riscv_vle32_v_f32m4(gamma + offset, lanes);
      const auto right_weight = __riscv_vle32_v_f32m4(gamma + half + offset, lanes);
      const auto cosines = __riscv_vle32_v_f32m4(cosine + offset, lanes);
      const auto sines = __riscv_vle32_v_f32m4(sine + offset, lanes);
      if (count == group && width == 128 && lanes == 16) {
        auto current = __riscv_vle32_v_f32m4(src + first * width + offset + half, lanes);
        const auto rotate = [&](size_t head, vfloat32m4_t right) {
          const auto index = (first + head) * width + offset;
          const auto left = __riscv_vle32_v_f32m4(src + index, lanes);
          const float scale = scales[head];
          detail::rotate_store(
              __riscv_vfmul_vv_f32m4(
                  __riscv_vfmul_vf_f32m4(left, scale, lanes), left_weight, lanes),
              __riscv_vfmul_vv_f32m4(
                  __riscv_vfmul_vf_f32m4(right, scale, lanes), right_weight, lanes),
              cosines, sines, dst + index, half, lanes);
        };
#pragma clang loop unroll(disable)
        for (size_t head = 0; head + 1 < group; ++head) {
          const auto next = __riscv_vle32_v_f32m4(src + (first + head + 1) * width + offset + half, lanes);
          rotate(head, current);
          current = next;
        }
        rotate(group - 1, current);
        offset += lanes;
        continue;
      }
      for (size_t head = 0; head < count; ++head) {
        const auto index = (first + head) * width + offset;
        const auto left = __riscv_vle32_v_f32m4(src + index, lanes);
        const auto right = __riscv_vle32_v_f32m4(src + index + half, lanes);
        const float scale = scales[head];
        detail::rotate_store(
            __riscv_vfmul_vv_f32m4(
                __riscv_vfmul_vf_f32m4(left, scale, lanes), left_weight, lanes),
            __riscv_vfmul_vv_f32m4(
                __riscv_vfmul_vf_f32m4(right, scale, lanes), right_weight, lanes),
            cosines,
            sines,
            dst + index,
            half,
            lanes);
      }
      offset += lanes;
    }
    first += count;
  }
}
}
