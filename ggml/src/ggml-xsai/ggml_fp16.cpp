#include <riscv_vector.h>
#include <stdint.h>

extern "C" void __real_ggml_fp32_to_fp16_row(const float *, uint16_t *, int64_t);

extern "C" void
__wrap_ggml_fp32_to_fp16_row(const float *src, uint16_t *dst, int64_t count) {
  unsigned rounding;
  asm volatile("frrm %0" : "=r"(rounding));
  if (rounding != __RISCV_FRM_RNE) {
    return __real_ggml_fp32_to_fp16_row(src, dst, count);
  }
  while (count > 0) {
    const auto lanes = __riscv_vsetvl_e32m8(size_t(count));
    const auto values = __riscv_vle32_v_f32m8(src, lanes);
    const auto bits = __riscv_vreinterpret_v_f32m8_u32m8(values);
    const auto magnitude = __riscv_vsll_vx_u32m8(bits, 1, lanes);
    const auto nan = __riscv_vmsgtu_vx_u32m8_b4(magnitude, 0xff000000u, lanes);
    if (__riscv_vfirst_m_b4(nan, lanes) >= 0) {
      return __real_ggml_fp32_to_fp16_row(src, dst, count);
    }
    const auto half = __riscv_vfncvt_f_f_w_f16m4(values, lanes);
    __riscv_vse16_v_u16m4(dst, __riscv_vreinterpret_v_f16m4_u16m4(half), lanes);
    src += lanes;
    dst += lanes;
    count -= int64_t(lanes);
  }
}
