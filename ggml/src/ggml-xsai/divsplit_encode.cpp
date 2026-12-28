#include "helpers.hpp"
#include <xsai/ame/isa.hpp>

namespace xsai::kernel::rvv {

extern "C" void peak_row(const float *gate, const float *up, float *scratch,
                         int8_t *codes, float *scale) noexcept {
  constexpr size_t depth = 3072;
  static_assert(depth % 64 == 0);
  const auto lanes = __riscv_vsetvlmax_e32m8();
  if (lanes != 32 || __builtin_flt_rounds() != 1) {
    swiglu_fast_fp32(gate, up, scratch, depth);
    quantize_f32_i8(scratch, codes, scale, depth, depth);
    return;
  }
  const auto activate = [lanes](const float *input) {
    const auto value = __riscv_vle32_v_f32m8(input, lanes);
    const auto limited = __riscv_vfmin_vf_f32m8(value, 88.0f, lanes);
    const auto clamped = __riscv_vfmax_vf_f32m8(limited, -87.0f, lanes);
    const auto scaled = __riscv_vfmul_vf_f32m8(clamped, -0x1.715476p0f, lanes);
    const auto exponent = xsai::ame::isa::vfexp2(scaled, lanes);
    return __riscv_vfdiv_vv_f32m8(value, __riscv_vfadd_vf_f32m8(exponent, 1.0f, lanes), lanes);
  };
  const auto store = [&](size_t offset, vfloat32m8_t value) {
    const auto factor = __riscv_vle32_v_f32m8(up + offset, lanes);
    const auto product = __riscv_vfmul_vv_f32m8(value, factor, lanes);
    __riscv_vse32_v_f32m8(scratch + offset, product, lanes);
    return __riscv_vsll_vx_u32m8(__riscv_vreinterpret_v_f32m8_u32m8(product), 1, lanes);
  };
  auto peaks = __riscv_vmv_v_x_u32m8(0, lanes);
  #pragma clang loop unroll(disable)
  for (size_t offset = 0; offset != depth; offset += 2 * lanes) {
    const auto first = activate(gate + offset);
    peaks = __riscv_vmaxu_vv_u32m8(peaks, store(offset, first), lanes);
    const auto second = activate(gate + offset + lanes);
    peaks = __riscv_vmaxu_vv_u32m8(peaks, store(offset + lanes, second), lanes);
  }
  const auto zero = __riscv_vmv_v_x_u32m1(0, 1);
  const auto maximum = __riscv_vredmaxu_vs_u32m8_u32m1(peaks, zero, lanes);
  const auto bits = __riscv_vmv_x_s_u32m1_u32(maximum) >> 1;
  if (bits >= 0x7f800000u) {
    quantize_f32_i8(scratch, codes, scale, depth, depth);
    return;
  }
  *scale = __builtin_bit_cast(float, bits) / 127.0f;
  const float inverse = *scale != 0 ? 1.0f / *scale : 0.0f;
  encode_batches<true>(scratch, codes, inverse, depth, lanes);
}

}
