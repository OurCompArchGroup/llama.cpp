#include <riscv_vector.h>

namespace xsai::kernel::attention {

inline void store_final(float *output, const float *product, bool first,
                        float alpha, float scale) noexcept {
  constexpr size_t lanes = 32;
  if (__riscv_vsetvlmax_e32m8() != lanes) {
    rvv::write_attention_row(output, product, 128, first, alpha, scale);
    return;
  }
  for (size_t offset = 0; offset < 128; offset += lanes) {
    auto result = __riscv_vle32_v_f32m8(product + offset, lanes);
    if (!first) {
      const auto previous = __riscv_vle32_v_f32m8(output + offset, lanes);
      result = __riscv_vfmacc_vf_f32m8(result, alpha, previous, lanes);
    }
    if (scale != 1.0f) {
      result = __riscv_vfmul_vf_f32m8(result, scale, lanes);
    }
    __riscv_vse32_v_f32m8(output + offset, result, lanes);
  }
}

}
