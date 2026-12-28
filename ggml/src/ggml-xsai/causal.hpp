#include <riscv_vector.h>

extern "C" const unsigned char causal_mode;

namespace xsai::kernel::attention {
namespace {
bool causal_mask(const uint16_t *mask, int64_t stride) {
  constexpr size_t width = 128;
  const auto lanes = __riscv_vsetvlmax_e16m8();
  const auto ids = __riscv_vid_v_u16m8(lanes);
  auto mismatch = __riscv_vmv_v_x_u16m8(0, lanes);
  for (size_t offset = 0; offset < width; offset += lanes) {
    auto expected = __riscv_vmv_v_x_u16m8(0xfc00, lanes);
    for (size_t row = 0; row < width; ++row) {
      if (row >= offset && row < offset + lanes) {
        const auto covered = __riscv_vmsleu_vx_u16m8_b2(ids, row - offset, lanes);
        expected = __riscv_vmerge_vxm_u16m8(expected, 0, covered, lanes);
      }
      const auto bits = __riscv_vle16_v_u16m8(mask + row * stride + offset, lanes);
      const auto diff = __riscv_vxor_vv_u16m8(bits, expected, lanes);
      mismatch = __riscv_vor_vv_u16m8(mismatch, diff, lanes);
    }
  }
  const auto seed = __riscv_vmv_v_x_u16m1(0, 1);
  return !__riscv_vmv_x_s_u16m1_u16(__riscv_vredor_vs_u16m8_u16m1(mismatch, seed, lanes));
}

void copy_product(float *destination, const float *source) {
  for (size_t offset = 0; offset < 128;) {
    const auto lanes = __riscv_vsetvl_e32m8(128 - offset);
    const auto value = __riscv_vle32_v_f32m8(source + offset, lanes);
    __riscv_vse32_v_f32m8(destination + offset, value, lanes);
    offset += lanes;
  }
}

template <size_t Groups, bool First, class State>
void diagonal_rows(const float *scores, State &panel, float scale) {
  constexpr size_t lanes = 32;
  constexpr size_t end = Groups * lanes;
  for (size_t index = end - lanes; index < end; ++index) {
    const auto *row = scores + index * 128;
    auto *output = panel.probability + index * 128;
    const auto load = [&](size_t offset) {
      const auto input = __riscv_vle32_v_f32m8(row + offset, lanes);
      return __riscv_vfmul_vf_f32m8(input, scale, lanes);
    };
    const auto ids = __riscv_vid_v_u32m8(lanes);
    const auto hidden = __riscv_vmsgtu_vx_u32m8_b4(ids, index % lanes, lanes);
    const auto last = __riscv_vfmerge_vfm_f32m8(load(end - lanes), neg_infinity(), hidden, lanes);
    auto peak = __riscv_vfmax_vf_f32m8(last, neg_infinity(), lanes);
    for (size_t column = 0; column < end - lanes; column += lanes) {
      peak = __riscv_vfmax_vv_f32m8(peak, load(column), lanes);
    }
    const auto seed = __riscv_vfmv_v_f_f32m1(neg_infinity(), 1);
    const auto reduced = __riscv_vfredmax_vs_f32m8_f32m1(peak, seed, lanes);
    const float maximum = __riscv_vfmv_f_s_f32m1_f32(reduced);
    if (is_neg_infinity(maximum)) {
      const auto zeros = __riscv_vmv_v_x_u16m4(0, lanes);
      for (size_t column = 0; column < 128; column += lanes) {
        __riscv_vse16_v_u16m4(output + column, zeros, lanes);
      }
      panel.alpha[index] = First ? 0.0f : 1.0f;
      continue;
    }
    const float previous = panel.maximum[index];
    const float current = First || maximum > previous ? maximum : previous;
    const float delta = First ? 0.0f : previous - current;
    const auto transform = [&](size_t offset) {
      const auto value = offset == end - lanes ? last : load(offset);
      const auto shifted = __riscv_vfsub_vf_f32m8(value, current, lanes);
      const auto scaled = __riscv_vfmul_vf_f32m8(shifted, 0x1.715476p0f, lanes);
      const auto terms = xsai::ame::isa::vfexp2(scaled, lanes);
      const auto bits = __riscv_vreinterpret_v_f32m8_u32m8(terms);
      const auto rounded = __riscv_vssrl_vx_u32m8(bits, 16, __RISCV_VXRM_RNE, lanes);
      __riscv_vse16_v_u16m4(output + offset, __riscv_vnsrl_wx_u16m4(rounded, 0, lanes), lanes);
      return terms;
    };
    auto sum = transform(0);
    for (size_t column = lanes; column < end; column += lanes) {
      sum = __riscv_vfadd_vv_f32m8(sum, transform(column), lanes);
    }
    const auto zero = __riscv_vfmv_v_f_f32m1(0.0f, 1);
    const auto total = __riscv_vfredusum_vs_f32m8_f32m1(sum, zero, lanes);
    panel.maximum[index] = current;
    const float terms_sum = __riscv_vfmv_f_s_f32m1_f32(total);
    if constexpr (First) {
      panel.sum[index] = 0.0f * panel.sum[index] + terms_sum;
    } else {
      panel.sum[index] = terms_sum;
    }
    panel.alpha[index] = delta;
    if constexpr (end < 128) {
      const auto zeros = __riscv_vmv_v_x_u16m8(0, 64);
      for (size_t column = end; column < 128; column += 64) {
        __riscv_vse16_v_u16m8(output + column, zeros, 128 - column < 64 ? 128 - column : 64);
      }
    }
  }
}

template <bool First, class State>
void diagonal(const float *scores, State &panel, float scale, const State &prior) {
  diagonal_rows<1, First>(scores, panel, scale);
  diagonal_rows<2, First>(scores, panel, scale);
  diagonal_rows<3, First>(scores, panel, scale);
  diagonal_rows<4, First>(scores, panel, scale);
  if constexpr (!First) {
    for (size_t index = 0; index < 128; ++index) {
      const float delta = panel.alpha[index];
      if (delta == 1.0f) {
        continue;
      }
      const float alpha = expf(delta);
      panel.sum[index] = alpha * prior.sum[index] + panel.sum[index];
      panel.alpha[index] = alpha;
    }
  }
}
}
}
