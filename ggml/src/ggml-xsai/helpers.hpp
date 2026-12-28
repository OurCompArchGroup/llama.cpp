#include "kernel.hpp"
#include "reduction.hpp"

namespace xsai::kernel::rvv {
namespace {

constexpr float below_half = 0x1.fffffep-2f;

#if defined(__GNUC__) && !defined(__clang__)
[[gnu::noipa]] vint16m4_t narrow_rmm(vfloat32m8_t scaled, size_t vl) {
  return __riscv_vfncvt_x_f_w_i16m4_rm(scaled, __RISCV_FRM_RMM, vl);
}
#else
inline vint16m4_t narrow_rmm(vfloat32m8_t scaled, size_t vl) {
  return __riscv_vfncvt_x_f_w_i16m4_rm(scaled, __RISCV_FRM_RMM, vl);
}
#endif

inline float group_scale(vfloat32m8_t values, size_t vl) {
  const auto peaks = __riscv_vfabs_v_f32m8(values, vl);
  const auto seed = __riscv_vfmv_v_f_f32m1(0.0f, 1);
  const auto maximum = __riscv_vfredmax_vs_f32m8_f32m1(peaks, seed, vl);
  return __riscv_vfmv_f_s_f32m1_f32(maximum) / 127.0f;
}

inline void encode(vfloat32m8_t values,
                   float inverse,
                   int8_t *output,
                   size_t vl,
                   bool nearest_even,
                   vfloat32m8_t magnitude) {
  const auto scaled = __riscv_vfmul_vf_f32m8(values, inverse, vl);
  vint16m4_t narrow;
  if (nearest_even) {
    const auto bias = __riscv_vfsgnj_vv_f32m8(magnitude, scaled, vl);
    const auto rounded = __riscv_vfadd_vv_f32m8(scaled, bias, vl);
    narrow = __riscv_vfncvt_rtz_x_f_w_i16m4(rounded, vl);
  } else {
    narrow = narrow_rmm(scaled, vl);
  }
  __riscv_vse8_v_i8m2(output, __riscv_vncvt_x_x_w_i8m2(narrow, vl), vl);
}

template <bool LateBias = false>
inline void encode_pair(const float *input,
                        int8_t *codes,
                        float *left,
                        float *right,
                        vfloat32m8_t magnitude) {
  const auto first = __riscv_vle32_v_f32m8(input, group_size);
  const float first_scale = group_scale(first, group_size);
  *left = first_scale;
  const auto second = __riscv_vle32_v_f32m8(input + group_size, group_size);
  const float second_scale = group_scale(second, group_size);
  *right = second_scale;
  const float first_inverse = first_scale != 0.0f ? 1.0f / first_scale : 0.0f;
  const float second_inverse = second_scale != 0.0f ? 1.0f / second_scale : 0.0f;
  if constexpr (LateBias) {
    float bias = below_half;
    asm("" : "+f"(bias) : "f"(second_scale));
    magnitude = __riscv_vfmv_v_f_f32m8(bias, group_size);
  }
  encode(first, first_inverse, codes, group_size, true, magnitude);
  encode(second, second_inverse, codes + group_size, group_size, true, magnitude);
}

template <bool Four>
inline size_t encode_batches(
    const float *src, int8_t *dst, float inverse, size_t count, size_t lanes) {
  const auto step = lanes * sizeof(float);
  const auto batch = (Four ? 4 : 3) * lanes;
  size_t remaining = count;
  unsigned previous;
  vfloat32m8_t left, middle, right, last;
  asm volatile("fsrmi %[previous], 4\n\t"
               "1:\n\t"
               "vsetvli zero, %[lanes], e32, m8, ta, ma\n\t"
               "vle32.v %[left], (%[src])\n\t"
               "add %[src], %[src], %[step]\n\t"
               "vle32.v %[middle], (%[src])\n\t"
               "add %[src], %[src], %[step]\n\t"
               "vle32.v %[right], (%[src])\n\t"
               "add %[src], %[src], %[step]\n\t"
               ".if %[four]\n\t"
               "vle32.v %[last], (%[src])\n\t"
               "add %[src], %[src], %[step]\n\t"
               ".endif\n\t"
               "vfmul.vf %[left], %[left], %[inverse]\n\t"
               "vfmul.vf %[middle], %[middle], %[inverse]\n\t"
               "vfmul.vf %[right], %[right], %[inverse]\n\t"
               ".if %[four]\n\t"
               "vfmul.vf %[last], %[last], %[inverse]\n\t"
               ".endif\n\t"
               "vsetvli zero, zero, e16, m4, ta, ma\n\t"
               "vfncvt.x.f.w %[left], %[left]\n\t"
               "vfncvt.x.f.w %[middle], %[middle]\n\t"
               "vfncvt.x.f.w %[right], %[right]\n\t"
               ".if %[four]\n\t"
               "vfncvt.x.f.w %[last], %[last]\n\t"
               ".endif\n\t"
               "vsetvli zero, zero, e8, m2, ta, ma\n\t"
               "vnsrl.wi %[left], %[left], 0\n\t"
               "vnsrl.wi %[middle], %[middle], 0\n\t"
               "vnsrl.wi %[right], %[right], 0\n\t"
               ".if %[four]\n\t"
               "vnsrl.wi %[last], %[last], 0\n\t"
               ".endif\n\t"
               "vse8.v %[left], (%[dst])\n\t"
               "add %[dst], %[dst], %[lanes]\n\t"
               "vse8.v %[middle], (%[dst])\n\t"
               "add %[dst], %[dst], %[lanes]\n\t"
               "vse8.v %[right], (%[dst])\n\t"
               "add %[dst], %[dst], %[lanes]\n\t"
               ".if %[four]\n\t"
               "vse8.v %[last], (%[dst])\n\t"
               "add %[dst], %[dst], %[lanes]\n\t"
               ".endif\n\t"
               "sub %[remaining], %[remaining], %[batch]\n\t"
               "bgeu %[remaining], %[batch], 1b\n\t"
               "fsrm %[previous]"
               : [src] "+&r"(src),
                 [dst] "+&r"(dst),
                 [remaining] "+&r"(remaining),
                 [previous] "=&r"(previous),
                 [left] "=&vr"(left),
                 [middle] "=&vr"(middle),
                 [right] "=&vr"(right),
                 [last] "=&vr"(last)
               : [lanes] "r"(lanes),
                 [step] "r"(step),
                 [batch] "r"(batch),
                 [inverse] "f"(inverse),
                 [four] "i"(Four)
               : "memory");
  return count - remaining;
}

}

}
