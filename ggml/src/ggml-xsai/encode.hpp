namespace xsai::kernel::rvv {

extern "C" void encode_normalized(const float *values, int8_t *codes, float *scale, uint32_t peak) {
  if (peak >= 0x7f800000u) {
    quantize_f32_i8(values, codes, scale, 1024, 1024);
    return;
  }
  *scale = __builtin_bit_cast(float, peak) / 127.f;
  const float inverse = *scale != 0.f ? 1.f / *scale : 0.f;
  encode_batches<true>(values, codes, inverse, 1024, 32);
}

}
