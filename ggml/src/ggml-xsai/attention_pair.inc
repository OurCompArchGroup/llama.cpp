template <class Work>
bool issue_pair(const Data &data, const Tile &current, const Tile &ahead,
                const uint16_t *probability, float *destination, Work normalize) {
  using namespace xsai::ame;
  Timeline<0> stores;
  stores.reset();
  configure_bf16_f32();
  configure(acc1, fp32);
  set_tile_m(width);
  set_tile_k(32);
  set_tile_n(width);
  zero(acc0);
  zero(acc1);
  mfence();
#pragma clang loop unroll(disable)
  for (int offset = 0; offset < width; offset += 32) {
    load_a<tr0>(probability + offset, width * sizeof(uint16_t));
    load_b<tr1, Order::row_major>(current.value + offset * data.value_token_stride,
                                 data.value_token_stride * sizeof(uint16_t));
    mma<acc0, tr0, tr1>();
    load_a<tr2>(ahead.query + offset, data.query_token_stride * sizeof(uint16_t));
    load_b<tr3, Order::column_major>(ahead.key + offset, data.key_token_stride * sizeof(uint16_t));
    mma<acc1, tr2, tr3>();
  }
  store<acc0>(current.output, data.output_token_stride * sizeof(float));
  store<acc1>(destination, width * sizeof(float));
  auto ready = stores.release();
  const bool packed = normalize();
  ready.wait();
  return packed;
}
