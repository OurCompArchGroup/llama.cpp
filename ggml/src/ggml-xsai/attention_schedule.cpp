#include "ame/gemm/tile.hpp"
#include "attention/schedule.hpp"

#include "causal.hpp"
#include "pvfixed_store.hpp"
extern "C" const unsigned char flash_mode;

namespace xsai::kernel::attention {
namespace {
constexpr int width = 128;
constexpr int area = width * width;

struct alignas(64) Panel {
  uint16_t probability[area];
  float maximum[width], sum[width], alpha[width];
};

struct alignas(64) Scratch {
  float score[area], product[area];
  Panel panels[2];
};
static_assert(sizeof(Scratch) == 199680);

struct Tile {
  const uint16_t *query, *key, *value, *mask;
  float *output;
  bool first, last;
};

using Data = FloatingData<uint16_t>;

Tile tile_at(const Data &data, int64_t index, bool visible) {
  const auto head = index / 3;
  const auto kv = head / (data.heads_q / data.heads_kv);
  const auto row = index % 3 == 0 ? 0 : width;
  const auto column = index % 3 == 2 ? width : 0;
  const auto *mask = data.mask + row * data.mask_token_stride + column;
  return {data.query + head * data.query_head_stride + row * data.query_token_stride,
          data.key + kv * data.key_head_stride + column * data.key_token_stride,
          data.value + kv * data.value_head_stride + column * data.value_token_stride,
          visible && row && !column ? nullptr : mask,
          data.output + head * data.output_head_stride + row * data.output_token_stride,
          column == 0, row == column};
}

#include "attention_pair.inc"

template <class Function> struct Concurrent {
  int64_t active_rows;
  Function run;
};

template <xsai::ame::Order order, class Function>
void issue(const uint16_t *left, int64_t left_stride, const uint16_t *right,
           int64_t right_stride, float *destination, int64_t stride, bool overlap, Function work) {
  const auto pending = [&]() {
    if (overlap) {
      work();
    }
  };
  xsai::ame::mainloop<order, true>(left, left_stride * 2, right, right_stride * 2, 4,
                                   destination, false, stride * sizeof(float),
                                   Concurrent<decltype(pending)>{width, pending});
  if (!overlap) {
    work();
  }
}
}

bool flash_pair(const Data &data, void *workspace) noexcept {
  if (data.batches_q != 1 || data.batches_kv != 1 || data.heads_q <= 0 ||
      data.heads_kv <= 0 || data.heads_q % data.heads_kv ||
      data.query_length != 256 || data.kv_length != 256 ||
      data.key_dim != width || data.value_dim != width || !data.mask ||
      data.batches_mask != 1 || data.heads_mask != 1 || data.sinks ||
      data.max_bias != 0 || data.softcap != 0 ||
      !uniform_mask_block(data.mask + width, data.mask_token_stride, width, 0xfc00)) {
    return false;
  }
  const bool visible = uniform_mask_block(
      data.mask + width * data.mask_token_stride, data.mask_token_stride, width, 0);
  auto &storage = *static_cast<Scratch *>(workspace);
  auto *score = storage.score;
  auto *product_buffer = storage.product;
  bool prefetched = false;
  const auto mode = flash_mode;
  const auto options = causal_mode;
  const bool triangular = (options & 1) && __riscv_vsetvlmax_e32m8() == 32 &&
      causal_mask(data.mask, data.mask_token_stride) &&
      causal_mask(data.mask + width * data.mask_token_stride + width, data.mask_token_stride);
  const auto count = data.heads_q * 3;
  const auto normalize = [&](int64_t index, const Tile &tile) {
    auto &panel = storage.panels[index % 2];
    const auto &previous = storage.panels[1 - index % 2];
    for (int row = 0; row < width; ++row) {
      panel.maximum[row] = tile.first ? neg_infinity() : previous.maximum[row];
      panel.sum[row] = tile.first ? 0.0f : previous.sum[row];
    }
    if (triangular && tile.last) {
      if (tile.first) {
        diagonal<true>(score, panel, data.scale, previous);
      } else {
        diagonal<false>(score, panel, data.scale, previous);
      }
    } else if (!rvv::masked_softmax_bf16(score, panel.probability, tile.mask,
                                  data.mask_token_stride, width, data.scale,
                                  panel.maximum, panel.sum, panel.alpha, tile.first)) {
      return false;
    }
    if (tile.last) {
      for (int row = 0; row < width; ++row) {
        panel.sum[row] = output_scale(panel.maximum[row], panel.sum[row], nullptr);
      }
    }
    return true;
  };
  const bool direct = data.heads_q == 16 && data.output_head_stride == width &&
      data.output_token_stride == 2048 && reinterpret_cast<uintptr_t>(data.output) % 64 == 0;
  const auto finish = [&](int64_t index, const Tile &tile) {
    if (direct && !tile.last) {
      return;
    }
    const auto &panel = storage.panels[index % 2];
    for (int row = 0; row < width; ++row) {
      auto *output = tile.output + row * data.output_token_stride;
      const auto *product = product_buffer + row * width;
      if (!tile.last) {
        if (options & 2) {
          copy_product(output, product);
        } else {
          memcpy(output, product, width * sizeof(float));
        }
      } else {
        store_final(output, product, tile.first,
                                 panel.alpha[row], panel.sum[row]);
      }
    }
  };
  const auto query_key = [&](const Tile &tile, auto work) {
    issue<xsai::ame::Order::column_major>(tile.query, data.query_token_stride,
        tile.key, data.key_token_stride, score, width, mode & 1, work);
  };
  auto current = tile_at(data, 0, visible);
  query_key(current, [] {});
  if (!normalize(0, current)) {
    return false;
  }
  Tile previous{};
  for (int64_t index = 0; index < count; ++index) {
    const bool more = index + 1 < count;
    Tile next{};
    if (more) {
      next = tile_at(data, index + 1, visible);
      if (prefetched) {
        prefetched = false;
      } else {
        query_key(next, [&] {
          if (index) {
            finish(index - 1, previous);
          }
        });
      }
    } else {
      finish(index - 1, previous);
    }
    bool packed = true;
    const bool stream = direct && !current.last;
    if (stream && (mode & 3) == 3 && index + 2 < count) {
      const auto ahead = tile_at(data, index + 2, visible);
      packed = issue_pair(data, current, ahead, storage.panels[index % 2].probability,
                          product_buffer, [&] { return normalize(index + 1, next); });
      auto *consumed = score;
      score = product_buffer;
      product_buffer = consumed;
      prefetched = true;
    } else {
      issue<xsai::ame::Order::row_major>(
          storage.panels[index % 2].probability, width, current.value,
          data.value_token_stride, stream ? current.output : product_buffer,
          stream ? data.output_token_stride : width, mode & 2, [&] {
            if (more) {
              packed = normalize(index + 1, next);
            }
          });
    }
    if (!packed) {
      return false;
    }
    previous = current;
    current = next;
  }
  finish(count - 1, previous);
  return true;
}
}
