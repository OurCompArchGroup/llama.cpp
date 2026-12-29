#include "ops.hpp"
#include "matmul.hpp"
#include "ggml-impl.h"

#include <xsai/blas.hpp>
#include <xsai/memory/pool.hpp>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>

namespace ggml::xsai_backend {

// ggml storage is [D,T,H,B], with arbitrary token and head strides. The
// result is [D,H,T,B]. Only one Q head and one shared KV head are staged.
static const float * row(const ggml_tensor * t, int64_t head, int64_t token) {
    return reinterpret_cast<const float *>(static_cast<const char *>(t->data) +
                                           head * t->nb[2] + token * t->nb[1]);
}

static bool fully_masked(const ggml_tensor * mask, int64_t col, int64_t rows) {
    if (!mask) {
        return false;
    }
    const auto * values = static_cast<const uint16_t *>(mask->data);
    for (int64_t i = rows - 1; i >= 0; --i) {
        if (values[i * mask->ne[0] + col] != 0xfc00) {
            return false;
        }
    }
    return true;
}

bool native_attention(ggml_tensor * op) {
    const auto * query = op->src[0];
    const auto * key   = op->src[1];
    const auto * value = op->src[2];
    const auto * mask  = op->src[3];
    const bool direct = ggml_flash_attn_ext_get_mode(op) == GGML_FLASH_ATTN_BINARY_RAW;
    const bool binary = direct || ggml_flash_attn_ext_get_mode(op) == GGML_FLASH_ATTN_BINARY_KV;
    const auto * occupied = direct && op->src[5] ? static_cast<const float *>(op->src[5]->data) : nullptr;
    const int64_t heads = query->ne[2], group = heads / key->ne[2];
    const int64_t m = query->ne[1], d = query->ne[0];
    int64_t n = key->ne[1];
    // For raw inputs occupancy, not visibility, determines the reduction
    // range. A masked real token still contributes to every V scale.
    if (occupied) {
        for (int64_t j = 0; j < n; ++j) {
            if (occupied[j] == 0 && !fully_masked(mask, j, m)) {
                GGML_LOG_ERROR("XSAI FA unmasked cache hole\n");
                return false;
            }
        }
        while (n > 1 && occupied[n - 1] == 0) {
            --n;
        }
    } else if (!direct) {
        while (n > 1 && fully_masked(mask, n - 1, m)) {
            --n;
        }
    }
    const auto mp = binary ? m : GGML_PAD(m, 128);
    const auto np = binary ? n : GGML_PAD(n, 128);
    const auto depth = binary ? d : 128;
    const auto scale = ggml_get_op_params_f32(op, 0);
    xsai::BinaryAttention att(m, n, d);
    xsai::memory::Pool pool;
    auto allocate = [&pool]<class T>(size_t count) {
        auto buf = pool.allocate<T>(count);
        if (!buf) {
            clear_weight_cache();
            buf = pool.allocate<T>(count);
        }
        return buf;
    };
    const size_t unit = binary ? sizeof(float) : sizeof(uint16_t);
    auto q = allocate.operator()<uint8_t>(mp * depth * unit);
    xsai::memory::Allocation<uint8_t> k, v;
    if (!direct) {
        k = allocate.operator()<uint8_t>(np * depth * unit);
        v = allocate.operator()<uint8_t>(np * depth * unit);
    }
    auto y = allocate.operator()<float>(mp * depth);
    auto work = allocate.operator()<uint8_t>(binary ? att.scratch_bytes() : 128 * 128 * 6 + 3 * 128 * 4);
    xsai::memory::Allocation<uint8_t> packed;
    xsai::memory::Allocation<float> scales;
    if (binary) {
        packed = allocate.operator()<uint8_t>(att.packed_bytes());
        scales = allocate.operator()<float>(n + d);
    }
    const bool needs_mask = mask || n != np || m != mp;
    xsai::memory::Allocation<uint16_t> bias;
    if (needs_mask) {
        bias = allocate.operator()<uint16_t>(mp * np);
    }
    if (!q || (!direct && (!k || !v)) || !y || !work || (needs_mask && !bias) || (binary && (!packed || !scales))) {
        GGML_LOG_ERROR("XSAI FA workspace allocation failed\n");
        return false;
    }
    if (bias) {
        std::fill_n(bias.data(), mp * np, uint16_t(0xfc00));
        for (int64_t i = 0; i < m; ++i) {
            if (mask) {
                std::copy_n(static_cast<const uint16_t *>(mask->data) + i * mask->ne[0], n, bias.data() + i * np);
            } else {
                std::fill_n(bias.data() + i * np, n, uint16_t(0));
            }
        }
    }
    const auto stage = [&](const ggml_tensor * src, int64_t h, int64_t count, auto & buf) {
        if (!binary) {
            std::memset(buf.data(), 0, buf.bytes());
        }
        for (int64_t i = 0; i < count; ++i) {
            const float * x = row(src, h, i);
            if (binary) {
                std::memcpy(buf.data() + i * d * sizeof(float), x, d * sizeof(float));
            } else {
                auto * dst = reinterpret_cast<ggml_bf16_t *>(buf.data()) + i * depth;
                ggml_fp32_to_bf16_row_ref(x, dst, d);
            }
        }
    };
    const xsai::Buffer scratch{work.data(), work.bytes()};
    const xsai::Buffer kv{packed.data(), packed.bytes()};
    const xsai::Shape qs{1, 1, mp, depth}, ks{1, 1, np, depth};
    xsai::AttentionOptions options;
    options.backend = xsai::Backend::ame;
    options.scale = scale;
    if (bias) {
        options.mask = {bias.data(), {1, 1, mp, np}, xsai::DType::fp16()};
    }
    int64_t prepared = 0;
    for (int64_t h = 0; h < heads; ++h) {
        stage(query, h, m, q);
        if (h % group == 0) {
            ++prepared;
            if (direct) {
                const auto status = att.pack_raw(row(key, h/group, 0), key->nb[1] / sizeof(float),
                                                 row(value, h/group, 0), value->nb[1] / sizeof(float),
                                                 occupied, kv, {scales.data(), scales.bytes()});
                if (status != xsai::Status::success) {
                    GGML_LOG_ERROR("XSAI direct KV pack failed with status %d\n", int(status));
                    return false;
                }
            } else {
                stage(key, h / group, n, k);
                stage(value, h / group, n, v);
            }
            if (binary && !direct) {
                const auto * a = reinterpret_cast<const float *>(k.data());
                const auto * b = reinterpret_cast<const float *>(v.data());
                // Read the existing magnitudes exactly. In particular never
                // reduce V again per KV tile or after applying a causal mask.
                for (int64_t x = 0; x < d; ++x) {
                    scales[n + x] = std::abs(b[x]);
                }
                for (int64_t j = 0; j < n; ++j) {
                    const float mag = std::abs(a[j * d]);
                    if (mag == 0 && fully_masked(mask, j, m)) {
                        scales[j] = 1.0f;
                        continue;
                    }
                    scales[j] = mag;
                    for (int64_t x = 0; x < d; ++x) {
                        if (std::abs(a[j*d + x]) != mag || std::abs(b[j*d + x]) != scales[n + x]) {
                            GGML_LOG_ERROR("XSAI FA inconsistent binary KV scales at head %lld token %lld\n",
                                           (long long) (h/group), (long long) j);
                            return false;
                        }
                    }
                }
                if (att.pack(a, b, kv) != xsai::Status::success) {
                    return false;
                }
            }
        }
        const auto status = binary
            ? att.run(reinterpret_cast<const float *>(q.data()), kv, scales.data(), scales.data() + n,
                      bias.data(), scale, y.data(), scratch, xsai::Backend::ame)
            : xsai::attention({q.data(), qs, xsai::DType::bf16()},
                              {k.data(), ks, xsai::DType::bf16()},
                              {v.data(), ks, xsai::DType::bf16()},
                              {y.data(), qs, xsai::DType::fp32()}, options, scratch);
        if (status != xsai::Status::success) {
            GGML_LOG_ERROR("XSAI FA failed with status %d\n", int(status));
            return false;
        }
        for (int64_t i = 0; i < m; ++i) {
            std::copy_n(y.data() + i * depth, d, static_cast<float *>(op->data) + (i * heads + h) * d);
        }
    }
    if (std::getenv("GGML_XSAI_BIT_TRACE")) {
        const auto stats = pool.stats();
        const size_t bytes = q.bytes() + k.bytes() + v.bytes() + y.bytes() + work.bytes() +
                             packed.bytes() + scales.bytes() + bias.bytes();
        GGML_LOG_INFO("XSAI_FA path=ame mode=%s m=%lld n=%lld d=%lld heads=%lld kv_heads=%lld cache=%lld "
                      "mask=%d scratch=%zu pool_live=%zu pool_peak=%zu pool_capacity=%zu "
                      "pack=%s prepared=%lld reused=%lld staged_kv=%zu packed_kv=%zu scale_bytes=%zu\n",
                      binary ? "a8-w1" : "bf16", (long long) m, (long long) n, (long long) d,
                      (long long) heads, (long long) key->ne[2], (long long) key->ne[1],
                      int(mask != nullptr), bytes, stats.live_bytes, stats.peak_bytes, stats.capacity,
                      direct ? "direct" : (binary ? "legacy" : "bf16"), (long long) prepared,
                      (long long) (heads - prepared), k.bytes() + v.bytes(), packed.bytes(), scales.bytes());
    }
    return true;
}

} // namespace ggml::xsai_backend
