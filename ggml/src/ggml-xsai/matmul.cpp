#include "matmul.hpp"
#include "patch-gemm.hpp"
#include "ops.hpp"
#include "ggml-xsai.h"
#include "ggml-backend-impl.h"
#include "ggml-impl.h"

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "ggml-common.h"

#include <xsai/blas.hpp>
#include <xsai/memory/pool.hpp>
#ifdef GGML_XSAI_PROJECTIONS
#include <xsai/projections.hpp>
#include <cstdlib>
#endif

#include <algorithm>
#include <cstring>
#include <cstdlib>
#include <cmath>
#include <list>
#include <memory>
#include <mutex>
#if defined(GGML_XSAI_FUSED_Q8) && defined(__riscv_vector)
#include <riscv_vector.h>
#endif

#ifdef AM_XSAI
extern "C" void am_gemm_route(int backend, int tile, int depth, int access, int rows, int fused);
extern "C" void am_gemm_sample(uint64_t elapsed, size_t scratch);
extern "C" void am_activation(int reused, int glu);
#endif

namespace xsai {
void quantize_prefill_rows(const float *, int8_t *, float *) noexcept;
}

#if defined(AM_XSAI) && defined(__riscv_vector)
#include "kernel.hpp"
#endif

namespace ggml::xsai_backend {

static_assert(QK8_0 == xsai::group_size && QK_MXFP4 == xsai::group_size);

static bool matrix(const ggml_tensor * tensor) {
    return tensor && tensor->ne[0] > 0 && tensor->ne[0] <= INT32_MAX &&
           tensor->ne[1] > 0 && tensor->ne[1] <= INT32_MAX &&
           tensor->ne[2] == 1 && tensor->ne[3] == 1 && ggml_is_contiguous(tensor);
}

static bool valid_q8(const ggml_tensor * codes, const ggml_tensor * scales, int format) {
    return matrix(codes) && codes->type == GGML_TYPE_I8 && codes->ne[0] <= INT32_MAX / (128 * 128) &&
           matrix(scales) && scales->type == GGML_TYPE_F32 && scales->ne[1] == 1 &&
           ((format == GGML_XSAI_Q8_CHANNEL && scales->ne[0] == codes->ne[1]) ||
            (format == GGML_XSAI_Q8_TENSOR && scales->ne[0] == 1));
}

static bool device_tensor(const ggml_tensor * tensor) {
    if (!tensor || !tensor->buffer || !tensor->data) {
        return false;
    }
    const auto device = tensor->buffer->buft->device;
    return device && device->reg == ggml_backend_xsai_reg() &&
           resident(tensor->buffer->buft, tensor) &&
           reinterpret_cast<uintptr_t>(tensor->data) % ggml_type_size(tensor->type) == 0;
}

#ifdef __riscv
static constexpr auto packed_backend = xsai::Backend::ame;
static constexpr auto packed_path = "ame";
#else
static constexpr auto packed_backend = xsai::Backend::scalar;
static constexpr auto packed_path = "scalar";
#endif

bool supports_matmul(const ggml_tensor * op) {
    const auto * weight = op->src[0];
    const auto * input = op->src[1];
    if (!matrix(weight) || !matrix(input) || !matrix(op) || input->type != GGML_TYPE_F32 ||
        op->type != GGML_TYPE_F32 || weight->ne[0] != input->ne[0] ||
        weight->ne[1] != op->ne[0] || input->ne[1] != op->ne[1]) {
        return false;
    }
    if (packed_type(weight->type)) {
        const int bits = op->op_params[1];
        const auto compact = [](const ggml_tensor * t) {
            return !t->view_src && t->nb[0] == ggml_type_size(t->type) &&
                   t->nb[1] == ggml_row_size(t->type, t->ne[0]);
        };
        return xsai::BitGemm::supports(packed_backend) && !op->src[2] && (bits == 0 || bits == 4 || bits == 8) &&
               (op->op_params[3] == 0 || (op->op_params[3] == 1 && bits == 8)) &&
               weight->ne[0] <= INT32_MAX / 128 && compact(weight) && compact(input) && compact(op) &&
               (!op->data || ((!weight->data || disjoint(op, weight)) && (!input->data || disjoint(op, input)))) &&
               (!weight->data || !input->data || disjoint(weight, input));
    }
    if (weight->type == GGML_TYPE_I8) {
        const int format = op->op_params[2];
        const auto * scales = op->src[2];
        return valid_q8(weight, scales, format) &&
               (!op->data || ((!input->data || disjoint(op, input)) &&
                              (!weight->data || disjoint(op, weight)) &&
                              (!scales->data || disjoint(op, scales)))) &&
               (format != GGML_XSAI_Q8_TENSOR || ggml_nelements(input) <= INT32_MAX);
    }
    return !op->src[2] && (weight->type == GGML_TYPE_BF16 ||
           ((weight->type == GGML_TYPE_Q8_0 || weight->type == GGML_TYPE_MXFP4) &&
            weight->ne[0] % xsai::group_size == 0));
}

struct Converted {
    xsai::memory::Allocation<int8_t> codes;
    xsai::memory::Allocation<float> scales;

    void unpack(const ggml_tensor * weight) {
        if (weight->type == GGML_TYPE_Q8_0) {
            const auto * blocks = static_cast<const block_q8_0 *>(weight->data);
            for (size_t group = 0; group < scales.size(); ++group) {
                scales[group] = ggml_fp16_to_fp32(blocks[group].d);
                std::memcpy(codes.data() + group * QK8_0, blocks[group].qs, QK8_0);
            }
        } else {
            const auto * blocks = static_cast<const block_mxfp4 *>(weight->data);
            for (size_t group = 0; group < scales.size(); ++group) {
                scales[group] = GGML_E8M0_TO_FP32_HALF(blocks[group].e);
                auto * dst = codes.data() + group * QK_MXFP4;
                for (int index = 0; index < QK_MXFP4 / 2; ++index) {
                    const uint8_t pair = blocks[group].qs[index];
                    dst[index] = kvalues_mxfp4[pair & 15];
                    dst[index + QK_MXFP4 / 2] = kvalues_mxfp4[pair >> 4];
                }
            }
        }
    }
};

struct Entry {
    ggml_backend_buffer_t buffer;
    const void * data;
    ggml_type type;
    size_t elements;
    std::shared_ptr<Converted> converted;
};

using Panels = xsai::memory::Allocation<uint8_t>;
struct PackedEntry {
    ggml_backend_buffer_t buffer;
    const void * data;
    ggml_type type;
    int64_t k, n;
    std::shared_ptr<Panels> panels;
};

static std::list<PackedEntry> packed_cache;
static std::mutex cache_mutex;
static std::list<Entry> cache;

void invalidate(ggml_backend_buffer_t buffer) {
    std::lock_guard lock(cache_mutex);
    packed_cache.remove_if([buffer](const PackedEntry & e) { return e.buffer == buffer; });
    cache.remove_if([buffer](const Entry & entry) { return entry.buffer == buffer; });
}

void clear_weight_cache() {
    std::lock_guard lock(cache_mutex);
    packed_cache.clear();
    cache.clear();
}

static std::shared_ptr<Converted> convert(const ggml_tensor * weight) {
    const auto buffer = weight->view_src ? weight->view_src->buffer : weight->buffer;
    const size_t elements = ggml_nelements(weight);
    const bool reusable = buffer->usage == GGML_BACKEND_BUFFER_USAGE_WEIGHTS;
    std::lock_guard lock(cache_mutex);
    if (reusable) {
        const auto found = std::find_if(cache.begin(), cache.end(), [&](const Entry & entry) {
            return entry.buffer == buffer && entry.data == weight->data && entry.type == weight->type &&
                   entry.elements == elements;
        });
        if (found != cache.end()) {
            cache.splice(cache.begin(), cache, found);
            return cache.front().converted;
        }
    }

    xsai::memory::Pool pool;
    auto converted = std::make_shared<Converted>();
    const size_t groups = elements / xsai::group_size;
    const size_t bytes = elements + groups * sizeof(float);
    const auto initial = pool.stats();
    const size_t headroom = initial.capacity / 16;
    const bool retain = reusable && initial.capacity - initial.live_bytes >= bytes + 2 * headroom;
    for (;;) {
        const auto stats = pool.stats();
        if (cache.empty() || stats.capacity - stats.live_bytes >= bytes + headroom) {
            converted->codes = pool.allocate<int8_t>(elements);
            converted->scales = pool.allocate<float>(groups);
            if (converted->codes && converted->scales) {
                break;
            }
            if (cache.empty()) {
                return {};
            }
            converted->codes.reset();
            converted->scales.reset();
        }
        cache.pop_back();
    }
    converted->unpack(weight);
    if (retain) {
        cache.push_front({buffer, weight->data, weight->type, elements, converted});
    }
    return converted;
}

#if defined(__riscv)
static bool bitvla_small_m_ame(const ggml_tensor * weight, int64_t rows) {
    if ((rows != 1 && rows != 8) || weight->ne[0] % 32 || weight->ne[1] % 128) {
        return false;
    }
    const char * mode = std::getenv("BITVLA_SMALL_M_BF16");
    if (!mode || std::strcmp(mode, "ame") != 0) {
        return false;
    }
    if (rows == 1) {
        return std::strcmp(weight->name, "proprio_projector.fc2.weight") == 0;
    }
    return std::strcmp(weight->name, "action_head.model.fc1.weight") == 0 ||
           std::strcmp(weight->name, "action_head.model.mlp_resnet_blocks.0.ffn.1.weight") == 0 ||
           std::strcmp(weight->name, "action_head.model.mlp_resnet_blocks.1.ffn.1.weight") == 0;
}
#endif

template<class Weight>
static bool run_gemm(const xsai::TensorView & input, const Weight & weight,
                     const xsai::TensorView & output, const ggml_tensor * activation = nullptr,
                     [[maybe_unused]] bool direct_glu = false, const char * trace_bf16 = nullptr,
                     bool try_small_m_ame = false) {
#ifndef AM_XSAI
    if (!activation && !trace_bf16 && !try_small_m_ame) {
        auto status = xsai::gemm(input, weight, output);
        if (status == xsai::Status::out_of_memory) {
            clear_weight_cache();
            status = xsai::gemm(input, weight, output);
        }
        return status == xsai::Status::success;
    }
#endif
    xsai::GemmOptions options;
    if (try_small_m_ame) {
        // OpenLLC needs a full 128-column tile even when only 1 or 8 rows are active.
        options.backend = xsai::Backend::ame;
        options.context.threads = 1;
        options.atom = {128, 128, 32};
    }
    xsai::Gemm gemm_operator(input, weight, output, options);
    const char * fallback = "";
    const auto plan_status = gemm_operator.status();
    if (try_small_m_ame && (plan_status == xsai::Status::unsupported || plan_status == xsai::Status::out_of_memory)) {
        // Fall back only during planning. Never replay a failed AME execution.
        fallback = plan_status == xsai::Status::unsupported ? " fallback=unsupported" : " fallback=out_of_memory";
        options = {};
        options.backend = xsai::Backend::scalar;
        gemm_operator = xsai::Gemm(input, weight, output, options);
    }
    if (gemm_operator.status() == xsai::Status::out_of_memory) {
        clear_weight_cache();
        gemm_operator = xsai::Gemm(input, weight, output, options);
    }
    if (!gemm_operator) {
        return false;
    }
    if (options.backend == xsai::Backend::ame &&
        (gemm_operator.backend() != options.backend || gemm_operator.info().atom != options.atom)) {
        return false;
    }
    const auto execute = [&](const xsai::TensorView & dst) {
#ifdef AM_XSAI
        uint64_t begin, end;
        asm volatile("rdcycle %0" : "=r"(begin) :: "memory");
#endif
        const auto status = gemm_operator.run(input, weight, dst);
#ifdef AM_XSAI
        asm volatile("rdcycle %0" : "=r"(end) :: "memory");
        am_gemm_sample(end - begin, gemm_operator.scratch_bytes());
#endif
        return status == xsai::Status::success;
    };
    if (activation) {
        const auto block = input.shape().elements();
        const auto result = output.shape().elements();
        for (int64_t offset = 0; offset < ggml_nelements(activation); offset += block) {
            const xsai::TensorView dst(output.data<float>() + (offset / block) * result, output.shape());
            if (!swiglu(activation, offset, block, input.data<float>()) || !execute(dst)) {
                return false;
            }
        }
    } else if (!execute(output)) {
        return false;
    }
    if (trace_bf16) {
        GGML_LOG_INFO("XSAI_BF16 path=%s weight=%s m=%lld n=%lld k=%lld tile=%d scratch=%zu%s\n",
                      gemm_operator.backend() == xsai::Backend::ame ? "ame" :
                      gemm_operator.backend() == xsai::Backend::scalar ? "scalar" : "other",
                      trace_bf16, (long long) input.shape()[0], (long long) output.shape()[1],
                      (long long) input.shape()[1], int(gemm_operator.tile()), gemm_operator.scratch_bytes(), fallback);
    }
#ifdef AM_XSAI
    const auto & info = gemm_operator.info();
    am_gemm_route(int(info.backend), info.atom.rows, info.atom.depth, int(info.weight_access),
                  int(input.shape()[0]), activation != nullptr || direct_glu);
#endif
    return true;
}

#ifdef GGML_XSAI_FUSED_Q8
bool ActivationCache::matches(const ggml_tensor * product) const {
    return source && source == product->src[1] && format == product->op_params[2];
}

bool ActivationCache::prepare(const ggml_tensor * product, bool glu) {
    const auto * input = product->src[1];
    const int64_t rows = input->ne[1], depth = input->ne[0];
    const bool tensor = product->op_params[2] == GGML_XSAI_Q8_TENSOR;
    const bool reuse = !glu && matches(product);
    xsai::memory::Pool pool;
    if (!reuse) {
        *this = {};
        codes = pool.allocate<int8_t>(rows * depth);
        scales = pool.allocate<float>(tensor ? 1 : rows);
        if (!codes || !scales) {
            return false;
        }
        const auto width = tensor ? rows * depth : depth;
        if (glu) {
            quantize_swiglu(input, width, codes.data(), scales.data());
        } else if (!tensor && rows == 256 && depth == 1024 &&
                   input->type == GGML_TYPE_F32 && ggml_is_contiguous(input)) {
            xsai::quantize_prefill_rows(static_cast<const float *>(input->data),
                                        codes.data(), scales.data());
        } else {
            for (int64_t offset = 0; offset < rows * depth; offset += width) {
                if (xsai::quantize({static_cast<float *>(input->data) + offset, {1, width}},
                                   {codes.data() + offset, {1, width}}, {scales.data() + offset / width, {1}},
                                   xsai::Format::q8_tensor) != xsai::Status::success) {
                    return false;
                }
            }
        }
        source = input;
        format = product->op_params[2];
    }
    return true;
}

#ifdef GGML_XSAI_PROJECTIONS
void trace_projection(const ggml_tensor * product, const char * route) {
    static const bool enabled = [] {
        const char * value = std::getenv("GGML_XSAI_TRACE_PROJECTIONS");
        return value && std::strcmp(value, "1") == 0;
    }();
    if (enabled && product->src[0]->type == GGML_TYPE_I8 && product->op_params[2] == GGML_XSAI_Q8_CHANNEL) {
        GGML_LOG_INFO("XSAI projection route=%s weight=%s m=%lld n=%lld k=%lld\n", route, product->src[0]->name,
                      (long long) product->ne[1], (long long) product->ne[0], (long long) product->src[0]->ne[0]);
    }
}

bool ActivationCache::project_channel(ggml_tensor * const * products, int count, bool glu) {
    const auto * input = products[0]->src[1];
    const int64_t rows = input->ne[1], depth = input->ne[0];
    const bool reuse = !glu && matches(products[0]);
    if (!reuse && (glu || count > 1)) {
        *this = {};
        xsai::memory::Pool pool;
        codes = pool.allocate<int8_t>(rows * depth);
        scales = pool.allocate<float>(rows);
        if (!codes || !scales) {
            return false;
        }
    } else if (!prepare(products[0], false)) {
        return false;
    }
    const xsai::Activation activation{{codes.data(), {rows, depth}}, {scales.data(), {rows}}};
    xsai::Projection projections[3];
    GGML_ASSERT(count > 0 && count <= 3 && (!glu || count == 1));
    for (int index = 0; index < count; ++index) {
        const auto * product = products[index];
        const auto columns = product->ne[0];
        projections[index] = {
            {{product->src[0]->data, {depth, columns}, xsai::DType::i8(), xsai::Layout::column_major(depth)},
             {static_cast<float *>(product->src[2]->data), {1, columns}}, xsai::Format::q8_channel},
            {static_cast<float *>(product->data), {rows, columns}}};
    }
    const auto view = [=](const ggml_tensor * tensor) {
        return xsai::TensorView(static_cast<float *>(tensor->data), {rows, depth});
    };
#ifdef __riscv
    const xsai::ProjectionOptions options{};
#else
    const xsai::ProjectionOptions options{xsai::Backend::scalar, xsai::Backend::scalar};
#endif
    const char * route;
    if (glu) {
        route = "project_down";
        if (xsai::project_down(view(input->src[0]), view(input->src[1]), activation, projections[0], options)
                != xsai::Status::success) {
            return false;
        }
    } else if (!reuse && count > 1) {
        route = "project_shared";
        if (xsai::project_shared(view(input), activation, projections, count, options) != xsai::Status::success) {
            return false;
        }
    } else {
        route = reuse ? "gemm_q8_reuse" : "gemm_q8";
        for (int index = 0; index < count; ++index) {
            const auto & projection = projections[index];
            if (xsai::gemm_q8(activation.codes, activation.scales, projection.weight, projection.output,
                              {options.product}) != xsai::Status::success) {
                return false;
            }
        }
    }
    source = input;
    format = GGML_XSAI_Q8_CHANNEL;
    for (int index = 0; index < count; ++index) {
        trace_projection(products[index], route);
    }
#ifdef AM_XSAI
    if (!reuse) {
        am_activation(false, glu);
        for (int index = 1; index < count; ++index) {
            am_activation(true, 0);
        }
    } else {
        const int first = used ? 0 : 1;
        for (int index = first; index < count; ++index) {
            am_activation(true, 0);
        }
    }
    used = true;
#endif
    return true;
}
#endif

bool ActivationCache::project(ggml_tensor * product, bool glu) {
    const auto * input = product->src[1];
    const auto * weight = product->src[0];
    const int64_t rows = input->ne[1], depth = input->ne[0], columns = weight->ne[1];
    const bool tensor = product->op_params[2] == GGML_XSAI_Q8_TENSOR;
    [[maybe_unused]] const bool reuse = !glu && matches(product);
    if (!prepare(product, glu)) {
        return false;
    }
    xsai::memory::Pool pool;
    auto sums = pool.allocate<int32_t>(rows * columns);
    if (!sums) {
        clear_weight_cache();
        sums = pool.allocate<int32_t>(rows * columns);
    }
    const xsai::TensorView matrix(weight->data, {depth, columns}, xsai::DType::i8(), xsai::Layout::column_major(depth));
    if (!sums || !run_gemm({codes.data(), {rows, depth}}, matrix, {sums.data(), {rows, columns}}, nullptr, glu)) {
        return false;
    }
    auto * output = static_cast<float *>(product->data);
    const auto * factors = static_cast<const float *>(product->src[2]->data);
    for (int64_t row = 0; row < rows; ++row) {
        const auto scale = scales[tensor ? 0 : row];
#ifdef __riscv_vector
        for (int64_t column = 0; column < columns;) {
            const auto vl = __riscv_vsetvl_e32m4(columns - column);
            const auto index = row * columns + column;
            const auto values = __riscv_vfcvt_f_x_v_f32m4(__riscv_vle32_v_i32m4(sums.data() + index, vl), vl);
            const auto multiplier = tensor ? __riscv_vfmv_v_f_f32m4(scale * factors[0], vl) :
                __riscv_vfmul_vf_f32m4(__riscv_vle32_v_f32m4(factors + column, vl), scale, vl);
            __riscv_vse32_v_f32m4(output + index, __riscv_vfmul_vv_f32m4(values, multiplier, vl), vl);
            column += vl;
        }
#else
        for (int64_t column = 0; column < columns; ++column) {
            const auto index = row * columns + column;
            output[index] = float(sums[index]) * (scale * factors[tensor ? 0 : column]);
        }
#endif
    }
#ifdef AM_XSAI
    am_activation(reuse, glu);
#endif
    return true;
}
#endif

#ifndef XSAI_HAS_Q8_TENSOR_GEMM
static bool gemm_per_tensor(ggml_tensor * op, const xsai::TensorView & input, const xsai::TensorView & weight) {
    const auto rows = input.shape()[0], depth = input.shape()[1], columns = weight.shape()[1];
    xsai::memory::Pool pool;
    auto codes = pool.allocate<int8_t>(rows * depth);
    auto scales = pool.allocate<float>(1);
    auto accumulator = pool.allocate<int32_t>(rows * columns);
    if (!codes || !scales || !accumulator) {
        return false;
    }
    const xsai::TensorView quantized(codes.data(), {rows, depth});
    if (xsai::quantize(input, quantized, {scales.data(), {1}}, xsai::Format::q8_tensor) != xsai::Status::success ||
        !run_gemm(quantized, weight, {accumulator.data(), {rows, columns}})) {
        return false;
    }
    const float scale = scales[0] * *static_cast<const float *>(op->src[2]->data);
    auto * dst = static_cast<float *>(op->data);
    for (int64_t index = 0; index < rows * columns; ++index) {
        dst[index] = float(accumulator[index]) * scale;
    }
    return true;
}
#endif

// Convert directly from the GGUF bit planes to little-endian BitMTE panels.
// I1_S already has this order. Only misaligned rows or an N tail need a copy.
static std::shared_ptr<Panels> pack_weight(const ggml_tensor * w, size_t bytes, const char * & route) {
    const auto buffer = w->buffer;
    const bool reusable = buffer->usage == GGML_BACKEND_BUFFER_USAGE_WEIGHTS;
    const auto k = w->ne[0], n = w->ne[1];
    std::lock_guard lock(cache_mutex);
    if (reusable) {
        const auto found = std::find_if(packed_cache.begin(), packed_cache.end(), [&](const PackedEntry & e) {
            return e.buffer == buffer && e.data == w->data && e.type == w->type && e.k == k && e.n == n;
        });
        if (found != packed_cache.end()) {
            route = "hit";
            packed_cache.splice(packed_cache.begin(), packed_cache, found);
            return packed_cache.front().panels;
        }
    }
    xsai::memory::Pool pool;
    auto panels = std::make_shared<Panels>();
    while (!(*panels = pool.allocate<uint8_t>(bytes))) {
        if (packed_cache.empty()) {
            return {};
        }
        packed_cache.pop_back();
    }
    auto * dst = panels->data();
    std::memset(dst, 0, bytes);
    const auto * src = static_cast<const uint8_t *>(w->data);
    if (w->type == GGML_TYPE_I1_S) {
        route = "copy";
        std::memcpy(dst, src, n * w->nb[1]);
    } else {
        route = "repack";
        constexpr uint8_t code[] = {3, 0, 1, 0};
        const size_t stride = (k + 255) / 256 * 64;
        for (int64_t row = 0; row < n; ++row) {
            for (int64_t x = 0; x < k; ++x) {
                const unsigned value = src[x / 128 * 32 + x % 32] >> (6 - 2 * (x / 32 % 4));
                dst[x / 4] |= code[value & 3] << (2 * (x % 4));
            }
            src += w->nb[1];
            dst += stride;
        }
    }
    const auto stats = pool.stats();
    if (reusable && stats.capacity - stats.live_bytes > stats.capacity / 16) {
        packed_cache.push_front({buffer, w->data, w->type, k, n, panels});
    }
    return panels;
}

static bool bit_product(ggml_tensor * op, BitActivation & a) {
    const auto * w = op->src[0];
    const auto * x = op->src[1];
    if (!device_tensor(w) || !device_tensor(x) || !device_tensor(op)) {
        return false;
    }
    const auto k = w->ne[0], n = w->ne[1], m = x->ne[1];
    const int ab = op->op_params[1] == 4 ? 4 : 8;
    const int wb = w->type == GGML_TYPE_I1_S ? 1 : 2;
    const xsai::BitGemm gemm(m, n, k, ab, wb);
    float scale;
    std::memcpy(&scale, static_cast<const uint8_t *>(w->data) + n * w->nb[1], sizeof(scale));
    if (!gemm.valid() || !std::isfinite(scale) || scale < 0) {
        return false;
    }
    const auto mode = op->op_params[3] ? xsai::BitScale::reciprocal_f32 : xsai::BitScale::direct;
    const bool reuse = a.source == x && a.data == x->data && a.m == m && a.k == k &&
                       a.ab == ab && a.wb == wb && a.scale == mode;
    if (!reuse) {
        a = {};
    }
    xsai::memory::Pool pool;
    auto allocate = [&pool]<class T>(size_t count) {
        auto storage = pool.allocate<T>(count);
        if (!storage) {
            clear_weight_cache();
            storage = pool.allocate<T>(count);
        }
        return storage;
    };
    auto raw = allocate.operator()<int32_t>(gemm.c_bytes() / sizeof(int32_t));
    if (!reuse) {
        a.codes = allocate.operator()<uint8_t>(gemm.a_bytes());
        a.rows = allocate.operator()<xsai::BitRow>(m);
    }
    if (!raw || !a.codes || !a.rows) {
        return false;
    }
    const bool trace = std::getenv("GGML_XSAI_BIT_TRACE") != nullptr;
    const auto stamp = [trace]() { return trace ? ggml_time_us() : int64_t(0); };
    const auto start = stamp();
    const char * route = "direct";
    std::shared_ptr<Panels> panels;
    xsai::Buffer b{w->data, gemm.b_bytes()};
    if (wb != 1 || n % 128 || reinterpret_cast<uintptr_t>(w->data) % 64) {
        panels = pack_weight(w, gemm.b_bytes(), route);
        if (!panels) {
            return false;
        }
        b.data = panels->data();
    }
    const auto packed = stamp();
    const xsai::Buffer codes{a.codes.data(), a.codes.bytes()};
    if (!reuse) {
        if (gemm.quantize(static_cast<const float *>(x->data), codes, a.rows.data(), mode) != xsai::Status::success) {
            return false;
        }
        a.source = x;
        a.data = x->data;
        a.m = m;
        a.k = k;
        a.ab = ab;
        a.wb = wb;
        a.scale = mode;
    }
    const auto quantized = stamp();
    const xsai::Buffer c{raw.data(), raw.bytes()};
    if (gemm.run(codes, b, c, packed_backend) != xsai::Status::success) {
        return false;
    }
    const auto computed = stamp();
    if (gemm.finish(c, a.rows.data(), scale, static_cast<float *>(op->data)) != xsai::Status::success) {
        return false;
    }
    if (trace) {
        const auto end = stamp();
        GGML_LOG_INFO("XSAI_BIT path=%s weight=%s W=%d A=%d m=%lld n=%lld k=%lld panels=%s reuse=%d "
                      "pack_us=%lld quant_us=%lld gemm_us=%lld finish_us=%lld scratch=%zu b_bytes=%zu\n",
                      packed_path, w->name, wb, ab, (long long) m, (long long) n, (long long) k, route, int(reuse),
                      (long long) (packed - start), (long long) (quantized - packed),
                      (long long) (computed - quantized), (long long) (end - computed),
                      codes.bytes + c.bytes + a.rows.bytes(), b.bytes);
    }
    return true;
}

#if defined(__riscv)
// Executed as a single CPU graph task. The original tied table and logits
// stay in host buffers. Only the current vocabulary block visits CLAB.
static bool try_lm_head_ame(ggml_tensor * op) {
    const bool trace = std::getenv("BITVLA_LM_HEAD_TRACE") || std::getenv("GGML_XSAI_BIT_TRACE");
    const auto stamp = [trace]() { return trace ? ggml_time_us() : int64_t(0); };
    const auto start = stamp();
    const auto * weight = op->src[0];
    const auto * input = op->src[1];
    GGML_ASSERT(matrix(weight) && matrix(input) && matrix(op));
    GGML_ASSERT(weight->type == GGML_TYPE_BF16 && input->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32);
    GGML_ASSERT(weight->ne[0] == input->ne[0] && weight->ne[1] == op->ne[0] && input->ne[1] == op->ne[1]);
    GGML_ASSERT(ggml_backend_buffer_is_host(weight->buffer) && ggml_backend_buffer_is_host(input->buffer) &&
                ggml_backend_buffer_is_host(op->buffer));
    const int64_t k = weight->ne[0], n = weight->ne[1], m = op->ne[1];
    int64_t block = 4096;
    constexpr int64_t tile = 128;
    GGML_ASSERT(k == 2560 && m <= 8192 && n > 0);

    const bool mixed = m < tile;
    const int64_t mp = mixed ? m : (m + tile - 1) / tile * tile;
    const int64_t mc = std::min(mp, tile);
    xsai::memory::Pool pool;
    // Keep just one activation and one vocabulary block live. Under CLAB
    // pressure, evict reusable panels before shrinking the vocabulary block.
    const auto initial = pool.stats();
    const size_t fixed = mixed ? (m * k * sizeof(float) + tile * (tile * sizeof(float) + k * sizeof(ggml_bf16_t)))
                               : mp * k * sizeof(ggml_bf16_t);
    const auto per_column = k * sizeof(ggml_bf16_t) + mc * sizeof(float);
    if (initial.capacity - initial.live_bytes < fixed + block * per_column) {
        clear_weight_cache();
    }
    auto a = mixed ? xsai::memory::Allocation<ggml_bf16_t>{} : pool.allocate<ggml_bf16_t>(mp * k);
    auto f32 = mixed ? pool.allocate<float>(m * k) : xsai::memory::Allocation<float>{};
    auto scratch = mixed ? pool.allocate<uint8_t>(tile * (tile * sizeof(float) + k * sizeof(ggml_bf16_t)))
                         : xsai::memory::Allocation<uint8_t>{};
    if (!(mixed ? bool(f32) && bool(scratch) : bool(a))) {
        return false;
    }
    xsai::memory::Allocation<ggml_bf16_t> b;
    xsai::memory::Allocation<float> c;
    for (; block >= tile; block /= 2) {
        const auto stats = pool.stats();
        if (stats.capacity - stats.live_bytes < block * per_column) {
            continue;
        }
        b = pool.allocate<ggml_bf16_t>(block * k);
        c = pool.allocate<float>(mc * block);
        if (b && c) {
            break;
        }
        b.reset();
        c.reset();
    }
    if (!(b && c && block >= tile)) {
        return false;
    }

    const auto prepared = stamp();
    const auto * x = static_cast<const float *>(input->data);
    if (mixed) {
        std::memcpy(f32.data(), x, m * k * sizeof(float));
    } else {
        ggml_fp32_to_bf16_row(x, a.data(), m * k);
        std::fill_n(a.data() + m * k, (mp - m) * k, ggml_bf16_t{});
    }

    const auto activation_us = stamp() - prepared;
    int64_t copy_in_us = 0, gemm_us = 0, copy_out_us = 0, gemms = 0, sync_us = 0;
    auto * dst = static_cast<float *>(op->data);
    const auto * w = static_cast<const ggml_bf16_t *>(weight->data);
    xsai::GemmOptions options;
    options.backend = xsai::Backend::ame;
    options.atom = {tile, tile, 32};
    options.context.threads = 1;
    for (int64_t col = 0; col < n; col += block) {
        const int64_t nc = std::min(block, n - col);
        const int64_t np = (nc + tile - 1) / tile * tile;
        auto part = stamp();
        std::memcpy(b.data(), w + col * k, nc * k * sizeof(ggml_bf16_t));
        std::fill_n(b.data() + nc * k, (np - nc) * k, ggml_bf16_t{});
        copy_in_us += stamp() - part;
        const xsai::TensorView rhs(b.data(), {k, np}, xsai::DType::bf16(), xsai::Layout::column_major(k));
        const xsai::TensorView product(c.data(), {mc, np}, xsai::DType::fp32());
        const auto lhs = [&](int64_t start) {
            return mixed ? xsai::TensorView(f32.data(), {mc, k}, xsai::DType::fp32())
                         : xsai::TensorView(a.data() + start * k, {mc, k}, xsai::DType::bf16());
        };
        xsai::Gemm gemm(lhs(0), rhs, product, options, {scratch.data(), scratch.size()});
        if (!(gemm && gemm.backend() == xsai::Backend::ame)) {
            return false;
        }
        for (int64_t row = 0; row < m; row += mc) {
            part = stamp();
            if (gemm.run(lhs(row), rhs, product) != xsai::Status::success) {
                return false;
            }
            gemm_us += stamp() - part;
            ++gemms;
            // The AME store wait is inside Gemm::run. Time only the
            // additional CPU ordering barrier here when profiling.
            if (trace) {
                part = stamp();
                asm volatile("fence rw,rw" ::: "memory");
                sync_us += stamp() - part;
            }
            part = stamp();
            for (int64_t r = 0; r < std::min(mc, m - row); ++r) {
                std::memcpy(dst + (row + r) * n + col, c.data() + r * np, nc * sizeof(float));
            }
            copy_out_us += stamp() - part;
        }
    }
    if (trace) {
        const auto bytes = (a.size() + b.size()) * sizeof(ggml_bf16_t) +
                           (c.size() + f32.size()) * sizeof(float) + scratch.size();
        GGML_LOG_INFO("XSAI_LM_HEAD path=ame m=%lld n=%lld k=%lld blocks=%lld tail=%lld staging=%zu weight_bytes=%zu gemms=%lld us=%lld activation_us=%lld copy_in_us=%lld gemm_us=%lld copy_out_us=%lld cpu_fence_us=%lld block_n=%lld pool_before=%zu pool_live=%zu\n",
                      (long long)m, (long long)n, (long long)k,
                      (long long)((n + block - 1) / block), (long long)((n - 1) % block + 1), bytes,
                      size_t(n * k) * sizeof(ggml_bf16_t), (long long)gemms, (long long)(stamp() - start),
                      (long long)activation_us, (long long)copy_in_us, (long long)gemm_us, (long long)copy_out_us, (long long)sync_us, (long long)block,
                      initial.live_bytes, pool.stats().live_bytes);
    }
    return true;
}

void lm_head_ame(ggml_tensor * op, int ith, int, void *) {
    // This custom op has one task. Recompute the entire product on failure,
    // including columns already written by earlier AME blocks.
    if (ith != 0 || try_lm_head_ame(op)) {
        return;
    }
    GGML_LOG_WARN("XSAI_LM_HEAD path=cpu fallback after AME allocation or execution failure\n");
    const auto * weight = static_cast<const ggml_bf16_t *>(op->src[0]->data);
    const auto * input = static_cast<const float *>(op->src[1]->data);
    auto * output = static_cast<float *>(op->data);
    const int64_t n = op->ne[0];
    constexpr int64_t k = 2560;
    ggml_bf16_t row[k];
    for (int64_t i = 0; i < op->ne[1]; ++i) {
        ggml_fp32_to_bf16_row(input + i*k, row, k);
        for (int64_t j = 0; j < n; ++j) {
            float sum = 0;
            for (int64_t x = 0; x < k; ++x) {
                sum += ggml_bf16_to_fp32(row[x]) * ggml_bf16_to_fp32(weight[j*k + x]);
            }
            output[i*n + j] = sum;
        }
    }
}
#endif

bool matmul(ggml_tensor * op, const ggml_tensor * activation, BitActivation * bits) {
    if (packed_type(op->src[0]->type)) {
        return bits && !activation && bit_product(op, *bits);
    }
    const auto * weight = op->src[0];
    const auto depth = weight->ne[0];
    const auto columns = weight->ne[1];
    const auto rows = op->ne[1];
    const xsai::TensorView input(op->src[1]->data, {rows, depth}, xsai::DType::fp32());
    const xsai::TensorView output(op->data, {rows, columns}, xsai::DType::fp32());
    const auto layout = xsai::Layout::column_major(depth);
    const auto project = [&](const xsai::QuantizedView & view) {
        if (!activation) {
            return run_gemm(input, view, output);
        }
        const int64_t panel = rows % 128 == 0 && xsai::Hardware::current().register_rows >= 128 ? 128 : 64;
        auto scratch = xsai::memory::Pool{}.allocate<float>(panel * depth);
        return scratch && run_gemm({scratch.data(), {panel, depth}}, view,
                                   {output.data<float>(), {panel, columns}}, activation);
    };
    if (weight->type == GGML_TYPE_BF16) {
        const char * trace = std::getenv("GGML_XSAI_BIT_TRACE") ? weight->name : nullptr;
        bool small_m_ame = false;
#if defined(__riscv)
        const char * patch_accum = std::getenv("BITVLA_PATCH_ACCUM");
        // Only the explicit unsplit control opts out of bounded K accumulation.
        if ((!patch_accum || std::strcmp(patch_accum, "unsplit") != 0) && rows == 256 && columns == 1152 &&
            depth == 608 && std::strcmp(weight->name, "v.patch_embd.weight.k608") == 0) {
            auto partial = xsai::memory::Pool{}.allocate<float>(rows * columns);
            auto sum = xsai::memory::Pool{}.allocate<double>(rows * columns);
            if (!partial || !sum || !patch_split_gemm(input.data<float>(), static_cast<uint16_t *>(weight->data),
                    output.data<float>(), partial.data(), sum.data())) {
                return false;
            }
            if (trace) {
                GGML_LOG_INFO("XSAI_BF16 path=ame weight=%s m=256 n=1152 k=608 tile=128 split_k=192 scratch=%zu\n",
                              trace, (partial.size() * sizeof(float)) + (sum.size() * sizeof(double)));
            }
            return true;
        }
        small_m_ame = bitvla_small_m_ame(weight, rows);
#endif
        return run_gemm(input, xsai::TensorView(weight->data, {depth, columns}, xsai::DType::bf16(), layout),
                        output, nullptr, false, trace, small_m_ame);
    }
    if (weight->type == GGML_TYPE_I8) {
        const xsai::TensorView codes(weight->data, {depth, columns}, xsai::DType::i8(), layout);
        const bool tensor = op->op_params[2] == GGML_XSAI_Q8_TENSOR;
        if (tensor && rows != 1) {
#ifdef XSAI_HAS_Q8_TENSOR_GEMM
            const xsai::QuantizedView scaled{
                codes, {static_cast<float *>(op->src[2]->data), {1}}, xsai::Format::q8_tensor};
            return run_gemm(input, scaled, output);
#else
            return gemm_per_tensor(op, input, codes);
#endif
        }
        auto * scales = static_cast<float *>(op->src[2]->data);
        xsai::memory::Allocation<float> broadcast;
        if (tensor) {
            broadcast = xsai::memory::Pool{}.allocate<float>(columns);
            if (!broadcast) {
                return false;
            }
            std::fill_n(broadcast.data(), columns, scales[0]);
            scales = broadcast.data();
        }
        return project({codes, {scales, {1, columns}}, xsai::Format::q8_channel});
    }
    const auto converted = convert(weight);
    if (!converted) {
        return false;
    }
    const auto groups = depth / xsai::group_size;
    return project({
        {converted->codes.data(), {depth, columns}, layout},
        {converted->scales.data(), {groups, columns}, xsai::Layout::column_major(groups)},
        xsai::Format::q8_groupwise});
}

}

bool ggml_backend_xsai_quantize_q8(const ggml_tensor * weight, ggml_tensor * codes,
                                   ggml_tensor * scales, ggml_xsai_q8_format format) {
    using namespace ggml::xsai_backend;
    if (!weight || weight->type != GGML_TYPE_F32 || !valid_q8(codes, scales, format) ||
        !device_tensor(weight) || !device_tensor(codes) || !device_tensor(scales) ||
        !ggml_is_contiguous(weight) || !ggml_are_same_shape(weight, codes) ||
        ggml_nelements(weight) > INT32_MAX || !disjoint(weight, codes) ||
        !disjoint(weight, scales) || !disjoint(codes, scales)) {
        return false;
    }
    invalidate(codes->buffer);
    invalidate(scales->buffer);
    const auto size = ggml_nelements(weight) / scales->ne[0];
    for (int64_t index = 0; index < scales->ne[0]; ++index) {
        const auto offset = index * size;
        if (xsai::quantize({static_cast<float *>(weight->data) + offset, {1, size}},
                           {static_cast<int8_t *>(codes->data) + offset, {1, size}},
                           {static_cast<float *>(scales->data) + index, {1}},
                           xsai::Format::q8_tensor) != xsai::Status::success) {
            return false;
        }
    }
    return true;
}

bool ggml_backend_xsai_bind_q8(ggml_tensor * product, ggml_tensor * codes,
                               ggml_tensor * scales, ggml_xsai_q8_format format) {
    using namespace ggml::xsai_backend;
    if (!product || product->op != GGML_OP_MUL_MAT || product->view_src ||
        product->type != GGML_TYPE_F32 || !valid_q8(codes, scales, format) ||
        !device_tensor(codes) || !device_tensor(scales) || !disjoint(codes, scales) ||
        ((product->buffer || product->data) && !device_tensor(product))) {
        return false;
    }
    auto candidate = *product;
    candidate.src[0] = codes;
    candidate.src[2] = scales;
    candidate.op_params[2] = format;
    if (!supports_matmul(&candidate)) {
        return false;
    }
    *product = candidate;
    return true;
}

namespace xsai {
void quantize_prefill_rows(const float *input, int8_t *codes, float *scales) noexcept {
#if defined(AM_XSAI) && defined(__riscv_vector)
    kernel::rvv::quantize_f32_i8(input, codes, scales, int64_t(256 * 1024), 1024);
#else
    for (int64_t row = 0; row < 256; ++row) {
        quantize({const_cast<float *>(input + row * 1024), {1, 1024}},
                 {codes + row * 1024, {1, 1024}},
                 {scales + row, {1}}, Format::q8_tensor);
    }
#endif
}
}
