#include "matmul.hpp"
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

bool supports_matmul(const ggml_tensor * op) {
    const auto * weight = op->src[0];
    const auto * input = op->src[1];
    if (!matrix(weight) || !matrix(input) || !matrix(op) || input->type != GGML_TYPE_F32 ||
        op->type != GGML_TYPE_F32 || weight->ne[0] != input->ne[0] ||
        weight->ne[1] != op->ne[0] || input->ne[1] != op->ne[1]) {
        return false;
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

static std::mutex cache_mutex;
static std::list<Entry> cache;

void invalidate(ggml_backend_buffer_t buffer) {
    std::lock_guard lock(cache_mutex);
    cache.remove_if([buffer](const Entry & entry) { return entry.buffer == buffer; });
}

void clear_weight_cache() {
    std::lock_guard lock(cache_mutex);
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

template<class Weight>
static bool run_gemm(const xsai::TensorView & input, const Weight & weight,
                     const xsai::TensorView & output, const ggml_tensor * activation = nullptr,
                     [[maybe_unused]] bool direct_glu = false) {
#ifndef AM_XSAI
    if (!activation) {
        auto status = xsai::gemm(input, weight, output);
        if (status == xsai::Status::out_of_memory) {
            clear_weight_cache();
            status = xsai::gemm(input, weight, output);
        }
        return status == xsai::Status::success;
    }
#endif
    xsai::Gemm gemm_operator(input, weight, output);
    if (gemm_operator.status() == xsai::Status::out_of_memory) {
        clear_weight_cache();
        gemm_operator = xsai::Gemm(input, weight, output);
    }
    if (!gemm_operator) {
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

bool matmul(ggml_tensor * op, const ggml_tensor * activation) {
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
        return run_gemm(input, xsai::TensorView(weight->data, {depth, columns}, xsai::DType::bf16(), layout), output);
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
