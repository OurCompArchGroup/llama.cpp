#include "ops.hpp"
#include "ggml-xsai.h"
#include "ggml-impl.h"

#include <xsai/blas.hpp>
#include <xsai/memory/pool.hpp>
#include <xsai/rvv/exp.hpp>
#if defined(AM_XSAI) && defined(__riscv_vector)
#include "matmul.hpp"
#include <xsai/rvv/rope.hpp>
#include "fixed.hpp"
#include "residual.hpp"
#endif

#include <algorithm>
#include <cmath>
#include <cstring>

#if defined(AM_XSAI) && defined(__riscv_vector)
extern "C" void encode_normalized(const float *, int8_t *, float *, uint32_t);
extern "C" void am_activation(int, int);
#endif

namespace ggml::xsai_backend {

using xsai::Status;
using xsai::TensorView;

static bool compact(const ggml_tensor * tensor, ggml_type type) {
    return tensor && tensor->type == type && !ggml_is_empty(tensor) && ggml_is_contiguous(tensor);
}

static bool attention_input(const ggml_tensor * tensor, ggml_type type) {
    return tensor && tensor->type == type && !ggml_is_empty(tensor) && tensor->nb[0] == ggml_type_size(type);
}

static bool supports_attention(const ggml_tensor * op) {
    const auto * query = op->src[0];
    const auto * key = op->src[1];
    const auto * value = op->src[2];
    const auto * mask = op->src[3];
    const auto * sinks = op->src[4];
    const float bias = ggml_get_op_params_f32(op, 1);
    const float softcap = ggml_get_op_params_f32(op, 2);
    const auto mode = ggml_flash_attn_ext_get_mode(op);
    const bool native = mode != GGML_FLASH_ATTN_DEFAULT;
    const auto kv_type = native ? GGML_TYPE_F32 : GGML_TYPE_F16;
    if (!attention_input(query, GGML_TYPE_F32) || !attention_input(key, kv_type) ||
        !attention_input(value, kv_type) || !std::isfinite(ggml_get_op_params_f32(op, 0)) ||
        !std::isfinite(bias) || bias < 0 || (bias > 0 && !mask) || !std::isfinite(softcap) || softcap < 0) {
        return false;
    }
    if (mask && (!compact(mask, GGML_TYPE_F16) || mask->ne[0] != key->ne[1] || mask->ne[1] < query->ne[1] ||
                 query->ne[2] % mask->ne[2] != 0 || query->ne[3] % mask->ne[3] != 0)) {
        return false;
    }
    if (native) {
        const bool raw = mode == GGML_FLASH_ATTN_BINARY_RAW;
        const auto * occupied = op->src[5];
        if (raw && (key->nb[1] % sizeof(float) || value->nb[1] % sizeof(float) ||
                    key->nb[1] / sizeof(float) < size_t(key->ne[0]) ||
                    value->nb[1] / sizeof(float) < size_t(value->ne[0]) ||
                    (occupied && (!mask || !compact(occupied, GGML_TYPE_F32) ||
                                  ggml_nelements(occupied) != key->ne[1])))) {
            return false;
        }
        if ((!raw && mode != GGML_FLASH_ATTN_BF16 && mode != GGML_FLASH_ATTN_BINARY_KV) ||
            query->ne[3] != 1 || query->ne[0] != value->ne[0] || query->ne[0] > 128 ||
            query->ne[1] > INT32_MAX || key->ne[1] > INT32_MAX ||
            ggml_get_op_params_f32(op, 0) <= 0 || bias != 0 || softcap != 0 || sinks ||
            (mask && (mask->ne[2] != 1 || mask->ne[3] != 1)) ||
            ((raw || mode == GGML_FLASH_ATTN_BINARY_KV) && !xsai::BitGemm::supports(xsai::Backend::ame))) {
            return false;
        }
#ifndef __riscv
        return false;
#endif
    }
    if (sinks && (!compact(sinks, GGML_TYPE_F32) || ggml_nelements(sinks) != query->ne[2])) {
        return false;
    }
    return query->ne[0] == key->ne[0] && key->ne[1] == value->ne[1] &&
           key->ne[2] == value->ne[2] && query->ne[2] % key->ne[2] == 0 &&
           query->ne[3] == key->ne[3] && key->ne[3] == value->ne[3] &&
           op->ne[0] == value->ne[0] && op->ne[1] == query->ne[2] &&
           op->ne[2] == query->ne[1] && op->ne[3] == query->ne[3];
}

#if defined(AM_XSAI) && defined(__riscv_vector)
static bool supports_attention_bf16(const ggml_tensor * op) {
    const auto * query = op->src[0];
    const auto * key = op->src[1];
    const auto * value = op->src[2];
    const auto * mask = op->src[3];
    const auto * sinks = op->src[4];
    const float bias = ggml_get_op_params_f32(op, 1);
    const float softcap = ggml_get_op_params_f32(op, 2);
    if (!attention_input(query, GGML_TYPE_BF16) || !attention_input(key, GGML_TYPE_BF16) ||
        !attention_input(value, GGML_TYPE_BF16) || !std::isfinite(ggml_get_op_params_f32(op, 0)) ||
        !std::isfinite(bias) || bias < 0 || (bias > 0 && !mask) || !std::isfinite(softcap) || softcap < 0) {
        return false;
    }
    if (!mask || !compact(mask, GGML_TYPE_F16) || mask->ne[0] != 256 || mask->ne[1] != 256 ||
        mask->ne[2] != 1 || mask->ne[3] != 1 || op->ne[3] != 1 || op->ne[0] != 128 ||
        op->ne[1] != 16 || op->ne[2] != 256 || sinks || bias != 0 || softcap != 0) {
        return false;
    }
    return query->ne[0] == key->ne[0] && key->ne[1] == value->ne[1] &&
           key->ne[2] == value->ne[2] && query->ne[2] % key->ne[2] == 0 &&
           query->ne[3] == key->ne[3] && key->ne[3] == value->ne[3] &&
           op->ne[0] == value->ne[0] && op->ne[1] == query->ne[2] &&
           op->ne[2] == query->ne[1] && op->ne[3] == query->ne[3];
}
#endif

bool supports_op(const ggml_tensor * op) {
    if (op->op == GGML_OP_SET_ROWS) {
        const auto * rows = op->src[0];
        const auto * ids = op->src[1];
        return (compact(op, GGML_TYPE_F16) || compact(op, GGML_TYPE_BF16)) &&
               (compact(rows, GGML_TYPE_F32) || compact(rows, GGML_TYPE_BF16)) &&
               compact(ids, GGML_TYPE_I64) &&
               op->view_src && op->src[2] && op->ne[2] == 1 && op->ne[3] == 1 &&
               rows->ne[0] == op->ne[0] && rows->ne[2] == 1 && rows->ne[3] == 1 &&
               ids->ne[0] == rows->ne[1] && ggml_nrows(ids) == 1;
    }
#if defined(AM_XSAI) && defined(__riscv_vector)
    if (op->op == GGML_OP_ROPE) {
        return compact(op, GGML_TYPE_BF16) && compact(op->src[0], GGML_TYPE_F32) &&
               compact(op->src[1], GGML_TYPE_I32) && op->ne[0] == 128 && op->ne[2] == 256 &&
               op->ne[3] == 1 && (op->ne[1] == 8 || op->ne[1] == 16) &&
               ggml_nelements(op->src[1]) == 256 && !op->src[2] && op->op_params[1] == 128 &&
               op->op_params[2] == GGML_ROPE_TYPE_NEOX && ggml_get_op_params_f32(op, 7) == 0;
    }
#endif
    if (!compact(op, GGML_TYPE_F32)) {
        return false;
    }
    if (op->op == GGML_OP_FLASH_ATTN_EXT) {
        if (supports_attention(op)) {
            return true;
        }
#if defined(AM_XSAI) && defined(__riscv_vector)
        return supports_attention_bf16(op);
#else
        return false;
#endif
    }
    const auto matches = [&](const ggml_tensor * src) {
        return compact(src, GGML_TYPE_F32) && ggml_are_same_shape(src, op);
    };
    if (!matches(op->src[0])) {
        return false;
    }
    switch (op->op) {
        case GGML_OP_ROPE:
            return !op->src[2] && op->ne[3] == 1 && op->ne[0] % 2 == 0 &&
                   compact(op->src[1], GGML_TYPE_I32) && ggml_nelements(op->src[1]) == op->ne[2] &&
                   op->op_params[1] == op->ne[0] && op->op_params[2] == GGML_ROPE_TYPE_NEOX &&
                   ggml_get_op_params_f32(op, 5) > 0 && ggml_get_op_params_f32(op, 7) == 0;
        case GGML_OP_GLU:
            return ggml_get_glu_op(op) == GGML_GLU_OP_SWIGLU && !op->op_params[1] && matches(op->src[1]);
        case GGML_OP_MUL:
            return matches(op->src[1]) || (compact(op->src[1], GGML_TYPE_F32) &&
                   ggml_nelements(op->src[1]) == op->ne[0] && op->src[1]->ne[0] == op->ne[0]);
        case GGML_OP_ADD:
        case GGML_OP_DIV:
            return matches(op->src[1]);
        case GGML_OP_UNARY:
            return ggml_get_unary_op(op) == GGML_UNARY_OP_SILU;
        case GGML_OP_SOFT_MAX:
            if (op->src[1] || op->src[2] || ggml_get_op_params_f32(op, 1) != 0) {
                return false;
            }
            [[fallthrough]];
        case GGML_OP_RMS_NORM: {
            const float param = ggml_get_op_params_f32(op, 0);
            return std::isfinite(param) && param >= 0;
        }
        default:
            return false;
    }
}

struct AttentionInput {
    xsai::memory::Allocation<uint8_t> packed;
    TensorView view;

    explicit AttentionInput(const ggml_tensor * src) {
        const auto * extents = src->ne;
        const xsai::Shape shape{extents[3], extents[2], extents[1], extents[0]};
        const auto type = src->type == GGML_TYPE_F32 ? xsai::DType::fp32() : xsai::DType::fp16();
        const auto * stride = src->nb;
        const size_t unit = stride[0];
        if (stride[1] >= unit * extents[0] && stride[2] >= stride[1] * extents[1] &&
            stride[3] >= stride[2] * extents[2] && stride[1] % unit == 0 &&
            stride[2] % unit == 0 && stride[3] % unit == 0) {
            view = {src->data, shape, type, {stride[3] / unit, stride[2] / unit, stride[1] / unit, 1}};
            return;
        }
        const size_t bytes = extents[0] * src->nb[0];
        packed = xsai::memory::Pool{}.allocate<uint8_t>(shape.elements() * src->nb[0]);
        if (!packed) {
            return;
        }
        auto * dst = packed.data();
        const auto * base = static_cast<const uint8_t *>(src->data);
        for (int64_t batch = 0; batch < extents[3]; ++batch) {
            for (int64_t head = 0; head < extents[2]; ++head) {
                for (int64_t token = 0; token < extents[1]; ++token) {
                    std::memcpy(dst, base + batch * src->nb[3] + head * src->nb[2] + token * src->nb[1], bytes);
                    dst += bytes;
                }
            }
        }
        view = {packed.data(), shape, type};
    }
};

static TensorView attention_head(const ggml_tensor * tensor, int64_t head, bool output = false) {
    const auto tokens = tensor->ne[output ? 2 : 1];
    const auto pitch = tensor->nb[output ? 2 : 1] / tensor->nb[0];
    const auto span = tokens * pitch;
    auto * data = static_cast<char *>(tensor->data) + head * tensor->nb[output ? 1 : 2];
    return {data, {1, 1, tokens, tensor->ne[0]},
            tensor->type == GGML_TYPE_F32 ? xsai::DType::fp32() : xsai::DType::fp16(),
            {span, span, pitch, 1}};
}

#if defined(AM_XSAI) && defined(__riscv_vector)
static bool attention_bf16(ggml_tensor * op) {
    const auto * mask = op->src[3];
    if (!mask || mask->ne[0] != 256 || mask->ne[1] != 256 || mask->ne[2] != 1 || mask->ne[3] != 1 ||
        op->ne[3] != 1 || op->ne[0] != 128 || op->ne[1] != 16 || op->ne[2] != 256 || op->src[4] ||
        ggml_get_op_params_f32(op, 1) != 0 || ggml_get_op_params_f32(op, 2) != 0) {
        return false;
    }
    const auto view = [](const ggml_tensor * tensor) {
        GGML_ASSERT(tensor->type == GGML_TYPE_BF16 && tensor->nb[0] == 2);
        return TensorView(tensor->data, {1, tensor->ne[2], tensor->ne[1], tensor->ne[0]}, xsai::DType::bf16(),
                          {tensor->nb[3] / 2, tensor->nb[2] / 2, tensor->nb[1] / 2, 1});
    };
    xsai::AttentionOptions options;
    options.backend = xsai::Backend::ame;
    options.scale = ggml_get_op_params_f32(op, 0);
    options.mask = {mask->data, {1, 1, 256, 256}, xsai::DType::fp16()};
    TensorView output(op->data, {1, 16, 256, 128}, xsai::DType::fp32(), {524288, 128, 2048, 1});
    return xsai::attention(view(op->src[0]), view(op->src[1]), view(op->src[2]), output, options) == Status::success;
}
#endif

static bool attention(ggml_tensor * op) {
    if (ggml_flash_attn_ext_get_mode(op) != GGML_FLASH_ATTN_DEFAULT) {
        return native_attention(op);
    }
#if defined(AM_XSAI) && defined(__riscv_vector)
    if (op->src[0]->type == GGML_TYPE_BF16) {
        return attention_bf16(op);
    }
#endif
    const auto direct = [](const ggml_tensor * tensor) {
        return tensor->nb[1] % tensor->nb[0] == 0 && tensor->nb[1] / tensor->nb[0] >= size_t(tensor->ne[0]);
    };
    const auto * mask = op->src[3];
    if (op->ne[3] == 1 && !op->src[4] && ggml_get_op_params_f32(op, 1) == 0 &&
        (!mask || (mask->ne[2] == 1 && mask->ne[3] == 1 && mask->ne[1] == op->ne[2])) &&
        direct(op->src[0]) && direct(op->src[1]) && direct(op->src[2])) {
        xsai::AttentionOptions options;
        options.scale = ggml_get_op_params_f32(op, 0);
        options.logit_softcap = ggml_get_op_params_f32(op, 2);
        if (mask) {
            options.mask = attention_head(mask, 0);
        }
        const auto ratio = op->ne[1] / op->src[1]->ne[2];
        for (int64_t head = 0; head < op->ne[1]; ++head) {
            if (xsai::attention(attention_head(op->src[0], head), attention_head(op->src[1], head / ratio),
                                attention_head(op->src[2], head / ratio), attention_head(op, head, true),
                                options) != Status::success) {
                return false;
            }
        }
        return true;
    }
    const AttentionInput query(op->src[0]), key(op->src[1]), value(op->src[2]);
    if (!query.view.valid() || !key.view.valid() || !value.view.valid()) {
        return false;
    }
    const auto channels = op->ne[0], heads = op->ne[1], tokens = op->ne[2], batches = op->ne[3];
    xsai::AttentionOptions options;
    options.scale = ggml_get_op_params_f32(op, 0);
    options.max_bias = ggml_get_op_params_f32(op, 1);
    options.logit_softcap = ggml_get_op_params_f32(op, 2);
    if (const auto * mask = op->src[3]) {
        options.mask = {mask->data, {mask->ne[3], mask->ne[2], tokens, mask->ne[0]}, xsai::DType::fp16(),
                        {mask->nb[3] / 2, mask->nb[2] / 2, mask->nb[1] / 2, 1}};
    }
    if (const auto * sinks = op->src[4]) {
        options.sinks = {sinks->data, {heads}, xsai::DType::fp32()};
    }
    xsai::memory::Allocation<float> scratch;
    auto * dst = static_cast<float *>(op->data);
    if (tokens > 1 && heads > 1) {
        scratch = xsai::memory::Pool{}.allocate<float>(ggml_nelements(op));
        if (!scratch) {
            return false;
        }
    }
    const TensorView output(scratch ? scratch.data() : dst, {batches, heads, tokens, channels});
    if (xsai::attention(query.view, key.view, value.view, output, options) != Status::success) {
        return false;
    }
    if (scratch) {
        for (int64_t batch = 0; batch < batches; ++batch) {
            for (int64_t token = 0; token < tokens; ++token) {
                for (int64_t head = 0; head < heads; ++head) {
                    const auto row = (batch * heads + head) * tokens + token;
                    std::copy_n(scratch.data() + row * channels, channels, dst);
                    dst += channels;
                }
            }
        }
    }
    return true;
}

static bool normalize(ggml_tensor * op, const TensorView & input, const TensorView & output, float * weight = nullptr) {
    const auto width = op->ne[0];
    const float param = ggml_get_op_params_f32(op, 0);
    xsai::memory::Pool pool;
    const bool rms = op->op == GGML_OP_RMS_NORM;
    const bool inplace = input.data() == output.data();
    xsai::memory::Allocation<float> scratch;
    if (inplace) {
        scratch = pool.allocate<float>(rms ? width : ggml_nelements(op));
        if (!scratch) {
            return false;
        }
    }
    if (!rms) {
        const auto dst = inplace ? TensorView(scratch.data(), output.shape()) : output;
        if (xsai::softmax(input, dst, {.scale = param}) != Status::success) {
            return false;
        }
        if (inplace) {
            std::memcpy(output.data(), scratch.data(), scratch.bytes());
        }
        return true;
    }
    xsai::memory::Allocation<float> unit;
    if (!weight) {
        unit = pool.allocate<float>(width);
        if (!unit) {
            return false;
        }
        std::fill_n(unit.data(), width, 1.f);
        weight = unit.data();
    }
    const TensorView gamma(weight, {width});
    for (int64_t offset = 0; offset < ggml_nelements(op); offset += width) {
        const TensorView row(input.data<float>() + offset, {width});
        auto * dst = output.data<float>() + offset;
        const TensorView result(inplace ? scratch.data() : dst, {width});
        if (xsai::rms_norm(row, gamma, result, param) != Status::success) {
            return false;
        }
        if (inplace) {
            std::memcpy(dst, scratch.data(), scratch.bytes());
        }
    }
    return true;
}

#ifndef __riscv_vector
static float swiglu_value(float gate, float up) {
    return gate / (1.f + std::exp(-gate)) * up;
}
#endif

}

#if defined(AM_XSAI) && defined(__riscv_vector)
#include "normloop/pair.hpp"
#include "normloop/batch.hpp"
#endif

namespace ggml::xsai_backend {

bool weighted_norm(ggml_tensor * norm, ggml_tensor * mul) {
#if defined(AM_XSAI) && defined(__riscv_vector)
    if (batch_eligible(norm, mul)) {
        return batch_rms(norm, mul);
    }
#endif
    const xsai::Shape shape{ggml_nrows(norm), norm->ne[0]};
    return normalize(norm, {norm->src[0]->data, shape, xsai::DType::fp32()},
                     {mul->data, shape, xsai::DType::fp32()}, static_cast<float *>(mul->src[1]->data));
}

#if defined(AM_XSAI) && defined(__riscv_vector)
static void normalize_encode(const float *input, const float *weight, float *output, float epsilon,
                             int8_t *codes, float *scales, const float *sums) {
    constexpr size_t width = 1024;
    constexpr size_t lanes = 32;
    float top_sum;
    volatile float bottom_sum;
    if (sums) {
        top_sum = sums[0];
        bottom_sum = sums[1];
    } else {
        const auto first = __riscv_vle32_v_f32m8(input, lanes);
        const auto second = __riscv_vle32_v_f32m8(input + width, lanes);
        auto top = __riscv_vfmul_vv_f32m8(first, first, lanes);
        auto bottom = __riscv_vfmul_vv_f32m8(second, second, lanes);
    #pragma clang loop unroll(disable)
        for (size_t offset = lanes; offset < width; offset += lanes) {
            const auto left = __riscv_vle32_v_f32m8(input + offset, lanes);
            const auto right = __riscv_vle32_v_f32m8(input + width + offset, lanes);
            top = __riscv_vfmacc_vv_f32m8(top, left, left, lanes);
            bottom = __riscv_vfmacc_vv_f32m8(bottom, right, right, lanes);
        }
        const auto reduce = [](vfloat32m8_t squares) {
            const auto zero = __riscv_vfmv_v_f_f32m1(0.f, 1);
            const auto sum = __riscv_vfredusum_vs_f32m8_f32m1(squares, zero, lanes);
            return __riscv_vfmv_f_s_f32m1_f32(sum);
        };
        top_sum = reduce(top);
        bottom_sum = reduce(bottom);
    }
    const float upper = 1.f / __builtin_sqrtf(top_sum / 1024.f + epsilon);
    const float lower = 1.f / __builtin_sqrtf(bottom_sum / 1024.f + epsilon);
#include "store.inc"

bool add_with_squares(ggml_tensor *op, ggml_tensor *norm, ggml_tensor *mul, float *sums) {
    if (!batch_eligible(norm, mul) || !disjoint(op, mul->src[1])) {
        return false;
    }
    for (const auto *input : {op->src[0], op->src[1]}) {
        if (!compact(input, GGML_TYPE_F32) || !input->data || !ggml_are_same_shape(input, op) ||
            (op->data != input->data && !disjoint(op, input))) {
            return false;
        }
    }
    return residual_squares(static_cast<const float *>(op->src[0]->data),
                            static_cast<const float *>(op->src[1]->data),
                            static_cast<float *>(op->data), sums);
}

bool prepare_normalized(ggml_tensor *norm, ggml_tensor *mul, ActivationCache &activation, const float *sums) {
    if (!batch_eligible(norm, mul) || mul->ne[1] != 256 || __riscv_vsetvlmax_e32m8() != 32 ||
        __builtin_flt_rounds() != 1) {
        return false;
    }
    xsai::memory::Pool pool;
    auto codes = pool.allocate<int8_t>(256 * 1024);
    auto scales = pool.allocate<float>(256);
    if (!codes || !scales) {
        return false;
    }
    const auto *src = static_cast<const float *>(norm->src[0]->data);
    const auto *weight = static_cast<const float *>(mul->src[1]->data);
    auto *dst = static_cast<float *>(mul->data);
    const auto epsilon = ggml_get_op_params_f32(norm, 0);
    for (int offset = 0; offset < 256 * 1024; offset += 2048) {
        normalize_encode(src + offset, weight, dst + offset, epsilon, codes.data() + offset,
                         scales.data() + offset / 1024, sums ? sums + offset / 1024 : nullptr);
    }
    activation.codes = std::move(codes);
    activation.scales = std::move(scales);
    activation.source = mul;
    activation.format = GGML_XSAI_Q8_CHANNEL;
    activation.used = false;
    am_activation(0, 0);
    return true;
}
#endif

bool swiglu(const ggml_tensor * op, int64_t offset, int64_t count, float * dst) {
    const TensorView gate(static_cast<float *>(op->src[0]->data) + offset, {count});
    const TensorView up(static_cast<float *>(op->src[1]->data) + offset, {count});
#ifdef __riscv_vector
    for (int64_t start = 0; start < count;) {
        const size_t vl = __riscv_vsetvl_e32m8(count - start);
        const auto input = __riscv_vle32_v_f32m8(gate.data<float>() + start, vl);
        const auto exponential = xsai::rvv::exp_approx(__riscv_vfneg_v_f32m8(input, vl), vl);
        const auto silu = __riscv_vfdiv_vv_f32m8(input, __riscv_vfadd_vf_f32m8(exponential, 1.f, vl), vl);
        const auto factor = __riscv_vle32_v_f32m8(up.data<float>() + start, vl);
        __riscv_vse32_v_f32m8(dst + start, __riscv_vfmul_vv_f32m8(silu, factor, vl), vl);
        start += vl;
    }
#else
    for (int64_t index = 0; index < count; ++index) {
        dst[index] = swiglu_value(gate.data<float>()[index], up.data<float>()[index]);
    }
#endif
    return true;
}

#ifdef GGML_XSAI_FUSED_Q8
void quantize_swiglu(const ggml_tensor * op, int64_t width, int8_t * codes, float * scales) {
    const auto * gate = static_cast<const float *>(op->src[0]->data);
    const auto * up = static_cast<const float *>(op->src[1]->data);
    const int64_t total = ggml_nelements(op);
    for (int64_t begin = 0; begin < total; begin += width) {
        float peak = 0;
#ifdef __riscv_vector
        const auto evaluate = [&](int64_t index, size_t vl) {
            const auto input = __riscv_vle32_v_f32m8(gate + index, vl);
            const auto exponential = xsai::rvv::exp_approx(__riscv_vfneg_v_f32m8(input, vl), vl);
            const auto silu = __riscv_vfdiv_vv_f32m8(input, __riscv_vfadd_vf_f32m8(exponential, 1.f, vl), vl);
            return __riscv_vfmul_vv_f32m8(silu, __riscv_vle32_v_f32m8(up + index, vl), vl);
        };
        auto maximum = __riscv_vfmv_v_f_f32m1(0.f, 1);
        for (int64_t index = begin; index < begin + width;) {
            const size_t vl = __riscv_vsetvl_e32m8(begin + width - index);
            maximum = __riscv_vfredmax_vs_f32m8_f32m1(__riscv_vfabs_v_f32m8(evaluate(index, vl), vl), maximum, vl);
            index += vl;
        }
        peak = __riscv_vfmv_f_s_f32m1_f32(maximum);
#else
        const auto evaluate = [&](int64_t index) {
            return swiglu_value(gate[index], up[index]);
        };
        for (int64_t index = begin; index < begin + width; ++index) {
            peak = std::max(peak, std::abs(evaluate(index)));
        }
#endif
        const float scale = peak / 127.f;
        scales[begin / width] = scale;
        const float inverse = scale > 0 ? 1.f / scale : 0.f;
#ifdef __riscv_vector
        for (int64_t index = begin; index < begin + width;) {
            const size_t vl = __riscv_vsetvl_e32m8(begin + width - index);
            const auto values = __riscv_vfmul_vf_f32m8(evaluate(index, vl), inverse, vl);
            const auto rounded = __riscv_vfncvt_x_f_w_i16m4_rm(values, __RISCV_FRM_RMM, vl);
            __riscv_vse8_v_i8m2(codes + index, __riscv_vncvt_x_x_w_i8m2(rounded, vl), vl);
            index += vl;
        }
#else
        for (int64_t index = begin; index < begin + width; ++index) {
            codes[index] = int8_t(std::round(evaluate(index) * inverse));
        }
#endif
    }
}
#endif

static bool rope(ggml_tensor * op) {
    const int64_t width = op->ne[0], half = width / 2;
    const float step = std::pow(ggml_get_op_params_f32(op, 5), -2.f / width);
    const float scale = ggml_get_op_params_f32(op, 6), magnitude = ggml_get_op_params_f32(op, 8);
    const auto * positions = static_cast<const int32_t *>(op->src[1]->data);
    auto cache = xsai::memory::Pool{}.allocate<float>(width);
    if (!cache) {
        return false;
    }
    for (int64_t token = 0; token < op->ne[2]; ++token) {
        float theta = positions[token];
        for (int64_t channel = 0; channel < half; ++channel) {
            cache[channel] = std::cos(theta * scale) * magnitude;
            cache[channel + half] = std::sin(theta * scale) * magnitude;
            theta *= step;
        }
        for (int64_t head = 0; head < op->ne[1]; ++head) {
            const auto offset = (token * op->ne[1] + head) * width;
            const auto * src = static_cast<const float *>(op->src[0]->data) + offset;
            auto * dst = static_cast<float *>(op->data) + offset;
            for (int64_t channel = 0; channel < half; ++channel) {
                const float left = src[channel], right = src[channel + half];
                dst[channel] = left * cache[channel] - right * cache[channel + half];
                dst[channel + half] = left * cache[channel + half] + right * cache[channel];
            }
        }
    }
    return true;
}

#if defined(AM_XSAI) && defined(__riscv_vector)
bool rotate_qk(ggml_tensor * norm, ggml_tensor * mul, ggml_tensor * rope) {
    if (norm && (mul->src[0] != norm || rope->src[0] != mul || ggml_nelements(mul->src[1]) != 128 ||
        !ggml_are_same_shape(norm, rope) || !ggml_is_contiguous(norm->src[0]))) {
        return false;
    }
    static struct {
        float base, scale, magnitude;
        int32_t positions[256];
        float cosine[256][64], sine[256][64];
    } table;
    const auto * positions = static_cast<const int32_t *>(rope->src[1]->data);
    const auto base = ggml_get_op_params_f32(rope, 5);
    const auto scale = ggml_get_op_params_f32(rope, 6);
    const auto magnitude = ggml_get_op_params_f32(rope, 8);
    if (!(base > 0)) {
        return false;
    }
    unsigned changed = 0;
    for (int token = 0; token < 256; ++token) {
        changed |= unsigned(positions[token]) ^ unsigned(table.positions[token]);
    }
    if (base != table.base || scale != table.scale || magnitude != table.magnitude || changed) {
        table.base = base;
        table.scale = scale;
        table.magnitude = magnitude;
        std::memcpy(table.positions, positions, sizeof table.positions);
        const auto step = std::pow(base, -1.f / 64);
        for (int token = 0; token < 256; ++token) {
            float angle = positions[token];
            for (int lane = 0; lane < 64; ++lane) {
                table.cosine[token][lane] = std::cos(angle * scale) * magnitude;
                table.sine[token][lane] = std::sin(angle * scale) * magnitude;
                angle *= step;
            }
        }
    }
    auto * dst = static_cast<uint16_t *>(rope->data);
    const auto * input = norm ? norm->src[0] : rope->src[0];
    auto * src = static_cast<const float *>(input->data);
    auto * gamma = norm ? static_cast<const float *>(mul->src[1]->data) : nullptr;
    auto heads = rope->ne[1];
    xsai::memory::Allocation<uint16_t> temporary;
    const auto overlaps = [rope](const ggml_tensor * tensor) {
        const auto left = reinterpret_cast<uintptr_t>(tensor->data);
        const auto right = reinterpret_cast<uintptr_t>(rope->data);
        return left < right + ggml_nbytes(rope) && right < left + ggml_nbytes(tensor);
    };
    const bool compress = norm && heads == 16 && input->data == rope->data &&
                          input->type == GGML_TYPE_F32 && rope->type == GGML_TYPE_BF16 &&
                          ggml_is_contiguous(rope) && ggml_nelements(input) == 256 * 16 * 128 &&
                          ggml_are_same_shape(input, rope) && !overlaps(mul->src[1]);
    if (overlaps(input) || (norm && overlaps(mul->src[1]))) {
        temporary = xsai::memory::Pool{}.allocate<uint16_t>(compress ? 16 * 128 : ggml_nelements(rope));
        if (!temporary) {
            return false;
        }
        if (!compress) {
            dst = temporary.data();
        }
    }
    for (int token = 0; token < 256; ++token) {
        const auto offset = token * heads * 128;
        if (!norm) {
            for (int head = 0; head < heads; ++head) {
                const auto base = offset + head * 128;
                xsai::rvv::rope_split(src + base, table.cosine[token], table.sine[token], dst + base, 64);
            }
            continue;
        }
        auto * output = compress && token == 0 ? temporary.data() : dst + offset;
        xsai::rvv::fixed_normalize(src + offset, gamma, ggml_get_op_params_f32(norm, 0),
                                   table.cosine[token], table.sine[token], output, heads, 64);
    }
    if (temporary) {
        std::memcpy(rope->data, temporary.data(), compress ? 16 * 128 * sizeof(uint16_t) : ggml_nbytes(rope));
    }
    return true;
}
#endif

bool compute_op(ggml_tensor * op) {
    if (op->op == GGML_OP_SET_ROWS) {
        const auto * ids = static_cast<const int64_t *>(op->src[1]->data);
        const auto width = op->ne[0];
        for (int64_t row = 0; row < op->src[0]->ne[1]; ++row) {
            if (ids[row] < 0 || ids[row] >= op->ne[1]) {
                return false;
            }
        }
        for (int64_t row = 0; row < op->src[0]->ne[1]; ++row) {
            auto * dst = static_cast<uint16_t *>(op->data) + ids[row] * width;
            if (op->src[0]->type == GGML_TYPE_BF16) {
                std::memcpy(dst, static_cast<const uint16_t *>(op->src[0]->data) + row * width, width * 2);
            } else {
#if defined(AM_XSAI) && defined(__riscv_vector)
                xsai::rvv::store_bf16(dst, static_cast<const float *>(op->src[0]->data) + row * width, width);
#else
                ggml_fp32_to_fp16_row(static_cast<float *>(op->src[0]->data) + row * width,
                                      static_cast<ggml_fp16_t *>(op->data) + ids[row] * width, width);
#endif
            }
        }
        return true;
    }
    if (op->op == GGML_OP_ROPE) {
#if defined(AM_XSAI) && defined(__riscv_vector)
        if (op->type == GGML_TYPE_BF16) {
            return rotate_qk(nullptr, nullptr, op);
        }
#endif
        return rope(op);
    }
    if (op->op == GGML_OP_GLU) {
        return swiglu(op, 0, ggml_nelements(op), static_cast<float *>(op->data));
    }
    if (op->op == GGML_OP_FLASH_ATTN_EXT) {
        return attention(op);
    }
    const xsai::Shape shape{ggml_nrows(op), op->ne[0]};
    const TensorView input(op->src[0]->data, shape, xsai::DType::fp32());
    const TensorView output(op->data, shape, xsai::DType::fp32());
    if (op->op == GGML_OP_UNARY) {
        return xsai::silu(input, output) == Status::success;
    }
    if (op->op == GGML_OP_RMS_NORM || op->op == GGML_OP_SOFT_MAX) {
        return normalize(op, input, output);
    }
    if (op->op == GGML_OP_MUL && !ggml_are_same_shape(op->src[1], op)) {
        const auto * weight = static_cast<const float *>(op->src[1]->data);
        for (int64_t offset = 0; offset < ggml_nelements(op); offset += op->ne[0]) {
            for (int64_t channel = 0; channel < op->ne[0]; ++channel) {
                output.data<float>()[offset + channel] = input.data<float>()[offset + channel] * weight[channel];
            }
        }
        return true;
    }
    const TensorView other(op->src[1]->data, shape, xsai::DType::fp32());
    switch (op->op) {
        case GGML_OP_ADD: return xsai::add(input, other, output) == Status::success;
        case GGML_OP_MUL: return xsai::mul(input, other, output) == Status::success;
        case GGML_OP_DIV: return xsai::div(input, other, output) == Status::success;
        default: return false;
    }
}

}
