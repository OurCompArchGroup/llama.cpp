#include "ggml-cpp.h"
#include "ggml-xsai.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <vector>

static void test_product(ggml_backend_t device, ggml_backend_t cpu, ggml_type type, int tokens,
                         const char * name = nullptr) {
    constexpr int depth = 64;
    constexpr int columns = 128;
    ggml_context_ptr weights(ggml_init({ 4096, nullptr, true }));
    auto * weight = ggml_new_tensor_2d(weights.get(), type, depth, columns);
    if (name) {
        ggml_set_name(weight, name);
    }
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(weights.get(), device));
    GGML_ASSERT(buffer);
    ggml_backend_buffer_set_usage(buffer.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    ggml_context_ptr ctx(ggml_init({ 1 << 20, nullptr, true }));
    auto * input = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, depth, tokens);
    ggml_set_input(input);
    auto * product = ggml_mul_mat(ctx.get(), weight, input);
    ggml_set_output(product);
    auto * result = ggml_sqr(ctx.get(), product);
    GGML_ASSERT(ggml_backend_supports_op(device, product));
    GGML_ASSERT(!ggml_backend_supports_op(device, result));
    auto * graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, result);
    ggml_backend_t backends[] = { device, cpu };
    ggml_backend_sched_ptr scheduler(ggml_backend_sched_new(backends, nullptr, 2, GGML_DEFAULT_GRAPH_SIZE, false, true));
    GGML_ASSERT(ggml_backend_sched_alloc_graph(scheduler.get(), graph));
    GGML_ASSERT(ggml_backend_sched_get_tensor_backend(scheduler.get(), product) == device);
    GGML_ASSERT(ggml_backend_sched_get_tensor_backend(scheduler.get(), result) == cpu);

    std::vector<float> activations(depth * tokens);
    for (int token = 0; token < tokens; ++token) {
        for (int channel = 0; channel < depth; ++channel) {
            activations[token * depth + channel] = float(1 + token % 3);
        }
    }
    std::vector<float> values(depth * columns);
    std::vector<uint8_t> encoded(ggml_nbytes(weight));
    std::vector<float> actual(columns * tokens);
    std::vector<float> products(columns * tokens);
    for (int pass = 0; pass < 3; ++pass) {
        ggml_backend_tensor_set(input, activations.data(), 0, ggml_nbytes(input));
        const int factor = pass < 2 ? 1 : 2;
        if (pass != 1) {
            for (int col = 0; col < columns; ++col) {
                for (int channel = 0; channel < depth; ++channel) {
                    const float sign = col % 3 == 0 ? -1.f : 1.f;
                    values[col * depth + channel] = float(factor * (1 + col % 2) * (1 + channel / 32)) *
                                                  (channel % 32 < 16 ? sign : 0.5f);
                }
            }
            GGML_ASSERT(ggml_quantize_chunk(type, values.data(), encoded.data(), 0, columns, depth, nullptr) == encoded.size());
            ggml_backend_tensor_set(weight, encoded.data(), 0, encoded.size());
        }
        GGML_ASSERT(ggml_backend_sched_graph_compute(scheduler.get(), graph) == GGML_STATUS_SUCCESS);
        ggml_backend_tensor_get(product, products.data(), 0, ggml_nbytes(product));
        ggml_backend_tensor_get(result, actual.data(), 0, ggml_nbytes(result));
        for (int token = 0; token < tokens; ++token) {
            for (int col = 0; col < columns; ++col) {
                const float sign = col % 3 == 0 ? -1.f : 1.f;
                const float half = type == GGML_TYPE_Q8_0 ? 64.f / 127.f : 0.5f;
                const float dot = float(48 * factor * (1 + token % 3) * (1 + col % 2)) * (sign + half);
                const float expected = dot * dot;
                GGML_ASSERT(std::abs(products[token * columns + col] - dot) < 0.001f * std::abs(dot));
                const float got = actual[token * columns + col];
                if (!(std::abs(got - expected) < 0.002f * expected)) {
                    GGML_ABORT("%s tokens=%d pass=%d [%d,%d]: expected %g, got %g",
                               ggml_type_name(type), tokens, pass, token, col, expected, got);
                }
            }
        }
    }
    std::printf("%s tokens=%d: XSAI MUL_MAT -> CPU SQR, reuse and weight replacement passed\n",
                ggml_type_name(type), tokens);
}

static void test_bitvla_small_m(ggml_backend_t device, ggml_backend_t cpu) {
    bool enabled = false;
#ifdef __riscv
    const char * mode = std::getenv("BITVLA_SMALL_M_BF16");
    enabled = mode && std::strcmp(mode, "ame") == 0;
#endif
    struct Trace {
        ggml_log_callback previous;
        void * user_data;
        bool expect_ame;
        int seen;
    };
    auto check = [&](const char * name, int rows, bool eligible) {
        Trace trace{};
        trace.expect_ame = enabled && eligible;
        ggml_log_get(&trace.previous, &trace.user_data);
        ggml_log_set([](ggml_log_level level, const char * msg, void * data) {
            auto & record = *static_cast<Trace *>(data);
            if (std::strstr(msg, "XSAI_BF16 path=")) {
                GGML_ASSERT(std::strstr(msg, record.expect_ame ? "path=ame " : "path=scalar "));
                GGML_ASSERT(std::strstr(msg, record.expect_ame ? "tile=128 " : "tile=0 "));
                ++record.seen;
            }
            record.previous(level, msg, record.user_data);
        }, &trace);
        test_product(device, cpu, GGML_TYPE_BF16, rows, name);
        ggml_log_set(trace.previous, trace.user_data);
        if (std::getenv("GGML_XSAI_BIT_TRACE")) {
            GGML_ASSERT(trace.seen == 3);
        }
    };
    check("proprio_projector.fc2.weight", 1, true);
    check("action_head.model.fc1.weight", 8, true);
    check("action_head.model.mlp_resnet_blocks.0.ffn.1.weight", 8, true);
    check("action_head.model.mlp_resnet_blocks.1.ffn.1.weight", 8, true);
    check("proprio_projector.fc1.weight", 1, false);
    check("action_head.model.fc2.weight", 8, false);
    check("action_head.model.fc1.weight", 1, false);
}

static void test_scaled_dispatch(ggml_backend_t device, ggml_backend_t cpu, ggml_xsai_q8_format format) {
    constexpr int width = 64, tokens = 256;
    const auto reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(device));
    const auto bind = reinterpret_cast<decltype(&ggml_backend_xsai_bind_q8)>(
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_xsai_bind_q8"));
    ggml_context_ptr weights(ggml_init({4096, nullptr, true}));
    auto * codes = ggml_new_tensor_2d(weights.get(), GGML_TYPE_I8, width, width);
    auto * scales = ggml_new_tensor_1d(weights.get(), GGML_TYPE_F32, format == GGML_XSAI_Q8_CHANNEL ? width : 1);
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(weights.get(), device));
    GGML_ASSERT(bind && buffer);
    ggml_backend_buffer_set_usage(buffer.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    std::vector<int8_t> data(width * width, 1);
    std::vector<float> factors(width, 0.5f);
    ggml_backend_tensor_set(codes, data.data(), 0, ggml_nbytes(codes));
    ggml_backend_tensor_set(scales, factors.data(), 0, ggml_nbytes(scales));
    for (bool preallocate : {true, false}) {
        ggml_context_ptr ctx(ggml_init({1 << 20, nullptr, true}));
        auto * input = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, width, tokens);
        auto * product = ggml_mul_mat(ctx.get(), codes, input);
        ggml_set_input(input);
        ggml_set_output(product);
        GGML_ASSERT(!ggml_backend_supports_op(cpu, product));
        if (preallocate) {
            ggml_backend_buffer_ptr output(ggml_backend_alloc_ctx_tensors(ctx.get(), cpu));
            GGML_ASSERT(output && !bind(product, codes, scales, format));
            GGML_ASSERT(product->src[0] == codes && !product->src[2] && !product->op_params[2]);
            continue;
        }
        auto invalid = *scales;
        invalid.data = codes->data;
        GGML_ASSERT(!bind(product, codes, &invalid, format));
        invalid.data = static_cast<char *>(scales->data) + 1;
        GGML_ASSERT(!bind(product, codes, &invalid, format));
        invalid.data = static_cast<char *>(ggml_backend_buffer_get_base(buffer.get())) + ggml_backend_buffer_get_size(buffer.get());
        GGML_ASSERT(!bind(product, codes, &invalid, format));
        GGML_ASSERT(!product->src[2] && bind(product, codes, scales, format));
        GGML_ASSERT(!ggml_backend_supports_op(cpu, product) && ggml_backend_supports_op(device, product));
        auto * graph = ggml_new_graph(ctx.get());
        ggml_build_forward_expand(graph, product);
        ggml_backend_t backends[] = {device, cpu};
        ggml_backend_sched_ptr scheduler(ggml_backend_sched_new(backends, nullptr, 2, GGML_DEFAULT_GRAPH_SIZE, false, true));
        GGML_ASSERT(ggml_backend_sched_alloc_graph(scheduler.get(), graph));
        GGML_ASSERT(ggml_backend_sched_get_tensor_backend(scheduler.get(), product) == device);
        std::vector<float> values(tokens * width, 2.f);
        ggml_backend_tensor_set(input, values.data(), 0, ggml_nbytes(input));
        GGML_ASSERT(ggml_backend_sched_graph_compute(scheduler.get(), graph) == GGML_STATUS_SUCCESS);
        ggml_backend_tensor_get(product, values.data(), 0, ggml_nbytes(product));
        for (float value : values) {
            GGML_ASSERT(std::abs(value - width) < 0.001f);
        }
    }
    std::printf("XSAI scaled I8 dispatch format=%d passed\n", int(format));
}

static void test_shared_projections(ggml_backend_t device) {
    constexpr int width = 128, tokens = 256;
    ggml_context_ptr ctx(ggml_init({1 << 20, nullptr, true}));
    auto * input = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, width, tokens);
    ggml_tensor * products[3];
    for (auto & product : products) {
        auto * codes = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I8, width, width);
        product = ggml_mul_mat(ctx.get(), codes, input);
        ggml_set_output(product);
    }
    auto * scales = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, width);
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), device));
    const auto reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(device));
    const auto bind = reinterpret_cast<decltype(&ggml_backend_xsai_bind_q8)>(
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_xsai_bind_q8"));
    GGML_ASSERT(buffer && bind);
    std::vector<float> factors(width);
    for (int index = 0; index < width; ++index) {
        factors[index] = 0.25f * (1 + index % 3);
    }
    ggml_backend_tensor_set(scales, factors.data(), 0, ggml_nbytes(scales));
    auto * graph = ggml_new_graph(ctx.get());
    for (int branch = 0; branch < 3; ++branch) {
        auto * product = products[branch];
        auto * codes = product->src[0];
        ggml_format_name(codes, "projection.%d", branch);
        std::vector<int8_t> weights(width * width, 0);
        for (int col = 0; col < width; ++col) {
            weights[col * width + col] = branch + 1;
        }
        ggml_backend_tensor_set(codes, weights.data(), 0, ggml_nbytes(codes));
        GGML_ASSERT(bind(product, codes, scales, GGML_XSAI_Q8_CHANNEL));
        ggml_build_forward_expand(graph, product);
    }
    std::vector<float> values(tokens * width), actual(tokens * width);
    for (float multiplier : {1.f, -2.f}) {
        for (int index = 0; index < tokens * width; ++index) {
            values[index] = multiplier * (index % 2 ? 1 : -1) * (index / width % 5);
        }
        ggml_backend_tensor_set(input, values.data(), 0, ggml_nbytes(input));
        GGML_ASSERT(ggml_backend_graph_compute(device, graph) == GGML_STATUS_SUCCESS);
        for (int branch = 0; branch < 3; ++branch) {
            ggml_backend_tensor_get(products[branch], actual.data(), 0, ggml_nbytes(products[branch]));
            for (int index = 0; index < tokens * width; ++index) {
                const float expected = values[index] * (branch + 1) * factors[index % width];
                GGML_ASSERT(std::abs(actual[index] - expected) < 0.0001f);
            }
        }
    }
    std::puts("XSAI pp256 shared projections, two inputs passed");
}

static void test_scaled_product(ggml_backend_t device, ggml_xsai_q8_format format, bool expose) {
    constexpr int tokens = 256, depth = 64, columns = 128;
    const bool channel = format == GGML_XSAI_Q8_CHANNEL;
    ggml_context_ptr ctx(ggml_init({ 1 << 20, nullptr, true }));
    auto * gate = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, depth, tokens);
    auto * up = ggml_dup_tensor(ctx.get(), gate);
    auto * activation = ggml_swiglu_split(ctx.get(), gate, up);
    if (expose) {
        ggml_set_output(activation);
    }
    auto * codes = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I8, depth, columns);
    auto * source = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, depth, columns);
    auto * scales = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, channel ? columns : 1);
    auto * product = ggml_mul_mat(ctx.get(), codes, activation);
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), device));
    GGML_ASSERT(buffer && !ggml_backend_supports_op(device, product));
    const auto reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(device));
    const auto bind = reinterpret_cast<decltype(&ggml_backend_xsai_bind_q8)>(
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_xsai_bind_q8"));
    const auto quantize = reinterpret_cast<decltype(&ggml_backend_xsai_quantize_q8)>(
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_xsai_quantize_q8"));
    GGML_ASSERT(bind && !bind(product, codes, scales, channel ? GGML_XSAI_Q8_TENSOR : GGML_XSAI_Q8_CHANNEL));
    GGML_ASSERT(!product->src[2] && bind(product, codes, scales, format) && ggml_backend_supports_op(device, product));
    auto * graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, product);
    std::vector<float> values(depth * tokens, 2.f);
    ggml_backend_tensor_set(gate, values.data(), 0, ggml_nbytes(gate));
    for (int token = 0; token < tokens; ++token) {
        for (int inner = 0; inner < depth; ++inner) {
            values[token * depth + inner] = (inner % 2 ? -1.f : 1.f) * float(token % 5);
        }
    }
    ggml_backend_tensor_set(up, values.data(), 0, ggml_nbytes(up));
    std::vector<float> weights(columns * depth);
    std::vector<float> gamma(channel ? columns : 1, 0.25f);
    for (int col = 0; col < columns; ++col) {
        if (channel) {
            gamma[col] *= 1 + col % 3;
        }
        for (int inner = 0; inner < depth; ++inner) {
            weights[col * depth + inner] = (inner % 2 ? -1 : 1) * (col % 7 - 3) * gamma[channel ? col : 0];
        }
    }
    ggml_backend_tensor_set(source, weights.data(), 0, ggml_nbytes(source));
    GGML_ASSERT(quantize && quantize(source, codes, scales, format));
    std::vector<float> actual_scales(gamma.size());
    ggml_backend_tensor_get(scales, actual_scales.data(), 0, ggml_nbytes(scales));
    for (size_t index = 0; index < gamma.size(); ++index) {
        const float peak = channel ? std::abs(weights[index * depth]) : 0.75f;
        GGML_ASSERT(std::abs(actual_scales[index] - peak / 127.f) < 1e-7f);
    }
    GGML_ASSERT(ggml_backend_graph_compute(device, graph) == GGML_STATUS_SUCCESS);
    std::vector<float> actual(tokens * columns);
    ggml_backend_tensor_get(product, actual.data(), 0, ggml_nbytes(product));
    if (expose) {
        ggml_backend_tensor_get(activation, values.data(), 0, ggml_nbytes(activation));
    }
    const float silu = 2.f / (1.f + std::exp(-2.f));
    for (int token = 0; token < tokens; ++token) {
        const float factor = float(token % 5);
        if (expose) {
            GGML_ASSERT(std::abs(values[token * depth] - factor * silu) < 0.001f);
        }
        const float quantized = channel ? factor : std::round(factor * 127.f / 4.f) * 4.f / 127.f;
        for (int col = 0; col < columns; ++col) {
            const float scale = actual_scales[channel ? col : 0];
            const float weight = scale == 0 ? 0 : std::round(weights[col * depth] / scale) * scale;
            const float expected = depth * weight * silu * quantized;
            GGML_ASSERT(std::abs(actual[token * columns + col] - expected) < 0.001f * (1.f + std::abs(expected)));
        }
    }
    std::printf("XSAI pp256 Q8 %s exposed=%d passed\n", channel ? "channel" : "tensor", expose);
}

static void test_cache_write(ggml_backend_t device) {
    constexpr int tokens = 256, width = 4;
    ggml_context_ptr ctx(ggml_init({ 1 << 20, nullptr, true }));
    auto * input = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, width, 1, tokens);
    auto * gamma = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, width);
    auto * positions = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, tokens);
    auto * slots = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I64, tokens);
    auto * cache = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F16, width, tokens);
    auto * norm = ggml_rms_norm(ctx.get(), input, 1e-5f);
    auto * scaled = ggml_mul(ctx.get(), norm, gamma);
    auto * rope = ggml_rope(ctx.get(), scaled, positions, width, GGML_ROPE_TYPE_NEOX);
    auto * rows = ggml_reshape_2d(ctx.get(), rope, width, tokens);
    auto * update = ggml_set_rows(ctx.get(), cache, rows, slots);
    auto * graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, update);
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), device));
    GGML_ASSERT(buffer && ggml_backend_supports_op(device, update));
    std::vector<float> values(tokens * width, 1.f);
    const float weights[] = {1.f, 2.f, 3.f, 4.f};
    std::vector<int32_t> pos(tokens);
    std::vector<int64_t> ids(tokens);
    for (int token = 0; token < tokens; ++token) {
        pos[token] = token;
        ids[token] = tokens - 1 - token;
    }
    ggml_backend_tensor_set(input, values.data(), 0, ggml_nbytes(input));
    ggml_backend_tensor_set(gamma, weights, 0, sizeof weights);
    ggml_backend_tensor_set(positions, pos.data(), 0, ggml_nbytes(positions));
    ggml_backend_tensor_set(slots, ids.data(), 0, ggml_nbytes(slots));
    GGML_ASSERT(ggml_backend_graph_compute(device, graph) == GGML_STATUS_SUCCESS);
    std::vector<ggml_fp16_t> result(tokens * width);
    ggml_backend_tensor_get(cache, result.data(), 0, ggml_nbytes(cache));
    for (int token = 0; token < tokens; ++token) {
        for (int pair = 0; pair < width / 2; ++pair) {
            const float theta = token * (pair ? 0.01f : 1.f);
            const float left = weights[pair] / std::sqrt(1.f + 1e-5f);
            const float right = weights[pair + 2] / std::sqrt(1.f + 1e-5f);
            const auto offset = ids[token] * width + pair;
            GGML_ASSERT(std::abs(ggml_fp16_to_fp32(result[offset]) -
                                 (left * std::cos(theta) - right * std::sin(theta))) < 0.003f);
            GGML_ASSERT(std::abs(ggml_fp16_to_fp32(result[offset + 2]) -
                                 (left * std::sin(theta) + right * std::cos(theta))) < 0.003f);
        }
    }
    const std::vector<ggml_fp16_t> sentinel(tokens * width, ggml_fp32_to_fp16(-42.f));
    for (int invalid : {tokens, -1}) {
        ids.back() = invalid;
        ggml_backend_tensor_set(cache, sentinel.data(), 0, ggml_nbytes(cache));
        ggml_backend_tensor_set(slots, ids.data(), 0, ggml_nbytes(slots));
        GGML_ASSERT(ggml_backend_graph_compute(device, graph) == GGML_STATUS_FAILED);
        ggml_backend_tensor_get(cache, result.data(), 0, ggml_nbytes(cache));
        GGML_ASSERT(result == sentinel);
    }
    std::puts("XSAI pp256 weighted norm, NEOX RoPE and KV writes passed");
}

static void test_cache_attention(ggml_backend_t device, ggml_backend_t cpu, ggml_backend_t writer) {
    constexpr int width = 64, tokens = 256;
    ggml_context_ptr cache(ggml_init({4096, nullptr, true}));
    auto * keys = ggml_new_tensor_2d(cache.get(), GGML_TYPE_F16, width, tokens);
    auto * values = ggml_dup_tensor(cache.get(), keys);
    ggml_backend_buffer_ptr kv(ggml_backend_alloc_ctx_tensors(cache.get(), writer));
    GGML_ASSERT(kv);
    ggml_backend_buffer_clear(kv.get(), 0);
    ggml_context_ptr inputs(ggml_init({4096, nullptr, true}));
    auto * query = ggml_new_tensor_2d(inputs.get(), GGML_TYPE_F32, width, tokens);
    auto * key_rows = ggml_dup_tensor(inputs.get(), query);
    auto * value_rows = ggml_dup_tensor(inputs.get(), query);
    auto * slots = ggml_new_tensor_1d(inputs.get(), GGML_TYPE_I64, tokens);
    ggml_backend_buffer_ptr storage(ggml_backend_alloc_ctx_tensors(inputs.get(), device));
    GGML_ASSERT(storage);
    ggml_context_ptr ctx(ggml_init({1 << 20, nullptr, true}));
    auto * write_keys = ggml_set_rows(ctx.get(), keys, key_rows, slots);
    auto * write_values = ggml_set_rows(ctx.get(), values, value_rows, slots);
    auto * output = ggml_flash_attn_ext(ctx.get(), query, keys, values, nullptr, 0.125f, 0.f, 0.f);
    auto * graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, write_keys);
    ggml_build_forward_expand(graph, write_values);
    ggml_build_forward_expand(graph, output);
    ggml_backend_t backends[] = {device, cpu};
    ggml_backend_sched_ptr scheduler(ggml_backend_sched_new(backends, nullptr, 2, GGML_DEFAULT_GRAPH_SIZE, false, true));
    ggml_backend_sched_set_tensor_backend(scheduler.get(), output, device);
    GGML_ASSERT(ggml_backend_sched_alloc_graph(scheduler.get(), graph));
    GGML_ASSERT(ggml_backend_sched_get_tensor_backend(scheduler.get(), write_keys) == writer);
    GGML_ASSERT(ggml_backend_sched_get_tensor_backend(scheduler.get(), write_values) == writer);
    std::vector<int64_t> ids(tokens);
    std::vector<float> queries(tokens * width), key_data(tokens * width), value_data(tokens * width);
    std::vector<float> actual(tokens * width);
    for (int row = 0; row < tokens; ++row) {
        ids[row] = tokens - row - 1;
        queries[row * width] = 1.f;
    }
    ggml_backend_tensor_set(slots, ids.data(), 0, ggml_nbytes(slots));
    ggml_backend_tensor_set(query, queries.data(), 0, ggml_nbytes(query));
    for (int pass : {1, 2}) {
        for (int row = 0; row < tokens; ++row) {
            const float sign = row < tokens / 2 ? 1.f : -1.f;
            key_data[row * width] = sign * (pass == 1 ? 8.f : -8.f);
            std::fill_n(value_data.data() + row * width, width, sign * pass);
        }
        ggml_backend_tensor_set(key_rows, key_data.data(), 0, ggml_nbytes(key_rows));
        ggml_backend_tensor_set(value_rows, value_data.data(), 0, ggml_nbytes(value_rows));
        GGML_ASSERT(ggml_backend_sched_graph_compute(scheduler.get(), graph) == GGML_STATUS_SUCCESS);
        ggml_backend_tensor_get(output, actual.data(), 0, ggml_nbytes(output));
        const float expected = pass * std::tanh(pass == 1 ? 1.f : -1.f);
        for (float value : actual) {
            GGML_ASSERT(std::abs(value - expected) < 0.01f);
        }
    }
    std::printf("XSAI pp256 KV writer=%s -> attention, two updates passed\n", ggml_backend_name(writer));
}

// Strided Q/K/V, grouped query heads, a trailing masked cache region, and
// two single-key probes and a competing pair across the 128-token boundary.
static void test_native_attention(ggml_backend_t device, ggml_flash_attn_mode mode) {
    constexpr int d = 72, m = 4, n = 136, h = 4, kv = 2;
    const bool raw = mode == GGML_FLASH_ATTN_BINARY_RAW;
    ggml_context_ptr ctx(ggml_init({ 1 << 20, nullptr, true }));
    auto * q = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, d, h, m);
    auto * k = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, d, kv, n);
    auto * v = ggml_dup_tensor(ctx.get(), k);
    auto * mask = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F16, n, m);
    const auto permute = [&](ggml_tensor * x) { return ggml_permute(ctx.get(), x, 0, 2, 1, 3); };
    auto * out = ggml_flash_attn_ext(ctx.get(), permute(q), permute(k), permute(v), mask, 0.125f, 0, 0);
    GGML_ASSERT(ggml_flash_attn_ext_get_mode(out) == GGML_FLASH_ATTN_DEFAULT);
    ggml_flash_attn_ext_set_mode(out, mode);
    ggml_flash_attn_ext_set_prec(out, GGML_PREC_F32);
    GGML_ASSERT(ggml_flash_attn_ext_get_mode(out) == mode);
    auto * occupied = raw ? ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, n) : nullptr;
    out->src[5] = occupied;
    auto invalid = *out;
    invalid.src[4] = mask;
    GGML_ASSERT(!ggml_backend_supports_op(device, &invalid));
    if (!ggml_backend_supports_op(device, out)) {
#ifdef __riscv
        GGML_ASSERT(!std::getenv("GGML_XSAI_REQUIRE_BITMTE"));
#endif
        return;
    }
    auto * graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, out);
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), device));
    GGML_ASSERT(buffer);
    ggml_backend_buffer_clear(buffer.get(), 0);
    std::vector<ggml_fp16_t> bias(n * m, ggml_fp32_to_fp16(-INFINITY));
    // Row 3 is fully masked. Key 64 is invisible but affects raw V scales.
    bias[0] = bias[n + 128] = bias[2*n] = bias[2*n + 128] = 0;
    std::vector<float> queries(m * h * d, 0.125f);
    std::vector<float> live(n, 0);
    live[0] = live[64] = live[128] = 1;
    if (occupied) {
        ggml_backend_tensor_set(occupied, live.data(), 0, ggml_nbytes(occupied));
    }
    ggml_backend_tensor_set(q, queries.data(), 0, ggml_nbytes(q));
    std::vector<float> keys(n * kv * d, 0.5f), values(n * kv * d);
    for (int j = 0; j < n; ++j) {
        for (int head = 0; head < kv; ++head) {
            for (int x = 0; x < d; ++x) {
                const int idx = (j * kv + head) * d + x;
                keys[idx] = j == 128 ? -0.5f : 0.5f;
                values[idx] = (j == 128 ? -1.f : 1.f) * (head + 1) * (x % 8 + 1);
                if (raw && j == 64) {
                    values[idx] *= 4;
                } else if (raw && !live[j]) {
                    keys[idx] = values[idx] = NAN;
                }
            }
        }
    }
    ggml_backend_tensor_set(k, keys.data(), 0, ggml_nbytes(k));
    ggml_backend_tensor_set(v, values.data(), 0, ggml_nbytes(v));
    ggml_backend_tensor_set(mask, bias.data(), 0, ggml_nbytes(mask));
    GGML_ASSERT(ggml_backend_graph_compute(device, graph) == GGML_STATUS_SUCCESS);
    std::vector<float> actual(m * h * d);
    ggml_backend_tensor_get(out, actual.data(), 0, ggml_nbytes(out));
    for (int i = 0; i < m; ++i) {
        for (int head = 0; head < h; ++head) {
            for (int x = 0; x < d; ++x) {
                // Online softmax keeps an FP32 sum. The second tile contributes
                // one unnormalized P, rounded to BF16 only for the BF16 PV.
                const float p = std::exp(-2.f * d * 0.125f * 0.5f * 0.125f);
                const float pv = mode == GGML_FLASH_ATTN_BF16 ? ggml_bf16_to_fp32(ggml_fp32_to_bf16(p)) : p;
                const float factor = i == 0 ? 1.f : i == 1 ? -1.f : i == 2 ? (1 - pv) / (1 + p) : 0.f;
                const float mag = values[(head / 2) * d + x] * (raw ? 2.f : 1.f);
                const float error = std::abs(actual[(i * h + head) * d + x] - factor * mag);
                GGML_ASSERT(error < 1e-4f);
            }
        }
    }
    std::printf("XSAI native FA mode=%d strided GQA and masked tail passed\n", int(mode));
}

static void test_attention(ggml_backend_t device, int queries) {
    constexpr int channels = 64;
    constexpr int keys = 256;
    constexpr int heads = 4;
    ggml_context_ptr ctx(ggml_init({ 1 << 20, nullptr, true }));
    auto * storage = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, channels, heads, queries);
    auto * query = ggml_permute(ctx.get(), storage, 0, 2, 1, 3);
    auto * key = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F16, channels, keys, 2);
    auto * value = ggml_dup_tensor(ctx.get(), key);
    auto * mask = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F16, keys, queries);
    auto * output = ggml_flash_attn_ext(ctx.get(), query, key, value, mask, 0.125f, 0.f, 0.f);
    GGML_ASSERT(ggml_backend_supports_op(device, output));
    auto * graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, output);
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), device));
    GGML_ASSERT(buffer);
    ggml_backend_buffer_clear(buffer.get(), 0);
    std::vector<ggml_fp16_t> values(ggml_nelements(value));
    for (int row = 0; row < 2 * keys; ++row) {
        for (int channel = 0; channel < channels; ++channel) {
                values[row * channels + channel] = ggml_fp32_to_fp16(float(row % 113 + channel));
        }
    }
    std::vector<ggml_fp16_t> biases(keys * queries, ggml_fp32_to_fp16(-INFINITY));
    for (int token = 0; token < queries; ++token) {
        biases[token * keys + token] = 0;
    }
    ggml_backend_tensor_set(value, values.data(), 0, ggml_nbytes(value));
    ggml_backend_tensor_set(mask, biases.data(), 0, ggml_nbytes(mask));
    GGML_ASSERT(ggml_backend_graph_compute(device, graph) == GGML_STATUS_SUCCESS);
    std::vector<float> actual(ggml_nelements(output));
    ggml_backend_tensor_get(output, actual.data(), 0, ggml_nbytes(output));
    for (int token = 0; token < queries; ++token) {
        for (int head = 0; head < heads; ++head) {
            for (int channel = 0; channel < channels; ++channel) {
                const float expected = float(((head / 2) * keys + token) % 113 + channel);
                GGML_ASSERT(std::abs(actual[(token * heads + head) * channels + channel] - expected) < 0.01f);
            }
        }
    }
    if (queries == 256) {
        std::vector<float> query_data(ggml_nelements(storage));
        std::vector<ggml_fp16_t> key_data(ggml_nelements(key));
        for (int row = 0; row < queries * heads; ++row) {
            for (int channel = 0; channel < channels; ++channel) {
                query_data[row * channels + channel] = ((row * 7 + channel * 5) % 17 - 8) / 8.f;
            }
        }
        for (int row = 0; row < 2 * keys; ++row) {
            for (int channel = 0; channel < channels; ++channel) {
                key_data[row * channels + channel] = ggml_fp32_to_fp16(((row * 3 + channel * 5) % 17 - 8) / 8.f);
                values[row * channels + channel] = ggml_fp32_to_fp16(((row * 5 + channel * 3) % 17 - 8) / 8.f);
            }
        }
        for (int token = 0; token < queries; ++token) {
            std::fill_n(biases.data() + token * keys, token + 1, ggml_fp32_to_fp16(0.f));
        }
        ggml_backend_tensor_set(storage, query_data.data(), 0, ggml_nbytes(storage));
        ggml_backend_tensor_set(key, key_data.data(), 0, ggml_nbytes(key));
        ggml_backend_tensor_set(value, values.data(), 0, ggml_nbytes(value));
        ggml_backend_tensor_set(mask, biases.data(), 0, ggml_nbytes(mask));
        GGML_ASSERT(ggml_backend_graph_compute(device, graph) == GGML_STATUS_SUCCESS);
        ggml_backend_tensor_get(output, actual.data(), 0, ggml_nbytes(output));
        double max_error = 0;
        for (int token = 0; token < queries; ++token) {
            for (int head = 0; head < heads; ++head) {
                const int base = (token * heads + head) * channels;
                const int kv_base = (head / 2) * keys * channels;
                double sum = 0, weighted[channels] = {};
                for (int pos = 0; pos <= token; ++pos) {
                    const int offset = kv_base + pos * channels;
                    double dot = 0;
                    for (int channel = 0; channel < channels; ++channel) {
                        dot += query_data[base + channel] * ggml_fp16_to_fp32(key_data[offset + channel]);
                    }
                    const double probability = std::exp(dot / 8.);
                    sum += probability;
                    for (int channel = 0; channel < channels; ++channel) {
                        weighted[channel] += probability * ggml_fp16_to_fp32(values[offset + channel]);
                    }
                }
                for (int channel = 0; channel < channels; ++channel) {
                    const double error = std::abs(actual[base + channel] - weighted[channel] / sum);
                    GGML_ASSERT(error < 0.01);
                    max_error = std::max(max_error, error);
                }
            }
        }
        std::printf("XSAI causal GQA pp256 max_abs_error=%g\n", max_error);
    }
    std::printf("XSAI masked grouped-query attention tokens=%d passed\n", queries);
}

static void test_inplace(ggml_backend_t device) {
    ggml_context_ptr ctx(ggml_init({ 1 << 20, nullptr, true }));
    auto * input = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 4, 2);
    auto * norm = ggml_rms_norm_inplace(ctx.get(), input, 1e-5f);
    auto * output = ggml_soft_max_inplace(ctx.get(), norm);
    auto * unsupported = ggml_sqr(ctx.get(), output);
    auto * valid = ggml_new_graph(ctx.get());
    auto * invalid = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(valid, output);
    ggml_build_forward_expand(invalid, unsupported);
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), device));
    GGML_ASSERT(buffer && norm->data == input->data && output->data == input->data);
    const std::vector<float> values{ 1, -1, 1, -1, -2, 2, -2, 2 };
    std::vector<float> actual(values.size());
    ggml_backend_tensor_set(input, values.data(), 0, ggml_nbytes(input));
    GGML_ASSERT(ggml_backend_graph_compute(device, invalid) == GGML_STATUS_FAILED);
    ggml_backend_tensor_get(input, actual.data(), 0, ggml_nbytes(input));
    GGML_ASSERT(actual == values);
    GGML_ASSERT(ggml_backend_graph_compute(device, valid) == GGML_STATUS_SUCCESS);
    ggml_backend_tensor_get(output, actual.data(), 0, ggml_nbytes(output));
    for (size_t index = 0; index < values.size(); ++index) {
        const float expected = values[index] > 0 ? 0.44039854f : 0.05960146f;
        GGML_ASSERT(std::abs(actual[index] - expected) < 1e-5f);
    }
    std::puts("XSAI graph preflight and in-place RMSNorm -> softmax passed");
}

static void test_bit_product(ggml_backend_t device, ggml_backend_t cpu, ggml_type type, int n, int k, int m) {
    const bool binary = type == GGML_TYPE_I1_S;
    const size_t stride = binary ? ((k + 511) / 512 * 64) : ((k + 127) / 128 * 32);
    ggml_context_ptr source(ggml_init({ 1 << 20, nullptr, false }));
    auto * tensor = ggml_new_tensor_2d(source.get(), type, k, n);
    auto * clamp = ggml_clamp(source.get(), tensor, -1.f, 1.f);
    GGML_ASSERT(!ggml_backend_supports_op(cpu, clamp));
    GGML_ASSERT(!ggml_backend_supports_op(device, clamp));
    ggml_set_name(tensor, "bit.weight");
    GGML_ASSERT(tensor->nb[1] == stride && ggml_nbytes(tensor) == n * stride + 32);
    std::vector<float> values(k * n);
    for (int i = 0; i < k * n; ++i) {
        values[i] = float((i * 7 + i / 11) % 3 - 1) / 4;
    }
    GGML_ASSERT(ggml_quantize_chunk(type, values.data(), tensor->data, 0, n, k, nullptr) == ggml_nbytes(tensor));
    if (!binary) {
        // The alternate file code 11 also represents zero.
        static_cast<uint8_t *>(tensor->data)[0] |= 0xc0;
    }
    gguf_context_ptr file(gguf_init_empty());
    gguf_add_tensor(file.get(), tensor);
    // Isolate concurrent invocations and never truncate a pre-existing file.
    const auto dir = std::filesystem::temp_directory_path() /
                     ("test-xsai-" + std::to_string(std::random_device{}()));
    GGML_ASSERT(std::filesystem::create_directory(dir));
    const auto path = (dir / "packed.gguf").string();
    const auto * name = path.c_str();
    GGML_ASSERT(gguf_write_to_file(file.get(), name, false));
    ggml_context * loaded_ctx = nullptr;
    gguf_context_ptr read(gguf_init_from_file(name, { false, &loaded_ctx }));
    ggml_context_ptr loaded(loaded_ctx);
    GGML_ASSERT(read && loaded && gguf_get_tensor_size(read.get(), 0) == n * stride + 32);
    GGML_ASSERT(std::remove(name) == 0);
    GGML_ASSERT(std::filesystem::remove(dir));
    auto * reference = ggml_get_tensor(loaded.get(), "bit.weight");
    GGML_ASSERT(reference && reference->type == type && reference->nb[1] == stride);
    GGML_ASSERT(std::memcmp(reference->data, tensor->data, ggml_nbytes(tensor)) == 0);

    ggml_context_ptr weights(ggml_init({ 4096, nullptr, true }));
    auto * weight = ggml_dup_tensor(weights.get(), reference);
    ggml_set_name(weight, "bit.weight");
    ggml_backend_buffer_ptr storage(ggml_backend_alloc_ctx_tensors(weights.get(), device));
    GGML_ASSERT(storage);
    ggml_backend_buffer_set_usage(storage.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    ggml_context_ptr ctx(ggml_init({ 1 << 20, nullptr, true }));
    ggml_context_ptr host(ggml_init({ 1 << 20, nullptr, false }));
    auto * input = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, k, m);
    auto * plain = ggml_new_tensor_2d(host.get(), GGML_TYPE_F32, k, m);
    auto * graph = ggml_new_graph(ctx.get());
    auto * control = ggml_new_graph(host.get());
    std::vector<ggml_tensor *> products, expected;
    for (int bits : {4, 4, 8, 8, 0}) {
        auto * result = ggml_mul_mat(ctx.get(), weight, input);
        auto * answer = ggml_mul_mat(host.get(), reference, plain);
        ggml_mul_mat_set_act_bits(result, bits);
        ggml_mul_mat_set_act_bits(answer, bits);
        // Adjacent A8 products share an input but use different scale arithmetic.
        if (products.size() == 3) {
            ggml_mul_mat_set_a8_reciprocal(result);
            ggml_mul_mat_set_a8_reciprocal(answer);
        }
#ifdef __riscv
        if (products.empty() && !ggml_backend_supports_op(device, result) &&
            !std::getenv("GGML_XSAI_REQUIRE_BITMTE")) {
            std::puts("XSAI packed product skipped (native support disabled)");
            return;
        }
#endif
        GGML_ASSERT(ggml_backend_supports_op(device, result));
        ggml_build_forward_expand(graph, result);
        ggml_build_forward_expand(control, answer);
        products.push_back(result);
        expected.push_back(answer);
    }
    ggml_backend_buffer_ptr work(ggml_backend_alloc_ctx_tensors(ctx.get(), device));
    GGML_ASSERT(work);
    ggml_tensor invalid = *products.front();
    invalid.op_params[3] = 1; // A4 does not allow reciprocal A8 scaling.
    GGML_ASSERT(!ggml_backend_supports_op(device, &invalid));
    GGML_ASSERT(!ggml_backend_supports_op(cpu, &invalid));
    invalid = *products.front();
    invalid.op_params[1] = 3;
    GGML_ASSERT(!ggml_backend_supports_op(device, &invalid));
    invalid = *products.front();
    invalid.data = input->data;
    GGML_ASSERT(!ggml_backend_supports_op(device, &invalid));
    invalid = *products.front();
    ggml_tensor bad = *weight;
    invalid.src[0] = &bad;
    ++bad.nb[1];
    GGML_ASSERT(!ggml_backend_supports_op(device, &invalid));
    bad = *weight;
    bad.view_src = weight;
    GGML_ASSERT(!ggml_backend_supports_op(device, &invalid));

    std::vector<float> actual(n * m);
    for (int pass = 0; pass < 4; ++pass) {
        if (pass == 0) {
            ggml_backend_tensor_set(weight, reference->data, 0, ggml_nbytes(weight));
        } else if (pass == 2) {
            auto * first = static_cast<uint8_t *>(reference->data);
            *first ^= binary ? 1 : 0x40;
            ggml_backend_tensor_set(weight, first, 0, 1);
        }
        for (int i = 0; i < k * m; ++i) {
            static_cast<float *>(plain->data)[i] = float((i * 13 + (pass != 0) * 7) % 31 - 11) / 8;
        }
        if (pass == 0) {
            auto * data = static_cast<float *>(plain->data);
            std::fill_n(data, k, 0.0f);
            // An actual BitNet A8 tie. The FP32 product is exactly -63.5.
            data[1] = -0.04954286f;
            data[2] = 0.09908572f;
        } else if (pass == 3) {
            auto * data = static_cast<float *>(plain->data);
            std::fill_n(data, k, 0.f);
            data[2] = .6765208244f;
            data[3] = .8903433681f;
        }
        ggml_backend_tensor_set(input, plain->data, 0, ggml_nbytes(input));
        GGML_ASSERT(ggml_backend_graph_compute(cpu, control) == GGML_STATUS_SUCCESS);
        GGML_ASSERT(ggml_backend_graph_compute(device, graph) == GGML_STATUS_SUCCESS);
        if (pass == 3) {
            GGML_ASSERT(std::memcmp(expected[2]->data, expected[3]->data, ggml_nbytes(expected[2])) != 0);
            GGML_ASSERT(std::memcmp(expected[2]->data, expected[4]->data, ggml_nbytes(expected[2])) == 0);
        }
        for (size_t j = 0; j < products.size(); ++j) {
            ggml_backend_tensor_get(products[j], actual.data(), 0, ggml_nbytes(products[j]));
            for (int i = 0; i < m * n; ++i) {
                GGML_ASSERT(actual[i] == static_cast<float *>(expected[j]->data)[i]);
            }
        }
    }
    std::printf("XSAI GGUF %s A4/A8 m=%d n=%d k=%d CPU exact, reload and overwrite passed\n",
                ggml_type_name(type), m, n, k);
}

#ifdef __riscv
static void test_lm_head(ggml_backend_t device, ggml_backend_t cpu, int rows, int vocab) {
    constexpr int k = 2560;
    ggml_context_ptr weights(ggml_init({4096, nullptr, true}));
    auto * w = ggml_new_tensor_2d(weights.get(), GGML_TYPE_BF16, k, vocab);
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(weights.get(), cpu));
    GGML_ASSERT(buffer);
    ggml_backend_buffer_set_usage(buffer.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    std::vector<float> x(k * rows);
    std::vector<ggml_bf16_t> bf16;
    const auto * fixture = std::getenv("BITVLA_LM_HEAD_FIXTURE");
    if (fixture) {
        const auto read = [fixture](const char * name, void * data, size_t bytes) {
            std::ifstream f(std::filesystem::path(fixture)/name,std::ios::binary);
            GGML_ASSERT(f.read(static_cast<char *>(data), bytes) && f.peek() == EOF);
        };
        GGML_ASSERT(ggml_backend_buffer_is_host(w->buffer));
        read("weights.bf16", w->data, ggml_nbytes(w));
        read("input.f32", x.data(), x.size()*sizeof(float));
    } else {
        std::vector<float> fp(k * vocab);
        for (int j=0; j<vocab; ++j) for (int l=0; l<k; ++l) {
            fp[j*k+l] = float((j*19+l*13+(j^l))%81-40)/64;
        }
        for (int i=0; i<rows; ++i) for (int l=0; l<k; ++l) {
            x[i*k+l] = float((i*37+l*17+(i^l))%127-63)/128;
        }
        bf16.resize(fp.size());
        ggml_fp32_to_bf16_row(fp.data(),bf16.data(),fp.size());
        ggml_backend_tensor_set(w,bf16.data(),0,ggml_nbytes(w));
    }

    const auto reg=ggml_backend_reg_by_name("XSAI");
    const auto custom=reinterpret_cast<ggml_custom_op_t>(
        ggml_backend_reg_get_proc_address(reg,"ggml_backend_xsai_lm_head_ame"));
    GGML_ASSERT(custom);
    ggml_context_ptr ctx(ggml_init({1 << 20, nullptr, true}));
    auto * in=ggml_new_tensor_2d(ctx.get(),GGML_TYPE_F32,k,rows);
    ggml_set_input(in);
    auto * ref=ggml_mul_mat(ctx.get(),w,in);
    ggml_set_name(ref,"result_output");
    ggml_set_output(ref);
    ggml_tensor * args[]={w,in};
    auto * candidate=ggml_custom_4d(ctx.get(),GGML_TYPE_F32,vocab,rows,1,1,args,2,custom,1,nullptr);
    ggml_set_output(candidate);
    auto * graph=ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph,ref);
    ggml_build_forward_expand(graph,candidate);
    ggml_backend_t backends[]={device,cpu};
    ggml_backend_sched_ptr sched(ggml_backend_sched_new(backends,nullptr,2,GGML_DEFAULT_GRAPH_SIZE,false,true));
    GGML_ASSERT(ggml_backend_sched_alloc_graph(sched.get(),graph));
    GGML_ASSERT(ggml_backend_sched_get_tensor_backend(sched.get(),ref)==cpu);
    GGML_ASSERT(ggml_backend_sched_get_tensor_backend(sched.get(),candidate)==cpu);
    ggml_backend_tensor_set(in,x.data(),0,ggml_nbytes(in));
    std::fprintf(stderr,"LM_HEAD_BEGIN m=%d n=%d k=%d\n",rows,vocab,k);
    GGML_ASSERT(ggml_backend_sched_graph_compute(sched.get(),graph)==GGML_STATUS_SUCCESS);
    std::vector<float> a(rows*vocab), b(rows*vocab);
    ggml_backend_tensor_get(ref,a.data(),0,ggml_nbytes(ref));
    ggml_backend_tensor_get(candidate,b.data(),0,ggml_nbytes(candidate));
    float peak=0.f;
    double err2=0, ref2=0;
    size_t worst=0;
    for (size_t i=0; i<a.size(); ++i) {
        GGML_ASSERT(std::isfinite(a[i]) && std::isfinite(b[i]));
        const double d=double(a[i])-b[i];
        if (std::abs(d)>peak) {
            peak=float(std::abs(d));
            worst=i;
        }
        err2+=d*d;
        ref2+=double(a[i])*a[i];
    }
    const double rel=std::sqrt(err2/ref2);
    std::printf("LM_HEAD_TEST m=%d n=%d k=%d elements=%zu max_abs=%g rel_l2=%g worst=%zu fixture=%d\n",
                rows,vocab,k,a.size(),double(peak),rel,worst,int(fixture!=nullptr));
    if (fixture && vocab==128256) {
        // Same shifted labels and FP64 logsumexp as the validation scorer.
        std::ifstream labels(std::filesystem::path(fixture)/"targets.txt");
        double cpu_nll=0., ame_nll=0., peak_nll=0., peak_target=0.;
        int changed=0, target;
        auto score=[vocab](const float * z, int id, int & top) {
            top=int(std::max_element(z,z+vocab)-z);
            const double mx=z[top];
            double sum=0.;
            for (int j=0; j<vocab; ++j) {
                sum+=std::exp(double(z[j])-mx);
            }
            return mx+std::log(sum)-double(z[id]);
        };
        for (int r=0; r<rows; ++r) {
            GGML_ASSERT((labels >> target) && target>=0 && target<vocab);
            const float * x0=a.data()+size_t(r)*vocab;
            const float * x1=b.data()+size_t(r)*vocab;
            int i0,i1;
            const auto l0=score(x0,target,i0), l1=score(x1,target,i1);
            GGML_ASSERT(std::isfinite(l0) && std::isfinite(l1));
            cpu_nll+=l0;
            ame_nll+=l1;
            changed+=i0!=i1;
            peak_nll=std::max(peak_nll,std::abs(l0-l1));
            peak_target=std::max(peak_target,std::abs(double(x0[target])-x1[target]));
            if (r==0 || r==rows/2 || r==rows-1) {
                std::printf("LM_HEAD_TARGET p=%d target=%d cpu=%.9g ame=%.9g top0=%d top1=%d\n",
                            r+1,target,x0[target],x1[target],i0,i1);
            }
        }
        labels >> std::ws;
        GGML_ASSERT(labels.eof());
        std::printf("LM_HEAD_CE tokens=%d cpu_loss=%.15g ame_loss=%.15g max_nll_delta=%.12g max_target_delta=%.12g top_changed=%d\n",
                    rows,cpu_nll/rows,ame_nll/rows,peak_nll,peak_target,changed);
        std::fflush(stdout);
        // Fixed LLM-17 fixture. Bound CE by twice the logit error
        // (target and logsumexp each have Lipschitz constant one).
        GGML_ASSERT(changed == 0 && peak_nll <= 2e-4 && std::abs(cpu_nll - ame_nll) <= rows * 2e-4);
    }
    if (fixture) {
        // Both paths consume the same BF16 values. Allow FP32 reduction-order differences.
        GGML_ASSERT(peak<=1e-4f && rel<=1e-5);
    } else {
        GGML_ASSERT(peak==0.f);
    }
}
#endif

int main() {
    ggml_backend_load_all();
    ggml_backend_ptr device(ggml_backend_init_by_name("XSAI", nullptr));
    ggml_backend_ptr cpu(ggml_backend_init_by_name("CPU", nullptr));
    GGML_ASSERT(device && cpu);
    GGML_ASSERT(!ggml_backend_supports_buft(device.get(), ggml_backend_get_default_buffer_type(cpu.get())));
    if (std::getenv("BITVLA_TEST_SMALL_M")) {
        test_bitvla_small_m(device.get(), cpu.get());
        return 0;
    }
#ifdef __riscv
    if (const auto * shape = std::getenv("BITVLA_TEST_LM_HEAD")) {
        if (const auto * threads = std::getenv("BITVLA_TEST_LM_HEAD_THREADS")) {
            const int n_threads = std::atoi(threads);
            GGML_ASSERT(n_threads > 0);
            ggml_backend_cpu_set_n_threads(cpu.get(),n_threads);
        }
        if (std::strcmp(shape,"vocab-tail")==0) {
            test_lm_head(device.get(),cpu.get(),3,4104);
        } else if (std::strcmp(shape,"vlm-tail")==0) {
            GGML_ASSERT(std::getenv("BITVLA_LM_HEAD_FIXTURE"));
            test_lm_head(device.get(),cpu.get(),3,5384);
        } else if (std::strcmp(shape,"pool-pressure")==0 || std::strcmp(shape,"pool-exhausted")==0) {
            // 14 MiB forces a retry. 1 MiB cannot fit even the smallest block.
            const bool exhausted = std::strcmp(shape,"pool-exhausted")==0;
            const char * mode=std::getenv("XSAI_ALLOC_MODE");
            GGML_ASSERT(mode && (std::strcmp(mode,"clab")==0 || std::strcmp(mode,"anon")==0));
            const size_t mib=size_t{1}<<20;
            const size_t capacity=std::strcmp(mode,"clab")==0 ? 1024*mib : 2048*mib;
            ggml_backend_buffer_ptr held(ggml_backend_alloc_buffer(device.get(),capacity-(exhausted ? 1 : 14)*mib));
            GGML_ASSERT(held);
            test_lm_head(device.get(),cpu.get(),3,exhausted ? 136 : 4104);
        } else if (std::strcmp(shape,"llm17")==0) {
            GGML_ASSERT(std::getenv("BITVLA_LM_HEAD_FIXTURE"));
            test_lm_head(device.get(),cpu.get(),227,128256);
        } else if (std::strcmp(shape,"row-tail")==0) {
            test_lm_head(device.get(),cpu.get(),129,136);
        } else {
            GGML_ABORT("unknown LM Head test shape");
        }
        return 0;
    }
#endif
    for (auto type : { GGML_TYPE_I2_S, GGML_TYPE_I1_S }) {
        test_bit_product(device.get(), cpu.get(), type, 5, 131, 1);
        test_bit_product(device.get(), cpu.get(), type, 128, 513, 3);
    }
    for (auto type : { GGML_TYPE_Q8_0, GGML_TYPE_BF16, GGML_TYPE_MXFP4 }) {
        test_product(device.get(), cpu.get(), type, 1);
        test_product(device.get(), cpu.get(), type, 128);
    }
    test_native_attention(device.get(), GGML_FLASH_ATTN_BF16);
    test_native_attention(device.get(), GGML_FLASH_ATTN_BINARY_KV);
    test_native_attention(device.get(), GGML_FLASH_ATTN_BINARY_RAW);
    test_attention(device.get(), 4);
    test_attention(device.get(), 64);
    test_attention(device.get(), 256);
    test_scaled_dispatch(device.get(), cpu.get(), GGML_XSAI_Q8_CHANNEL);
    test_scaled_dispatch(device.get(), cpu.get(), GGML_XSAI_Q8_TENSOR);
    test_shared_projections(device.get());
    test_scaled_product(device.get(), GGML_XSAI_Q8_CHANNEL, false);
    test_scaled_product(device.get(), GGML_XSAI_Q8_CHANNEL, true);
    test_scaled_product(device.get(), GGML_XSAI_Q8_TENSOR, false);
    test_scaled_product(device.get(), GGML_XSAI_Q8_TENSOR, true);
    test_cache_write(device.get());
    test_cache_attention(device.get(), cpu.get(), cpu.get());
    test_cache_attention(device.get(), cpu.get(), device.get());
    test_inplace(device.get());
}
