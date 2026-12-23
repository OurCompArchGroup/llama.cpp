#include "ggml-cpp.h"
#include "ggml-xsai.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

static void test_product(ggml_backend_t device, ggml_backend_t cpu, ggml_type type, int tokens) {
    constexpr int depth = 64;
    constexpr int columns = 128;
    ggml_context_ptr weights(ggml_init({ 4096, nullptr, true }));
    auto * weight = ggml_new_tensor_2d(weights.get(), type, depth, columns);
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

int main() {
    ggml_backend_load_all();
    ggml_backend_ptr device(ggml_backend_init_by_name("XSAI", nullptr));
    ggml_backend_ptr cpu(ggml_backend_init_by_name("CPU", nullptr));
    GGML_ASSERT(device && cpu);
    GGML_ASSERT(!ggml_backend_supports_buft(device.get(), ggml_backend_get_default_buffer_type(cpu.get())));
    for (auto type : { GGML_TYPE_Q8_0, GGML_TYPE_BF16, GGML_TYPE_MXFP4 }) {
        test_product(device.get(), cpu.get(), type, 1);
        test_product(device.get(), cpu.get(), type, 128);
    }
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
