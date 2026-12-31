#include "../src/bitvla-kv.h"
#include "../tools/mtmd/bitvla-linear.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cstring>
#include <vector>

static ggml_status compute(ggml_context * ctx, ggml_tensor * result, int threads = 2) {
    auto * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, result);
    return ggml_graph_compute_with_ctx(ctx, graph, threads);
}

static void test_copy(ggml_type type, int k, int threads) {
    auto * ctx = ggml_init({ 4 << 20, nullptr, false });
    auto * src = ggml_new_tensor_2d(ctx, type, k, 2);
    const size_t bytes = ggml_nbytes(src);
    memset(src->data, 0x51, bytes);
    auto * target = ggml_dup_tensor(ctx, src);
    for (auto * result : { ggml_dup(ctx, src), ggml_cont(ctx, src), ggml_cpy(ctx, src, target) }) {
        std::vector<unsigned char> dst(bytes + 64, 0xac);
        result->data = dst.data() + 32;
        GGML_ASSERT(compute(ctx, result, threads) == GGML_STATUS_SUCCESS);
        for (size_t i = 0; i < dst.size(); ++i) {
            GGML_ASSERT(dst[i] == (32 <= i && i < bytes + 32 ? 0x51 : 0xac));
        }
    }
    ggml_free(ctx);
}

static void test_contract(ggml_backend_t cpu, ggml_type type) {
    auto * ctx = ggml_init({ 8 << 20, nullptr, false });
    auto * w = ggml_new_tensor_3d(ctx, type, 4, 2, 2);
    float values[16] = { 1.f, 0.1f };
    memset(w->data, 0xac, ggml_nbytes(w));
    GGML_ASSERT(ggml_quantize_chunk(type, values, w->data, 0, 4, 4, nullptr) == 0);
    GGML_ASSERT(ggml_quantize_chunk(type, values, w->data, 4, 3, 4, nullptr) == 0);
    GGML_ASSERT(*(unsigned char *) w->data == 0xac);
    values[1] = -1.f;
    values[15] = 1.f;
    GGML_ASSERT(ggml_quantize_chunk(type, values, w->data, 0, 4, 4, nullptr) == ggml_nbytes(w));
    // The public encoder accepts a byte buffer. Exercise an unaligned
    // payload and suffix, including dequantization from that storage.
    std::vector<uint8_t> bytes(ggml_nbytes(w) + 2, 0xac);
    GGML_ASSERT(ggml_quantize_chunk(type, values, bytes.data() + 1, 0, 4, 4, nullptr) == ggml_nbytes(w));
    GGML_ASSERT(bytes.front() == 0xac && bytes.back() == 0xac);
    GGML_ASSERT(std::memcmp(w->data, bytes.data() + 1, ggml_nbytes(w)) == 0);
    w->data = bytes.data() + 1;
    auto * decoded = ggml_cast(ctx, w, GGML_TYPE_F32);
    GGML_ASSERT(compute(ctx, decoded) == GGML_STATUS_SUCCESS);
    auto * data = (float *) decoded->data;
    GGML_ASSERT(data[0] == 1 && data[1] == -1 && data[15] == 1);
    auto * a = ggml_new_tensor_2d(ctx, type, 512, 3);
    auto * row = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 512, 1);
    auto * ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);
    auto reject = [&](ggml_tensor * op) {
        GGML_ASSERT(!ggml_backend_supports_op(cpu, op));
        GGML_ASSERT(compute(ctx, op) == GGML_STATUS_FAILED);
    };
    for (int i = 0; i < 3; ++i) {
        auto * v = ggml_view_2d(ctx, a, 512, 1, a->nb[1], i * a->nb[1]);
        GGML_ASSERT(v == nullptr);
    }
    GGML_ASSERT(ggml_view_2d(ctx, a, 512, 3, a->nb[1] * 2, 0) == nullptr);
    GGML_ASSERT(ggml_view_3d(ctx, a, 512, 1, 3, a->nb[1], a->nb[1] * 2, 0) == nullptr);
    GGML_ASSERT(ggml_view_3d(ctx, a, 512, 1, 3, a->nb[1], a->nb[1], 0));
    GGML_ASSERT(ggml_reshape_2d(ctx, a, 768, 2) == nullptr);
    reject(ggml_set_rows(ctx, a, row, ids));
    reject(ggml_set_rows(ctx, a, row, ggml_new_tensor_1d(ctx, GGML_TYPE_I64, 1)));
    reject(ggml_cast(ctx, row, type));
    reject(ggml_mul_mat(ctx, a, ggml_new_tensor_2d(ctx, GGML_TYPE_I8, 512, 1)));
    *(int32_t *) ids->data = 1;
    std::fill_n((float *) row->data, 512, 1.f);
    for (auto t : { GGML_TYPE_F16, GGML_TYPE_F32 }) {
        auto * op = ggml_set_rows(ctx, ggml_new_tensor_2d(ctx, t, 512, 3), row, ids);
        GGML_ASSERT(ggml_backend_supports_op(cpu, op) && compute(ctx, op) == GGML_STATUS_SUCCESS);
    }
    ggml_free(ctx);
}

static void test_projection() {
    auto * ctx = ggml_init({ 4 << 20, nullptr, false });
    auto * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, 9);
    const float values[] = {
        .5f, 2.5f, -.5f, 127,
        -.5f, -2.5f, .5f, -127,
        0, 0, 0, 0,
        std::nextafter(.5f, 1.f), std::nextafter(2.5f, 2.f), 0, 127,
        std::nextafter(-.5f, -1.f), std::nextafter(-2.5f, -2.f), 0, -127,
        1.e-9f, -2.e-9f, 0, 0,
        .6765208244f, 0, 0, .8903433681f,
        .3607852161f, 0, 0, .6995377541f,
        -.1524464488f, 0, 0, .6793227196f,
    };
    const float weights[] = { 1, 1, 0, 0 };
    memcpy(x->data, values, sizeof(values));
    for (auto type : { GGML_TYPE_I2_S, GGML_TYPE_F32 }) {
        auto * w = ggml_new_tensor_2d(ctx, type, 4, 1);
        GGML_ASSERT(ggml_quantize_chunk(type, weights, w->data, 0, 1, 4, nullptr) == ggml_nbytes(w));
        auto * y = bitvla_linear(ctx, w, x, 8);
        GGML_ASSERT((y->src[1] == x) == (type == GGML_TYPE_I2_S));
        GGML_ASSERT(compute(ctx, y) == GGML_STATUS_SUCCESS);
        auto * out = (float *) y->data;
        // FP32 reciprocal order at real vision boundaries, on both paths.
        GGML_ASSERT(std::round(out[6] * 142.6415863f) == 96);
        GGML_ASSERT(std::round(out[7] * 181.5484467f) == 65);
        GGML_ASSERT(std::round(out[8] * 186.9508972f) == -28);
        GGML_ASSERT(out[3] == 3 && out[4] == -3 && out[5] == 0);
        GGML_ASSERT(out[0] == 2 && out[1] == -2 && out[2] == 0);
    }
    ggml_free(ctx);
}

static void test_im2col() {
    auto * ctx = ggml_init({ 4 << 20, nullptr, false });
    auto * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 3, 2);
    float values[] = { 1, 2, 99, 3, 4, 99 };
    memcpy(a->data, values, sizeof(values));
    auto * view = ggml_view_2d(ctx, a, 2, 2, 3*sizeof(float), 0);
    auto * w = ggml_new_tensor_4d(ctx, GGML_TYPE_BF16, 1, 1, 1, 1);
    auto * col = ggml_im2col(ctx, w, view, 1, 1, 0, 0, 1, 1, true, GGML_TYPE_BF16);
    GGML_ASSERT(compute(ctx, col) == GGML_STATUS_SUCCESS);
    for (int i = 0; i < 4; ++i) {
        GGML_ASSERT(ggml_bf16_to_fp32(((ggml_bf16_t *) col->data)[i]) == i + 1);
    }
    ggml_free(ctx);
}

static void test_cache_holes() {
    auto * ctx = ggml_init({ 4 << 20, nullptr, false });
    auto * x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, 1, 3);
    auto * mask = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 3);
    ggml_tensor * scale = nullptr;
    auto * result = bitvla_sequence_v(ctx, x, false, scale, mask);
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            ((float *) x->data)[j] = j == i ? NAN : j == (i + 1)%3 ? 2.f : -4.f;
            ((float *) mask->data)[j] = j == i ? 0.f : 1.f;
        }
        GGML_ASSERT(compute(ctx, result) == GGML_STATUS_SUCCESS);
        GGML_ASSERT(*(float *) scale->data == 3.f);
        GGML_ASSERT(((float *) result->data)[(i + 1)%3] == 3.f);
        GGML_ASSERT(((float *) result->data)[(i + 2)%3] == -3.f);
    }
    ggml_free(ctx);
}

static void test_large_dot() {
    auto * ctx = ggml_init({ 8 << 20, nullptr, false });
    for (int k : { 132103, 132104, 132105 }) {
        auto * a = ggml_new_tensor_2d(ctx, GGML_TYPE_I1_S, k, 1);
        auto * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, 1);
        std::vector<float> w(k, 1.f);
        w[0] = -1.f;
        GGML_ASSERT(ggml_quantize_chunk(a->type, w.data(), a->data, 0, 1, k, nullptr) == ggml_nbytes(a));
        for (float sign : { -1.f, 1.f }) {
            std::fill_n((float *) x->data, k, sign * 127.f);
            auto * y = ggml_mul_mat(ctx, a, x);
            GGML_ASSERT(compute(ctx, y) == GGML_STATUS_SUCCESS);
            GGML_ASSERT(*(float *) y->data == sign * (127 * (k - 2)));
        }
    }
    ggml_free(ctx);
}

int main() {
    test_large_dot();
    test_cache_holes();
    test_projection();
    test_im2col();
    auto cpu = ggml_backend_cpu_init();
    for (auto t : { GGML_TYPE_I1_S, GGML_TYPE_I2_S }) {
        for (int k : { 1, 127, 128, 129, 511, 512, 513 }) {
            test_copy(t, k, 1);
            test_copy(t, k, 3);
        }
        test_contract(cpu, t);
    }
    ggml_backend_free(cpu);
}
