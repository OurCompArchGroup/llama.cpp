#include "xsai-backend.h"

#include "xsai-observe.h"
#include "xsai-plan.h"
#include "ggml-backend-impl.h"
#include "ggml-cpu-impl.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <vector>

static int g_failures = 0;

static void expect(bool cond, const char * name) {
    if (cond) {
        std::printf("PASS %s\n", name);
    } else {
        std::printf("FAIL %s\n", name);
        ++g_failures;
    }
}

static void reset_config() {
    xsai_backend_config_reset_for_test();
}

static void fill_f32(ggml_tensor * tensor, int64_t n0, int64_t n1, void * data) {
    std::memset(tensor, 0, sizeof(*tensor));
    tensor->type = GGML_TYPE_F32;
    tensor->ne[0] = n0;
    tensor->ne[1] = n1;
    tensor->ne[2] = 1;
    tensor->ne[3] = 1;
    tensor->nb[0] = sizeof(float);
    tensor->nb[1] = sizeof(float) * (size_t) n0;
    tensor->nb[2] = tensor->nb[1] * (size_t) n1;
    tensor->nb[3] = tensor->nb[2];
    tensor->data = data;
}

static void test_backend_config() {
    reset_config();
    xsai_backend_config_t config = {};
    xsai_backend_config_default(&config);
    expect(config.struct_size == sizeof(config), "backend config default has current size");
    expect(config.abi_version == XSAI_BACKEND_CONFIG_ABI_VERSION,
           "backend config default has current ABI");
    expect((config.enabled_features & XSAI_BACKEND_FEATURE_Q8) != 0,
           "backend config default enables Q8");
    expect((config.enabled_features & XSAI_BACKEND_FEATURE_BF16) != 0,
           "backend config default enables BF16");
    expect((config.enabled_features & XSAI_BACKEND_FEATURE_FLASH_ATTENTION) != 0,
           "backend config default enables FlashAttention");
    expect((config.enabled_features & XSAI_BACKEND_FEATURE_FLASH_VALIDATE) == 0,
           "backend config default disables validation");
    expect((config.enabled_features & XSAI_BACKEND_FEATURE_OBSERVE) == 0,
           "backend config default disables observation");

    config.enabled_features = XSAI_BACKEND_FEATURE_Q8 | XSAI_BACKEND_FEATURE_OBSERVE;
    expect(xsai_backend_config_set(&config) == XSAI_BACKEND_CONFIG_OK,
           "backend config accepts supported features");
    expect(xsai_observe_enabled() == 1, "backend config enables explicit observation");

    xsai_backend_config_t actual = {};
    expect(xsai_backend_config_get(&actual), "backend config get succeeds");
    expect(actual.enabled_features == config.enabled_features,
           "backend config get returns initialized features");

    xsai_backend_config_t invalid = config;
    reset_config();
    invalid.abi_version += 1;
    expect(xsai_backend_config_set(&invalid) == XSAI_BACKEND_CONFIG_UNSUPPORTED_ABI,
           "backend config rejects an incompatible ABI");
    invalid = config;
    invalid.enabled_features |= UINT64_C(1) << 63;
    expect(xsai_backend_config_set(&invalid) == XSAI_BACKEND_CONFIG_UNSUPPORTED_FEATURES,
           "backend config rejects unknown features");

    ggml_tensor lhs;
    ggml_tensor rhs;
    ggml_tensor dst;
    float lhs_data[1] = {1.f};
    float rhs_data[1] = {2.f};
    float dst_data[1] = {0.f};
    fill_f32(&lhs, 1, 1, lhs_data);
    fill_f32(&rhs, 1, 1, rhs_data);
    fill_f32(&dst, 1, 1, dst_data);
    dst.op = GGML_OP_ADD;
    dst.src[0] = &lhs;
    dst.src[1] = &rhs;

    config.enabled_features = 0;
    reset_config();
    expect(xsai_backend_config_set(&config) == XSAI_BACKEND_CONFIG_OK,
           "backend config accepts disabled routing");
    size_t bytes = 123;
    expect(!xsai_backend_work_size(1, &dst, bytes),
           "backend config with no route features declines the graph");
    expect(bytes == 123, "disabled routing leaves caller state untouched");

    xsai_backend_config_default(&config);
    reset_config();
    expect(xsai_backend_config_set(&config) == XSAI_BACKEND_CONFIG_OK,
           "backend config restores defaults");
    expect(xsai_observe_enabled() == 0, "backend config default disables observation");
}

static void test_add_reuses_plan() {
    reset_config();
    xsai_backend_config_t config = {};
    xsai_backend_config_default(&config);
    config.enabled_features |= XSAI_BACKEND_FEATURE_OBSERVE;
    expect(xsai_backend_config_set(&config) == XSAI_BACKEND_CONFIG_OK,
           "add test enables observation");

    ggml_tensor lhs;
    ggml_tensor rhs;
    ggml_tensor dst;
    float lhs_data[4] = {1.f, 2.f, 3.f, 4.f};
    float rhs_data[4] = {10.f, 20.f, 30.f, 40.f};
    float dst_data[4] = {9.f, 9.f, 9.f, 9.f};
    fill_f32(&lhs, 4, 1, lhs_data);
    fill_f32(&rhs, 4, 1, rhs_data);
    fill_f32(&dst, 4, 1, dst_data);
    dst.op = GGML_OP_ADD;
    dst.src[0] = &lhs;
    dst.src[1] = &rhs;

    xsai_plan_cache_clear();
    xsai_plan_cache_reset_counts();
    xsai_observe_reset();

    size_t bytes = 99;
    expect(xsai_backend_work_size(1, &dst, bytes), "add work_size creates a plan");
    expect(bytes == 0, "add workspace is empty");
    const uint64_t created = xsai_plan_create_count();
    const uint64_t misses = xsai_plan_key_miss_count();
    expect(created == 1 && misses == 1 && created == misses, "first add plan-create equals key miss");

    size_t again = 7;
    expect(xsai_backend_work_size(1, &dst, again), "second add work_size hits");
    expect(xsai_plan_create_count() == 1, "second work_size does not create");
    expect(xsai_plan_cache_hit_count() == 1, "second work_size is a cache hit");
    expect(xsai_plan_key_miss_count() == 1, "hit is not a key miss");

    ggml_compute_params params = {};
    params.ith = 0;
    params.nth = 1;
    expect(xsai_backend_compute(&params, &dst), "add compute executes the plan");
    expect(dst_data[0] == 11.f && dst_data[1] == 22.f && dst_data[2] == 33.f && dst_data[3] == 44.f,
           "add compute wrote the sum");
    expect(xsai_backend_compute(&params, &dst), "second add compute reuses the plan");
    expect(xsai_plan_execute_count() == 2, "two executes share one plan");
    expect(xsai_plan_create_count() == xsai_plan_key_miss_count(),
           "plan-create still equals key miss after reuse");

    xsai_observe_export_t observed = {};
    xsai_observe_export(&observed);
    expect(observed.plan_create_count == xsai_plan_key_miss_count(),
           "observe plan_create matches key miss");
    expect(observed.execute_count == 2 && observed.kernel_count == observed.execute_count,
           "observe execute is the kernel sample");
}

static void test_fallback_does_not_write() {
    reset_config();
    ggml_tensor src;
    ggml_tensor dst;
    float src_data[2] = {1.f, 2.f};
    float dst_data[2] = {7.f, 8.f};
    fill_f32(&src, 2, 1, src_data);
    fill_f32(&dst, 2, 1, dst_data);
    dst.op = GGML_OP_ROPE;
    dst.src[0] = &src;

    size_t bytes = 123;
    expect(!xsai_backend_work_size(1, &dst, bytes), "unregistered rope work_size declines");
    expect(bytes == 123, "declined work_size leaves the caller size alone");

    ggml_compute_params params = {};
    params.ith = 0;
    params.nth = 1;
    expect(!xsai_backend_compute(&params, &dst), "unregistered rope compute falls back");
    expect(dst_data[0] == 7.f && dst_data[1] == 8.f, "fallback does not write the output");

    ggml_tensor rhs;
    float rhs_data[1] = {1.f};
    fill_f32(&rhs, 1, 1, rhs_data);
    dst.op = GGML_OP_ADD;
    dst.src[1] = &rhs;
    dst_data[0] = 7.f;
    dst_data[1] = 8.f;
    expect(!xsai_backend_compute(&params, &dst), "broadcast add falls back before write");
    expect(dst_data[0] == 7.f && dst_data[1] == 8.f, "broadcast add leaves the output unchanged");
}

static void test_q8_work_and_compute() {
    reset_config();
    ggml_tensor weight;
    ggml_tensor activation;
    ggml_tensor dst;
    std::memset(&weight, 0, sizeof(weight));
    std::memset(&activation, 0, sizeof(activation));
    std::memset(&dst, 0, sizeof(dst));

    unsigned char q8[34];
    std::memset(q8, 0, sizeof(q8));
    q8[0] = 0x00;
    q8[1] = 0x3c; /* fp16 1.0, little endian */
    for (int i = 0; i < 32; ++i) {
        q8[2 + i] = 1;
    }
    float act[32];
    for (int i = 0; i < 32; ++i) {
        act[i] = 1.f;
    }
    float out = 42.f;

    weight.type = GGML_TYPE_Q8_0;
    weight.ne[0] = 32;
    weight.ne[1] = 1;
    weight.ne[2] = 1;
    weight.ne[3] = 1;
    weight.nb[0] = 34;
    weight.nb[1] = 34;
    weight.nb[2] = 34;
    weight.nb[3] = 34;
    weight.data = q8;

    activation.type = GGML_TYPE_F32;
    activation.ne[0] = 32;
    activation.ne[1] = 1;
    activation.ne[2] = 1;
    activation.ne[3] = 1;
    activation.nb[0] = sizeof(float);
    activation.nb[1] = 32 * sizeof(float);
    activation.nb[2] = activation.nb[1];
    activation.nb[3] = activation.nb[1];
    activation.data = act;

    dst.type = GGML_TYPE_F32;
    dst.op = GGML_OP_MUL_MAT;
    dst.ne[0] = 1;
    dst.ne[1] = 1;
    dst.ne[2] = 1;
    dst.ne[3] = 1;
    dst.nb[0] = sizeof(float);
    dst.nb[1] = sizeof(float);
    dst.nb[2] = sizeof(float);
    dst.nb[3] = sizeof(float);
    dst.data = &out;
    dst.src[0] = &weight;
    dst.src[1] = &activation;

    const uint64_t before = xsai_plan_create_count();
    size_t bytes = 0;
    const bool planned = xsai_backend_work_size(1, &dst, bytes);
    expect(planned, "q8 work_size creates a plan");
    if (!planned) {
        return;
    }
    expect(xsai_plan_create_count() == before + 1, "q8 plan-create counted");
    expect(xsai_plan_cached_kind(&dst) == XSAI_OPERATION_GEMM,
           "M = 1 activation uses the vector form");
    ggml_compute_params params = {};
    params.ith = 0;
    params.nth = 1;
    params.wdata = nullptr;
    params.wsize = bytes;
    void * scratch = nullptr;
    if (bytes) {
        if (posix_memalign(&scratch, 64, bytes) != 0) {
            scratch = nullptr;
        }
        params.wdata = scratch;
    }
    expect(xsai_backend_compute(&params, &dst), "q8 compute executes");
    expect(out > 31.f && out < 33.f, "q8 compute is near the reference dot");
    std::printf("q8 vector out=%g workspace=%zu prepared_bytes=%llu\n", out, bytes,
                (unsigned long long) xsai_prepared_bytes());
    expect(xsai_prepared_bytes() > 0, "q8 prepare owns arena bytes");
    std::free(scratch);

    /* M = 2 reuses the same prepared weight through a GEMM plan. */
    float act2[2 * 32];
    float out2[2] = {0.f, 0.f};
    for (int i = 0; i < 2 * 32; ++i) {
        act2[i] = 1.f;
    }
    activation.ne[1] = 2;
    activation.nb[1] = 32 * sizeof(float);
    activation.nb[2] = activation.nb[1] * 2;
    activation.nb[3] = activation.nb[2];
    activation.data = act2;
    dst.ne[1] = 2;
    dst.nb[1] = sizeof(float);
    dst.nb[2] = sizeof(float) * 2;
    dst.nb[3] = dst.nb[2];
    dst.data = out2;

    size_t gemm_bytes = 0;
    const uint64_t gemm_before = xsai_plan_create_count();
    expect(xsai_backend_work_size(1, &dst, gemm_bytes), "q8 gemm work_size creates a plan");
    expect(xsai_plan_create_count() == gemm_before + 1, "gemm plan-create counted");
    expect(xsai_plan_cached_kind(&dst) == XSAI_OPERATION_GEMM,
           "M > 1 activation routes to GEMM");
    ggml_compute_params gemm_params = {};
    gemm_params.ith = 0;
    gemm_params.nth = 1;
    void * gemm_scratch = nullptr;
    if (gemm_bytes) {
        if (posix_memalign(&gemm_scratch, 64, gemm_bytes) != 0) {
            gemm_scratch = nullptr;
        }
        gemm_params.wdata = gemm_scratch;
    }
    gemm_params.wsize = gemm_bytes;
    expect(xsai_backend_compute(&gemm_params, &dst), "q8 gemm compute executes");
    expect(out2[0] > 31.f && out2[0] < 33.f && out2[1] > 31.f && out2[1] < 33.f,
           "q8 gemm writes every row");
    std::free(gemm_scratch);
}

static void test_bf16_work_and_compute() {
    reset_config();
    constexpr int64_t K = 32;
    constexpr int64_t N = 128;
    constexpr int64_t M = 64;

    alignas(64) static ggml_bf16_t weight_data[N * K];
    static float act_data[K * M];
    static float out_data[N * M];
    for (int i = 0; i < N * K; ++i) {
        weight_data[i].bits = 0x3f80; /* bf16 1.0 */
    }
    for (int i = 0; i < K * M; ++i) {
        act_data[i] = 2.f;
    }
    for (int i = 0; i < N * M; ++i) {
        out_data[i] = -1.f;
    }

    ggml_tensor weight;
    std::memset(&weight, 0, sizeof(weight));
    weight.type = GGML_TYPE_BF16;
    weight.ne[0] = K;
    weight.ne[1] = N;
    weight.ne[2] = 1;
    weight.ne[3] = 1;
    weight.nb[0] = sizeof(ggml_bf16_t);
    weight.nb[1] = K * sizeof(ggml_bf16_t);
    weight.nb[2] = N * weight.nb[1];
    weight.nb[3] = weight.nb[2];
    weight.data = weight_data;

    ggml_tensor activation;
    ggml_tensor dst;
    fill_f32(&activation, K, M, act_data);
    fill_f32(&dst, N, M, out_data);
    dst.op = GGML_OP_MUL_MAT;
    dst.src[0] = &weight;
    dst.src[1] = &activation;

    /* A bf16 weight with k % 32 == 0, n % 128 == 0, m >= 64 hands off. */
    const uint64_t created_before = xsai_plan_create_count();
    size_t bytes = 0;
    const bool planned = xsai_backend_work_size(1, &dst, bytes);
    expect(planned, "bf16 work_size creates a plan");
    if (!planned) {
        return;
    }
    expect(xsai_plan_create_count() == created_before + 1, "bf16 plan-create counted");
    /* bf16 rides the general plan cache, not the q8 one. */
    expect(xsai_plan_cached_kind(&dst) == (xsai_operation_kind_t) -1, "bf16 plan is a general plan");
    size_t again = 0;
    expect(xsai_backend_work_size(1, &dst, again), "second bf16 work_size hits");
    expect(xsai_plan_create_count() == created_before + 1, "second bf16 work_size does not create");

    ggml_compute_params params = {};
    params.ith = 0;
    params.nth = 1;
    void * scratch = nullptr;
    if (bytes) {
        if (posix_memalign(&scratch, 64, bytes) != 0) {
            scratch = nullptr;
        }
        params.wdata = scratch;
    }
    params.wsize = bytes;
    const uint64_t executed_before = xsai_plan_execute_count();
    expect(xsai_backend_compute(&params, &dst), "bf16 compute executes");
    bool all_full = true;
    for (int i = 0; i < N * M; ++i) {
        if (out_data[i] != 64.f) { /* one K of 1.0 x 2.0 */
            all_full = false;
            break;
        }
    }
    expect(all_full, "bf16 compute wrote every row and column");
    expect(xsai_backend_compute(&params, &dst), "second bf16 compute reuses the plan");
    expect(xsai_plan_execute_count() == executed_before + 2, "two bf16 executes share one plan");
    std::free(scratch);

    /* A node outside the handoff gates stays off the general plan path. The
     * library reference would accept these shapes, so a false here is the
     * adapter gate, not a plan failure. */
    size_t declined = 123;
    dst.ne[1] = 32;
    dst.nb[1] = sizeof(float);
    dst.nb[2] = sizeof(float) * 32;
    dst.nb[3] = dst.nb[2];
    activation.ne[1] = 32;
    activation.nb[1] = K * sizeof(float);
    activation.nb[2] = activation.nb[1] * 32;
    activation.nb[3] = activation.nb[2];
    expect(!xsai_backend_work_size(1, &dst, declined), "bf16 m < 64 declines");
    expect(!xsai_backend_compute(&params, &dst), "bf16 m < 64 compute falls back");
    activation.ne[1] = M;
    activation.nb[1] = K * sizeof(float);
    activation.nb[2] = activation.nb[1] * M;
    activation.nb[3] = activation.nb[2];
    dst.ne[1] = M;
    dst.nb[1] = sizeof(float);
    dst.nb[2] = sizeof(float) * M;
    dst.nb[3] = dst.nb[2];

    dst.ne[0] = 64;
    weight.ne[1] = 64;
    expect(!xsai_backend_work_size(1, &dst, declined), "bf16 n % 128 != 0 declines");
    dst.ne[0] = N;
    weight.ne[1] = N;

    weight.ne[0] = 16;
    weight.nb[1] = 16 * sizeof(ggml_bf16_t);
    weight.nb[2] = N * weight.nb[1];
    weight.nb[3] = weight.nb[2];
    activation.ne[0] = 16;
    activation.nb[1] = 16 * sizeof(float);
    activation.nb[2] = activation.nb[1] * M;
    activation.nb[3] = activation.nb[2];
    dst.src[0] = &weight;
    dst.src[1] = &activation;
    expect(!xsai_backend_work_size(1, &dst, declined), "bf16 k % 32 != 0 declines");
    weight.ne[0] = K;
    weight.nb[1] = K * sizeof(ggml_bf16_t);
    weight.nb[2] = N * weight.nb[1];
    weight.nb[3] = weight.nb[2];
    activation.ne[0] = K;
    activation.nb[1] = K * sizeof(float);
    activation.nb[2] = activation.nb[1] * M;
    activation.nb[3] = activation.nb[2];

    weight.data = (char *) weight_data + sizeof(ggml_bf16_t);
    expect(!xsai_backend_work_size(1, &dst, declined), "unaligned bf16 weight declines");
    weight.data = weight_data;
}

/* ---- FLASH_ATTN_EXT handoff -------------------------------------------- */

/* Sets a permuted {D, N, H, B} view over contiguous [B][N][H][D] memory,
 * the layout ggml_permute(0, 2, 1, 3) gives q/k/v in the llama graph. */
static void fill_fa_view(ggml_tensor * tensor, enum ggml_type type,
                         int64_t d, int64_t n, int64_t h, int64_t b,
                         void * data) {
    std::memset(tensor, 0, sizeof(*tensor));
    tensor->type = type;
    const size_t es = type == GGML_TYPE_F32 ? sizeof(float) : sizeof(ggml_fp16_t);
    tensor->ne[0] = d;
    tensor->ne[1] = n;
    tensor->ne[2] = h;
    tensor->ne[3] = b;
    tensor->nb[0] = es;
    tensor->nb[1] = es * (size_t) h * (size_t) d;
    tensor->nb[2] = es * (size_t) d;
    tensor->nb[3] = es * (size_t) n * (size_t) h * (size_t) d;
    tensor->data = data;
}

static char * fa_at(ggml_tensor * tensor, int64_t b, int64_t n, int64_t h,
                    int64_t d) {
    return (char *) tensor->data + (size_t) b * tensor->nb[3] +
           (size_t) n * tensor->nb[1] + (size_t) h * tensor->nb[2] +
           (size_t) d * tensor->nb[0];
}

static float fa_get_f32(ggml_tensor * tensor, int64_t b, int64_t n, int64_t h,
                        int64_t d) {
    return *(const float *) fa_at(tensor, b, n, h, d);
}

/* ggml_flash_attn_ext returns a permuted result with ggml axes {D, H, N, B}
 * (ggml.h: res [n_embd_v, n_head, n_batch, ne3]), so the DLPack [B, H, N, D]
 * view reads ggml axes {3, 1, 2, 0}. */
static void fill_fa_output(ggml_tensor * tensor, int64_t dv, int64_t hq,
                           int64_t nq, int64_t bq, void * data) {
    std::memset(tensor, 0, sizeof(*tensor));
    tensor->type = GGML_TYPE_F32;
    tensor->ne[0] = dv;
    tensor->ne[1] = hq;
    tensor->ne[2] = nq;
    tensor->ne[3] = bq;
    tensor->nb[0] = sizeof(float);
    tensor->nb[1] = sizeof(float) * (size_t) dv;
    tensor->nb[2] = tensor->nb[1] * (size_t) hq;
    tensor->nb[3] = tensor->nb[2] * (size_t) nq;
    tensor->data = data;
}

static float fa_out_get_f32(ggml_tensor * tensor, int64_t b, int64_t n,
                            int64_t h, int64_t d) {
    return *(const float *) ((const char *) tensor->data +
        (size_t) b * tensor->nb[3] + (size_t) n * tensor->nb[2] +
        (size_t) h * tensor->nb[1] + (size_t) d * tensor->nb[0]);
}

static void fa_set_f16(ggml_tensor * tensor, int64_t b, int64_t n, int64_t h,
                       int64_t d, float value) {
    *(ggml_fp16_t *) fa_at(tensor, b, n, h, d) = GGML_FP32_TO_FP16(value);
}

static void fill_fa_mask(ggml_tensor * tensor, int64_t nkv, int64_t nq,
                         int64_t hm, int64_t bm, void * data) {
    std::memset(tensor, 0, sizeof(*tensor));
    tensor->type = GGML_TYPE_F16;
    tensor->ne[0] = nkv;
    tensor->ne[1] = nq;
    tensor->ne[2] = hm;
    tensor->ne[3] = bm;
    tensor->nb[0] = sizeof(ggml_fp16_t);
    tensor->nb[1] = nkv * tensor->nb[0];
    tensor->nb[2] = nq * tensor->nb[1];
    tensor->nb[3] = hm * tensor->nb[2];
    tensor->data = data;
}

static void set_fa_params(ggml_tensor * op, float scale, float max_bias,
                          float softcap, int32_t prec) {
    std::memset(op->op_params, 0, sizeof(op->op_params));
    ((float *) op->op_params)[0] = scale;
    ((float *) op->op_params)[1] = max_bias;
    ((float *) op->op_params)[2] = softcap;
    ((int32_t *) op->op_params)[3] = prec;
}

static void test_flash_attn_work_and_compute() {
    reset_config();
    constexpr int64_t Bq = 2, Hq = 4, Nq = 2, DK = 2;
    constexpr int64_t Bkv = 2, Hkv = 2, Nkv = 2, DV = 2;

    alignas(64) static float q_data[Bq * Nq * Hq * DK];
    alignas(64) static ggml_fp16_t k_data[Bkv * Nkv * Hkv * DK];
    alignas(64) static ggml_fp16_t v_data[Bkv * Nkv * Hkv * DV];
    alignas(64) static ggml_fp16_t mask_data[Nq * Nkv];
    alignas(64) static float sink_data[Hq];
    alignas(64) static float out_data[Bq * Nq * Hq * DV];

    ggml_tensor q;
    ggml_tensor k;
    ggml_tensor v;
    ggml_tensor mask;
    ggml_tensor sinks;
    ggml_tensor dst;

    /* Unique per (batch, kv head, kv, d) so a wrong axis mapping shows up in
     * the output; 0.5-sized steps keep every value exact in fp16. */
    fill_fa_view(&q, GGML_TYPE_F32, DK, Nq, Hq, Bq, q_data);
    fill_fa_view(&k, GGML_TYPE_F16, DK, Nkv, Hkv, Bkv, k_data);
    fill_fa_view(&v, GGML_TYPE_F16, DV, Nkv, Hkv, Bkv, v_data);
    fill_fa_output(&dst, DV, Hq, Nq, Bq, out_data);
    for (int64_t i = 0; i < Bq * Nq * Hq * DK; ++i) {
        q_data[i] = 1.f;
    }
    for (int64_t i = 0; i < Bkv * Nkv * Hkv * DK; ++i) {
        k_data[i] = GGML_FP32_TO_FP16(1.f);
    }
    for (int64_t b = 0; b < Bkv; ++b) {
        for (int64_t n = 0; n < Nkv; ++n) {
            for (int64_t h = 0; h < Hkv; ++h) {
                for (int64_t d = 0; d < DV; ++d) {
                    fa_set_f16(&v, b, n, h, d,
                               100.f * b + 10.f * h + 1.f * n + 0.5f * d);
                }
            }
        }
    }
    for (int64_t i = 0; i < Bq * Nq * Hq * DV; ++i) {
        out_data[i] = -7.f;
    }

    /* scale = 0 makes every score equal, so the output is the uniform
     * softmax average over KV. The expected value pins the [B, H, N, D]
     * mapping of q/k/v/dst and the batch/head -> KV mapping. */
    dst.op = GGML_OP_FLASH_ATTN_EXT;
    dst.src[0] = &q;
    dst.src[1] = &k;
    dst.src[2] = &v;
    dst.src[3] = nullptr;
    dst.src[4] = nullptr;
    set_fa_params(&dst, 0.f, 0.f, 0.f, GGML_PREC_F32);

    xsai_plan_cache_clear();
    xsai_plan_cache_reset_counts();
    xsai_observe_reset();

    size_t bytes = 0;
    const bool planned = xsai_backend_work_size(1, &dst, bytes);
    expect(planned, "fa work_size creates a plan");
    if (!planned) {
        return;
    }
    expect(bytes > 0, "fa workspace is nonzero");
    expect(xsai_plan_cached_kind(&dst) == (xsai_operation_kind_t) -1, "fa plan is a general plan");
    const uint64_t created = xsai_plan_create_count();
    size_t again = 0;
    expect(xsai_backend_work_size(1, &dst, again), "second fa work_size hits");
    expect(again == bytes, "fa workspace is stable across calls");
    expect(xsai_plan_create_count() == created, "second fa work_size does not create");

    void * scratch = nullptr;
    if (posix_memalign(&scratch, 64, bytes) != 0) {
        scratch = nullptr;
    }
    expect(scratch != nullptr, "fa workspace allocated");
    ggml_compute_params params = {};
    params.ith = 0;
    params.nth = 1;
    params.wdata = scratch;
    params.wsize = bytes;

    expect(xsai_backend_compute(&params, &dst), "fa compute executes");
    bool mapping_ok = true;
    for (int64_t b = 0; b < Bq; ++b) {
        for (int64_t h = 0; h < Hq; ++h) {
            for (int64_t i = 0; i < Nq; ++i) {
                for (int64_t d = 0; d < DV; ++d) {
                    const float want = 100.f * b + 10.f * (h / 2) + 0.5f + 0.5f * d;
                    if (std::fabs(fa_out_get_f32(&dst, b, i, h, d) - want) > 1e-3f) {
                        mapping_ok = false;
                    }
                }
            }
        }
    }
    expect(mapping_ok, "fa q/k/v/dst axis mapping matches the uniform mean");

    for (int64_t i = 0; i < Bq * Nq * Hq * DV; ++i) {
        out_data[i] = -7.f;
    }
    const uint64_t executed_before = xsai_plan_execute_count();
    expect(xsai_backend_compute(&params, &dst), "second fa compute reuses the plan");
    expect(xsai_plan_execute_count() == executed_before + 1, "two fa executes share one plan");

    /* Mask [Nkv, Nq, 1, 1] over F16: row i keeps KV i and hides the other
     * column, which pins the mask's batch/head/Nq/Nkv axes. */
    fill_fa_mask(&mask, Nkv, Nq, 1, 1, mask_data);
    for (int64_t i = 0; i < Nq; ++i) {
        for (int64_t j = 0; j < Nkv; ++j) {
            mask_data[i * Nkv + j] = GGML_FP32_TO_FP16(j == i ? 0.f : -10000.f);
        }
    }
    dst.src[3] = &mask;
    size_t mask_bytes = 0;
    expect(xsai_backend_work_size(1, &dst, mask_bytes), "fa mask work_size creates a plan");
    expect(mask_bytes == bytes, "fa mask workspace matches the no-mask size");
    expect(xsai_backend_compute(&params, &dst), "fa mask compute executes");
    bool mask_ok = true;
    for (int64_t b = 0; b < Bq; ++b) {
        for (int64_t h = 0; h < Hq; ++h) {
            for (int64_t i = 0; i < Nq; ++i) {
                for (int64_t d = 0; d < DV; ++d) {
                    const float want = 100.f * b + 10.f * (h / 2) + 1.f * i + 0.5f * d;
                    if (std::fabs(fa_out_get_f32(&dst, b, i, h, d) - want) > 1e-3f) {
                        mask_ok = false;
                    }
                }
            }
        }
    }
    expect(mask_ok, "fa mask axes select the intended KV entry");

    /* F32 sinks [Hq] add one more exp(0 - 0) = 1 term to the denominator. */
    dst.src[3] = nullptr;
    fill_f32(&sinks, Hq, 1, sink_data);
    for (int64_t h = 0; h < Hq; ++h) {
        sink_data[h] = 0.f;
    }
    dst.src[4] = &sinks;
    size_t sink_bytes = 0;
    expect(xsai_backend_work_size(1, &dst, sink_bytes), "fa sinks work_size creates a plan");
    expect(sink_bytes == bytes, "fa sinks workspace matches the no-sink size");
    expect(xsai_backend_compute(&params, &dst), "fa sinks compute executes");
    bool sink_ok = true;
    for (int64_t b = 0; b < Bq; ++b) {
        for (int64_t h = 0; h < Hq; ++h) {
            for (int64_t i = 0; i < Nq; ++i) {
                for (int64_t d = 0; d < DV; ++d) {
                    const float want =
                        (2.f * (100.f * b + 10.f * (h / 2) + 0.5f * d) + 1.f) / 3.f;
                    if (std::fabs(fa_out_get_f32(&dst, b, i, h, d) - want) > 1e-3f) {
                        sink_ok = false;
                    }
                }
            }
        }
    }
    expect(sink_ok, "fa sinks merge into the softmax denominator");
    dst.src[4] = nullptr;

    std::free(scratch);

    /* Nodes outside the handoff subset decline and leave the output alone.
     * The library 4-D mode would also reject most of these, so a false here
     * is the adapter gate, not a plan failure. */
    size_t declined = 123;
    k.type = GGML_TYPE_F32;
    expect(!xsai_backend_work_size(1, &dst, declined), "fa f32 K/V declines");
    out_data[0] = -7.f;
    expect(!xsai_backend_compute(&params, &dst), "fa f32 K/V compute falls back");
    expect(out_data[0] == -7.f, "fa fallback does not write the output");
    k.type = GGML_TYPE_F16;

    v.nb[0] = sizeof(float);
    expect(!xsai_backend_work_size(1, &dst, declined), "fa transposed V declines");
    v.nb[0] = sizeof(ggml_fp16_t);

    mask.type = GGML_TYPE_F32;
    dst.src[3] = &mask;
    expect(!xsai_backend_work_size(1, &dst, declined), "fa f32 mask declines");
    mask.type = GGML_TYPE_F16;
    dst.src[3] = nullptr;

    set_fa_params(&dst, 0.f, 1.f, 0.f, GGML_PREC_F32);
    expect(!xsai_backend_work_size(1, &dst, declined), "fa max_bias without mask declines");
    set_fa_params(&dst, 0.f, 0.f, 0.f, GGML_PREC_F32);

    set_fa_params(&dst, 0.f, 0.f, 0.f, 5);
    expect(!xsai_backend_work_size(1, &dst, declined), "fa unknown precision declines");
    set_fa_params(&dst, 0.f, 0.f, 0.f, GGML_PREC_F32);
}

static void test_placement_probe() {
    reset_config();
    ggml_backend_buffer_type dummy_buft = {};
    ggml_backend_buffer dummy = {};
    dummy.buft = &dummy_buft;
    dummy.context = nullptr;
    dummy.size = 0;

    unsigned char q8[34] = {};
    q8[0] = 0x00;
    q8[1] = 0x3c; /* fp16 1.0 */
    ggml_tensor weight;
    std::memset(&weight, 0, sizeof(weight));
    weight.type = GGML_TYPE_Q8_0;
    weight.ne[0] = 32;
    weight.ne[1] = 1;
    weight.ne[2] = 1;
    weight.ne[3] = 1;
    weight.nb[0] = 34;
    weight.nb[1] = 34;
    weight.nb[2] = 34;
    weight.nb[3] = 34;
    weight.data = q8;
    weight.buffer = &dummy;

    float act[32] = {};
    float out = 0.f;
    ggml_tensor activation;
    ggml_tensor dst;
    fill_f32(&activation, 32, 1, act);
    fill_f32(&dst, 1, 1, &out);
    dst.op = GGML_OP_MUL_MAT;
    dst.src[0] = &weight;
    dst.src[1] = &activation;

    expect(xsai_backend_placement_supports(&dummy_buft, &dst), "q8 mul_mat placement claims");

    weight.type = GGML_TYPE_F16;
    expect(!xsai_backend_placement_supports(&dummy_buft, &dst),
           "non-q8 mul_mat placement declines");
    weight.type = GGML_TYPE_Q8_0;

    dst.op = GGML_OP_GET_ROWS;
    expect(xsai_backend_placement_supports(&dummy_buft, &dst),
           "non mul_mat placement stays permissive");
    dst.op = GGML_OP_MUL_MAT;

    dummy.size = 34;
    weight.type = GGML_TYPE_F16;
    expect(xsai_backend_placement_supports(&dummy_buft, &dst),
           "real buffer placement stays permissive");
    dummy.size = 0;
    weight.type = GGML_TYPE_Q8_0;

    dummy.buft = nullptr;
    expect(xsai_backend_placement_supports(&dummy_buft, &dst),
           "foreign buffer is not a placement probe");
    dummy.buft = &dummy_buft;
}

int main() {
    test_backend_config();
    test_add_reuses_plan();
    test_fallback_does_not_write();
    test_q8_work_and_compute();
    test_bf16_work_and_compute();
    test_flash_attn_work_and_compute();
    test_placement_probe();
    xsai_plan_cache_clear();
    reset_config();
    if (g_failures) {
        std::printf("xsai-backend-test failures=%d\n", g_failures);
        return 1;
    }
    std::printf("xsai-backend-test pass\n");
    return 0;
}
