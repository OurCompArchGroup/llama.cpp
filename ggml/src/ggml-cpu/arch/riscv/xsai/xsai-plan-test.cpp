#include "xsai-plan.h"

#include <cstdio>
#include <cstring>
#include <cstdint>

static int g_failures = 0;

static void expect(bool cond, const char * name) {
    if (cond) {
        std::printf("PASS %s\n", name);
    } else {
        std::printf("FAIL %s\n", name);
        ++g_failures;
    }
}

/* Q8_0 row: one fp16 scale followed by 32 int8 codes per 34-byte block. */
static void pack_row(uint8_t * dst, uint16_t scale_bits, int8_t code, int64_t k) {
    const int64_t blocks = (k + 31) / 32;
    std::memset(dst, 0, (size_t) blocks * 34u);
    for (int64_t block = 0; block < blocks; ++block) {
        std::memcpy(dst + block * 34, &scale_bits, sizeof(scale_bits));
        const int64_t base = block * 32;
        const int64_t valid = k - base < 32 ? k - base : 32;
        std::memset(dst + block * 34 + 2, code, (size_t) valid);
    }
}

static xsai_q8_key make_key(xsai_operation_kind_t op, int64_t m, int64_t n, int64_t k,
                            uint64_t generation, const void * identity,
                            const xsai_prepared_weight_t * prepared) {
    xsai_q8_key key = {};
    key.kind = op;
    key.m = m;
    key.n = n;
    key.k = k;
    key.blocks = (k + 31) / 32;
    key.weight_generation = generation;
    key.weight_identity = identity;
    key.prepared_weight = prepared;
    xsai_q8_key_seal(&key);
    return key;
}

int main() {
    const int64_t n = 2;
    const int64_t k = 32;
    const int64_t m = 2;
    float activation[m * k];
    float single_activation[k];
    uint8_t packed[n * 34];
    for (int64_t i = 0; i < m * k; ++i) {
        activation[i] = 1.0f;
    }
    for (int64_t i = 0; i < k; ++i) {
        single_activation[i] = 1.0f;
    }
    for (int64_t row = 0; row < n; ++row) {
        pack_row(packed + row * 34, 0x3c00, 1, k); /* fp16 1.0 */
    }

    int weight_tensor = 0;
    int vector_tensor = 0;
    int wide_tensor = 0;
    int other_op = 0;

    xsai_plan_cache_clear();
    xsai_plan_cache_reset_counts();
    expect(xsai_weight_refresh_q8(&weight_tensor, packed, n, k, 1) ==
               XSAI_STATUS_SUCCESS,
           "Q8 refresh converts and prepares the weight");
    const xsai_prepared_weight_t * prepared = xsai_weight_prepared(&weight_tensor);
    expect(prepared != nullptr, "refresh publishes a prepared weight");
    expect(xsai_prepared_bytes() > 0, "prepared weight reports owned bytes");

    xsai_q8_key key = make_key(XSAI_OPERATION_GEMM, m, n, k, 1, &weight_tensor, prepared);
    expect(key.fingerprint != 0, "template call fingerprints");
    expect(xsai_q8_cache_get_or_create(&other_op, &key, nullptr) != nullptr,
           "first work_size creates a plan");
    xsai_executor_t * plan = xsai_q8_cache_lookup(&other_op, &key);
    expect(plan != nullptr, "lookup finds the cached plan");
    expect(xsai_plan_cached_kind(&other_op) == XSAI_OPERATION_GEMM,
           "M > 1 caches a GEMM plan");

    expect(xsai_executor_scratch_bytes() > 0,
           "executor owns dynamic I8 scratch");

    float out_a[m * n];
    float out_b[m * n];
    std::memset(out_a, 0, sizeof(out_a));
    std::memset(out_b, 0, sizeof(out_b));
    xsai_q8_bind bind = {activation, out_a};
    expect(xsai_q8_cache_execute(plan, &key, &bind) == XSAI_STATUS_SUCCESS,
           "first execute succeeds");
    /* amax=1 -> scale 1/127 and codes 127; weight code 1 scale 1; K=32. */
    bool values_ok = true;
    for (float value : out_a) {
        values_ok = values_ok && value == 32.0f;
    }
    expect(values_ok, "GEMM output matches the dequantized product");

    const uint64_t creates_before_reuse = xsai_plan_create_count();
    expect(xsai_q8_cache_get_or_create(&other_op, &key, nullptr) == plan,
           "second work_size returns the same plan");
    expect(xsai_plan_create_count() == creates_before_reuse,
           "second work_size does not create");
    expect(xsai_plan_cache_hit_count() == 1, "second work_size hits the cache");

    bind.output = out_b;
    expect(xsai_q8_cache_execute(plan, &key, &bind) == XSAI_STATUS_SUCCESS,
           "output pointer refresh executes the same plan");
    bool refreshed_ok = true;
    for (int i = 0; i < m * n; ++i) {
        refreshed_ok = refreshed_ok && out_b[i] == out_a[i];
    }
    expect(refreshed_ok, "refreshed output matches the first execute");

    /* M = 1 is the vector form through the same prepared weight. */
    xsai_q8_key vector =
        make_key(XSAI_OPERATION_GEMM, 1, n, k, 1, &weight_tensor, prepared);
    expect(vector.fingerprint != key.fingerprint,
           "vector and matrix keys differ");
    xsai_executor_t * vector_plan =
        xsai_q8_cache_get_or_create(&vector_tensor, &vector, nullptr);
    expect(vector_plan != nullptr, "M = 1 creates a plan");
    expect(xsai_plan_cached_kind(&vector_tensor) == XSAI_OPERATION_GEMM,
           "M = 1 caches a GEMM plan");
    expect(xsai_executor_scratch_bytes() > 0,
           "vector executor owns scratch");
    float vector_out[n];
    std::memset(vector_out, 0, sizeof(vector_out));
    xsai_q8_bind vector_bind = {single_activation, vector_out};
    expect(xsai_q8_cache_execute(vector_plan, &vector, &vector_bind) ==
               XSAI_STATUS_SUCCESS,
           "vector form executes over the prepared weight");
    bool vector_ok = true;
    for (float value : vector_out) {
        vector_ok = vector_ok && value == 32.0f;
    }
    expect(vector_ok, "vector output matches the dequantized product");

    /* A different K needs its own prepared weight and its own plan. */
    const int64_t wide_k = 40;
    uint8_t wide_packed[n * 2 * 34];
    for (int64_t row = 0; row < n; ++row) {
        pack_row(wide_packed + row * 2 * 34, 0x3c00, 1, wide_k);
    }
    expect(xsai_weight_refresh_q8(&wide_tensor, wide_packed, n, wide_k, 1) ==
               XSAI_STATUS_SUCCESS,
           "K = 40 weight prepares");
    xsai_q8_key wide = make_key(XSAI_OPERATION_GEMM, m, n, wide_k, 1, &wide_tensor,
                                xsai_weight_prepared(&wide_tensor));
    const uint64_t creates_before_wide = xsai_plan_create_count();
    xsai_executor_t * wide_plan =
        xsai_q8_cache_get_or_create(&vector_tensor, &wide, nullptr);
    expect(wide_plan != nullptr,
           "changing K creates a new plan");
    expect(xsai_plan_create_count() == creates_before_wide + 1,
           "changing K increments plan create");

    /* Repreparing the weight retires every op plan before the weight plan. */
    xsai_destroy_order_reset();
    expect(xsai_weight_refresh_q8(&weight_tensor, packed, n, k, 2) ==
               XSAI_STATUS_SUCCESS,
           "generation refresh replaces the weight plan");
    expect(xsai_destroy_order_ok(),
           "refresh destroys op plans before the weight plan");
    const xsai_prepared_weight_t * regenerated = xsai_weight_prepared(&weight_tensor);
    expect(regenerated != nullptr && xsai_prepared_weight_ready(regenerated),
           "refresh publishes a ready prepared weight");
    xsai_q8_key life = make_key(XSAI_OPERATION_GEMM, m, n, k, 2, &weight_tensor,
                                regenerated);
    const uint64_t creates_before_life = xsai_plan_create_count();
    xsai_executor_t * life_plan =
        xsai_q8_cache_get_or_create(&other_op, &life, nullptr);
    expect(life_plan != nullptr &&
               xsai_plan_create_count() == creates_before_life + 1,
           "the refreshed weight creates a new op plan");
    expect(xsai_q8_cache_lookup(&other_op, &key) == nullptr,
           "the old generation key no longer matches");
    expect(xsai_executor_scratch_bytes() > 0,
           "refreshed executor owns scratch");
    float life_out[m * n];
    std::memset(life_out, 0, sizeof(life_out));
    xsai_q8_bind life_bind = {activation, life_out};
    expect(xsai_q8_cache_execute(life_plan, &life, &life_bind) ==
               XSAI_STATUS_SUCCESS,
           "refreshed prepared weight executes");

    /* Per-row requantization: code 3 with fp16 scale 0.5 dequantizes to 1.5,
     * becomes row scale 1.5/127 with code 127, and the product is 1.5 * K. */
    int scale_tensor = 0;
    const int64_t scale_k = 40;
    uint8_t scale_packed[2 * 34];
    pack_row(scale_packed, 0x3800, 3, scale_k); /* fp16 0.5 */
    expect(xsai_weight_refresh_q8(&scale_tensor, scale_packed, 1, scale_k, 1) ==
               XSAI_STATUS_SUCCESS,
           "fractional fp16 scale prepares");
    float scale_activation[scale_k];
    for (float & value : scale_activation) {
        value = 1.0f;
    }
    xsai_q8_key scaled = make_key(XSAI_OPERATION_GEMM, 1, 1, scale_k, 1, &scale_tensor,
                                  xsai_weight_prepared(&scale_tensor));
    xsai_executor_t * scale_plan =
        xsai_q8_cache_get_or_create(&vector_tensor, &scaled, nullptr);
    expect(scale_plan != nullptr && xsai_executor_scratch_bytes() > 0,
           "scaled weight creates an executor with scratch");
    float scale_out = 0.0f;
    xsai_q8_bind scale_bind = {scale_activation, &scale_out};
    expect(xsai_q8_cache_execute(scale_plan, &scaled, &scale_bind) ==
               XSAI_STATUS_SUCCESS &&
               scale_out == 3.0f * 0.5f * (float) scale_k,
           "per-channel requantization preserves the dequantized product");

    const size_t live_before = xsai_plan_cache_live();
    const void * keep[] = {&other_op};
    xsai_plan_cache_retain(keep, 1);
    expect(xsai_plan_cache_live() == 1 && live_before > 1,
           "graph rebuild drops plans for nodes that are gone");

    xsai_plan_cache_clear();
    expect(xsai_plan_cache_live() == 0, "cache clear destroys plans");

    xsai_weight_release(&weight_tensor);
    xsai_weight_release(&wide_tensor);
    xsai_weight_release(&scale_tensor);
    expect(xsai_weight_prepared(&weight_tensor) == nullptr,
           "release drops the weight plan");
    expect(xsai_destroy_order_ok(),
           "release destroys op plans before the weight plan");
    return g_failures == 0 ? 0 : 1;
}
