#pragma once

#include <xsai/dispatch.h>
#include <xsai/operations.h>
#include <xsai/types.h>
#include <xsai/weights.h>

#include <stddef.h>
#include <stdint.h>

/*
 * Metadata-stable identity of one GEMM executor over a Q8_0-derived
 * INT8_PER_CHANNEL prepared weight. The hash covers typed tensor metadata,
 * attributes, dispatch options and prepared-weight identity, but never data
 * pointers or workspace.
 */
struct xsai_q8_key {
    uint64_t fingerprint;
    xsai_operation_kind_t kind;
    int64_t m;
    int64_t k;
    int64_t n;
    int64_t blocks;
    uint64_t weight_generation;
    const void * weight_identity;
    const xsai_prepared_weight_t * prepared_weight;
};

struct xsai_q8_bind {
    const void * activation;
    void * output;
    void * workspace;
    size_t workspace_size;
};

/* One call's typed metadata and storage. */
struct xsai_q8_call {
    xsai_tensor_t inputs[3];
    xsai_tensor_t output;
    int64_t a_shape[2];
    int64_t b_shape[2];
    int64_t b_strides[2];
    int64_t scale_shape[2];
    int64_t scale_strides[2];
    int64_t c_shape[2];
    xsai_gemm_attributes_t attributes;
    xsai_operation_t operation;
};

uint64_t xsai_operation_fingerprint(const xsai_operation_t * operation);

bool xsai_q8_key_seal(xsai_q8_key * key);
void xsai_q8_call_init(const xsai_q8_key * key, const xsai_q8_bind * bind,
                       xsai_q8_call * parts);

xsai_executor_t * xsai_q8_cache_get_or_create(
    const void * op, const xsai_q8_key * key,
    xsai_status_t * status_out = nullptr);
xsai_executor_t * xsai_q8_cache_lookup(
    const void * op, const xsai_q8_key * key);
xsai_status_t xsai_q8_cache_execute(
    xsai_executor_t * executor, const xsai_q8_key * key,
    const xsai_q8_bind * bind);

/* Operation kind cached for op, or -1. Diagnostic and test hook. */
xsai_operation_kind_t xsai_plan_cached_kind(const void * op);

xsai_status_t xsai_executor_read_requirements(
    const xsai_executor_t * executor,
    xsai_workspace_requirements_t * requirements);

uint64_t xsai_plan_create_count(void);
uint64_t xsai_plan_cache_hit_count(void);
uint64_t xsai_plan_key_miss_count(void);
uint64_t xsai_plan_execute_count(void);
uint64_t xsai_prepared_bytes(void);
uint64_t xsai_prepared_peak_bytes(void);
void xsai_plan_cache_reset_counts(void);
void xsai_plan_cache_clear(void);
size_t xsai_plan_cache_live(void);

/*
 * Q8_0 bytes -> INT8_PER_CHANNEL prepared weight. Load-time conversion dequantizes
 * the fp16 block scales and int8 codes, then requantizes every row against its
 * own maximum into adapter-owned [N, K] int8 codes and [N] fp32 scales.
 */
xsai_status_t xsai_weight_refresh_q8(
    const void * tensor,
    const void * q8_data,
    int64_t rows,
    int64_t logical_k,
    uint64_t generation);
void xsai_weight_release(const void * tensor);
const xsai_prepared_weight_t * xsai_weight_prepared(const void * tensor);
uint64_t xsai_weight_generation(const void * tensor);

uint64_t xsai_executor_destroy_count(void);
uint64_t xsai_prepared_weight_destroy_count(void);
int xsai_destroy_order_ok(void);
void xsai_destroy_order_reset(void);

#ifdef __cplusplus
extern "C" {
#endif
void xsai_plan_cache_retain(const void * const * ops, size_t count);
#ifdef __cplusplus
}
#endif

/* Same cache as the GEMM entries. The key is the typed metadata fingerprint. */
xsai_executor_t * xsai_general_cache_get_or_create(
    const void * op, uint64_t key, const xsai_operation_t * operation_template,
    xsai_status_t * status_out = nullptr);
xsai_executor_t * xsai_general_cache_lookup(const void * op, uint64_t key);
xsai_status_t xsai_general_cache_execute(
    xsai_executor_t * executor, const xsai_operation_t * operation,
    void * workspace, size_t workspace_size);
