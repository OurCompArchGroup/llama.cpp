#pragma once

#include "ggml-backend.h"
#include "ggml.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

struct ggml_compute_params;

#define XSAI_BACKEND_CONFIG_ABI_VERSION 1u

enum xsai_backend_feature {
    XSAI_BACKEND_FEATURE_Q8                = 1u << 0,
    XSAI_BACKEND_FEATURE_BF16              = 1u << 1,
    XSAI_BACKEND_FEATURE_FLASH_ATTENTION   = 1u << 2,
    XSAI_BACKEND_FEATURE_FLASH_VALIDATE    = 1u << 3,
    XSAI_BACKEND_FEATURE_OBSERVE           = 1u << 4,
};

enum xsai_backend_config_status {
    XSAI_BACKEND_CONFIG_OK = 0,
    XSAI_BACKEND_CONFIG_INVALID_ARGUMENT = 1,
    XSAI_BACKEND_CONFIG_UNSUPPORTED_ABI = 2,
    XSAI_BACKEND_CONFIG_UNSUPPORTED_FEATURES = 3,
    XSAI_BACKEND_CONFIG_ALREADY_INITIALIZED = 4,
};

/*
 * Versioned backend configuration. The default enables Q8, BF16 and
 * FlashAttention routing and leaves diagnostics-only behavior off.
 *
 * This is an initialization-time parameter, not an algorithm knob. Call
 * xsai_backend_config_set() at most once, before the first backend/device
 * query. If no explicit configuration is supplied, the first query commits
 * the defaults. Route selection is stable for the lifetime of the process.
 */
typedef struct xsai_backend_config {
    size_t   struct_size;
    uint32_t abi_version;
    uint32_t reserved;
    uint64_t enabled_features;
} xsai_backend_config_t;

#ifdef __cplusplus
extern "C" {
#endif

void xsai_backend_config_default(xsai_backend_config_t * config);
enum xsai_backend_config_status xsai_backend_config_set(const xsai_backend_config_t * config);
bool xsai_backend_config_get(xsai_backend_config_t * config);
bool xsai_backend_config_is_initialized(void);

/* Internal route-adapter view of the initialized feature mask. */
uint64_t xsai_backend_enabled_features(void);

#if defined(XSAI_BACKEND_TEST_API)
/* Restores the process-global config between standalone test cases. */
void xsai_backend_config_reset_for_test(void);
#endif

ggml_backend_buffer_type_t ggml_backend_cpu_xsai_buffer_type(void);

/* Graph planning notifies the adapter. The pointer is not copied. */
void xsai_backend_note_graph(const struct ggml_cgraph * graph);

/* Drop cached plans whose nodes are not in this graph. */
void xsai_plan_cache_retain(const void * const * ops, size_t count);

/* One-shot route, plan, and observe summary. Safe to call more than once. */
void xsai_backend_print_report(void);

void xsai_backend_q8_refresh(const struct ggml_tensor * tensor, uint64_t generation);
void xsai_backend_q8_release(const struct ggml_tensor * tensor);
uint64_t xsai_backend_host_generation(const struct ggml_tensor * tensor);

#ifdef __cplusplus
}
#endif

#ifdef __cplusplus
/* Weight placement probe used by the extra buffer type's supports_op(). */
bool xsai_backend_placement_supports(ggml_backend_buffer_type_t self, const struct ggml_tensor * op);
bool xsai_backend_q8_work_size(const struct ggml_tensor * op, uint64_t weight_generation, size_t & size);
bool xsai_backend_q8_compute(struct ggml_compute_params * params, struct ggml_tensor * op, uint64_t weight_generation);
bool xsai_backend_work_size(int n_threads, const struct ggml_tensor * op, size_t & size);
bool xsai_backend_compute(struct ggml_compute_params * params, struct ggml_tensor * op);
#endif
