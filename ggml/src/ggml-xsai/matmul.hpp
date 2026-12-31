#pragma once

#include "ggml-backend.h"
#include <xsai/memory/pool.hpp>
#include <xsai/bitmte.hpp>

namespace ggml::xsai_backend {

inline bool disjoint(const ggml_tensor * lhs, const ggml_tensor * rhs) {
    const auto left = reinterpret_cast<uintptr_t>(lhs->data);
    const auto right = reinterpret_cast<uintptr_t>(rhs->data);
    return left <= right ? right - left >= ggml_nbytes(lhs) : left - right >= ggml_nbytes(rhs);
}

bool resident(ggml_backend_buffer_type_t type, const ggml_tensor * tensor);
bool supports_matmul(const ggml_tensor * op);
void lm_head_ame(ggml_tensor * op, int ith, int nth, void * userdata);
struct BitActivation {
    const ggml_tensor * source = nullptr;
    const void * data = nullptr;
    int64_t m = 0, k = 0;
    int ab = 0, wb = 0;
    xsai::BitScale scale = xsai::BitScale::direct;
    xsai::memory::Allocation<uint8_t> codes;
    xsai::memory::Allocation<xsai::BitRow> rows;
};

inline bool packed_type(ggml_type type) {
    return type == GGML_TYPE_I1_S || type == GGML_TYPE_I2_S;
}

bool matmul(ggml_tensor * op, const ggml_tensor * activation = nullptr, BitActivation * bits = nullptr);
void invalidate(ggml_backend_buffer_t buffer);
void clear_weight_cache();

#ifdef GGML_XSAI_FUSED_Q8
struct ActivationCache {
    const ggml_tensor * source = nullptr;
    int format = 0;
    bool used = false;
    xsai::memory::Allocation<int8_t> codes;
    xsai::memory::Allocation<float> scales;

    bool project(ggml_tensor * product, bool glu);
    bool matches(const ggml_tensor * product) const;
#ifdef GGML_XSAI_PROJECTIONS
    bool project_channel(ggml_tensor * const * products, int count, bool glu);
#endif
    bool prepare(const ggml_tensor * product, bool glu);
};
#ifdef GGML_XSAI_PROJECTIONS
void trace_projection(const ggml_tensor * product, const char * route);
#endif
#endif

}
