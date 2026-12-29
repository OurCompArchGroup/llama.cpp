#pragma once

#include <cstdint>

struct ggml_tensor;

namespace ggml::xsai_backend {

bool native_attention(ggml_tensor * op);
bool supports_op(const ggml_tensor * op);
bool compute_op(ggml_tensor * op);
bool weighted_norm(ggml_tensor * norm, ggml_tensor * mul);
bool swiglu(const ggml_tensor * op, int64_t offset, int64_t count, float * dst);
#ifdef GGML_XSAI_FUSED_Q8
void quantize_swiglu(const ggml_tensor * op, int64_t width, int8_t * codes, float * scales);
#endif

}
