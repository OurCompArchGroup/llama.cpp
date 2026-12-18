#pragma once

#include "ggml-backend.h"

#ifdef __cplusplus
extern "C" {
#endif

GGML_BACKEND_API ggml_backend_reg_t ggml_backend_xsai_reg(void);

enum ggml_xsai_q8_format {
    GGML_XSAI_Q8_CHANNEL = 1,
    GGML_XSAI_Q8_TENSOR = 2,
};

GGML_BACKEND_API bool ggml_backend_xsai_quantize_q8(const struct ggml_tensor * weight,
                                                   struct ggml_tensor * codes,
                                                   struct ggml_tensor * scales,
                                                   enum ggml_xsai_q8_format format);

GGML_BACKEND_API bool ggml_backend_xsai_bind_q8(struct ggml_tensor * product,
                                               struct ggml_tensor * codes,
                                               struct ggml_tensor * scales,
                                               enum ggml_xsai_q8_format format);

#ifdef __cplusplus
}
#endif
