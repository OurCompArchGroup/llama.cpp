find_package(xsai-blas CONFIG REQUIRED)

ggml_add_backend_library(ggml-xsai
    ggml-xsai.cpp
    matmul.cpp
    ops.cpp)
target_compile_features(ggml-xsai PRIVATE cxx_std_20)
target_link_libraries(ggml-xsai PRIVATE xsai-blas::xsai-blas)
option(GGML_XSAI_FUSED_Q8 "Share Q8 activations and quantize SwiGLU directly" OFF)
if (GGML_XSAI_FUSED_Q8)
    target_compile_definitions(ggml-xsai PRIVATE GGML_XSAI_FUSED_Q8)
endif()
