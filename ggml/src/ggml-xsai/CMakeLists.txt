find_package(xsai-blas CONFIG REQUIRED)
if (NOT XSAI_BLAS_PACKED_API EQUAL 2)
    message(FATAL_ERROR "ggml-xsai requires xsai-blas packed API 2. Reinstall matching headers and archive.")
endif()
if (CMAKE_SYSTEM_PROCESSOR MATCHES "riscv64" AND NOT XSAI_BLAS_NATIVE_BITMTE)
    message(STATUS "xsai-blas lacks native BitMTE. Packed projections will use the CPU backend.")
endif()

ggml_add_backend_library(ggml-xsai
    ggml-xsai.cpp
    matmul.cpp
    bitvla-attention.cpp
    ops.cpp)
target_compile_features(ggml-xsai PRIVATE cxx_std_20)
target_link_libraries(ggml-xsai PRIVATE xsai-blas::xsai-blas)
option(GGML_XSAI_FUSED_Q8 "Share Q8 activations and quantize SwiGLU directly" ON)
if (GGML_XSAI_FUSED_Q8)
    target_compile_definitions(ggml-xsai PRIVATE GGML_XSAI_FUSED_Q8)
endif()
option(GGML_XSAI_PROJECTIONS "Use xsai-blas channel projection operators" ON)
if (GGML_XSAI_PROJECTIONS)
    if (NOT GGML_XSAI_FUSED_Q8)
        message(FATAL_ERROR "GGML_XSAI_PROJECTIONS requires GGML_XSAI_FUSED_Q8=ON")
    endif()
    target_compile_definitions(ggml-xsai PRIVATE GGML_XSAI_PROJECTIONS)
endif()
