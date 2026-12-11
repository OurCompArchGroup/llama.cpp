if (NOT DEFINED XSAI_SOURCE_DIR)
    message(FATAL_ERROR "XSAI_SOURCE_DIR is required")
endif()

file(GLOB XSAI_ADAPTER_SOURCES
    "${XSAI_SOURCE_DIR}/xsai-backend.cpp"
    "${XSAI_SOURCE_DIR}/xsai-backend-config.cpp"
    "${XSAI_SOURCE_DIR}/xsai-plan.cpp"
    "${XSAI_SOURCE_DIR}/xsai-observe.cpp"
    "${XSAI_SOURCE_DIR}/xsai-fusion.cpp")

set(XSAI_ADAPTER_HEADERS
    "${XSAI_SOURCE_DIR}/xsai-backend.h"
    "${XSAI_SOURCE_DIR}/xsai-plan.h"
    "${XSAI_SOURCE_DIR}/xsai-observe.h"
    "${XSAI_SOURCE_DIR}/xsai-fusion.h")

foreach (source IN LISTS XSAI_ADAPTER_SOURCES XSAI_ADAPTER_HEADERS)
    file(READ "${source}" contents)
    string(REGEX MATCH "(^|[^A-Za-z_])getenv[ \t]*\\(" found "${contents}")
    if (found)
        message(FATAL_ERROR "runtime getenv is forbidden in XSAI adapter source: ${source}")
    endif()
endforeach()

message(STATUS "XSAI adapter has no getenv-based runtime configuration")
