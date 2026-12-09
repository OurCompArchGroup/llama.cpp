#include "xsai-backend.h"

#include "xsai-observe.h"

#include <atomic>

namespace {

constexpr uint64_t k_default_features =
    XSAI_BACKEND_FEATURE_Q8 |
    XSAI_BACKEND_FEATURE_BF16 |
    XSAI_BACKEND_FEATURE_FLASH_ATTENTION;

constexpr uint64_t k_supported_features =
    k_default_features |
    XSAI_BACKEND_FEATURE_FLASH_VALIDATE |
    XSAI_BACKEND_FEATURE_OBSERVE;

std::atomic<uint64_t> g_features{k_default_features};

}  // namespace

extern "C" void xsai_backend_config_default(xsai_backend_config_t * config) {
    if (config == nullptr) {
        return;
    }
    *config = {
        /* .struct_size      = */ sizeof(*config),
        /* .abi_version      = */ XSAI_BACKEND_CONFIG_ABI_VERSION,
        /* .reserved         = */ 0,
        /* .enabled_features = */ k_default_features,
    };
}

extern "C" bool xsai_backend_config_set(const xsai_backend_config_t * config) {
    if (config == nullptr ||
        config->struct_size != sizeof(*config) ||
        config->abi_version != XSAI_BACKEND_CONFIG_ABI_VERSION ||
        config->reserved != 0 ||
        (config->enabled_features & ~k_supported_features) != 0) {
        return false;
    }

    g_features.store(config->enabled_features, std::memory_order_release);
    xsai_observe_set_enabled(
        (config->enabled_features & XSAI_BACKEND_FEATURE_OBSERVE) != 0);
    return true;
}

extern "C" void xsai_backend_config_get(xsai_backend_config_t * config) {
    if (config == nullptr) {
        return;
    }
    *config = {
        /* .struct_size      = */ sizeof(*config),
        /* .abi_version      = */ XSAI_BACKEND_CONFIG_ABI_VERSION,
        /* .reserved         = */ 0,
        /* .enabled_features = */
            g_features.load(std::memory_order_acquire),
    };
}

extern "C" uint64_t xsai_backend_enabled_features(void) {
    return g_features.load(std::memory_order_acquire);
}
