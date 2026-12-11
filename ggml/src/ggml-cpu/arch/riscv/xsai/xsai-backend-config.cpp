#include "xsai-backend.h"

#include "xsai-observe.h"

#include <atomic>
#include <mutex>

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
std::atomic<bool> g_initialized{false};
std::mutex g_init_mutex;

void commit_defaults_locked() {
    g_features.store(k_default_features, std::memory_order_relaxed);
    xsai_observe_set_enabled(0);
    g_initialized.store(true, std::memory_order_release);
}

void ensure_initialized() {
    if (g_initialized.load(std::memory_order_acquire)) {
        return;
    }
    std::lock_guard<std::mutex> lock(g_init_mutex);
    if (!g_initialized.load(std::memory_order_relaxed)) {
        commit_defaults_locked();
    }
}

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

extern "C" enum xsai_backend_config_status xsai_backend_config_set(
        const xsai_backend_config_t * config) {
    if (config == nullptr) {
        return XSAI_BACKEND_CONFIG_INVALID_ARGUMENT;
    }
    if (config->struct_size != sizeof(*config) ||
        config->abi_version != XSAI_BACKEND_CONFIG_ABI_VERSION) {
        return XSAI_BACKEND_CONFIG_UNSUPPORTED_ABI;
    }
    if (config->reserved != 0) {
        return XSAI_BACKEND_CONFIG_INVALID_ARGUMENT;
    }
    if ((config->enabled_features & ~k_supported_features) != 0) {
        return XSAI_BACKEND_CONFIG_UNSUPPORTED_FEATURES;
    }

    std::lock_guard<std::mutex> lock(g_init_mutex);
    if (g_initialized.load(std::memory_order_relaxed)) {
        return XSAI_BACKEND_CONFIG_ALREADY_INITIALIZED;
    }
    g_features.store(config->enabled_features, std::memory_order_release);
    xsai_observe_set_enabled(
        (config->enabled_features & XSAI_BACKEND_FEATURE_OBSERVE) != 0);
    g_initialized.store(true, std::memory_order_release);
    return XSAI_BACKEND_CONFIG_OK;
}

extern "C" bool xsai_backend_config_get(xsai_backend_config_t * config) {
    if (config == nullptr) {
        return false;
    }
    std::lock_guard<std::mutex> lock(g_init_mutex);
    *config = {
        /* .struct_size      = */ sizeof(*config),
        /* .abi_version      = */ XSAI_BACKEND_CONFIG_ABI_VERSION,
        /* .reserved         = */ 0,
        /* .enabled_features = */
            g_features.load(std::memory_order_acquire),
    };
    return true;
}

extern "C" bool xsai_backend_config_is_initialized(void) {
    return g_initialized.load(std::memory_order_acquire);
}

extern "C" uint64_t xsai_backend_enabled_features(void) {
    ensure_initialized();
    return g_features.load(std::memory_order_acquire);
}

#if defined(XSAI_BACKEND_TEST_API)
extern "C" void xsai_backend_config_reset_for_test(void) {
    std::lock_guard<std::mutex> lock(g_init_mutex);
    g_features.store(k_default_features, std::memory_order_relaxed);
    xsai_observe_set_enabled(0);
    g_initialized.store(false, std::memory_order_release);
}
#endif
