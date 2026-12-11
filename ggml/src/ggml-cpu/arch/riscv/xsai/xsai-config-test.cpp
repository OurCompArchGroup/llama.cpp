#include "xsai-backend.h"

#include "xsai-observe.h"

#include <cstdint>
#include <cstdio>

static int g_failures = 0;

static void expect(bool condition, const char * name) {
    std::printf("%s %s\n", condition ? "PASS" : "FAIL", name);
    if (!condition) {
        ++g_failures;
    }
}

int main() {
    xsai_backend_config_t config = {};
    xsai_backend_config_default(nullptr);
    xsai_backend_config_default(&config);

    expect(config.struct_size == sizeof(config), "default struct size");
    expect(config.abi_version == XSAI_BACKEND_CONFIG_ABI_VERSION, "default ABI version");
    expect(config.reserved == 0, "default reserved field");
    expect((config.enabled_features & XSAI_BACKEND_FEATURE_Q8) != 0, "default Q8 route");
    expect((config.enabled_features & XSAI_BACKEND_FEATURE_BF16) != 0, "default BF16 route");
    expect((config.enabled_features & XSAI_BACKEND_FEATURE_FLASH_ATTENTION) != 0,
           "default FlashAttention route");
    expect((config.enabled_features & XSAI_BACKEND_FEATURE_FLASH_VALIDATE) == 0,
           "default validation disabled");
    expect((config.enabled_features & XSAI_BACKEND_FEATURE_OBSERVE) == 0,
           "default observation disabled");
    expect(!xsai_backend_config_is_initialized(), "defaults are not committed by default()");

    xsai_backend_config_t actual = {};
    expect(xsai_backend_config_get(&actual), "get accepts a valid destination");
    expect(actual.enabled_features == config.enabled_features, "get reports pending defaults");
    expect(!xsai_backend_config_is_initialized(), "get does not commit configuration");
    expect(!xsai_backend_config_get(nullptr), "get rejects null");

    expect(xsai_backend_config_set(nullptr) == XSAI_BACKEND_CONFIG_INVALID_ARGUMENT,
           "set rejects null");

    xsai_backend_config_t invalid = config;
    invalid.abi_version += 1;
    expect(xsai_backend_config_set(&invalid) == XSAI_BACKEND_CONFIG_UNSUPPORTED_ABI,
           "reject incompatible ABI");

    invalid = config;
    invalid.struct_size -= 1;
    expect(xsai_backend_config_set(&invalid) == XSAI_BACKEND_CONFIG_UNSUPPORTED_ABI,
           "reject incompatible struct size");

    invalid = config;
    invalid.reserved = 1;
    expect(xsai_backend_config_set(&invalid) == XSAI_BACKEND_CONFIG_INVALID_ARGUMENT,
           "reject nonzero reserved field");

    invalid = config;
    invalid.enabled_features |= UINT64_C(1) << 63;
    expect(xsai_backend_config_set(&invalid) == XSAI_BACKEND_CONFIG_UNSUPPORTED_FEATURES,
           "reject unknown feature bit");
    expect(!xsai_backend_config_is_initialized(), "invalid configs do not initialize");

    config.enabled_features =
        XSAI_BACKEND_FEATURE_Q8 |
        XSAI_BACKEND_FEATURE_OBSERVE;
    expect(xsai_backend_config_set(&config) == XSAI_BACKEND_CONFIG_OK,
           "set supported feature mask");
    expect(xsai_backend_config_is_initialized(), "set commits configuration");
    expect(xsai_backend_enabled_features() == config.enabled_features, "feature mask is retained");
    expect(xsai_observe_enabled() == 1, "observation follows typed feature mask");

    actual = {};
    expect(xsai_backend_config_get(&actual), "get returns active configuration");
    expect(actual.enabled_features == config.enabled_features, "get returns active feature mask");

    invalid = config;
    invalid.enabled_features = 0;
    expect(xsai_backend_config_set(&invalid) == XSAI_BACKEND_CONFIG_ALREADY_INITIALIZED,
           "reject post-initialization mutation");
    expect(xsai_backend_enabled_features() == config.enabled_features,
           "rejected mutation leaves active features unchanged");

    xsai_backend_config_reset_for_test();
    expect(!xsai_backend_config_is_initialized(), "test reset clears initialization");
    expect(xsai_backend_enabled_features() ==
           (XSAI_BACKEND_FEATURE_Q8 |
            XSAI_BACKEND_FEATURE_BF16 |
            XSAI_BACKEND_FEATURE_FLASH_ATTENTION),
           "first query commits defaults");
    expect(xsai_backend_config_is_initialized(), "first query marks config initialized");

    xsai_backend_config_default(&config);
    expect(xsai_backend_config_set(&config) == XSAI_BACKEND_CONFIG_ALREADY_INITIALIZED,
           "defaults remain immutable after first query");
    xsai_backend_config_reset_for_test();

    if (g_failures != 0) {
        std::fprintf(stderr, "XSAI_CONFIG_FAIL failures=%d\n", g_failures);
        return 1;
    }

    std::printf("XSAI_CONFIG_OK\n");
    return 0;
}
