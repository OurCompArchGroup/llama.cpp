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

    config.enabled_features =
        XSAI_BACKEND_FEATURE_Q8 |
        XSAI_BACKEND_FEATURE_OBSERVE;
    expect(xsai_backend_config_set(&config), "set supported feature mask");
    expect(xsai_backend_enabled_features() == config.enabled_features, "feature mask is retained");
    expect(xsai_observe_enabled() == 1, "observation follows typed feature mask");

    xsai_backend_config_t actual = {};
    xsai_backend_config_get(&actual);
    expect(actual.enabled_features == config.enabled_features, "get returns active feature mask");

    xsai_backend_config_t invalid = config;
    invalid.abi_version += 1;
    expect(!xsai_backend_config_set(&invalid), "reject incompatible ABI");

    invalid = config;
    invalid.struct_size -= 1;
    expect(!xsai_backend_config_set(&invalid), "reject incompatible struct size");

    invalid = config;
    invalid.reserved = 1;
    expect(!xsai_backend_config_set(&invalid), "reject nonzero reserved field");

    invalid = config;
    invalid.enabled_features |= UINT64_C(1) << 63;
    expect(!xsai_backend_config_set(&invalid), "reject unknown feature bit");

    config.enabled_features = 0;
    expect(xsai_backend_config_set(&config), "accept disabled routing");
    expect(xsai_backend_enabled_features() == 0, "disabled routing is retained");
    expect(xsai_observe_enabled() == 0, "disabled routing disables observation");

    xsai_backend_config_default(&config);
    expect(xsai_backend_config_set(&config), "restore defaults");

    if (g_failures != 0) {
        std::fprintf(stderr, "XSAI_CONFIG_FAIL failures=%d\n", g_failures);
        return 1;
    }

    std::printf("XSAI_CONFIG_OK\n");
    return 0;
}
