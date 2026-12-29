#pragma once

#include <cstdlib>
#include <stdexcept>
#include <string>

// The GGUF quantization version describes the container. BitVLA's projection
// policy is independent of that number and of the I1_S/I2_S storage choice.
inline bool bitvla_use_v2(const std::string & recipe) {
    const char * legacy = std::getenv("BITVLA_QUANT");
    const std::string selected = legacy && *legacy ? legacy : (recipe.empty() ? "v1" : recipe);
    if (selected != "v1" && selected != "v2") {
        throw std::runtime_error("expected BitVLA recipe v1 or v2");
    }
    if (!recipe.empty() && recipe != selected) {
        throw std::runtime_error("BITVLA_QUANT conflicts with bitvla.quant_version");
    }
    return selected == "v2";
}

// Resolve once at model load. A legacy GGUF has no axis field, even for v2.
// A model's KV cache must never be reused with a different axis.
inline bool bitvla_v_sequence(bool v2, const std::string & stored, const char * branch_key) {
    std::string axis = "head_dim";
    auto apply = [&](const char * key, const char * value) {
        if (!value || !*value) {
            return;
        }
        if (std::string(value) != "sequence" && std::string(value) != "head_dim") {
            throw std::runtime_error(std::string(key) + " must be sequence or head_dim");
        }
        axis = value;
    };
    apply("BitVLA GGUF V axis", stored.c_str());
    apply("BITVLA_V_QUANT_AXIS", std::getenv("BITVLA_V_QUANT_AXIS"));
    apply(branch_key, std::getenv(branch_key));
    return v2 && axis == "sequence";
}

// FA only controls the QK/PV arithmetic. Projection bits and KV quantization
// continue to follow the model recipe, including for the v2 BF16 control.
inline bool bitvla_binary_fa(bool v2, const char * branch_key) {
    auto read = [v2](const char * key, bool fallback) {
        const char * value = std::getenv(key);
        if (!value || !*value) {
            return fallback;
        }
        const std::string mode(value);
        if (mode == "auto") {
            return v2;
        }
        if (mode == "bf16") {
            return false;
        }
        if (mode == "a8-w1" && v2) {
            return true;
        }
        throw std::runtime_error(std::string(key) + " must be auto, bf16 or (v2 only) a8-w1");
    };
    return read(branch_key, read("BITVLA_FA_MODE", v2));
}

// Cache representation is fixed for the model lifetime, including decoding.
inline bool bitvla_direct_pack() {
    const char * value = std::getenv("BITVLA_KV_PACK");
    if (!value || !*value || std::string(value) == "legacy") {
        return false;
    }
    if (std::string(value) != "direct") {
        throw std::runtime_error("BITVLA_KV_PACK must be legacy or direct");
    }
    return true;
}
