#pragma once

#include <cstring>

// SigLIP non-overlapping 14x14 RGB patches. Each row is a contiguous
// CHW patch with one K tail, not a separately padded row per channel.
namespace bitvla_patch {
constexpr int side = 224, patch = 14, grid = side / patch, tokens = grid * grid;
constexpr int features = 1152, depth = 3 * patch * patch, stride = (depth + 31) / 32 * 32;

inline void unfold(const float * src, float * dst, int ith = 0, int nth = 1) {
    for (int t = ith; t < tokens; t += nth) {
        float * out = dst + t * stride;
        const int offset = ((t / grid) * side + t % grid) * patch;
        for (int c = 0; c < 3; ++c) {
            for (int y = 0; y < patch; ++y) {
                const float * row = src + offset + (c * side + y) * side;
                std::memcpy(out, row, patch * sizeof(float));
                out += patch;
            }
        }
        std::memset(out, 0, (stride - depth) * sizeof(float));
    }
}

template<class BF16>
inline void pad_weights(const BF16 * src, BF16 * dst) {
    static_assert(sizeof(BF16) == 2, "expected BF16");
    for (int i = 0; i < features; ++i) {
        std::memcpy(dst + i * stride, src + i * depth, depth * sizeof(BF16));
        std::memset(dst + i * stride + depth, 0, (stride - depth) * sizeof(BF16));
    }
}
}
