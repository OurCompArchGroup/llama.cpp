#include "dispatch/operator.hpp"
#include "kernel.hpp"

extern "C" const unsigned char peak_mode;
extern "C" void peak_row(const float *, const float *, float *, int8_t *, float *) noexcept;
#ifdef PEAK_DIAGNOSTIC
extern "C" int printf_(const char *, ...);
#endif
namespace xsai {
#if defined(XSAI_BLAS_HAS_XSAI_KERNELS)
void kernel::ame::DownPanel::produce(int64_t start,
                                     int64_t count,
                                     int64_t depth,
                                     float *scratch) const noexcept {
  for (int64_t row = start; row < start + count; ++row) {
    const auto offset = row * depth;
    if (peak_mode & 2) {
      peak_row(gate + offset, up + offset, scratch, codes + offset, scales + row);
      continue;
    }
#if defined(XSAI_BLAS_FAST_SWIGLU)
    kernel::rvv::swiglu_fast_fp32(gate + offset, up + offset, scratch, depth);
#else
    kernel::rvv::swiglu_fp32(gate + offset, up + offset, scratch, depth);
#endif
    kernel::rvv::quantize_f32_i8(scratch, codes + offset, scales + row, depth, int(depth));
  }
}
#endif
namespace {

Status validate(const TensorView &input,
                const TensorView *up,
                const Activation &activation,
                const Projection *projections,
                size_t count,
                ProjectionOptions options) noexcept {
  const auto scratch = options.scratch;
  if ((!scratch.data && scratch.bytes) ||
      scratch.bytes > UINTPTR_MAX - reinterpret_cast<uintptr_t>(scratch.data)) {
    return Status::invalid_argument;
  }
  const auto bound = [&](const TensorView &view) {
    return view.valid() && view.storage() && view.span_bytes() &&
           !ops::touches(view, scratch.data, scratch.bytes);
  };
  const auto &codes = activation.codes;
  const auto &scales = activation.scales;
  const auto &shape = input.shape();
  if (!bound(input) || !bound(codes) || !bound(scales) || shape.rank() != 2 ||
      codes.shape() != shape || scales.shape() != Shape{shape[0]} ||
      (up && (!bound(*up) || up->shape() != shape))) {
    return Status::invalid_argument;
  }
  if (!input.compact() || input.dtype() != DType::fp32()) {
    return Status::unsupported;
  }
  const auto aliases_input = [&](const TensorView &view) {
    return ops::overlaps(view, input) || (up && ops::overlaps(view, *up));
  };
  if (aliases_input(codes) || aliases_input(scales) || ops::overlaps(codes, scales)) {
    return Status::invalid_argument;
  }
  for (size_t index = 0; index < count; ++index) {
    const auto &weight = projections[index].weight;
    const auto &output = projections[index].output;
    if (!bound(weight.codes) || !bound(weight.scale) || !bound(output) ||
        aliases_input(output) || ops::overlaps(codes, weight.codes) ||
        ops::overlaps(codes, weight.scale) || ops::overlaps(scales, weight.codes) ||
        ops::overlaps(scales, weight.scale) || ops::overlaps(output, codes) ||
        ops::overlaps(output, scales)) {
      return Status::invalid_argument;
    }
    const TensorView *const inputs[] = {&codes, &scales, &weight.codes, &weight.scale};
    ops::Route route;
    const auto status = ops::select({ops::Op::gemm_q8,
                                     4,
                                     ops::Views::indirect(inputs),
                                     1,
                                     &output,
                                     {.format = weight.format},
                                     {options.product}},
                                    route);
    if (status != Status::success) {
      return status;
    }
    if (scratch.data && route.bytes) {
      memory::Storage borrowed;
      const auto fit = borrowed.allocate(route.bytes, route.alignment, scratch);
      if (fit != Status::success) {
        return fit;
      }
    }
  }
  for (size_t index = 0; index < count; ++index) {
    const auto &output = projections[index].output;
    for (size_t other = 0; other < count; ++other) {
      const auto &weight = projections[other].weight;
      if (ops::overlaps(output, weight.codes) || ops::overlaps(output, weight.scale) ||
          (other < index && ops::overlaps(output, projections[other].output))) {
        return Status::invalid_argument;
      }
    }
  }
  return Status::success;
}

Status project(const Activation &activation,
               const Projection &projection,
               ProjectionOptions options) noexcept {
  return gemm_q8(activation.codes,
                 activation.scales,
                 projection.weight,
                 projection.output,
                 {options.product},
                 options.scratch);
}

}

Status project_down(const TensorView &gate,
                    const TensorView &up,
                    const Activation &activation,
                    const Projection &down,
                    ProjectionOptions options) noexcept {
  auto status = validate(gate, &up, activation, &down, 1, options);
  if (status != Status::success) {
    return status;
  }
#if defined(XSAI_BLAS_HAS_XSAI_KERNELS)
  constexpr int64_t panel = 128;
  constexpr int64_t depth = 3072;
  constexpr int64_t columns = 1024;
  memory::Storage storage;
  auto scratch = options.scratch;
  if (!scratch.data && options.product == Backend::ame && options.quantizer == Backend::rvv &&
      gate.shape() == Shape{2 * panel, depth} && down.output.shape() == Shape{2 * panel, columns}) {
    constexpr size_t bytes = 2 * panel * panel * sizeof(int32_t);
    status = storage.allocate(bytes, 64, {}, Backend::ame);
    if (status != Status::success) {
      return status;
    }
    scratch = {storage.data(), bytes};
  }
  if (options.product == Backend::ame && options.quantizer == Backend::rvv &&
      gate.shape() == Shape{2 * panel, depth} && up.compact() &&
      up.dtype() == DType::fp32() && down.output.dtype() == DType::fp32() &&
      down.output.shape() == Shape{2 * panel, columns} && scratch.data &&
      reinterpret_cast<uintptr_t>(scratch.data) % 64 == 0 &&
      scratch.bytes >= 2 * panel * panel * sizeof(int32_t)) {
    if (peak_mode & 1) {
      for (int64_t row = 0; row < panel; ++row) {
        const auto offset = row * depth;
        peak_row(gate.data<float>() + offset, up.data<float>() + offset,
                 static_cast<float *>(scratch.data), activation.codes.data<int8_t>() + offset,
                 activation.scales.data<float>() + row);
      }
    } else {
      status = swiglu_quantize(gate.slice(0, 0, panel),
                             up.slice(0, 0, panel),
                             activation.codes.slice(0, 0, panel),
                             activation.scales.slice(0, 0, panel),
                             Q8Scale::token,
                             {options.quantizer},
                             scratch);
    }
    if (status != Status::success) {
      return status;
    }
    const kernel::ame::DownPanel next{gate.data<float>(),
                                      up.data<float>(),
                                      activation.codes.data<int8_t>(),
                                      activation.scales.data<float>()};
    auto *first = static_cast<int32_t *>(scratch.data);
    kernel::ame::gemm_q8(next.codes,
                         next.scales,
                         down.weight.codes.data<int8_t>(),
                         down.weight.scale.data<float>(),
                         down.output.data<float>(),
                         2 * panel,
                         columns,
                         depth,
                         false,
                         first,
                         first + panel * panel,
                         &next);
#ifdef PEAK_DIAGNOSTIC
    printf_("PEAK mode=%u\n", unsigned(peak_mode));
#endif
    return Status::success;
  }
#endif
  status = swiglu_quantize(gate,
                           up,
                           activation.codes,
                           activation.scales,
                           Q8Scale::token,
                           {options.quantizer},
                           options.scratch);
  return status == Status::success ? project(activation, down, options) : status;
}

Status project_shared(const TensorView &input,
                      const Activation &activation,
                      const Projection *projections,
                      size_t count,
                      ProjectionOptions options) noexcept {
  if (!projections || count < 2 || count > SIZE_MAX / sizeof(Projection)) {
    return Status::invalid_argument;
  }
  auto status = validate(input, nullptr, activation, projections, count, options);
  if (status != Status::success) {
    return status;
  }
  if (options.quantizer == Backend::rvv && input.shape() == Shape{256, 1024} &&
      activation.codes.compact() && activation.scales.compact() &&
      activation.codes.dtype() == DType::i8() && activation.scales.dtype() == DType::fp32()) {
    const auto *values = input.data<float>();
    auto *codes = activation.codes.data<int8_t>();
    auto *scales = activation.scales.data<float>();
    kernel::rvv::quantize_f32_i8(values, codes, scales, 256 * 1024, 1024);
#ifdef CHECK_SHARED
    alignas(64) int8_t reference[1024];
    float scale;
    size_t nonzero = 0;
    for (int64_t row = 0; row < 256; ++row) {
      status = quantize(input.slice(0, row, 1), {reference, {1, 1024}}, {&scale, {1}},
                        Format::q8_tensor, {options.quantizer});
      if (status != Status::success ||
          __builtin_bit_cast(uint32_t, scale) != __builtin_bit_cast(uint32_t, scales[row])) {
        __builtin_trap();
      }
      for (size_t column = 0; column < 1024; ++column) {
        if (reference[column] != codes[row * 1024 + column]) {
          __builtin_trap();
        }
        nonzero += reference[column] != 0;
      }
    }
    printf_("SHARED_BITS count=%u codes=262144 scales=256 nonzero=%u errors=0\n",
            unsigned(count), unsigned(nonzero));
#endif
  } else {
    for (int64_t row = 0; row < input.shape()[0]; ++row) {
      status = quantize(input.slice(0, row, 1),
                        activation.codes.slice(0, row, 1),
                        activation.scales.slice(0, row, 1),
                        Format::q8_tensor,
                        {options.quantizer});
      if (status != Status::success) {
        return status;
      }
    }
  }
  for (size_t index = 0; index < count; ++index) {
    status = project(activation, projections[index], options);
    if (status != Status::success) {
      return status;
    }
  }
  return Status::success;
}

}
