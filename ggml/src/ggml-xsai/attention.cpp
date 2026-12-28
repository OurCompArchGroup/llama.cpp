#include "dispatch/operator.hpp"
#include "runtime/parallel.hpp"
#include "kernel.hpp"
#include "attention/schedule.hpp"
#include "fp_math.hpp"

#include <limits.h>
#include <string.h>

namespace xsai::kernel::attention {
bool flash_pair(const FloatingData<uint16_t> &, void *) noexcept;
}

namespace xsai::ops {
namespace {

float read_scale(const TensorView &scale, int64_t offset) noexcept {
  if (scale.dtype() == DType::fp32()) {
    return scale.data<float>()[offset];
  }
  const auto bits = scale.data<uint16_t>()[offset];
  return scale.dtype() == DType::fp16() ? kernel::f16_to_f32(bits)
                                        : kernel::bf16_to_f32(bits);
}

template <class Query = float>
kernel::attention::FloatingData<Query> floating_data(const Call &call) noexcept {
  if (!call.outputs[0].shape().elements()) {
    return {};
  }
  const auto &query = call.inputs[0];
  const auto &key = call.inputs[1];
  const auto &value = call.inputs[2];
  const bool has_mask = call.params.has_mask;
  const bool has_sinks = call.params.has_sinks;
  return {.query = query.data<Query>(),
          .key = key.data<uint16_t>(),
          .value = value.data<uint16_t>(),
          .mask = has_mask ? call.inputs[3].data<uint16_t>() : nullptr,
          .sinks = has_sinks ? call.inputs[3 + has_mask].data<float>() : nullptr,
          .output = call.outputs[0].data<float>(),
          .batches_q = query.shape()[0],
          .heads_q = query.shape()[1],
          .query_length = query.shape()[2],
          .key_dim = query.shape()[3],
          .value_dim = value.shape()[3],
          .batches_kv = key.shape()[0],
          .heads_kv = key.shape()[1],
          .kv_length = key.shape()[2],
          .batches_mask = has_mask ? call.inputs[3].shape()[0] : 1,
          .heads_mask = has_mask ? call.inputs[3].shape()[1] : 1,
          .query_batch_stride = query.stride(0),
          .query_head_stride = query.stride(1),
          .query_token_stride = query.stride(2),
          .key_batch_stride = key.stride(0),
          .key_head_stride = key.stride(1),
          .key_token_stride = key.stride(2),
          .value_batch_stride = value.stride(0),
          .value_head_stride = value.stride(1),
          .value_token_stride = value.stride(2),
          .mask_batch_stride = has_mask ? call.inputs[3].stride(0) : 0,
          .mask_head_stride = has_mask ? call.inputs[3].stride(1) : 0,
          .mask_token_stride = has_mask ? call.inputs[3].stride(2) : 0,
          .output_batch_stride = call.outputs[0].stride(0),
          .output_head_stride = call.outputs[0].stride(1),
          .output_token_stride = call.outputs[0].stride(2),
          .scale = call.params.scale,
          .softcap = call.params.logit_softcap,
          .max_bias = call.params.max_bias};
}

Status run_i8_scalar(const Call &call, void *scratch) noexcept {
  const auto &query = call.inputs[0];
  const auto &key = call.inputs[1];
  const auto &value = call.inputs[2];
  kernel::attention::run_i8<kernel::generic::gemm_microkernel,
                            kernel::generic::softmax_online_tile_fp32,
                            kernel::generic::flash_attention_update_i8,
                            kernel::generic::AttentionTile::rows,
                            kernel::generic::AttentionTile::columns,
                            kernel::generic::AttentionTile::depth,
                            false>(query.data<int8_t>(),
                                   key.data<int8_t>(),
                                   value.data<int8_t>(),
                                   read_scale(call.inputs[3], 0),
                                   read_scale(call.inputs[4], 0),
                                   read_scale(call.inputs[5], 0),
                                   call.outputs[0].data<float>(),
                                   query.shape()[0],
                                   key.shape()[0],
                                   query.shape()[1],
                                   call.params.scale,
                                   scratch);
  return Status::success;
}

Status run_f32q_scalar(const Call &call, void *scratch) noexcept {
  kernel::attention::run_f32q<kernel::generic::convert_f16_f32,
                              kernel::generic::flash_attention_qk_f32,
                              kernel::generic::flash_attention_update_f32,
                              kernel::generic::softmax_online_tile_fp32>(
      floating_data(call), scratch);
  return Status::success;
}

#if defined(XSAI_BLAS_HAS_XSAI_KERNELS)
Status run_f32q_rvv(const Call &call, void *scratch) noexcept {
  kernel::attention::run_f32q<kernel::rvv::convert_f16_f32,
                              kernel::rvv::flash_attention_qk_f32,
                              kernel::rvv::flash_attention_update_f32,
                              kernel::rvv::softmax_online_tile_fp32>(
      floating_data(call), scratch);
  return Status::success;
}

template <class Query = float>
Status
run_floating(const Call &call, void *scratch, int width, bool reuse = false) noexcept {
  if (width == 128) {
    kernel::attention::run_floating_ame<kernel::rvv::convert_f32_bf16,
                                        kernel::rvv::convert_f16_bf16,
                                        kernel::rvv::pack_value_bf16,
                                        kernel::ame::gemm_microkernel,
                                        kernel::ame::row_major::gemm_microkernel,
                                        kernel::rvv::softmax_online_tile_fp32>(
        floating_data<Query>(call), scratch, width, width, reuse);
  } else {
    kernel::attention::run_floating_ame<kernel::rvv::convert_f32_bf16,
                                        kernel::rvv::convert_f16_bf16,
                                        kernel::rvv::pack_value_bf16,
                                        kernel::ame64::gemm_microkernel,
                                        kernel::ame64::row_major::gemm_microkernel,
                                        kernel::rvv::softmax_online_tile_fp32>(
        floating_data<Query>(call), scratch, width, width);
  }
  return Status::success;
}

Status run_f32q_ame128(const Call &call, void *scratch) noexcept {
  return run_floating(call, scratch, 128);
}

Status run_f32q_reuse128(const Call &call, void *scratch) noexcept {
  return run_floating(call, scratch, 128, true);
}

Status run_f32q_ame64(const Call &call, void *scratch) noexcept {
  return run_floating(call, scratch, 64);
}

Status run_bf16_ame128(const Call &call, void *scratch) noexcept {
  if (kernel::attention::flash_pair(floating_data<uint16_t>(call), scratch)) {
    return Status::success;
  }
  return run_floating<uint16_t>(call, scratch, 128);
}

Status run_i8_ame128(const Call &call, void *scratch) noexcept {
  const auto &query = call.inputs[0];
  const auto &key = call.inputs[1];
  const auto &value = call.inputs[2];
  kernel::attention::run_i8<kernel::ame::gemm_microkernel,
                            kernel::rvv::softmax_online_tile_fp32,
                            kernel::rvv::flash_attention_update_i8,
                            128,
                            128,
                            64,
                            true>(query.data<int8_t>(),
                                  key.data<int8_t>(),
                                  value.data<int8_t>(),
                                  read_scale(call.inputs[3], 0),
                                  read_scale(call.inputs[4], 0),
                                  read_scale(call.inputs[5], 0),
                                  call.outputs[0].data<float>(),
                                  query.shape()[0],
                                  key.shape()[0],
                                  query.shape()[1],
                                  call.params.scale,
                                  scratch);
  return Status::success;
}

Status run_i8_ame64(const Call &call, void *scratch) noexcept {
  const auto &query = call.inputs[0];
  const auto &key = call.inputs[1];
  const auto &value = call.inputs[2];
  kernel::attention::run_i8<kernel::ame64::gemm_microkernel,
                            kernel::rvv::softmax_online_tile_fp32,
                            kernel::rvv::flash_attention_update_i8,
                            64,
                            64,
                            64,
                            true>(query.data<int8_t>(),
                                  key.data<int8_t>(),
                                  value.data<int8_t>(),
                                  read_scale(call.inputs[3], 0),
                                  read_scale(call.inputs[4], 0),
                                  read_scale(call.inputs[5], 0),
                                  call.outputs[0].data<float>(),
                                  query.shape()[0],
                                  key.shape()[0],
                                  query.shape()[1],
                                  call.params.scale,
                                  scratch);
  return Status::success;
}
#endif

#if defined(XSAI_BLAS_HAS_VFEXP2_KERNELS)
Status run_i8_vfexp2_128(const Call &call, void *scratch) noexcept {
  const auto &query = call.inputs[0];
  return kernel::ame_vfexp2::flash_attention_i8(query.data<int8_t>(),
                                                call.inputs[1].data<int8_t>(),
                                                call.inputs[2].data<int8_t>(),
                                                read_scale(call.inputs[3], 0),
                                                read_scale(call.inputs[4], 0),
                                                read_scale(call.inputs[5], 0),
                                                call.outputs[0].data<float>(),
                                                query.shape()[0],
                                                call.inputs[1].shape()[0],
                                                query.shape()[1],
                                                call.params.scale,
                                                scratch);
}

Status run_i8_vfexp2_64(const Call &call, void *scratch) noexcept {
  const auto &query = call.inputs[0];
  return kernel::ame64_vfexp2::flash_attention_i8(query.data<int8_t>(),
                                                  call.inputs[1].data<int8_t>(),
                                                  call.inputs[2].data<int8_t>(),
                                                  read_scale(call.inputs[3], 0),
                                                  read_scale(call.inputs[4], 0),
                                                  read_scale(call.inputs[5], 0),
                                                  call.outputs[0].data<float>(),
                                                  query.shape()[0],
                                                  call.inputs[1].shape()[0],
                                                  query.shape()[1],
                                                  call.params.scale,
                                                  scratch);
}
#endif

bool dense_last_axis(const TensorView &tensor,
                     uint8_t rank,
                     bool interleaved = false) noexcept {
  if (tensor.shape().rank() != rank) {
    return false;
  }
  if (tensor.compact()) {
    return true;
  }
  if (rank == 2) {
    return false;
  }
  for (uint8_t axis = 0; axis < rank; ++axis) {
    if (tensor.shape()[axis] < 0 || tensor.stride(axis) < 0) {
      return false;
    }
    if (axis + 1 < rank && tensor.stride(axis) <= 0) {
      return false;
    }
  }
  if (tensor.stride(rank - 1) != 1) {
    return false;
  }
  uint64_t span = 1;
  const bool token_major =
      interleaved && rank == 4 && tensor.stride(1) < tensor.stride(2);
  for (uint8_t index = rank; index-- > 0;) {
    const auto axis = token_major && (index == 1 || index == 2) ? 3 - index : index;
    const uint64_t extent = static_cast<uint64_t>(tensor.shape()[axis]);
    const uint64_t stride = static_cast<uint64_t>(tensor.stride(axis));
    if (extent > 1 && stride < span) {
      return false;
    }
    if (extent == 0) {
      span = 0;
    } else if (extent > 1) {
      if (stride > (UINT64_MAX - span) / (extent - 1)) {
        return false;
      }
      span += (extent - 1) * stride;
    }
  }
  return true;
}

Status validate_i8(const Call &call) noexcept {
  if (call.params.logit_softcap != 0 || call.params.max_bias != 0) {
    return Status::unsupported;
  }
  if (call.input_count != 6 || call.output_count != 1 || !call.inputs ||
      !call.outputs) {
    return Status::invalid_argument;
  }
  const TensorView &query = call.inputs[0];
  const TensorView &key = call.inputs[1];
  const TensorView &value = call.inputs[2];
  const TensorView &output = call.outputs[0];
  if (!dense_last_axis(query, 2) || !dense_last_axis(key, 2) ||
      !dense_last_axis(value, 2) || !dense_last_axis(output, 2)) {
    return Status::unsupported;
  }
  if (query.dtype() != DType::i8() || key.dtype() != DType::i8() ||
      value.dtype() != DType::i8() || output.dtype() != DType::fp32()) {
    return Status::unsupported;
  }
  if (call.params.query_format != Format::q8_tensor ||
      call.params.kv_format != Format::q8_tensor) {
    return Status::unsupported;
  }
  for (uint32_t index = 3; index < 6; ++index) {
    const auto &scale = call.inputs[index];
    if (scale.dtype() != DType::fp32() || !scale.shape().valid() ||
        scale.shape().elements() != 1 || !scale.compact()) {
      return Status::invalid_argument;
    }
  }
  const int64_t query_length = query.shape()[0];
  const int64_t head_dim = query.shape()[1];
  const int64_t kv_length = key.shape()[0];
  if (head_dim != key.shape()[1] || head_dim != value.shape()[1] ||
      kv_length != value.shape()[0] || output.shape()[0] != query_length ||
      output.shape()[1] != head_dim) {
    return Status::invalid_argument;
  }
  if (query_length > 0 && head_dim > INT64_MAX / query_length) {
    return Status::invalid_argument;
  }
  return Status::success;
}

bool finite_nonnegative(float value) noexcept {
  const uint32_t bits = __builtin_bit_cast(uint32_t, value);
  return (bits & 0x7f800000u) != 0x7f800000u &&
         (!(bits & 0x80000000u) || bits == 0x80000000u);
}

Status validate_floating(const Call &call) noexcept {
  const bool has_mask = call.params.has_mask;
  const bool has_sinks = call.params.has_sinks;
  if (!call.inputs || !call.outputs || call.output_count != 1 ||
      call.input_count != 3u + has_mask + has_sinks) {
    return Status::invalid_argument;
  }
  if (call.params.query_format != Format::none ||
      call.params.kv_format != Format::none) {
    return Status::unsupported;
  }
  if (!finite_nonnegative(call.params.logit_softcap) ||
      !finite_nonnegative(call.params.max_bias) ||
      (call.params.max_bias > 0.0f && !has_mask)) {
    return Status::invalid_argument;
  }
  const auto &query = call.inputs[0];
  const auto &key = call.inputs[1];
  const auto &value = call.inputs[2];
  const auto &output = call.outputs[0];
  const bool direct = query.dtype() == DType::bf16();
  if (!dense_last_axis(query, 4, direct) || !dense_last_axis(key, 4, direct) ||
      !dense_last_axis(value, 4, direct) || !dense_last_axis(output, 4, direct)) {
    return Status::unsupported;
  }
  const auto kv_type = direct ? DType::bf16() : DType::fp16();
  if ((!direct && query.dtype() != DType::fp32()) || key.dtype() != kv_type ||
      value.dtype() != kv_type || output.dtype() != DType::fp32()) {
    return Status::unsupported;
  }
  const int64_t batches_q = query.shape()[0];
  const int64_t heads_q = query.shape()[1];
  const int64_t query_length = query.shape()[2];
  const int64_t key_dim = query.shape()[3];
  const int64_t batches_kv = key.shape()[0];
  const int64_t heads_kv = key.shape()[1];
  const int64_t kv_length = key.shape()[2];
  const int64_t value_dim = value.shape()[3];
  if (output.shape()[0] != batches_q || output.shape()[1] != heads_q ||
      output.shape()[2] != query_length || output.shape()[3] != value_dim ||
      key.shape()[3] != key_dim || value.shape()[0] != batches_kv ||
      value.shape()[1] != heads_kv || value.shape()[2] != kv_length ||
      batches_kv == 0 || heads_kv == 0 || heads_q % heads_kv != 0 ||
      batches_q % batches_kv != 0) {
    return Status::invalid_argument;
  }
  if (output.shape().elements() && key_dim == 0) {
    return Status::invalid_argument;
  }
  if (has_mask) {
    const auto &mask = call.inputs[3];
    if (!dense_last_axis(mask, 4) || mask.dtype() != DType::fp16()) {
      return Status::unsupported;
    }
    const int64_t mask_batches = mask.shape()[0];
    const int64_t mask_heads = mask.shape()[1];
    if (mask_batches == 0 || mask_heads == 0 || mask.shape()[2] != query_length ||
        mask.shape()[3] != kv_length || batches_q % mask_batches != 0 ||
        heads_q % mask_heads != 0) {
      return Status::invalid_argument;
    }
  }
  if (has_sinks) {
    const auto &sinks = call.inputs[3 + has_mask];
    if (!dense_last_axis(sinks, 1) || sinks.dtype() != DType::fp32() ||
        sinks.shape()[0] != heads_q) {
      return Status::invalid_argument;
    }
  }
  return Status::success;
}

Status select_serial(const Call &call, Route &route) noexcept {
  if (call.input_count && call.inputs && call.inputs[0].shape().rank() == 4) {
    const Status valid = validate_floating(call);
    if (valid != Status::success) {
      return valid;
    }
    const int64_t key_dim = call.inputs[0].shape()[3];
    const int64_t value_dim = call.inputs[2].shape()[3];
    if (key_dim > static_cast<int64_t>(SIZE_MAX / 1024u) ||
        value_dim > static_cast<int64_t>(SIZE_MAX / 1024u)) {
      return Status::out_of_memory;
    }
    const bool no_work = call.inputs[0].shape()[0] == 0 ||
                         call.inputs[0].shape()[1] == 0 ||
                         call.inputs[0].shape()[2] == 0 ||
                         call.inputs[1].shape()[2] == 0 || value_dim == 0;
    if (call.inputs[0].dtype() == DType::bf16()) {
#if defined(XSAI_BLAS_HAS_XSAI_KERNELS)
      constexpr int width = 128;
      const auto queries = call.inputs[0].shape()[2];
      const auto keys = call.inputs[1].shape()[2];
      if (no_work || key_dim != width || value_dim != width || queries % width ||
          keys % width ||
          (call.options.backend != Backend::automatic &&
           call.options.backend != Backend::ame) ||
          attention_width(queries, keys, call.options.atom, true) != width) {
        return Status::unsupported;
      }
      for (unsigned slot = 0; slot < 3; ++slot) {
        const auto &view = call.inputs[slot];
        if (reinterpret_cast<uintptr_t>(view.data()) % 64) {
          return Status::unsupported;
        }
        for (unsigned axis = 0; axis < 3; ++axis) {
          if (view.shape()[axis] > 1 && view.stride(axis) % 32) {
            return Status::unsupported;
          }
        }
      }
      route = {Backend::ame,
               run_bf16_ame128,
               99840 + kernel::attention::f32q_workspace_common(width) +
                   width * width * sizeof(uint16_t),
               64,
               width};
      return Status::success;
#else
      return Status::unsupported;
#endif
    }
    const size_t reference_bytes =
        no_work ? 0
                : kernel::attention::f32q_reference_workspace_size(key_dim, value_dim);
    if (call.options.backend == Backend::scalar) {
      route = {Backend::scalar, run_f32q_scalar, reference_bytes, 64, 0};
      return Status::success;
    }
#if defined(XSAI_BLAS_HAS_XSAI_KERNELS)
    const int64_t query_length = call.inputs[0].shape()[2];
    const int64_t kv_length = call.inputs[1].shape()[2];
    const bool ame_shape =
        key_dim > 0 && value_dim > 0 && key_dim % 32 == 0 && value_dim % 64 == 0;
    if (call.options.backend == Backend::ame ||
        (call.options.backend == Backend::automatic && ame_shape &&
         query_length >= 64 && kv_length >= 64)) {
      if (!ame_shape) {
        return Status::unsupported;
      }
      const int width =
          attention_width(query_length, kv_length, call.options.atom, true);
      if (width == 64 || width == 128) {
        const size_t ame_bytes =
            no_work ? 0 : kernel::attention::f32q_ame_workspace_size(key_dim, width);
        route = {Backend::ame,
                 width == 128 ? run_f32q_ame128 : run_f32q_ame64,
                 ame_bytes,
                 64,
                 width};
        if (!no_work && call.options.backend == Backend::automatic && width == 128 &&
            query_length >= 2 * width && kv_length == 2 * width && key_dim == width &&
            value_dim == width) {
          route.preferred_run = run_f32q_reuse128;
          route.preferred_bytes = ame_bytes + 3 * width * width * sizeof(uint16_t);
        }
        return Status::success;
      }
      if (call.options.backend == Backend::ame) {
        return Status::unsupported;
      }
    }
    if (call.options.backend == Backend::rvv) {
      route = {Backend::rvv, run_f32q_rvv, reference_bytes, 64, 0};
      return Status::success;
    }
    if (call.options.backend == Backend::automatic) {
      route = {Backend::rvv, run_f32q_rvv, reference_bytes, 64, 0};
      return Status::success;
    }
#else
    if (call.options.backend == Backend::rvv || call.options.backend == Backend::ame) {
      return Status::unsupported;
    }
#endif
    route = {Backend::scalar, run_f32q_scalar, reference_bytes, 64, 0};
    return Status::success;
  }
  const Status valid = validate_i8(call);
  if (valid != Status::success) {
    return valid;
  }
  const int64_t query_length = call.inputs[0].shape()[0];
  const int64_t kv_length = call.inputs[1].shape()[0];
  const int64_t head_dim = call.inputs[0].shape()[1];
  if (query_length == 0 || kv_length == 0 || head_dim == 0) {
    if (call.options.backend != Backend::automatic &&
        call.options.backend != Backend::scalar) {
      return Status::unsupported;
    }
    route = {Backend::scalar, run_i8_scalar, 0, 64, 0};
    return Status::success;
  }
  if (call.options.backend == Backend::automatic ||
      call.options.backend == Backend::scalar) {
    using Block = kernel::generic::AttentionTile;
    route = {
        Backend::scalar,
        run_i8_scalar,
        sizeof(kernel::attention::I8Storage<Block::rows, Block::columns, Block::depth>),
        64,
        0};
    if (call.options.backend == Backend::scalar) {
      return Status::success;
    }
  }
#if defined(XSAI_BLAS_HAS_XSAI_KERNELS)
  if (call.options.backend == Backend::rvv) {
    return Status::unsupported;
  }
  if (call.options.backend == Backend::ame ||
      call.options.backend == Backend::automatic) {
    const int width =
        attention_width(query_length, kv_length, call.options.atom, false);
  #if defined(XSAI_BLAS_HAS_VFEXP2_KERNELS)
    if (width == 128) {
      route = {Backend::ame,
               run_i8_vfexp2_128,
               kernel::ame_vfexp2::flash_attention_i8_workspace_size(),
               64,
               128};
      return Status::success;
    }
    if (width == 64) {
      route = {Backend::ame,
               run_i8_vfexp2_64,
               kernel::ame64_vfexp2::flash_attention_i8_workspace_size(),
               64,
               64};
      return Status::success;
    }
  #endif
    if (width == 128) {
      route = {Backend::ame,
               run_i8_ame128,
               sizeof(kernel::attention::I8Storage<128, 128, 64>),
               64,
               128};
      return Status::success;
    }
    if (width == 64) {
      route = {Backend::ame,
               run_i8_ame64,
               sizeof(kernel::attention::I8Storage<64, 64, 64>),
               64,
               64};
      return Status::success;
    }
    if (call.options.backend == Backend::ame) {
      return Status::unsupported;
    }
  }
#else
  if (call.options.backend == Backend::rvv || call.options.backend == Backend::ame) {
    return Status::unsupported;
  }
#endif
  return call.options.backend == Backend::automatic ? Status::success
                                                    : Status::unsupported;
}

TensorView query_slice(const TensorView &view, Range rows) noexcept {
  return rows.slice(view, view.shape().rank() - 2);
}

Status run_parallel(const Call &call, const Route &route, void *scratch) noexcept {
  const auto &shape = call.inputs[0].shape();
  const size_t length = shape[shape.rank() - 2];
  const size_t tile = route.tile ? route.tile : kernel::generic::AttentionTile::rows;
  const size_t blocks = length / tile;
  auto run_worker = [&](unsigned worker) noexcept -> Status {
    Range rows{};
    if (blocks >= route.workers) {
      const auto group = split(blocks, route.workers, worker);
      rows = {group.start * tile, group.count * tile};
      if (worker + 1 == route.workers) {
        rows.count += length % tile;
      }
    } else {
      rows = split(length, route.workers, worker);
    }

    TensorView inputs[6];
    inputs[0] = query_slice(call.inputs[0], rows);
    for (uint32_t index = 1; index < call.input_count; ++index) {
      inputs[index] = call.inputs[index];
    }
    if (shape.rank() == 4 && call.params.has_mask) {
      inputs[3] = query_slice(call.inputs[3], rows);
    }
    const auto output = query_slice(call.outputs[0], rows);
    Call local = call;
    local.inputs = inputs;
    local.outputs = &output;
    return route.run(local, worker_scratch(scratch, route.worker_stride, worker));
  };
  return parallel_for(call.options.context, route.workers, run_worker);
}

} // namespace

Status select_attention(const Call &call, Route &route) noexcept {
  const auto status = select_serial(call, route);
  if (status != Status::success || !route.bytes) {
    return status;
  }
#if defined(XSAI_BLAS_HAS_VFEXP2_KERNELS)
  if (route.run == run_i8_vfexp2_128 || route.run == run_i8_vfexp2_64) {
    return Status::success;
  }
#endif
  const auto &shape = call.inputs[0].shape();
  const auto queries = shape[shape.rank() - 2];
  const auto units = route.tile && call.inputs[0].dtype() == DType::bf16()
                       ? queries / route.tile
                       : queries;
  return parallelize(route, call.options.context, units, run_parallel);
}

} // namespace xsai::ops
