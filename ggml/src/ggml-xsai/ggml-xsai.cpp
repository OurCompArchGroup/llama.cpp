#include "ggml-xsai.h"
#include "ggml-backend-impl.h"
#include "ggml-impl.h"
#include "matmul.hpp"
#include "ops.hpp"

#include <xsai/blas.hpp>
#include <xsai/memory.h>
#ifdef GGML_XSAI_PROJECTIONS
#include <xsai/hardware.hpp>
#endif

#include <cstdlib>
#include <cstring>
#include <new>

namespace ggml::xsai_backend {

#if defined(AM_XSAI) && defined(__riscv_vector)
bool rotate_qk(ggml_tensor *, ggml_tensor *, ggml_tensor *);
bool prepare_normalized(ggml_tensor *, ggml_tensor *, ActivationCache &, const float *);
bool add_with_squares(ggml_tensor *, ggml_tensor *, ggml_tensor *, float *);
#endif

static constexpr size_t alignment = 64;

static bool initialize_pool() {
    if (xsai_pool_stats().capacity) {
        return xsai_pool_phys_contiguous() || xsai_alloc_host_test_mode();
    }
    constexpr size_t gib = size_t{1} << 30;
#ifdef __riscv
    const char * mode = std::getenv("XSAI_ALLOC_MODE");
    if (mode && std::strcmp(mode, "clab") == 0) {
        return xsai_pool_init(XSAI_POOL_CLAB, gib) == 0 && xsai_pool_phys_contiguous();
    }
    if (!mode || std::strcmp(mode, "anon") != 0) {
        return false;
    }
#endif
    return xsai_pool_init(XSAI_POOL_HOST, 2 * gib) == 0;
}

static ggml_backend_buffer_t allocate(ggml_backend_buffer_type_t type, size_t size) {
    void * data = xsai_aligned_alloc(alignment, size);
    if (!data) {
        clear_weight_cache();
        data = xsai_aligned_alloc(alignment, size);
    }
    if (!data) {
        return nullptr;
    }
    ggml_backend_buffer_i iface{};
    iface.get_base = [](ggml_backend_buffer_t buffer) { return buffer->context; };
    iface.free_buffer = [](ggml_backend_buffer_t buffer) {
        invalidate(buffer);
        xsai_free(buffer->context);
    };
    iface.clear = [](ggml_backend_buffer_t buffer, uint8_t value) {
        invalidate(buffer);
        std::memset(buffer->context, value, buffer->size);
    };
    iface.memset_tensor = [](ggml_backend_buffer_t buffer, ggml_tensor * tensor,
                             uint8_t value, size_t offset, size_t bytes) {
        invalidate(buffer);
        std::memset(static_cast<char *>(tensor->data) + offset, value, bytes);
    };
    iface.set_tensor = [](ggml_backend_buffer_t buffer, ggml_tensor * tensor,
                          const void * src, size_t offset, size_t bytes) {
        invalidate(buffer);
        std::memcpy(static_cast<char *>(tensor->data) + offset, src, bytes);
    };
    iface.get_tensor = [](ggml_backend_buffer_t, const ggml_tensor * tensor,
                          void * dst, size_t offset, size_t bytes) {
        std::memcpy(dst, static_cast<const char *>(tensor->data) + offset, bytes);
    };
    iface.cpy_tensor = [](ggml_backend_buffer_t buffer, const ggml_tensor * src, ggml_tensor * dst) {
        if (!src->buffer || src->buffer->buft != buffer->buft) {
            return false;
        }
        invalidate(buffer);
        std::memmove(dst->data, src->data, ggml_nbytes(src));
        return true;
    };
    return ggml_backend_buffer_init(type, iface, data, size);
}

static ggml_backend_buffer_type_t buffer_type(ggml_backend_dev_t device) {
    static ggml_backend_buffer_type type = [device] {
        ggml_backend_buffer_type result{};
        result.device = device;
        result.iface.get_name = [](ggml_backend_buffer_type_t) { return "XSAI"; };
        result.iface.get_alignment = [](ggml_backend_buffer_type_t) { return alignment; };
        result.iface.alloc_buffer = allocate;
        return result;
    }();
    return &type;
}

static bool metadata(const ggml_tensor * op) {
    return op->op == GGML_OP_NONE || op->op == GGML_OP_RESHAPE || op->op == GGML_OP_VIEW ||
           op->op == GGML_OP_PERMUTE || op->op == GGML_OP_TRANSPOSE;
}

static bool supported(ggml_backend_dev_t, const ggml_tensor * op) {
    return metadata(op) || (op->op == GGML_OP_MUL_MAT ? supports_matmul(op) : supports_op(op));
}

bool resident(ggml_backend_buffer_type_t type, const ggml_tensor * tensor) {
    const auto * buffer = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;
    if (!buffer || buffer->buft != type || !tensor->data) {
        return false;
    }
    const auto offset = reinterpret_cast<uintptr_t>(tensor->data) - reinterpret_cast<uintptr_t>(buffer->context);
    return offset <= buffer->size && ggml_nbytes(tensor) <= buffer->size - offset;
}

#ifdef GGML_XSAI_FUSED_Q8
static bool scaled_prefill(const ggml_tensor * product) {
    return product->op == GGML_OP_MUL_MAT && (product->flags & GGML_TENSOR_FLAG_COMPUTE) &&
           product->src[0]->type == GGML_TYPE_I8 && !ggml_is_empty(product) && !product->view_src &&
           product->buffer->usage != GGML_BACKEND_BUFFER_USAGE_WEIGHTS &&
           product->ne[1] % 64 == 0 && product->ne[0] % 64 == 0 && product->src[0]->ne[0] % 64 == 0 &&
           ggml_nelements(product->src[1]) <= INT32_MAX;
}

#ifdef GGML_XSAI_PROJECTIONS
static bool channel_projection(const ggml_tensor * op) {
    if (!scaled_prefill(op) || op->op_params[2] != GGML_XSAI_Q8_CHANNEL) {
        return false;
    }
#ifdef __riscv
    return op->ne[0] % 128 == 0 && reinterpret_cast<uintptr_t>(op->src[0]->data) % 64 == 0 &&
           xsai::Hardware::current().fits({128, 128, 64}, xsai::DType::i8());
#else
    return true;
#endif
}

static int projection_count(const ggml_cgraph * graph, int index) {
    const auto * first = graph->nodes[index];
    int count = 1;
    while (count < 3 && index + count < graph->n_nodes) {
        const auto * next = graph->nodes[index + count];
        if (!channel_projection(next) || next->src[1] != first->src[1]) {
            break;
        }
        for (int previous = 0; previous < count; ++previous) {
            const auto * op = graph->nodes[index + previous];
            if (!disjoint(op, next) || !disjoint(op, next->src[0]) || !disjoint(op, next->src[2]) ||
                !disjoint(next, op->src[0]) || !disjoint(next, op->src[2])) {
                return count;
            }
        }
        ++count;
    }
    return count;
}
#endif

static bool shared_input(const ggml_cgraph * graph, int index) {
    const auto * product = graph->nodes[index];
    const auto * source = product->src[1];
    for (int next = index + 1; next < graph->n_nodes; ++next) {
        const auto * node = graph->nodes[next];
        if (metadata(node) || !(node->flags & GGML_TENSOR_FLAG_COMPUTE)) {
            continue;
        }
        if (scaled_prefill(node) && node->src[1] == source && node->op_params[2] == product->op_params[2]) {
            return true;
        }
        if (!disjoint(node, source) || node->op == GGML_OP_MUL_MAT) {
            break;
        }
    }
    return false;
}
#endif

#if defined(AM_XSAI) && defined(__riscv_vector)
#include "kv-direct.inc"
#endif

static ggml_status graph_compute(ggml_backend_t backend, ggml_cgraph * graph) {
#if defined(AM_XSAI) && defined(__riscv_vector)
    ggml_tensor * pending_key = nullptr;
    ggml_tensor * pending_value = nullptr;
#endif
    const auto type = buffer_type(backend->device);
    for (int index = 0; index < ggml_graph_n_nodes(graph); ++index) {
        const auto * op = ggml_graph_node(graph, index);
        if (!(op->flags & GGML_TENSOR_FLAG_COMPUTE) || metadata(op) || ggml_is_empty(op)) {
            continue;
        }
        if (!supported(backend->device, op) || !resident(type, op)) {
            return GGML_STATUS_FAILED;
        }
        for (const auto * src : op->src) {
            if (src && !resident(type, src)) {
                return GGML_STATUS_FAILED;
            }
        }
    }
    BitActivation bits;
#ifdef GGML_XSAI_FUSED_Q8
    ActivationCache activation;
#if defined(AM_XSAI) && defined(__riscv_vector)
    float row_squares[256];
    int squares_index = -1;
#endif
#endif
    for (int index = 0; index < ggml_graph_n_nodes(graph); ++index) {
        auto * op = ggml_graph_node(graph, index);
        if (!(op->flags & GGML_TENSOR_FLAG_COMPUTE) || metadata(op) || ggml_is_empty(op)) {
            continue;
        }
        // Only consecutive packed projections may share a quantized source.
        // Drop it before other writers, including fused multi-node operations.
        if (op->op != GGML_OP_MUL_MAT || !packed_type(op->src[0]->type) ||
            (bits.source && !disjoint(op, bits.source))) {
            bits = {};
        }
        const auto buffer = op->view_src ? op->view_src->buffer : op->buffer;
        if (buffer->usage == GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
            invalidate(buffer);
        }
#ifdef GGML_XSAI_FUSED_Q8
        if (activation.source && !disjoint(op, activation.source)) {
            activation = {};
        }
#if defined(AM_XSAI) && defined(__riscv_vector)
        if (op->op == GGML_OP_ADD && index + 3 < graph->n_nodes && op->ne[0] == 1024 &&
            op->ne[1] == 256 && ggml_nrows(op) == 256 && graph->use_counts &&
            buffer->usage != GGML_BACKEND_BUFFER_USAGE_WEIGHTS && !activation.source) {
            auto *norm = graph->nodes[index + 1];
            auto *mul = graph->nodes[index + 2];
            auto *next = graph->nodes[index + 3];
            if (norm->op == GGML_OP_RMS_NORM && norm->src[0] == op &&
                mul->op == GGML_OP_MUL && mul->src[0] == norm &&
                next->op == GGML_OP_MUL_MAT && next->src[1] == mul &&
                ggml_can_fuse(graph, index + 1, {GGML_OP_RMS_NORM, GGML_OP_MUL}) &&
                add_with_squares(op, norm, mul, row_squares)) {
                squares_index = index + 1;
                continue;
            }
        }
#endif
#if defined(AM_XSAI) && defined(__riscv_vector)
        if (op->op == GGML_OP_SET_ROWS && op->ne[0] == 1024 && op->ne[1] == 256) {
            const bool value = op->src[0]->type == GGML_TYPE_F32;
            auto & pending = value ? pending_value : pending_key;
            if (op == pending) {
                pending = nullptr;
                ++(value ? direct_values : direct_keys);
            } else if (!compute_op(op)) {
                return GGML_STATUS_FAILED;
            }
#if AM_DENSE
            if (!check_cache(op, value)) {
                return GGML_STATUS_FAILED;
            }
#endif
            continue;
        }
#else
        if (op->op == GGML_OP_SET_ROWS && op->ne[0] == 1024 && op->ne[1] == 256) {
            if (!compute_op(op)) {
                return GGML_STATUS_FAILED;
            }
            continue;
        }
#endif
        if (scaled_prefill(op)) {
#ifdef GGML_XSAI_PROJECTIONS
            if (channel_projection(op)) {
                const int count = projection_count(graph, index);
                const int last = index + count - 1;
                const bool share = shared_input(graph, last);
                if (count > 1 || share || activation.matches(op)) {
#if defined(AM_XSAI) && defined(__riscv_vector)
                    if ((kv_mode & 2) && !pending_value && count == 1 && share && activation.matches(op) &&
                        op->ne[0] == 1024 && op->ne[1] == 256 && op->src[0]->ne[0] == 1024) {
                        pending_value = cache_target(graph, index, true);
                        if (pending_value) {
                            if (!project_value(activation, op, pending_value)) {
                                return GGML_STATUS_FAILED;
                            }
#if !AM_DENSE
                            trace_projection(op, "gemm_q8_reuse");
                            continue;
#endif
                        }
                    }
#endif
                    if (!activation.project_channel(graph->nodes + index, count, false)) {
                        GGML_LOG_ERROR("XSAI: channel projection failed at %s\n", op->name);
                        return GGML_STATUS_FAILED;
                    }
                    if (!share) {
                        activation = {};
                    }
                    index = last;
                    continue;
                }
            } else
#endif
            {
                const bool share = shared_input(graph, index);
                if (share || activation.matches(op)) {
                    const bool success = activation.project(op, false);
                    if (!share || !success) {
                        activation = {};
                    }
                    if (success) {
#ifdef GGML_XSAI_PROJECTIONS
                        trace_projection(op, "activation_cache");
#endif
                        continue;
                    }
                }
            }
        }
#endif
#if defined(AM_XSAI) && defined(__riscv_vector)
        if (op->op == GGML_OP_RMS_NORM && index + 2 < graph->n_nodes &&
            graph->nodes[index + 2]->op == GGML_OP_ROPE && graph->use_counts &&
            ggml_can_fuse(graph, index, {GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE})) {
            auto * mul = graph->nodes[index + 1];
            auto * rope = graph->nodes[index + 2];
#ifdef GGML_XSAI_FUSED_Q8
            if (activation.source && (!disjoint(mul, activation.source) || !disjoint(rope, activation.source))) {
                activation = {};
            }
#endif
            if ((kv_mode & 1) && !pending_key && rope->ne[1] == 8) {
                auto * target = cache_target(graph, index + 2, false);
                if (target && disjoint(target, op->src[0]) && disjoint(target, mul->src[1])) {
                    pending_key = target;
                }
            }
            if (!(pending_key ? rotate_key(op, mul, rope, pending_key) : rotate_qk(op, mul, rope))) {
                return GGML_STATUS_FAILED;
            }
            index += 2;
            continue;
        }
#endif
        if (op->op == GGML_OP_RMS_NORM && graph->use_counts &&
            ggml_can_fuse(graph, index, {GGML_OP_RMS_NORM, GGML_OP_MUL})) {
            auto * mul = graph->nodes[index + 1];
#ifdef GGML_XSAI_FUSED_Q8
            if (activation.source && !disjoint(mul, activation.source)) {
                activation = {};
            }
#endif
            if (mul->src[0] == op && ggml_nelements(mul->src[1]) == op->ne[0] &&
                !mul->view_src && mul->buffer->usage != GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
#if defined(GGML_XSAI_FUSED_Q8) && defined(AM_XSAI) && defined(__riscv_vector)
                auto *next = index + 2 < graph->n_nodes ? graph->nodes[index + 2] : nullptr;
                if (!activation.source && next && next->src[1] == mul && channel_projection(next) &&
                    disjoint(next, mul) &&
                    (projection_count(graph, index + 2) > 1 || shared_input(graph, index + 2)) &&
                    prepare_normalized(op, mul, activation, squares_index == index ? row_squares : nullptr)) {
                    ++index;
                    continue;
                }
#endif
                if (!weighted_norm(op, mul)) {
                    return GGML_STATUS_FAILED;
                }
                ++index;
                continue;
            }
        }
        if (op->op == GGML_OP_GLU && graph->use_counts && index + 1 < graph->n_nodes &&
            ggml_node_has_n_uses(graph, index, 1)) {
            auto * down = graph->nodes[index + 1];
#ifdef GGML_XSAI_FUSED_Q8
            activation = {};
#ifdef GGML_XSAI_PROJECTIONS
            if (channel_projection(down) && down->src[1] == op && disjoint(down, op->src[0]) &&
                disjoint(down, op->src[1])) {
                if (!ActivationCache{}.project_channel(&down, 1, true)) {
                    GGML_LOG_ERROR("XSAI: down projection failed at %s\n", down->name);
                    return GGML_STATUS_FAILED;
                }
                ++index;
                continue;
            }
#endif
            if (scaled_prefill(down) && down->src[1] == op && ActivationCache{}.project(down, true)) {
#ifdef GGML_XSAI_PROJECTIONS
                trace_projection(down, "activation_cache");
#endif
                ++index;
                continue;
            }
#endif
            if (down->op == GGML_OP_MUL_MAT && down->src[1] == op &&
                (down->flags & GGML_TENSOR_FLAG_COMPUTE) && !ggml_is_empty(down) &&
                ((down->src[0]->type == GGML_TYPE_I8 && down->op_params[2] == GGML_XSAI_Q8_CHANNEL) ||
                 down->src[0]->type == GGML_TYPE_Q8_0 || down->src[0]->type == GGML_TYPE_MXFP4) &&
                down->ne[1] >= 64 && down->ne[1] % 64 == 0 && down->ne[0] % 64 == 0 && op->ne[0] % 64 == 0 &&
                disjoint(down, op->src[0]) && disjoint(down, op->src[1]) &&
                !down->view_src && down->buffer->usage != GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
                if (!matmul(down, op)) {
                    return GGML_STATUS_FAILED;
                }
#ifdef GGML_XSAI_PROJECTIONS
                trace_projection(down, "panel");
#endif
                ++index;
                continue;
            }
        }
#if defined(AM_XSAI) && defined(__riscv_vector)
        if ((kv_mode & 1) && !pending_key && op->op == GGML_OP_ROPE && op->ne[1] == 8) {
            pending_key = cache_target(graph, index, false);
            if (pending_key) {
                if (!rotate_key(nullptr, nullptr, op, pending_key)) {
                    return GGML_STATUS_FAILED;
                }
                continue;
            }
        }
#endif
        if (!(op->op == GGML_OP_MUL_MAT ? matmul(op, nullptr, &bits) : compute_op(op))) {
            GGML_LOG_ERROR("XSAI: failed to execute %s (%s)\n", op->name, ggml_op_desc(op));
            return GGML_STATUS_FAILED;
        }
#ifdef GGML_XSAI_PROJECTIONS
        if (op->op == GGML_OP_MUL_MAT) {
            trace_projection(op, "gemm");
        }
#endif
    }
#if defined(AM_XSAI) && defined(__riscv_vector)
    return pending_value || pending_key ? GGML_STATUS_FAILED : GGML_STATUS_SUCCESS;
#else
    return GGML_STATUS_SUCCESS;
#endif
}

static ggml_backend_t init_backend(ggml_backend_dev_t device, const char *) {
    static ggml_guid guid = {0x75, 0xa5, 0xdd, 0x68, 0x38, 0xf7, 0x45, 0x9b,
                             0x90, 0xb4, 0x9b, 0x91, 0x24, 0xa3, 0x51, 0x31};
    auto * backend = new (std::nothrow) ggml_backend{};
    if (backend) {
        backend->guid = &guid;
        backend->device = device;
        backend->iface.get_name = [](ggml_backend_t) { return "XSAI"; };
        backend->iface.free = [](ggml_backend_t instance) {
            if (std::getenv("GGML_XSAI_BIT_TRACE")) {
                const auto stats = xsai_pool_stats();
                GGML_LOG_INFO("XSAI_POOL peak=%zu capacity=%zu live=%zu physical=%d\n",
                              stats.peak_bytes, stats.capacity, stats.live_bytes, int(xsai_pool_phys_contiguous()));
            }
            delete instance;
        };
        backend->iface.graph_compute = graph_compute;
    }
    return backend;
}

static ggml_backend_dev_t get_device(ggml_backend_reg_t reg, size_t index) {
    GGML_ASSERT(index == 0);
    static ggml_backend_device device = [reg] {
        ggml_backend_device result{};
        result.reg = reg;
        result.iface.get_name = [](ggml_backend_dev_t) { return "XSAI"; };
        result.iface.get_description = [](ggml_backend_dev_t) { return "XSAI accelerator (xsai-blas)"; };
        result.iface.get_type = [](ggml_backend_dev_t) { return GGML_BACKEND_DEVICE_TYPE_ACCEL; };
        result.iface.get_memory = [](ggml_backend_dev_t, size_t * available, size_t * total) {
            const auto stats = xsai_pool_stats();
            *available = stats.capacity - stats.live_bytes;
            *total = stats.capacity;
        };
        result.iface.get_props = [](ggml_backend_dev_t dev, ggml_backend_dev_props * props) {
            *props = {};
            props->name = dev->iface.get_name(dev);
            props->description = dev->iface.get_description(dev);
            props->type = dev->iface.get_type(dev);
            dev->iface.get_memory(dev, &props->memory_free, &props->memory_total);
        };
        result.iface.init_backend = init_backend;
        result.iface.get_buffer_type = buffer_type;
        result.iface.supports_op = supported;
        result.iface.supports_buft = [](ggml_backend_dev_t dev, ggml_backend_buffer_type_t type) {
            return type == buffer_type(dev);
        };
        return result;
    }();
    return &device;
}

}

ggml_backend_reg_t ggml_backend_xsai_reg(void) {
    static ggml_backend_reg registry = [] {
        ggml_backend_reg result{};
        result.api_version = GGML_BACKEND_API_VERSION;
        result.iface.get_name = [](ggml_backend_reg_t) { return "XSAI"; };
        result.iface.get_device_count = [](ggml_backend_reg_t) -> size_t {
            static const bool available = ggml::xsai_backend::initialize_pool();
            return available ? 1 : 0;
        };
        result.iface.get_device = ggml::xsai_backend::get_device;
        result.iface.get_proc_address = [](ggml_backend_reg_t, const char * name) -> void * {
#if defined(__riscv)
            if (std::strcmp(name, "ggml_backend_xsai_lm_head_ame") == 0) {
                return reinterpret_cast<void *>(ggml::xsai_backend::lm_head_ame);
            }
#endif
            if (std::strcmp(name, "ggml_backend_xsai_quantize_q8") == 0) {
                return reinterpret_cast<void *>(ggml_backend_xsai_quantize_q8);
            }
            return std::strcmp(name, "ggml_backend_xsai_bind_q8") == 0
                ? reinterpret_cast<void *>(ggml_backend_xsai_bind_q8) : nullptr;
        };
        return result;
    }();
    return &registry;
}

GGML_BACKEND_DL_IMPL(ggml_backend_xsai_reg)
