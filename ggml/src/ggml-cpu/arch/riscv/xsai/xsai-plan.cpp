#include "xsai-plan.h"
#include "xsai-observe.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <new>
#include <optional>
#include <mutex>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

struct ObserveSpan {
    int phase;
    uint64_t token;
    explicit ObserveSpan(int phase_in) : phase(phase_in), token(UINT64_MAX) {
        xsai_observe_span_begin(phase, &token);
    }
    ~ObserveSpan() {
        xsai_observe_span_end(phase, token);
    }
};

namespace {

std::mutex g_mu;
std::condition_variable g_cv;
const void * g_refreshing = nullptr;

struct CacheEntry {
    bool general = false;
    xsai_q8_key key{};
    uint64_t general_key = 0;
    std::unique_ptr<xsai::Executor> executor;
    size_t scratch_bytes = 0;
    std::shared_ptr<std::atomic<int>> inflight = std::make_shared<std::atomic<int>>(0);
};

std::unordered_map<const void *, CacheEntry> g_cache;
uint64_t g_create_count = 0;
uint64_t g_hit_count = 0;
uint64_t g_key_miss_count = 0;
uint64_t g_execute_count = 0;
uint64_t g_seq = 0;
uint64_t g_last_op_seq = 0;
uint64_t g_last_weight_seq = 0;
uint64_t g_op_destroy_count = 0;
uint64_t g_weight_destroy_count = 0;
int g_order_violations = 0;
uint64_t g_executor_live_count = 0;
uint64_t g_executor_scratch_bytes = 0;
uint64_t g_executor_scratch_peak_bytes = 0;

struct WeightSlot {
    std::optional<xsai::PreparedWeight> prepared;
    size_t arena_bytes = 0;
    void * payload = nullptr;
    void * scale = nullptr;
    uint64_t generation = 0;
};

std::mutex g_weight_mu;
std::unordered_map<const void *, WeightSlot> g_weights;
uint64_t g_prepared_peak_bytes = 0;

extern "C" size_t xsai_test_executor_arena_bytes(
    const xsai_executor_t * executor) __attribute__((weak));

size_t executor_scratch_bytes(const xsai::Executor * executor) {
    return xsai_test_executor_arena_bytes != nullptr && executor != nullptr
        ? xsai_test_executor_arena_bytes(executor->get()) : 0;
}

void note_executor_created_locked(size_t bytes) {
    ++g_executor_live_count;
    g_executor_scratch_bytes += bytes;
    g_executor_scratch_peak_bytes =
        std::max(g_executor_scratch_peak_bytes, g_executor_scratch_bytes);
}

void note_executor_destroyed_locked(size_t bytes) {
    if (g_executor_live_count != 0) {
        --g_executor_live_count;
    }
    g_executor_scratch_bytes =
        bytes <= g_executor_scratch_bytes ? g_executor_scratch_bytes - bytes : 0;
}

bool key_equal(const xsai_q8_key & lhs, const xsai_q8_key & rhs) {
    return lhs.fingerprint == rhs.fingerprint && lhs.kind == rhs.kind &&
        lhs.m == rhs.m && lhs.k == rhs.k && lhs.n == rhs.n &&
        lhs.blocks == rhs.blocks &&
        lhs.weight_generation == rhs.weight_generation &&
        lhs.weight_identity == rhs.weight_identity &&
        lhs.prepared_weight == rhs.prepared_weight;
}

void note_op_destroy_locked() {
    g_last_op_seq = ++g_seq;
    ++g_op_destroy_count;
}

void note_weight_destroy(bool require_op) {
    std::lock_guard<std::mutex> lock(g_mu);
    const uint64_t seq = ++g_seq;
    if (require_op && (g_last_op_seq == 0 || g_last_op_seq > seq)) {
        ++g_order_violations;
    }
    g_last_weight_seq = seq;
    ++g_weight_destroy_count;
}

void destroy_executor_locked(std::unique_ptr<xsai::Executor> & executor) {
    executor.reset();
    note_op_destroy_locked();
}

void wait_and_destroy(CacheEntry entry) {
    if (entry.executor == nullptr) {
        return;
    }
    std::unique_lock<std::mutex> lock(g_mu);
    g_cv.wait(lock, [&] { return entry.inflight->load() == 0; });
    note_executor_destroyed_locked(entry.scratch_bytes);
    destroy_executor_locked(entry.executor);
}

bool layout_supported(const xsai_q8_key * key) {
    if (key == nullptr || key->prepared_weight == nullptr) {
        return false;
    }
    if (key->fingerprint == 0 || key->m <= 0 || key->n <= 0 || key->k <= 0) {
        return false;
    }
    if (key->blocks != (key->k + 31) / 32) {
        return false;
    }
    return key->kind == XSAI_OPERATION_GEMM;
}

}  // namespace

namespace {

uint64_t hash_mix(uint64_t hash, const void * data, size_t size) {
    const auto * bytes = static_cast<const uint8_t *>(data);
    for (size_t i = 0; i < size; ++i) {
        hash ^= bytes[i];
        hash *= UINT64_C(1099511628211);
    }
    return hash;
}

template <typename T>
uint64_t hash_value(uint64_t hash, const T & value) {
    return hash_mix(hash, &value, sizeof(value));
}

uint64_t hash_tensor(uint64_t hash, const xsai_tensor_t & tensor) {
    hash = hash_value(hash, tensor.device);
    hash = hash_value(hash, tensor.ndim);
    hash = hash_value(hash, tensor.dtype);
    hash = hash_value(hash, tensor.byte_offset);
    hash = hash_value(hash, tensor.shape != nullptr);
    hash = hash_value(hash, tensor.strides != nullptr);
    for (int32_t dim = 0; tensor.shape != nullptr && dim < tensor.ndim; ++dim) {
        hash = hash_value(hash, tensor.shape[dim]);
        if (tensor.strides != nullptr) {
            hash = hash_value(hash, tensor.strides[dim]);
        }
    }
    return hash;
}

}  // namespace

uint64_t xsai_operation_fingerprint(const xsai_operation_t * operation) {
    if (operation == nullptr || operation->struct_size < sizeof(*operation) ||
        operation->abi_version != XSAI_BLAS_ABI_VERSION ||
        operation->kind < 0 || operation->kind >= XSAI_OPERATION_COUNT) {
        return 0;
    }
    uint64_t hash = UINT64_C(1469598103934665603);
    hash = hash_value(hash, operation->struct_size);
    hash = hash_value(hash, operation->abi_version);
    hash = hash_value(hash, operation->kind);
    hash = hash_value(hash, operation->input_count);
    hash = hash_value(hash, operation->output_count);
    for (uint32_t i = 0; operation->inputs != nullptr && i < operation->input_count; ++i) {
        hash = hash_tensor(hash, operation->inputs[i]);
    }
    for (uint32_t i = 0; operation->outputs != nullptr && i < operation->output_count; ++i) {
        hash = hash_tensor(hash, operation->outputs[i]);
    }
    if (operation->attributes != nullptr) {
        uint32_t size = 0;
        std::memcpy(&size, operation->attributes, sizeof(size));
        if (size != 0) {
            hash = hash_mix(hash, operation->attributes, size);
        }
    }
    if (operation->dispatch != nullptr) {
        hash = hash_mix(hash, operation->dispatch, operation->dispatch->struct_size);
    }
    hash = hash_value(hash, operation->prepared_weight);
    return hash != 0 ? hash : 1;
}

bool xsai_q8_key_seal(xsai_q8_key * key) {
    if (key == nullptr || key->blocks <= 0) {
        return false;
    }
    xsai_q8_call parts;
    xsai_q8_call_init(key, nullptr, &parts);
    key->fingerprint = xsai_operation_fingerprint(&parts.operation);
    return key->fingerprint != 0;
}

void xsai_q8_call_init(const xsai_q8_key * key, const xsai_q8_bind * bind,
                       xsai_q8_call * parts) {
    std::memset(parts, 0, sizeof(*parts));
    const bool vector = key->m == 1;

    parts->a_shape[0] = vector ? key->k : key->m;
    parts->a_shape[1] = key->k;
    parts->b_shape[0] = key->k;
    parts->b_shape[1] = key->n;
    parts->b_strides[0] = 1;
    parts->b_strides[1] = key->k;
    parts->scale_shape[0] = 1;
    parts->scale_shape[1] = key->n;
    parts->scale_strides[0] = key->n;
    parts->scale_strides[1] = 1;
    parts->c_shape[0] = vector ? key->n : key->m;
    parts->c_shape[1] = key->n;

    parts->inputs[0].data = bind ? const_cast<void *>(bind->activation) : nullptr;
    parts->inputs[0].device = {XSAI_DEVICE_CPU, 0};
    parts->inputs[0].ndim = vector ? 1 : 2;
    parts->inputs[0].dtype = {XSAI_DTYPE_CODE_FLOAT, 32, 1};
    parts->inputs[0].shape = parts->a_shape;

    /* Metadata only: the prepared weight publishes these views at execute. */
    parts->inputs[1].data = nullptr;
    parts->inputs[1].device = {XSAI_DEVICE_CPU, 0};
    parts->inputs[1].ndim = 2;
    parts->inputs[1].dtype = {XSAI_DTYPE_CODE_INT, 8, 1};
    parts->inputs[1].shape = parts->b_shape;
    parts->inputs[1].strides = parts->b_strides;

    parts->inputs[2].data = nullptr;
    parts->inputs[2].device = {XSAI_DEVICE_CPU, 0};
    parts->inputs[2].ndim = 2;
    parts->inputs[2].dtype = {XSAI_DTYPE_CODE_FLOAT, 32, 1};
    parts->inputs[2].shape = parts->scale_shape;
    parts->inputs[2].strides = parts->scale_strides;

    parts->output.data = bind ? bind->output : nullptr;
    parts->output.device = {XSAI_DEVICE_CPU, 0};
    parts->output.ndim = vector ? 1 : 2;
    parts->output.dtype = {XSAI_DTYPE_CODE_FLOAT, 32, 1};
    parts->output.shape = parts->c_shape;

    parts->attributes.struct_size = sizeof(parts->attributes);
    parts->attributes.abi_version = XSAI_BLAS_ABI_VERSION;
    parts->attributes.b_format = XSAI_QUANT_INT8_PER_CHANNEL;

    parts->operation = {};
    parts->operation.struct_size = sizeof(parts->operation);
    parts->operation.abi_version = XSAI_BLAS_ABI_VERSION;
    parts->operation.kind = XSAI_OPERATION_GEMM;
    parts->operation.input_count = 3;
    parts->operation.inputs = parts->inputs;
    parts->operation.output_count = 1;
    parts->operation.outputs = &parts->output;
    parts->operation.attributes = &parts->attributes;
    parts->operation.prepared_weight = key->prepared_weight;
}

xsai::Executor * xsai_q8_cache_get_or_create(const void * op,
                                             const xsai_q8_key * key,
                                             xsai_status_t * status_out) {
    if (status_out != nullptr) {
        *status_out = XSAI_STATUS_SUCCESS;
    }
    if (op == nullptr || key == nullptr) {
        if (status_out != nullptr) {
            *status_out = XSAI_STATUS_INVALID_ARGUMENT;
        }
        return nullptr;
    }
    CacheEntry replaced;
    bool have_replaced = false;
    {
        std::lock_guard<std::mutex> lock(g_mu);
        if (key->weight_identity != nullptr && key->weight_identity == g_refreshing) {
            if (status_out != nullptr) {
                *status_out = XSAI_STATUS_PREPARATION_REQUIRED;
            }
            return nullptr;
        }
        const auto it = g_cache.find(op);
        if (it != g_cache.end() && !it->second.general && key_equal(it->second.key, *key)) {
            ++g_hit_count;
            return it->second.executor.get();
        }
        if (it != g_cache.end()) {
            replaced = std::move(it->second);
            g_cache.erase(it);
            have_replaced = true;
        }
    }
    if (have_replaced) {
        wait_and_destroy(std::move(replaced));
    }
    if (!layout_supported(key)) {
        if (status_out != nullptr) {
            *status_out = XSAI_STATUS_UNSUPPORTED;
        }
        return nullptr;
    }

    xsai_q8_call parts;
    xsai_q8_call_init(key, nullptr, &parts);
    std::unique_ptr<xsai::Executor> owner;
    xsai_status_t status = XSAI_STATUS_SUCCESS;
    {
        std::lock_guard<std::mutex> lock(g_mu);
        ++g_key_miss_count;
    }
    {
        ObserveSpan span(XSAI_OBS_PLAN_CREATE);
        owner.reset(new (std::nothrow) xsai::Executor(parts.operation));
        status = owner ? owner->creation_status() : XSAI_STATUS_OUT_OF_MEMORY;
    }
    auto * executor = owner.get();
    if (status != XSAI_STATUS_SUCCESS || executor == nullptr) {
        if (status_out != nullptr) {
            *status_out = status != XSAI_STATUS_SUCCESS ? status
                                                        : XSAI_STATUS_UNSUPPORTED;
        }
        return nullptr;
    }
    CacheEntry stale;
    bool have_stale = false;
    {
        std::lock_guard<std::mutex> lock(g_mu);
        if (key->weight_identity != nullptr && key->weight_identity == g_refreshing) {
            destroy_executor_locked(owner);
            if (status_out != nullptr) {
                *status_out = XSAI_STATUS_PREPARATION_REQUIRED;
            }
            return nullptr;
        }
        const auto existing = g_cache.find(op);
        CacheEntry created;
        created.key = *key;
        created.executor = std::move(owner);
        const size_t created_scratch = executor_scratch_bytes(executor);
        created.scratch_bytes = created_scratch;
        created.inflight = std::make_shared<std::atomic<int>>(0);
        if (existing != g_cache.end()) {
            stale = std::move(existing->second);
            existing->second = std::move(created);
            have_stale = true;
        } else {
            g_cache.emplace(op, std::move(created));
        }
        note_executor_created_locked(created_scratch);
        ++g_create_count;
    }
    if (have_stale) {
        wait_and_destroy(std::move(stale));
    }
    return executor;
}

xsai::Executor * xsai_q8_cache_lookup(const void * op,
                                      const xsai_q8_key * key) {
    if (op == nullptr || key == nullptr) {
        return nullptr;
    }
    std::lock_guard<std::mutex> lock(g_mu);
    const auto it = g_cache.find(op);
    if (it == g_cache.end() || it->second.general || !key_equal(it->second.key, *key)) {
        return nullptr;
    }
    return it->second.executor.get();
}

xsai_status_t xsai_q8_cache_execute(xsai::Executor * executor,
                                    const xsai_q8_key * key,
                                    const xsai_q8_bind * bind) {
    if (executor == nullptr || key == nullptr || bind == nullptr) {
        return XSAI_STATUS_INVALID_ARGUMENT;
    }
    std::shared_ptr<std::atomic<int>> inflight;
    {
        std::lock_guard<std::mutex> lock(g_mu);
        for (auto & entry : g_cache) {
            if (entry.second.executor.get() == executor) {
                inflight = entry.second.inflight;
                inflight->fetch_add(1);
                break;
            }
        }
    }
    if (!inflight) {
        return XSAI_STATUS_UNSUPPORTED;
    }
    xsai_q8_call parts;
    xsai_q8_call_init(key, bind, &parts);
    xsai_status_t status = XSAI_STATUS_SUCCESS;
    {
        ObserveSpan span(XSAI_OBS_EXECUTE);
        status = executor->run(parts.operation);
    }
    if (status == XSAI_STATUS_SUCCESS) {
        std::lock_guard<std::mutex> lock(g_mu);
        ++g_execute_count;
    }
    inflight->fetch_sub(1);
    g_cv.notify_all();
    return status;
}

xsai_operation_kind_t xsai_plan_cached_kind(const void * op) {
    std::lock_guard<std::mutex> lock(g_mu);
    const auto it = g_cache.find(op);
    if (it == g_cache.end() || it->second.general) {
        return -1;
    }
    return it->second.key.kind;
}

xsai::Executor * xsai_general_cache_get_or_create(
                                                  const void * op,
                                                  uint64_t key,
                                                  const xsai_operation_t * operation_template,
                                                  xsai_status_t * status_out) {
    if (status_out != nullptr) {
        *status_out = XSAI_STATUS_SUCCESS;
    }
    if (op == nullptr || operation_template == nullptr || key == 0) {
        if (status_out != nullptr) {
            *status_out = XSAI_STATUS_INVALID_ARGUMENT;
        }
        return nullptr;
    }
    CacheEntry replaced;
    bool have_replaced = false;
    {
        std::lock_guard<std::mutex> lock(g_mu);
        const auto it = g_cache.find(op);
        if (it != g_cache.end() && it->second.general &&
            it->second.general_key == key) {
            ++g_hit_count;
            return it->second.executor.get();
        }
        if (it != g_cache.end()) {
            replaced = std::move(it->second);
            g_cache.erase(it);
            have_replaced = true;
        }
    }
    if (have_replaced) {
        wait_and_destroy(std::move(replaced));
    }

    std::unique_ptr<xsai::Executor> owner;
    xsai_status_t status = XSAI_STATUS_SUCCESS;
    {
        std::lock_guard<std::mutex> lock(g_mu);
        ++g_key_miss_count;
    }
    {
        ObserveSpan span(XSAI_OBS_PLAN_CREATE);
        owner.reset(new (std::nothrow) xsai::Executor(*operation_template));
        status = owner ? owner->creation_status() : XSAI_STATUS_OUT_OF_MEMORY;
    }
    auto * executor = owner.get();
    if (status != XSAI_STATUS_SUCCESS || executor == nullptr) {
        if (status_out != nullptr) {
            *status_out = status != XSAI_STATUS_SUCCESS ? status
                                                        : XSAI_STATUS_UNSUPPORTED;
        }
        return nullptr;
    }

    CacheEntry created;
    created.executor = std::move(owner);
    const size_t created_scratch = executor_scratch_bytes(executor);
    created.scratch_bytes = created_scratch;
    created.inflight = std::make_shared<std::atomic<int>>(0);
    created.general = true;
    created.general_key = key;
    CacheEntry stale;
    bool have_stale = false;
    {
        std::lock_guard<std::mutex> lock(g_mu);
        const auto existing = g_cache.find(op);
        if (existing != g_cache.end()) {
            stale = std::move(existing->second);
            existing->second = std::move(created);
            have_stale = true;
        } else {
            g_cache.emplace(op, std::move(created));
        }
        note_executor_created_locked(created_scratch);
        ++g_create_count;
    }
    if (have_stale) {
        wait_and_destroy(std::move(stale));
    }
    return executor;
}

xsai::Executor * xsai_general_cache_lookup(const void * op, uint64_t key) {
    if (op == nullptr) {
        return nullptr;
    }
    std::lock_guard<std::mutex> lock(g_mu);
    const auto it = g_cache.find(op);
    if (it == g_cache.end() || !it->second.general ||
        it->second.general_key != key) {
        return nullptr;
    }
    return it->second.executor.get();
}

xsai_status_t xsai_general_cache_execute(
        xsai::Executor * executor, const xsai_operation_t * operation) {
    if (executor == nullptr || operation == nullptr) {
        return XSAI_STATUS_INVALID_ARGUMENT;
    }
    std::shared_ptr<std::atomic<int>> inflight;
    {
        std::lock_guard<std::mutex> lock(g_mu);
        for (auto & entry : g_cache) {
            if (entry.second.executor.get() == executor && entry.second.general) {
                inflight = entry.second.inflight;
                inflight->fetch_add(1);
                break;
            }
        }
    }
    if (!inflight) {
        return XSAI_STATUS_UNSUPPORTED;
    }
    xsai_status_t status = XSAI_STATUS_SUCCESS;
    {
        ObserveSpan span(XSAI_OBS_EXECUTE);
        status = executor->run(*operation);
    }
    if (status == XSAI_STATUS_SUCCESS) {
        std::lock_guard<std::mutex> lock(g_mu);
        ++g_execute_count;
    }
    inflight->fetch_sub(1);
    g_cv.notify_all();
    return status;
}

uint64_t xsai_plan_create_count(void) {
    std::lock_guard<std::mutex> lock(g_mu);
    return g_create_count;
}

uint64_t xsai_plan_cache_hit_count(void) {
    std::lock_guard<std::mutex> lock(g_mu);
    return g_hit_count;
}

uint64_t xsai_plan_key_miss_count(void) {
    std::lock_guard<std::mutex> lock(g_mu);
    return g_key_miss_count;
}

uint64_t xsai_plan_execute_count(void) {
    std::lock_guard<std::mutex> lock(g_mu);
    return g_execute_count;
}

uint64_t xsai_prepared_bytes(void) {
    std::lock_guard<std::mutex> lock(g_weight_mu);
    uint64_t bytes = 0;
    for (const auto & entry : g_weights) {
        bytes += entry.second.arena_bytes;
    }
    return bytes;
}

uint64_t xsai_prepared_peak_bytes(void) {
    std::lock_guard<std::mutex> lock(g_weight_mu);
    return g_prepared_peak_bytes;
}

uint64_t xsai_executor_scratch_bytes(void) {
    std::lock_guard<std::mutex> lock(g_mu);
    return g_executor_scratch_bytes;
}

uint64_t xsai_executor_scratch_peak_bytes(void) {
    std::lock_guard<std::mutex> lock(g_mu);
    return g_executor_scratch_peak_bytes;
}

uint64_t xsai_executor_live_count(void) {
    std::lock_guard<std::mutex> lock(g_mu);
    return g_executor_live_count;
}

void xsai_plan_cache_reset_counts(void) {
    std::lock_guard<std::mutex> lock(g_mu);
    g_create_count = 0;
    g_hit_count = 0;
    g_key_miss_count = 0;
    g_execute_count = 0;
    g_executor_scratch_peak_bytes = g_executor_scratch_bytes;
}

void xsai_plan_cache_clear(void) {
    std::vector<CacheEntry> entries;
    {
        std::lock_guard<std::mutex> lock(g_mu);
        for (auto & entry : g_cache) {
            entries.push_back(std::move(entry.second));
        }
        g_cache.clear();
    }
    for (auto & entry : entries) {
        wait_and_destroy(std::move(entry));
    }
}

size_t xsai_plan_cache_live(void) {
    std::lock_guard<std::mutex> lock(g_mu);
    return g_cache.size();
}

extern "C" void xsai_plan_cache_retain(const void * const * ops, size_t count) {
    std::vector<CacheEntry> dropped;
    {
        std::lock_guard<std::mutex> lock(g_mu);
        std::unordered_set<const void *> live;
        for (size_t i = 0; i < count; ++i) {
            if (ops != nullptr) {
                live.insert(ops[i]);
            }
        }
        for (auto it = g_cache.begin(); it != g_cache.end(); ) {
            if (live.find(it->first) == live.end()) {
                dropped.push_back(std::move(it->second));
                it = g_cache.erase(it);
            } else {
                ++it;
            }
        }
    }
    for (auto & entry : dropped) {
        wait_and_destroy(std::move(entry));
    }
}

namespace {

/* Frees the adapter-owned conversion buffers behind one weight plan. */
void destroy_weight_slot(const void * tensor, bool require_op) {
    WeightSlot slot;
    {
        std::lock_guard<std::mutex> lock(g_weight_mu);
        const auto it = g_weights.find(tensor);
        if (it == g_weights.end()) {
            return;
        }
        slot = std::move(it->second);
        g_weights.erase(it);
    }
    if (slot.prepared) {
        slot.prepared.reset();
        note_weight_destroy(require_op);
    }
    std::free(slot.payload);
    std::free(slot.scale);
}

int retire_weight_locked_copy(const void * tensor, std::vector<CacheEntry> * retired) {
    int count = 0;
    for (auto it = g_cache.begin(); it != g_cache.end(); ) {
        if (!it->second.general && it->second.key.weight_identity == tensor) {
            retired->push_back(std::move(it->second));
            it = g_cache.erase(it);
            ++count;
        } else {
            ++it;
        }
    }
    return count;
}

}  // namespace

/* IEEE binary16 bits to binary32; Q8_0 stores the block scale little-endian. */
static float q8_scale_from_fp16(uint16_t value) {
    const uint32_t sign = (uint32_t)(value & 0x8000u) << 16;
    int32_t exponent = (value >> 10) & 0x1fu;
    uint32_t fraction = value & 0x3ffu;
    uint32_t bits;
    if (exponent == 0) {
        if (fraction == 0) {
            bits = sign;
        } else {
            exponent = 1;
            while ((fraction & 0x400u) == 0) {
                fraction <<= 1;
                --exponent;
            }
            fraction &= 0x3ffu;
            bits = sign | ((uint32_t)(exponent + 112) << 23) | (fraction << 13);
        }
    } else if (exponent == 0x1fu) {
        bits = sign | 0x7f800000u | (fraction << 13);
    } else {
        bits = sign | ((uint32_t)(exponent + 112) << 23) | (fraction << 13);
    }
    float result;
    std::memcpy(&result, &bits, sizeof(result));
    return result;
}

xsai_status_t xsai_weight_refresh_q8(
    const void * tensor,
    const void * q8_data,
    int64_t rows,
    int64_t logical_k,
    uint64_t generation) {
    if (tensor == nullptr || q8_data == nullptr || rows <= 0 || logical_k <= 0) {
        return XSAI_STATUS_INVALID_ARGUMENT;
    }
    const int64_t blocks = (logical_k + 31) / 32;
    if ((uint64_t)rows > SIZE_MAX / (uint64_t)logical_k ||
        (uint64_t)rows > SIZE_MAX / sizeof(float)) {
        return XSAI_STATUS_INVALID_ARGUMENT;
    }
    const size_t payload_bytes = (size_t)rows * (size_t)logical_k;
    const size_t scale_bytes = (size_t)rows * sizeof(float);

    /*
     * Q8_0 packs one fp16 scale and 32 int8 quants per 34-byte block. The
     * target INT8_PER_CHANNEL layout keeps one int8 code per weight and one
     * fp32 scale per output channel, so each weight row is dequantized and
     * requantized against its own maximum. The AME full-K tile then
     * accumulates the full K extent before a single rescale.
     */
    auto * payload = static_cast<int8_t *>(std::malloc(payload_bytes));
    auto * scale = static_cast<float *>(std::malloc(scale_bytes));
    if (payload == nullptr || scale == nullptr) {
        std::free(payload);
        std::free(scale);
        return XSAI_STATUS_OUT_OF_MEMORY;
    }
    const auto * q8_source = static_cast<const uint8_t *>(q8_data);
    for (int64_t row = 0; row < rows; ++row) {
        const uint8_t * source_row = q8_source + (size_t)row * (size_t)blocks * 34u;
        int8_t * payload_row = payload + (size_t)row * (size_t)logical_k;
        float amax = 0.0f;
        for (int64_t block = 0; block < blocks; ++block) {
            const uint8_t * source_block = source_row + (size_t)block * 34u;
            uint16_t scale_bits;
            std::memcpy(&scale_bits, source_block, sizeof(scale_bits));
            const float block_scale = q8_scale_from_fp16(scale_bits);
            const int64_t offset = block * 32;
            const int64_t take = logical_k - offset < 32 ? logical_k - offset : 32;
            for (int64_t i = 0; i < take; ++i) {
                const float value =
                    block_scale * (float)(int8_t)source_block[2 + i];
                const float magnitude = std::fabs(value);
                if (magnitude > amax) {
                    amax = magnitude;
                }
            }
        }
        const float row_scale = amax / 127.0f;
        const float inverse = row_scale != 0.0f ? 1.0f / row_scale : 0.0f;
        scale[row] = row_scale;
        for (int64_t block = 0; block < blocks; ++block) {
            const uint8_t * source_block = source_row + (size_t)block * 34u;
            uint16_t scale_bits;
            std::memcpy(&scale_bits, source_block, sizeof(scale_bits));
            const float block_scale = q8_scale_from_fp16(scale_bits);
            const int64_t offset = block * 32;
            const int64_t take = logical_k - offset < 32 ? logical_k - offset : 32;
            for (int64_t i = 0; i < take; ++i) {
                float code =
                    block_scale * (float)(int8_t)source_block[2 + i] * inverse;
                code = std::roundf(code);
                if (code > 127.0f) {
                    code = 127.0f;
                } else if (code < -127.0f) {
                    code = -127.0f;
                }
                payload_row[offset + i] = (int8_t)code;
            }
        }
    }

    {
        std::lock_guard<std::mutex> lock(g_mu);
        g_refreshing = tensor;
    }
    std::vector<CacheEntry> retired;
    int retired_count = 0;
    {
        std::lock_guard<std::mutex> lock(g_mu);
        retired_count = retire_weight_locked_copy(tensor, &retired);
    }
    for (auto & entry : retired) {
        wait_and_destroy(std::move(entry));
    }
    destroy_weight_slot(tensor, retired_count > 0);

    int64_t payload_shape[2] = {logical_k, rows};
    int64_t payload_strides[2] = {1, logical_k};
    int64_t scale_shape[2] = {1, rows};
    int64_t scale_strides[2] = {rows, 1};
    xsai_tensor_view_t payload_tensor{};
    payload_tensor.data = payload;
    payload_tensor.device = {XSAI_DEVICE_CPU, 0};
    payload_tensor.ndim = 2;
    payload_tensor.dtype = {XSAI_DTYPE_CODE_INT, 8, 1};
    payload_tensor.shape = payload_shape;
    payload_tensor.strides = payload_strides;
    xsai_tensor_view_t scale_tensor{};
    scale_tensor.data = scale;
    scale_tensor.device = {XSAI_DEVICE_CPU, 0};
    scale_tensor.ndim = 2;
    scale_tensor.dtype = {XSAI_DTYPE_CODE_FLOAT, 32, 1};
    scale_tensor.shape = scale_shape;
    scale_tensor.strides = scale_strides;
    xsai_weight_source_t source{};
    source.struct_size = sizeof(source);
    source.abi_version = XSAI_BLAS_ABI_VERSION;
    source.payload = &payload_tensor;
    source.scale = &scale_tensor;
    source.format = XSAI_QUANT_INT8_PER_CHANNEL;
    source.generation = generation;
    source.native_capabilities = XSAI_CAP_AME;

    std::optional<xsai::PreparedWeight> prepared;
    xsai_status_t status = XSAI_STATUS_SUCCESS;
    {
        ObserveSpan span(XSAI_OBS_PREPARE);
        status = prepared.emplace(source).creation_status();
    }
    if (status != XSAI_STATUS_SUCCESS) {
        std::free(payload);
        std::free(scale);
        std::lock_guard<std::mutex> lock(g_mu);
        if (g_refreshing == tensor) {
            g_refreshing = nullptr;
        }
        return status;
    }
    {
        std::lock_guard<std::mutex> lock(g_weight_mu);
        WeightSlot slot;
        slot.prepared = std::move(prepared);
        slot.arena_bytes = payload_bytes + scale_bytes;
        slot.payload = payload;
        slot.scale = scale;
        slot.generation = generation;
        g_weights[tensor] = std::move(slot);
        uint64_t live = 0;
        for (const auto & entry : g_weights) {
            live += entry.second.arena_bytes;
        }
        g_prepared_peak_bytes = std::max(g_prepared_peak_bytes, live);
    }
    std::lock_guard<std::mutex> lock(g_mu);
    if (g_refreshing == tensor) {
        g_refreshing = nullptr;
    }
    return XSAI_STATUS_SUCCESS;
}

void xsai_weight_release(const void * tensor) {
    if (tensor == nullptr) {
        return;
    }
    {
        std::lock_guard<std::mutex> lock(g_mu);
        g_refreshing = tensor;
    }
    std::vector<CacheEntry> retired;
    int retired_count = 0;
    {
        std::lock_guard<std::mutex> lock(g_mu);
        retired_count = retire_weight_locked_copy(tensor, &retired);
    }
    for (auto & entry : retired) {
        wait_and_destroy(std::move(entry));
    }
    destroy_weight_slot(tensor, retired_count > 0);
    std::lock_guard<std::mutex> lock(g_mu);
    if (g_refreshing == tensor) {
        g_refreshing = nullptr;
    }
}

const xsai_prepared_weight_t * xsai_weight_prepared(const void * tensor) {
    std::lock_guard<std::mutex> lock(g_weight_mu);
    const auto it = g_weights.find(tensor);
    if (it == g_weights.end()) {
        return nullptr;
    }
    return it->second.prepared->get();
}

uint64_t xsai_weight_generation(const void * tensor) {
    std::lock_guard<std::mutex> lock(g_weight_mu);
    const auto it = g_weights.find(tensor);
    if (it == g_weights.end()) {
        return 0;
    }
    return it->second.generation;
}

uint64_t xsai_executor_destroy_count(void) {
    std::lock_guard<std::mutex> lock(g_mu);
    return g_op_destroy_count;
}

uint64_t xsai_prepared_weight_destroy_count(void) {
    std::lock_guard<std::mutex> lock(g_mu);
    return g_weight_destroy_count;
}

int xsai_destroy_order_ok(void) {
    std::lock_guard<std::mutex> lock(g_mu);
    return g_order_violations == 0 && g_weight_destroy_count > 0 &&
        g_last_op_seq != 0 && g_last_op_seq < g_last_weight_seq;
}

void xsai_destroy_order_reset(void) {
    std::lock_guard<std::mutex> lock(g_mu);
    g_seq = 0;
    g_last_op_seq = 0;
    g_last_weight_seq = 0;
    g_op_destroy_count = 0;
    g_weight_destroy_count = 0;
    g_order_violations = 0;
}
