extern "C" const unsigned char kv_mode;
extern "C" int printf_(const char *, ...);
static unsigned direct_keys, direct_values;

extern "C" void kv_report() {
    printf_("KV_DIRECT mode=%u keys=%u values=%u\n", unsigned(kv_mode), direct_keys, direct_values);
}

static ggml_tensor * cache_target(const ggml_cgraph * graph, int index, bool value) {
    const int end = index + (value ? 10 : 2);
    if (end >= graph->n_nodes || !graph->use_counts || !ggml_node_has_n_uses(graph, index, 1)) {
        return nullptr;
    }
    auto * producer = graph->nodes[index];
    auto * update = graph->nodes[end];
    if (update->op != GGML_OP_SET_ROWS || !(update->flags & GGML_TENSOR_FLAG_COMPUTE) ||
        !update->view_src || update->view_src != update->src[2] || update->view_offs ||
        update->data != update->view_src->data || update->type != GGML_TYPE_BF16 ||
        update->ne[0] != 1024 || update->ne[1] != 256 || !ggml_is_contiguous(update) ||
        !update->view_src->buffer || update->view_src->buffer->usage == GGML_BACKEND_BUFFER_USAGE_WEIGHTS ||
        reinterpret_cast<uintptr_t>(update->data) % 64 || !ggml_is_contiguous(producer) ||
        ggml_nelements(producer) != 256 * 1024 || !disjoint(update, producer)) {
        return nullptr;
    }
    const auto * view = graph->nodes[end - 1];
    const auto * previous = value ? graph->nodes[index + 1] : producer;
    if (update->src[0] != view || view->op != GGML_OP_VIEW || view->src[0] != previous ||
        view->view_src != producer || view->view_offs || view->data != producer->data ||
        view->type != producer->type || (view->flags & GGML_TENSOR_FLAG_OUTPUT) ||
        ggml_node_get_use_count(graph, end - 1) != 1) {
        return nullptr;
    }
    if (value && (previous->op != GGML_OP_RESHAPE || previous->src[0] != producer ||
                  previous->view_src != producer || previous->view_offs ||
                  previous->data != producer->data || (previous->flags & GGML_TENSOR_FLAG_OUTPUT) ||
                  ggml_node_get_use_count(graph, index + 1) != 1)) {
        return nullptr;
    }
    const auto * indices = update->src[1];
    if (view->ne[1] != 256 || indices->ne[0] != 256 ||
        indices->op != GGML_OP_NONE || !disjoint(indices, update)) {
        return nullptr;
    }
    for (int pos = index; pos < end; ++pos) {
        const auto * node = graph->nodes[pos];
        if (!disjoint(node, update) || !disjoint(node, indices)) {
            return nullptr;
        }
        for (const auto * source : node->src) {
            if (source && !disjoint(source, update)) {
                return nullptr;
            }
        }
    }
    const auto * ids = static_cast<const int64_t *>(indices->data);
    for (int row = 0; row < 256; ++row) {
        if (ids[row] != row) {
            return nullptr;
        }
    }
    return update;
}

#ifdef GGML_XSAI_PROJECTIONS
static bool project_value(ActivationCache & activation, ggml_tensor * product, ggml_tensor * target) {
    const xsai::QuantizedView weight{
        {product->src[0]->data, {1024, 1024}, xsai::DType::i8(), xsai::Layout::column_major(1024)},
        {static_cast<float *>(product->src[2]->data), {1, 1024}}, xsai::Format::q8_channel};
    const xsai::TensorView output(target->data, {256, 1024}, xsai::DType::bf16());
    return xsai::gemm_q8({activation.codes.data(), {256, 1024}}, {activation.scales.data(), {256}},
                         weight, output, {xsai::Backend::ame}) == xsai::Status::success;
}
#endif

static bool rotate_key(ggml_tensor * norm, ggml_tensor * mul, ggml_tensor * rope, ggml_tensor * target) {
    auto destination = *rope;
    destination.data = target->data;
    if (!rotate_qk(norm, mul, &destination)) {
        return false;
    }
#if AM_DENSE
    if (!rotate_qk(norm, mul, rope)) {
        return false;
    }
#endif
    return true;
}

#if AM_DENSE
static bool check_cache(ggml_tensor * update, bool value) {
    auto reference = *update;
    auto storage = xsai::memory::Pool{}.allocate<uint16_t>(256 * 1024);
    if (!storage) {
        return false;
    }
    reference.data = storage.data();
    if (!compute_op(&reference)) {
        return false;
    }
    const auto * actual = static_cast<const uint16_t *>(update->data);
    unsigned errors = 0, nonzero = 0;
    unsigned long digest = 14695981039346656037UL;
    for (int index = 0; index < 256 * 1024; ++index) {
        errors += actual[index] != storage.data()[index] || (actual[index] & 0x7f80) == 0x7f80;
        nonzero += (actual[index] & 0x7fff) != 0;
        digest = (digest ^ actual[index]) * 1099511628211UL;
    }
    printf_("KV_BITS value=%u count=262144 errors=%u nonzero=%u digest=%lu\n",
            unsigned(value), errors, nonzero, digest);
    return errors == 0 && nonzero != 0;
}
#endif
