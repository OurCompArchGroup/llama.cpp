// Run with a v2 sequence-axis GGUF and BITVLA_KV_PACK=direct.
#include "llama.h"

#include <algorithm>
#include <cstring>
#include <cstdio>
#include <vector>

int main(int argc, char ** argv) {
    const bool no_offload = argc == 3 && std::strcmp(argv[2], "--no-offload-kqv") == 0;
    if (argc != 2 && !no_offload) {
        std::fprintf(stderr, "usage: test-bitvla-state MODEL.gguf [--no-offload-kqv]\n");
        return 1;
    }
    ggml_backend_load_all();
    llama_backend_init();
    auto * model = llama_model_load_from_file(argv[1], llama_model_default_params());
    GGML_ASSERT(model);
    auto params = llama_context_default_params();
    params.type_k = params.type_v = GGML_TYPE_F32;
    params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    params.n_ctx = params.n_batch = params.n_ubatch = 256;
    params.n_threads = params.n_threads_batch = 1;
    params.offload_kqv = !no_offload;
    params.kv_unified = true;
    params.n_seq_max = 2;
    auto * ctx = llama_init_from_model(model, params);
    GGML_ASSERT(ctx);
    auto mem = llama_get_memory(ctx);
    GGML_ASSERT(!llama_memory_can_shift(mem));
    llama_batch b = llama_batch_init(2, 0, 2);
    b.n_tokens = 2;
    for (int i = 0; i < 2; ++i) {
        b.token[i] = 1 + i;
        b.pos[i] = i;
        b.n_seq_id[i] = 1;
        b.seq_id[i][0] = i;
        b.logits[i] = 1;
    }
    GGML_ASSERT(llama_decode(ctx, b) < 0);
    b.seq_id[1][0] = 0;
    b.n_seq_id[0] = 2;
    b.seq_id[0][1] = 1;
    GGML_ASSERT(llama_decode(ctx, b) < 0);
    GGML_ASSERT(llama_memory_seq_pos_max(mem, 0) == -1);
    b.n_seq_id[0] = 1;
    GGML_ASSERT(llama_decode(ctx, b) == 0);
    llama_memory_seq_add(mem, 0, 0, -1, 1);
    llama_memory_seq_div(mem, 0, 0, -1, 2);
    GGML_ASSERT(llama_memory_seq_pos_max(mem, 0) == 1);

    std::vector<uint8_t> seq(llama_state_seq_get_size(ctx, 0));
    std::vector<uint8_t> state(llama_state_get_size(ctx));
    GGML_ASSERT(llama_state_seq_get_data(ctx, seq.data(), seq.size(), 0) == seq.size());
    GGML_ASSERT(llama_state_get_data(ctx, state.data(), state.size()) == state.size());
    b.n_tokens = 1;
    b.pos[0] = 2;
    auto step = [&]() {
        GGML_ASSERT(llama_decode(ctx, b) == 0);
        auto * logits = llama_get_logits_ith(ctx, 0);
        GGML_ASSERT(logits);
        return std::vector<float>(logits, logits + llama_vocab_n_tokens(llama_model_get_vocab(model)));
    };
    const auto expected = step();
    GGML_ASSERT(llama_memory_seq_rm(mem, 0, 2, -1));
    GGML_ASSERT(step() == expected);

    // A copied prefix is valid when each decode uses just one sequence.
    // Insert another branch between the prefix and the original next token.
    GGML_ASSERT(llama_memory_seq_rm(mem, 0, 2, -1));
    llama_memory_seq_cp(mem, 0, 1, 0, -1);
    GGML_ASSERT(llama_memory_seq_pos_max(mem, 1) == 1);
    b.seq_id[0][0] = 1;
    b.token[0] = 3;
    const auto other = step();
    GGML_ASSERT(other != expected);
    b.seq_id[0][0] = 0;
    b.token[0] = 1;
    GGML_ASSERT(step() == expected);
    GGML_ASSERT(llama_memory_seq_rm(mem, 1, 2, -1));
    b.seq_id[0][0] = 1;
    b.token[0] = 3;
    GGML_ASSERT(step() == other);
    b.seq_id[0][0] = 0;
    b.token[0] = 1;

    llama_memory_clear(mem, true);
    // A legacy snapshot begins with the number of streams (one here).
    uint32_t streams = 1;
    auto untagged = seq;
    std::memcpy(untagged.data(), &streams, sizeof(streams));
    GGML_ASSERT(llama_state_seq_set_data(ctx, untagged.data(), untagged.size(), 0) == 0);
    GGML_ASSERT(llama_memory_seq_pos_max(mem, 0) == -1);
    GGML_ASSERT(llama_state_seq_set_data(ctx, seq.data(), seq.size(), 0) == seq.size());
    GGML_ASSERT(step() == expected);
    llama_memory_clear(mem, true);
    GGML_ASSERT(llama_state_set_data(ctx, state.data(), state.size()) == state.size());
    GGML_ASSERT(step() == expected);
    llama_free(ctx);

    params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    ctx = llama_init_from_model(model, params);
    GGML_ASSERT(ctx);
    GGML_ASSERT(llama_state_seq_set_data(ctx, seq.data(), seq.size(), 0) == 0);
    GGML_ASSERT(llama_state_set_data(ctx, state.data(), state.size()) == 0);
    GGML_ASSERT(llama_memory_seq_pos_max(llama_get_memory(ctx), 0) == -1);
    llama_batch_free(b);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    std::puts("PASS BitVLA sequence validation, rollback and state compatibility");
}
