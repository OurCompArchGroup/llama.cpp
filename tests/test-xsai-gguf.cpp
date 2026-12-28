#include "llama.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <vector>

int main(int argc, char ** argv) {
    const bool reject = argc == 3 && std::strcmp(argv[2], "--reject") == 0;
    const bool save = argc == 4 && std::strcmp(argv[2], "--logits") == 0;
    if (argc != 2 && !reject && !save) {
        return 2;
    }
    llama_backend_init();
    auto params = llama_model_default_params();
    params.n_gpu_layers = 0;
    auto * model = llama_model_load_from_file(argv[1], params);
    if (!model || reject) {
        if (model) {
            llama_model_free(model);
        }
        llama_backend_free();
        return !model && reject ? 0 : 1;
    }
    auto config = llama_context_default_params();
    config.n_ctx = config.n_batch = config.n_ubatch = 256;
    config.n_threads = config.n_threads_batch = 1;
    config.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    config.offload_kqv = false;
    auto * context = llama_init_from_model(model, config);
    GGML_ASSERT(context);
    std::vector<llama_token> prompt(256);
    for (int index = 0; index < 256; ++index) {
        prompt[index] = 100 + index;
    }
    GGML_ASSERT(llama_decode(context, llama_batch_get_one(prompt.data(), 256)) == 0);
    const float * logits = llama_get_logits_ith(context, -1);
    const auto count = llama_vocab_n_tokens(llama_model_get_vocab(model));
    GGML_ASSERT(logits && std::all_of(logits, logits + count, [](float value) { return std::isfinite(value); }));
    const auto extrema = std::minmax_element(logits, logits + count);
    GGML_ASSERT(*extrema.second > *extrema.first);
    if (save) {
        std::ofstream output(argv[3], std::ios::binary);
        output.write(reinterpret_cast<const char *>(logits), count * sizeof(float));
        output.close();
        GGML_ASSERT(output);
    }
    std::printf("PP256 GGUF PASS logits=%d min=%g max=%g\n", count, *extrema.first, *extrema.second);
    llama_free(context);
    llama_model_free(model);
    llama_backend_free();
}
