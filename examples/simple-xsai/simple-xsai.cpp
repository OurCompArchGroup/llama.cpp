// simple-xsai.cpp — llama.cpp inference benchmark for XiangShan RTL simulation
//
// Based on examples/simple/simple.cpp; adds:
//   - RISC-V rdcycle / rdinstret CSR reads for cycle-accurate measurement
//   - Separate profiling of prefill and per-token decode phases
//   - Structured performance report (TTFT, TPOT, IPC, tok/s) at a configurable
//     assumed CPU frequency (default 2 GHz)
//   - NEMU/XiangShan profiler protocol signals around the prefill phase so that
//     RTL checkpointing and SimPoint workflows can work as before

#include "llama.h"
#include "simple-xsai-params.h"

#ifdef GGML_XSAI_ALLOC
#    include "xsai_alloc.h"
#endif
#ifdef GGML_XSAI_BACKEND
#    include "xsai-backend.h"
#endif

#include <cinttypes>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

extern "C" void xsai_backend_print_report(void) __attribute__((weak));

// ---------------------------------------------------------------------------
// RISC-V hardware performance counters
// On non-RISC-V hosts both read as 0 so the binary remains buildable on x86.
// ---------------------------------------------------------------------------

static inline uint64_t read_cycle(void) {
#if defined(__riscv)
    uint64_t c;
    asm volatile("rdcycle %0" : "=r"(c));
    return c;
#else
    return 0;
#endif
}

static inline uint64_t read_instret(void) {
#if defined(__riscv)
    uint64_t c;
    asm volatile("rdinstret %0" : "=r"(c));
    return c;
#else
    return 0;
#endif
}

// ---------------------------------------------------------------------------
// NEMU / XiangShan profiler protocol
//   .insn r 0x6B, 0, 0, x0, x0, x0   (with a0 = code)
// ---------------------------------------------------------------------------

#define NEMU_DISABLE_TIME_INTR   0x100
#define NEMU_NOTIFY_PROFILER     0x101
#define NEMU_NOTIFY_PROFILE_EXIT 0x102

static void nemu_signal(int code) {
#if defined(__riscv)
    asm volatile(
        "mv a0, %0\n\t"
        ".insn r 0x6B, 0, 0, x0, x0, x0\n\t"
        :
        : "r"(code)
        : "a0");
#else
    (void)code;
#endif
}

// ---------------------------------------------------------------------------
// Cycle → time helpers (assumed CPU frequency)
// ---------------------------------------------------------------------------

static constexpr double CPU_FREQ_GHZ  = 2.0;          // 2 GHz
static constexpr double CYCLES_PER_MS = CPU_FREQ_GHZ * 1e6;

static inline double cy_to_ms(uint64_t cy) {
    return (double)cy / CYCLES_PER_MS;
}

static inline double cy_to_tps(uint64_t cy, int n) {
    if (cy == 0 || n <= 0) return 0.0;
    return (double)n / (cy_to_ms(cy) / 1000.0);
}

static inline double ipc(uint64_t cy, uint64_t ir) {
    return cy > 0 ? (double)ir / (double)cy : 0.0;
}

// ---------------------------------------------------------------------------
// Layer-output hash callback
//
// Called by ggml_backend_sched after each graph node.
//   ask=true  → return true to request that tensor data is kept readable
//   ask=false → tensor data is ready; compute and print hash
//
// Only fires for tensors whose names match "l_out-<N>" (one per transformer
// layer).  Uses FNV-1a over the raw element bytes so it is cheap on NEMU.
// ---------------------------------------------------------------------------

static uint32_t fnv1a_32(const void * data, size_t len) {
    const uint8_t * p   = (const uint8_t *)data;
    uint32_t        h   = 0x811c9dc5u;
    for (size_t i = 0; i < len; i++) {
        h ^= (uint32_t)p[i];
        h *= 0x01000193u;
    }
    return h;
}

// Returns the element size in bytes for a ggml type (only types used in
// llama.cpp 'l_out' tensors matter; anything exotic returns 0 → skip).
static size_t ggml_type_nbytes_per_elem(enum ggml_type t) {
    switch (t) {
        case GGML_TYPE_F32:  return 4;
        case GGML_TYPE_F16:  return 2;
        case GGML_TYPE_BF16: return 2;
        default:             return ggml_type_size(t) / ggml_blck_size(t);
    }
}

static bool layer_hash_cb(struct ggml_tensor * t, bool ask, void * /*user_data*/) {
    const char * name = ggml_get_name(t);

    // Only interested in "l_out-<N>" tensors
    if (strncmp(name, "l_out-", 6) != 0) {
        return false;  // don't need this tensor's data
    }

    if (ask) {
        return true;   // yes, keep the data accessible
    }

    // Compute total element count
    int64_t  ne    = ggml_nelements(t);
    size_t   esz   = ggml_type_nbytes_per_elem(t->type);
    uint32_t hash  = 0;

    if (esz > 0 && t->data != NULL) {
        hash = fnv1a_32(t->data, (size_t)ne * esz);
    }

    fprintf(stderr, "[layer_hash] %-12s  ne=%-8" PRId64 "  type=%-5s  fnv1a32=0x%08x\n",
            name, ne, ggml_type_name(t->type), hash);
    return true;
}

// ---------------------------------------------------------------------------

static void print_usage(const char * prog) {
    fprintf(stderr,
        "\nUsage: %s -m model.gguf [-n n_predict] [prompt]\n"
        "       %s --diagnose\n\n",
        prog,
        prog);
}

static void print_xsai_features(uint64_t features) {
    struct feature_name {
        uint64_t bit;
        const char * name;
    };
    static constexpr feature_name names[] = {
        { XSAI_BACKEND_FEATURE_Q8, "q8" },
        { XSAI_BACKEND_FEATURE_BF16, "bf16" },
        { XSAI_BACKEND_FEATURE_FLASH_ATTENTION, "flash-attention" },
        { XSAI_BACKEND_FEATURE_FLASH_VALIDATE, "flash-validate" },
        { XSAI_BACKEND_FEATURE_OBSERVE, "observe" },
    };

    bool first = true;
    for (const auto & feature : names) {
        if ((features & feature.bit) == 0) {
            continue;
        }
        fprintf(stderr, "%s%s", first ? "" : ",", feature.name);
        first = false;
    }
    if (first) {
        fprintf(stderr, "none");
    }
}

static void print_diagnose(const char * prog) {
    ggml_backend_load_all();

    fprintf(stderr, "XSAI runtime diagnostics\n");
    fprintf(stderr, "  executable : %s\n", prog);
    fprintf(stderr, "  runtime    : %s\n", llama_print_system_info());
    fprintf(stderr, "  devices    :\n");
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        fprintf(stderr, "    [%zu] %s (%s)\n", i,
                ggml_backend_dev_name(dev), ggml_backend_dev_description(dev));
    }
#ifdef GGML_XSAI_BACKEND
    xsai_backend_config_t config = {};
    if (!xsai_backend_config_get(&config)) {
        fprintf(stderr, "  xsai config: unavailable\n");
        return;
    }
    fprintf(stderr, "  xsai config: abi=%u initialized=%s features=",
            config.abi_version,
            xsai_backend_config_is_initialized() ? "yes" : "no-pending-default");
    print_xsai_features(config.enabled_features);
    fprintf(stderr, "\n");
#else
    fprintf(stderr, "  xsai config: not built\n");
#endif
}

int main(int argc, char ** argv) {
    std::string model_path;
    std::string prompt    = "Hello my name is";
    int         n_predict = 32;
    bool        diagnose  = false;

    // ---- argument parsing ----
    {
        int i = 1;
        for (; i < argc; i++) {
            if (strcmp(argv[i], "--diagnose") == 0) {
                diagnose = true;
            } else if (strcmp(argv[i], "-m") == 0) {
                if (i + 1 < argc) { model_path = argv[++i]; }
                else              { print_usage(argv[0]); return 1; }
            } else if (strcmp(argv[i], "-n") == 0) {
                if (i + 1 < argc) {
                    try { n_predict = std::stoi(argv[++i]); }
                    catch (...) { print_usage(argv[0]); return 1; }
                } else { print_usage(argv[0]); return 1; }
            } else {
                break; // remainder is the prompt
            }
        }
        if (diagnose) {
            print_diagnose(argv[0]);
            return 0;
        }
        if (model_path.empty()) { print_usage(argv[0]); return 1; }
        if (i < argc) {
            prompt = argv[i++];
            for (; i < argc; i++) { prompt += " "; prompt += argv[i]; }
        }
    }

    ggml_backend_load_all();

    // ---- load model (timed) ----
    llama_model_xsai_parms model_xsai_parms = llama_model_xsai_default_parms();

    llama_model_params model_params = to_llama_model_params(model_xsai_parms);

    const uint64_t cy_load_start = read_cycle();
    llama_model * model = llama_model_load_from_file(model_path.c_str(), model_params);
    const uint64_t cy_load_end   = read_cycle();

    if (!model) {
        fprintf(stderr, "%s: error: unable to load model\n", __func__);
        return 1;
    }

    const llama_vocab * vocab = llama_model_get_vocab(model);

    // ---- tokenize ----
    const int n_prompt = -llama_tokenize(
        vocab, prompt.c_str(), prompt.size(), NULL, 0, true, true);
    std::vector<llama_token> prompt_tokens(n_prompt);
    if (llama_tokenize(vocab, prompt.c_str(), prompt.size(),
                       prompt_tokens.data(), prompt_tokens.size(), true, true) < 0) {
        fprintf(stderr, "%s: error: failed to tokenize the prompt\n", __func__);
        return 1;
    }

    // ---- context ----
    llama_context_xsai_parms ctx_xsai_parms = llama_context_xsai_default_parms();
    ctx_xsai_parms.n_ctx   = n_prompt + n_predict - 1;
    ctx_xsai_parms.n_batch = n_prompt;
    ctx_xsai_parms.no_perf = false;

    llama_context_params ctx_params = to_llama_context_params(ctx_xsai_parms);

    llama_context * ctx = llama_init_from_model(model, ctx_params);
    if (!ctx) {
        fprintf(stderr, "%s: error: failed to create llama_context\n", __func__);
        return 1;
    }

    // ---- greedy sampler ----
    auto sparams    = llama_sampler_chain_default_params();
    sparams.no_perf = false;
    llama_sampler * smpl = llama_sampler_chain_init(sparams);
    llama_sampler_chain_add(smpl, llama_sampler_init_greedy());

    // ---- echo prompt tokens ----
    for (auto id : prompt_tokens) {
        char buf[128];
        int n = llama_token_to_piece(vocab, id, buf, sizeof(buf), 0, true);
        if (n < 0) {
            fprintf(stderr, "%s: error: failed to convert token to piece\n", __func__);
            return 1;
        }
        printf("%.*s", n, buf);
    }

    // ---- initial batch ----
    llama_batch batch = llama_batch_get_one(prompt_tokens.data(), prompt_tokens.size());
    if (llama_model_has_encoder(model)) {
        if (llama_encode(ctx, batch)) {
            fprintf(stderr, "%s: failed to encode\n", __func__);
            return 1;
        }
        llama_token dec_start = llama_model_decoder_start_token(model);
        if (dec_start == LLAMA_TOKEN_NULL) dec_start = llama_vocab_bos(vocab);
        batch = llama_batch_get_one(&dec_start, 1);
    }

    // ---- per-phase cycle counters ----
    uint64_t cy_prefill = 0, ir_prefill = 0;
    uint64_t cy_decode  = 0, ir_decode  = 0;
    std::vector<uint64_t> cy_per_token;   // per-decode-step cycles for TPOT variance
    cy_per_token.reserve(n_predict);

    int  n_pos    = 0;
    int  n_decode = 0;
    bool is_prefill = true;
    llama_token new_token_id;

    // ==============================================================
    // Main inference loop
    // ==============================================================
    for (; n_pos + batch.n_tokens < n_prompt + n_predict; ) {

        if (is_prefill) {
            // -------- PREFILL phase --------
            // Signal profiler to start sampling (used by NEMU SimPoint / RTL ckpt)
            nemu_signal(NEMU_DISABLE_TIME_INTR);
            nemu_signal(NEMU_NOTIFY_PROFILER);

            printf("\n--- prefill: processing %d prompt tokens ---\n", batch.n_tokens);
            const uint64_t cy0 = read_cycle();
            const uint64_t ir0 = read_instret();
            if (llama_decode(ctx, batch)) {
                fprintf(stderr, "%s: failed to eval (prefill)\n", __func__);
                return 1;
            }
            cy_prefill = read_cycle()   - cy0;
            ir_prefill = read_instret() - ir0;

            // nemu_signal(NEMU_NOTIFY_PROFILE_EXIT);
            is_prefill = false;

        } else {
            // -------- DECODE phase (one token per call) --------
            const uint64_t cy0 = read_cycle();
            const uint64_t ir0 = read_instret();
            if (llama_decode(ctx, batch)) {
                fprintf(stderr, "%s: failed to eval (decode)\n", __func__);
                return 1;
            }
            const uint64_t dcy = read_cycle()   - cy0;
            const uint64_t dir = read_instret() - ir0;
            cy_decode += dcy;
            ir_decode += dir;
            cy_per_token.push_back(dcy);
        }

        n_pos += batch.n_tokens;

        // ---- sample next token ----
        new_token_id = llama_sampler_sample(smpl, ctx, -1);
        if (llama_vocab_is_eog(vocab, new_token_id)) break;

        char buf[128];
        int n = llama_token_to_piece(vocab, new_token_id, buf, sizeof(buf), 0, true);
        if (n < 0) {
            fprintf(stderr, "%s: error: failed to convert token to piece\n", __func__);
            return 1;
        }
        printf("%.*s", n, buf);
        fflush(stdout);

        batch = llama_batch_get_one(&new_token_id, 1);
        n_decode++;
    }

    printf("\n");

    // ==============================================================
    // Performance report
    // ==============================================================
    const uint64_t cy_load  = cy_load_end - cy_load_start;
    const uint64_t cy_total = cy_prefill + cy_decode;

    fprintf(stderr, "\n");
    fprintf(stderr, "======= XSAI Inference Report  (CPU @ %.0f GHz assumed) =======\n",
            CPU_FREQ_GHZ);

    fprintf(stderr, "  model load        : %13" PRIu64 " cycles  %10.3f ms\n",
            cy_load, cy_to_ms(cy_load));
    fprintf(stderr, "\n");

    // -- prefill --
    fprintf(stderr, "  prompt tokens     : %d\n", n_prompt);
    fprintf(stderr, "  prefill cycles    : %13" PRIu64 "         %10.3f ms\n",
            cy_prefill, cy_to_ms(cy_prefill));
    fprintf(stderr, "  prefill IPC       : %.3f\n", ipc(cy_prefill, ir_prefill));
    fprintf(stderr, "  TTFT              :                   %10.3f ms\n",
            cy_to_ms(cy_prefill));
    fprintf(stderr, "  prompt throughput : %10.2f tok/s\n",
            cy_to_tps(cy_prefill, n_prompt));
    fprintf(stderr, "\n");

    // -- decode --
    fprintf(stderr, "  decode tokens     : %d\n", n_decode);
    if (n_decode > 0) {
        const double tpot_avg_ms = cy_to_ms(cy_decode) / n_decode;

        fprintf(stderr, "  decode cycles     : %13" PRIu64 "         %10.3f ms\n",
                cy_decode, cy_to_ms(cy_decode));
        fprintf(stderr, "  decode IPC        : %.3f\n", ipc(cy_decode, ir_decode));
        fprintf(stderr, "  decode throughput : %10.2f tok/s\n",
                cy_to_tps(cy_decode, n_decode));
        fprintf(stderr, "  TPOT avg          : %13" PRIu64 " cycles  %10.3f ms/tok\n",
                cy_decode / (uint64_t)n_decode, tpot_avg_ms);

        if (!cy_per_token.empty()) {
            uint64_t cy_min = cy_per_token[0], cy_max = cy_per_token[0];
            for (auto c : cy_per_token) {
                if (c < cy_min) cy_min = c;
                if (c > cy_max) cy_max = c;
            }
            fprintf(stderr, "  TPOT min          : %13" PRIu64 " cycles  %10.3f ms/tok\n",
                    cy_min, cy_to_ms(cy_min));
            fprintf(stderr, "  TPOT max          : %13" PRIu64 " cycles  %10.3f ms/tok\n",
                    cy_max, cy_to_ms(cy_max));
        }
    }
    fprintf(stderr, "\n");
    fprintf(stderr, "  total inference   : %13" PRIu64 " cycles  %10.3f ms\n",
            cy_total, cy_to_ms(cy_total));
    fprintf(stderr, "================================================================\n");
    fprintf(stderr, "\n");
#ifdef GGML_XSAI_ALLOC
    xsai_alloc_print_stats();
#endif
    if (xsai_backend_print_report) {
        xsai_backend_print_report();
    }
    // llama_perf_sampler_print(smpl);
    // llama_perf_context_print(ctx);
    fprintf(stderr, "\n");

    llama_sampler_free(smpl);
    llama_free(ctx);
    llama_model_free(model);

    return 0;
}
