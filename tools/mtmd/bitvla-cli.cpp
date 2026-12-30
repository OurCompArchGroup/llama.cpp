#include "arg.h"
#include "../../src/bitvla-quant.h"
#include "common.h"
#include "debug.h"
#include "log.h"
#include "llama.h"
#include "mtmd.h"
#include "mtmd-helper.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using json = nlohmann::ordered_json;

static llama_token action_token(const llama_model * model, const char * key, llama_token fallback) {
    char text[32];
    const int n = llama_model_meta_val_str(model, key, text, sizeof(text));
    llama_token id = fallback;
    if (n >= 0) {
        if (n >= int(sizeof(text))) {
            throw std::runtime_error(std::string("invalid token metadata: ") + key);
        }
        const auto result = std::from_chars(text, text + n, id);
        if (result.ec != std::errc() || result.ptr != text + n) {
            throw std::runtime_error(std::string("invalid token metadata: ") + key);
        }
    }
    if (id < 0 || id >= llama_vocab_n_tokens(llama_model_get_vocab(model))) {
        throw std::runtime_error(std::string("token outside vocabulary: ") + key);
    }
    return id;
}

struct bitvla_options {
    std::vector<float> proprio;
    std::string stats_path;
    std::string stats_key;
};

struct normalization_stats {
    std::vector<float> action_low;
    std::vector<float> action_high;
    std::vector<bool> action_mask;
    std::vector<float> proprio_low;
    std::vector<float> proprio_high;
};

static void print_usage(int /*argc*/, char ** argv) {
    LOG(
        "BitVLA action prediction\n\n"
        "Usage: %s -m MODEL --mmproj MMPROJ --image IMAGE[,IMAGE...] "
        "-p INSTRUCTION --proprio V0,...,V7 [options]\n\n"
        "For legacy GGUF set BITVLA_QUANT=v1 or v2 (default v1).\n"
        "BitVLA options:\n"
        "  --image FILES       comma-separated images in model input order\n"
        "  --proprio VALUES    comma-separated state vector\n"
        "  --stats FILE        dataset_statistics.json; normalizes state and unnormalizes actions\n"
        "  --stats-key NAME    dataset key in the statistics file (auto-selected when unique)\n",
        argv[0]);
}

static std::vector<float> parse_floats(const std::string & value) {
    std::vector<float> result;
    std::stringstream stream(value);
    std::string item;
    while (std::getline(stream, item, ',')) {
        size_t used = 0;
        const float parsed = std::stof(item, &used);
        if (used != item.size() || !std::isfinite(parsed)) {
            throw std::invalid_argument("invalid --proprio value: " + item);
        }
        result.push_back(parsed);
    }
    return result;
}

static std::vector<char *> parse_bitvla_args(
        int argc,
        char ** argv,
        bitvla_options & options) {
    std::vector<char *> common_argv = { argv[0] };
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto require_value = [&]() -> const char * {
            if (++i >= argc) {
                throw std::invalid_argument("missing value for " + arg);
            }
            return argv[i];
        };

        if (arg == "--proprio") {
            options.proprio = parse_floats(require_value());
        } else if (arg == "--stats") {
            options.stats_path = require_value();
        } else if (arg == "--stats-key") {
            options.stats_key = require_value();
        } else {
            common_argv.push_back(argv[i]);
        }
    }
    return common_argv;
}

static std::vector<float> json_floats(const json & value, const char * name) {
    if (!value.is_array()) {
        throw std::runtime_error(std::string("statistics field is not an array: ") + name);
    }
    return value.get<std::vector<float>>();
}

static normalization_stats load_stats(
        const std::string & path,
        const std::string & requested_key,
        int action_dim,
        int proprio_dim) {
    std::ifstream input(path);
    if (!input) {
        throw std::runtime_error("failed to open statistics file: " + path);
    }

    json root;
    input >> root;
    if (!root.is_object() || root.empty()) {
        throw std::runtime_error("statistics file has no dataset entries: " + path);
    }

    std::string key = requested_key;
    if (key.empty()) {
        if (root.size() != 1) {
            throw std::runtime_error("--stats-key is required when the statistics file has multiple datasets");
        }
        key = root.begin().key();
    }
    if (!root.contains(key)) {
        throw std::runtime_error("statistics key not found: " + key);
    }

    const auto & dataset = root.at(key);
    const auto & action = dataset.at("action");
    const auto & proprio = dataset.at("proprio");
    normalization_stats stats;
    stats.action_low = json_floats(action.at("q01"), "action.q01");
    stats.action_high = json_floats(action.at("q99"), "action.q99");
    stats.proprio_low = json_floats(proprio.at("q01"), "proprio.q01");
    stats.proprio_high = json_floats(proprio.at("q99"), "proprio.q99");
    stats.action_mask.assign(action_dim, true);
    if (action.contains("mask")) {
        stats.action_mask = action.at("mask").get<std::vector<bool>>();
    }

    if ((int) stats.action_low.size() != action_dim ||
            (int) stats.action_high.size() != action_dim ||
            (int) stats.action_mask.size() != action_dim ||
            (int) stats.proprio_low.size() != proprio_dim ||
            (int) stats.proprio_high.size() != proprio_dim) {
        throw std::runtime_error("statistics dimensions do not match the BitVLA action metadata");
    }
    return stats;
}

static std::vector<float> normalize_proprio(
        const std::vector<float> & proprio,
        const normalization_stats & stats) {
    std::vector<float> result(proprio.size());
    for (size_t i = 0; i < proprio.size(); ++i) {
        const float range = stats.proprio_high[i] - stats.proprio_low[i] + 1e-8f;
        result[i] = std::clamp(2.0f * (proprio[i] - stats.proprio_low[i]) / range - 1.0f, -1.0f, 1.0f);
    }
    return result;
}

static std::vector<float> unnormalize_actions(
        const std::vector<float> & actions,
        const normalization_stats & stats,
        int action_dim) {
    std::vector<float> result(actions.size());
    for (size_t i = 0; i < actions.size(); ++i) {
        const int dim = i % action_dim;
        result[i] = stats.action_mask[dim]
            ? 0.5f * (actions[i] + 1.0f) *
                (stats.action_high[dim] - stats.action_low[dim] + 1e-8f) + stats.action_low[dim]
            : actions[i];
    }
    return result;
}

static std::string make_prompt(std::string instruction, size_t n_images) {
    instruction.erase(instruction.begin(), std::find_if(instruction.begin(), instruction.end(), [](unsigned char c) {
        return !std::isspace(c);
    }));
    instruction.erase(std::find_if(instruction.rbegin(), instruction.rend(), [](unsigned char c) {
        return !std::isspace(c);
    }).base(), instruction.end());
    std::transform(instruction.begin(), instruction.end(), instruction.begin(), [](unsigned char c) {
        return (char) std::tolower(c);
    });
    if (!instruction.empty() && instruction.back() == '?') {
        instruction.pop_back();
    }

    std::string media_markers;
    for (size_t i = 0; i < n_images; ++i) {
        media_markers += mtmd_default_marker();
    }

    return std::string(
        "System: A chat between a curious human and an artificial intelligence assistant. "
        "The assistant gives helpful, detailed, and polite answers to the human's questions.<|eot_id|>"
        "User: ") + media_markers +
        "<proprio_pad>What action should the robot take to " + instruction +
        "?<|eot_id|>Assistant: ";
}

static json action_matrix(const std::vector<float> & values, int chunk, int dim) {
    json result = json::array();
    for (int i = 0; i < chunk; ++i) {
        json row = json::array();
        for (int j = 0; j < dim; ++j) {
            row.push_back(values[(size_t) i * dim + j]);
        }
        result.push_back(std::move(row));
    }
    return result;
}

static bool check_finite(const char * name, const float * values, size_t count) {
    size_t n_invalid = 0;
    float min_value = INFINITY;
    float max_value = -INFINITY;
    for (size_t i = 0; i < count; ++i) {
        if (!std::isfinite(values[i])) {
            ++n_invalid;
        } else {
            min_value = std::min(min_value, values[i]);
            max_value = std::max(max_value, values[i]);
        }
    }
    if (n_invalid != 0) {
        LOG_ERR("%s contains %zu non-finite values out of %zu\n", name, n_invalid, count);
        return false;
    }
    LOG_INF("%s range: [%g, %g]\n", name, min_value, max_value);
    return true;
}

//
// Optional language-model layer dump (BITVLA_DUMP_LLM=<dir>).
//
// Uses the scheduler evaluation callback so no graph nodes are added.  The
// tensors are named by src/models/bitnet.cpp; Qcur/Kcur/Vcur appear twice
// (before/after RoPE), which is recorded as .pre/.post.  Files are raw
// float32 in ggml element order, and manifest.txt stores ne[] so the Python
// side can rebuild the canonical (token-major) shape.
//

struct bitvla_llm_dump {
    std::string dir;
    std::map<std::string, int> occurrences;
    bool active = false;
    std::ofstream manifest;
};

static bool bitvla_llm_dump_wanted(const char * name) {
    static const char * prefixes[] = {
        "Kraw-", "Kscale-", "Vscale-", "Vhistory-",
        "attn_norm-", "Qcur-", "Kcur-", "Vcur-", "attn_out-", "attn_sub_norm-",
        "attn_o_out-", "ffn_inp-", "ffn_norm-", "ffn_out-", "ffn_sub_norm-",
        "ffn_down-", "l_out-",
    };
    if (strcmp(name, "kq-0") == 0 || strcmp(name, "kq_soft_max-0") == 0 ||
        strcmp(name, "kqv-0") == 0 || strcmp(name, "result_norm") == 0) {
        return true;
    }
    for (const char * prefix : prefixes) {
        const size_t length = strlen(prefix);
        if (strncmp(name, prefix, length) != 0) {
            continue;
        }
        // require "<prefix><digits>" exactly; drop ggml auto-names such as
        // "Qcur-0 (view)" or "Qcur-0 (reshaped)"
        const char * suffix = name + length;
        if (*suffix == '\0') {
            continue;
        }
        bool digits = true;
        for (const char * c = suffix; *c != '\0'; ++c) {
            if (!std::isdigit((unsigned char) *c)) {
                digits = false;
                break;
            }
        }
        if (digits) {
            return true;
        }
    }
    return false;
}

static void bitvla_llm_dump_tensor(bitvla_llm_dump & dump, ggml_tensor * t) {
    if (t->type != GGML_TYPE_F32) {
        LOG_WRN("%s: skipping non-F32 tensor %s (type %s)\n",
                __func__, t->name, ggml_type_name(t->type));
        return;
    }

    const std::string base = t->name;
    int & occurrence = dump.occurrences[base];
    std::string suffix;
    const bool is_qkv =
        base.rfind("Qcur-", 0) == 0 || base.rfind("Kcur-", 0) == 0 || base.rfind("Vcur-", 0) == 0;
    if (is_qkv) {
        suffix = occurrence == 0 ? ".pre" : occurrence == 1 ? ".post" : ".occ" + std::to_string(occurrence);
    } else if (occurrence > 0) {
        suffix = ".occ" + std::to_string(occurrence);
    }
    ++occurrence;

    const std::string file_name = base + suffix + ".bin";
    const std::string path = dump.dir + "/" + file_name;
    const size_t n = (size_t) ggml_nelements(t);
    std::vector<float> values(n);
    ggml_backend_tensor_get(t, values.data(), 0, n * sizeof(float));

    std::ofstream out(path, std::ios::binary);
    if (!out) {
        LOG_ERR("%s: failed to open %s\n", __func__, path.c_str());
        return;
    }
    out.write(reinterpret_cast<const char *>(values.data()), (std::streamsize) (n * sizeof(float)));

    dump.manifest << file_name << ' ' << t->ne[0] << ' ' << t->ne[1] << ' '
                  << t->ne[2] << ' ' << t->ne[3] << ' ' << n << '\n';
    dump.manifest.flush();
}

static bool bitvla_llm_dump_cb(ggml_tensor * t, bool ask, void * user_data) {
    auto * dump = (bitvla_llm_dump *) user_data;
    if (ask) {
        return dump->active && t != nullptr && t->name[0] != '\0' && bitvla_llm_dump_wanted(t->name);
    }
    if (dump->active && t != nullptr) {
        bitvla_llm_dump_tensor(*dump, t);
    }
    return true;
}

static void bitvla_llm_dump_final(bitvla_llm_dump & dump, const std::vector<float> & values, int n_embd) {
    if (dump.dir.empty()) {
        return;
    }
    const std::string path = dump.dir + "/result_norm.bin";
    std::ofstream out(path, std::ios::binary);
    if (!out) {
        LOG_ERR("%s: failed to open %s\n", __func__, path.c_str());
        return;
    }
    out.write(reinterpret_cast<const char *>(values.data()),
              (std::streamsize) (values.size() * sizeof(float)));
    const int n_tokens = (int) (values.size() / (size_t) n_embd);
    dump.manifest << "result_norm.bin " << n_embd << ' ' << n_tokens << " 1 1 "
                  << values.size() << '\n';
    dump.manifest.flush();
    LOG_INF("%s: wrote %s (%d tokens x %d)\n", __func__, path.c_str(), n_tokens, n_embd);
}

static void bitvla_llm_dump_input(bitvla_llm_dump & dump, const std::vector<float> & embeddings, int n_embd) {
    if (dump.dir.empty()) {
        return;
    }
    const int n_tokens = (int) (embeddings.size() / (size_t) n_embd);
    const std::string path = dump.dir + "/inp_embd.bin";
    std::ofstream out(path, std::ios::binary);
    if (!out) {
        LOG_ERR("%s: failed to open %s\n", __func__, path.c_str());
        return;
    }
    out.write(reinterpret_cast<const char *>(embeddings.data()),
              (std::streamsize) (embeddings.size() * sizeof(float)));
    dump.manifest << "inp_embd.bin " << n_embd << ' ' << n_tokens << " 1 1 "
                  << embeddings.size() << '\n';
    dump.manifest.flush();
    LOG_INF("%s: wrote %s (%d tokens x %d)\n", __func__, path.c_str(), n_tokens, n_embd);
}

static void log_elapsed(const char * name, int64_t start) {
    LOG_INF("BITVLA_TIME stage=%s elapsed_us=%lld\n", name, (long long) (ggml_time_us() - start));
}

int main(int argc, char ** argv) {
    ggml_time_init();
    try {
        bitvla_options options;
        auto common_argv = parse_bitvla_args(argc, argv, options);

        common_params params;
        if (!common_params_parse((int) common_argv.size(), common_argv.data(), params, LLAMA_EXAMPLE_MTMD, print_usage)) {
            return 1;
        }

        bitvla_llm_dump llm_dump;
        if (const char * dump_dir = std::getenv("BITVLA_DUMP_LLM"); dump_dir != nullptr && dump_dir[0] != '\0') {
            llm_dump.dir = dump_dir;
            std::error_code ec;
            std::filesystem::create_directories(llm_dump.dir, ec);
            if (ec) {
                LOG_ERR("failed to create LLM dump directory %s: %s\n", llm_dump.dir.c_str(), ec.message().c_str());
                return 1;
            }
            llm_dump.manifest.open(llm_dump.dir + "/manifest.txt", std::ios::trunc);
            if (!llm_dump.manifest) {
                LOG_ERR("failed to open LLM dump manifest in %s\n", llm_dump.dir.c_str());
                return 1;
            }
            params.cb_eval = bitvla_llm_dump_cb;
            params.cb_eval_user_data = &llm_dump;
            LOG_INF("BITVLA_DUMP_LLM=%s: dumping named language-model tensors\n", llm_dump.dir.c_str());
        }
        if (params.model.path.empty() || params.mmproj.path.empty() || params.image.empty() ||
                params.prompt.empty() || options.proprio.empty()) {
            print_usage(argc, argv);
            LOG_ERR("model, mmproj, at least one image, instruction, and proprio state are required\n");
            return 1;
        }

        params.embedding = true;
        params.pooling_type = LLAMA_POOLING_TYPE_NONE;
        common_init();
        mtmd_helper_log_set(common_log_default_callback, nullptr);

        common_init_result_ptr llama_init = common_init_from_params(params);
        llama_model * model = llama_init->model();
        llama_context * lctx = llama_init->context();
        if (!model || !lctx) {
            return 1;
        }

        mtmd_context_params mparams = mtmd_context_params_default();
        mparams.use_gpu = params.mmproj_use_gpu;
        mparams.print_timings = true;
        mparams.n_threads = params.cpuparams.n_threads;
        mparams.flash_attn_type = params.flash_attn_type;
        mparams.warmup = params.warmup;
        mparams.image_min_tokens = params.image_min_tokens;
        mparams.image_max_tokens = params.image_max_tokens;
        base_callback_data cb_data;
        if (std::getenv("MTMD_DEBUG_GRAPH") != nullptr) {
            mparams.cb_eval_user_data = &cb_data;
            mparams.cb_eval = common_debug_cb_eval<false>;
        }
        mtmd::context_ptr mtmd_ctx(mtmd_init_from_file(params.mmproj.path.c_str(), model, mparams));
        if (!mtmd_ctx) {
            LOG_ERR("failed to load BitVLA multimodal model\n");
            return 1;
        }

        mtmd_action_info info;
        if (!mtmd_get_action_info(mtmd_ctx.get(), &info)) {
            LOG_ERR("mmproj does not contain a supported BitVLA action head\n");
            return 1;
        }
        char recipe[16] = {};
        const int32_t length = llama_model_meta_val_str(model, "bitvla.quant_version", recipe, sizeof(recipe));
        const char * legacy = std::getenv("BITVLA_QUANT");
        if (length <= 0 && (!legacy || !*legacy)) {
            throw std::runtime_error("legacy BitVLA text models require BITVLA_QUANT=v1 or v2");
        }
        if (length >= int32_t(sizeof(recipe)) || bitvla_use_v2(length > 0 ? recipe : "") != info.quant_v2) {
            throw std::runtime_error("BitVLA text and vision recipes disagree");
        }
        LOG_INF("BitVLA recipe=%s KV=%s\n", info.quant_v2 ? "v2" : "v1",
                info.quant_v2 ? "binary sign simulation (see branch axes)" : "unquantized");
        if (info.llm_dim != llama_model_n_embd_inp(model) ||
                (int) options.proprio.size() != info.proprio_dim) {
            LOG_ERR("BitVLA model or proprio dimensions do not match\n");
            return 1;
        }

        const auto stop_token = action_token(model, "bitvla.stop_token_id", 128001);
        const auto proprio_token = action_token(model, "bitvla.proprio_token_id", 128011);
        char stored[32] = {};
        const int mask_size = llama_model_meta_val_str(model, "bitvla.llm_attention", stored, sizeof(stored));
        if (mask_size >= int(sizeof(stored))) {
            throw std::runtime_error("invalid bitvla.llm_attention");
        }
        std::string mask = stored;
        if (mask_size < 0) {
            // 1105 exports have axis metadata. Older 0921 exports do not.
            mask = llama_model_meta_val_str(model, "bitvla.llm_v_quant_axis", stored, sizeof(stored)) > 0
                 ? "causal" : "bidirectional";
        }
        const char * override_mask = std::getenv("BITVLA_LLM_ATTENTION");
        if (override_mask && *override_mask) {
            mask = override_mask;
        }
        if (mask != "causal" && mask != "bidirectional") {
            throw std::runtime_error("BITVLA_LLM_ATTENTION must be causal or bidirectional");
        }
        const char * stop = std::getenv("BITVLA_STOP_AFTER_VISION");
        if (stop && *stop && std::strcmp(stop, "0") && std::strcmp(stop, "1")) {
            throw std::runtime_error("BITVLA_STOP_AFTER_VISION must be 0 or 1");
        }

        normalization_stats stats;
        const bool use_stats = !options.stats_path.empty();
        if (use_stats) {
            stats = load_stats(options.stats_path, options.stats_key, info.action_dim, info.proprio_dim);
        }

        const auto t_infer_begin = ggml_time_us();
        if (use_stats) {
            options.proprio = normalize_proprio(options.proprio, stats);
        }

        std::vector<float> proprio_embedding(info.llm_dim);
        if (mtmd_project_proprio(mtmd_ctx.get(), options.proprio.data(), proprio_embedding.data()) != 0) {
            return 1;
        }
        if (!check_finite("proprio embedding", proprio_embedding.data(), proprio_embedding.size())) {
            return 1;
        }

        log_elapsed("proprio", t_infer_begin);
        mtmd::bitmaps bitmaps;
        bitmaps.entries.reserve(params.image.size());
        for (const std::string & image_path : params.image) {
            bitmaps.entries.emplace_back(mtmd_helper_bitmap_init_from_file(mtmd_ctx.get(), image_path.c_str()));
            if (!bitmaps.entries.back().ptr) {
                return 1;
            }
        }
        auto bitmap_ptrs = bitmaps.c_ptr();
        const std::string prompt = make_prompt(params.prompt, bitmap_ptrs.size());
        mtmd_input_text text = {
            /*.text          =*/ prompt.c_str(),
            /*.add_special   =*/ true,
            /*.parse_special =*/ true,
        };
        mtmd::input_chunks chunks(mtmd_input_chunks_init());
        if (mtmd_tokenize(mtmd_ctx.get(), chunks.ptr.get(), &text, bitmap_ptrs.data(), bitmap_ptrs.size()) != 0) {
            return 1;
        }

        const int n_embd = info.llm_dim;
        const int n_action_tokens = info.action_chunk * info.action_dim;
        std::vector<float> input_embeddings;
        int n_image_tokens = 0;
        int n_proprio_tokens = 0;
        auto append_embedding = [&](const float * embedding) {
            input_embeddings.insert(input_embeddings.end(), embedding, embedding + n_embd);
        };

        std::vector<float> token_embedding(n_embd);
        for (size_t i = 0; i < chunks.size(); ++i) {
            const mtmd_input_chunk * chunk = chunks[i];
            const auto type = mtmd_input_chunk_get_type(chunk);
            if (type == MTMD_INPUT_CHUNK_TYPE_TEXT) {
                size_t n_tokens = 0;
                const llama_token * tokens = mtmd_input_chunk_get_tokens_text(chunk, &n_tokens);
                for (size_t j = 0; j < n_tokens; ++j) {
                    if (tokens[j] == proprio_token) {
                        append_embedding(proprio_embedding.data());
                        ++n_proprio_tokens;
                    } else {
                        if (llama_model_get_token_embedding(model, tokens[j], token_embedding.data()) != 0) {
                            LOG_ERR("failed to read embedding for token %d\n", tokens[j]);
                            return 1;
                        }
                        append_embedding(token_embedding.data());
                    }
                }
            } else if (type == MTMD_INPUT_CHUNK_TYPE_IMAGE) {
                const auto t_vision_begin = ggml_time_us();
                if (mtmd_encode_chunk(mtmd_ctx.get(), chunk) != 0) {
                    return 1;
                }
                log_elapsed("vision_encode_end", t_vision_begin);
                const int n_tokens = (int) mtmd_input_chunk_get_n_tokens(chunk);
                const float * image_embeddings = mtmd_get_output_embd(mtmd_ctx.get());
                if (!check_finite("image embeddings", image_embeddings, (size_t) n_tokens * n_embd)) {
                    return 1;
                }
                input_embeddings.insert(input_embeddings.end(), image_embeddings,
                    image_embeddings + (size_t) n_tokens * n_embd);
                n_image_tokens += n_tokens;
            } else {
                LOG_ERR("BitVLA only supports image input\n");
                return 1;
            }
        }

        if (n_image_tokens == 0 || n_proprio_tokens != 1) {
            LOG_ERR("expected image embeddings and exactly one proprio placeholder\n");
            return 1;
        }

        if (stop && std::strcmp(stop, "1") == 0) {
            LOG_INF("BITVLA_VISION_ONLY image_tokens=%d actions=0\n", n_image_tokens);
            log_elapsed("infer_vision_only", t_infer_begin);
            return 0;
        }

        const int action_start = (int) input_embeddings.size() / n_embd;
        input_embeddings.resize(input_embeddings.size() + (size_t) n_action_tokens * n_embd, 0.0f);
        if (llama_model_get_token_embedding(model, stop_token, token_embedding.data()) != 0) {
            LOG_ERR("failed to read the BitVLA stop-token embedding\n");
            return 1;
        }
        append_embedding(token_embedding.data());
        const int n_tokens = (int) input_embeddings.size() / n_embd;
        if (!check_finite("language-model input", input_embeddings.data(), input_embeddings.size())) {
            return 1;
        }
        bitvla_llm_dump_input(llm_dump, input_embeddings, n_embd);

        if (n_tokens > (int) llama_n_ctx(lctx) || n_tokens > (int) llama_n_batch(lctx) ||
                n_tokens > (int) llama_n_ubatch(lctx)) {
            LOG_ERR("BitVLA sequence has %d tokens, but context/batch/ubatch are %u/%u/%u\n",
                n_tokens, llama_n_ctx(lctx), llama_n_batch(lctx), llama_n_ubatch(lctx));
            return 1;
        }

        // PyTorch 参考实现（bitvla_for_action_prediction.py::_regression_or_discrete_prediction）
        // 用 labels[:, 1:] 构造 action mask，取到的 hidden_states 行是
        // [action_start-1, action_start+n_action_tokens-1)，比 action 占位符所在行
        // 整体左移一位（占位符本身是 action_start..action_start+55，embedding 也在这段被清零）。
        // 已用 PyTorch dump 的 result_norm 喂 action head 验证：只有这个切段能逐位复现
        // 参考的 normalized_actions。这里必须跟着取同样的行，否则 action head 输入错位。
        const int action_hidden_start = action_start - 1;
        llama_batch batch = llama_batch_init(n_tokens, n_embd, 1);
        batch.n_tokens = n_tokens;
        std::copy(input_embeddings.begin(), input_embeddings.end(), batch.embd);
        for (int i = 0; i < n_tokens; ++i) {
            batch.pos[i] = i;
            batch.n_seq_id[i] = 1;
            batch.seq_id[i][0] = 0;
            batch.logits[i] = i >= action_hidden_start && i < action_hidden_start + n_action_tokens;
        }

        llama_memory_clear(llama_get_memory(lctx), true);
        llama_set_embeddings(lctx, true);
        LOG_INF("BitVLA language attention=%s\n", mask.c_str());
        llama_set_causal_attn(lctx, mask == "causal");
        llm_dump.occurrences.clear();
        llm_dump.active = !llm_dump.dir.empty();
        const auto t_llm_begin = ggml_time_us();
        const int decode_result = llama_decode(lctx, batch);
        log_elapsed("llm_decode_end", t_llm_begin);
        llm_dump.active = false;
        llama_set_causal_attn(lctx, true);
        llama_batch_free(batch);
        if (decode_result != 0) {
            LOG_ERR("BitVLA language-model evaluation failed: %d\n", decode_result);
            return 1;
        }

        std::vector<float> hidden_states((size_t) n_action_tokens * n_embd);
        for (int i = 0; i < n_action_tokens; ++i) {
            const float * embedding = llama_get_embeddings_ith(lctx, action_hidden_start + i);
            if (!embedding) {
                LOG_ERR("missing hidden state for action token %d\n", i);
                return 1;
            }
            std::copy(embedding, embedding + n_embd, hidden_states.begin() + (size_t) i * n_embd);
        }
        if (!check_finite("action hidden states", hidden_states.data(), hidden_states.size())) {
            return 1;
        }
        bitvla_llm_dump_final(llm_dump, hidden_states, n_embd);

        std::vector<float> normalized_actions((size_t) info.action_chunk * info.action_dim);
        const auto t_action_begin = ggml_time_us();
        const int action_result = mtmd_predict_action(mtmd_ctx.get(), hidden_states.data(), normalized_actions.data());
        log_elapsed("action_head_end", t_action_begin);
        if (action_result != 0) {
            return 1;
        }
        if (!check_finite("normalized actions", normalized_actions.data(), normalized_actions.size())) {
            return 1;
        }
        log_elapsed("infer_compute_total", t_infer_begin);

        std::vector<float> actions;
        if (use_stats) {
            actions = unnormalize_actions(normalized_actions, stats, info.action_dim);
        }
        if (use_stats && !check_finite("actions", actions.data(), actions.size())) {
            return 1;
        }
        log_elapsed("infer_action_ready", t_infer_begin);

        json output;
        output["normalized_actions"] = action_matrix(normalized_actions, info.action_chunk, info.action_dim);
        if (use_stats) {
            output["actions"] = action_matrix(actions, info.action_chunk, info.action_dim);
        }
        output["prompt_tokens"] = n_tokens - n_image_tokens - n_action_tokens - 1;
        output["image_tokens"] = n_image_tokens;
        LOG_INF("BitVLA action prediction complete: %d prompt, %d image, %d action tokens\n",
            (int) output["prompt_tokens"], n_image_tokens, n_action_tokens);
        std::cout << std::setprecision(8) << output.dump(2) << '\n';
        std::cout.flush();
        log_elapsed("infer_total", t_infer_begin);
        return 0;
    } catch (const std::exception & error) {
        LOG_ERR("%s\n", error.what());
        return 1;
    }
}
