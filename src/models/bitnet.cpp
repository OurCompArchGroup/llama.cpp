#include "../bitvla-kv.h"
#include "models.h"

#include "../llama-impl.h"
#include "ggml-backend.h"

#include <cfloat>
#include <cstdlib>
#include <cstring>

llm_build_bitnet::llm_build_bitnet(const llama_model & model, const llm_graph_params & params) : llm_graph_context(params) {
    const int64_t n_embd_head = hparams.n_embd_head_v;
    const bool is_bitnet_25 = model.arch == LLM_ARCH_BITNET_25;

    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k);
    if (is_bitnet_25) {
        GGML_ASSERT(n_embd_head == hparams.n_rot);
    }

    ggml_tensor * cur;
    ggml_tensor * inpL;

    inpL = build_inp_embd(model.tok_embd);

    // inp_pos - contains the positions
    ggml_tensor * inp_pos = build_inp_pos();

    auto * inp_attn = build_attn_inp_kv();

    ggml_tensor * inp_out_ids = build_inp_out_ids();

    // In the single-layer BitVLA benchmark, use the full token batch for the
    // FFN as an intermediate layer would. Gather the requested output rows
    // after the block so the action head still sees the same rows.
    const char * full_ffn = std::getenv("BITVLA_SINGLE_LAYER_FULL_FFN");
    const bool gather_after_ffn = is_bitnet_25 && cparams.embeddings && n_layer == 1 &&
        full_ffn != nullptr && std::strcmp(full_ffn, "1") == 0;

    for (int il = 0; il < n_layer; ++il) {
        ggml_tensor * inpSA = inpL;

        cur = build_norm(inpL,
                model.layers[il].attn_norm, NULL,
                LLM_NORM_RMS, il);
        cb(cur, "attn_norm", il);

        // self-attention
        {
            ggml_tensor * rope_factors = is_bitnet_25 ? model.get_rope_factors(cparams, il) : nullptr;

            // compute Q and K and RoPE them
            ggml_tensor * Qcur = build_lora_mm(model.layers[il].wq, cur);
            if (is_bitnet_25 && hparams.bitvla_v2) {
                ggml_mul_mat_set_act_bits(Qcur, 4);
            }
            if (!is_bitnet_25 && model.layers[il].wq_scale) {
                Qcur = ggml_mul(ctx0, Qcur, model.layers[il].wq_scale);
            }
            cb(Qcur, "Qcur", il);
            if (model.layers[il].bq) {
                Qcur = ggml_add(ctx0, Qcur, model.layers[il].bq);
                cb(Qcur, "Qcur", il);
            }

            // B1.K
            ggml_tensor * Kcur = build_lora_mm(model.layers[il].wk, cur);
            if (is_bitnet_25 && hparams.bitvla_v2) {
                ggml_mul_mat_set_act_bits(Kcur, 4);
            }
            if (!is_bitnet_25 && model.layers[il].wk_scale) {
                Kcur = ggml_mul(ctx0, Kcur, model.layers[il].wk_scale);
            }
            cb(Kcur, "Kcur", il);
            if (model.layers[il].bk) {
                Kcur = ggml_add(ctx0, Kcur, model.layers[il].bk);
                cb(Kcur, "Kcur", il);
            }

            // B1.V
            ggml_tensor * Vcur = build_lora_mm(model.layers[il].wv, cur);
            if (is_bitnet_25 && hparams.bitvla_v2) {
                ggml_mul_mat_set_act_bits(Vcur, 4);
            }
            if (!is_bitnet_25 && model.layers[il].wv_scale) {
                Vcur = ggml_mul(ctx0, Vcur, model.layers[il].wv_scale);
            }
            cb(Vcur, "Vcur", il);
            if (model.layers[il].bv) {
                Vcur = ggml_add(ctx0, Vcur, model.layers[il].bv);
                cb(Vcur, "Vcur", il);
            }

            Qcur = ggml_reshape_3d(ctx0, Qcur, n_embd_head, n_head,    n_tokens);
            Kcur = ggml_reshape_3d(ctx0, Kcur, n_embd_head, n_head_kv, n_tokens);
            Vcur = ggml_reshape_3d(ctx0, Vcur, n_embd_head, n_head_kv, n_tokens);

            Qcur = ggml_rope_ext(
                    ctx0, Qcur, inp_pos, rope_factors,
                    n_rot, rope_type, n_ctx_orig, freq_base, freq_scale,
                    ext_factor, attn_factor, beta_fast, beta_slow
                    );

            Kcur = ggml_rope_ext(
                    ctx0, Kcur, inp_pos, rope_factors,
                    n_rot, rope_type, n_ctx_orig, freq_base, freq_scale,
                    ext_factor, attn_factor, beta_fast, beta_slow
                    );

            if (is_bitnet_25 && hparams.bitvla_v2) {
                // K is post-RoPE and still has only the KV heads. Sequence
                // mode stores raw V and quantizes after reading the cache.
                ggml_tensor * scale;
                cb(Kcur, "Kraw", il);
                if (!inp_attn->raw_kv) {
                    Kcur = bitvla_kv_sign_quant(ctx0, Kcur, scale);
                    cb(scale, "Kscale", il);
                }
                if (!hparams.bitvla_v_sequence) {
                    Vcur = bitvla_kv_sign_quant(ctx0, Vcur, scale);
                    cb(scale, "Vscale", il);
                }
            }

            cb(Qcur, "Qcur", il);
            cb(Kcur, "Kcur", il);
            cb(Vcur, "Vcur", il);

            cur = build_attn(inp_attn,
                    NULL, NULL,
                    Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, 1.0f/sqrtf(float(n_embd_head)), il);
            if (is_bitnet_25) {
                // raw attention output before attn_sub_norm / wo (BitVLA layer dump)
                cb(cur, "attn_out", il);
            }

            cur = build_norm(cur,
                    model.layers[il].attn_sub_norm, NULL,
                    LLM_NORM_RMS, il);
            cb(cur, "attn_sub_norm", il);

            cur = build_lora_mm(model.layers[il].wo, cur);
            if (model.layers[il].wo_scale) {
                cur = ggml_mul(ctx0, cur, model.layers[il].wo_scale);
            }
            if (model.layers[il].bo) {
                cur = ggml_add(ctx0, cur, model.layers[il].bo);
            }
            cb(cur, is_bitnet_25 ? "attn_o_out" : "attn_out", il);
        }

        if (il == n_layer - 1 && inp_out_ids && !gather_after_ffn) {
            cur   = ggml_get_rows(ctx0,   cur, inp_out_ids);
            inpSA = ggml_get_rows(ctx0, inpSA, inp_out_ids);
        }

        ggml_tensor * ffn_inp = ggml_add(ctx0, cur, inpSA);
        cb(ffn_inp, "ffn_inp", il);

        // feed-forward forward
        cur = build_norm(ffn_inp,
                model.layers[il].ffn_norm, NULL,
                LLM_NORM_RMS, il);
        cb(cur, "ffn_norm", il);

        if (is_bitnet_25 && hparams.bitvla_v2) {
            // v2：ffn up/gate 走 A4 absmean 激活。build_ffn 没有逐 mul_mat 的激活策略
            // 挂点，故在此复刻 SwiGLU / relu^2 流程，只在 up/gate 的 mul_mat 上打标。
            ggml_tensor * up = build_lora_mm(model.layers[il].ffn_up, cur);
            ggml_mul_mat_set_act_bits(up, 4);
            cb(up, "ffn_up", il);
            if (model.layers[il].ffn_up_scale) {
                up = ggml_mul(ctx0, up, model.layers[il].ffn_up_scale);
                cb(up, "ffn_up_s", il);
            }

            ggml_tensor * gate = build_lora_mm(model.layers[il].ffn_gate, cur);
            ggml_mul_mat_set_act_bits(gate, 4);
            cb(gate, "ffn_gate", il);
            if (model.layers[il].ffn_gate_scale) {
                gate = ggml_mul(ctx0, gate, model.layers[il].ffn_gate_scale);
                cb(gate, "ffn_gate_s", il);
            }

            gate = ggml_relu(ctx0, gate);
            cb(gate, "ffn_relu", il);
            gate = ggml_sqr(ctx0, gate);
            cb(gate, "ffn_sqr(relu)", il);
            cur = ggml_mul(ctx0, gate, up);
            cb(cur, "ffn_gate_par", il);
        } else {
            cur = build_ffn(cur,
                    model.layers[il].ffn_up,   NULL, model.layers[il].ffn_up_scale,
                    model.layers[il].ffn_gate, NULL, model.layers[il].ffn_gate_scale,
                    NULL,                      NULL, NULL,
                    NULL,
                    is_bitnet_25 ? LLM_FFN_RELU_SQR : LLM_FFN_SILU, LLM_FFN_PAR, il);
        }
        cb(cur, is_bitnet_25 ? "ffn_out" : "ffn_sub_out", il);

        cur = build_norm(cur,
                model.layers[il].ffn_sub_norm, NULL,
                LLM_NORM_RMS, il);
        cb(cur, "ffn_sub_norm", il);

        cur = build_lora_mm(model.layers[il].ffn_down, cur);
        if (model.layers[il].ffn_down_scale) {
            cur = ggml_mul(ctx0, cur, model.layers[il].ffn_down_scale);
        }
        cb(cur, "ffn_down", il);

        cur = ggml_add(ctx0, cur, ffn_inp);
        cb(cur, "l_out", il);

        // input for next layer
        inpL = cur;
    }

    cur = inpL;
    if (gather_after_ffn && inp_out_ids) {
        cur = ggml_get_rows(ctx0, cur, inp_out_ids);
    }

    cur = build_norm(cur,
            model.output_norm, NULL,
            LLM_NORM_RMS, -1);

    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    if (is_bitnet_25 && cparams.embeddings) {
        ggml_build_forward_expand(gf, cur);
        return;
    }

    // lm_head
    const auto * mode = std::getenv("BITVLA_LM_HEAD");
    ggml_custom_op_t lm_head = nullptr;
    const auto * weight = model.tok_embd;
    if (is_bitnet_25 && mode && std::strcmp(mode, "ame") == 0 && model.n_gpu_layers() &&
            loras->empty() && weight->type == GGML_TYPE_BF16 && weight->ne[0] == 2560 &&
            weight->buffer && ggml_backend_buffer_is_host(weight->buffer) && cur->ne[1] <= 8192) {
        if (auto reg = ggml_backend_reg_by_name("XSAI")) {
            lm_head = reinterpret_cast<ggml_custom_op_t>(
                ggml_backend_reg_get_proc_address(reg, "ggml_backend_xsai_lm_head_ame"));
        }
    }
    if (lm_head) {
        ggml_tensor * inputs[] = {model.tok_embd, cur};
        cur = ggml_custom_4d(ctx0, GGML_TYPE_F32, weight->ne[1], cur->ne[1], 1, 1, inputs, 2, lm_head, 1, nullptr);
    } else {
        cur = build_lora_mm(model.tok_embd, cur);
    }

    cb(cur, "result_output", -1);
    res->t_logits = cur;

    ggml_build_forward_expand(gf, cur);
}
