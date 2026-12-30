"""Run with the converter's Python environment, no checkpoint required."""
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import convert_hf_to_gguf as convert  # noqa: E402


class BitnetConversion(unittest.TestCase):
    def setUp(self):
        self.model = object.__new__(convert.Bitnet25Model)
        self.model.hparams = {"vocab_size": 128264, "hidden_size": 64, "num_attention_heads": 1}
        self.model.gguf_writer = Mock()
        self.x = torch.tensor([[-1., 0., 0.125, 1.]], dtype=torch.bfloat16)

    def projection(self):
        return self.model.tensor_force_quant("unused", "blk.0.attn_q.weight", 0, 2)

    @patch.dict(os.environ, {}, clear=True)
    def test_standalone(self):
        self.assertFalse(self.model.is_bitvla)
        self.assertFalse(self.projection())
        self.assertEqual(self.model.weight_quant(self.x).dtype, self.x.dtype)
        with patch.object(convert.TextModel, "set_gguf_parameters"):
            self.model.set_gguf_parameters()
        self.model.gguf_writer.add_string.assert_not_called()

    @patch.dict(os.environ, {"BITVLA_QUANT": "v2"}, clear=True)
    @patch.object(convert, "BITVLA_QUANT_VERSION", "v2")
    @patch.object(convert, "BITVLA_WEIGHT_CONTAINER", "")
    def test_explicit_v2(self):
        self.assertEqual(self.projection(), convert.gguf.GGMLQuantizationType.I1_S)
        y = self.model.weight_quant(self.x)
        self.assertEqual(y.dtype, torch.float32)
        self.assertTrue(torch.equal(y.sign(), torch.tensor([[-1., 1., 1., 1.]])))
        with patch.object(convert, "BITVLA_WEIGHT_CONTAINER", "I2_S"):
            self.assertEqual(self.projection(), convert.gguf.GGMLQuantizationType.I2_S)

    @patch.dict(os.environ, {}, clear=True)
    @patch.object(convert, "BITVLA_QUANT_VERSION", "v1")
    @patch.object(convert, "BITVLA_WEIGHT_CONTAINER", "")
    @patch.object(convert.TextModel, "set_gguf_parameters", lambda self: None)
    def test_multimodal(self):
        self.model.hparams.update(text_config={}, vision_config={}, stop_token_id=5)
        self.assertEqual(self.projection(), convert.gguf.GGMLQuantizationType.I2_S)
        self.model.set_gguf_parameters()
        writer = self.model.gguf_writer
        writer.add_uint32.assert_any_call("bitvla.stop_token_id", 5)
        writer.add_string.assert_any_call("bitvla.llm_attention", "causal")
        with patch.object(convert, "BITVLA_WEIGHT_CONTAINER", "I1_S"), self.assertRaises(ValueError):
            self.model.set_gguf_parameters()
        with patch.dict(os.environ, {"BITVLA_LLM_ATTENTION": "bad"}), self.assertRaises(ValueError):
            self.model.set_gguf_parameters()
        self.model.hparams["stop_token_id"] = -1
        with self.assertRaises(ValueError):
            self.model.set_gguf_parameters()


if __name__ == "__main__":
    unittest.main()
