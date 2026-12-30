import tempfile
import unittest
from pathlib import Path

import numpy as np
from gguf.quants import QuantError

from gguf import MODEL_ARCH, get_tensor_name_map
from gguf import GGMLQuantizationType as Type, GGUFReader, GGUFWriter, quantize


class PackedTensorTest(unittest.TestCase):
    def test_bitnet25_mapping(self):
        names = get_tensor_name_map(MODEL_ARCH.BITNET_25, 30)
        for prefix, name in (('self_attn', 'attn_sub_norm'), ('mlp', 'ffn_sub_norm')):
            key = f'model.layers.29.{prefix}.{name}.weight'
            self.assertEqual(names.get_name(key, try_suffixes=('.weight',)), f'blk.29.{name}.weight')

    def test_reject_raw_weights(self):
        for dtype in (Type.I1_S, Type.I2_S):
            for value in (0.1, np.nan, np.inf):
                with self.assertRaises(QuantError):
                    quantize(np.array([[1., value, 0., 0.]], dtype=np.float32), dtype)

    def test_round_trip(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'packed.gguf'
            writer = GGUFWriter(path, 'bitnet-25')
            expected = {}
            for dtype, block, size in ((Type.I2_S, 128, 32), (Type.I1_S, 512, 64)):
                for k in (1, 127, 128, 129, 511, 512, 513):
                    name = f'{dtype.name}.{k}'
                    values = (np.arange(k * 3) % 3 - 1).reshape(3, k).astype(np.float32) * 0.5
                    data = quantize(values, dtype)
                    stride = ((k + block - 1) // block) * size
                    self.assertEqual(data.size, 3 * stride + 32)
                    np.testing.assert_equal(data[-32:].view(np.float32), np.full(8, 0.5))
                    rows = data[:-32].reshape(3, stride)
                    for x in range(k):
                        if dtype == Type.I2_S:
                            code = (rows[:, x // 128 * 32 + x % 32] >> (6 - 2 * (x // 32 % 4))) & 3
                            np.testing.assert_equal(code, values[:, x] * 2 + 1)
                        else:
                            np.testing.assert_equal(rows[:, x // 8] >> (x % 8) & 1, values[:, x] >= 0)
                    with self.assertRaises(ValueError):
                        writer.add_tensor('bad', data[:-1], raw_shape=values.shape, raw_dtype=dtype)
                    writer.add_tensor(name, data, raw_shape=values.shape, raw_dtype=dtype)
                    expected[name] = (dtype, k, data)
            writer.write_header_to_file()
            writer.write_kv_data_to_file()
            writer.write_tensors_to_file()
            writer.close()
            reader = GGUFReader(path)
            self.assertEqual(len(reader.tensors), len(expected))
            for t in reader.tensors:
                dtype, k, data = expected[t.name]
                self.assertEqual(tuple(t.shape), (k, 3))
                self.assertEqual(t.tensor_type, dtype)
                np.testing.assert_equal(t.data, data)
