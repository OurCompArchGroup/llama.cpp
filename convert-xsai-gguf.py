"""Requantize Qwen3 dense projections into explicit XSAI I8 and F32 tensors."""
import argparse
from pathlib import Path
import re
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "gguf-py"))
import gguf


PROJECTION = re.compile(r"blk\.\d+\.(?:attn_(?:q|k|v|output)|ffn_(?:gate|up|down))\.weight")


def convert(source, destination, mode):
    if destination.exists():
        raise FileExistsError(destination)
    reader = gguf.GGUFReader(source)
    arch = reader.get_field(gguf.Keys.General.ARCHITECTURE).contents()
    if arch != "qwen3" or reader.get_field("xsai.weight_format") or reader.get_field("split.count"):
        raise ValueError("expected a single unconverted Qwen3 GGUF")
    writer = gguf.GGUFWriter(destination, arch, use_temp_file=True)
    for key, field in reader.fields.items():
        if key.startswith("GGUF.") or key in (gguf.Keys.General.ARCHITECTURE, gguf.Keys.General.FILE_TYPE):
            continue
        kind = field.types[0]
        subtype = field.types[-1] if kind == gguf.GGUFValueType.ARRAY else None
        writer.add_key_value(key, field.contents(), kind, sub_type=subtype)
    writer.add_string("xsai.weight_format", f"q8_{mode}")
    writer.add_uint32("xsai.version", 1)
    tensors = {tensor.name: tensor for tensor in reader.tensors}
    if "output.weight" not in tensors:
        tensors["output.weight"] = tensors["token_embd.weight"]
    converted = 0
    for name, tensor in tensors.items():
        if not PROJECTION.fullmatch(name) and name != "output.weight":
            writer.add_tensor(name, tensor.data, raw_dtype=tensor.tensor_type)
            continue
        if len(tensor.shape) != 2 or tensor.tensor_type not in (
                gguf.GGMLQuantizationType.Q8_0, gguf.GGMLQuantizationType.F16, gguf.GGMLQuantizationType.F32):
            raise ValueError(f"unsupported source projection {name}")
        values = gguf.dequantize(tensor.data, tensor.tensor_type).astype(np.float32, copy=False)
        if not np.isfinite(values).all():
            raise ValueError(f"nonfinite weights: {name}")
        peak = np.max(np.abs(values), axis=1 if mode == "channel" else None, keepdims=True)
        scale = np.where(peak > 0, peak / 127, 1).astype(np.float32)
        if not np.all(scale > 0):
            raise ValueError(f"unrepresentable scale: {name}")
        codes = np.rint(values / scale).clip(-127, 127).astype(np.int8)
        writer.add_tensor(name, codes)
        writer.add_tensor(name + "_scale", scale.ravel())
        converted += 1
    if converted != 7 * reader.get_field("qwen3.block_count").contents() + 1:
        raise ValueError("incomplete projection set")
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    print(f"{destination}: {converted} q8_{mode} projections")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--format", choices=("channel", "tensor"), required=True)
    args = parser.parse_args()
    convert(args.source, args.destination, args.format)
