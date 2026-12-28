"""Run PP256 and malformed GGUF controls against a private temporary copy."""
import mmap
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gguf-py"))
import gguf


def check(executable, source):
    reader = gguf.GGUFReader(source)
    mode = reader.get_field("xsai.weight_format").contents()
    scale = next(tensor for tensor in reader.tensors if tensor.name == "blk.0.attn_q.weight_scale")
    if scale.tensor_type != gguf.GGMLQuantizationType.F32 or scale.data.size != (2048 if mode == "q8_channel" else 1):
        raise ValueError("invalid Qwen3-0.6B scale fixture")
    subprocess.run([executable, source], check=True)
    with tempfile.TemporaryDirectory() as directory:
        target = Path(directory) / "invalid.gguf"
        shutil.copyfile(source, target)
        with target.open("r+b") as stream, mmap.mmap(stream.fileno(), 0) as data:
            def reject(offset, replacement, reason):
                if offset < 0:
                    raise ValueError("fixture field not found")
                end = offset + len(replacement)
                saved = data[offset:end]
                data[offset:end] = replacement
                result = subprocess.run([executable, target, "--reject"], capture_output=True, text=True)
                data[offset:end] = saved
                if result.returncode or reason not in result.stderr:
                    raise RuntimeError(f"failed negative control: {reason}\n{result.stderr[-1000:]}")
                print(f"rejected: {reason}")

            version = reader.get_field("xsai.version")
            reject(version.offset + sum(part.nbytes for part in version.parts[:-1]), struct.pack("<I", 2),
                   "invalid or unsupported XSAI GGUF metadata")
            field = reader.get_field("xsai.weight_format")
            reject(data.find(mode.encode(), field.offset), b"!", "unknown XSAI weight format")
            reject(scale.field.offset + 8, b"!", "invalid XSAI projection or scale")
            length_offset = scale.field.offset + sum(part.nbytes for part in scale.field.parts[:3])
            wrong_length = 2 if scale.data.size == 1 else scale.data.size - 1
            reject(length_offset, struct.pack("<Q", wrong_length), "has wrong shape")
            reject(length_offset + 8, struct.pack("<I", gguf.GGMLQuantizationType.I32),
                   "invalid XSAI projection or scale")
            for invalid in (-1.0, 0.0, float("nan"), float("inf")):
                reject(scale.data_offset, struct.pack("<f", invalid), "invalid XSAI scale in")


if __name__ == "__main__":
    check(*map(Path, sys.argv[1:]))
