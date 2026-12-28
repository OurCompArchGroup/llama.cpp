"""Check two native static PP256 consumers of the same installed BLAS."""

import argparse
import hashlib
import math
import os
from pathlib import Path
import re
import shlex
import struct
import subprocess


def digest(path):
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def expected_routes():
    routes = {}
    for layer in range(28):
        prefix = f"blk.{layer}."
        routes[prefix + "attn_q.weight"] = ("gemm_q8", 256, 2048, 1024)
        for name in ("attn_k", "attn_v"):
            routes[prefix + name + ".weight"] = ("gemm_q8_reuse", 256, 1024, 1024)
        routes[prefix + "attn_output.weight"] = ("gemm", 256, 1024, 2048)
        rows = 1 if layer == 27 else 256
        for name in ("ffn_gate", "ffn_up"):
            routes[prefix + name + ".weight"] = ("gemm" if rows == 1 else "project_shared", rows, 3072, 1024)
        routes[prefix + "ffn_down.weight"] = ("gemm" if rows == 1 else "project_down", rows, 1024, 3072)
    routes["output.weight"] = ("gemm", 1, 151936, 1024)
    return routes


def check_log(log, enabled):
    if log.count("PP256 GGUF PASS logits=151936 ") != 1 or not re.search(r"xsai\.weight_format\s+str\s+= q8_channel$", log, re.M):
        raise ValueError("expected one completed Qwen3 PP256 channel decode")
    pending = expected_routes() if enabled else {}
    for line in log.splitlines():
        if "XSAI projection " not in line:
            continue
        match = re.fullmatch(r"XSAI projection route=(\w+) weight=(\S+) m=(\d+) n=(\d+) k=(\d+)", line)
        if not match:
            raise ValueError(f"malformed dispatch: {line}")
        route, name, rows, columns, depth = match.groups()
        if pending.pop(name, None) != (route, int(rows), int(columns), int(depth)):
            raise ValueError(f"unexpected or duplicate dispatch: {line}")
    if pending:
        raise ValueError(f"missing {len(pending)} dispatches, first: {next(iter(pending))}")


def check_logits(reference, candidate):
    if len(reference) != 151936 * 4 or reference != candidate:
        raise ValueError("incomplete or different last-token logits")
    values = struct.unpack("=151936f", reference)
    if not all(map(math.isfinite, values)) or min(values) == max(values):
        raise ValueError("invalid last-token logits")


def check_build(build, mode, archive):
    cache = (build / "CMakeCache.txt").read_text().splitlines()
    required = [
        "BUILD_SHARED_LIBS:BOOL=OFF", "GGML_XSAI:BOOL=ON", "GGML_XSAI_FUSED_Q8:BOOL=ON",
        f"GGML_XSAI_PROJECTIONS:BOOL={mode}", "GGML_OPENMP:BOOL=OFF", "GGML_NATIVE:BOOL=OFF",
        "CMAKE_BUILD_TYPE:STRING=Release",
    ]
    for entry in required:
        if entry not in cache:
            raise ValueError(f"{build}: expected {entry}")
    package = archive.parent / "cmake/xsai-blas"
    if not any(f"xsai-blas_DIR:{kind}={package}" in cache for kind in ("PATH", "UNINITIALIZED")):
        raise ValueError(f"{build}: expected package {package}")
    link = (build / "tests/CMakeFiles/test-xsai-gguf.dir/link.txt").read_text()
    providers = [arg for arg in shlex.split(link) if "xsai-blas" in Path(arg).name]
    if providers != [str(archive)]:
        raise ValueError(f"{build}: unexpected BLAS link: {providers}")
    executable = build / "bin/test-xsai-gguf"
    if executable.stat().st_mtime_ns < archive.stat().st_mtime_ns:
        raise ValueError(f"{build}: relink after installing BLAS")
    settings = {}
    for line in cache:
        if re.match(r"^(CMAKE_HOME_DIRECTORY|CMAKE_CXX_COMPILER|CMAKE_C_COMPILER):", line):
            name, value = line.split("=", 1)
            settings[name.split(":", 1)[0]] = value
    if len(settings) != 3 or not all(settings.values()):
        raise ValueError(f"{build}: missing source or compiler")
    return executable, settings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "prefix", "off", "on", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    archive = args.prefix.resolve() / "lib/xsai-blas-host.a"
    reference, original = check_build(args.off, "OFF", archive)
    candidate, updated = check_build(args.on, "ON", archive)
    if reference.samefile(candidate) or original != updated:
        raise ValueError("use separate builds of the same source with matching compilers")
    binaries = {"OFF": reference, "ON": candidate}
    inputs = [args.model, archive, *binaries.values()]
    hashes = [digest(path) for path in inputs]
    args.output.mkdir()
    with (args.output / "inputs.sha256").open("w") as stream:
        for path, checksum in zip(inputs, hashes):
            print(checksum, path.resolve(), sep="  ", file=stream)
    logits = []
    for mode, binary in binaries.items():
        log = args.output / f"{mode}.log"
        output = args.output / f"{mode}.f32"
        with log.open("wb") as stream:
            subprocess.run([binary, args.model, "--logits", output], check=True, timeout=600,
                           env=dict(os.environ, GGML_XSAI_TRACE_PROJECTIONS="1"),
                           stdout=stream, stderr=subprocess.STDOUT)
        check_log(log.read_text(), mode == "ON")
        logits.append(output.read_bytes())
    if hashes != [digest(path) for path in inputs]:
        raise ValueError("input changed during comparison")
    check_logits(*logits)
    print(f"PP256 host PASS projections=197 logits=151936 sha256={hashlib.sha256(logits[0]).hexdigest()}")


if __name__ == "__main__":
    main()
