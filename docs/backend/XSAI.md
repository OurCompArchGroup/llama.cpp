# XSAI

`ggml-xsai` registers an accelerator named `XSAI`. The llama model loader
uses GGML's accelerator buffer selection, including with `-ngl 0`. GGML
partitions the graph between the accelerator and the ordinary CPU backend.
The latter retains its RISC-V vector kernels, without an AME adapter,
accelerator allocator or dependency on xsai-blas.

## Build

Use a C++20 xsai-blas installation built for the same target as llama.cpp.
For a native reference build, set `BLAS` to the xsai-blas source directory:

```sh
cmake -S "$BLAS" -B build/blas -DCMAKE_BUILD_TYPE=Release \
    -DXSAI_BLAS_BUILD_TESTS=OFF -DCMAKE_POSITION_INDEPENDENT_CODE=ON \
    -DCMAKE_INSTALL_PREFIX="$PWD/build/provider"
cmake --build build/blas -j
cmake --install build/blas
cmake -S . -B build/xsai -DGGML_XSAI=ON \
    -Dxsai-blas_DIR="$PWD/build/provider/lib/cmake/xsai-blas" \
    -DBUILD_SHARED_LIBS=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build build/xsai -j --target test-xsai test-xsai-gguf test-backend-ops llama-bench
ctest --test-dir build/xsai -R '^test-xsai$' --output-on-failure
build/xsai/bin/test-backend-ops test -b XSAI -o MUL_MAT \
    -p 'type_a=q8_0,type_b=f32,m=64,n=64,k=64,'
```

For RISC-V Linux, use separate build and install directories. Configure
xsai-blas with its `linux-xsai` or `linux-gcc` preset and llama.cpp with
`cmake/riscv64-toolchain.cmake`. Point `xsai-blas_DIR` at the **target**
installation. Only xsai-blas compiles matrix instructions. A default build
with `GGML_XSAI=OFF` does not search for xsai-blas.

## Supported operations

| GGML operation | XSAI path |
| --- | --- |
| `MUL_MAT` | Contiguous 2-D BF16, Q8_0, standard GGML MXFP4 or explicitly bound scaled I8 weights, FP32 activations and output. |
| `FLASH_ATTN_EXT` | FP32 queries and output, FP16 keys and values, matching batch counts, grouped-query heads, optional FP16 mask and FP32 sinks. The innermost dimension must be dense. |
| `ADD`, `MUL`, `DIV` | Contiguous FP32 operands of identical shape. `MUL` also accepts a vector of length `ne[0]` as the second operand. |
| `ROPE` | Full-width NEOX, one batch, I32 positions, no frequency factors or extrapolation. |
| `SET_ROWS` | Contiguous FP32 rows into a 2-D FP16 KV cache with I64 indices. |
| `GLU` | Split SwiGLU with separate, same-shape contiguous FP32 gate and up tensors. |
| `SiLU`, `RMS_NORM`, `SOFT_MAX` | Contiguous FP32 tensors. Standalone softmax requires a nonnegative scale and no mask, bias or sinks. |

GGML schedules other cases, including batched matrix multiplication and
masked standalone softmax, on another compatible backend such as CPU.
An XSAI assignment does not guarantee an AME instruction: xsai-blas selects
the kernel for the target, dimensions and data types. Check the graph split
count in verbose model logs when evaluating transfer costs.

## BitVLA action inference

Build against xsai-blas with the packed GEMM and binary attention APIs
(OurCompArchGroup/xsai-blas#15). Enable `XSAI_BLAS_ENABLE_BITMTE=ON`
when cross-compiling that library for a BitMTE target. Use
`GGML_XSAI=ON` and `LLAMA_BUILD_TOOLS=ON` here, then build
`llama-bitvla-cli` and, with tests enabled, `test-xsai`.

Convert the local BF16 OpenVLA checkpoint twice per recipe, once for
the text model and once with `--mmproj`. Keep the two files together.

```bash
export PYTHONPATH="$PWD/gguf-py${PYTHONPATH:+:$PYTHONPATH}"
export BITVLA_QUANT=v2
python3 convert_hf_to_gguf.py "$MODEL" --outtype bf16 --outfile "$BITVLA_QUANT-text.gguf"
python3 convert_hf_to_gguf.py "$MODEL" --outtype bf16 --mmproj --outfile "$BITVLA_QUANT-vision.gguf"
```

Use `v1` for I2_S ternary projections with A8 or `v2` for I1_S binary
projections with A4/A8. New v2 files select the sequence axis for V.
Earlier files without axis metadata load with `head_dim` unless overridden
by `BITVLA_V_QUANT_AXIS=sequence`. Start a new cache after changing this.

Set `MTMD_BACKEND_DEVICE=XSAI` to select the vision backend. With
`--flash-attn on`, `BITVLA_FA_MODE=auto` selects BF16 for v1 and A8 × W1
for v2. Use `BITVLA_FA_MODE=bf16` for a v2 arithmetic control. The optional
`BITVLA_KV_PACK=direct` applies to v2 binary attention with sequence-axis V.
On a host build these native attention modes fall back to CPU. Verify
`XSAI_BIT` and `XSAI_FA` records with `GGML_XSAI_BIT_TRACE=1` on the target.
Run `test-xsai` with `GGML_XSAI_REQUIRE_BITMTE=1` to require native support.

### Compatibility and controls

Use the installed packed API version 2. Rebuild static consumers with the
same headers and library. The XSAI fork uses little-endian GGUF tensor IDs
36 (I2_S) and 40 (I1_S), distinct from file types 40 and 41 respectively.
External tools may interpret these IDs differently. Round each row up to
32 bytes per 128 ternary weights or 64 bytes per 512 binary weights. Append
one 32-byte suffix with eight copies of the FP32 scale to the entire tensor,
including all planes. The encoders expect already fake-quantized values
with a single finite magnitude. Binary zero maps to the positive sign.
Partial row views or a reshape that changes K return null.

Vision A8 projections use the FP32 reciprocal of the clamped row maximum
times 127, matching eager ActQuant. Both the packed product and floating
control round once to nearest even. Language projections and binary
attention retain direct division. A4 uses absmean as before.

Ordinary standalone BitNet conversion keeps its original projection policy.
Set `BITVLA_QUANT` for a standalone BitVLA checkpoint or a legacy text file
without recipe metadata. The action CLI reads `bitvla.llm_attention`,
`bitvla.proprio_token_id` and `bitvla.stop_token_id`. Older exports retain
the axis-presence heuristic for the mask and IDs 128011 and 128001.
`BITVLA_LLM_ATTENTION=causal|bidirectional` overrides the stored mask.

Sequence-axis V requires one sequence per token and one history per
unified batch. Remove a tail to roll back. Position shift and division
are unavailable for v2. BitVLA states carry a format tag. Start a fresh
cache for old snapshots or a change of recipe, V axis, FA or KV route.
Disabling KQV offload also disables native direct packing.

The named 256 by 1152 patch projection with padded K=608 defaults to
192-element K splits on RISC-V. `BITVLA_PATCH_ACCUM=unsplit` is a
numerical control. BF16 FA for v2 is experimental and missed the fixed
LLM validation loss limit. Keep the default binary mode for v2.
`BITVLA_LM_HEAD=ame` requests tiled BF16 logits when eligible. The CPU
path remains the default and handles allocation or execution failures.

For diagnostics, `BITVLA_VIT_MAX_LAYER` accepts a positive integer up to
the model depth. `BITVLA_STOP_AFTER_VISION=1` prints `BITVLA_VISION_ONLY`
and produces no actions. The default is 0. `BITVLA_DUMP_VIT=1` with
`BITVLA_DUMP_DIR` records contiguous FP32 vision tensors only for BitVLA.
`GGML_SCHED_TRACE=1` synchronizes graph splits and changes timings.
Unset it or use 0 for normal runs.

Build `test-packed-weights` for CPU checks. For cache tests build
`test-bitvla-state` and run it with a v2 sequence-axis text GGUF and
`BITVLA_KV_PACK=direct`. On RISC-V use `GGML_XSAI_REQUIRE_BITMTE=1`
with `test-xsai` to enforce native FA coverage. Set `BITVLA_TEST_LM_HEAD`
to `pool-pressure`, `pool-exhausted` or `row-tail` for focused tests.
The pool tests need an otherwise idle allocator and an explicit
`XSAI_ALLOC_MODE=anon` or `clab`.

### Small-M BF16 projections

On RISC-V, set `BITVLA_SMALL_M_BF16=ame` to request single-threaded AME for
Proprio FC2 (`M=1`), Action FC1 and the two Action residual projections
(`M=8`). The backend matches the weight names and requires `N % 128 == 0`
and `K % 32 == 0`. Proprio FC1 and Action FC2 keep their existing dispatch.
Unset the variable to restore the default. Host builds ignore this setting.

The mixed GEMM keeps FP32 input and output and uses the existing BF16
weights. OpenLLC requires a full 128-column tile, so the backend requests
`{128, 128, 32}` with the actual number of active rows. The workspace uses
`65536 + 256 * K` bytes. An unsupported plan or insufficient pool memory
selects Scalar before dispatch. Execution errors propagate to the caller.

Use `GGML_XSAI_BIT_TRACE=1` to inspect `XSAI_BF16 path=ame`, `tile=128`
and any fallback reason. For a focused regression, run `test-xsai` with
`BITVLA_TEST_SMALL_M=1` and tracing enabled, once with the AME switch set
and once with it unset. The test uses `N=128` and `K=64`.

## Scaled I8 weights

Use `ggml-xsai.h` for explicit weights, not a type cast of Q8_0. In GGML
dimension order the codes are I8 `[K,N]`, with K contiguous. The scales
are FP32 `[N]` for `GGML_XSAI_Q8_CHANNEL` or `[1]` for
`GGML_XSAI_Q8_TENSOR`. Allocate the weights, codes and scales in disjoint
XSAI storage. For a contiguous FP32 `[K,N]` source and FP32 `[K,M]` input:

```cpp
auto * product = ggml_mul_mat(ctx, codes, input);
if (!ggml_backend_xsai_quantize_q8(source, codes, scales, format) ||
    !ggml_backend_xsai_bind_q8(product, codes, scales, format)) {
    return false;
}
ggml_build_forward_expand(graph, product);
```

Skip quantization if the codes and scales were loaded directly. Bind
before building the graph so the scheduler sees both operands. Keep them
alive throughout execution. Leave the product unallocated for the scheduler
or allocate it on XSAI. Binding rejects CPU destinations, overlapping storage
and invalid scale ranges without modifying the product. A
generic CPU `MUL_MAT` cannot interpret this extension. Dynamic backends
export both functions through `ggml_backend_reg_get_proc_address`.

Channel weights use per-token activation scales. Tensor weights use one
activation scale across the entire input, integer GEMM and a separate
FP32 scaling pass. For one token the same scale can be broadcast to the
channel kernel. Neither format uses the per-32-element scales of Q8_0.
Providers advertising `XSAI_HAS_Q8_TENSOR_GEMM` handle the multi-token
scaled tensor product directly. Otherwise the adapter quantizes the whole
input and calls the integer GEMM. Do not substitute per-panel scales.

## Internal Qwen3 GGUF format

This fork supports single-file dense Qwen3 models with explicit I8
projections and FP32 scales. No new GGUF tensor type is required.
The converter requires NumPy and the dependencies of the local `gguf-py`.
Run from the llama.cpp root. Use fresh output paths.

```sh
for fmt in channel tensor; do
    python3 convert-xsai-gguf.py Qwen3-0.6B-q8_0.gguf "qwen3-$fmt.gguf" --format "$fmt" || exit 1
    python3 tests/test-xsai-gguf.py build/xsai/bin/test-xsai-gguf "qwen3-$fmt.gguf" || exit 1
done
```

The converter reads Q8_0, F16 or F32 projection values and requantizes
them. It keeps the input embedding and emits a separate `output.weight`
when the original model tied the two. Every block has seven projection
matrices; each matrix and the output head have a companion tensor named
`<name>_scale`. The metadata is `xsai.version` (UINT32, 1) and
`xsai.weight_format` (`q8_channel` or `q8_tensor`). Scales must be finite
and positive. Model loading requires an available XSAI device, actual
weight data and allocated storage; synthetic and no-allocation modes
are not supported. Unmodified Q8_0 models keep their existing path.

The test runs PP256 on token IDs 100–355 with CPU KV, checks finite,
nonconstant last-token logits, and tests nine malformed copies per format.
It needs disk space for one temporary model. To check two builds with
different fusion settings on the same host and provider, compare all logits:

```sh
build/plain/bin/test-xsai-gguf qwen3-tensor.gguf --logits plain.f32
build/fused/bin/test-xsai-gguf qwen3-tensor.gguf --logits fused.f32
cmp plain.f32 fused.f32
```

This compares implementations on the same input. It does not measure
quantization quality or predict throughput on a RISC-V device.

## PP256 projection integration check

`GGML_XSAI_PROJECTIONS` defaults to OFF and requires `GGML_XSAI_FUSED_Q8`
and an installed xsai-blas with `xsai/projections.hpp`. For per-channel
weights, consecutive projections with one input can use `project_shared`.
Separated projections can reuse codes through `gemm_q8` without reordering
nodes. A single-use SwiGLU can feed `project_down` unless its result is
exposed or the destination overlaps a source. Other formats keep their
existing paths. A selected projection that fails aborts graph execution.

Use separate native Unix Makefiles builds of the same source with the
same static provider. Set `MODEL` to the converted Qwen3-0.6B channel GGUF.

```sh
prefix="$PWD/build/provider"
for mode in OFF ON; do
    cmake -G "Unix Makefiles" -S . -B "build/channel-$mode" \
        -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF \
        -DGGML_NATIVE=OFF -DGGML_OPENMP=OFF -DGGML_XSAI=ON \
        -DGGML_XSAI_FUSED_Q8=ON -DGGML_XSAI_PROJECTIONS="$mode" \
        -Dxsai-blas_DIR:PATH="$prefix/lib/cmake/xsai-blas"
    cmake --build "build/channel-$mode" --target test-xsai test-xsai-gguf -j2
    "build/channel-$mode/bin/test-xsai"
done
python3 tests/test-xsai-projections.py "$MODEL" "$prefix" \
    build/channel-OFF build/channel-ON build/channel-results
```

Use a fresh results directory. The check records input hashes, verifies
link commands, enables `GGML_XSAI_TRACE_PROJECTIONS=1` and requires one
matching dispatch for every candidate weight, including the last layer's
single-row FFN and the vocabulary projection. It compares all 151936
last-token logits bit for bit. This isolates projection dispatch, not the
effect of replacing the BLAS package. The host uses scalar kernels and
CPU KV; it does not exercise target Fast SwiGLU or BF16 attention. Disable
tracing for timing runs.

## Memory and dispatch

On a real RISC-V target, initialize a physically contiguous xsai-blas pool
before the first backend query. On an exclusively reserved C-lab device
with a matching device tree, `XSAI_ALLOC_MODE=clab` explicitly requests the
1 GiB application mapping. Never share this mapping with another allocator
or process. With no pool or a failed initialization the registry exposes
no XSAI device; CPU execution remains available.
The first device enumeration fixes availability for the life of the process.

For QEMU-user functional tests only, pass `-E XSAI_ALLOC_MODE=anon` to
`qemu-riscv64` with matrix and vector support enabled. Native reference
builds use the host pool and scalar BLAS kernels. Neither run measures
hardware speed. Check that `test-xsai` runs and that `test-backend-ops`
reports actual cases for `XSAI`, not just a successful process exit.

Device buffers use GGML tensor layouts. The scheduler transfers operands
when changing backends. Write tensors through the GGML buffer API so cached
weight conversions are invalidated. Unsupported operations are rejected by
`supports_op` before execution. A failed device call returns an error;
callers must not retry a partially executed graph on the CPU.

BF16 weights are viewed directly. Q8_0 and MXFP4 weights expand to one
signed byte per element plus one FP32 scale per 32 elements. Budget for
both the original weights and the expanded representation. Only buffers
marked as weights can retain conversions across calls. Writes or frees
invalidate entries for the whole buffer. Under memory pressure, the backend
evicts least recently used entries and can skip retaining new conversions.
Ordinary projections use `xsai::gemm(input, weight, output)`. Only panel
reuse and AM dispatch tracing need the `xsai::Gemm` object. Both paths retry
once after evicting cached weights if workspace allocation fails.
When the graph permits, a single-consumer
RMS normalization and its gamma multiplication run together. An eligible
SwiGLU feeding a groupwise or channel down projection produces 64- or
128-row FP32 panels for the same GEMM operator, which quantizes each panel.
An exposed intermediate, another consumer or a tensor-wide activation
scale prevents this optimization. It is not a single fused kernel.

`-DGGML_XSAI_FUSED_Q8=ON` enables an experimental graph-local I8 activation
cache for eligible projections with the same source and format. Writes
that overlap the source invalidate the cache. An unexposed single-use
SwiGLU may also produce I8 codes directly, computing the peak first and
then evaluating again to quantize. All source reads finish before writing
the down projection. This is distinct from FP32 panel reuse, which must
decline when the output aliases a gate or up input. The option defaults
to OFF: the extra evaluation and I32 scratch can outweigh the saved traffic.

Single-batch attention without bias or sinks can pass each head's strides
directly to BLAS and write the final output layout, including with a
shared, unpadded FP16 mask. The general path can allocate scratch to pack
inputs and reorder the output.

## Verification

`test-xsai` checks that the scheduler actually runs `MUL_MAT` on XSAI and
`SQR` on CPU. It repeats the graph after replacing weights and checks
masked grouped-query attention, in-place normalization and rejection of an
unsupported graph before any output is written. The pp256 cases also check
nonzero weight quantization, both scale granularities, exposed SwiGLU
output, weighted normalization, NEOX rotation and KV writes including an
invalid last row that must leave the entire cache unchanged. A causal GQA
test compares nonzero Q/K/V with a scalar reference. A separate scheduled
test updates CPU and XSAI caches twice and checks the attention result after
each update. Run the same binary under
QEMU-user for the RISC-V build.

For numerical comparisons against the reference backend, run:

```sh
build/xsai/bin/test-backend-ops test -b XSAI -o MUL_MAT \
    -p 'type_a=(mxfp4|bf16|q8_0),type_b=f32,m=(64|128|256|288),n=(64|128),k=(32|64|128|256|288),bs=\[1,1\],nr=\[1,1\]'
build/xsai/bin/test-backend-ops test -b XSAI -o FLASH_ATTN_EXT \
    -p 'hsk=128,hsv=128,nh=1,nr23=\[1,1\],kv=64,nb=64,mask=1,sinks=0.*type_KV=f16'
```

An explicit backend selection fails if the device is absent or if the
test filter runs no cases. Model generation alone can succeed on CPU.
