# XSAI backend runtime configuration

The XSAI adapter uses one process-global, versioned configuration structure. It
is not an algorithm-tuning interface: the selected feature mask is committed
once and remains stable for the lifetime of the process.

## Lifecycle

`xsai_backend_config_t` is defined in
`ggml/src/ggml-cpu/arch/riscv/xsai/xsai-backend.h`.

1. Fill `xsai_backend_config_default()`.
2. Change only `enabled_features`.
3. Call `xsai_backend_config_set()` before the first backend/device query.
4. Treat `XSAI_BACKEND_CONFIG_ALREADY_INITIALIZED` as a programming error.

If the application does not call `xsai_backend_config_set()`, the first route
query commits the defaults. Invalid structures do not consume the one-shot
initialization slot. `xsai_backend_config_get()` reports either the pending
defaults or the committed configuration and does not initialize the adapter.

The initializer validates:

- exact `struct_size`;
- `XSAI_BACKEND_CONFIG_ABI_VERSION`;
- zero `reserved` field;
- only feature bits known to this build.

Configuration is process-global because the ggml CPU adapter is a process
singleton. The atomic/commit path is thread-safe, but callers must still
initialize before concurrent graph execution.

## Feature mask

| Bit | Default | Meaning |
| --- | --- | --- |
| `XSAI_BACKEND_FEATURE_Q8` | on | Route eligible Q8_0 `MUL_MAT` to xsai-blas. |
| `XSAI_BACKEND_FEATURE_BF16` | on | Route eligible BF16×F32 `MUL_MAT`. |
| `XSAI_BACKEND_FEATURE_FLASH_ATTENTION` | on | Route eligible `FLASH_ATTN_EXT`. |
| `XSAI_BACKEND_FEATURE_FLASH_VALIDATE` | off | Diagnostics-only numerical check. |
| `XSAI_BACKEND_FEATURE_OBSERVE` | off | Diagnostics-only counters and report. |

Disabling a routing bit leaves that op on its normal AME/CPU path. Diagnostics
features do not change route selection.

## Executor and prepared-weight memory

The XSAI ABI has no caller workspace query or execute-time workspace argument.
Use matching xsai-blas headers and archive (tested with `7c6d6f7`). The
adapter uses the C++17 `xsai::Executor` and `xsai::PreparedWeight` owners,
not the older header-only facade. Cache retirement waits for in-flight calls
before releasing the executor and its scratch. Prepared weights are released
before the adapter frees their borrowed payload and scale buffers. The
adapter's graph workspace requirement is zero.

Executor scratch remains live while an executor remains in the graph-plan
cache, even if a particular graph is not currently executing. The backend
report exposes live executor count, retained scratch bytes, and scratch peak.
Prepared bytes report the adapter-owned canonical Q8 payload/scale buffers;
the library additionally owns native prepared-weight storage inside each
opaque prepared-weight object.

A theoretical short-case footprint is `620 * 148480 B = 87.8 MiB`, but this is
not the accepted figure. Use the end-to-end backend report on the exact Qwen3
Q8 workload to record actual live executors and bytes.

## Diagnose command

`llama-simple-xsai --diagnose` prints build/runtime information, loaded backend
devices, config ABI, initialization state, and the active feature mask. It
requires no model and never mutates configuration. In a build without the XSAI
adapter it prints `xsai config: not built`.

## Migration from environment switches

The adapter no longer reads environment variables. Set the typed feature mask
before first use, or accept the defaults.

| Removed name | Previous effect | Replacement |
| --- | --- | --- |
| `XSAI_GGML_BACKEND` | Enable/disable the whole adapter. | Do not enable any routing feature; or use an adapter-less build. |
| `XSAI_GGML_Q8` | Toggle Q8 routing. | Clear/set `XSAI_BACKEND_FEATURE_Q8`. |
| `XSAI_GGML_BF16` | Toggle BF16 routing. | Clear/set `XSAI_BACKEND_FEATURE_BF16`. |
| `XSAI_GGML_FA` | Toggle FlashAttention routing. | Clear/set `XSAI_BACKEND_FEATURE_FLASH_ATTENTION`. |
| `XSAI_GGML_FA_VALIDATE` | Enable first-node FlashAttention validation. | Set `XSAI_BACKEND_FEATURE_FLASH_VALIDATE`. |
| `GGML_AME_FLASH_ATTN` | Toggle the older AME FlashAttention experiment. | Build option / typed FlashAttention route; no runtime experiment switch. |
| `GGML_AME_SCALAR` | Force scalar AME comparison path. | Diagnostics build; removed from production runtime. |
| `GGML_AME_F16_BF16`, `GGML_AME_F16_BF16_REQUIRE_AME_BUFFER`, `GGML_AME_WHOLE_K_BF16`, `GGML_AME_BF16_REG_PAIRS` | Select experimental BF16 implementations. | Compile-time implementation choice; removed from production runtime. |
| `GGML_AME_PROFILE`, `GGML_AME_LOG`, `GGML_AME_BF16_PROFILE`, `GGML_AME_BF16_PROGRESS`, `GGML_AME_FLASH_ATTN_PROFILE` | Ad-hoc instrumentation. | `GGML_XSAI_DIAGNOSTICS=ON` plus `XSAI_BACKEND_FEATURE_OBSERVE`; removed from non-diagnostics builds. |
| `GGML_AME_PANEL_LOG`, `GGML_AME_PANEL_PROGRESS_LOG`, `GGML_AME_SPARSE_PROGRESS_*` | Dense packed-panel tracing. | Diagnostics build and collector; no production env switch. |
| `GGML_AME_CKPT_*` | Shape/tile checkpoint controls. | Checkpoint tooling; removed from runtime algorithm selection. |
| `GGML_AME_FLASH_ATTN_VALIDATE` | Legacy FlashAttention validation. | `XSAI_BACKEND_FEATURE_FLASH_VALIDATE` in diagnostics builds. |

No XSAI route or algorithm override CLI flags remain. `--diagnose` is
report-only. Test harness variables under `XSAI_TEST_*` and allocator controls
under `XSAI_ALLOC_*` are outside the backend algorithm surface; they do not
select kernels.

## Source audit

The host test `xsai-config-no-getenv` scans the production XSAI adapter sources
and fails if `getenv()` reappears. The standalone
`xsai-backend-config.cpp` test covers defaults, ABI/struct rejection, unknown
bits, one-shot initialization, post-initialization rejection, and default
commit-on-first-use.
