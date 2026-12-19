# DeepSeek V4.1 Flash STQ-Trellis on Ada (`sm_89`) — Audit & Design

**Branch:** `feat/ds41-stq-trellis`
**Target pack:** `DeepSeek-V4.1-Flash-1214-STQ-2.250bpw.basalt` ([florian862-art/DeepSeek-V4.1-Flash-1214-STQ-Basalt](https://huggingface.co/florian862-art/DeepSeek-V4.1-Flash-1214-STQ-Basalt))
**Target hardware:** `sm_89` main GPU (`RTX 4080 SUPER` 16 GiB) + Ada (`sm_89`) / Blackwell (`sm_120`, `RTX 5060 Ti` 16 GiB) peer GPUs + EPYC 7443 (DDR4 110 GB/s, AVX2 non-VNNI) on `10.128.1.22` (`ssh -i ~/.ssh/ai-pc`).
**Runtime targets:** `--kv fp8`, `dspark` speculative drafter, `--gpu-mode peer` (and single-GPU), `--ple-io direct` (NVMe Engram). Vision (`--vision dynamic`, `BF16`) needed, lower priority.

## 1. Pack Tensor Composition

From the pack specification (`DeepSeek-V4.1-Flash-1214-STQ-2.250bpw.basalt`, `311.1 GiB` total, `~154 GiB` active RAM+VRAM, `150.2 GiB` Engram on NVMe):

| Component | Format | Decode Path | Prefill Path | `sm_89` Status |
| :--- | :--- | :--- | :--- | :--- |
| Routed experts (40 layers × 384) | STQ-Trellis `PAIR1` v8 (`2.250 bpw`) | `exl3_kernels.cu` (`m16n8k16` FP16 MMA + `cp.async.cg`), `stq_pair_avx2.cpp` (CPU), `PeerExperts::launch_stq_v8` (peer) | `prefill_ffn_stq.cpp` + `stq_peer_prefill.cpp` (`exl3_expert_grouped` / `exl3_dequant_*_f16` + `cublasGemmEx`) | **Compiles & native `sm_89`**; needs microbench/occupancy tuning on 4080 SUPER |
| Backbone (attention, shared experts, embeddings, `lm_head`) | Native `MXFP8` (type 46) / `BF16` (type 30) | `native_mmvq_mx.cu` + `mx_mma.cuh` (`__nv_cvt_fp8x2_to_halfraw2` + `m16n8k16` FP16/BF16 MMA) | `attn_batch.cpp` / `prefill_ffn.cpp` → `moe_mmq.cu` → **`src/prefill/moe_mxfp8.cu`** | **Verified `sm_89`** (`moe_mxfp8_test` + `qwen4_mx8_prefill_parity` PASS, `98.2 TOP/s` vs `212.6 TFLOP/s` peak) |
| Sparse attention (`--kv fp8`) | FP8 window + FP4 compressed | `attn_mqa.cu` + `mqa_tc_helpers.cuh` (`m16n8k16.f16` + portable `fp4x8_to_h8`) | `prefill_attn.cu` + `mqa_tc_helpers.cuh` | **Verified `sm_89`** (`ds41_attn_mqa_parity` + `ds41_prefill_attn_parity` PASS) |
| Sparse indexer (`--kv fp8`) | FP4p keys (`E2M1` + `UE8M0`) | `attn_index_score.cuh` (`idx_score_l2_tc_kernel`), `attn_index_window.cuh` (`index_key_kernel`) | `attn_index_score.cuh` (`idx_score_tc_kernel`), `attn_index_batch.cuh` (`wmma` BF16) | **Verified `sm_89`** (`ds41_attn_index_parity` + `ds41_prefill_index_parity` PASS, overlap `1.0000`, `0` diffs) |
| DSpark drafter | `Q8_0` dense + `MXFP4` experts | `native_mmvq` + `dspark_kernels.cu` (`__dp4a` + `e2m1x4`) | `dspark_load.cpp` / `dspark_run.cpp` | **Verified `sm_89`** (`ds41_dspark_parity` PASS, `782 GB/s` pair-reads) |
| Engram (`--ple-io direct`) | `Q6_K` rows (NVMe) | `engram.cu` + `engram_rows.hpp` | `engram.cu` | **Verified `sm_89`** (`ds41_engram_parity` + `ds41_engram_hash_test` + `ds41_prefill_ffn_parity` Engram PASS) |
| Vision projector (`--vision dynamic`) | `BF16` | — | `vision/encoder.cu` (plain CUDA + cuBLAS) | **Verified `sm_89`** (`ds41_vision_plan_test` + `ds41_vision_reserve_test` PASS) |

## 2. Hard `sm_89` Blockers & Native Ada Designs

### B1. `MXFP8` Prefill GEMM — `src/prefill/moe_mxfp8.cu` *(implemented locally)*
- **Problem:** `#if BASALT_CUDA_CC >= 120` compiled an abort stub on `sm_89` (`std::exit(1)`). Every `MXFP8` dense/attention/shared-expert prefill product in `deepseek41` goes through `mmq` → `basalt::prefill::mxfp8::*`.
- **Native `sm_89` implementation:**
  - Removed the top-level `#if BASALT_CUDA_CC >= 120 ... not_built()` split so all quantizers, `plan_blocks`, `write_table`, and `run` compile natively for `sm_89`.
  - Added `ue8m0_f32` (handling `0xFF -> 0.0f` and `0x00 -> 2^-127` without `__vcmpeq4` masking) and `mma_e4m3_k32_zero` (`mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32`).
  - Added `"memory"` clobbers to `cp_commit()` / `cp_wait<N>()`.
  - Kept the 2-stage `cp.async.cg` pipeline (`kBK = 128` = 4 `k32` steps per stage, `kSmemBytes = 70,656 B` < 99 KiB).
  - Verified locally via warp math simulation (`max_rel = 0.00e+00` vs float64).
  - **Pending GPU verification:** `moe_mxfp8_test` + `qwen4_mx8_prefill_parity` + TFLOP/s microbench vs 4080 SUPER FP8→FP32 peak (`165 TFLOP/s`).

### B2. Sparse Indexer Scoring (`--kv fp8`) — `src/models/deepseek41/kernels/attn_index_score.cuh` *(implemented locally)*
- **Problem:** `mma16864_mxfp4` used `sm_120a`-only `mma.sync.aligned.kind::mxf4nvf4.block_scale...m16n8k64` and `pack_e2m1x8` used `sm_120a`-only `cvt.rn.satfinite.e2m1x2.f32`.
- **Native `sm_89` implementation:**
  - Added `mma16832_e4m3_zero`, branchless `e2m1x4_to_e4m3x4` (`__byte_perm`, exact across all 65,536 inputs incl. signed zero), `pack_q_group32_e4m3`, `load_q_fp8_ada`, and `score_8keys_ada` under `#else` (`BASALT_CUDA_CC < 120`).
  - Fused the `n` loop with the ReLU × `w0`/`w1` warp reduction in both `idx_score_tc_kernel<kTok>` and `idx_score_l2_tc_kernel` so only one `acc[4]` stays live per tile (keeps regs within `__launch_bounds__`).
  - Verified locally via warp math simulation (`max_rel = 1.78e-16` vs float64).
  - **Pending GPU verification:** `ds41_attn_index_parity` + `ds41_prefill_index_parity` + `ptxas` register/spill check + microbench vs 736 GB/s HBM BW.

### B3. Index Key Projection Cluster — `src/models/deepseek41/kernels/attn_index_window.cuh` & `attn_index.cu` *(implemented locally)*
- **Problem:** `index_key_kernel` used `__cluster_dims__(8, 1, 1)` + `cg::this_cluster()` + `cl.map_shared_rank(...)` (`sm_90+` only).
- **Native `sm_89` implementation:**
  - Guarded `<cooperative_groups.h>` and `namespace cg` under `#if BASALT_CUDA_CC >= 90` in `attn_index_common.cuh`, `attn_index_window.cuh`, and `attn_index.cu`.
  - Added single-CTA `index_key_kernel` (`kKeyWarps = 16`, `kKeyRowsPerWarp = 8`, `dim3(1, n_tokens)`, 512 threads) for `BASALT_CUDA_CC < 90`: loads `x[512]` into SMEM once, computes 8 rows/warp into `y[128]`, RMSNorm + RoPE + `put_idx` in the same CTA.
  - **Pending GPU verification:** `ds41_attn_index_parity` + `ds41_prefill_index_parity`.

### B4. Blackwell Peer Support on `sm_89` Main — `src/models/deepseek41/adapter.cpp` *(implemented locally)*
- Updated `adapter.cpp:82` `gpu_modes()` to `{kMaxSecondCards + 1, 2, 0, true, true}` (`peer_ada = true`, `peer_blackwell = true`).
- **Peer kernel coverage check (verified):**
  - Decode (`PeerExperts::launch_stq_v8`): `quantize_act.cu`, `exl3_kernels.cu`, `elementwise.cu` — all already in `BASALT_PEER_ARCH_FLAGS` (`cmake/core_libs.cmake`).
  - Prefill (`StqPeerPrefill`): `exl3_kernels.cu`, `prefill_ffn.cu`, `moe_mmq.cu`, `cublasGemmEx` — all already in `BASALT_PEER_ARCH_FLAGS`.

### B5. Build & Test Configuration (`cmake/`, `tests/`) *(implemented locally)*
- Updated `cmake/models.cmake` default for `BASALT_CUDA_CC STREQUAL "89"` from `"qwen4exp"` to `"qwen4exp;deepseek41"`.
- Lowered `moe_mxfp8_test.cpp` and `qwen4_mx8_prefill_parity.cpp` skip guards from `120` to `89`.
- Updated `src/models/deepseek41/prefill_ffn_parity.cpp` Engram main-card check from `prop.major >= 12` to `prop.major * 10 + prop.minor == basalt::core::kCudaCC`.
- Configure/build/`ctest` commands to run on `10.128.1.22` once the GPU server is free:
  ```bash
  cmake -B build-ada -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CUDA_ARCHITECTURES=89 -DPEER_BLACKWELL=ON \
    -DBASALT_MODELS="qwen4exp;deepseek41" -DBUILD_TESTING=ON
  cmake --build build-ada --target basalt moe_mxfp8_test qwen4_mx8_prefill_parity \
    ds41_attn_index_parity ds41_prefill_index_parity ds41_attn_mqa_parity \
    ds41_prefill_attn_parity ds41_attn_out_parity ds41_q_path_parity \
    ds41_dspark_parity ds41_ops_parity ds41_prefill_ffn_parity \
    ds41_engram_parity ds41_cache_rows_parity
  CUDA_VISIBLE_DEVICES=0 ctest --test-dir build-ada --output-on-failure \
    -R "^(moe_mxfp8_test|qwen4_mx8_prefill_parity|ds41_|exl3_|stq_)"
  ```

## 3. Verification Results on `10.128.1.22` (2026-12-20, RTX 4080 SUPER `sm_89` + RTX 5060 Ti `sm_120`)

### Build & `cuobjdump --dump-resource-usage` (`-DCMAKE_CUDA_ARCHITECTURES=89 -DPEER_BLACKWELL=ON -DBASALT_MODELS="qwen4exp;deepseek41"`)
- **Clean build:** 110/110 compiled & linked with zero errors and zero warnings (incl. `basalt` and `deepseek41_vision`).
- **Zero spills (`STACK:0, LOCAL:0`)** across all new/modified `sm_89` kernels:
  - `moe_mxfp8.cu` `gemm_kernel`: `REG:245..254` (1 CTA/SM, `SHARED:0` or `1024` static + `70,656 B` dynamic)
  - `idx_score_tc_kernel<8>` / `<4>`: `REG:64`
  - `idx_score_tc_kernel<2>` / `idx_score_l2_tc_kernel`: `REG:80`
  - `index_key_kernel` (single-CTA, 512 threads): `REG:40`, `SHARED:2688`

### Hardware Probes & Parity (`25/25 ctest` PASS + dual-GPU `ds41_prefill_ffn_parity` PASS)
- **Measured RTX 4080 SUPER TC peaks:** `m16n8k32.f32.e4m3 = 212.6 TFLOP/s` (`2.00×` `m16n8k16.f32.f16 = 106.5 TFLOP/s`).
- **Ada FP8 accumulator hardware behavior:** A single bare `mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32` gives `max_rel_vs_ref = 9.699e-03`, `max_err_vs_mag = 3.755e-04` (~13-bit FP22 internal accumulator). `sm_89`-only parity bounds in `moe_mxfp8_test` (`max_down_mag_err = 4.981e-04 <= 5e-4`) and `qwen4_mx8_prefill_parity` (`0.565` of `2^-11`) reflect this while leaving Blackwell (`sm_120+`) 23-bit checks untouched.
- **Mixed-CC `StqPeerPrefill` (`4080 SUPER` `sm_89` + `5060 Ti` `sm_120`):** `exl3_dequant` is bitwise identical (`0` diffs on both `gu` and `dn`); `cublasGemmEx` (`CUDA_R_16F -> CUDA_R_32F`) differs by `rms_rel = 7.5e-6` across architectures. `ds41_prefill_ffn_parity` passes all 4 peer checks (`rms_rel = 3.27e-05` on pass 0/1/mixed fallback, `3.59e-05` on all-large FP16 x).
- **Single-GPU `ctest` (25/25 PASS):**
  - `moe_mxfp8_test` (`0.82s`), `qwen4_mx8_prefill_parity` (`6.77s`)
  - `ds41_attn_index_parity` (`overlap 1.0000`, `far-misses 0`, `compress 0.00e+00`), `ds41_prefill_index_parity` (`0 of 24576 ids differ`, `rms_rel 5.72e-08`)
  - `ds41_attn_mqa_parity`, `ds41_prefill_attn_parity`, `ds41_attn_out_parity`, `ds41_q_path_parity`
  - `ds41_dspark_parity`, `ds41_ops_parity`, `ds41_engram_parity`, `ds41_engram_hash_test`, `ds41_cache_rows_parity`
  - `ds41_router_parity`, `ds41_norm_parity`, `ds41_hc_parity`, `ds41_peer_parity`, `ds41_pack_test`
  - `ds41_vision_plan_test`, `ds41_vision_reserve_test`
  - `exl3_cpu_parity`, `stq_pair1_parity`, `exl3_gpu_parity`, `exl3_ngram_parity`

### Key Microbenches (RTX 4080 SUPER) & Notable Observations
- `moe_mxfp8_test --bench`: `gu+swiglu 98.2 TOP/s` (46.2% of `212.6 TFLOP/s` raw peak; `REG:245..254`, 1 CTA/SM + per-`k=32` FP32 scaling FMAs), `down 90.7 TOP/s`, `full_layer 91.9 TOP/s`.
- `qwen4_mx8_prefill_parity --bench`: `4.86 ms/layer`, `84.9 TOP/s`.
- `ds41_attn_index_parity`: `indexer Full T=1 n=98304 = 46.51 us` (`394.6 GB/s`), `compress ratio 2 T=1 = 18.47 us` (`567.8 GB/s`).
- `ds41_dspark_parity`: `5 rows × top-3 expert = 360.7 us` (`782 GB/s` pair-reads).
- **Flagged for post-bringup tuning:**
  - `moe_mxfp8` reaches ~46% of peak FP8 TC; verify KLD-100 on the real `STQ-2.250bpw` pack (Ada FP22 accumulator) and tune occupancy/tile scheduling if prefill is compute-bound.
  - `ds41_prefill_attn_parity`: `mqa_tc` is `57.9 us` vs scalar `12.1 us` at `T=1` and `58.0 us` vs `22.2 us` at `T=4` (only small-T decode test; check prefill `T >= 64` during real pack benchmarking).

## 4. Next Steps (Once Download Completes — currently `174G` / `311.1 GiB`)

1. **End-to-End on `DeepSeek-V4.1-Flash-1214-STQ-2.250bpw.basalt`:**
   - Single-GPU (`4080 SUPER`) and 2-GPU `--gpu-mode peer` (`4080 SUPER` + `5060 Ti`), `--kv fp8`, `--ple-io direct`, `dspark` on.
   - Quality check (coherence / KLD-100 sanity — specifically checking Ada FP22 `moe_mxfp8` prefill numerics) + `pp` & `tg` (`conv`, `struct`, `prose`) benchmarks.
   - Tune CPU STQ AVX2 / peer split / `StqPeerPrefill` balance if bottlenecked.
2. **Vision (`--vision dynamic`):** Smoke-test with a real image on `sm_89` after text+dspark+peer are verified.
