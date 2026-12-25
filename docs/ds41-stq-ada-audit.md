# DeepSeek V4.1 Flash STQ-Trellis on Ada (`sm_89`) — Audit & Design

**Branch:** `feat/ds41-stq-trellis` — merged into `main` (`7783d8444`…`89229fc7f`, PR #5); §3–§4 are the verification record of 2026-12-20.
**Target pack:** `DeepSeek-V4.1-Flash-1214-STQ-2.250bpw.basalt` ([florian862-art/DeepSeek-V4.1-Flash-1214-STQ-Basalt](https://huggingface.co/florian862-art/DeepSeek-V4.1-Flash-1214-STQ-Basalt)). Staged on the main bench box: `/mnt/2TB/Basalt/models/DeepSeek-V4.1-Flash-1214-STQ-2.250bpw.basalt` (`334 GB` = `311.1 GiB`, Engram included, 2026-12-20) + config `/mnt/2TB/Basalt/config/DeepSeek-V4.1-Flash-1214-STQ-2SLOT.json` (`--gpu 0,1 --gpu-mode peer --kv fp8 --vision dynamic`, ctx `262144`).
**Target hardware:** `sm_89` main GPU (`RTX 4080 SUPER` 16 GiB) + Ada (`sm_89`) / Blackwell (`sm_120`, `RTX 5060 Ti` 16 GiB) peer GPUs + EPYC 7443 (DDR4 107.5–110 GB/s, AVX2 non-VNNI) — 2-GPU on the remote box and 4-GPU (`0` SSD spill) on the main bench box (the boxes are described in [The machine](ada-optimizations.md#the-machine)).
**Runtime targets:** `--kv fp8`, `dspark` speculative drafter, `--gpu-mode peer` (and single-GPU), `--ple-io direct` (NVMe Engram). Vision (`--vision dynamic`, `BF16`) needed, lower priority.

## 1. Pack Tensor Composition

From the pack specification (`DeepSeek-V4.1-Flash-1214-STQ-2.250bpw.basalt`, `311.1 GiB` total, `~154 GiB` active RAM+VRAM, `150.2 GiB` Engram on NVMe):

| Component | Format | Decode Path | Prefill Path | `sm_89` Status |
| :--- | :--- | :--- | :--- | :--- |
| Routed experts (40 layers × 384) | STQ-Trellis `PAIR1` v8 (`2.250 bpw`) | `exl3_kernels.cu` (`m16n8k16` FP16 MMA + `cp.async.cg`), `stq_pair_avx2.cpp` (CPU), `PeerExperts::launch_stq_v8` (peer) | `prefill_ffn_stq.cpp` + `stq_peer_prefill.cpp` (`exl3_expert_grouped` / `exl3_dequant_*_f16` + `cublasGemmEx`) | **Compiles & native `sm_89`**; microbench/occupancy tuning closed by §4 (Tasks 1–2) |
| Backbone (attention, shared experts, embeddings, `lm_head`) | Native `MXFP8` (type 46) / `BF16` (type 30) | `native_mmvq_mx.cu` + `mx_mma.cuh` (`__nv_cvt_fp8x2_to_halfraw2` + `m16n8k16` FP16/BF16 MMA) | `attn_batch.cpp` / `prefill_ffn.cpp` → `moe_mmq.cu` → **`src/prefill/moe_mxfp8.cu`** | **Verified `sm_89`** (`moe_mxfp8_test` + `qwen4_mx8_prefill_parity` PASS, `98.2 TOP/s` vs `212.6 TFLOP/s` peak) |
| Sparse attention (`--kv fp8`) | FP8 window + FP4 compressed | `attn_mqa.cu` + `mqa_tc_helpers.cuh` (`m16n8k16.f16` + portable `fp4x8_to_h8`) | `prefill_attn.cu` + `mqa_tc_helpers.cuh` | **Verified `sm_89`** (`ds41_attn_mqa_parity` + `ds41_prefill_attn_parity` PASS) |
| Sparse indexer (`--kv fp8`) | FP4p keys (`E2M1` + `UE8M0`) | `attn_index_score.cuh` (`idx_score_l2_tc_kernel`), `attn_index_window.cuh` (`index_key_kernel`) | `attn_index_score.cuh` (`idx_score_tc_kernel`), `attn_index_batch.cuh` (`wmma` BF16) | **Verified `sm_89`** (`ds41_attn_index_parity` + `ds41_prefill_index_parity` PASS, overlap `1.0000`, `0` diffs) |
| DSpark drafter | `Q8_0` dense + `MXFP4` experts | `native_mmvq` + `dspark_kernels.cu` (`__dp4a` + `e2m1x4`) | `dspark_load.cpp` / `dspark_run.cpp` | **Verified `sm_89`** (`ds41_dspark_parity` PASS, `782 GB/s` pair-reads) |
| Engram (`--ple-io direct`) | `Q6_K` rows (NVMe) | `engram.cu` + `engram_rows.hpp` | `engram.cu` | **Verified `sm_89`** (`ds41_engram_parity` + `ds41_engram_hash_test` + `ds41_prefill_ffn_parity` Engram PASS) |
| Vision projector (`--vision dynamic`) | `BF16` | — | `vision/encoder.cu` (plain CUDA + cuBLAS) | **Verified `sm_89`** (`ds41_vision_plan_test` + `ds41_vision_reserve_test` PASS) |

## 2. Hard `sm_89` Blockers & Native Ada Designs

### B1. `MXFP8` Prefill GEMM — `src/prefill/moe_mxfp8.cu`
- **Problem:** `#if BASALT_CUDA_CC >= 120` compiled an abort stub on `sm_89` (`std::exit(1)`). Every `MXFP8` dense/attention/shared-expert prefill product in `deepseek41` goes through `mmq` → `basalt::prefill::mxfp8::*`.
- **Native `sm_89` implementation:**
  - Removed the top-level `#if BASALT_CUDA_CC >= 120 ... not_built()` split so all quantizers, `plan_blocks`, `write_table`, and `run` compile natively for `sm_89`.
  - Added `ue8m0_f32` (handling `0xFF -> 0.0f` and `0x00 -> 2^-127` without `__vcmpeq4` masking) and `mma_e4m3_k32_zero` (`mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32`).
  - Added `"memory"` clobbers to `cp_commit()` / `cp_wait<N>()`.
  - Kept the 2-stage `cp.async.cg` pipeline (`kBK = 128` = 4 `k32` steps per stage, `kSmemBytes = 70,656 B` < 99 KiB).
  - Verified locally via warp math simulation (`max_rel = 0.00e+00` vs float64). GPU verification closed in §3 (`moe_mxfp8_test` + `qwen4_mx8_prefill_parity` PASS, `98.2 TOP/s` against the measured `212.6 TFLOP/s` FP8 peak).

### B2. Sparse Indexer Scoring (`--kv fp8`) — `src/models/deepseek41/kernels/attn_index_score.cuh`
- **Problem:** `mma16864_mxfp4` used `sm_120a`-only `mma.sync.aligned.kind::mxf4nvf4.block_scale...m16n8k64` and `pack_e2m1x8` used `sm_120a`-only `cvt.rn.satfinite.e2m1x2.f32`.
- **Native `sm_89` implementation:**
  - Added `mma16832_e4m3_zero`, branchless `e2m1x4_to_e4m3x4` (`__byte_perm`, exact across all 65,536 inputs incl. signed zero), `pack_q_group32_e4m3`, `load_q_fp8_ada`, and `score_8keys_ada` under `#else` (`BASALT_CUDA_CC < 120`).
  - Fused the `n` loop with the ReLU × `w0`/`w1` warp reduction in both `idx_score_tc_kernel<kTok>` and `idx_score_l2_tc_kernel` so only one `acc[4]` stays live per tile (keeps regs within `__launch_bounds__`).
  - Verified locally via warp math simulation (`max_rel = 1.78e-16` vs float64). GPU verification closed in §3 (parity PASS, `REG:64/80` zero spills, indexer microbench `394.6`/`567.8 GB/s`).

### B3. Index Key Projection Cluster — `src/models/deepseek41/kernels/attn_index_window.cuh` & `attn_index.cu`
- **Problem:** `index_key_kernel` used `__cluster_dims__(8, 1, 1)` + `cg::this_cluster()` + `cl.map_shared_rank(...)` (`sm_90+` only).
- **Native `sm_89` implementation:**
  - Guarded `<cooperative_groups.h>` and `namespace cg` under `#if BASALT_CUDA_CC >= 90` in `attn_index_common.cuh`, `attn_index_window.cuh`, and `attn_index.cu`.
  - Added single-CTA `index_key_kernel` (`kKeyWarps = 16`, `kKeyRowsPerWarp = 8`, `dim3(1, n_tokens)`, 512 threads) for `BASALT_CUDA_CC < 90`: loads `x[512]` into SMEM once, computes 8 rows/warp into `y[128]`, RMSNorm + RoPE + `put_idx` in the same CTA. Verified in §3 (`index_key_kernel` `REG:40`, parity PASS).

### B4. Blackwell Peer Support on `sm_89` Main — `src/models/deepseek41/adapter.cpp`
- Updated `adapter.cpp:82` `gpu_modes()` to `{kMaxSecondCards + 1, 2, 0, true, true}` (`peer_ada = true`, `peer_blackwell = true`).
- **Peer kernel coverage check (verified):**
  - Decode (`PeerExperts::launch_stq_v8`): `quantize_act.cu`, `exl3_kernels.cu`, `elementwise.cu` — all already in `BASALT_PEER_ARCH_FLAGS` (`cmake/core_libs.cmake`).
  - Prefill (`StqPeerPrefill`): `exl3_kernels.cu`, `prefill_ffn.cu`, `moe_mmq.cu`, `cublasGemmEx` — all already in `BASALT_PEER_ARCH_FLAGS`.

### B5. Build & Test Configuration (`cmake/`, `tests/`)
- Updated `cmake/models.cmake` default for `BASALT_CUDA_CC STREQUAL "89"` from `"qwen4exp"` to `"qwen4exp;deepseek41"`.
- Lowered `moe_mxfp8_test.cpp` and `qwen4_mx8_prefill_parity.cpp` skip guards from `120` to `89`.
- Updated `src/models/deepseek41/prefill_ffn_parity.cpp` Engram main-card check from `prop.major >= 12` to `prop.major * 10 + prop.minor == basalt::core::kCudaCC`.
- Reproduction recipe (ran clean on the remote box 2026-12-20; all these targets are still registered):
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

## 3. Verification Results on the remote box (2026-12-20, RTX 4080 SUPER `sm_89` + RTX 5060 Ti `sm_120`)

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
  - `moe_mxfp8` reaches ~46% of peak FP8 TC; verify KLD-100 on the real `STQ-2.250bpw` pack (Ada FP22 accumulator) and tune occupancy/tile scheduling if prefill is compute-bound. The pack now sits on the main bench box (see header), so no remote box is needed; KLD-100 additionally still needs a BF16 reference — no box holds a DeepSeek `.kld`.
  - `ds41_prefill_attn_parity`: `mqa_tc` is `57.9 us` vs scalar `12.1 us` at `T=1` and `58.0 us` vs `22.2 us` at `T=4` (only small-T decode test; check prefill `T >= 64` during real pack benchmarking — runnable on the main bench box now).

## 4. End-to-End Verification & Optimization on `DeepSeek-V4.1-Flash-1214-STQ-2.250bpw.basalt` (2026-12-20)

### Hardware Baseline (`basalt-bench --hardware` + microbenches on the remote box)
- **CPU:** AMD EPYC 7443 (24 cores / 48 threads, AVX2 non-VNNI, 128 MiB L3 across 4 CCXs, 1 NUMA node)
- **RAM:** `125 GiB` total (`109.6 GB/s` measured read bandwidth) — `STQ-2.250bpw` (`~154 GiB` active) spills `3680` experts (`38.7 GiB`) on 2-GPU and `4960–5000` (`52.1–52.6 GiB`) on 1-GPU to NVMe.
- **GPU 0 (main):** `RTX 4080 SUPER` (`sm_89`, 16 GiB, 320 W, PCIe 4.0 x16, `26.2 GB/s` H2D)
- **GPU 1 (peer):** `RTX 5060 Ti` (`sm_120`, 16 GiB, 180 W, PCIe 4.0 x8, `14.2 GB/s` H2D)
- **NVMe (`/mnt/2TB`):** ADATA LEGEND 960 (`pread` 64×10 MiB: `1` thread `2.00 GB/s` / `5.23 ms/exp`, `2` threads `2.31 GB/s`, `4` threads `3.82 GB/s`, `8` threads `5.63 GB/s` / `1.86 ms/exp`).
- **`stq_pair1_parity --bench` (single-thread EPYC 7443 AVX2 non-VNNI, `n=28` `5120×2304`):** `nt=1` `5.00 ms` (`1.56 GB/s/core` → `~35.9 GB/s` at 23 workers), `nt=2` `6.11 ms` (`1.27 GB/s`), `nt=3` `7.61 ms` (`1.02 GB/s`), `nt=4` `7.92 ms` (`0.98 GB/s`), `nt=6` `9.15 ms` (`0.85 GB/s`), `nt=8` `10.66 ms` (`0.73 GB/s`).
- **`exl3_gpu_parity --bench`:**
  - `RTX 4080 SUPER` (`sm_89`): `PAIR1 n24..n64` `10×1t` warm `33.8–36.9 us` (`278–683 GB/s`), `40×2t` warm `103.5–182.5 us` (`364–590 GB/s`), FP16 dequantizer `26.6–27.1 us/exp` (`363–369 GB/s` FP16 written).
  - `RTX 5060 Ti` (`sm_120`): `PAIR1 n24..n64` `10×1t` warm `52.3–58.6 us` (`180–485 GB/s`), `40×2t` warm `203.5–300.3 us` (`185–330 GB/s`), FP16 dequantizer `43.2–44.2 us/exp` (`223–228 GB/s` FP16 written).

### Smoke, Numerical Consistency & Vision
- **Smoke test (2-GPU peer, `--kv fp8 --ple-io direct --max-new 64 --temperature 0`):** Passed cleanly (`exit 0`, 64 tokens in `6953 ms`, DSpark `41/125` accepted on baseline `7783d8444`).
- **Numerical consistency (`--kv fp8` vs `--kv fp16` on 512-token slice of `data/bench/deepseek41/prefill.ids`, 32 greedy tokens):** **Exact `32/32` token match** both on baseline `7783d8444` and after Item 4 optimizations (same `first 8: 9543 24187 200 200 20859 15 21 200`). *Note:* no BF16 DeepSeek `.kld` reference file is present on the remote box, so full KLD-100 validation against BF16 is **not** claimed.
- **Vision (`basalt --serve --vision` `ENC` on `assets/basalt-lockup-dark.png`):** Passed on first try: `ENC OK 184 0 0 844` (`3,768,340 B` = `184 × 5120` f32 + 20 B header, `non_finite=0`, `max_abs=0.742`, `rms=0.0394`). *Minor note:* after `ENC`, engine logged `warning: VRAM expert tier takes back 8 of its 9 slots per layer (4190 MiB free)`. (`basalt-vision` CLI only accepts `qwen3vl_merger`, not `deepseek41v`.)

### Item 4 Optimizations Implemented
1. **Async 8-thread NVMe ring prefetch for STQ prefill (`src/models/deepseek41/prefill_ffn_ahead.cpp`, `prefill_ffn.cpp`, `prefill_ffn_stq.cpp`, `prefill_ffn_internal.hpp`):**
   - Extracted `start_file_prefetch(min_ring_pieces)` and `record_pf_copy(end_seq, err)` from `start_ahead()` / `issue_next()` so STQ packs reuse the already-allocated `PromptHost::ring` and 8-thread `prefetch_loop`.
   - Updated `prefetch_loop` to cap batches at `kPfBatch = 16` experts (~30 ms publication latency) and use per-expert `el.blob_offset(e)` / `el.blob_size(e)` for v8 STQ packs.
   - Ordered `file_list` after VRAM-large and RAM experts in `routed_stq()` so GPU 0 overlaps them while `prefetch_loop` fills `ring_`, and eliminated synchronous `cudaEventSynchronize(B.copied)` + single-thread `pread_all` stalls.
2. **Non-evicting PCIe bus fetch in file-backed mode (`src/core/expert_tier_lookup.cpp`, `tests/core/expert_tier_test.cpp`):**
   - Removed the blanket `if (reads_.is_open()) return 0;` early exit in `ExpertTier::fetch_impl()` when non-evicting `fetch_scratch_` (main) or `PeerExperts` scratch is available.
   - Strictly excluded in-flight SSD reads (`!lk.reading[i]`), forced `admit = false` in `file_mode` (never evicts permanent VRAM homes or contends with promotions), and cleared `fetch_active_` on `reading == true` CPU passes so SSD wait time never pollutes `bus_share_`.
   - Added `file-mode fetch_scratch` unit test to `tests/core/expert_tier_test.cpp` (**28/28 `ctest` PASS**, `moe_mxfp8_tile_parity` skipped on `sm_89`, dual-GPU `ds41_prefill_ffn_parity` PASS).

### Paired A/B Benchmark Results (`basalt-bench --fixtures data/bench/deepseek41 -p 16384 -t conv,struct,prose --seed 1 -- --kv fp8 --ple-io direct`)

*Note on commit stamp:* `bin/basalt-bench` printed `build 7783d84444` because the A/B run was built from the working-tree diff applied atop `7783d8444` before committing; baseline logs lived in `/tmp/ds41-base-{2gpu,1gpu}`, optimized logs in `/tmp/ds41-opt-{2gpu,1gpu}`.

| Config | Metric | Baseline (`7783d8444`) | Optimized (Item 4) | Gain |
| :--- | :--- | --: | --: | --: |
| **2-GPU peer** (`4080S`+`5060Ti`) | `pp16384` | `292.3 tok/s` (`52.8 s`) | **`559.5 tok/s` (`27.6 s`)** | **`1.91×` (`+91.4%`)** |
| **2-GPU peer** | `tg conv` | `20.5 tok/s` (`75.0%`, `1.11`) | **`25.6 tok/s`** (`71.3%`, `1.65`) | **`1.25×`** (`W=2: 77.1→66.0 ms`, `W=3: 105.8→81.4 ms`) |
| **2-GPU peer** | `tg struct` | `40.8 tok/s` (`99.6%`, `4.72`) | **`48.5 tok/s`** (`99.4%`, `5.19`) | **`1.19×`** (`W=6: 131.4→113.5 ms`, `W=7: 163.6→124.9 ms`) |
| **2-GPU peer** | `tg prose` | `19.5 tok/s` (`77.9%`, `0.70`) | **`24.4 tok/s`** (`63.9%`, `1.09`) | **`1.25×`** (`W=2: 76.7→57.0 ms`, `W=3: 99.1→74.5 ms`) |
| **2-GPU peer** | `TIER final` | `20.8%` VRAM, `42.1%` peer, **`0.0%` bus**, `37.1%` CPU (`0.5%` file), `promoted 4318` | `14.7%` VRAM, `28.7%` peer, **`28.1%` bus**, `28.5%` CPU (`0.5%` file), `promoted 2264`, `bus 52%/50%` | Bus offload active |
| **1-GPU** (`4080S`) | `pp16384` | `208.6 tok/s` (`74.0 s`) | **`429.6 tok/s` (`35.9 s`)** | **`2.06×` (`+105.9%`)** |
| **1-GPU** | `tg conv` | `16.4 tok/s` (`85.3%`, `0.86`) | **`20.7 tok/s`** (`79.7%`, `1.38`) | **`1.26×`** (`W=2: 99.2→83.4 ms`, `W=3: 154.9→103.6 ms`) |
| **1-GPU** | `tg struct` | `20.4 tok/s` (`98.0%`, `5.47`) | **`29.4 tok/s`** (`99.0%`, `4.79`) | **`1.44×`** (`W=6: 290.3→192.8 ms`, `W=7: 325.3→209.2 ms`) |
| **1-GPU** | `tg prose` | `16.9 tok/s` (`78.9%`, `0.56`) | **`20.0 tok/s`** (`74.1%`, `0.74`) | **`1.18×`** (`W=2: 89.0→72.1 ms`, `W=3: 145.5→96.2 ms`) |
| **1-GPU** | `TIER final` | `28.4%` VRAM, **`0.0%` bus**, `71.6%` CPU (`0.8%` file), `promoted 3038` | `24.0%` VRAM, **`30.9%` bus**, `45.1%` CPU (`0.8%` file), `promoted 1907`, `bus 42%/43%` | Bus offload active |

### Sanity Checks & Flagged Follow-ups
- **Prefill vs NVMe peak:**
  - 2-GPU chunk 2–3 (20 layers, ~19.35 GB SSD): `4.70–4.72 s` → **`4.12 GB/s` end-to-end** (`73%` of `5.63 GB/s` raw 8-thread NVMe `pread`, incl. H2D + dequant + GEMM + peer sync). Chunk 4 (40 layers, ~38.7 GB SSD): `9.94 s` (`3.89 GB/s`).
  - 1-GPU chunk 1–3 (20 layers, ~26.3 GB SSD): `6.51–6.59 s` → **`4.02 GB/s` end-to-end** (`71%` of raw peak). Chunk 4 (40 layers, ~52.6 GB SSD): `13.57 s` (`3.88 GB/s`).
- **Pre-existing warning (unchanged between baseline and optimized):** at `15443` positions, `compressed caches borrowed VRAM tier slots` and `takes back 0.00 of its 0.03 GiB lent (26–28 MiB free)`.

### Task 1: File-Mode Promotion on Scratch-Fetched Misses (2026-12-20)
- **Root cause:** In `865b37eef`, `ExpertTier::fetch_impl()` streamed the hottest pinned misses over PCIe (`admit = false`, clearing `lk.host[i]` on main scratch), while `ExpertTier::promote()` skipped `lk.fetched[i]` unconditionally and `ops_kernels_routed.cpp` guarded `promote()` with `if (cpu || reading)`.
- **Fix:** `src/core/expert_tier_lookup.cpp` allows `lk.fetched[i]` in `promote()` when `reads_.is_open()` (still skipping outside `file_mode`), resolving `src = lk.host[i] ? lk.host[i] : blob_of(layer, lk.experts[i])`; `src/models/deepseek41/ops_kernels_routed.cpp` calls `promote()` on `cpu || reading || fetched`.
- **Verification:** `25/25 ctest` PASS (incl. new `file-mode scratch-fetch promote` and non-`file_mode` skip checks in `expert_tier_test`), exact `32/32` `--diag-tier-frozen` greedy token match (`--kv fp8 --ple-io direct`, 512-tok slice of `prefill.ids`).
- **4-arm ABBA (`A = 865b37eef`, `B = Task 1`, order `A1, B1, B2, A2`; `--seed 1 -- --kv fp8 --ple-io direct`; `4080S 320 W` + `5060 Ti 180 W`; logs `/tmp/ds41-t1-{2gpu,1gpu}-{A1,B1,B2,A2}`):**
  - *Placement note:* 2-GPU `A1` had `3720` SSD experts (`120.7 GiB`); `B1`/`B2`/`A2` all had `3640` SSD experts (`121.4 GiB`). 1-GPU had `4960` SSD experts on all 4 arms.

| Config | Metric | A1 | B1 | B2 | A2 | Delta (avg B vs A) |
| :--- | :--- | --: | --: | --: | --: | --: |
| **2-GPU peer** | `tg conv` tok/s (`ms/w`) | `26.4` (`85.79`) | **`27.7`** (`76.58`) | **`27.6`** (`73.49`) | `25.8` (`79.07`) | **`+5.9%`** (`-9.0%` ms/w) |
| **2-GPU peer** | `tg struct` tok/s (`ms/w`) | `50.1` (`124.31`) | **`65.4`** (`96.39`) | **`64.7`** (`99.08`) | `47.4` (`126.88`) | **`+33.4%`** (`-22.2%` ms/w) |
| **2-GPU peer** | `tg struct` `W=6 / W=7` ms | `108.8 / 120.0` | **`81.5 / 88.0`** | **`84.0 / 89.6`** | `115.2 / 135.6` | **`-26.1% / -30.5%`** |
| **2-GPU peer** | `tg prose` tok/s (`ms/w`) | `23.9` (`71.12`) | **`26.0`** (`64.55`) | **`24.8`** (`62.89`) | `23.5` (`70.33`) | **`+7.2%`** (`-9.9%` ms/w) |
| **2-GPU peer** | `VRAM+peer` / `CPU` / `bus` | `43.5% / 28.9% / 27.7%` | **`62.7% / 19.2% / 18.1%`** | **`61.6% / 19.5% / 18.9%`** | `43.0% / 28.6% / 28.4%` | `promoted 2139/2291 → 4254/4440` |
| **1-GPU** | `tg conv` tok/s (`W=2/3` ms) | `22.0` (`77.1/98.0`) | `21.8` (`76.2/96.2`) | `20.7` (`77.9/101.3`) | `21.4` (`80.7/101.6`) | `-2.1%` (`-2.3%/-1.0%`) |
| **1-GPU** | `tg struct` tok/s (`W=5/6` ms) | `30.6` (`177.5/189.0`) | **`30.9`** (`150.8/188.8`) | **`30.8`** (`149.0/195.3`) | `27.9` (`171.5/206.6`) | **`+5.5%`** (`-14.1%/-2.9%`) |
| **1-GPU** | `tg prose` tok/s (`W=2/3` ms) | `19.7` (`74.3/94.1`) | `20.3` (`74.8/99.0`) | `19.3` (`74.3/97.7`) | `20.3` (`74.9/96.4`) | `-1.0%` (`-0.1%/+3.2%`) |
| **1-GPU** | `VRAM` / `CPU` / `bus` | `23.3% / 46.6% / 30.1%` | **`29.6% / 40.7% / 29.7%`** | **`29.3% / 41.0% / 29.7%`** | `23.9% / 45.2% / 30.9%` | `promoted 2024/1898 → 2978/2637` |

### Task 2: CPU STQ AVX2 Non-VNNI + L3/CCX-Grouped `ExpertPool` (2026-12-20)
- **Part 2A (`src/kernels/cpu/stq_pair_avx2.cpp`):** `kSplitMaxNT = 2` on non-VNNI (`3` on `BASALT_STQ_VNNI`), 4-op `vpmaddwd(ones)` pair-combine in `decode8_int_i16`, and single-pass `accum_quarter` for `NT <= 5` (two-pass for `NT >= 6`). Bit-exact across all 21 PAIR1 rates and clamped PAIR1 (`stq_pair1_parity: 0 failures`).
  - `stq_pair1_parity --bench` (1-thread EPYC 7443, `n=28` `5120×2304`, 16 exp): `nt=1` `4873.0→4874.8 us`, `nt=2` `5987.4→5986.1`, `nt=3` **`7479.6→6774.4 (-9.4%, 1.04→1.15 GB/s)`**, `nt=4` `7822.6→7773.9 (-0.6%)`, `nt=5` `8577.1→8426.6 (-1.8%)`, `nt=6` `9141.4→9077.1 (-0.7%)`, `nt=7` `9772.9→9689.4 (-0.9%)`, `nt=8` `10597.2→10673.5 (+0.7%)`.
- **Part 2B (`pool.hpp`, `pool.cpp`, `deepseek41/ops_kernels_attn.cpp`, `pool_native_test.cpp`):** Shared `part_row_gran(..., tail)` between `mode_ == 8` and `mode_ == 9` for aligned CCX slices (`5120/4=1280` is 128-aligned, `2304/4=576` is 32-aligned), clamped `group_gu_parts_`/`group_d_parts_` to min aligned blocks, made `help_until_ready` scan from caller's group `mine`, enabled `split_by_groups(platform::cpu_l3_groups())` in `deepseek41`, and added STQ `PAIR1` grouped `mode_ == 9` bit-exact test.
- **Verification:** `31/31 ctest` PASS (`stq_*`, `exl3_*`, `pool_*`, `expert_tier*`, `ds41_*`), exact `32/32` `--diag-tier-frozen` greedy token match vs `0e4d38078`.
- **4-arm ABBA (`A = 0e4d38078`, `B = Task 2`, order `A1, B1, B2, A2`; `--seed 1 -- --kv fp8 --ple-io direct`; `4080S 320 W + 5060 Ti 180 W`; identical `3640` SSD 2-GPU / `4960` SSD 1-GPU across all arms; logs `/tmp/ds41-t2-{2gpu,1gpu}-{A1,B1,B2,A2}`):**
  - *Note:* 2-GPU `A1` had an `87 s` weight load (`22 s` on `B1`/`B2`/`A2`) and `conv W=1: 60.9 ms` cold jitter (`A2`: `41.6 ms`); `struct` (`1000+` windows) was clean on all 4 arms.

| Config | Metric | A1 | B1 | B2 | A2 | Delta (avg B vs A) |
| :--- | :--- | --: | --: | --: | --: | --: |
| **2-GPU peer** | `tg struct` tok/s (`ms/w`) | `64.1` (`98.11`) | **`67.7`** (`94.26`) | **`67.3`** (`94.84`) | `64.9` (`96.28`) | **`+4.7%`** (`-2.7%` ms/w) |
| **2-GPU peer** | `tg struct` `W=6 / 7 / 8` ms | `84.0 / 92.1 / 105.4` | **`79.6 / 85.9 / 95.7`** | **`79.3 / 86.8 / 96.6`** | `82.8 / 90.6 / 104.5` | **`-4.7% / -5.5% / -8.4%`** |
| **2-GPU peer** | `tg conv` / `prose` tok/s | `25.0* / 25.8` | `27.5 / 27.0` | `28.7 / 25.2` | `27.9 / 26.7` | `+0.7% vs A2 / -0.6%` |
| **1-GPU** | `tg struct` tok/s (`ms/w`) | `30.8` (`202.23`) | **`39.0`** (`160.38`) | **`39.3`** (`160.91`) | `30.4` (`190.31`) | **`+27.9%`** (`-18.2%` ms/w) |
| **1-GPU** | `tg struct` `W=6 / 7 / 8` ms | `188.0 / 204.3 / 244.1` | **`146.5 / 161.6 / 188.9`** | **`144.9 / 158.2 / 186.3`** | `190.7 / 212.3 / 252.3` | **`-23.1% / -23.2% / -24.4%`** |
| **1-GPU** | `tg conv` / `prose` tok/s | `21.4 / 20.9` | `21.1 / 21.4` | `21.3 / 20.5` | `21.8 / 20.1` | `-1.9% / +2.2%` (`W=5 -22.9%`) |
| **1-GPU** | `CPU` / `bus` share | `41.9% / 29.7%` | **`44.2% / 27.6%`** | **`44.3% / 27.6%`** | `41.2% / 29.8%` | Auto-shifted to faster CPU |

### Task 3: Compact v8 Peer Adaptation (`homes_.file == 0`, 4-GPU) (2026-12-25)
- **Root cause:** With `has_per_expert(l) && homes_.file == 0`, `load_ram()` enabled `ram_compact_[l] = 1` with `spare_[l] = -1` and `open()` set `peer_compact_ = true`. `move_to_peer()` returned immediately on `spare_[l] < 0`, freezing all 4,080 peer slots (`102/layer` across three `5060 Ti` peers) to the static profile. Outside `file_mode`, `promote()` also skipped `lk.fetched[i]` and gated `move_to_peer()` behind the main card's `admit_margin`, causing `52.4k–52.9k` promotions to churn the 9-slot/layer main cache.
- **Fix (`fix/v8-compact-peer-adapt`):** Stored `peer_cap_` per compact peer slot, allocated one optional `max_blob` pinned staging spare per layer in `ram_[l]` (`+0.4 GiB` total: `103.4 → 103.8 GiB`), implemented capacity-safe `move_to_peer()` (`in_bytes <= pcap`, `out_bytes <= in_cap`, victim `(looks_, stamp_, pcap)`, overflow-safe `kPeerMoveAge`, `admit_margin` vs peer victim), tracked `Lookup::admitted` in `fetch_impl()`, and routed non-admitted `fetched` misses in `promote()` to `move_to_peer()` (`peer_only`).
- **Verification:** `check_stderr_logging.sh` + `check_cu_includes.sh` ok; `CUDA_VISIBLE_DEVICES=1,0 ./build/expert_tier_test` PASS (`v8 compact peer swap ok (moved=6/6, offloaded=7228)`, `41.8%` second-card hits, `promoted 12`, bit-exact on main/peer/RAM across 2 shifted phases); `3/3 ctest` PASS (`tier_policy_test`, `expert_tier_test`, `ds41_peer_parity`); exact `32/32` `--diag-tier-frozen` greedy match vs `4ff794ebdc`.
- **4-arm ABBA (main bench box, `A = 4ff794ebdc`, `B = ed2b20d0d5`, order `A1, B1, B2, A2`; `--gpu 1,0,2,3 --gpu-mode peer -p 16384 -t conv,struct,prose --seed 1 -- --kv fp8 --ple-io direct`; `4080S 320 W` `gpu_unlock` + `3× 5060 Ti 180 W`, RAM `107.5 GB/s`, `0` SSD spill, `102` peer / `282` RAM / `9` main copies, `0` warnings; logs `/tmp/ds41-peer-abba-{A1,B1,B2,A2}`):**
  - *Note on `tg prose`:* per-width verify latency improved (`W2: 41.0 → 38.7 ms`, `-5.5%`; `W3: 49.1 → 46.0 ms`, `-6.4%`); mean `ms/w` rose `+3.1%` (`49.9 → 51.4`) because DSpark mean draft length increased (`1.23/1.10 → 1.48/1.59`), yielding `+3.1%` net `tok/s`.

| Metric | A1 | B1 | B2 | A2 | Avg A | Avg B | Delta (B vs A) |
| :--- | --: | --: | --: | --: | --: | --: | --: |
| `pp16384` (`tok/s`) | `1065.8` | `1072.2` | `1080.7` | `1067.4` | `1066.6` | **`1076.4`** | **`+0.92%`** |
| `tg struct` (`tok/s`) | `56.97` | **`80.68`** | **`81.20`** | `56.43` | `56.70` | **`80.94`** | **`+42.76%`** |
| `tg struct` (`ms/w` / `p/s`) | `112.52 / 8.89` | **`79.52 / 12.58`** | **`79.02 / 12.65`** | `113.71 / 8.79` | `113.11 / 8.84` | **`79.27 / 12.62`** | **`-29.92% / +42.69%`** |
| `tg struct` `W6 / 7 / 8` (`ms`) | `98.6 / 109.5 / 121.0` | **`67.0 / 74.2 / 82.0`** | **`66.7 / 73.4 / 81.1`** | `100.0 / 109.0 / 121.6` | `99.3 / 109.2 / 121.3` | **`66.9 / 73.8 / 81.6`** | **`-32.7% / -32.4% / -32.7%`** |
| `tg conv` (`tok/s` / `ms/w`) | `38.98 / 60.46` | **`40.75 / 58.05`** | **`40.64 / 57.57`** | `37.39 / 59.78` | `38.18 / 60.12` | **`40.70 / 57.81`** | **`+6.57% / -3.84%`** |
| `tg prose` (`tok/s` / `ms/w`) | `35.37 / 49.79` | `35.16 / 50.97` | `35.74 / 51.86` | `33.40 / 49.93` | `34.39 / 49.86` | **`35.45`** `/ 51.42*` | **`+3.09%`** `/ +3.12%*` |
| `TIER final` peer / bus / CPU | `33.2% / 19.9% / 22.3%` | **`70.1% / 5.5% / 6.1%`** | **`68.9% / 5.6% / 6.2%`** | `33.0% / 20.6% / 21.7%` | `33.1% / 20.3% / 22.0%` | **`69.5% / 5.6% / 6.2%`** | `promoted 52.6k → 34.7k` |
- **4-GPU `pp65536` reference (Candidate B `ed2b20d0d5`, `/tmp/ds41-4gpu-pp64k`):** `1263.4 tok/s` engine (`1261.3` wall, `61,665` tok in `48.81 s`). `4096`-token chunks (layers 0–19): `ffn 2337–2748 ms` (~86%), `attention 349–388 ms` (`+11%` over 61k ctx), `engram 0–1 ms`, `other 60 ms`; full-40-layer chunk: `attn 657 ms, ffn 4611 ms, other 87 ms`. Pre-existing reclaim warning at 61k ctx: `VRAM expert tier takes back 8 of its 9 slots per layer (4124 MiB free)`.
- **Follow-up — narrow-window `protect_lru` (`src/core/expert_tier_lookup.cpp`):** Isolating fixtures on Candidate B showed `conv` (`83.3%` `T <= 3`) accounted for `15,079` promotions (`36.7/win`, `7.08%` of lookups) and `prose` (`96.3%` `T <= 3`) for `12,068` (`17.8/win`, `4.07%`), vs `struct` (`0.3%` `T <= 3`): `5,156` (`5.1/win`, `0.49%`), because `protect_lru` was off at `win_tok < 4`. Enabling `protect_lru` when `s_.admit_margin > 0 && !looks_.empty()` cut promotions **`-59.2%`** (`36,920 → 15,074`) and passed `3/3 ctest` + `32/32` greedy identity (`--diag-tier-frozen` vs `4ff794ebdc`).
- **4-arm ABBA (`B = ed2b20d0d5`, `C = 638500a2ef`, order `B1, C1, C2, B2`; same command/hardware; logs `/tmp/ds41-prom-abba-{B1,C1,C2,B2}`):**
  - *Sanity note:* main-cache hit rate dipped slightly on `C1/C2` (`conv 65.9% → 60.3%`, `prose 74.8% → 71.6%`, `CPU 6.0% → 6.6%`), yet wall-time, `ms/w`, `passes/s`, and `tok/s` improved across all three fixtures from reduced `copy_stream_` / `land()` contention.

| Metric | B1 | C1 | C2 | B2 | Avg B | Avg C | Delta (C vs B) |
| :--- | --: | --: | --: | --: | --: | --: | --: |
| `promoted` | `35,591` | **`14,735`** | **`15,414`** | `38,250` | `36,920` | **`15,074`** | **`-59.17%`** |
| `pp16384` (`tok/s`) | `1074.2` | `1081.5` | `1088.2` | `1075.9` | `1075.1` | **`1084.9`** | **`+0.91%`** |
| `tg conv` (`tok/s` / `ms/w` / `W3`) | `40.42 / 58.60 / 49.5` | `42.09 / 58.21 / 49.0` | `39.50 / 58.48 / 49.0` | `39.29 / 59.28 / 50.6` | `39.86 / 58.94 / 50.0` | **`40.79 / 58.35 / 49.0`** | **`+2.35% / -1.00% / -2.00%`** |
| `tg prose` (`tok/s` / `ms/w` / `W3`) | `35.40 / 50.37 / 46.9` | `36.95 / 50.03 / 45.5` | `35.20 / 51.67 / 47.0` | `36.23 / 52.41 / 47.7` | `35.81 / 51.39 / 47.3` | **`36.07 / 50.85 / 46.3`** | **`+0.72% / -1.04% / -2.13%`** |
| `tg struct` (`tok/s` / `ms/w` / `W7`) | `80.86 / 79.43 / 76.7` | `80.89 / 79.32 / 74.7` | `80.61 / 79.60 / 73.6` | `80.17 / 79.96 / 75.7` | `80.51 / 79.69 / 76.2` | **`80.75 / 79.46 / 74.1`** | **`+0.29% / -0.29% / -2.70%`** |

## 5. Current 4-GPU Baseline (HEAD `fa926e913`, 2026-12-25)

- **Build & stamp:** Release `v0.8.1`, commit `fa926e913a` (`DIRTY 0`), CUDA `13.5` (toolkit `13.5.79`), driver `620.73.04`, `-DCMAKE_CUDA_ARCHITECTURES=89 -DPEER_BLACKWELL=ON`.
- **Hardware (main bench box, idle before run):** `AMD EPYC 7443` (24 cores / 48 threads, 4 CCXs), RAM read `108.8 GB/s`; `RTX 4080 SUPER` (`320 W`, `gpu_unlock` on `0000:41:00.0`, PCIe 4.0 x16, H2D `26.3 GB/s`) main + three `RTX 5060 Ti` (`180 W`, PCIe 4.0 x8, H2D `14.1 / 14.1 / 14.2 GB/s`) peers.
- **Command:** `./bin/basalt-bench --model /mnt/2TB/Basalt/models/DeepSeek-V4.1-Flash-1214-STQ-2.250bpw.basalt --fixtures data/bench/deepseek41 --gpu 1,0,2,3 --gpu-mode peer -p 16384,65536 -t conv,struct,prose --seed 1 -o json --logs /tmp/ds41-bench-fa926e913 -- --kv fp8 --ple-io direct` (auto `--max-context 61709`, cold single run, `EXIT=0`).
- **Placement (`0` SSD spill, `316 MiB` VRAM free after load, `23` CPU workers):** main `9`/layer (`3.65 GiB`, `360` slots), peer `102`/layer (`1224` layers 0–11, `1428` layers 12–25, `1428` layers 26–39; `4440` total GPU slots), RAM `282`/layer (`103.8 GiB`). Engine log warning (pre-existing, only at end of `pp65536`): `VRAM expert tier takes back 8 of its 9 slots per layer (3860 MiB free)`.

| Fixture / Metric | `tok/s` (wall) | `ms/w` / `passes/s` | Tokens / Time | Accept % (draft len) | Per-width verify ms / notes |
| :--- | --: | --: | --: | --: | :--- |
| `pp16384` | **`1036.3`** (`1032.6`) | — | `15,435` / `14.89 s` (`16.02 s` wall) | — | 4096-tok ch0–2 `ffn 2436–2698 ms` |
| `pp65536` | **`1288.5`** (`1287.0`) | — | `61,665` / `47.86 s` (`47.91 s` wall) | — | 4096-tok ch0–13 `attn 343–388`, `ffn 2327–2523 ms` |
| `tg conv` | **`39.97`** | `57.45` / `17.41` | `836` / `20.91 s` (`364` win) | `72.7%` (`1.79`) | `W2 43.6`, `W3 49.6`, `W4 58.9`, `mix_v 48.84` |
| `tg struct` | **`80.40`** | `79.88` / `12.52` | `6,461` / `80.36 s` (`1006` win) | `97.7%` (`5.55`) | `W6 67.0`, `W7 75.4`, `W8 83.0`, `mix_v 71.69` |
| `tg prose` | **`33.21`** | `48.90` / `20.45` | `1,200` / `36.13 s` (`739` win) | `53.4%` (`1.17`) | `W2 38.8`, `W3 46.3`, `W4 53.0`, `mix_v 40.00` |
| `TIER final` | — | — | `1,560,071` lookups | `promoted 15,238`, `dropped 2` | `18.2%` VRAM, `70.0%` peer, `5.8%` bus (`53%/55%`), `6.0%` CPU, `0.0%` file |

- **Sanity notes (vs §4 Task 3 Candidate C avg):** token-weighted decode `61.84 tok/s` (`8,497` tok / `137.41 s`). `tg conv` (`57.45` vs `58.35 ms/w`), `tg struct` (`79.88` vs `79.46 ms/w`), and `pp65536` (`1288.5` vs `1263.4 tok/s`, `+2.0%`) match closely. `tg prose` `ms/w` improved (`48.90` vs `50.85 ms/w`, `W3 46.3` identical), while `tok/s` read lower (`33.21` vs `36.07`) solely from shorter draft length/acceptance (`1.17` / `53.4%`). `pp16384` read `-4.5%` below Task 3 ABBA (`1036.3` vs `1084.9 tok/s`), consistent with normal single-run jitter (first 4096-tok chunk `ffn 2698 ms` vs `2489/2436` steady).

### Opt 1: Grouped `MXFP8`/`BF16` `wo_a` Decode Kernel (`59159a080`, 2026-12-25)
- **Root cause:** `wo_a_grouped()` only handled `Q6_K`/`Q5_K`/`Q8_0`, forcing `MXFP8` (`type 46`) `wo_a` (`34.60 MB`/layer) through `8 × T` separate `mx_mmvq_kernel<46, 1>` launches (`grid=(64,1)`), re-reading weights `T` times (`8.24 ms/w` `conv`, `14.11 ms/w` `struct` in `nsys`).
- **Fix:** Extracted `mx_mmvq_stage<TY, CT, GROUPED>` in `src/kernels/cuda/native_mmvq_mx.cu`, exported `native_mxfp8_mmvq_grouped` / `native_bf16_mmvq_grouped` (`grid=(64, 8, ceil(T/8))`), wired types `46`/`30` in `attn_out_grouped.cu`, and extended `attn_out_parity.cpp` with `mxfp8`/`bf16`, width-invariance checks, and `8×T` baselines.
- **Build, parity & microbench (`RTX 4080 SUPER` `sm_89`, `736 GB/s` GDDR6X):** `native_mmvq_mx.cu` `6.81 s`; `cuobjdump` `STACK:0, LOCAL:0` (`REG:63` `<46,1>`, `REG:61` `<30,1>`, `SHARED:4608`); `4/4 ctest` PASS (`ds41_attn_*`, `ds41_q_path_parity`); all 5 types bitwise vs `native_mmvq`, bitwise width-invariant, CPU fp64 ref PASS; exact `32/32` `--diag-tier-frozen` greedy match vs `fa926e913a`.
  - `wo_a mxfp8` (`34.60 MB`): `T=1` `89.32 → 51.83 us` (`667.6 GB/s`, `1.72×`), `T=3` `269.13 → 56.69 us` (`610.4 GB/s`, `4.75×`), `T=8` `713.78 → 60.27 us` (`574.1 GB/s`, `11.84×`). *(Note: `q5_k`/`q6_k` `T=1` exceed `736 GB/s` due to 64 MiB L2 residency; `bf16` `T=1` `158.99 us` / `422.1 GB/s` confirms strided `uint2` bottleneck.)*
- **4-arm ABBA (`A = fa926e913a`, `B = 59159a0800`, order `A1, B1, B2, A2`; main bench box, `4080S 320 W` `gpu_unlock` + `3× 5060 Ti 180 W`, `--gpu 1,0,2,3 --gpu-mode peer -p 16384 -t conv,struct,prose --seed 1 -- --kv fp8 --ple-io direct`, identical `9` main / `102` peer / `282` RAM / `0` SSD, `0` warnings; logs `/tmp/ds41-woa-abba/{A1,B1,B2,A2}`):**

| Metric | A1 | B1 | B2 | A2 | Avg A | Avg B | Delta (B vs A) |
| :--- | --: | --: | --: | --: | --: | --: | --: |
| `pp16384` (`tok/s`) | `1074.6` | `1077.8` | `1079.8` | `1076.8` | `1075.7` | **`1078.8`** | **`+0.29%`** |
| `tg struct` (`tok/s` / `ms/w`) | `80.87 / 79.26` | **`94.60 / 67.89`** | **`93.65 / 68.58`** | `80.53 / 79.59` | `80.70 / 79.43` | **`94.13 / 68.23`** | **`+16.64% / -14.09%`** |
| `tg struct` `p/s` / `W6 / W7 / W8` | `12.62 / 66.4 / 74.8 / 82.7` | **`14.73 / 57.0 / 64.7 / 68.4`** | **`14.58 / 57.8 / 66.3 / 69.3`** | `12.56 / 67.3 / 73.6 / 81.7` | `12.59 / 66.9 / 74.2 / 82.2` | **`14.66 / 57.4 / 65.5 / 68.9`** | **`+16.41% / -14.2% / -11.8% / -16.2%`** |
| `tg conv` (`tok/s` / `ms/w` / `p/s`) | `41.34 / 56.23 / 17.78` | **`42.81 / 54.24 / 18.44`** | **`43.62 / 54.66 / 18.29`** | `39.61 / 55.73 / 17.94` | `40.48 / 55.98 / 17.86` | **`43.21 / 54.45 / 18.37`** | **`+6.76% / -2.73% / +2.80%`** |
| `tg conv` `W2 / W3 / W4` (`ms`) | `41.7 / 48.0 / 54.7` | `41.8 / 45.5 / 51.2` | `41.2 / 45.2 / 50.4` | `42.7 / 48.7 / 56.3` | `42.2 / 48.4 / 55.5` | **`41.5 / 45.3 / 50.8`** | **`-1.79% / -6.25% / -8.50%`** |
| `tg prose` (`tok/s` / `ms/w` / `p/s`) | `36.06 / 50.20 / 19.92` | **`39.32 / 48.51 / 20.62`** | **`39.03 / 47.49 / 21.06`** | `35.64 / 50.57 / 19.77` | `35.85 / 50.38 / 19.85` | **`39.18 / 48.00 / 20.84`** | **`+9.28% / -4.73% / +4.98%`** |
| `tg prose` `W2 / W3 / W4` (`ms`) | `38.0 / 45.4 / 52.2` | **`35.7 / 42.6 / 49.0`** | **`36.4 / 41.4 / 47.8`** | `38.8 / 45.7 / 54.3` | `38.4 / 45.6 / 53.3` | **`36.0 / 42.0 / 48.4`** | **`-6.25% / -7.87% / -9.15%`** |

- *Draft-length note:* `tg struct` ran identical `6,461` tokens (`draft_len 5.57 → 5.51`, `mix_v -15.14%`). `tg conv` (`draft_len 1.87 → 2.13`, `accept 67.8% → 63.5%`) and `tg prose` (`draft_len 1.45 → 1.55`) gained extra `tok/s` beyond per-width verify latency drops (`W3 -6.25%` / `-7.87%`).

### Opt 2: Coalesced `cp.async.cg` `BF16` MMVQ (`d116db153`, 2026-12-25)
- **Root cause:** `mx_mmvq_kernel<30, 1>` read `BF16` `output.weight` (`129,280 × 5,120`, `1.324 GB`, called twice/window in `lm_head` and DSpark `head`) via strided `uint2` `__ldg` across 16 rows separated by `10,240 B`, hitting only `300.1 / 248.0 GB/s` (`T=1 / T=8`, `34–41%` of `736 GB/s` GDDR6X peak) and thrashing L1/L2 (`~10.0–10.4 ms/w` in `nsys`).
- **Fix:** Added bit-exact 2-stage `cp.async.cg` + double-buffered SMEM `mx_bf16_mmvq_stage<CT, GROUPED, EVICT_FIRST>` (`kBf16RowWords = 136` for 16 B alignment and 0-way bank conflicts, `L2::evict_first` for `>= 64 MiB` matrices, compile-time unroll-by-4 via `std::integral_constant<int, S>` so `acc` stays in registers) for 16 B-aligned `CT = 1, 2` in `src/kernels/cuda/native_mmvq_mx.cu`; extended `tests/kernels/mmvq_mx_parity.cu` (`n_in = 160, 320`, 16 B vs 8 B fallback bitwise checks on `[64×320]`/`[64×5120]`, `T = 5` bench).
- **Build, parity & microbench (`RTX 4080 SUPER` `sm_89`, `CUDA_DEVICE_ORDER=PCI_BUS_ID`):** `native_mmvq_mx.cu` `10.15 s`; `cuobjdump` `STACK:0, LOCAL:0` (`sm_89`: `REG:64` `CT=1`, `REG:96` `CT=2`, `SHARED:22016/26624`; `sm_120`: `REG:54/56` `CT=1`, `REG:86/88` `CT=2`); `3/3 ctest` PASS (`mmvq_mx_parity`, `ds41_attn_out_parity`, `ds41_dspark_parity`); exact `32/32` `--diag-tier-frozen` greedy match vs `330209c539`.
  - `BF16 [129280 × 5120]` (L2 cold): `T=1` `4411.6 → 1886.2 us` (`300.1 → 701.8 GB/s`, `2.34×`, **`95.4%` of peak**), `T=5` `1888.3 us` (`701.1 GB/s`), `T=8` `5339.0 → 1898.5 us` (`248.0 → 697.3 GB/s`, `2.81×`, **`94.7%` of peak**). *(Note: synthetic `[1024 × 5120]` `10.5 MB < 64 MiB L2` read `T=1` `18.7 → 19.7 us`, `T=8` `19.5 → 31.7 us`; DeepSeek has no `< 64 MiB` `native_bf16_mmvq` matrix.)*
- **4-arm ABBA (`A = 330209c539`, `B = d116db1538`, order `A1, B1, B2, A2`; main bench box, `4080S 320 W` `gpu_unlock` + `3× 5060 Ti 180 W`, `--gpu 1,0,2,3 --gpu-mode peer -p 16384 -t conv,struct,prose --seed 1 -- --kv fp8 --ple-io direct`, identical `9` main / `102` peer / `282` RAM / `0` SSD, `0` warnings; logs `/tmp/ds41-bf16-abba/{A1,B1,B2,A2}`):**

| Metric | A1 | B1 | B2 | A2 | Avg A | Avg B | Delta (B vs A) |
| :--- | --: | --: | --: | --: | --: | --: | --: |
| `dspark` total / `head` (`ms`) | `7.09 / 5.33` | **`3.90 / 2.13`** | **`3.90 / 2.12`** | `7.09 / 5.32` | `7.09 / 5.33` | **`3.90 / 2.13`** | **`-45.0% / -60.1%`** |
| `pp16384` (`tok/s`) | `1076.1` | `1081.0` | `1076.1` | `1079.4` | `1077.8` | **`1078.6`** | **`+0.08%`** |
| `tg struct` (`tok/s` / `ms/w`) | `93.76 / 68.50` | **`104.38 / 61.35`** | **`103.85 / 61.78`** | `92.58 / 69.30` | `93.17 / 68.90` | **`104.11 / 61.57`** | **`+11.74% / -10.65%`** |
| `tg struct` `p/s` / `W6 / W7 / W8` | `14.60 / 57.5 / 61.7 / 68.0` | **`16.30 / 53.9 / 58.2 / 64.4`** | **`16.19 / 54.1 / 58.3 / 64.8`** | `14.43 / 57.8 / 63.0 / 68.5` | `14.51 / 57.7 / 62.4 / 68.3` | **`16.24 / 54.1 / 58.3 / 64.6`** | **`+11.91% / -6.3% / -6.6% / -5.4%`** |
| `tg conv` (`tok/s` / `ms/w` / `p/s`) | `44.19 / 54.04 / 18.51` | **`50.25 / 47.41 / 21.09`** | **`49.21 / 47.53 / 21.04`** | `43.79 / 53.97 / 18.53` | `43.99 / 54.00 / 18.52` | **`49.73 / 47.47 / 21.07`** | **`+13.05% / -12.10% / +13.76%`** |
| `tg conv` `W2 / W3 / W4` (`ms`) | `40.9 / 44.7 / 50.6` | **`36.8 / 42.3 / 47.0`** | **`38.3 / 42.5 / 47.1`** | `41.1 / 45.7 / 50.6` | `41.0 / 45.2 / 50.6` | **`37.6 / 42.4 / 47.0`** | **`-8.3% / -6.3% / -7.1%`** |
| `tg prose` (`tok/s` / `ms/w` / `p/s`) | `38.94 / 47.19 / 21.19` | **`46.13 / 41.46 / 24.12`** | **`43.00 / 41.31 / 24.21`** | `38.34 / 48.53 / 20.61` | `38.64 / 47.86 / 20.90` | **`44.57 / 41.38 / 24.16`** | **`+15.35% / -13.53% / +15.63%`** |
| `tg prose` `W2 / W3 / W4` (`ms`) | `35.7 / 42.0 / 48.8` | **`32.6 / 38.1 / 42.7`** | **`32.7 / 38.3 / 43.6`** | `36.2 / 42.4 / 48.4` | `36.0 / 42.2 / 48.6` | **`32.6 / 38.2 / 43.2`** | **`-9.2% / -9.5% / -11.2%`** |

- *Sanity note:* `mix_verify_ms` dropped `-4.02 ms` (`struct`), `-3.48 ms` (`conv`), `-3.49 ms` (`prose`) on top of `-3.20 ms` in DSpark `head` — matching the two `output.weight` calls (`-6.5` to `-7.3 ms/w` total). `B1/B2` `tg prose` `tok/s` spread (`46.13` vs `43.00`) tracks `draft_len` (`1.64` vs `1.48`), while `ms/w` (`41.46` / `41.31`) and `p/s` (`24.12` / `24.21`) are tight. Combined Opt 1 + Opt 2 vs `fa926e913`: `conv` `40.0 → 49.7` (`+24.3%`), `struct` `80.4 → 104.1` (`+29.5%`), `prose` `33.2 → 44.6 tok/s` (`+34.3%`).

### Opt 3: Unrolled `PAIR1` Band-Pair + `NWARP=3` + Peer DMA D2H (`28e8731f1..3606c8cd1`, 2026-12-25)
- **Root cause:** `FastPairLaneWin`'s 12-case switch missed 73.0% of GU / 53.5% of DN STQ-2.250 rates (`n = 30, 34, 36, 38`), `n_ff = 2304` (`nb = 18`) fell back to `NWARP = 8` (12/18 unbalanced warps), `v8_dev` lacked band-pair `cp.async`, and peer `scatter_rows_kernel` wrote to mapped host RAM at `2.3–3.7 GB/s` (`2.4–5.2 ms/w` in `nsys`) while uploading all `41 KiB` of `Meta`.
- **Fix:** Unrolled `band_pair_cpasync_{narrow,wide}<KIND>` with preloaded `h[4]` (+ `l[4]`) ahead of `cp_async_wait`, added `NWARP = 3` (`exl3_band_pair.cuh`, `exl3_rows.cuh`, `exl3_launch.cuh`, `exl3_kernels.cu`; fixed `NWARP=3, nc >= 7` writeback loop in `exl3_rows.cuh`), wired `exl3_pair_bands_v8_dev_kernel`, added opt-in contiguous peer DMA D2H (`dma_out`) + compact in-place `Meta` upload (`peer_experts_run.cpp`), and moved `tier_->promote()` right after `jw.raise()` (`ops_kernels_routed.cpp`).
- **Parity & microbench:** `exl3_gpu_parity --bench` PASS (`5060 Ti`: `15×1` `415.6 us / 352 GB/s`, `32×2` `919.4 us / 342 GB/s`, `32×6` `1175.4 us / 268 GB/s`; `4080S`: `15×1` `249.7 us / 585 GB/s`, `32×2` `535.3 us / 588 GB/s`, `32×6` `630.1 us / 500 GB/s`); `ds41_peer_parity` PASS (`0,2` `bitwise same` incl. DMA D2H; `1,0` cross-arch `max_abs 3.73e-09`, `rms_rel 4.17e-07`), `expert_tier_test` / `ds41_prefill_ffn_parity` PASS; `32/32` `--diag-tier-frozen` greedy match vs `d116db1538`. Peer DMA D2H (`5060 Ti`, PCIe 4.0 x8): `13.5–14.1 GB/s` (`3.9–6.0×` vs `scatter128`).
- **4-arm ABBA (`A = d116db1538`, `B = 3606c8cd17`, `A1, B1, B2, A2`; main bench box, `4080S 320 W` `gpu_unlock` + `3× 5060 Ti 180 W`, `--gpu 1,0,2,3 --gpu-mode peer -p 16384 -t conv,struct,prose --seed 1 -- --kv fp8 --ple-io direct`, `9` main / `102` peer / `282` RAM / `0` SSD, `0` warnings; logs `/tmp/ds41-opt3-abba/{A1,B1,B2,A2}`):**

| Metric | A1 | B1 | B2 | A2 | Avg A | Avg B | Delta (B vs A) |
| :--- | --: | --: | --: | --: | --: | --: | --: |
| `pp16384` (`tok/s`) | `1080.1` | `1077.9` | `1054.5` | `1080.1` | `1080.1` | `1066.2` | `-1.29%` |
| `tg struct` (`tok/s` / `ms/w`) | `103.69 / 61.94` | **`120.41 / 53.34`** | **`116.99 / 54.73`** | `103.42 / 61.91` | `103.55 / 61.93` | **`118.70 / 54.04`** | **`+14.63% / -12.74%`** |
| `tg struct` `p/s` / `W6 / W7 / W8` | `16.14 / 53.6 / 60.0 / 65.7` | **`18.75 / 46.3 / 53.0 / 54.0`** | **`18.27 / 47.2 / 49.3 / 54.9`** | `16.15 / 54.5 / 58.4 / 64.7` | `16.15 / 54.1 / 59.2 / 65.2` | **`18.51 / 46.8 / 51.2 / 54.5`** | **`+14.63% / -13.5% / -13.6% / -16.5%`** |
| `tg prose` (`tok/s` / `ms/w` / `p/s`) | `43.97 / 41.60 / 24.04` | `47.15 / 40.59 / 24.64` | `47.07 / 41.38 / 24.16` | `43.00 / 41.06 / 24.35` | `43.48 / 41.33 / 24.20` | **`47.11 / 40.99 / 24.40`** | `+8.34%* / -0.83% / +0.85%` |
| `tg prose` `W2 / W3 / W4` (`ms`) | `33.7 / 39.3 / 45.7` | **`31.0 / 36.9 / 40.5`** | **`32.0 / 36.3 / 45.7`** | `33.1 / 38.7 / 46.1` | `33.4 / 39.0 / 45.9` | **`31.5 / 36.6 / 43.1`** | **`-5.7% / -6.2% / -6.1%`** |
| `tg conv` (`tok/s` / `ms/w` / `p/s`) | `46.90 / 46.15 / 21.67` | `50.62 / 45.68 / 21.89` | `49.07 / 48.68 / 20.54` | `48.32 / 47.74 / 20.95` | `47.61 / 46.95 / 21.31` | `49.85 / 47.18 / 21.21` | `+4.70%* / +0.50% / -0.45%` |
| `tg conv` `W2 / W3 / W4` (`ms`) | `37.3 / 41.8 / 46.8` | `35.3 / 41.3 / 43.7` | `39.1 / 42.6 / 45.6` | `37.8 / 42.8 / 48.6` | `37.6 / 42.3 / 47.7` | `37.2 / 42.0 / 44.7` | `-0.9% / -0.8% / -6.4%` |

- *Sanity note:* `tg struct` (`6,461` tok, `t/w 6.40–6.42`) is a clean `-7.89 ms/w` (`-12.74%`, `W8 -10.7 ms`). On `tg prose`, every fixed width improved `-5.7%..-6.2%`, while `ms/w` stayed near flat because `B1/B2` ran longer drafts (`dlen 1.65/1.71` vs `1.39/1.34`). On `tg conv`, only `W4` gained (`-6.4%`); `W2–W3` moved `-0.8%` because narrow windows are now CPU/`await_fetch`-bound (`tok/s` shifts track `t/w`, incl. `A1` `749` tok `t/w 2.17` vs `Opt2` `829–842` tok `t/w 2.34–2.38`). Cumulative Opt 1+2+3 vs `fa926e913`: `struct` `80.4 → 118.7` (`+47.6%`), `prose` `33.2 → 47.1` (`+41.9%`), `conv` `40.0 → 49.9 tok/s` (`+24.7%`).
