# Plan

This file holds the current plan of scheduled work for `basalt-ada`. Read it before picking up a task and keep it short and concise. Detailed benchmark history lives in [docs/ada-optimizations.md](docs/ada-optimizations.md).

## Current scope

1. **Model support:** Qwen3.8 Flash Next (`UD-Q4_K_XL`, `UD-Q5_K_XL`, `UD-Q6_K_XL`). Ada Lovelace (`sm_89`) GPU as main; peer GPU support for both Ada and Blackwell.
2. **Upstream sync:** Keep up to date with `upstream/main` by adapting and synchronizing changes natively for `sm_89`.

## Sync & test baseline

- **Upstream sync:** `merge-upstream-2026-12-08b` is synced with `upstream/main` through `4d6b72839` (post-`v0.7.1`). Safety tags: `pre-sync-2026-12-06`, `pre-merge-main-2026-12-08`.
- **Test status (RTX 4080 SUPER, `sm_89`):**
  - Full `-L gpu` suite (`CUDA_VISIBLE_DEVICES=0`): green (0 code reds; designed skips only).
  - Peer suite (`4080 SUPER` + `5060 Ti`): 6/7 green (`window_gemm_two_gpu` skips by design on mixed CC).
  - `hc_fused_parity` + `mid_chain*`: **5/5 green** (bitwise, `output projection in the chain` covered for Flash-Next and A3B).
  - `-L cpu`: `platform_cpu_test` alone red (won't fix, see below); `pdl_order` skips on `sm_89`.

## Open adaptation work

1. **Multi-GPU peer decode & Ada (`sm_89`) decode optimizations (current 2-GPU `UD-Q4_K_XL` on 4080 SUPER 320 W + 5060 Ti 180 W after dedicated K-quant peer: `conv` `120.4`, `struct` `255.9`, `prose` `119.1`, `pp16384` `4530`):**
   - **1b. `L0` CPU-late spike (dedicated K-quant `dm_peer_kernel` landed 2026-12-10; see [docs/ada-optimizations.md](docs/ada-optimizations.md)):**
     - **Next — Async `ple_early` + `post_launch` (`execution.cpp`):** `L0` `CPU-late` spike (+260 µs over `L1`) is caused by `take_post_launch()` and `ple_early` `gather_batch()` (~228–230 µs NVMe reads) running synchronously after `cudaGraphLaunch` and before `run_serve()`.
   - **1c. Ada (`sm_89`) main-GPU decode stage audit (`13–21 ms/w` CUDA0 floor):** With peer active, CUDA0 own work (`~13.0–14.5 ms` at `T≈3`, `~19.5–21.5 ms` at `T≈8`) is `60–74%` of each verify window (`~4.7 GB` dense + `hc8` + `Q8_0` LM head ≈ `7.5–8.5 ms` GDDR6X floor, plus CUDA0 experts, QSA, shared expert, combine).
     - Capture a clean per-stage GPU breakdown on 4080 SUPER (`dense_tc` QSA, QSA attention, shared expert, `Q8_0` LM head, `combine`, `MTP` draft) against the `736 GB/s` GDDR6X limit, and optimize only stages with proven headroom (parity + ABBA gated).
2. **FP8 HC decode/prefill chain (`hc_fp8_mix.cu` + `fp8_gemm.cu`):**
   - Both units are `#if BASALT_CUDA_CC >= 120`; Ada falls back to native `hc8` int8 copies (and refuses FP8 HC packs at load).
   - **Next:** Decide whether `hc8` is the end state for Ada or build a native `e4m3 mma m16n8k32` design (only affects 2048-wide `A3B` packs; Flash Next uses `hc8`).
3. **Deferred / low priority:**
   - **Multi-chunk cache-plan width alignment:** Remainder of `hc_down` width-invariance work; deferred due to diminishing returns vs decode speedups.

## Standing decisions & active `sm_89` gates

- **`platform_cpu_test` (won't fix):** Hybrid i7-14700KF publishes uniform `cpu_capacity = 1024`; upstream reverted `26297440` → `d328c901` for performance.
- **Tree-wide `ldmatrix` / `qsa_* cp.async` `"memory"` clobber hazard (record only, do not land):** Only `hc_fused.cu` broke (non-volatile, fixed via `ldsm_x4`); ~10 other `asm volatile` sites in `src/` lack `"memory"` clobbers. Owner decision 2026-12-09: leave untouched unless a bug manifests.
- **Designed `sm_89` gates / skips:**
  - `sm_120`-only units (`fp8_gemm.cu`, `hc_fp8_mix.cu`, NVFP4 `moe_fp4.cu`, FP8 HC pack load) stay gated `#if BASALT_CUDA_CC >= 120` (tests skip with 77).
  - Cluster-only paths (`dec_gdn_parity` 32-row tree, `gdn_head_split_parity`, `pdl_order`) stay guarded/skipped below `sm_90`.
  - `window_gemm_two_gpu` skips on mixed-CC setups (`4080 SUPER` + `5060 Ti`).

## Test-box health & harness rules (`10.128.1.23`)

- **Host DRAM fault (confirmed 2026-12-06):** Memtest86 failed hammering test #13. Causes rare non-repeating bit-flips in large D2H/host-compare tests (`dec_commit_finisher`, `kv_stream_parity`, random cold suite reds) and page-locked expert arena flips. **Rule:** always rerun a cold failure once before triaging; revisit transient host-compare reds only after RAM passes memtest.
- **GPU unlock note:** The 4080 SUPER boots with `gpu-unlock-ada` (BF16/FP16→FP32 tensor issue 2.00× stock; INT8/dp4a/scalar unchanged). TFLOP/s ceilings from this box reflect the unlocked boot.
- **Harness hygiene:**
  - Run single-card GPU `ctest` with `CUDA_VISIBLE_DEVICES=0` when the 5060 Ti hosts a live serve (avoids OOM on device 1); serve pytest needs port 8080 free.
  - Standalone parity binaries (`hc_fused_parity`, `mid_chain_parity`, `mid_chain_hold`) compile their own copies of `.cu` files — rebuild those targets explicitly alongside `basalt` before running `ctest`.
  - Use a separate `--logs` directory per A/B arm and verify commit stamps from `bench.json` / `engine.log`.
