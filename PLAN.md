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

1. **Multi-GPU peer decode & Ada (`sm_89`) decode optimizations (current 2-GPU `UD-Q4_K_XL` on 4080 SUPER 320 W + 5060 Ti 180 W after 1c-1: `conv` `126.8 / 19.44 ms/w`, `struct` `268.2 / 24.67 ms` `mix_verify`, `prose` `122.0 / 18.07 ms/w`, `pp16384` `4528`):**
   - **1b. `L0` `CPU-late` spike — DONE (2026-12-11; see [docs/ada-optimizations.md](docs/ada-optimizations.md)):** Dedicated K-quant `dm_peer_kernel` + async `ple_early`/`post_launch` (`JobRunner`) + native quantized `ple_key` on `ple_side` (`L0` wait `−194 µs`, fixed-`T` verify `−0.15` to `−0.17 ms/w` across `conv`/`struct`/`prose`).
   - **1c. Ada (`sm_89`) main-GPU decode optimizations (nsys audit complete 2026-12-11 on 4080 SUPER 320 W, `736 GB/s` peak):**
     - **Closed (at HW limit):** GDN `k_mid` (`638–684 GB/s`, 87–93%), QSA `dense_tc` (`640–747 GB/s`, 87–100%+ L2), LM head `q80p_vhead` (`687–695 GB/s`, 93–95%), `gdn_commit_lazy` (`0.13–0.15 ms` exposed, helps L2).
     - **1c-1. `hc_fused` (`hc_fused.cu`) — DONE (2026-12-11; see [docs/ada-optimizations.md](docs/ada-optimizations.md)):** Native `sm_89` `split_f16` + `mma_f16` `cn_dot_mma` / `cn_dot_inj_mma` (padded `CN_WSTR` & `CN_XSTR4`), 80-SM 1-wave fit (`CN_ND = 80` with folded `w_inject`, `NRT = 79`), coalesced `hc_up_cp`. `nsys` `hc_fused_kernel<8>` `50.79 → 40.40 µs/call` (`−1.01 ms/w`); 2-GPU ABBA `struct` **`+5.18%` (`255.0 → 268.2 tok/s`, fixed-`T=8` verify `−1.370 ms`)**, `conv` **`+2.63%` (`mix_verify −0.792 ms`)**, `prose` **`+2.91%` (`mix_verify −0.294 ms`)**, `pp16384` flat.
     - **1c-2. `ffn_down_shexp` (`native_mmvq.cu`, `3.28 ms/w` raw at `T=8`, 1280 blocks):** Support `nb = 20 < 32` (`n_in = 640`, `Q8_0`) in `native_q80_mma_kernel` (`160` blocks, ~8–10 µs) to eliminate 1,280-block contention with `dm_glue_gu1` (~0.4–0.9 ms/w at `T=8`).
     - **1c-3. Post-verify GPU idle (`1.13 ms/w` `struct`, `0.70 ms/w` `prose`):** A/B per-step MTP graphs vs `sm_89` conditional graph (`164.5 µs` launch + `70.6 µs`/IF-node = `421 µs` in `struct`), and trim/overlap the `176 µs` ~100× `cudaMemcpyAsync` burst between last MTP step and next verify (~0.4–0.7 ms/w `struct`, ~0.2–0.4 ms/w `prose`).
     - **1c-4. `Q8_0` routed `down` (`iq_kernels.cu`, `TD == 8`, `n_ff = 640`):** Add 8-lane sub-warp `kDown80` (`32 rows/block`, `gridX = 80` vs current `320`) for `native_down_multi_kernel<8>` (~0.20–0.25 ms/w on `Q4_K_XL`, ~2.0–2.5 ms/w on `Q5_K_XL`/`Q6_K_XL`).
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
