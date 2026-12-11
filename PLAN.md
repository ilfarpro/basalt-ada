# Plan

Scheduled work for `basalt-ada`. Keep short and concise; completed work and benchmark history live in [docs/ada-optimizations.md](docs/ada-optimizations.md).

## Scope

1. **Models & hardware:** Qwen3.8 Flash Next (`UD-Q4_K_XL`, `UD-Q5_K_XL`, `UD-Q6_K_XL`) with Ada Lovelace (`sm_89`) main GPU and Ada/Blackwell peer GPUs.
2. **Upstream sync:** Track `upstream/main` with native `sm_89` adaptations.

## Baseline

- **Upstream:** Synced with `upstream/main` through `4d6b72839` (post-`v0.7.1`).
- **2-GPU perf (`UD-Q4_K_XL`, 4080 SUPER 320 W + 5060 Ti 180 W):** `conv` `126.5 tok/s` (`18.55 ms/w` `ver+dr`), `struct` `271.1 tok/s` (`28.32 ms/w` `ver+dr`), `prose` `122.9 tok/s` (`17.73 ms/w` `ver+dr`), `pp16384` `4531 tok/s`.
- **Tests (`sm_89` + `5060 Ti` peer):** `-L gpu` green (`CUDA_VISIBLE_DEVICES=0`); peer suite 6/7 green (`window_gemm_two_gpu` skips on mixed CC); `-L cpu` green except `platform_cpu_test` (won't fix) and `pdl_order` (skips on `sm_89`).

## Open work

1. **Ada (`sm_89`) main-GPU decode optimizations** (2026-12-11 `nsys` audit on 4080 SUPER; already at HW limit: GDN `k_mid`, QSA `dense_tc`, LM head `q80p_vhead`, `gdn_commit_lazy`):
   - **`ffn_down_shexp` (`native_mmvq.cu`, `3.28 ms/w` raw at `T=8`, 1280 blocks):** Support `nb = 20 < 32` (`n_in = 640`, `Q8_0`) in `native_q80_mma_kernel` (`160` blocks, ~8–10 µs) to eliminate 1,280-block contention with `dm_glue_gu1` (~0.4–0.9 ms/w at `T=8`).
   - **`Q8_0` routed `down` (`iq_kernels.cu`, `TD == 8`, `n_ff = 640`):** Add 8-lane sub-warp `kDown80` (`32 rows/block`, `gridX = 80` vs current `320`) for `native_down_multi_kernel<8>` (~0.20–0.25 ms/w on `Q4_K_XL`, ~2.0–2.5 ms/w on `Q5_K_XL`/`Q6_K_XL`).
2. **FP8 HC decode/prefill (`hc_fp8_mix.cu`, `fp8_gemm.cu`):** Gated `#if BASALT_CUDA_CC >= 120` (Ada uses native `hc8` int8 and refuses FP8 HC packs). Decide whether `hc8` is the end state for Ada or build a native `e4m3 mma m16n8k32` path (only affects 2048-wide `A3B` packs; Flash Next uses `hc8`).
3. **Deferred:** Multi-chunk cache-plan width alignment (remainder of `hc_down` width-invariance; low priority vs decode speedups).

## Standing decisions & `sm_89` gates

- **`platform_cpu_test` (won't fix):** Hybrid i7-14700KF reports uniform `cpu_capacity = 1024`; upstream reverted `26297440` → `d328c901` for performance.
- **`ldmatrix` / `qsa_* cp.async` `"memory"` clobbers (do not land):** Only `hc_fused.cu` broke (fixed via `ldsm_x4`); ~10 other `asm volatile` sites in `src/` lack `"memory"` clobbers. Owner decision 2026-12-09: leave untouched unless a bug manifests.
- **Designed gates / skips:**
  - `sm_120`-only (`fp8_gemm.cu`, `hc_fp8_mix.cu`, NVFP4 `moe_fp4.cu`, FP8 HC pack load) stay `#if BASALT_CUDA_CC >= 120` (skip with 77).
  - Cluster-only (`dec_gdn_parity` 32-row tree, `gdn_head_split_parity`, `pdl_order`) stay guarded/skipped below `sm_90`.
  - `window_gemm_two_gpu` skips on mixed-CC setups (`4080 SUPER` + `5060 Ti`).

## Test-box & harness rules (`10.128.1.23`)

- **Host DRAM fault (2026-12-06):** Memtest86 failed test #13, causing rare non-repeating bit-flips in large D2H/host-compare tests and page-locked expert arenas. Always rerun a cold failure once before triaging.
- **GPU unlock:** 4080 SUPER boots with `gpu-unlock-ada` (BF16/FP16→FP32 tensor issue 2.00× stock; INT8/dp4a/scalar unchanged).
- **Harness:**
  - Run single-card GPU `ctest` with `CUDA_VISIBLE_DEVICES=0` while the 5060 Ti hosts a live serve; serve pytest needs port 8080 free.
  - Rebuild standalone parity binaries (`hc_fused_parity`, `mid_chain_parity`, `mid_chain_hold`) explicitly alongside `basalt` before `ctest`.
  - Use a separate `--logs` directory per A/B arm and verify commit stamps in `bench.json` / `engine.log`.
