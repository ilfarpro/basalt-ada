# Plan

Scheduled work for `basalt-ada`. Keep short and concise; completed work and benchmark history live in [docs/ada-optimizations.md](docs/ada-optimizations.md).

## Scope

1. **Models & hardware:**
   - Qwen3.8 Flash Next (`UD-Q4_K_XL`, `UD-Q5_K_XL`, `UD-Q6_K_XL`) with Ada Lovelace (`sm_89`) main GPU and Ada/Blackwell peer GPUs.
   - DeepSeek V4.1 Flash (`DeepSeek-V4.1-Flash-1214-STQ-2.250bpw.basalt` from `florian862-art/DeepSeek-V4.1-Flash-1214-STQ-Basalt`) with Ada Lovelace (`sm_89`) main GPU (`--kv fp8`, `dspark`, `--ple-io direct`; vision lower priority) and Ada/Blackwell peer GPUs.
2. **Upstream sync:** Track `upstream/main` with native `sm_89` adaptations.

## Baseline

- **Upstream:** Synced with upstream `v0.8.0` (`bb70ebecd`, 598 commits since `v0.7.3`) on branch `sync/v0.8.0`; pending `sm_89` build and `ctest` verification on `10.128.1.22`.
- **2-GPU perf (`UD-Q4_K_XL`, 4080 SUPER 320 W + 5060 Ti 180 W):** `conv` `126.5 tok/s` (`18.55 ms/w` `ver+dr`), `struct` `271.1 tok/s` (`28.32 ms/w` `ver+dr`), `prose` `122.9 tok/s` (`17.73 ms/w` `ver+dr`), `pp16384` `4531 tok/s`.
- **2-GPU perf (`UD-Q6_K_XL`, 4080 SUPER 320 W + 5060 Ti 180 W, EPYC 7443 110 GB/s RAM, `v0.8.0`):** `conv` `98.5–99.7 tok/s` (`23.2 ms/w`), `struct` `181.4–189.4 tok/s` (`41.1–42.7 ms/w`), `prose` `96.9–99.9 tok/s` (`21.3 ms/w`); `0` SSD spills, 100% 2 MiB huge pages, `CPU-late` = 40–49% of `verify`.
- **Tests (`sm_89` + `5060 Ti` peer):** `-L gpu` green (`CUDA_VISIBLE_DEVICES=0`); peer suite 6/7 green (`window_gemm_two_gpu` skips on mixed CC); `-L cpu` green except `platform_cpu_test` (won't fix) and `pdl_order` (skips on `sm_89`).

## Open work

1. **DeepSeek V4.1 Flash STQ-Trellis (`feat/ds41-stq-trellis`, `DeepSeek-V4.1-Flash-1214-STQ-2.250bpw.basalt`, full audit & results in [docs/ds41-stq-ada-audit.md](docs/ds41-stq-ada-audit.md)):**
   - **Target:** `sm_89` main GPU + Ada (`sm_89`) & Blackwell (`sm_120`) peer GPUs; `--kv fp8`, `dspark`, `--ple-io direct` (vision lower priority).
   - **Status (2026-12-20, verified on `10.128.1.22` `4080 SUPER` + `5060 Ti`):** All 4 `sm_89` blockers implemented & green — clean 110/110 build (`-DCMAKE_CUDA_ARCHITECTURES=89 -DPEER_BLACKWELL=ON -DBASALT_MODELS="qwen4exp;deepseek41"`), `STACK:0/LOCAL:0` (0 spills), **25/25 `ctest` PASS** (incl. `exl3_*`, `stq_pair1_parity`, `ds41_vision_*`, `ds41_dspark_parity`, `ds41_attn_index_parity`), and dual-GPU `ds41_prefill_ffn_parity` PASS (`rms_rel 3.27e-05` / `3.59e-05` across `sm_89` + `sm_120`).
   - **Measured `sm_89` highlights:** `m16n8k32.f32.e4m3` peak `212.6 TFLOP/s` (2.00× `f16` `106.5 TFLOP/s`); `moe_mxfp8` `98.2 TOP/s` `gu+swiglu` / `91.9 TOP/s` `full_layer` (Ada hardware FP22 ~13-bit accumulator, `max_down_mag_err = 4.981e-04`); `indexer Full T=1 n=98304` `46.51 us` (`394.6 GB/s`); `dspark` `782 GB/s` pair-reads.
   - **Next (download at `174G` / `311.1 GiB`):** Run E2E single-GPU + 2-GPU peer (`--kv fp8`, `--ple-io direct`, `dspark`) on `/mnt/2TB/DeepSeek-V4.1-Flash-1214-STQ-Basalt`, validate quality (incl. FP22 `moe_mxfp8` prefill numerics / KLD-100), benchmark `pp`/`tg`, tune bottlenecks, and smoke-test vision.
2. **`UD-Q6_K_XL` 2-GPU decode optimizations (2026-12-19 audit, ranked by impact, lossless):**
   - **Peer cross-layer adaptation & anti-thrash (`peer_experts.cpp`, `tier_balance.hpp`, `tier_rank.hpp`):** Enable class-safe cross-layer peer swaps so cold late layers (`L44–L47`) donate slots to starving early/mid layers (`L0`, `L15–L23`), price CPU-miss cost + isolated `L2` (`5.22 MB` `Q8_0/Q8_0`) in initial `tier_balance`, and add hysteresis/profile tiebreak in `PeerExperts::adapt` to stop steady-state peer copy ping-pong (~1,400 blobs/2 s).
   - **L3/CCX-grouped `ExpertPool` (`mode_ = 9`) + `CpuWarm` L3 prefetch (`pool.cpp`, `expert_resources.cpp`, `cpu_warm.cpp`):** Call `split_by_groups(cpu_l3_groups())` in `qwen4exp`, unblock `CpuWarm` for mixed-blob-size packs (per-layer `bytes`/`down_off` instead of `f.bytes == lay.fmt[0].bytes`), and prefetch top-2..4 predicted next-layer CPU experts into local CCX L3 during the `160–220 µs` inter-layer CPU idle window.
   - **~~AVX2 `Q6_K` `bsums[16]` + non-VNNI `nt == 1` + `Q8_0` `R=1`~~ (done 2026-12-19, [docs/ada-optimizations.md](docs/ada-optimizations.md)):** `q6k_dot` uses `block_q8_K::bsums[16]` + `kq_eval_i256` Half-1 barrier (`1.09–1.43×` 1-thread vs base), non-VNNI `nt == 1` routes winners only (`Q2_K`/`Q6_K`/`Q5_0`/`Q5_1`/`Q8_0`), and `rows_q8_0` switched to `R=1` (`nt=2` `25.7 → 17.3 µs` `-32.8%` on 23-thread cold DRAM; `tg struct` `+2.11% tok/s` / `-2.18% ms/w`, `tg prose` `-1.58% mix_v`; 100-chunk paired KLD lossless `dKLD = -0.000188 ± 0.000710`).
   - **Eliminate synchronous adaptation stalls (`expert_plan.cpp`, `batch.cpp`, `tiers.cpp`):** Move `d->res1` updates from `copy_small` to `dec_moe_table_put`, and make `xq_advance` non-blocking via `cudaEventQuery` to eliminate `24–32 ms` `cudaEventSynchronize` stalls.
   - **Trim CPU-dispatch fixed latency (~45 µs/layer) & optional `dm` PCIe miss-assist at `NT = 6..8` (`dec_moe_glue.cuh`, `expert_dispatch.cpp`, `pool.cpp`):** Copy only tokens with CPU misses, parallelize `Q8_K`/`Q8_0` activation quantization, and evaluate `bus_by_rows` PCIe miss-splitting in `dm` mode for wide `NT = 6..8` windows (`+8.6%` aggregate DDR4+PCIe BW at `NT = 8` on EPYC 7443).
   - **Reclaim unused VRAM headroom (`lifecycle.cpp`, `cache_size.cpp`):** Skip allocating unused `staging_` in `dm` mode and tighten `late_b` (~250 MiB free on GPU 0, ~160 MiB on GPU 1 → ~+40–65 GPU expert slots).
3. **Ada (`sm_89`) main-GPU decode optimizations** (2026-12-11 `nsys` audit on 4080 SUPER; closed: GDN `k_mid`, QSA `dense_tc`, LM head `q80p_vhead`, `gdn_commit_lazy`, `ffn_down_shexp`, `Q8_0` routed `down` `row_dot_80_sub16` — −26.4% kernel / −1.28 ms/w raw on `Q5_K_XL`, hidden off 2-GPU critical path behind peer/CPU).
4. **FP8 HC decode/prefill (`hc_fp8_mix.cu`, `fp8_gemm.cu`):** Gated `#if BASALT_CUDA_CC >= 120` (Ada uses native `hc8` int8 and refuses FP8 HC packs). Decide whether `hc8` is the end state for Ada or build a native `e4m3 mma m16n8k32` path (only affects 2048-wide `A3B` packs; Flash Next uses `hc8`).
5. **Deferred:** Multi-chunk cache-plan width alignment (remainder of `hc_down` width-invariance; low priority vs decode speedups).

## Standing decisions & `sm_89` gates

- **`platform_cpu_test` (won't fix):** Hybrid i7-14700KF reports uniform `cpu_capacity = 1024`; upstream reverted `26297440` → `d328c901` for performance.
- **`ldmatrix` / `qsa_* cp.async` `"memory"` clobbers (do not land):** Only `hc_fused.cu` broke (fixed via `ldsm_x4`); ~10 other `asm volatile` sites in `src/` lack `"memory"` clobbers. Owner decision 2026-12-09: leave untouched unless a bug manifests.
- **Designed gates / skips:**
  - `sm_120`-only (`fp8_gemm.cu`, `hc_fp8_mix.cu`, NVFP4 `moe_fp4.cu`, FP8 HC pack load) stay `#if BASALT_CUDA_CC >= 120` (skip with 77).
  - Cluster-only (`dec_gdn_parity` 32-row tree, `gdn_head_split_parity`, `pdl_order`) stay guarded/skipped below `sm_90`.
  - `window_gemm_two_gpu` skips on mixed-CC setups (`4080 SUPER` + `5060 Ti`).

## Test-box & harness rules (`10.128.1.22`, SSH key `~/.ssh/ai-pc`)

- **Host DRAM fault (2026-12-06):** Memtest86 failed test #13, causing rare non-repeating bit-flips in large D2H/host-compare tests and page-locked expert arenas. Always rerun a cold failure once before triaging.
- **GPU unlock:** 4080 SUPER boots with `gpu-unlock-ada` (BF16/FP16→FP32 tensor issue 2.00× stock; INT8/dp4a/scalar unchanged).
- **Harness:**
  - Run single-card GPU `ctest` with `CUDA_VISIBLE_DEVICES=0` while the 5060 Ti hosts a live serve; serve pytest needs port 8080 free.
  - Rebuild standalone parity binaries (`hc_fused_parity`, `mid_chain_parity`, `mid_chain_hold`) explicitly alongside `basalt` before `ctest`.
  - Use a separate `--logs` directory per A/B arm and verify commit stamps in `bench.json` / `engine.log`.
