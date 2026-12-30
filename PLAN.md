# Plan

Scheduled work for `basalt-ada`. Keep short and concise; completed work and every benchmark number live in [docs/ada-optimizations.md](docs/ada-optimizations.md) (Qwen3.8 Flash Next) and [docs/ds41-stq-ada-audit.md](docs/ds41-stq-ada-audit.md) + [docs/ds41-stq-ada-optimizations.md](docs/ds41-stq-ada-optimizations.md) (DeepSeek V4.1 Flash).

## Scope

1. **Models & hardware:**
   - Qwen3.8 Flash Next (`UD-Q4_K_XL`, `UD-Q5_K_XL`, `UD-Q6_K_XL`) with Ada Lovelace (`sm_89`) main GPU and Ada/Blackwell peer GPUs.
   - DeepSeek V4.1 Flash (`DeepSeek-V4.1-Flash-1214-STQ-2.250bpw.basalt` from `florian862-art/DeepSeek-V4.1-Flash-1214-STQ-Basalt`) with Ada (`sm_89`) main GPU (`--kv fp8`, `dspark`, `--ple-io direct`; vision lower priority) and Ada/Blackwell peer GPUs.
2. **Upstream sync:** Track `upstream/main` with native `sm_89` adaptations.

## Baseline

- **Upstream:** `v0.8.0` (`bb70ebecd`, 598 commits since `v0.7.3`) merged into `main` (`84df8253e`, PR #4); the `sm_89` suites are green on it (see Tests below). Clean sync branch `sync/v0.9.0-clean` merges upstream tag `v0.9.0` (`e013a79b3`) onto `origin/main` (`a232dbb77`, including PR #14 and PR #15), preserving fork optimizations and resolving all audited `--ours` / kernel / STQ / `sm_89` issues; not pushed/merged yet (needs `nvcc` build + `ctest` on an `sm_89` box). `upstream/main` has moved on — next sync after validating `v0.9.0`.
- **2-GPU baseline (`5e27805f6`, EPYC 7443 8-ch `109.3 GB/s` RAM, 4080 SUPER `320 W` + 5060 Ti `180 W`, `--kv int8 --max-context 204800`, `-p 16384 -t conv,struct,prose -r 2 --seed 7`):**
  - `UD-Q4_K_XL` (`3061` main + `5117` peer = `8178` GPU / `33%`, `0` SSD): `pp16384` `4739 tok/s` (`4510 / 4957`), `conv` `134.3 tok/s` (`18.31 ms/w`), `struct` `277.1 tok/s` (`27.97 ms/w`, `T8 24.02 ms`), `prose` `127.9 tok/s` (`17.37 ms/w`).
  - `UD-Q6_K_XL` (`2134` main + `3582` peer = `5716` GPU / `23%`, `0` SSD): `pp16384` `3526 tok/s` (`3422 / 3630`), `conv` `103.6 tok/s` (`22.39 ms/w`), `struct` `184.3 tok/s` (`42.00 ms/w`, `T8 38.17 ms`), `prose` `103.3 tok/s` (`20.85 ms/w`).
- **3-GPU last measured numbers (main bench box, `4080 SUPER` `320 W` `gpu_unlock` + `2× 5060 Ti` `180 W`, `--gpu 1,0,2 --gpu-mode peer --kv int8 --max-context 204800`, `-t conv,struct,prose -r 2 --seed 7`):** measured at `c08975db3` (L3/CCX + `CpuWarm` + cross-layer-peer); full 4-arm ABBA in [docs/ada-optimizations.md § L3/CCX `ExpertPool`…](docs/ada-optimizations.md).
  - `UD-Q4_K_XL` (`3072+5108+5160=13340` GPU / `32.8 GiB` RAM, `0` SSD): `pp16384` `4711 tok/s`, `conv` `151.2 tok/s` (`16.52 ms/w`, `60.6 p/s`), `struct` `313.4 tok/s` (`24.30 ms/w`, `41.2 p/s`, `T8 22.19 ms`, `gap 2.14`), `prose` `136.6 tok/s` (`15.82 ms/w`, `63.2 p/s`).
  - `UD-Q6_K_XL` (`2132+3580+3626=9338` GPU / `63.1 GiB` RAM, `0` SSD): `pp16384` `3514 tok/s`, `conv` `125.4 tok/s` (`17.91 ms/w`, `55.8 p/s`), `struct` `263.3 tok/s` (`29.05 ms/w`, `34.4 p/s`, `T8 26.84 ms`, `gap 2.17`), `prose` `121.5 tok/s` (`17.62 ms/w`, `56.8 p/s`).
- **4-GPU DeepSeek V4.1 Flash STQ-2.250bpw last measured numbers (`d74c42d56` + tests `c0595f434`, main bench box, `4080 SUPER` `320 W` `gpu_unlock` + `3× 5060 Ti` `180 W`, RAM `108.8 GB/s`, `--gpu 1,0,2,3 --gpu-mode peer --kv fp8 --ple-io direct`, `-p 16384 -t conv,struct,prose --seed 1`, `pp65536` from `fa926e913`):** full 4-arm ABBAs (Opt 1–5) in [docs/ds41-stq-ada-optimizations.md](docs/ds41-stq-ada-optimizations.md).
  - `STQ-2.250bpw` (`9` main + `102` peer = `4440` GPU slots, `282/layer` / `103.8 GiB` RAM, `0` SSD): `pp16384` `1079.0 tok/s`, `pp65536` `1288.5 tok/s`, `conv` `55.6 tok/s` (`39.24 ms/w`), `struct` `126.4 tok/s` (`50.77 ms/w`), `prose` `52.8 tok/s` (`34.13 ms/w`).
- **Tests (`sm_89` + `5060 Ti` peer, last recorded run):** `-L gpu` green (`CUDA_VISIBLE_DEVICES=0`); peer suite 6/7 green (`window_gemm_two_gpu` skips on mixed CC); `-L cpu` green except `platform_cpu_test` (won't fix) and `pdl_order` (skips on `sm_89`).
- **Post-baseline:** branch `perf/qwen4exp-multi-peer-prefill` (`5015d13b2`) lands multi-peer Qwen3.8 MMQ prefill with BF16 host reduction (`UD-Q6_K_XL` 4-GPU ABBA vs `7c65450ec`: `pp16384` `3434.9 → 4517.1 tok/s` `+31.5%`, `pp65536` `3198.0 → 5094.2 tok/s` `+59.3%`, `--prefill 6656` `1528.7 → 3045.9 tok/s` `+99.2%`, `tg struct` `−0.10%`; [docs/ada-optimizations.md](docs/ada-optimizations.md)). Earlier `0dfb74cb8` (per-layer peer fill) still lacks an isolated end-to-end number.

## Open work

1. **Qwen3.8 Flash Next decode on the 3-GPU peer tier** (from the 2026-12-19 `UD-Q6_K_XL` audit, ranked, lossless):
   - **Make `xq_advance` non-blocking** (`batch.cpp`, `tiers.cpp`): `dec_moe_res_put` restores already landed (`5e27805f6`); remaining work is `cudaEventQuery` instead of `cudaEventSynchronize` to remove the `24–32 ms` stalls.
   - **Trim CPU-dispatch fixed latency (~`45 µs`/layer) & optional `dm` PCIe miss-assist at `NT = 6..8`** (`dec_moe_glue.cuh`, `expert_dispatch.cpp`, `pool.cpp`): copy only CPU-miss tokens, parallelize `Q8_K`/`Q8_0` activation quantization, evaluate `bus_by_rows` miss-splitting (`+8.6%` aggregate DDR4+PCIe BW at `NT = 8` on EPYC 7443).
   - **Reclaim unused VRAM headroom** (`lifecycle.cpp`): `late_bytes` / elastic-KV over-reservation is fixed. `0dfb74cb8` now fills peer cards per layer up to their cap instead of uniform homes, so its end-to-end gain over the 2026-12-19 audit (`~160 MiB` free on GPU 1) is still unmeasured. Remaining: skip unused `staging_` in `dm` mode.
2. **DeepSeek V4.1 Flash STQ on `sm_89`** — bring-up and the four tier/prefill optimizations are merged (PR #5); compact v8 peer adaptation and Opt 1–5 landed on 2026-12-25; Opt 6 (Stage 1), Opt 7 (Stage 2: all-3-peer STQ prefill, `cap=8192`, cross-layer H2D prefetch, `T=64..512` CPU offload, persistent shared pinned host staging), and Opt 8 (`31e99fbc7`: deferred `stq_pre_blobs_`, overlapped `stq_h_x_` D2H, `d_out_[1]` + link-ratio non-P2P reduce gating) landed on branch `perf/ds41-stq-prefill` (`pp16384` `2371.5 tok/s`, 2-slot 262k cold `pp65536` `2866.6 tok/s`, zero decode regression; [docs/ds41-stq-ada-optimizations.md](docs/ds41-stq-ada-optimizations.md)). Remaining follow-ups:
   - **`moe_mxfp8` at ~`46%` of the `212.6 TFLOP/s` FP8 peak:** check occupancy / tile scheduling if real-pack prefill proves compute-bound; KLD-100 vs BF16 is **not** claimed — no BF16 DeepSeek `.kld` reference exists yet (only the `32/32` `--kv fp8` vs `--kv fp16` greedy match), so produce one before claiming numerical parity.
   - **`mqa_tc` slower than scalar at small `T`** (`57.9 µs` vs `12.1 µs` at `T=1`, `58.0` vs `22.2` at `T=4`): the parity bench still covers only small `T`; real-pack prefill is now measured (`attn 343–388 ms` per 4096-token chunk at `pp65536`) but without a `mqa_tc` vs scalar comparison at `T >= 64`. Measure it, then fix or gate the TC path.
   - **Vision (lower priority):** end-to-end image path; `basalt-vision` CLI accepts only `qwen3vl_merger`, not `deepseek41v`.
3. **FP8 HC decode/prefill (`hc_fp8_mix.cu`, `fp8_gemm.cu`):** gated `#if BASALT_CUDA_CC >= 120` (Ada uses native `hc8` int8 and refuses FP8 HC packs). Decide whether `hc8` is the end state for Ada or build a native `e4m3 mma m16n8k32` path (only affects 2048-wide `A3B` packs; Flash Next uses `hc8`).
4. **Deferred:** multi-chunk cache-plan width alignment (remainder of `hc_down` width-invariance; low priority vs decode speedups).

**Closed tracks — do not re-propose without new measurements** (Qwen: [docs/ada-optimizations.md](docs/ada-optimizations.md); DeepSeek: [docs/ds41-stq-ada-optimizations.md](docs/ds41-stq-ada-optimizations.md)): Ada main-GPU decode kernels from the 2026-12-11 `nsys` audit (GDN `k_mid`, QSA `dense_tc`, LM head `q80p_vhead`, `gdn_commit_lazy`, `ffn_down_shexp`, `Q8_0` routed `down` `row_dot_80_sub16`); AVX2 `Q6_K` `bsums[16]` + non-VNNI `nt == 1` + `Q8_0` `R=1`; peer cross-layer adaptation, `prof_rank` tiebreak and hysteresis anti-thrash; 3+ GPU adaptation, `SwapRanker::across` / async `rank_ahead`, async `cudaGraphLaunch`; initial `tier_balance` CPU-miss / `L_8 + SwapPQ` + isolated-class `L2` lag-promo re-balancing (rejected on `UD-Q6_K_XL` ABBA: `tb_q6` `struct +0.40%`, `tb2_q6` `struct +0.39%`); DeepSeek STQ async NVMe ring prefetch, non-evicting `fetch_scratch`, file-mode `promote()`, CPU STQ AVX2 + L3/CCX `ExpertPool`, compact v8 peer adaptation (4-GPU), post-Opt-5 GPU 0/Peer/CPU bus-fetch rebalancing (Opt A: oracle `<= 0.75/0.36 ms/w`), and `exl3_pair_bands_v8_kernel` `BandPairWarpSmem` union + `K1_ONLY`/`NARROW_ONLY` specialization (Opt C: reverted on neutral ABBA `conv -0.09 / struct -0.13 / prose +1.19 ms/w`; `5060 Ti` already at `94.8%` DRAM peak on `n=42` / PAIR1 ALU decode ceiling on `n=30..36`).

## Standing decisions & `sm_89` gates

- **`platform_cpu_test` (won't fix):** Hybrid i7-14700KF reports uniform `cpu_capacity = 1024`; upstream reverted `26297440` → `d328c901` for performance.
- **`ldmatrix` / `qsa_* cp.async` `"memory"` clobbers (do not land):** Only `hc_fused.cu` broke (fixed via `ldsm_x4`); ~10 other `asm volatile` sites in `src/` lack `"memory"` clobbers. Owner decision 2026-12-09: leave untouched unless a bug manifests.
- **Designed gates / skips:** `sm_120`-only paths (`fp8_gemm.cu`, `hc_fp8_mix.cu`, NVFP4 `moe_fp4.cu`, FP8 HC pack load) stay `#if BASALT_CUDA_CC >= 120` (skip with 77); cluster-only paths (`dec_gdn_parity` 32-row tree, `gdn_head_split_parity`, `pdl_order`) stay guarded/skipped below `sm_90`; `window_gemm_two_gpu` skips on mixed-CC setups.

## Harness rules

  - Run single-card GPU `ctest` with `CUDA_VISIBLE_DEVICES=0` while a peer card hosts a live serve; serve pytest needs port 8080 free.
  - Rebuild standalone parity binaries (`hc_fused_parity`, `mid_chain_parity`, `mid_chain_hold`) explicitly alongside `basalt` before `ctest`.
  - Use a separate `--logs` directory per A/B arm and verify commit stamps in `bench.json` / `engine.log`; a stamp that does not resolve to an object in this repo invalidates the arm.
