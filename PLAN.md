# Plan

Scheduled work for `basalt-ada`. Keep short and concise; completed work and benchmark history live in [docs/ada-optimizations.md](docs/ada-optimizations.md).

## Scope

1. **Models & hardware:**
   - Qwen3.8 Flash Next (`UD-Q4_K_XL`, `UD-Q5_K_XL`, `UD-Q6_K_XL`) with Ada Lovelace (`sm_89`) main GPU and Ada/Blackwell peer GPUs.
   - DeepSeek V4.1 Flash (`DeepSeek-V4.1-Flash-1214-STQ-2.250bpw.basalt` from `florian862-art/DeepSeek-V4.1-Flash-1214-STQ-Basalt`) with Ada Lovelace (`sm_89`) main GPU (`--kv fp8`, `dspark`, `--ple-io direct`; vision lower priority) and Ada/Blackwell peer GPUs.
2. **Upstream sync:** Track `upstream/main` with native `sm_89` adaptations.

## Baseline

- **Upstream:** Synced with upstream `v0.8.0` (`bb70ebecd`, 598 commits since `v0.7.3`) on branch `sync/v0.8.0`; pending `sm_89` build and `ctest` verification on `10.128.1.22`.
- **2-GPU baseline (`5e27805f6`, EPYC 7443 8-ch `109.3 GB/s` RAM, 4080 SUPER `320 W` + 5060 Ti `180 W`, `--kv int8 --max-context 204800`, `-p 16384 -t conv,struct,prose -r 2 --seed 7`):**
  - `UD-Q4_K_XL` (`3061` main + `5117` peer = `8178` GPU / `33%`, `0` SSD): `pp16384` `4739 tok/s` (`4510 / 4957`), `conv` `134.3 tok/s` (`18.31 ms/w`), `struct` `277.1 tok/s` (`27.97 ms/w`, `T8 24.02 ms`), `prose` `127.9 tok/s` (`17.37 ms/w`).
  - `UD-Q6_K_XL` (`2134` main + `3582` peer = `5716` GPU / `23%`, `0` SSD): `pp16384` `3526 tok/s` (`3422 / 3630`), `conv` `103.6 tok/s` (`22.39 ms/w`), `struct` `184.3 tok/s` (`42.00 ms/w`, `T8 38.17 ms`), `prose` `103.3 tok/s` (`20.85 ms/w`).
- **3-GPU unlocked baseline (`c08975db3`, `10.128.1.23`, `4080 SUPER` `320 W` `gpu_unlock` + `2× 5060 Ti` `180 W`, `--gpu 1,0,2 --gpu-mode peer --kv int8 --max-context 204800`, `-t conv,struct,prose -r 2 --seed 7`, `feece3bf3 → c08975db3` in [docs/ada-optimizations.md](docs/ada-optimizations.md)):**
  - `UD-Q4_K_XL` (`3072+5108+5160=13340` GPU / `32.8 GiB` RAM, `0` SSD): `pp16384` `4711 tok/s`, `conv` `151.2 tok/s` (`16.52 ms/w`, `60.6 p/s`), `struct` `313.4 tok/s` (`24.30 ms/w`, `41.2 p/s`, `T8 22.19 ms`, `gap 2.14`), `prose` `136.6 tok/s` (`15.82 ms/w`, `63.2 p/s`).
  - `UD-Q6_K_XL` (`2132+3580+3626=9338` GPU / `63.1 GiB` RAM, `0` SSD): `pp16384` `3514 tok/s`, `conv` `125.4 tok/s` (`17.91 ms/w`, `55.8 p/s`), `struct` `263.3 tok/s` (`29.05 ms/w`, `34.4 p/s`, `T8 26.84 ms`, `gap 2.17`), `prose` `121.5 tok/s` (`17.62 ms/w`, `56.8 p/s`).
- **Tests (`sm_89` + `5060 Ti` peer):** `-L gpu` green (`CUDA_VISIBLE_DEVICES=0`); peer suite 6/7 green (`window_gemm_two_gpu` skips on mixed CC); `-L cpu` green except `platform_cpu_test` (won't fix) and `pdl_order` (skips on `sm_89`).

## Open work

1. **DeepSeek V4.1 Flash STQ-Trellis (`feat/ds41-stq-trellis`, `DeepSeek-V4.1-Flash-1214-STQ-2.250bpw.basalt`, full audit & results in [docs/ds41-stq-ada-audit.md](docs/ds41-stq-ada-audit.md)):**
   - **Target:** `sm_89` main GPU + Ada (`sm_89`) & Blackwell (`sm_120`) peer GPUs; `--kv fp8`, `dspark`, `--ple-io direct` (vision lower priority).
   - **Status (2026-12-20, verified E2E on `10.128.1.22` `4080 SUPER` + `5060 Ti`):** All 5 bring-up items done — clean build (`STACK:0/LOCAL:0`), **28/28 `ctest` PASS** (incl. `file-mode fetch_scratch` in `expert_tier_test`), dual-GPU `ds41_prefill_ffn_parity` PASS, exact `32/32` greedy token match `--kv fp8` vs `--kv fp16` (no BF16 DeepSeek `.kld` file on server), vision `ENC OK 184 0 0 844` PASS.
   - **Item 4 optimizations (async 8-thread STQ ring prefetch + non-evicting `file_mode` PCIe `fetch_scratch`):**
     - **2-GPU peer:** `pp16384` **`292 → 560 tok/s` (`1.91×`, `4.12 GB/s` end-to-end vs `5.63 GB/s` NVMe)**; `tg conv` `20.5 → 25.6`, `struct` `40.8 → 48.5`, `prose` `19.5 → 24.4 tok/s` (`bus copy 0.0% → 28.1%`).
     - **1-GPU (`4080S`):** `pp16384` **`209 → 430 tok/s` (`2.06×`)**; `tg conv` `16.4 → 20.7`, `struct` `20.4 → 29.4`, `prose` `16.9 → 20.0 tok/s` (`bus copy 0.0% → 30.9%`).
   - **File-mode `promote()` on scratch-fetched misses (done 2026-12-20):** Allowed `lk.fetched[i]` in `ExpertTier::promote()` when `reads_.is_open()` and called `promote()` on `cpu || reading || fetched` in `deepseek41`. 4-arm ABBA (`4080S 320 W + 5060 Ti 180 W`, `--kv fp8 --ple-io direct`): **2-GPU peer** `conv` `26.4/25.8 → 27.7/27.6` (`+5.9%`), `struct` `50.1/47.4 → 65.4/64.7` (`+33.4%`, `W=6 -26.1%`, `W=7 -30.5%`), `prose` `23.9/23.5 → 26.0/24.8` (`+7.2%`), `VRAM+peer` `43.5%/43.0% → 62.7%/61.6%`; **1-GPU** `struct` `30.6/27.9 → 30.9/30.8` (`+5.5%`, `W=5 -14.1%`), `VRAM` `23.3%/23.9% → 29.6%/29.3%`. `25/25 ctest` PASS, `32/32` frozen greedy match.
   - **CPU STQ AVX2 non-VNNI + L3/CCX-grouped `ExpertPool` (done 2026-12-20):** `kSplitMaxNT = 2` (non-VNNI), 4-op `vpmaddwd(ones)` combine, single-pass `accum_quarter` for `NT <= 5` (`stq_pair1_parity --bench` `nt=3: 7479.6→6774.4 us -9.4%`, `nt=5: -1.8%`), plus aligned `mode_ == 9` `part_row_gran`, local `help_until_ready`, and `split_by_groups(cpu_l3_groups())` in `deepseek41`. 4-arm ABBA (`4080S 320 W + 5060 Ti 180 W`): **2-GPU peer** `struct` `64.1/64.9 → 67.7/67.3 tok/s` (`+4.7%`, `W=6 -4.7%`, `W=7 -5.5%`, `W=8 -8.4%`); **1-GPU** `struct` `30.8/30.4 → 39.0/39.3 tok/s` (`+27.9%`, `W=6..8 -23%..-24%`). `31/31 ctest` PASS, `32/32` frozen greedy match.
2. **`UD-Q6_K_XL` 2-GPU decode optimizations (2026-12-19 audit, ranked by impact, lossless):**
   - **~~Peer cross-layer adaptation & anti-thrash~~ (`peer_experts.cpp`, `tiers.cpp`, done 2026-12-24, `b0e0c025b`, [docs/ada-optimizations.md](docs/ada-optimizations.md)):** Class-safe cross-layer peer swaps (exact `blob_bytes` classes, `Evict::lout`), `prof_rank` tiebreak, hysteresis anti-thrash, and multi-peer per-layer load balancing in `Engine::adapt_peers`. (Still open: pricing CPU-miss cost + isolated `L2` `5.22 MB` in initial `tier_balance`.)
   - **~~L3/CCX-grouped `ExpertPool` (`mode_ = 9`) + `CpuWarm` L3 prefetch~~ (`pool.cpp`, `expert_resources.cpp`, `cpu_warm.cpp`, `execution.cpp`, done 2026-12-24, `14bfdac75`, `647507ab9`, `c08975db3`, [docs/ada-optimizations.md](docs/ada-optimizations.md)):** Enabled `mode_ = 9` in `run_split_multi_native_locked` + `split_by_groups(cpu_l3_groups())`, unblocked mixed-pack `CpuWarm` with 3+ GPU `xres` filtering and CCX-aligned multi-expert spans, stopped `CpuWarm` on doorbell arrival, and gated per-layer warming by CPU duty/miss EWMA. Combined 3-GPU 4-arm ABBA (`feece3bf3 → c08975db3`): `UD-Q6_K_XL` `conv −6.40% ms/w (+6.70% p/s)`, `struct −2.47% (+2.30% tok/s)`, `prose −3.37% (+3.32% tok/s)`, `pp16384 +0.35%`; `UD-Q4_K_XL` `conv −1.17%`, `struct −1.37% (+1.74% tok/s)`, `prose −1.71% (+1.11% tok/s)`, `pp16384 −0.06%`.
   - **~~AVX2 `Q6_K` `bsums[16]` + non-VNNI `nt == 1` + `Q8_0` `R=1`~~ (done 2026-12-19, [docs/ada-optimizations.md](docs/ada-optimizations.md)):** `q6k_dot` uses `block_q8_K::bsums[16]` + `kq_eval_i256` Half-1 barrier (`1.09–1.43×` 1-thread vs base), non-VNNI `nt == 1` routes winners only (`Q2_K`/`Q6_K`/`Q5_0`/`Q5_1`/`Q8_0`), and `rows_q8_0` switched to `R=1` (`nt=2` `25.7 → 17.3 µs` `-32.8%` on 23-thread cold DRAM; `tg struct` `+2.11% tok/s` / `-2.18% ms/w`, `tg prose` `-1.58% mix_v`; 100-chunk paired KLD lossless `dKLD = -0.000188 ± 0.000710`).
   - **Eliminate synchronous adaptation stalls (`batch.cpp`, `tiers.cpp`):** `d->res0`/`hits_.d_res`/`d->ptab0`, `d->res1`, and `x.res` updates restored to `dec_moe_res_put` (`expert_plan.cpp`); remaining work is making `xq_advance` non-blocking via `cudaEventQuery` to eliminate `24–32 ms` `cudaEventSynchronize` stalls.
   - **Trim CPU-dispatch fixed latency (~45 µs/layer) & optional `dm` PCIe miss-assist at `NT = 6..8` (`dec_moe_glue.cuh`, `expert_dispatch.cpp`, `pool.cpp`):** Copy only tokens with CPU misses, parallelize `Q8_K`/`Q8_0` activation quantization, and evaluate `bus_by_rows` PCIe miss-splitting in `dm` mode for wide `NT = 6..8` windows (`+8.6%` aggregate DDR4+PCIe BW at `NT = 8` on EPYC 7443).
   - **Reclaim unused VRAM headroom (`lifecycle.cpp`):** `late_bytes` duplicate solo-graph + elastic-KV wide-sampler over-reservation fixed (`+117 MiB` / `+40` Q4 / `+29` Q6 main GPU slots); remaining work is skipping unused `staging_` in `dm` mode and tightening peer headroom (~160 MiB free on GPU 1).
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
