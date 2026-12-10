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

1. **Multi-GPU peer decode & Ada (`sm_89`) decode optimizations (current 2-GPU `UD-Q4_K_XL` on 4080 SUPER 320 W + 5060 Ti 180 W after 1a: `conv` `120.0`, `struct` `246.9`, `prose` `115.2`, `pp16384` `4525`):**
   - **1b. `dm_peer_kernel` efficiency (`dec_moe_peer.cuh`) & `L0` CPU-late spike diagnosis:** Even after 1a balanced peer entries across layers, 5060 Ti takes ~`199 µs` even at `1` peer entry and `324–434 µs` at `24–28` entries on `L0–L2`, while `L0`/`L2` `CPU-late` still peaks in `conv`/`prose`.
     - Microbench `dm_peer_kernel` against 5060 Ti's `448 GB/s` GDDR7 ceiling (separate DRAM BW vs `dm_grid_sync`/grouping/PCIe x4 write-back) and optimize if below hardware ceiling.
     - Diagnose `L0` `CPU-late` (pure miss volume vs CPU pool wake-up latency at window start) and fix the root cause.
   - **1c. Ada (`sm_89`) main-GPU decode stage audit (`13–21 ms/w` CUDA0 floor):** With peer active, CUDA0 own work (`~13.0–14.5 ms` at `T≈3`, `~19.5–21.5 ms` at `T≈8`) is `60–74%` of each verify window (`~4.7 GB` dense + `hc8` + `Q8_0` LM head ≈ `7.5–8.5 ms` GDDR6X floor, plus CUDA0 experts, QSA, shared expert, combine).
     - Capture a clean per-stage GPU breakdown on 4080 SUPER (`dense_tc` QSA, QSA attention, shared expert, `Q8_0` LM head, `combine`, `MTP` draft) against the `736 GB/s` GDDR6X limit, and optimize only stages with proven headroom (parity + ABBA gated).
2. **FP8 HC decode/prefill chain (`hc_fp8_mix.cu` + `fp8_gemm.cu`):**
   - Both units are `#if BASALT_CUDA_CC >= 120`; Ada falls back to native `hc8` int8 copies (and refuses FP8 HC packs at load).
   - **Next:** Decide whether `hc8` is the end state for Ada or build a native `e4m3 mma m16n8k32` design (only affects 2048-wide `A3B` packs; Flash Next uses `hc8`).
3. **Deferred / low priority:**
   - **Multi-chunk cache-plan width alignment** (remainder of `hc_down` width-invariance work): `hc_down` `320 × 10240` thin kernel is landed and tuned (`1aee92ad7`, 34.7 µs at T=512; `prefill_width_test` green; pre-existing T=300 59.2 µs narrow-bucket oddity noted). Remaining multi-chunk cache-plan alignment is deferred (diminishing returns vs decode speedups).
   - **Baseline RAM jump resolved (2026-12-09):** `basalt-bench --hardware` on `10.128.1.23` now measures **79.7 GB/s** RAM read (vs **56.8 GB/s** on 2026-11-26 DDR5-4000, +40%), explaining the 57/90/61 → 73/115/75 tok/s jump.

## Recently completed

- **Universal per-layer multi-GPU expert tier balancing (`feat/peer-tier-balance`, 2026-12-10):**
  - Added hardware-agnostic initial tier balancing (`tier_balance.hpp`, wired in `cache_size.cpp`, `peers.cpp`, `peer_hooks.hpp`) using live per-card memory bandwidth and usable VRAM room (minimax `expected_bytes / bw` per layer, preserving exact GPU expert set and within-layer heat ordering on faster/equal main GPUs; strict no-op on 1-GPU or explicit `--gpu-share`).
  - Enabled class-aware (`blob_bytes`) cross-layer swaps under `--peer-exclusive` + bandwidth-aware peer-lag `peer → main` promotion from non-lagging donors in `tier_rank.hpp` / `tiers.cpp`, and fixed cross-layer lent-tail `p2p` victim substitution (`s.lout`).
  - **Verification (RTX 4080 SUPER 320 W + RTX 5060 Ti 180 W):** Unit + peer tests 15/15 green (`qwen4exp_tier_balance_test`, `qwen4exp_tier_rank_test` 1088/1088 parity + 6 new suites, `multi_gpu_test`, `peer_*`); 1-GPU greedy 128-tok 100% bitwise identical (`struct` `122.15 → 122.26 tok/s`, `3063` slots); `Q5_K_XL` / `Q6_K_XL` 2-GPU smoke green (`0` spill, `84–92 / 150–152 MiB` free). `--wait-stats` on `Q4_K_XL` `struct`: `L0–L2` `peer-late` `424/379/499 → 162/112/214 µs`, total wait `8.71 → 6.97 ms/w` (−1.74 ms/w), GPU 0 hit rate `88.1% → 89.3%`.
  - **End-to-end 2-GPU ABBA on `UD-Q4_K_XL` (`ctx 204800`, `kv int8`, `-p 16384 -t conv,struct,prose -r 2 --seed 7`, 4×A vs 4×B, `8170` GPU slots, `84 MiB` free, `0` spill):** `conv` `112.82 → 119.95 tok/s` (**+6.32%**), `struct` `238.83 → 246.89 tok/s` (**+3.37%**, `32.51 → 31.43 ms/w` **−3.32%**, `30.76 → 31.82 p/s` **+3.42%**), `prose` `112.20 → 115.23 tok/s` (**+2.70%**, every `T≥2` faster), `pp16384` `4529.3 → 4525.2 tok/s` (−0.09%, flat). Full tables in [docs/ada-optimizations.md](docs/ada-optimizations.md).

- **Headless VRAM maximization + peer OOM fix (`vram-maximize`, `b8cc333c3`, 2026-12-09):**
  - Added NVML `device_is_headless()` auto-detection (`!gpu_memory_pages()`, discrete, no active display or graphics processes) lowering default `--vram-reserve-mib` (`700 → 64 MiB`) and `--peer-reserve-mib` (`600 → 64 MiB`) on headless Linux GPUs (desktop/paged defaults unchanged); removed dead 74 MiB duplicate solo CUDA graph set in pooled serve mode; unmapped slot 0's initial 4096-cell KV (~70 MiB) in pooled elastic mode; moved `sampler_wide_bytes` (~45 MiB) to on-demand `ensure_wide_sampler()`; fixed stale `+96/+24 MiB` `elastic_floor_mib()` and `pool_headroom()` (saving 112 MiB on 1-slot configs and eliminating double-charge on 2+ slots); fixed `open_peer()` under `--peer-excl` to account for host pin-mapping (`2 MiB/GiB`), `Verifier::dm_peer_bytes()` (~64 MiB), and peer prompt runtime (`24 MiB`), resolving pre-existing GPU 1 OOM crashes on `Q5_K_XL` / `Q6_K_XL` 2-GPU and eliminating `Q6_K_XL` SSD spills (`108 → 0` experts on SSD).
  - **Verification (RTX 4080 SUPER + RTX 5060 Ti):** Full `-L gpu` suite green (165/165 after 1 transient DRAM rerun of `dec_commit_finisher`), peer suite 6/6 green (`window_gemm_two_gpu` skipped on mixed CC), targeted VRAM/KV/graph tests 7/7 green, greedy 128-token output 100% bitwise identical to `main` (`c6491d0ea`). Live serve lands at `63–89 MiB` free on GPU 0 and `69–85 MiB` free on GPU 1 across `Q4`/`Q5`/`Q6` 1-GPU and 2-GPU (`1SLOT`/`2SLOT`, tested up to `2525`-tok peer chunk + `top_k=0` wide sampler).
  - **End-to-end ABBA on `UD-Q4_K_XL` (`ctx 204800`, `kv int8`, `-p 16384 -t conv,struct,prose -r 2 --seed 7`, `c6491d0ea9` vs `b8cc333c3d`, 320 W / 180 W):**
    - **1-GPU** (`2803 → 3063` init / `2701 → 2976` post-pp slots, +775 MiB VRAM, `790 → 86 MiB` free): `conv` `75.40 → 79.82 tok/s` (+5.87%, `verify_ms_by_t` −4.3% to −11.2% for `T≥3`), `struct` `115.08 → 120.38 tok/s` (**+4.60%**, `67.28 → 64.41 ms/w`, −4.27%), `prose` `75.12 → 80.15 tok/s` (**+6.70%**, `28.75 → 27.54 ms/w`, −4.20%), `pp16384` `4816.7 → 4898.7 tok/s` (**+1.70%**, −58.5 ms).
    - **2-GPU Peer** (`7767 → 8170` init GPU slots: +260 primary +143 peer = +403 slots / +1.2 GiB): `conv` `112.29 → 113.72 tok/s` (+1.27%, `21.56 → 19.96 ms/w`, **−7.40%**), `struct` `229.20 → 238.43 tok/s` (**+4.02%**, `33.79 → 32.59 ms/w`, −3.55%), `prose` `109.47 → 115.20 tok/s` (**+5.23%**, `19.70 → 19.31 ms/w`, −1.99%), `pp16384` `4457.9 → 4525.6 tok/s` (**+1.52%**, −56.0 ms). Full tables in [docs/ada-optimizations.md](docs/ada-optimizations.md).

- **Linux 7.0 huge-pages fix verified on `10.128.1.23` (`kho=off` + `defrag=defer`, 2026-12-09):**
  - Eliminated the `7.27 GiB` `KHO` `MIGRATE_CMA` carve-out (`CmaFree=0`, `/proc/zoneinfo` `cma=0`) and THP clipping; verified **100.0%** 2 MiB huge pages (`AnonHugePages = 63.293 / 63.29 GiB` on `ec=0`), zero huge-page warnings, faster load (`15→14 s`, `registration 0.7 s`).
  - Against the pre-reboot ~80%-HP `q4k-glue-kq-vnni` baseline (single RTX 4080 SUPER, no peer): **`pp16384` jumped `4192.1 → 4340.7 tok/s` (+3.55%, −136 ms)**, `prose` `28.59 → 28.41 ms/w` (`76.6 → 77.0 tok/s`), `struct`/`conv` shifted slightly from a ~20 MiB post-reboot VRAM slot delta (`70.25 → 70.27 GiB` RAM, `struct` `acc 98.2→97.6%`, `66.51 → 67.21 ms/w`; `conv` `dl 2.19→1.75`, `30.41 ms/w`). Full table in [docs/ada-optimizations.md](docs/ada-optimizations.md).

- **`Q4_K` `dec_moe_glue` + bit-exact CPU AVX-VNNI + huge-page diagnostics (`q4k-glue-kq-vnni`, `63fa8882e`, 2026-12-09):**
  - Enabled `dm_glue_gu1_kernel<12>` (`Q4_K`) in `dec_moe_host.cuh` (eliminating `glue off (12/7, 12/8)` warnings and saving **34 MiB** graph VRAM), added bit-exact AVX-VNNI `kq_avx2` (`Q2_K..Q6_K` `vpdpwssd`, `Q5_0`/`Q5_1`/`Q8_0` `vpdpbusd`, `nt==1` dispatch; up to **1.31×** vs base AVX2 on `Q4_K`), and added `basalt::log::warn` diagnostics for CMA/`KHO` fallback and `transparent_hugepage` policy shortfalls.
  - All parity & unit tests 100% bitwise green (`kq_cpu_rows_test`, `dec_moe_parity --kq`, `native_grouped_parity --glue`, `hc_fused_parity`, `file_expert_source_test`, `platform_memory_test`). Direct `basalt` CPU `pool multi`: `70.3 → 72.8 GB/s` (100% bitwise identical tokens).
  - **End-to-end ABBA on `UD-Q4_K_XL` (single RTX 4080 SUPER 320 W, no peer, 4×A vs 4×B, ~80% huge pages under `defrag=madvise`):** `struct` `114.30 → 117.28 tok/s` (**+2.6%**, `68.46 → 66.51 ms/w`, −2.85%), `prose` `74.93 → 76.60 tok/s` (**+2.2%**, `29.75 → 28.59 ms/w`, −3.9%), `conv` `72.85 → 75.93 tok/s` (+4.2%, +11 VRAM slots from freed graph VRAM shifted `dl 1.57→2.19`), `pp16384` `4178.1 → 4192.1 tok/s` (+0.34%). Full tables in [docs/ada-optimizations.md](docs/ada-optimizations.md).

- **Native `sm_89` wide verify windows (`dense_tc_wide.cu` + `dense_sk.cu` Ada routing, 2026-12-09):**
  - Tuned `dense_sk.cu` `dense_sk_mma_kernel` tile selection for Ada's 80 SMs (`out I8ROW` `4096×2048`: `T=16/32/128/224` `25.9/41.8/35.9/51.6` → **`15.8/15.8/28.0/39.9 µs`**, beating `native_mmvq` everywhere; `q I8ROW` `T=224` `78.3 µs` vs `86.8 µs` `native_mmvq`).
  - Added dedicated `src/models/qwen4exp/kernels/dense_tc_wide.cu` (`nvcc --time` ~9.2 s, 0 stack growth, `sm_120` compile verified) staging both 512-value weight chunks and bank-conflict-free (`592 B` stride) `q8_1` activations through a double-buffered `cp.async.cg` ring, unpacking each weight block once across `NCG` column groups, and replaying all four exact reduction trees (`tile`, `one`, `split1`, `split2`) for all 8 GGUF quant types + `I8ROW` + `dense_tc_pair` (same- and mixed-type pairs).
  - Verified on RTX 4080 SUPER (320 W, `CUDA_VISIBLE_DEVICES=0`): `ctest` 7/7 green (`dense_tc_parity` including new `T=41..256` GGUF single/pair bitwise identity checks + `hc_fused`/`mid_chain`/`qsa_mid`). Speedups at `T=16/32/64/128/224` vs 8-col chunking and `native_mmvq`: `qkv Q8_0` `42.8/47.0/76.8/131.1/210.3 µs` (**651 GB/s** at `T=16`, **2.93×** vs 8-col / **3.35×** vs `native` at `T=224`), `out Q8_0` `26.3/28.2/48.5/73.5/118.3 µs` (**3.64×** vs 8-col), `qkv Q6_K` `34.5/43.0/73.8/137.9/220.6 µs` (**3.52×** vs `native`), `out Q6_K` `20.8/23.4/34.6/71.5/119.0 µs` (**3.56×** vs 8-col), `qkv Q4_K` `26.0/44.4/73.2/138.8/234.4 µs` (**3.30×** vs `native`), `z IQ3_S` `17.1/29.9/51.7/85.9/141.4 µs` (**5.54×** vs `native`). **End-to-end ABBA on `UD-Q4_K_XL` (8-slot continuous batching, `T` up to 25, 2299 VRAM slots / 91% RAM, 320 W):** mixed `71.91 → 72.83 tok/s` (**+1.29%**), 8×`struct` `92.17 → 94.54 tok/s` (**+2.57%**), 100% bitwise identical tokens (`A1==B1==B2==A2` on `struct8`). Full tables in [docs/ada-optimizations.md](docs/ada-optimizations.md).
- **Native `sm_89` W8A8 `cp.async.cg` ring (`i8_gemm.cu`, 2026-12-09):**
  Replaced the `sm_89` refusal past `T = 8` with a native cooperative `cp.async.cg` + bank-conflict-free swizzled SMEM + software-pipelined `ldmatrix`/`mma.sync.aligned.m16n8k32.s8` kernel (`Big 128×256×128 ST=2`, `Mid 128×128×128 ST=3`, `Small 64×128×64 ST=4 2 CTAs/SM`, `Tiny 32×128×64 ST=3 3 CTAs/SM`; 0 spills across all configs; ~4.7 s `nvcc` TU compile). Re-enabled the full `i8_gemm_epilogue_test` suite on `sm_89` (100% bitwise exact vs CPU reference across all routes, epilogues, split-K, stream-K, persistent, and `--stress 100` concurrent copy traffic; `sm_120` compile verified). Verified on RTX 4080 SUPER (320 W): `142.3 ms` for 16K read shapes (`GDN in-proj` 2375 µs = 355 TOP/s vs cuBLASLt 2421 µs; K-sweep 1.75–1.82 µs/stage = 369–383 TOP/s, 95% of cuBLASLt's 399 TOP/s peak; `Head` T=16/32/64 687/682/671 GB/s, 93% of 736 GB/s GDDR6X peak, beating cuBLASLt). **End-to-end note:** all Qwen3.8 packs currently on the test box (`Q4_K_XL`, `Q5_K_XL`, `Q6_K_XL`, `NVFP4-DQ6_K`) are `native_dense` packs without a `dense_i8` section, so `i8_gemm` is not exercised on them (single-slot Q4 ABBA `pp16384`: 4271.0 → 4273.7 tok/s, +0.06%); real end-to-end validation awaits a `dense_i8`/W8A8 pack. Full numbers in [docs/ada-optimizations.md](docs/ada-optimizations.md).
- **Fused HC read + `mid_chain` with native `sm_89` FN `out` projection (`08869f32d`, 2026-12-09):**
  Re-landed both `sm_89` `cp.async.cg` pipelines and added `DenseTcLayout::split1` (MT=2 2-tile-parallel 8-warp compute + 4-slot `cp.async.cg` chunk-ring, `qkv`-first split `-4` on `G >= R_HV + 16`) and `tile` support in `mid_chain.cu` (`dense_tc.cu` untouched, 5/5 bitwise green). Verified on 4080 SUPER: `k_mid` Q8_0 T=8 cold 119.7 µs (540 GB/s, 87 % of DRAM limit); end-to-end A/B on `UD-Q4_K_XL` (0 SSD spills) **+2.3 / +3.7 / +3.0 %** (`struct` −2.69 ms/window), `UD-Q5_K_XL` `struct` **+3.3 %** (−2.62 ms/window). Full tables in [docs/ada-optimizations.md](docs/ada-optimizations.md).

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
