# Plan

This file contains current plan of scheduled work. Read it before picking up a task; update it as plans change. Keep it short and concise.

## Current scope of tasks

1. Model support: Qwen3.8 Flash Next. Quantizations: UD-Q4_K_XL, UD-Q5_K_XL, UD_Q6_K_XL. Ada Lovelace architecture GPU as main. Peer GPUs support - both Ada and Blackwell.
2. Keeping up to date with upstream by adapting and synchronising changes.

## Upstream sync 2026-12-05 - CPU test run and triage

> `platform_cpu_test`: **decided not to fix.** Upstream reverted the fix (`26297440` -> `d328c901`) for measured performance; the fork tested it too. The 3 checks stay red on hybrid hosts that publish a uniform `cpu_capacity` (this box). Not actionable.

## GPU test run 2026-12-06 (`ctest -L gpu`, 154 tests)

First pass: 9 failed. On rerun `prompt_split_state_test` passed - **flaky**, noted, not triaged. 8 failures:

### Failing tests and triage

| # | Test | Importance | Cause |
|---|------|-----------|-------|
| 1 | `hc8_parity` | **highest** | systematic ~95% rel error in the HC8 8-bit read path - root cause below |
| 2 | `dec_commit_finisher` | **high** | one 1/240-epoch bitwise diff on the fully serialized variant; protocol verified sound on sm_89 - suspected transient (hardware), see RC5 |
| 3 | `dec_gdn_parity` | medium | not numeric: test aborts itself - runs the sm_90-only 32-row tree section on an sm_89 build, wrapper `std::exit(1)` - see RC6 |
| 4-8 | `peer_reassign_test`, `native_dense_ple_key_test`, `file_expert_homes_test`, `file_expert_repin_test`, `ple_reader_selftest` | env | TMPDIR |
| - | `prompt_split_state_test` | - | flaky: failed in the full run, passed on rerun; no triage |

### Root cause 3: TMPDIR env cluster (tests 4-8) - environment

The test shell exported `TMPDIR=/home/ilfarpro/Code/basalt-ada/build-sync-89/tmp`; that directory does not exist. These tests build fixtures with `std::filesystem::temp_directory_path()`, which honors `TMPDIR` and throws when it is missing - hence `filesystem error: temp_directory_path: No such file or directory [.../build-sync-89/tmp]`. Unrelated to the build or the engine; reruns green after `unset TMPDIR` (or creating the dir). No triage.

## GPU failures - root causes (one at a time)

Run on `sync-upstream-2026-12-05` @ `f00b8a75` (upstream/main `6f472f6f` fully merged, nothing new to sync).
Build: Release, `CMAKE_CUDA_ARCHITECTURES=89`, `BUILD_TESTING=ON`, models default `qwen4exp`. GPUs untouched (live serve kept).

**ctest -L cpu: 119/120 passed.** All 273 registered tests carry a `cpu` or `gpu` label; none slipped out.

**serve pytest (serve/tests): 1868 passed, 11 failed, 19 skipped** (skips: no pack tokenizer, no Pillow, Windows-only cases).

### Failing tests

| # | Test | Importance | Cause |
|---|------|-----------|-------|
| 1 | `platform_cpu_test` (ctest, 3 checks) | **high** | real code/test divergence on this host - root-caused below |
| 2-4 | `test_modelfile.py::Cli::test_vision_flags_reach_model_config`, `test_vision_numbered_card_needs_only_to_exist`, `test_vision_without_sidecar_is_a_startup_error` | env | port 8080 busy |
| 5-11 | `test_router.py::Startup::*` (7 tests: `every_entry_is_checked_with_its_own_words`, `a_flag_an_entry_refuses_leaves_that_model_out_and_the_others_serve`, `the_models_are_checked_after_the_server_listens`, `every_model_failing_stops_the_start`, `a_context_past_the_maximum_stops_the_start`, `a_flag_no_model_has_stops_the_start`, `a_top_level_flag_a_model_refuses_is_left_out`) | env | port 8080 busy |

### Root cause 1: port 8080 busy (tests 2-11) - environment

All eleven drive `serve.server.main()` with the default port; the live serve on this host holds 8080, so startup aborts with
`[server] error: port 8080 is in use (--port N)` (serve/server.py) before the checks the tests assert on run - in the
captured stderr of 8 of them verbatim; in the other 3 `main()` returns before its first mocked call. Not code: expect green
with the port free (or with the live serve stopped). No triage.

### Root cause 2: `platform_cpu_test` (tests `the kernel's hybrid CPU lists make the topology hybrid`, `the performance cores are the cpu_core list's`, `the efficient cores are the cpu_atom list's`)

Host: i7-14700KF (hybrid: `cpu_core/cpus`=0-15, `cpu_atom/cpus`=16-27). The kernel DOES publish
`/sys/devices/system/cpu/cpu*/cpu_capacity`, and it reads **1024 on every processor** - both classes - so the capacity
spread separates nothing.

- The test (cpu_test.cpp:100-105, from PR #402 `517e25f6`, 11-17) demands hybrid whenever both PMU lists name cores, whatever the capacities say.
- Upstream commit `26297440` ("read the hybrid CPU lists where the capacities separate nothing", PR #591, its text names an i7-14700F) made the engine do exactly that; upstream **reverted** it (`d328c901`, 11-28) back to consulting the lists only when `max_cap == 0` (no capacities at all). Here capacities exist (1024/1024) -> lists never consulted -> `is_hybrid=false`, `p_cores=20`, `e_cores=0` -> the three checks fail.
- The revert left the #402 test block untouched: upstream has a code/test divergence on any x86 hybrid kernel that publishes a uniform cpu_capacity; upstream CI runners publish none, so it passes there. Files are identical to upstream/main - not a fork-sync artifact.

Real effect beyond the test: on this host the engine reads the 14700KF as one class of cores, so `--cpu-affinity`/p-core pool sizing loses the P/E split (the exact regression the revert message's own i7-14700F example describes). Fix direction (not applied): re-land `26297440` or make the test skip when capacities are published uniform.

### Root cause 4: `hc8_parity` - no 8-bit fallback for the fused-gr readers below sm_90

The hc8 fused read kernel is thread-block-cluster based, so it is compiled and launched only on sm_90+
(`kClustersUsable = kCudaCC >= 90`, hc8_gr.cu:95; `hc8_gr_read_multi` returns false immediately otherwise, hc8_gr.cu:321).
Its comment says the fallback is "the callers run their own kernels" - but that holds only when the caller hands the
generic kernels **bf16** matrices. `fused_gr_read_multi` / `fused_gr_read` (fused_gr_body.inc:664/681/705) and `gr_read`
(gr.cu:83) delegate to the hc8 kernel when the weight pointers are registered copies; on sm_89 the delegation silently
declines and the generic kernels load `w_down`/`w_up`/`w_inject` straight as bf16 `uint16_t*`
(fused_gr_body.inc:79/196/410/484, gr_up_multi_kernel :257) - an adopted 8-bit copy's int8 bytes are read as bf16 weights.
Upstream sm_120 always has clusters, so no bf16-reading fallback for copies was ever needed; the fork never covered it.

What the sm_89 test run then shows, exactly:

- `lo`, `inject` - weight-driven down outputs - finite garbage (rel ~0.946 vs both refs): the FAILs.
- `rs`, `R'` - computed from activations only, no weights - bitwise clean. Consistent, not a contradiction.
- `mixed` prints "0.000e+00" and **passes falsely**: the garbage dots overflow to ±inf, `inf - inf` -> NaN, and the
  test's `Err::add` uses `std::max(abs, fabs(a-b))`, which with a NaN second arg returns the first - NaNs are never
  recorded. A NaN blind spot in the metric (hc8_parity.cpp:59); the value is all-NaN, not clean.
- `token count / column independence` "bitwise" - garbage compared against itself, also vacuous.
- `gr_read ... DIFFERS` - same decline at gr.cu:83: gr.cu's own two kernels read the copy as bf16; differs from the
  fused path's differently-garbage one-token result.

Separate sub-cause, the two `FAIL: row slices` lines (`hc down 512/37 tokens`, sliced-vs-whole rel 1.6e-05 / 1.7e-05 vs
threshold 1e-5): `Gemm::bf16_w` (prefill/gemm.cu:294) does handle copies arch-independently - dequantize into row
windows of `scratch_elems_/K` then bf16 GEMM - so 32 MiB scratch runs one whole GEMM where 1 MiB runs 64-row skinny
GEMMs. Ada's cuBLAS picks a differently-summing kernel for the skinny shape and the f32 accumulation-order gap lands at
~1.6e-05, just over the sm_120-calibrated 1e-5. Values are correct (vs-copy-in-double ~2e-3 < 5e-3 passes) - tolerance
calibration, not a numerics bug.

Fix direction (not applied): a native sm_89 hc8 read (the generic tiles need an s8+scales loader like hc8_down's, or
route copies through dequant-to-scratch as `Gemm::bf16_w` does), or gate `hc8_only()` (hc_fused.cu:1345, hardcoded
`true`) on cluster capability until such a read exists. Test-side: make `Err::add` NaN-poisoning.

Blast radius in the engine (checked, not just the test): on a single-GPU start the loader keeps hc down/up only as 8-bit
copies (`layer_plan.cpp:101` with `hc8_only() && !multi_gpu`, bf16 rows skipped from the arena, `weights.cpp:111` rebinds
the WeightRefs to the int8 copies) and decode passes them to `fused_gr_read_multi`/`gr_read` (`record_head.cpp:38`,
`record_layer.cpp:108`, `layer.cpp:1500`, `mtp/forward.cpp`) - so single-GPU sm_89 would run the HC on bytes read wrong,
the same failure as the test. `bf16_gemv` (gr.cu's fallback) has no hc8 handling either. Not live today: the running
serve starts `--gpu 0,1 --gpu-mode peer` (multi_gpu -> `hc8_names` empty, matrices stay bf16). The guard that admits it
is the fork's own `364de199` ("the hc8 read's cluster body stands only on sm_90 and up"), whose comment claims callers
run their own kernels - true only for bf16 matrices.

### Root cause 5: `dec_commit_finisher`

Signature: inside the 200-epoch mixed-timing loop, exactly one mismatch line in the whole run —
`finisher n_keep=1 variant=4 epoch=96: state differs` — and the section then exits FAILED; everything else in the
same test run is `BITWISE`: plain `dec_commit parity`, the 40-epoch grid (n_keep 1..8 x variants 0..4), the
nothing-pending no-op check, and the 200-epoch no-host-sync chain. Total test time 26.11 s
(`build/Testing/Temporary/LastTest.log`, finisher block). The loop is `mt19937(23)`-seeded and epoch 96 replays
identically every run; epoch 5 ran the *same* (n_keep=1, variant=4) config on counter set 1 and passed (epoch 96
is even -> set 0; both sets reset identically in `gdn_commit_begin`).

Why the failing epoch's software path cannot be the cause (all channels checked in
`tests/models/qwen4exp/kernels/dec_commit_parity.cpp` + `src/models/qwen4exp/kernels/verify_kernels.cu`):
- Inputs are bitwise-restored every epoch (sync memcpy of `state0`/`q0`/`ple0`/commit + `cudaDeviceSynchronize`),
  and all three rig kernels are bit-deterministic by construction: GDN drain items are claimed exactly once
  (`claim`) and do fixed-order `__expf`/`fmaf` with disjoint state regions ([gdn_commit.cuh](include/basalt/kernels/gdn_commit.cuh)
  `commit_pre_run`); QSA `append_one`/`commit_layers` use exact `__fadd_rn`/`__fmaf_rn`, full-mask
  `__shfl_xor_sync` warp sums, uniform branches, and restore `tail` from `tail_snap` at every launch;
  `copy_indexed` is a plain indexed copy. No data-carrying atomics anywhere.
- Variant 4 is the fully serialized variant: commit stream is `cudaStreamSynchronize`d *before* the finisher
  launches, so `started`/`done`/`pre` are already satisfied at entry, the finisher drains zero items and writes no
  state — it is a provable no-op on the exact config that failed, and its snapshot runs after a full device sync.
- The gpu-scope claim/done/started/pre protocol itself is sound on this sm_89 card: the chain section is a harsher
  stress of it (finisher racing the dyn kernel, both counter sets, 200 epochs, no host sync) and is bitwise.
- The bounded-wait escape (`spin_until_eq`, 2 s bound -> sticky abort word,
  [wait_abort.hpp](include/basalt/kernels/wait_abort.hpp)) is ruled out by wall time: one give-up would cost >= 2 s
  (run is 26 s total) and stickiness would then fail many later epochs, not one.
- The 48-block finisher co-resides trivially on Ada (~5 KB smem/block, dyn is 32 blocks), so starvation is out;
  the test never reads `wait_abort_code()` (test gap — a past give-up would be silent, but none fits this run).

Conclusion: epoch 96's mismatch has no in-epoch race or arithmetic explanation in everything read. The signature —
one non-repeating bitwise diff across ~440 epochs while every harsher section passes, on a non-ECC consumer card
comparing ~75 MB of state bitwise per epoch — points to either a transient bit flip in the snapshot/state traffic
(hardware, not fixable in code) or a sub-1/240-epoch memory-ordering anomaly of the gpu-scope atomic chain that
only sm_89 exposes (upstream CI is sm_120-only). Decider, for the user to run (they own GPU tests): rerun
`build/dec_commit_parity --finisher` a few times on the same card — a deterministic replay of `epoch=96` mismatch
means protocol bug (then hunt the atomic chain), any other result means transient hardware event. Note the test
prints no diff location, which caps further static forensics.

### Root cause 6: `dec_gdn_parity`

Not a numeric failure: every printed comparison is clean (all quant combos and segs "vs ref bitwise", tree errors
≤ 1.3e-06), and the run dies at the test's last section. After the final logged line `tree split versus cluster max
relative error 0`, the `tree 32 dense geometry` section ([dec_gdn_parity.cpp](tests/models/qwen4exp/kernels/dec_gdn_parity.cpp)
`parents.resize(StorageW)` / `rec(L.state, 0, StorageW, ...)`, StorageW = 32) calls `dec_gdn_rec(a, 32, s)` with
`tree_split=false`. The 32-row tree window is an sm_90+ capability: `wide_dense` in the wrapper requires
`BASALT_CUDA_CC >= 90` (cluster kernel `rec_tree32_kernel`), and the sm_89 split-family fallback caps at
`kDecMaxT = 16` — so the validation at [gdn_window.cu:692-697](src/kernels/cuda/gdn_window.cu#L692-L697) prints
`dec_gdn_rec: invalid arguments` and calls `std::exit(1)`. The test has no arch guard for this section
(file contains no `#if` at all); upstream CI is sm_120-only so it never sees it. On sm_89 the whole 32-row tree is
dead code that aborts the process — `tree 32 dense geometry CPU max relative error`, the `--timing` cache-warm
lines and the closing seg check never run, so their coverage is silently lost on every sm_89 run too.

The error line's misleading position — spliced mid-way into `seg S=8 R=39 T={2,7,6,1,2,7` — is pure buffering:
ctest captures stdout block-buffered, the log error writes out immediately, and `std::exit` flushed the remaining
buffer. The `keep={1,2,4,0,...}` columns are innocent (later keep=0 segs print fine from that buffer; they exercise
`dec_gdn_rec_seg`, max_n ≤ 8). No engine exposure: the scheduler caps windows at `kDecMaxT`
(`batch_ready`, [session.cpp:770](src/dense/session.cpp#L770)) and `kVerifySegMaxT <= kDecMaxT` is static_asserted,
so nothing runtime reaches the 32-row ceiling — the live serve is unaffected. Fix shape (not done): guard the
StorageW=32 section on cluster support, or design the native sm_89 wide-tree path the fork bar asks for; either way
the guard also restores the lost tail coverage.
## Upstream sync 2026-12-06 - v0.7.0 merged, sm_89 survival pass

`upstream/main` `6f472f6f5..29b8870c7` (299 commits, tag `v0.7.0`) merged into `sync-upstream-2026-12-05` as
`merge: upstream/main - the fork catches the line` (conflict-by-conflict notes in the commit body; README.md stays
the fork's, as decided). Safety tag: `pre-sync-2026-12-06` (pre-merge `f00b8a75`).

### sm_89 gates (this pass, build `build-sync-89`, `-DCMAKE_CUDA_ARCHITECTURES=89`)

Upstream v0.7.0 is NInfer-flavoured Blackwell: TMA (`cp.async.bulk.tensor`) + `expect_tx` rings, the block-scaled
FP8 mma, cluster-scope fences. Gated the way the fork gates every Blackwell-only mechanism:

- `gdn_prompt.cu` (upstream moved the GDN prompt kernels here and added mbarrier machinery): below sm_90 the waits
  poll `mbarrier.test_wait.parity` (the fork's Ada arm, dense_tc.cu) and the cluster fence drops; the pipeline is
  real on Ada, the barriers' own arrivals are sm_80 mechanisms.
- `fp8_gemm.cu` (fp8_tma) and `hc_fp8_mix.cu`: whole units `#if BASALT_CUDA_CC >= 120` (moe_mxfp8.cu's shape).
  Ada stubs: the TMA W8A8 entries refuse, named; `hc_fp8_mix`'s registry stays empty, so hc_fused/gr/fused_gr take
  their int8 routes by themselves.
- `qfn_run.cpp`: a pack with FP8 hyper-connection copies is refused at load below sm_120 (the NVFP4 rule's shape),
  so Ada never half-loads the Blackwell-only form.
- `i8_gemm.cu` (new upstream, the W8A8 prompt products): `gemm_kernel` is the TMA ring, gated `__CUDA_ARCH__ >= 900`
  with `__trap()` below - ptxas 13.5 additionally segfaults when the trap arms and a test_wait spin fold into one
  kernel, so the gate is the whole body (host `launch()` also refuses, named). `gemv_kernel` (<= kGemvMaxT = 8
  tokens), the quantizer and the plane helpers are live on Ada.
- `dense_tc.cu` dispatch: the wide int8 launches (their cp.async.bulk staging, `__trap()` stubs below sm_90) and the
  `dense_w8a8` wide-window rules take `#if BASALT_CUDA_CC >= 90`; Ada runs those windows in the tile loop, which has
  the fork's cp.async arms. `dense_sk` (plain CUDA C++) stays live at ncols <= 8.
- `hc_fused.cu`: upstream's new `hc_wide_x_kernel` (TMA copy, mbarrier waits) takes the file's existing empty-shell
  gate (`dev_info().ok` already asks `major == 12`, so the wide chain never launches on Ada; the other new wide
  kernels carry no sm_90 PTX). `moe_fp4.cu`'s Ada stub section grew upstream's new entries: `plan_blocks` took the
  gate/up column, `quantize_tokens_f16` refuses with the rest; `tma_fits` answers false and `warm` no-ops - they
  query, they do not run NVFP4. `gdn_window.cu`'s decode cluster degenerates and the rest of the tree were clean.
- Green at `cmake --build build-sync-89` (Release, arch 89, models qwen4exp): all 429 targets build and link.

### Open adaptation work (fork bar: native designs, benchmarked, not stubs)

1. **W8A8 prefill products past 8 tokens** (i8_gemm's ring): design the Ada cp.async ring against the same exact
   int32 bits, microbench vs the Blackwell numbers and the GB/s limit. Until then the route refuses, named.
2. **FP8 HC decode/prefill chain** (hc_fp8_mix + fp8_tma): the Ada counterpart is the int8 copies' route it already
   falls back to; decide whether that is the end state or FP8 (Ada has e4m3 mma m16n8k32) gets its own design.
3. **wide verify windows** (dense_tc_wide / dense_sk split-K shapes): the tile loop is correct but re-reads weights;
   measure it, then design the wide Ada kernel if it loses.
4. Rerun the GPU suite and the serve pytest once the build is green, then re-measure the decode benchmarks
   (baseline: `f00b8a75`, PLAN notes of 2026-12-06).

### Host health

The build box has unstable RAM (user, 2026-12-06): compiler/test segfaults (nvcc, ptxas, ctest) are hardware noise -
rerun the exact command once before triaging. Same suspicion already recorded for `dec_commit_finisher` (RC5).
