# Plan

This file contains current plan of scheduled work. Read it before picking up a task; update it as plans change. Keep it short and concise.

## Current scope of tasks

1. Model support: Qwen3.8 Flash Next. Quantizations: UD-Q4_K_XL, UD-Q5_K_XL, UD_Q6_K_XL. Ada Lovelace architecture GPU as main. Peer GPUs support - both Ada and Blackwell.
2. Keeping up to date with upstream by adapting and synchronising changes.

## Upstream sync 2026-12-05 - CPU test run and triage

> `platform_cpu_test`: **decided not to fix.** Upstream reverted the fix (`26297440` -> `d328c901`) for measured performance; the fork tested it too. The 3 checks stay red on hybrid hosts that publish a uniform `cpu_capacity` (this box). Not actionable.

## GPU test run 2026-12-06 - post-merge (`ctest -L gpu`, 157 tests)

Run on `sync-upstream-2026-12-05` @ `76537ac81` (v0.7.0 merged, sm_89 survival pass), build `build-sync-89`
(Release, arch 89, `BUILD_TESTING=ON`), live serve stopped, `TMPDIR` unset - and the pre-merge TMPDIR cluster
(`peer_reassign_test`, `native_dense_ple_key_test`, `file_expert_homes_test`, `file_expert_repin_test`,
`ple_reader_selftest`) is green with it, as expected; `prompt_split_state_test` (the flaky of the pre-merge run)
passed again. `ctest -L cpu` on this tree: `platform_cpu_test` alone red (the decided-not-to-fix topology),
`pdl_order` skips (an sm_89 target has no griddepcontrol).

**151 of 157 passed; after triage and four fixes the six-red scoreboard is closed: 155 green (i8, dec_gdn, hc8 and
dense_tc fixed + verified on the card 2026-12-06), 2 red decided hardware (RC5, RC8).**
Failing (log: `gpu_ctest_2026-12-06.log` at the
checkout root):

| Test | State |
|------|-------|
| `hc8_parity` | **fixed and verified green on the card 2026-12-06 18:33** (`ctest -R hc8_parity`, 0.79 s): native sm_89 hc8 read + NaN/tolerance test repairs (`df189c261`, `32f227c49`); bench baselines in RC4 below |
| `dec_commit_finisher` | decided transient 2026-12-06 18:00 (RC5): reruns replay nothing - 1 mismatch then 10, epochs all different, grid + no-sync chain BITWISE both runs |
| `dec_gdn_parity` | **fixed and verified green on the card 2026-12-06 18:12** (`ctest -R dec_gdn_parity`, 3.96 s): the sm_89 build skips the cluster-only 32-row tree section, the tail coverage runs (`82c9d083b`) |
| `dense_tc_parity` | **fixed and verified green on the card 2026-12-06 18:45** (`ctest -R dense_tc_parity`, 4.50 s): Ada wide I8ROW windows chunk through `dense_sk` (`7fb036349`); the wide kernels' Ada arms stay open item 3 |
| `kv_stream_parity` | decided transient 2026-12-06 18:00 (RC8): two reruns - one clean PASS, one single failure at new pos/block (8383/284 vs 9824/1980, 12444/1308, 15326/1980); no code mechanism found |
| `i8_gemm_epilogue_test` | **fixed and verified green on the card 2026-12-06 17:11** (`ctest -R i8_gemm_epilogue_test`, 0.45 s): the sm_89 build checks the epilogues on the GEMV route and skips the Blackwell ring's sizes (`a0d3fe858`) |

**Suite sweep 2026-12-06 19:05 (`ctest -L gpu`, all four fixes in):** the cold pass stood 8 red - five never-seen
names (`qsa_prompt_attn_parity`, `prompt_split_state_test`, `route_prior_parity`, `dec_commit_parity`,
`gdn_chunk_parity`) plus `dec_gdn_parity` and `kv_stream_parity` (both green alone minutes earlier) and
`dec_commit_finisher`. `--rerun-failed` right after: **7 of 8 green with zero code changes**; the finisher stayed
red with six all-new epochs (27/111/119/144/163/167/180 - every earlier run's set was different too) while plain
parity, nothing-pending and the no-sync chain stayed BITWISE again. The RC5/RC8 signature at suite scale:
non-repeating, position-random, host-compare sections, sustained load; none of the four fixes' code runs in the
five new names. Suite stands **156 green, 1 red (RC5 class)**. Decode benchmarks remain owed; the serve pytest is
dropped (user, 2026-12-06): the pre-merge run's 11 serve pytest reds were all port 8080 busy - environment, not
engine reds.

**Suite sweep 2026-12-06 21:0x (the full `-L gpu` rerun owed by open item 4, wide arms in, `72e1fcae4`):** the
cold pass stood 11 red - `checkpoint_transfer_test`, `prompt_split_state_test`, `pool_encoder_parity`,
`gqa_far_parity`, `pair_snapshot_parity`, `dec_commit_parity`, `dec_commit_finisher`, `dec_commit_lazy`,
`iq_multi_parity`, `kv_stream_parity`, `dec_moe_parity_kq` - and the immediate single-run rerun: **11/11 green
(100%, 80.75 s), zero code changes**. Transient (hardware) class: none of the names runs any `dense_tc` code
(`iq_multi_parity` shares only the `native_mmvq.hpp` header), 8 of 11 have a documented transient history in the
PLAN/git records (RC5 class; the sticky `prompt_split_state_test` :235/:208; `pair_snapshot_parity`'s
`word_copy_list ... DIFFERS`; `iq_multi_parity`'s `1 of 16777216`), the other three (`checkpoint_transfer_test`,
`pool_encoder_parity`, `gqa_far_parity`) never appeared in PLAN before - the same never-seen-name signature as
the 19:05 five - and every failing check is a device-to-host compare (`state differs`, `not resident as its
host copy`, `DIFFERENT`, `DIFFERS`), the class's own fingerprint. Cold reds per full pass grew 8 -> 11 in two
hours: the fault is progressing, and with memtest already red at #13 another suite before the memory is fixed
measures the RAM, not the code. Nothing to fix at `72e1fcae4`: every kernel section, `dense_tc_parity` among
them, passed cold; the wide arms are exonerated at suite scale.

**Decode measurement 2026-12-06 21:2x - the first A/B-harness Q5_K_XL row, self-recorded baseline:**
`bin/basalt-bench --model Qwen3.8-FN-UD-Q5_K_XL.basalt --engine $PWD/bin/basalt -t conv,struct,prose -r 2
--seed 7 --gpu 0 -o json --logs DIR -- --kv int8` from the repo root, main card, serve stopped for the run -
conv 42.08 ±1.55 tok/s (accept 63.5%, draft tok 2.65), struct 60.05 ±0.14 (97.5%, 6.95), prose 41.85 ±0.12
(53.6%, 2.48); engine ready in 20 s, weights 97.4 GiB in 18 s, `sm_mhz_after` 2730, `mem_mhz_after` 11251. The
row is a no-regression check, not a wide-arms delta: decode windows are T<=8 (`window_share_by_t`, struct 98.7%
at T=8) and the wide arms only run past 8 columns. prose 41.85 sits close to the owner's Q5 hand runs (45.8,
second window 43.8 - a different harness shape: fresh 188 GiB kit, ctx 204800). Caveats before quoting it: the
engine stamp reads `d8a76fb780-dirty` (binary built 19:43, the arms committed 19:45 - the code is in, the stamp
one behind; rebuild before the next pair so rows self-identify), `vram_free_mib 286` at READY wants one idle
`nvidia-smi --query-compute-apps=pid,used_memory --format=csv` to confirm nothing shares the card (the numbers
show none of the documented co-resident-serve contamination), and conv's ±1.55 is its rep-to-rep acceptance
swing (60.2 vs 66.8%, 1006 vs 1050 tokens) with clocks flat - judge spread on struct/prose.

## GPU failures - root causes (one at a time)

Root causes below are from the pre-merge run (`f00b8a75`, live serve kept) and hold until re-triaged: the
serve pytest's 11 reds there were all the live serve holding port 8080 while `serve.server.main()` starts on
the default port (`[server] error: port 8080 is in use (--port N)` before the asserts run) - environment, green
with the port free; the run stood 1868 passed / 19 skipped otherwise. RC4/RC5/RC6 are the three GPU reds still
carried in the post-merge run above; RC7/RC8 triage its two new ones; RC2's `platform_cpu_test` is still the
CPU suite's only red.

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

Fixed 2026-12-06, the native route (`df189c261`): `hc8_down`'s cluster exists only to meet the per-stream partials,
and `hc8_up` was always cluster-free - so the sm_89 arm takes the streams in one block per row group through the
block's own shared memory (`hc8_down_ada` in [hc8_gr.cu](src/models/qwen4exp/kernels/hc8_gr.cu)), keeping the slice
split, accumulation order, reduce-scatter, NW sum and stream-combine order term-for-term: same bits as the cluster
arm, same global traffic, no clusters. `hc8_gr_read_multi` no longer refuses; Blackwell builds launch the cluster
kernels verbatim. The resident-weight TMA pipeline stays off Ada by its own runtime gate (`dev_info().ok` wants
`major == 12`). Test side (`32f227c49`): `Err::add` poisons on NaN (the false `mixed` pass was NaN-blind) and the
row-slice tolerance moved to 5e-5 for sm_89 cuBLAS's summation spread. **Verified on the card 2026-12-06 18:33**
(0.79 s; reads at quantization level, `rs`/`R'` ~1 ulp, token-count independence bitwise, `gr_read` bitwise, slices
1.6-1.7e-05). First bench baselines (`--bench`, cold-L2 reads, weights-only GB/s denominators): read T1/T3/T8 =
38.3/49.9/89.4 us vs bf16 fused_gr 45.4/51.2/69.1 - copies win at decode widths, at T>=8 the read is R-activation
bound (the down kernel re-reads R per row group in both arms, 41 MB of L2 traffic at T8). Products on copies are
within 2-3% of bf16 (dequant-to-scratch route); the dequantize loop's 1.6 TB/s line is L2-warm, above DRAM speed by
design of that bench section.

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

Decider ran (2026-12-06 18:00, two more runs): nothing replays. One run matched the decider's clean side (1 mismatch,
different epoch); the other produced **ten** across the two per-epoch-comparing sections (grid epochs 17/23/28/39,
200-loop 88/95/121/142/177/186, variants 0/1/2/4, n_keep 3..8) — while `dec_commit parity` plain, the nothing-pending
check and the no-host-sync chain all stayed BITWISE, as in the first run. Inputs are bitwise-restored every epoch, and
variant 4 (commit synced before the finisher — it drains zero items, a provable no-op) also "differs", so a protocol
race has no consistent shape; what the three always-failing sections share is the per-epoch volume crossing the
D2H + memcmp comparison path (snapshot copies to fresh host vectors, every epoch, ~75 MB) — the chain section runs
the harsher protocol and compares once, and is clean. Concentration in the comparison path on a box with documented
host-RAM instability fits; the atomic-chain hypothesis predicts timing-correlated, location-consistent failures,
and these look uniform-random. **RC5: transient (hardware) class, not actionable in code.** Revisit trigger: the box
passing a full memory test and the mismatches then still recurring — then instrument the diff location (which array,
which bytes, how many bits flipped) before anything else.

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
so nothing runtime reaches the 32-row ceiling — the live serve is unaffected. Fixed 2026-12-06 (`82c9d083b`): the
StorageW=32 section is guarded `#if BASALT_CUDA_CC >= 90` with a skip note (the i8_gemm_epilogue_test pattern), which
restores the tail coverage. The guard is the end state, not a stub: the 32-row tree only exists because the sm_90+
cluster kernel can keep 32 rows' state resident, and the scheduler never asks for a wider window on any arch — there
is no engine work waiting on it. Verified on the card 2026-12-06 18:12: `ctest -R dec_gdn_parity` passed (3.96 s),
skip line printed and the seg/commit tail reached.

### Root cause 7: `dense_tc_parity` - wide int8-row windows fall to layouts whose f32 tree is not the `dense_sk` one

The `dense_tc`/`dense_tc_pair` int8-row (type 1001) support is new in v0.7.0 (upstream grew these cases into the test
too; pre-merge `dense_tc_supported` refused 1001, so the red could not exist before). The contract: a window's columns
carry one fixed set of bits at any T. T <= 8 runs `dense_sk`, whose float tree is pinned term-for-term to upstream's
int8 ring layouts (dense_sk.cu:6-10): K=2048 follows the pair kernel (Q=2, per hb `(c0+c2)+(c1+c3)`), K=4096 the
24-warp one-matrix kernel (Q=6, per hb `((c0+c6)+(c1+c7))+c2+c3+c4+c5`), `(h0+h1)+(h2+h3)` last. Past 8 columns
upstream runs the `dense_w8a8` ring, same tree; both wide routes are refused below sm_90 (dense_tc.cu:1688, :1694),
so Ada windows > 8 columns run the 8-column tail loop -> `launch<1001>`, whose `layout_of` picks by shape — and only
the tile layout reproduces the pinned tree (8 warps Q=2: the reduction at dense_tc.cu:695-696 groups per hb as
(w0+w4)+(w1+w5)+(w2+w6)+(w3+w7) = `(c0+c2)+(c1+c3)`). The two red lines are exactly the two shapes that leave the
tile layout on this card (RTX 4080 SUPER, 80 SMs):

- `kv I8ROW 2048 x 512` - 32 tiles <= 80 -> the `one` layout, 24 chunk-residue warps: at K=2048 only residues 0..3
  have work (warps 16..23 add exact +0), per hb `((c0+c1)+c2)+c3` != `(c0+c2)+(c1+c3)` -> 22767 columns differ bitwise.
- `out I8ROW 4096 x 2048` - 128 tiles > 80 and the 128 KB tile smem > the 90 KB cap -> split1 ring, 4 warps: per hb
  the eight chunks sum sequentially `((((((c0+c1)+c2)+c3)+c4)+c5)+c6)+c7` != the pinned 24-warp chain -> 116478.

Everything else fits: the tile-layout cases (q/qkv 2048x8192, z 2048x4096) and every `dense_tc_pair` case (the pair
kernel is Chain<4>'s tree) pass bitwise, and both red lines pass the test's vs-native numerics at <= 2.4e-07 - a
1-ulp-class sum-order difference, so values are right and only the bitwise T-contract breaks (the same column differs
between a decode call and a wide window). No sm_120 exposure: past 8 columns the ring (or the wide kernels) is the
only route there, and upstream CI never runs the tile-loop layouts for 1001. Engine blast radius: a dense-i8 pack's
qwen4exp int8-row projections (q, k/v, out, GDN qkv/z) give T-dependent bits on sm_89 - rounding-scale numerics, a
broken invariant; the live serve on Q5_K weights does not take type 1001.

Fix applied first as the bitwise route (2026-12-06, `7fb036349`): `dense_tc`/`dense_tc_pair` chunk a wide I8ROW
window through `dense_sk` itself (≤ `kMaxCols` columns a call) on Ada builds - each column literally runs its
decode call's kernel, so the T-contract holds by construction; gate falls back to the tile loop for shapes
`dense_sk` refuses; pair windows take the two-matrix call. The fast route stays open (open-list item 3): give the
wide kernel family (`launch_wide_one`, kWideOne/kWideTile/kWideS) the Ada staging arms the tile/one/pair blocks
already carry (`dtc_stage`/`dtc_stage_rows`, arrival-counted mbarriers, test_wait spins - dense_tc.cu:382-415, the
pair's arms at :990-1035), ungate the two `wide_ok` branches (the `dense_w8a8` gate stays - different unit), verify
all four trees against `dense_sk` in the test, then bench. **Verified on the card 2026-12-06 18:45** (4.50 s, all
lines bitwise). `mid_chain_parity` skipped as designed - it stands or skips on `hc_fused_supported()` (the fused HC
read is sm_120's), and it skipped in the full run too; `dense_tc_parity` carries the shared-tree coverage here.

### Root cause 8: `kv_stream_parity` - no code mechanism; the transient (hardware) class, reruns decide

The segments section is upstream's (predates the fork tip: `a92816f0a`, `a9468e5cf` are ancestors of `f00b8a75`, so
this exact test ran green pre-merge). The failures: 3 of ~343563 selected blocks "not resident as its host copy"
(pos 9824 and 15326 on slot 1 around block 1980, pos 12444 on slot 0 block 1308) and printed streamed-vs-solo twin
miss deltas of +1/-7 on two slots - while all 184 windows' attention checks (streamed vs resident, streamed vs solo,
bitwise) pass, no map-inversion check fires, and overflow stays 0.

Static forensics found no writer that could do this. The only writers of a streamed map's arrays are
`resolve_block`/`copy_misses`/`reset_kernel` (kv_stream.cu - unchanged by the merge); the window loop is one stream
with a `cudaDeviceSynchronize` before the host check; the seg resolve receives the identical row slices the solo
twin gets, block per distinct map, and both counters' lookups agree exactly; the attention only reads the page table
(qsa_dec_attn_body.inc:186/498/873 - G=12 INT8 takes `attn_chunk_v2`, which the merge did not touch), and on sm_89
PDL is a no-op anyway. Across the whole merge the test's support path changed one constant - `kQsaSegMaxRows 64->256`
(buffer sizes; windows stay <= 16 rows). One correction from the reruns: the streamed-vs-twin **miss-count** deltas
are not a corruption signal - the miss list is claimed through `atomicAdd` contention (kv_stream.cu:128), so block->
slot assignment and with it eviction order vary legitimately between runs, and even the clean rerun shows slot
deltas (7280 vs 7281, 7523 vs 7528) and the batch sections' miss totals wobble run-to-run (71306/71284/71289) while
lookups match exactly - the test's own header says the maps are compared "by what they serve, not page by page".
The anomaly is therefore only the residency/byte-equal failures themselves.

Decider ran (2026-12-06 18:00, two reruns): run 1 **0 failures**, run 2 a single failure at **new** pos 8383/block 284
(different slot, block and position from all three originals). No position repeats, the attention checks pass in the
failing windows, the residency/bytes facts cannot change after the pre-check `cudaDeviceSynchronize` in code - sparse
one-bit-class corruption over ~1 GB of pool + pinned-host-copy traffic, the same class as RC5. **RC8: transient
(hardware) class, folded into the RC5 note; no code action.** Revisit trigger: same as RC5 (a memtest-clean box that
still fails this).

### Root cause 9: `gdn_chunk_parity` - the new chunk kernel is 2.5e-03 from the CPU double where its old twin is 1e-07

Logged 2026-12-07, and it is not an RC5 flake: standalone runs reproduce the same numbers in 2.2 s, before and after
the thin-kernel tile tuning (`1aee92ad7` touches no GDN code - the name was already failing on the unported tree,
where the suite run also hung it into a 20-min unreaped driver-cleanup zombie). Yesterday's sweep greened the name on
`--rerun-failed`, so the state postdates that sweep. The report: head 17 new output 2.51e-03 (worst 3.54e-03) and
head 47 2.52e-03 against old output 1.27e-07/1.25e-07; the split-at-1397-vs-one-call check 2.69e-03 worst 4.48e-03.
The old kernel and the CPU double agree at 1e-07, so the reference and the machine are fine and the new chunk kernel's
arithmetic or its chunk-boundary handling is what moved. Triage owed; untouched by this session (scope was the thin
kernel).

**Closed 2026-12-07 (v0.7.1 merge), cause unidentified.** `gdn_chunk_parity` passes standalone (14.9 s) on the merged
tree `0a5a219dd`. The attribution hunt over `29b8870c7..82946e650` found no upstream commit on the chunk kernel's
path (no touch to `gdn_prompt.hpp`/`.cu`, the test, or its include chain - `q8_mma` is not in it), and the fork's own
diff of the test was the multi-device CC skip only. Flagged oddity: the name was green on the 12-06 rerun, red on the
pre-merge tree, green again on the merge, with nothing in the diff that moves its bits. Reopen on recurrence; if it
recurs cold, it joins the RC5 class discussion with a GPU-arithmetic twist.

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
- `dense_tc.cu` dispatch: the wide int8 launches carry their Ada staging arms since `72e1fcae4` (`dtc_stage_rows`'
  cp.async replaces `cp.async.bulk`, the trees follow dense_sk's route below sm_90); `dense_w8a8`'s wide-window rules
  and the pair wide kernel stay `#if BASALT_CUDA_CC >= 90`, so pair windows still chunk on Ada. `dense_sk` (plain CUDA
  C++) stays live at ncols <= 8.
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
3. **wide verify windows** (the wide int8-row kernels' Ada arms): landed at `72e1fcae4` and measured on the card - all
   I8ROW cases bitwise exact, and 1.2-1.3x at T=16 rising to 2.7-3.3x at T=224 over RC7's dense_sk chunk route, which
   they supersede for single-matrix windows (the bench's 8-column column on these shapes *is* that route). Not yet at
   the fork's bar, and the reason is not the staging: the kernel takes its activations from L2 once per 16-row weight
   tile with 4-byte `__ldg`s (q I8ROW at T=224: 512 tiles x 0.5 MB = 264 MB of L2 re-reads, 1.3 TB/s effective - 205 us
   where the weight bytes alone are 9.4 us at the 1.79 TB/s floor and `native_mmvq` is 87 us), its ring is `nslot` = 1
   in Ada's 100 KB smem so a CTA never overlaps staging with compute (only its sibling CTA does), and there is no
   split-K, so a narrow `n_out` leaves the card mostly idle (kv I8ROW's 512 rows = 32 tiles = 32 blocks on 80 SMs,
   0.27x native). Next: stage/vectorize x and widen the output-row span of one x pass; split-K for narrow `n_out`.
   Untouched half of the item: the S-quant types' and the pair windows' wide calls still run the <= 8-column chunk
   route - the default-set bench shows `dtc us` equal to the 8-column column at every T, and slightly worse at T=64.
4. **HC down projection 320 x 10240 - the width invariant, restored by our own kernel.** The pin probe found no cublasLt
   algorithm valid at every width for this shape, so it ran `cublasGemmEx` width by width and the bits drifted with the
   chunk's width: differing values at T=300 and T=700 only, ~98% of them, worst 4e-4 = last-mantissa scale, enough to
   flip a greedy argmax between near-tied logits.  Landed and verified on the card: the shape takes the thin kernel like
   the N <= 256 products, its block's M tile following the row count (BM 16/64) and K split between blocks (grid.z, FP32
   partials in the Gemm's idle cuBLAS workspace, fixed-order reduce).  The split count is a figure of (N, K) alone -
   never T, never the card's SMs, unlike i8_gemm whose int32 partials make grouping free - so every card and width gives
   one set of bits; S=8 here, the N <= 256 shapes keep their S=1 bits.  `prefill_width_test` carries `hc_down` in its
   invariance list and passes both dtypes; `--diag-batch-check` cannot see width drift (it compares at equal
   `--prefill`), and the engine's own log carries this shape's `no one algorithm` warning, so the route is live end to
   end: the same 1200-token prompt through `--prefill` 4096, 900 and 400 returns 32 identical output ids in all three
   arms, the `no one algorithm` line in every log, and the warned arm loses nothing (prefill 822/572/449 tok/s, decode
   38.4/35.5/35.3; TTFT is ~14 s of model load, not the GEMM).  Re-measured warm with the three-way `--time` timer:
   T=1 5.7 us - the 6.5 MB of weights sit in L2, hence the 1134 GB/s - beating cublasLt's own best, 6.9 us at split-K
   43; T=512 55.2 against the library's best 26.9 at split-K 8, so the thin route gives up 2x at chunk widths and the
   headroom is bit-free levers only (BN, pipeline depth), never T or SM counts - that was then, the tile tuning below
   took it to 34.7.  `build/lt_sweep` (gitignored) asks the
   pin's own question for this shape: cublasLt lists no splitk-1 candidate at any width (splits 2..43 at T=1, 2..10 at
   T=512) - no algorithm can ever be pinned here, so the warning is permanent.  The odd 147-199 TFLOP/s cuBLASLt rows
   are real, not a timer fault: this 4080 SUPER boots with the gpu-unlock-ada kernel module, whose matched evidence on
   the same PCI id (10de:2702) puts BF16/FP16 -> FP32-accumulate tensor issue at exactly 2.00x stock (cuBLAS GEMM
   4096^3 98.7 -> 190.7 TF/s; INT8, dp4a and scalar unchanged; a warm reboot reverts to stock).  The ceiling is then
   80 SMs x 1024 FLOP/clk x the measured sustained 2.73 GHz = 223.6 TF/s, and cublasLt's own best for ssm_out at
   T=4096 measured 202.9 of it - the pinned algorithm runs 646.7 us there, 98% of that best.  Every TFLOP/s ceiling
   quoted from this box is the unlocked boot's; a stock card halves it.  The unlock moves rate only - its determinism
   checks pass bitwise - so #132 is untouched by it.  `build/lt_sweep` and `build/lt_splitk` (gitignored) ask the
   pin's own question for this shape: the T=512 heuristic list that `pinned()` samples carries no splitk-1 candidate
   (splits 2..10; T=1 offers 2..43), so none can ever be pinned and the warning is permanent; the oddity that the
   T=4096 list does offer three splitk-1 blobs resolves the same way - they pass check, determinism and width
   against each other, yet run 66-69 us at T=512 against the thin kernel's 55.2.  The fixed-split-K question is
   settled: over the union of the heuristics at T=1/512/4096, requiring AlgoCheck at every probe width, two repeat
   runs bit for bit, and agreement over the full output overlap across widths, 15 of 23 blobs pass - a pinned
   split-K's reduce order is bit-stable.  Best: splitk-8 at 27.1 us at T=512 (library best 26.9; ~124 of the 142.3
   TF/s this narrow-N shape itself reaches), but 20.6 us at T=1 against the thin kernel's 5.7, and its 40 MiB
   workspace exceeds the Gemm's 32 MiB pin workspace; the only passer inside 32 MiB is splitk-4 (20 MiB, 29.1 and
   20.6).  Rejected: ~2x on this one product at chunk widths is not worth ~-2.5% decode; the thin kernel stays, and
   its tuning target is the ~27 us territory at T=512 (BN, pipeline depth).
   The tile tuning landed (`1aee92ad7`): `build/thin_bench` (gitignored) swept tiles at T=512 at full boost, the
   winner is BM 128 / BN 64 / ST 2 / NW 8 at 37.9 us against the shipped 64/32/3/4's 59.2 - the wide tile halves X's
   L2 re-reads and its 48 KB smem fits two blocks per SM, 160 blocks with no straggler wave.  `thin_split_t` picks it
   as a third bucket at `kThinWideT` = 384 rows; below it nothing changes.  Engine timer: T=512 34.7 us (was 55.2,
   x1.59), T=2048 146, T=4096 311; T=1 stays on the untouched 16-row path (6.3 vs the recorded 5.7, DVFS burst
   noise, path bit-identical) and the width gate is clean at 37-700.  What the tuning did not do is reach 26.9: at
   T=512 every walk-of-K geometry plateaus at 38-46 us - per-SM L2 read bandwidth on the X re-reads is the limit,
   only less traffic goes under it, never another geometry - this design's floor, and the rejected split-K pin the
   only thing that ever beat it.  Flagged oddity, pre-existing and untouched: T=300 costs 59.2 against T=512's 34.7,
   the narrow 16-row bucket re-reading all of W once per 16-row tile (19 row tiles at T=300).
   The acceptance-and-swaps audit is done too, and its answer is sharper than the suspicion: the width disagreement
   is main-path bits, born in the prompt read, and the CPU expert tier is one proven channel of more than one.  With
   `concur9_logit_hash` extended to the generate windows (`6607e203b`), the 1200-id prompt at `--prefill` 4096
   against 400 hashes every kept row's head logits, and all 33 rows differ - from the first row, the T=1 window
   straight after the prompt, before any draft path can matter - while all 32 greedy output ids stay equal: argmax
   luck, not invariance.  The prefill CPU tier picks experts by per-chunk row counts and cache placement, both
   width-driven (7354 (layer, expert) pairs run on the CPU at chunk 4096, 19593 at 400x3, share 0.60), and CPU
   experts round differently - now proven, not just commented: the same width at share 0.6 against 0 hashes
   differently.  At share 0 every row still hashes differently at the two widths, so the GPU prompt path carries at
   least one further width channel.  Ruled out here: the thin hc_down product and the pinned dense products
   (`prefill_width_test` passes its widths 37-700; the thin kernel's split is shape-pinned by design) and GDN, whose
   16-token internal chunk boundaries coincide at both widths - its per-call stripe cost model stays a candidate,
   beside the expert resident/streamed plan's shape and attention.  MTP acceptance (22/31, 21/32, 21/31; reruns
   20/30, 21/31) and expert-tier swaps (192 vs 288) are downstream consequences, not channels; the decode tier is
   bit-preserving by design (scaled quantizer, a hit reproduces a miss).  The full-prompt gate landed as
   `tools/width_identity.py` - one engine per width arm, the four bench fixtures (16672-id prefill last), everything
   but the chunk pinned.  On UD-Q4_K_XL (4080 SUPER) at widths 4096/900/400: the three single-chunk prompts' 96
   rows are bitwise equal (the control), and all 32 decode rows of the multi-chunk prompt differ from its first
   (pos 16671), greedy tokens equal; at `--prefill-cpu-share 0` the same holds - the share-0 channel reproduces.
   The arms' setup logs are identical (expert cache 2630 slots, same plans), so no static plan moves with the
   width.  The oddity explained: a serve read re-derives the chunk (the asked 4096 reads the 16671 tokens at
   3584; 900 and 400 keep theirs) and `cpu_select` takes only streamed experts with <= 8 rows
   (`kernels::cpu::MAXT`) - none has 8 rows at a 3584-token chunk, some do at 900 and 400 - so the share is a
   no-op at the 4096 arm and bites at the others.  Wider share-0 arms (256/512/1024/1920, one pack): each
   width hashes its own at pos 16671, the short prompts' 96 rows stay equal - the channel is inside the
   multi-chunk read.  What looked like run-to-run drift (two 1024 arms differing) was the startup PCIe probe:
   it autotunes `pcie_frac` (the PCIe share of the missed experts in the decode windows), and probes of 11.3
   against 18.3 GB/s (fracs 0.31 against 0.50) flip the multi-chunk hash at 1024, while fracs 0.49-0.51
   reproduced it exactly.  The gate's BASE pins `--reproducible` (the driver's 28.4 GB/s link rate, untimed,
   frac 0.55 every start), verified after the pin: 1024 four starts bitwise, 900 at share 0 four starts
   bitwise - and the 900 arm at share 0.6 was the probe's victim, its hash moving from the frac-0.49 start
   to the pin's.  A 1920 against 1024
   pair proved a second, real channel: cross-request state.  With the frac and the cache size both pinned
   (`--expert-cache 3000`: both arms keep 3441 slots, no resize mid-run), the single-chunk prompts - read at
   38/98/19 tokens into chunk-256 parts in both arms - still drift: the struct prompt's 13 tail rows and
   every row of the 16671-token prompt, and prose's rows too when the cache size could move; which
   single-chunk prompt drifts shifts start to start, greedy near-ties.  The micro level is green on this
   card (`quantize_act_parity`, `s2_expert_grouped_parity`, `native_expert_parity_q8k_quant`): a hit
   reproduces a miss at the kernels.  The concrete injector is `warm_prompt_path` - it warms the prompt path
   with two synthetic prompts sized by the asked chunk (`chunk + 1` and `chunk / 2 + 257`,
   `serve/qfn_serve.cpp:164`) - the knob for it landed (`--prompt-warm N`, `143b0706b`), and it settles
   the warm channel at the short prompts: a 1920 against 1024 pair warmed at 1024 in both arms (both
   read 1025/769, cache 3441, frac 0.55) leaves the three single-chunk prompts bitwise equal, only the
   16671-token band still differs.  The warm size is an injector by itself: unpinned, the 1920 arm warms
   at 1921/1217 and its struct decode hits 2285 at its own fingerprint; pinned at 1025/769 the same arm
   hits 2299 and lands on the 1024 arm's bits, its 13-row tail gone.  Cache membership moves bits at the
   pack level even at one width (a 1-slot against a 3441-slot cache at 1024 flips conv and prose tokens,
   struct's stay equal; the reserve moved with the cache, so the read-side pairing is untested).  A
   caveat on the gate's own replay: repeated, the pinned-warm pair's first 1024 arm missed 2 conv, 2
   prose and 7 prefill hits and moved the bits of all four bands, with the cache and plan boot lines
   identical; its repeat stood bitwise with the earlier 1024 arm (same warm size, the pre-knob binary)
   over all four bands, its prefill band included.  Odd number flagged: the first pinned-warm pair read
   as a failed warm pin (conv from its row 0), and was the flaky arm, not a width channel.  The 1920
   prefill band moved its fingerprint in all three runs, twice at equal hits - the multi-chunk band is
   not bitwise stable run to run, and its rest width dependence cannot be attributed before the serve
   replay is pinned (or memory repairs exonerate it; the flake is RC5-like, ±2 hits, never repeating).
   Flake attribution (ladder `--exp concur9_logit_hash`, `80460dc30` + `7f1da1c3b`): one single-chunk 1920
   prefill at share 0, cache 3000, warm 0 - the flake is exactly one staged slot's device bytes (tag 13,
   hashed on the copy stream after its DMA) of 15944, its host source pointer identical ASLR-normalized
   (tag 15), and the same novel value pair re-presents itself on the compute stream 18 layers later (tag 9) -
   a persistent wrong value, twice measured, not a hash artifact.  The plan never differs; only delivered
   bytes do.  Load-time arena hashes (tag 20, 21878 complement experts, 64 GiB) match across 20 runs; and
   levels carrying that 64 GiB pre-hash flake 0 of 20 against the level below's 2 of 10 - the probe reads
   enough to shut the window, so it sits at 13 and 15+ only.  Level 14 (pre-hash dropped, 2 flakes in 12 -
   the flake's own rate) settled it: each flaky run holds exactly one expert whose PAGE-LOCKED ARENA BYTES
   themselves differ at the run's end hash (tag 22) - l14l at layer 7 expert 428, l14h at layer 41 expert
   177 - and its staged device hash (tag 13) diverges at that same (layer, expert) with the source pointer
   identical ASLR-normalized.  The host bytes moved; the DMA carried them faithfully; everything downstream
   is routing cascade.  The copy path and the engine's scheduling are exonerated - the flake is DRAM bit
   flips in the arena, the same fault as memtest hammer #13, no native fix owed.  The level-15 ladder
   (tag 16, host bytes hashed at the DMA issue) closed the thread - one flake in 12, and its three arena
   witnesses agree: the load-time hash (20), the host hash at the DMA issue (16) and the run-end hash (22)
   all hold the SAME wrong value for the one expert (l 31 e 470) - the flip predates the run's copies, the
   bytes then sit stable all run - three timed reads returning one hash, no read glitch.  Level 13's 20/20
   clean load hashes were luck at the ~1/12 flip rate ((11/12)^20 is 18%), and the 64 GiB pre-hash washes
   flips away the way scrubbing does, which is why levels carrying it flake 0/20.  The flake thread is
   closed.
   CPU tier width-safety landed with this change: a (layer, expert) pair goes to the CPU iff
   splitmix64 of the packed pair id passes a gate set by --prefill-cpu-share, so the pick reads
   neither cnt, row order nor chunk width; hot experts split into MAXT-row jobs; the share is the
   expected fraction of the layer's routed pairs.  Retuned on a 16672-token prefill at width 1920:
   0 -> 27285/28973 ms (two runs), 0.05 -> 25913, 0.10 -> 24507 (fastest, two grid steps of margin
   before the CPU-bound cliff, 0.20 -> 31997); default 0.6 -> 0.10.  Share 0 is the gates' control
   and a natural no-op, and there the w1920 prefill hash still moved between two identical runs
   (ec4511844415a453 -> 017a42dd6601ca73) while 1024 and 400 repeated bitwise: the width
   dependence is upstream of the tier.  Structural cause found: the cache plan is width-shaped
   (w1920 lends 743 prompt slots, 3094 elastic slots, 68.59 GB complement; w1024: 574, 3095,
   68.06 GB), so the resident expert set the tier's predicate reads differs by width before any
   expert is chosen; no width gate on multi-chunk prompts can read green until that plan is
   width-shaped no more (the band's run-to-run flake is the RAM fault, settled above).
   Next: the multi-chunk channel - the width-shaped cache plan first, then the GDN stripe cost,
   expert resident/streamed plan shape and attention stay candidates (chunk-boundary K/V rounding
   being by design); then item 5's cp.async mid chain design.
5. **Fused HC read + mid chain (`hc_fused.cu` + `mid_chain.cu`) — landed with native `sm_89` FN `out` projection (2026-12-09):**
   Root cause of the prior Q8_0 parity gap: Flash-Next `ssm_out` (`6144 -> 2560`, 160 tiles) exceeds any Ada SM count
   (80 SMs on 4080 SUPER, 128 on 4090), so `dense_tc_layout` selects `split1` (`Q8_0`/`Q6_K`/`Q5_K`/`Q4_K`/`IQ4_XS`)
   or `tile` (`IQ3_S`), while `mid_chain_out_exact` accepted only `one`/`split2` — leaving `a.out = false` on Ada.
   Re-landed both `sm_89` `cp.async.cg` pipelines (with the `ldsm_x4` volatile+memory fix intact) and added native
   `sm_89` `out`-phase support for `split1` (MT=2 2-tile-parallel 8-warp compute + 4-slot `cp.async.cg` chunk-ring
   streamed by warps 8..15, `XFrag` overlapped before `cbar()`, `qkv`-first split `-4` on `G >= R_HV + 16` so `z` on
   32 SMs overlaps `rec` on 48 SMs) and `tile` (`8`-warp reduction), keeping `dense_tc.cu` untouched and bitwise-exact.
   - **Parity (4080 SUPER, `CUDA_VISIBLE_DEVICES=0`):** `ctest -R 'hc_fused_parity|mid_chain'` **5/5 Passed (38.6 s)**,
     bitwise across all Flash-Next and A3B grids/types (`output projection in the chain` verified on both).
   - **Microbench (4080 SUPER):** `hc_fused` hot T1/T4/T8 = 12.5/17.4/26.2 µs vs 19.1/33.6/78.5 old (1.53–3.0×;
     read+router T8 43.3 vs 91.1 µs); `mid_chain` vs 3 kernels (cold, incl. read L2-miss): Q6_K T3/T5/T8 =
     90.7 / 88.5 / 89.8 % (T5 hot 75.0 %, 655 GB/s), Q8_0 (all 36 GDN layers of UD-Q4/5/6_K_XL) T3/T5/T8 =
     96.3 / 95.7 / 97.3 % (`nsys` actual `k_mid` kernel median **119.7 µs** for 64.6 MB = **540 GB/s**, 87 % of the
     card's 625 GB/s DRAM limit, vs ~118.2 µs sum of 3 kernels + launch gaps; `Q8_0` `mid_chain_parity` delta is
     partially masked by L2 eviction of the two surrounding `hc_fused` reads).
   - **End-to-end A/B (4080 SUPER, `basalt-bench -t conv,struct,prose -r 2 --seed 7 --gpu 0 -- --kv int8`, clocks
     flat 2730/11251 MHz, separate `--logs` dirs):**
     - **UD-Q4_K_XL (0 SSD spills both arms, clean back-to-back pair, matching acceptance):**
       OFF (`6430dfbb59`) `70.67 / 108.42 / 72.00` tok/s (`struct` 71.28 ms/win) →
       ON **`72.30 / 112.44 / 74.16` tok/s** (**+2.3 / +3.7 / +3.0 %**, `struct` 68.59 ms/win = **−2.69 ms**,
       `prose` T=1 17.51 → 16.63 ms).
     - **UD-Q5_K_XL (vs 11:05 `6430dfbb59` OFF):**
       OFF `50.45 / 78.10 / 50.00` tok/s (`struct` 98.96 ms/win, 1751 SSD spills) →
       ON **`51.12 / 80.70 / 53.21` tok/s** (**+1.3 / +3.3 / +6.4 %**, `struct` 96.34 ms/win = **−2.62 ms** vs OFF
       and −0.51 ms vs prior `out=false` ON's 96.85 ms; caveat: `conv` accept 68.8 vs 71.9 %, `prose` accept 66.8 vs
       64.0 % and 1493 vs 1751 SSD spills — judge clean kernel delta on `struct` and the 0-spill Q4 pair).
   Item 4's remaining multi-chunk cache-plan width alignment stays deferred.

### Host health

**Hardware fault confirmed 2026-12-06 ~19:20: memtest86 one quick pass FAILED at hammering test #13** (nothing
before it; the box's earlier nvcc/ptxas/ctest segfaults belong to the same machine). The unstable-RAM diagnosis is
no longer inferred - the hardware-class verdicts (RC5, RC8, and the 7 transient reds of the 19:05 sweep) rest on
direct evidence. Until the memory is fixed (reseat/rerank, one-stick-at-a-time memtest to pin the module, XMP/EXPO
off as the cheap first probe) every deterministic test on this box can cold-fail; rerun-once-before-triaging is
now mandatory, not a courtesy. Suite steady state stands at 156 green, 1 red (RC5 class) with no open code bugs.
Compiler/test segfaults (nvcc, ptxas, ctest) are the same noise; the class evidence behind the verdicts: the
2026-12-06 18:00 finisher/kv_stream rerun pairs (non-repeating, position-random bitwise diffs confined to the
per-epoch host-compare sections) and the 19:05 suite sweep (8 cold-pass reds, five of them names never seen
before, 7 green on the immediate rerun, the finisher's epochs once again all-new) and the 21:0x sweep (11 cold
reds, three never-seen names, 11/11 green on the immediate rerun with zero code changes); the serve replay's
width-identity flake joins the class with a complete evidence chain (item 4: one page-locked-arena expert's
bytes per flaky run, moved between runs, carried faithfully by the copy - a DRAM fault in the arena's pages,
not the engine's).

The agent sandbox saw no GPU until 2026-12-07, when the card was handed to it (`nvidia-smi` and CUDA calls worked
from the sandbox, on GPU 0 = the 4080 SUPER; the dead-driver message before that was real, not a phantom). GPU
suites and single-test reruns still run from the build dir - ctest finds nothing in the checkout root.

## Upstream sync 2026-12-07 - v0.7.1 merged, sm_89 survival pass

`upstream/main` `29b8870c7..82946e650` (147 commits, tag `v0.7.1`) merged into `sync-upstream-2026-12-07` as
`0a5a219dd` (merge: upstream v0.7.1 - the fork catches the line; conflict-by-conflict notes in the commit body).
Follow-up `f356efc69` (tests: the v0.7.1 arrivals take their target gates). Nothing pushed.

Full rebuild clean (949 targets). Survival pass on the merged tree, targeted `-R` gpu names: 8 passed (among them
`gdn_chunk_parity` - RC9 closed above - `gdn_seg_split_parity`, `dec_gdn_parity`, `dense_tc_parity`, `hc8_parity`,
`dec_moe_parity_a3b_kq`), 5 skip-77 as designed. `dec_moe_parity_kq` red in the batch, green standalone (9.3 s) -
the RC5 class signature, no code change. Upstream's `DM_REC_NO_CLUSTERS` mechanism arrived as its own upstream
form (the fork's was upstreamed verbatim), and upstream `40c4079b6` deleted all `dense_w8a8` dispatch: the unit
still builds, with no callers.

Two new sm_89 gates (`f356efc69`, both refuse-77 in the test plus ctest SKIP, the fork pattern):
- `hc_fp8_mix_parity`: the unit's body is a Blackwell TMA FP8 chain (`#if BASALT_CUDA_CC >= 120`), and the sm_89
  stub's `hc_fp8_mix_read()` never lands a copy - the test refuses below sm_120. The mixed-input hc8 design for
  Ada stays open item 2.
- `mid_chain_parity --a3b-parity`: the fused mid chain read refuses sm_89 at runtime (its note: 80 SMs where 16
  are wanted, 101376 B optin smem); when no grid took the shape, the test exits 77. The Ada fused mid chain is
  open item 5.

## Upstream sync 2026-12-08 - 100 commits merged on a branch, tested

`upstream/main` `82946e650..380e45736` (100 commits: serve telemetry/sleep, convert `--exl3`/`--sections-from`
fixes, drafter DFlash2 device tables, #1767/#1248/#1750/#1725) merged into new branch
`merge-upstream-2026-12-08` (from `sync-upstream-2026-12-07` @ `b3dfa7799`) as `84d91a4a2`; the fork's
`elastic_floor_mib()` reserve plugged into every upstream VRAM-room site (serve kv.cpp, qfn_slots, qfn_solo).
Ada fallout, new commits: `b37e7ff2c` gates `fp8_a8_gemm_test` out of the sm_89 build (the test instantiates
the TMA kernel directly - nothing Ada-shaped to check), `b5d0a14d9` gives `i8_gemm_epilogue_test` the Ada
route (arch-guarded lens to kGemvMaxT, bench refused below sm_90). Full rebuild clean; targeted gates green
(14-test batch, 5 drafter names, #217, #221, #231, kv/cache/slots batch of 8); converter pytest 393 passed;
serve pytest 1924 passed, 18 skipped, 11 failed - all 11 are the same Startup/Cli names on clean upstream too:
they need port 8080 and this box's live serve owns it, an environment clash, not a regression. Nothing pushed.
`sync-upstream-2026-12-07` stays the pre-merge safety net; plan work continues on the merge branch unless the
user rules otherwise. An upstream-watch scheduled task re-checks and adapts every 30 min.

**Landed 2026-12-08:** `main` fast-forwards to the branch tip `1dc29cb7b` — main held nothing the branch lacked,
so no rebase was needed and every commit keeps its title. Pre-merge `main` tagged `pre-merge-main-2026-12-08`
(`d908680b9`). Pushed to the fork as a fast-forward, `origin/main` `d908680b9..1606bb2a8`. Upstream moved on
again in the meantime: `25a08270b..5b79371eb`, 32 commits, mostly
serve disk-tier parking and the ScriptGuard line, plus the interleaved text/image prefill chunks.

**Arch gates closed on the 4080 SUPER, 2026-12-08** (the sm_89 build already carried `abe19de52`, `61596b5e3`
and `1dc29cb7b`, so no rebuild): `hc_fused_parity` and the four `mid_chain*` skip with 77 - the fused hc read
reports unsupported and the fused mid chain refuses sm_89 (open items 2 and 5); `dec_moe_parity_nvfp4` and
`dec_moe_parity_a3b` skip with 77 - NVFP4 experts are not built for an sm_89 target. `dec_moe_parity_kq` and
`dec_moe_parity_a3b_kq` are green with the 5060 Ti as the peer card (`2 device(s)`, window test on device 1):
1775 sections bitwise equal, none differing, the peer window rows included on every layer, and no `VRAM kind 1`
section anywhere - the build-target gate doing its job. Two notes. An earlier attempt OOMed in `cudaMalloc`
because the peer buffers go to device 1 and the 5060 Ti was then held at 15.7/16.3 GiB by a live serve - an
environment clash, not a red; the pair is green under `CUDA_VISIBLE_DEVICES=0` too, minus the peer sections.
And the a3b pair's layer 2 window printed `0 entries`: that routing sent nothing to the peer, so the section
compared nothing.

**Full `-L gpu` sweep on the 4080 SUPER alone, 2026-12-08** (`gates_gpu_full_2026-12-08b.log`, 678 s): 165 tests,
144 green, 21 skips, none red. The 5060 Ti was kept out of the run (`CUDA_VISIBLE_DEVICES=0`) - its live serve
holds 15.7/16.3 GiB, and a visible busy peer turns the multi-card units into OOMs. The skips are the designed
ones: `peer_reassign_test`, `window_gemm_two_gpu` and `peer_share_parity` have no second card here;
`gdn_head_split_parity` wants thread-block clusters; the fused hc read and the fused mid chain refuse sm_89 (open
items 2 and 5); `generate_prompt_test` found no model pack; and the card-feature units stand down - `fp8_gemm_test`,
`e4m3_producers_test`, `bf16_chunk_test`, `moe_mxfp8_test`, `q8_gemm_test`, `fp4_dense_tma_test`, `moe_fp4_tma_test`,
`prefill_fp4_test`, `dec_moe_parity_nvfp4` and `_a3b`.

The first pass (`gates_gpu_full_2026-12-08.log`) had two reds, and both were the tests asking the card for a path
the build never compiles - each reproduced on `--rerun-failed`, so no flake:
- `moe_fp4_tma_test` failed its own `tma_fits` check: `moe_fp4.cu` answers `tma_fits` with `return false` below
  sm_120, so an sm_89 target has no NVFP4 expert TMA route at any width. It skips with 77 on that target now,
  the rule `fp4_dense_tma_test` carries (`426a64748`).
- `i8_gemm_epilogue_test` exited 1 with no FAIL, no FAILED and no verdict: the sm_89 pass over that file gated the
  epilogue loops, the stress lengths and the bench, but not `cpu_parity_all`, whose read shapes at 16739 tokens
  reach `i8_gemm.cu`'s refusal - a `std::exit(1)` inside the launch. Its seven read shapes now take the CPU parity
  on the GEMV route (T 8, FP32 and BF16, 0 differ), and the ring's tile routes - persistent, tiny, small, mid,
  the K split, stream-K - stay Blackwell's until open item 1 replaces the ring (`83f23ade0`).

Both green after the gates, the i8 unit in 6.3 s over 53 checks. One-card coverage is still thin where it is thin
by nature: `ds41_peer_parity`, `host_registration_test` and `cvec_parity` pass in vacuo without a peer, and the
`dec_moe` peer sections rest on the two-card run above alone.

**The peer set with the 5060 Ti as the peer card, 2026-12-08** (`gates_peer_2026-12-08.log`, 54 s, run by the user):
6 of 7 green, and the times say the peer sections really ran rather than passing in vacuo - `peer_reassign_test`
0.08 s skip → 0.48 s, `host_registration_test` 0.18 → 0.35 s, `cvec_parity` 0.23 → 0.37 s, `expert_tier_test`
0.93 → 1.14 s, `ds41_peer_parity` 0.09 s of "one card, nothing to compare" → 14.56 s, `peer_share_parity` 0.09 s
skip → 36.90 s. `window_gemm_two_gpu` stays skipped on this box by its own rule, not for want of a second card: it
replays the main card's kernels on CUDA1, the split of one capability, and CUDA1 is sm_120 against an sm_89 build
([window_gemm_two_gpu.cpp:147](tests/kernels/window_gemm_two_gpu.cpp#L147)). It wants two Ada cards, so with a
4080 SUPER and a 5060 Ti it cannot run and stays uncovered here.

## Upstream sync 2026-12-08b + native sm_89 `hc_fused` / `mid_chain` (branch `merge-upstream-2026-12-08b`)

- Merged `upstream/main` `25a08270b..4d6b72839` (57 commits: disk-tier parking, ScriptGuard, interleaved text/image
  prefill chunks, rotated 4-bit KV batch windows, prefill chunking between decode windows, start VRAM accounting) as
  `effa27c79`. Conflicts resolved in `cache_size.cpp` and `qfn_solo.cpp`; CUDA diff audited clean for `sm_89`.
- Landed native `sm_89` cooperative `cp.async.cg` pipelines for `hc_fused.cu` (`88f61d1f6`) and `mid_chain.cu`
  (`dce46d760`) covering both Flash-Next (`N=2560, HV=48`) and A3B (`N=2048, HV=32`).
- **Was pending on the RTX 4080 SUPER box (authored on macOS, not compiled/tested); all three done 2026-12-09,
  results in the bullets below:**
  1. Build `-DCMAKE_CUDA_ARCHITECTURES=89` (`Release`, `BUILD_TESTING=ON`).
  2. Run `ctest -R 'hc_fused_parity|mid_chain'` (all 5 should now run and pass instead of skipping with 77 —
     they did on the pipelines-ON build; at HEAD, with the two reverts in, they skip with 77 again, see
     "State, decision and cost" at the end of this section).
  3. Microbench (`hc_fused_parity ITERS`, `mid_chain_parity ITERS`, `mid_chain_parity --a3b-bench` — neither binary
     takes a `--bench` flag) and end-to-end decode A/B on
     `Qwen3.8-FN-UD-Q5_K_XL.basalt` against the 2026-12-06 baseline (conv 42.08, struct 60.05, prose 41.85 tok/s).
- **Built and parity-green on the 4080 SUPER (2026-12-09):** `ctest -R 'hc_fused_parity|mid_chain'` 5/5 on a full
  rebuild. The two pipeline commits were not correct as authored; one root cause, fixed in `a30243bc0`: `ldmatrix`
  was a bare `asm("ldmatrix…")` — non-`volatile`, no `"memory"` clobber — so the shared read was invisible to the
  scheduler, which hoisted it above `cp.async.wait_group 0` + `__syncwarp()` and fed the tensor cores stale smem.
  `hc_fused_parity` red and `mid_chain_parity` off by 1.07e9 bytes (`mid_chain.cu` includes `hc_fused.cu`, so the
  mid chain's hc phases carried the same defect). Fix: an `ldsm_x4()` helper (`volatile` + `"memory"`) at both the
  `I8` and the f16 site. Swept `src/`+`include/` for the class — only register-only ALU/mma asm stays
  non-`volatile`; the four `qsa_*` `cp.async` helpers have `volatile` but no `"memory"` clobber and need the same
  verdict. Hot T=1 fused read 13.4 µs vs 21.4 µs on the old path (523 GB/s), read+router 19.5 vs 27.6 µs (the
  microbench bullet below is the row taken on the final committed codegen).
- **`mid_chain_parity` rare-diff triage — closed unreproducible.** After the fix one case (`grid 0`, T1-T8, ×20)
  showed 4 differing bytes — one float in `h`, abort word clear — out of ~160 launches of that case. ~500k further
  launches (2 magnitude runs, 4 plain reps, one 100-iter run, eight 40-iter hammers, 4 amplifier runs) returned
  bitwise. Both amplifiers negative: forcing `__ldg` on the three `a.qkv` reads really changed codegen (+378
  `LDG.E.CONSTANT`) and produced no new events, so a non-coherent read of the peer-written `qkv` is not the
  mechanism; and a position probe found no duplicate or overlapping `h` writer (S=128 ⇒ one `ltid` spans exactly
  one head, `write_qk = rank == 0 && head < a.h_k`) while the compare's `snap` sits behind a stream sync. No audited
  path carries a wrong *value* to `h` alone — every `yv`/`yq`/`yk` feeds both `h` and the smem staging — so the two
  survivors (lost store, misaddressed store) would be invisible or move two elements. Left as a ~1-in->30k-launch
  event, sm_89-vs-upstream still undecided (GPU1 is sm_120 and busy). Next lever if it recurs: the
  never-exercised `MCP_RECFLAGS` per-tile flag wait (`mid_chain.cu:309`).
- **Microbench on the 4080 SUPER (item 3, first half).** Fused hc read, hot: T1 12.4 µs vs 19.1 old (565 GB/s,
  1.54×), T4 16.4 vs 31.8 (1.94×), T8 24.9 vs 74.7 (3.0×); with the router T8 41.0 vs 86.7 (2.1×). Mid chain
  against today's three kernels, `mid / 3 kernels`: Q6_K (47.3 MB) T3 79.7 % hot / 90.0 % cold, T5 77.9 / 89.0,
  T8 82.3 / 90.2; Q8_0 (61.3 MB) 94.6-96.7 and T8 99.3-99.4 - only parity there, which is the known gap: on
  `sm_89` the mid chain does not take the FN out projection, so a layer still pays an extra `dense_tc` /
  `native_mmvq` (+3.3 MB of the measured bytes). Its own pair phase runs 100.5-107.4 % of today's: the win is the
  fusion, not the pair. Oddities, unflagged until now: the `Q8_0` hot and cold rows land within 0.5 % of each
  other while `Q6_K`'s cold is 25-30 % behind its hot one - the eviction looks ineffective for the larger set, so
  the `Q8_0` GB/s rows are hot-resident (61.3 MB in a 64 MB L2), and the cold fused read at 224 GB/s is far off
  the card's limit (the old path is equally low, so it is the measurement, not the kernel). Also a harness trap:
  neither binary takes `--bench`, the flag lands in positional `iters`, and `iters = 0` gives `hc_fused_parity`
  `hot: inf us` and `mid_chain_parity` a SIGSEGV - both of which read like kernel failures.
- **The `ldmatrix` hazard is tree-wide, and only `hc_fused.cu` was actually broken.** Every `ldmatrix` in
  `src/` (deepseek41 `mqa_tc_helpers.cuh` / `attn_index.cu`, inkling2 `attn_mma.cuh` / `attn.cu`, ernie55
  `mla_dsa.cu`, qwen4exp `dense_sk.cu` / `qsa_*_attn_body.inc`) is `asm volatile` with **no `"memory"` clobber**,
  and the four `qsa_*` `cp.async` helpers are the same; the ordering of the whole `cp.async` → `wait_group` →
  `ldmatrix` chain rests on volatile asm being kept in relative order, with nothing stopping a *plain* shared
  access from moving across it. `hc_fused.cu` was the one site where the reader was not even `volatile`, and it
  broke. Recommended follow-up, not yet landed: add the `"memory"` clobber to those ~10 one-line helpers (a
  semantics-preserving constraint that costs scheduling freedom, so it needs the six affected suites plus their
  benches, and it belongs in its own commit, not in this one). Owner decision 2026-12-09: record only, do not land.
- **End-to-end decode A/B against the 2026-12-06 baseline — done, and read wrong the first time.** The row below is
  the pipelines-**on** side of the pair; the controlled comparison two bullets down says what the two commits are
  actually worth (0.5-3.8 %, not 20-33 %). Same harness, model and card as the baseline row
  (`-t conv,struct,prose -r 2 --seed 7 --gpu 0 -o json -- --kv int8` from the repo root, serve stopped, stamp
  `b8a3bb94ef`, Release / CUDA 13.5.37 / driver 620.73.04, 320 W limit, logs `/tmp/ab-2026-12-09`): conv
  **52.36 ±2.79** tok/s vs 42.08 (+24.4 %), struct **80.15 ±0.58** vs 60.05 (+33.5 %), prose **50.27 ±0.12** vs
  41.85 (+20.1 %). Clocks are not the cause — `sm_mhz_after` 2730 and `mem_mhz_after`
  11251 match the baseline's exactly. The inside-window numbers point at the pipeline: struct spends 91.0-91.9 ms
  of a 96.3-97.4 ms window in `mix_verify` with 93.6-94.6 % of its windows at T=8, conv's `verify_ms_by_t` runs
  21.6 ms at T1 up to 93.8 ms at T8.
- **Odd about that row, so read it as a no-regression + win signal, not as a controlled kernel-only delta:** the
  draft behaviour differs — conv accepts 72.66 % at draft_len 2.02 against the baseline's 63.5 % at 2.65, prose
  63.60 % at 1.77 against 53.6 % at 2.48 (struct unchanged: 98.04 % / 6.90 against 97.5 % / 6.95). The accepted
  tokens per pass are if anything *fewer* here (conv 2.47-2.49 against ~2.68 and prose 2.12-2.14 against ~2.33,
  struct the same, by `1 + accept · draft_len`), so the gain is not longer accepted runs; still the two runs do
  not walk identical token sequences, and the baseline came from another checkout (`d8a76fb780-dirty`) in
  different memory state (here `context 8306`, `arena_mib 78243`, `vram_free_mib` 806 against 286,
  `expert_cache_mib` 8557, 1917 experts spilled to the SSD, peer tier 0.0 GiB, RAM 83 %), with engine ready in 36 s
  against 20 s and prose rep 2 ending on `finish: length` at 1200 tokens where rep 1 stopped. The pair that
  settles it is the next bullet.
- **Controlled pair, one checkout, the two commits reverted (2026-12-09).** `db92a43c5` + `6430dfbb5` revert
  `88f61d1f6` + `dce46d760` and are HEAD of `merge-upstream-2026-12-08b` (the same pair also sits in the
  `/home/ilfarpro/Code/ab-revert` worktree). With them out the fused read refuses on this build at its TMA floor
  (`hc_fused.cu:1703` asks `kCudaCC >= 90` and the build's own arch is 89, so the device's `major` never gets a
  vote), hence `hc_fused_supported()` is false on the 4080 SUPER and the engine says so twice at startup, `mid_chain: not
  covered (the fused read is not supported here; 80 SMs need 16, 101376 B optin smem need 101376): the unfused
  kernels run`, while the pre-existing staged hc path still prints its own line from `fused_gr_body.inc:889`, which
  is **not** evidence of these pipelines. Rebuilt (`cmake --build build-sync-89 -j 8`), same card / harness / seed /
  flags, serve off GPU0, stamp `6430dfbb59`: conv **50.45 ±0.22**, struct **78.10 ±0.06**, prose **50.00 ±1.56**
  tok/s. So the two pipelines are worth **conv +3.8 %, struct +2.6 %, prose +0.5 %**, and pipelines-off is by
  itself +19.9 / +30.1 / +19.5 % over 2026-12-06: most of that baseline gap is the 57-commit upstream sync and box
  state, still unexplained and worth its own look. Acceptance matches across this pair (conv 71.94 vs 72.66, struct
  97.86 vs 98.04, prose 64.03 vs 63.60 %), unlike the baseline row, so this pair is the credible kernel delta; the
  off side also ran under *less* memory pressure (1751 experts on SSD, 84.13 GiB pinnable, `vram_free_mib` 650,
  against 1917, 82.54 GiB and 806), so the small win is not a memory artifact. struct is the clean row: 93 % of its
  windows at T=8, tokens/window 7.73-7.80 either way, `ms_per_window` 98.85 / 99.07 off against 96.30 / 97.39 on.
  conv's window mixes differ (2.07-2.39 tokens/window off, 2.47-2.49 on), so only its T=1 `verify_ms_by_t` is
  comparable, 21.99 / 22.38 off against 21.56 on; at T=8 conv reads 92.8 off / 93.8 on, inside noise.
- **Where the 2 ms are: all hc read, none mid chain.** Microbench times 48 layers: at T=8 the fused hc read saves
  49.8 µs a layer = **2.39 ms** of a ~97 ms struct window, against the 1.55-2.8 ms of `mix_verify_ms` observed; at
  T=1 it saves 6.7 µs a layer = 0.32 ms of a ~22 ms conv window, against 0.4-0.8 ms observed. The mid chain on the
  triples this model carries (Q8_0, 61.3 MB) is 146.5 µs off against 145.6 µs on, 0.9 µs a layer and 0.04 ms a
  window: parity, the known gap that `sm_89` `mid_chain` does not take the FN out projection. hc and mid are a few
  percent of a Flash-Next decode window (MoE expert compute and attention are the rest), so end to end is bounded
  by that however good the isolated kernels get.
- **State, decision and cost.** Owner decision 2026-12-09: **the reverts stay** — `88f61d1f6` + `dce46d760` are off
  the branch, deferred until `sm_89` takes the FN out projection, which is why the mid chain sits at parity and why
  0.5-3.8 % is all the hc read could carry alone. The cost of the decision is coverage: on the reverted tree
  `ctest -R 'hc_fused_parity|mid_chain'` is **5 Skipped (77) in 0.66 s**, where the same five ran green in 38 s on
  the pipelines-ON build. The `ab-revert` worktree is removed. And they are not separable by revert:
  `mid_chain_init` refuses on `hc_fused_supported()`, so re-landing `88f61d1f6` alone also switches the
  *unpipelined* `mid_chain.cu` shell on for `sm_89` — Ada would run it for the first time and its parity suite
  would stop skipping, so it needs its own verdict rather than a reuse of `88f61d1f6`'s green run. Either land both
  or give `mid_chain` its own device gate.
  `a30243bc0` is now **vacuous**: its `ldsm_x4` sites were inside the reverted pipeline, and the hazard itself
  stays recorded above. Three harness lessons: give each side of a pair its own `--logs` directory (reusing
  `/tmp/ab-2026-12-09` overwrote the on-side `engine.log`, only its JSON survives); read the commit stamp out of the
  log instead of assuming which build answered; and an engine build does not imply the parity binaries were
  relinked — `hc_fused_parity` / `mid_chain_parity` / `mid_chain_hold` compile their own copies of `hc_fused.cu`
  and `mid_chain.cu`, so a stale binary reports the previous tree's verdict (here a false 5/5 pass at 08:24
  against a tree reverted at 10:33). Rebuild them with `cmake --build build-sync-89 -j 8 --target hc_fused_parity
  mid_chain_parity mid_chain_hold` before trusting a skip or a pass.
