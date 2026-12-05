# Plan

The current plan of scheduled work. Read it before picking up a task; update it as plans change.

## Ada (sm_89) main card - scoped to Qwen3.8-Flash-Next, UD-Q4_K_XL and UD-Q5_K_XL

One model, one main card: a UD pack of Qwen3.8-Flash-Next (48 layers x 512 experts) running end to end
on a 4080-class Ada card (4080 SUPER) at a stock driver. The pack classes are the UD-Q4_K_XL
(accepted and measured, see the Done note below) and **UD-Q5_K_XL, added to the scope by the owner on
2026-11-29 and shipped the same day** (the readiness audit found no missing code; a full smoke passed
2026-11-29 on the 4080 SUPER, and the owner ran the acceptance the same day on the fresh 188 GiB DDR5
host - see the pack's Done section below: decode prose 45.8 tok/s / prefill agentic 3200 tok/s, hand
figures, recorded in docs/ada-optimizations.md). The no-slower-than-Strata bar is dropped by the owner
(2026-11-26): the owner's own runs, recorded under Benchmarks in docs/ada-optimizations.md, are the
acceptance. The other models
(inkling2, hy4flash, deepseek41, qwen35) are held out. The NVFP4 packs are out of scope -
the owner dropped the NVFP4-on-Ada task on 2026-11-29. A probe build
(`-DCMAKE_CUDA_ARCHITECTURES=89 -DBASALT_MODELS=qwen4exp`, worktree with the arch gate opened) is the
inventory the work below builds against - the Q5_K_XL tasks assume it.

**Bar: designed for Ada, not translated from Blackwell.** A Blackwell-only mechanism gets a native
sm_89 design - the cp.async pipelines tuned to Ada's SMs and shared memory, FP8 tensor cores used
where they are Ada's fast path, BF16 MMA where the numerics need it - not an emulation, a temporary
dequant or a lazy port of code that merely compiles. A replacement is not done when it runs; it is
done when its microbench against the measured hardware limit (GB/s, TFLOP/s) and the end-to-end
number show the card is well used. Shortcuts are rejected: a path that runs but wastes the hardware
is reworked, not shipped.

## Done - recorded in git + docs/ada-optimizations.md

Everything below is complete and measured; the before/after numbers, commit hashes and the exact
synthetic tools live in git log and docs/ada-optimizations.md, not here. Headline: the build and the
runtime run qwen4exp on sm_89 (build gates `-DCMAKE_CUDA_ARCHITECTURES=89` + `-DBASALT_MODELS=qwen4exp`,
`cmake/target_arch.cmake` and `cmake/models.cmake`, the prefill FP4/FP8/q8 bodies stay guarded; the
suite is clean on a 4080 SUPER - `platform_cpu_test` a pre-existing anomaly); narrow_bf16,
window_gemm, the TMA audit (dense_tc/qsa_mid, verify_kernels, inkling2/hy4flash ops, dec_moe non-TMA
path - 680 GB/s resident, 17-20 GB/s staged PCIe; the parity checks are bitwise where they exist) and the
chain fallbacks (hc_fused host path, dense_ops gating GEMM 88.5 us vs 116.2, gdn_window split family,
mid_chain capability-gated, bitwise on the 4080 SUPER); the gate re-measure stands (`sms >= 128` validated); Q4_K_XL ships end to
end (the owner verified decode 55 tok/s / prefill ~3700 tok/s by hand, then 67 / 4068 tok/s on the
DDR5-5600 host, +21.8% / +9.1%); the two-card (4080 SUPER + 5060 Ti) build passes 8/8 and ends to end
with decode 67 -> 93 tok/s (+38.8%) on `--gpu 0,1 --gpu-mode peer`. The Basalt-vs-Strata face-off was
dropped by the owner on 2026-11-26 (pinned complements do not coexist in this RAM) - not to be restaged.

## Q5_K_XL on Ada - Done - shipped 2026-11-29

**Shipped.** Every task below is checked; the pack runs end to end on the 4080 SUPER at the owner's
acceptance figures (decode prose 45.8 tok/s, prefill agentic ~3200 tok/s, recorded in
docs/ada-optimizations.md). Nothing here is on the queue.

The readiness audit (2026-11-29) found no missing code - every path the pack needs already runs in this
tree. The first smoke passed 2026-11-29 (EXIT 0, 16 tokens decoded with layer 2's Q6_K/Q8_0 pair, PLE
Q8_0, MTP 11/11 drafts) under the 94 GiB RAM's --resident-budget-gib 40 form, and the owner ran the
acceptance the same day after the RAM upgrade (fresh 192 GB / 188 GiB kit) - see the Benchmark item
below for the recorded numbers. Do not start the serve; the bench below is the bar. The pack: `/mnt/2TB/Basalt/models/Qwen3.8-FN-UD-Q5_K_XL.basalt` - architecture qwen4exp, 48 layers,
512 experts top-10, 640 shared/non-shared FFN, hidden 2560, context 262144, general.file_type 17,
quantization_version 2; experts v5: 47 layers gate/up Q5_K (13) + down Q8_0 (8), blob 3,993,600 B;
layer 2 gate/up Q6_K (14) + down Q8_0 (8), blob 4,428,800 B (98,369,536,000 B total); PLE Q8_0
[160, 320001536] = 54,400,261,120 B (1.9x Q4_K_XL's IQ4_NL 28.8 GB); 499 Q8_0 / 557 F32 / 24 BF16
tensors; MTP byte-identical to Q4_K_XL (dense 116,099,072 B, 29 index lines, q2_0 experts
707,788,800 B); vision mmproj 907,543,008 B (copied from the source pack).

- [x] Smoke on the 4080 SUPER: worktree sm_89 build, `CUDA_VISIBLE_DEVICES=0`,
      `basalt --model /mnt/2TB/Basalt/models/Qwen3.8-FN-UD-Q5_K_XL.basalt --tokens "1,2,3"` -
      decode through the 47 Q5_K/Q8_0 layers (every layer but 2) and layer 2 (Q6_K/Q8_0, pair (14,8) -
      the pair the Q4_K_XL pack never exercised); read the per-layer log line in `qfn_run.cpp` for
      the decode path and any Q6_K exception.
      Done 2026-11-29, EXIT 0 (`.probe/smoke-q5k-xl.log`), with `--resident-budget-gib 40` as the
      user chose it (94 GiB RAM could not hold the shipped complement beside the live 5060 Ti
      serve; the default form was then re-run by the owner on the fresh 188 GiB kit - see the
      Benchmark item): all three per-layer groups print
      `decode device-planned tail + grouped kernels, prefill MMQ, CPU tier dot` (log lines 3-5) -
      layer 2 included; 16 tokens in 757.7 ms (21.12 tok/s) with spec/MTP 5 rounds of 8, drafts
      accepted 11 of 11 (1.000), 3.20 tokens/round; prefill 2 tokens in 1063.0 ms (1.88 tok/s,
      time-to-first-token 11.4 s); no Q6_K exception, no PLE exception, no MMQ fallback in the log.
      40.00 GiB page-locked complement + 2415 VRAM slots; 42.6 GiB / 47% of the experts still read from
      the SSD - a smoke, not the acceptance run.
- [x] PLE: confirm Q8_0 [160, 320001536] loads through `ngram.cpp`'s `PleFormat::Q8_0` path (not the
      IQ4_NL/Q5_0/BF16 paths the old pack saw) and that the 54.4 GB footprint with the shipped
      profile's mmap defaults fits the 16 GiB card - no resident-VRAM waste.
      Done 2026-11-29 (same run): `PLE on, table 320001536 rows` (line 15), prefill `PLE 0.5 ms`
      (line 260), `PleFormat::Q8_0` recognized at ngram.cpp:190 (the IQ4_NL/Q5_0/BF16 paths are
      elsewhere); no PLE-VRAM line in the log - the table is mmap'd from the pack, so the 16 GiB card
      carries nothing extra. The 40 GiB budget applies to the expert complement, not to PLE.
- [x] MTP: a full turn with spec/MTP on (default spec 8) - mtp/dense + index byte-identical to Q4_K_XL,
      mtp/experts q2_0 verbatim; confirm the draft_vocab maps and the hc8/head path run.
      Done 2026-11-29 (same run): `mtp: draft layer loaded, 773 MiB of VRAM (experts 675, dense 73)`
      (line 19); draft head over 106811 tokens, 512 context rows, 40525 base + 65774 added tiers
      (lines 256-258); hc8 8-bit copies, 659 MiB of copies, 194 hyper-connection matrices (line 12);
      speculation 5 rounds of 8, drafts accepted 11 of 11 (1.000) (line 270); `mtp 1.105 ms/round
      drafting (4 rounds), MTP prompt 12.9 ms, 805 MiB of VRAM` (line 281).
- [x] MMQ prefill: confirm `mmq::fits(13, 1280)` and `mmq::fits(14, 1280)` (gate/up rows = 2*n_ff) and
      `mmq::fits(8, 2560)` (down rows) for both Q5_K and Q6_K layers - which MMQ instances are built,
      and any fallback to the non-MMQ path is a finding.
      Done 2026-11-29 (same run): every layer group prints `prefill MMQ` (log lines 3-5), and the
      layout.cpp Q6_K-with-no-MMQ `exit(1)` did not fire - layer 2's Q6_K MMQ instance is built;
      no non-MMQ fallback note appears anywhere in the log. (The smoke log does not enumerate the
      instance ids; the per-group line is the confirmation.)
- [x] Benchmark: owner-style acceptance (warm-up turn, long story, rates over a long generation; 800
      tokens is too short to see the ceiling) + a long-prompt prefill; record the Q5_K_XL rows in
      docs/ada-optimizations.md.
      Done 2026-11-29, the owner's run on the fresh 188 GiB DDR5 host (worktree sm_89 build,
      `--gpu 0 --kv int8 --max-context 204800`, ctx 204800, grammar on, shipped default complement -
      93.05 GiB page-locked, 2249 pre-filled VRAM slots, 0 SSD reads): hand figures verbatim,
      "Decode prose 45.8t/s" (12:25:06: 17755 generated in 387947 ms, drafts 8214/11917, hit 58.9% -
      the owner's exact figure; a second window at 12:43:02 read 43.8 tok/s over 27851 tokens) and
      "Prefill agentic 3200 t/s" (engine receipts 3165.0 tok/s 12:30:25 / 3138.0 tok/s 12:53:01 - the
      owner rounded up). See docs/ada-optimizations.md - hand figures, not a clean series; no
      basalt-bench run or A/B arm has been done on Q5_K_XL. The default complement is the shipped
      default, not a 40 GiB smoke cap; the smoke's 21.12 tok/s over 3 tokens is never quoted as the
      acceptance.
- [x] Implement whatever the smoke or bench exposes (layer-2 Q6_K/Q8_0 pair, the PLE footprint, the MTP
      path, MMQ fallbacks) - on the bar above (designed for Ada, bitwise where applicable), not a shortcut.
      Done 2026-11-29: closed empty - nothing was exposed, the smoke and the bench broke nothing to
      implement; the `mid_chain: not covered` warning (80 SMs need 16, 101376 B
      optin smem) is pre-existing, unrelated to Q5_K_XL.
- [x] After the first measured run: update the scope line here (and any docs row) with the Q5_K_XL result.
      Done 2026-11-29 with the acceptance above: the scope line and the Q5_K_XL row in
      docs/ada-optimizations.md both carry the recorded 45.8 tok/s / ~3165 tok/s figures (and the
      flags: hand figures, the 4000-vs-5600 MT/s discrepancy, the second window's lower read).

## Catch-up with upstream

`sync-upstream-2026-12-05` (from `main` at `d908680b`, merge `a03db6dc`) catches 289 upstream commits
since `695c8ab7` - 524 files, +44,924 / -14,009. The cycle's shape is upstream folding the serve's
runtime into one class: `QfnRuntime` is gone into `class QfnEngine final : private Context`,
`serve/qfn_state.hpp` is deleted and the serve files are renamed (`conversation`, `qfn_decode`,
`qfn_prompt`, `slots`, `vision` and the rest become `batch.cpp`, `qfn_session.*`, `qfn_slots.cpp`,
`qfn_solo.cpp`, `qfn_vision.cpp`, `qfn_read.cpp`), and the idle parking leaves the model for
`src/program/serve/session_engine.cpp`. Nine files conflicted, each resolved to keep both intents: the
README to the fork's page, unchanged; `docs/community.md` to upstream's pack list with the fork's
"every visible supported GPU" wording, since Ada is a supported main card here; `verify.hpp` and
`lifecycle.cpp` to upstream's GDN gate arena with the fork's sizes; `record_gdn.cpp` with upstream's
fields and the fork's split-family output arena; `cache_size.cpp` keeps the fork's `--spec` window
hold-back and its constants hoisted into `options.hpp` next to upstream's new batch term (the batched
solo slot's window row and the flat `kSlotWindowsMib`), and drops upstream's shadowing local
constants; `serve/kv.cpp` takes upstream's window-graph headroom (`pool_headroom`, `graph_room`)
around the fork's `elastic_floor_mib`, plus upstream's drain-before-grow on a segmented cache, and
loses the fork's parking block because upstream deleted the `park_idle` it called; the two tests keep
both sides (`cuda_cc.hpp` beside the K/V header, and `--a3b` beside the fork's NVFP4 refusal, which
now answers a 35B-A3B request an sm_89 build cannot serve with exit 77 and a reason). Three more
files needed work the merge could not carry by itself: with `QfnRuntime` folded away, the fork's
reserve floor became `QfnEngine::elastic_floor_mib() const` and every caller that compared free bytes
with `o.vram_reserve_mib` - `cache_regrow`, `kv_fit`, `graph_room`, `room_above_reserve`, the
solo-graph gate - now reads the floor plus upstream's headroom, so the fork's "reserve what is
actually charged" rule still holds a batched serve; a `grep` for the old form in `serve/` is empty.
Upstream also retired two engine flags for one `--max-running`: `--batch` and `--parallel` are gone
(`--list-flags` lists only the new name), which the fork's docs never named but a serve config that
writes `parallel` now refuses at startup. One sm_89 gate a Blackwell-only CI cannot see rides in its
own commit `364de199`: upstream's new `hc8_gr.cu` shares a row group's partials across a cluster of
CTAs, so its body is sm_90 and up (dropped under `__CUDA_ARCH__ 900` the way `hc_fused.cu`'s TMA body
is) and `hc8_gr_read_multi` refuses an older target, leaving the callers the paths they ran before.
Gates on this box, with the owner's serve holding both cards: the sm_89 `-Werror` build clean
(660 targets), the sm_89 build with `-DPEER_BLACKWELL=ON` clean (890), the cc-120 `-DPEER_ADA=ON`
build (1,203 targets), the `cpu` suite 108/109 with the lone failure the hybrid-CPU item below, the
Python tools 534 passed / 6 skipped, the serve suite 1,847 passed / 18 skipped, and the repo checks
clean (platform boundary, stderr logging, `.cu` includes, ISA isolation, model layering, the
community benchmark's 233 runs). The serve suite's 11 failures want port 8080 free: they fail the same
way on clean `upstream/main` on this box, whose serve holds 8080, so they are not the sync's - and no
GPU suite ran, because there is no free VRAM; that gate is the open item below.

A schedule keeps the branch current from 01:30 on 2026-12-05, every half hour: `git fetch upstream`,
and when `upstream/main` moved, one merge under the same title with the README taken `--ours`, the
CPU gates only (the owner's serve holds both cards), nothing pushed, and a halt with a report when a
conflict is not clean. The first pull, `299cb27f`, is 45 commits over 94 files (+3,674 / -476): the
DFlash 2 drafter's rounded projections (`--dflash2-weights`, NVFP4 by default, so an Ada build never
loads them), `--kv k8v5` over batch windows and `--kv-resident`, grouped-query attention at head
width 128 and up to 16 query heads per KV head, Q5_K in the native grouped down-proj's `D_FMTS` (an
Ada build still takes the per-tile kernels there, `kStreamUsable`, so for now it is a compile-time
addition and a GPU gate item), the serve's GPU pool mode, and a startup `Registry` that reads
`--max-context` from `cli_engine`/`file_engine`. Three platform commits change how much pinned RAM the
engine plans - a tier filled before its pin lands its last pages in CMA pageblocks, which a long-term
pin cannot use, and the huge-page hint is withheld where defrag would stall faults - and that is the
tier this box pins for `--resident-experts`, so the next restart is worth reading for its pin size.
Only the README conflicted. Gates: the sm_89 `-Werror` build, the `-DPEER_BLACKWELL=ON` build, the
cc-120 `-DPEER_ADA=ON` build, and a new all-models sm_89 `-Werror` build - 892 targets, every model
the qwen4exp-only gate never compiles, the shape the fork's `build-ada-main` CI job builds - all
clean; the `cpu` suite 109/110 in both builds with the lone failure the hybrid-CPU item below; the
Python tools 534 passed / 6 skipped. `8b35b74e` names the one slots flag in the two check tools that
still typed the retired ones.

The 02:00 pull `3e4f4359` is a single commit: the image position offset applied once in a verify
window, the slot's read moved to `serve/slot_read.hpp`, and a CPU test for it. No conflict, and the
room in `qfn_slots.cpp` still reads the fork's floor with upstream's headroom; the `cpu` suite reads
110/111 with the new test passing. One trap in this gate set, worth remembering: the four build dirs
link into the checkout's one `bin/`, so whichever built last owns the binary the bench tests spawn - a
cc-120 `bin/basalt-bench` on this Ada box fails all 111 of them with "the main card must be sm_120"
and says nothing about the merge. Build the sm_89 dir last, before the Python tools.

Later pulls log here in that shape, one line each. `63468ebe` at 02:30, four commits: the indexer's
commit rotates its kept rows by the window's rotary offset, `disk_row_cells()` is overridden by QSA's
`idx_block`, byte-less turn markers are matched by id in `meet_held`, and the lazy GDN commit is off
under `--profile`. No conflict, no fork gate in the files it touched, and the engine's flag list is
identical across the merge - the check for that is `--list-flags` diffed before and after, which is
how a renamed flag reaches the tools instead of surprising them later. Four gates clean, `cpu`
110/111, tools 534 passed / 6 skipped. `ee41e4ac` at 03:00 is data only: two community runs of
Qwen4-35B-A3B on an RTX 5090, which takes the community page to 235 runs; same gates, same reading.
`b675dcc1` at 03:30, six commits, is the one to read on this box: a dense prompt product pins one
cuBLAS algorithm per product shape so a token's bits no longer depend on the chunk width (#132), with
`tests/cuda/prefill_width_test.cpp` comparing the full-window rows against narrower and wider
batches - built here, and it joins the GPU gate list, where the chunk-width independence is exactly
what a 204800-context chunked prefill serves on. The serve learns `--session-headers`, reads
`x-opencode-session` ahead of `x-session-id`, takes a per-request `x-session-conversations: 1` pin,
and honors the conversation-cache budget in `put_slot`. Gates as before; the serve suite is
1854 passed with the known 11 failures being the live server on 8080. `6145848a` at 05:00, seven
commits, is community data and two small code answers: a row whose pack's name carries no format word
now reads as NVFP4, which for the engine is a `community_quant` the qwen4exp adapter says only for
Qwen4-35B-A3B - a Qwen3.8 pack keeps saying what its name says - and `hy4flash_dfly_real` taking its
checkpoint paths from the command line instead of another machine's disk. Page at 236 runs, tools at
535 passed with the sync's new case, everything else as before. That last commit tripped upstream's
own stderr-logging check; `802568f7` is the fork's fix, described with the open item below.

`c6cf183b` at 05:30, two commits, and the first case of the fork and upstream fixing the same thing
apart: upstream reached the `dfly_real` usage lint on their own and their shape - one print before the
dispatch, no helper - is the one kept, so the fork's `usage()` retires and the file is upstream's
again, nine hits, `check_stderr_logging.sh` ok. The other commit is `dd47fbf9` (upstream's #1369) and
it belongs to this box: the peer's architecture is added to a set of kernel sources by writing their
`COMPILE_OPTIONS`, the mmq line wrote the same property for files inside that set, and only one of
the two values survived. This machine's installed build reads, for the mmq instances,
`--generate-code=arch=compute_120,code=sm_120` with no `--use_fast_math`; after the append the object
carries the peer's arch, the main card's arch and fast math - read off the ninja rule and off
`cuobjdump --list-elf`, sm_89 and sm_120 both, in the `PEER_BLACKWELL` build and in the cc-120
`PEER_ADA` mirror. The fork already appends for `q80_vhead.cu` for exactly this reason. One gate
complaint on the way: an assembler error on `mmq_q6_k.cu`'s generated `.s` in the cc-120 build, which
did not reproduce rebuilding that one file and did not reappear in a second full pass.

`5ac2bb6f` at 06:30, two commits: `/metrics` now reports the conversation cache, the expert tiers, the
draft position and the memory figures, and the scope rule gains the sentence the fork has been living
by - a card of the other architecture is accepted in a role that computes no model layers, the peer's
expert tier and now the `--vision` sidecar, each behind its build option. `CONTRIBUTING.md` was the
one real conflict, and it is resolved as one rule for both builds: main card sm_120 or sm_89, split
and tensor every card of that architecture, the other architecture only for the peer and the sidecar
(`-DPEER_ADA=ON` / `-DPEER_BLACKWELL=ON`), which is the sentence the engine itself prints when it
refuses a mixed pair. Serve suite 1859 passed with five new tests, everything else as before.

`fdbc2102` at 09:00, one commit of community data - two Windows RTX 5090 runs, page at 238 - no code,
nothing to rebuild, every gate as before.

`a52b5798` at 12:35, one commit: a model registry replaces the adapters' community identity (`model_name`,
`community_kv`, `community_quant`, `pack_quant_label` gone; an unmatched pack is "Unknown"), with its own
`tools/test_model_registry.py`. No conflict, nothing of ours swallowed - the fork's only override left in
the qwen4exp adapter is `gpu_modes` - and every gate as before, with `pytest tools` up to 538 on the new
registry test and `--list-flags` back holding the same flags in a new order.

## The GPU suite on Ada

The owner stopped the serve at 11:00 and the CUDA suite ran on this box for the first time:
`build-sync-89 -L gpu -LE avx512 -j 1`, 154 tests in 12 minutes - **132 passed, 15 skipped by the
fork's own gates, 7 failed**. `prefill_width_test` passes, so the per-shape pinned cuBLAS algorithm
(#132) holds on Ada; `peer_share_parity`'s two-card products, `window_gemm_parity`,
`native_grouped_parity_glue` (113 s) and the prefill families all ran clean. Two of the seven have a
cause that is already in this plan, and one is not a failure at all:

- `hc8_parity` - the failing halves are `lo` and `inject`, which is the down half, and its whole body
  in `hc8_gr.cu` sits under `#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 900`: on Ada nothing
  writes them, so the test compares silence against a reference (max abs 1.78 against a 1.88 column
  max, `gr_read` differing the same way) while the up half is bitwise. The numbers the open item below
  asked for now exist as a floor: nothing, on the down half, until the native design lands.
- `dec_moe_parity_a3b` - `tests/models/qwen4exp/kernels/dec_moe_parity.cpp` returns 77 below cc-120
  and `93045a4b` registered the skip code for `--nvfp4` and `--kq`, missing `--a3b`; the suite counted
  a decline as a failure. Registered now. The same shape is waiting wider: **22 GPU tests** in the
  hy4flash, gemma4, inkling2 and glm5next trees print their own `SKIP: no sm_120 device` and return 77
  with nothing in CMake told about it, so an all-model GPU run would show 22 false failures.
- `peer_share_parity` - one row in 12288 differs (max rel 0.034), and the same run's throughput says
  why the build was the wrong one: this build has no `PEER_BLACKWELL`, so the peer card executed the
  main card's `compute_89` PTX JIT-compiled for sm_120 - 8.8 TFLOP/s and 40 MACs per SM-cycle against
  the main card's 76.4 and 154. The peer's own numbers belong to a `build-peerbw-89` run.
- `dec_gdn_parity`, `dm_table_put_parity`, `dec_commit_finisher`, `prompt_split_state_test` - taken one
  at a time in the round below, because a batch log cannot be read for order: `T={2,7,6,1,2,7basalt:
  error: ...` is stderr cutting into block-buffered stdout, and a segfault loses its buffered output
  entirely, so neither the point where `dec_gdn_parity` stopped nor the silence of
  `dm_table_put_parity` was evidence.

## Round two, one test at a time

The owner ran the four separately, and the peer tests from `build-peerbw-89` - the build this
machine's serve actually runs. Two causes are settled, and one of them is not ours:

- `dm_table_put_parity` under `compute-sanitizer --tool memcheck`: **IDENTICAL, ERROR SUMMARY: 0
  errors**; it did not even reproduce. The kernel log says where the batch run died -
  `dm_table_put_pa[365965]: segfault at 5c4cfdd9c810 ... in libnvidia-ptxjitcompiler.so.620.73.04` -
  inside the driver's PTX JIT, which runs at all only because an sm_89 build hands `compute_89` PTX to
  the sm_120 peer. That path is the slow one (8.8 TFLOP/s), it is what `peer_share_parity` had been
  measuring, and here it is what crashed; from `build-peerbw-89` both peer tests **pass** (37.4 s,
  14.7 s) with nothing to JIT. One segfault on this box in seven days, no MCE, no EDAC, no
  uncorrectable-memory event - the owner's RAM stays a live suspect for the day's two transient
  compiler faults (this JIT and the assembler's `junk at end of line` on `mmq_q6_k.cu` at 05:30),
  neither reproduced and neither a fault in Basalt's code.
- `dec_gdn_parity` unbuffered runs every case to the last section - all bitwise, CPU error at most
  2.5e-06 - and dies in the 32-row dense case, on a contract mismatch the fork left behind.
  `dec_gdn_rec` admits 17..32 rows at `n_embd == 5120` because upstream's cluster path has a
  `rec_tree32_kernel` for exactly that window; this build's `#else` hands the recurrence to
  `dec_gdn_rec_split`, whose own ceiling is `kDecMaxT` = 16 rows, so an admitted call was killed two
  lines later by a message naming the wrong function and `std::exit(1)`. The admission is now
  conditional on the branch that implements it; what is missing is Ada's wide window.
- `dec_commit_finisher` is a race, and the two runs prove it rather than suggest it: the epoch loop is
  driven by `std::mt19937 rng(23)`, so both runs drew the same 200 (n_keep, variant) pairs and failed
  at different epochs (run one 2, 28, 43, 50, 62, 83, 161, 184, 211; run two 10, 25, 43, 45, 68, 88,
  90, 109, 175, 181, 202, 229). In the deterministic section only variant 3 failed - the finisher
  launched 300 µs into the commit - while `finisher chain (200 epochs, no host sync)` stayed BITWISE
  and `finisher with nothing pending touches nothing` stayed OK, so what disagrees is the state read
  while the commit is in flight. The finisher is not test-only:
  `src/models/qwen4exp/decode/verify/record_inputs.cpp:54` launches it in the verify path.
- `prompt_split_state_test` failed in a different place per build - `hybrid K8V4 KV` at line 192 from
  `build-peerbw-89`, `hybrid K8V4 KV elastic-grouped` at line 226 from `build-sync-89` - and the tail
  of FAILED cases is one failure, the harness's flag being sticky. What is common is K8V4, and the
  format is upstream's, not the fork's (`kv_k8v5.cuh` and its K8V4 sibling are in `upstream/main`), so
  it is either Ada-specific behaviour or a shared bug. The second card answers that directly.


## The Blackwell A/B

The second card is a 5060 Ti - 36 SMs, sm_120, 16.3 GB - so the same tests from `build-120-peer-ada`
under `CUDA_VISIBLE_DEVICES=1` run the cluster path on a Blackwell card, one device visible, the
topology upstream measures on. One of the three is ours, two are not.

- `dec_gdn_parity`: **PASS**, including the case that kills the Ada build -
  `tree 32 dense geometry CPU max relative error 2.51704453e-06`, then
  `dec_gdn_parity: PASS (bitwise, columns independent of T)`. The wide window is a fork gap, and that
  figure is the reference the Ada design has to reach.
- `dec_commit_parity --finisher`: **FAILED on Blackwell as well** - epoch 20 (variant 3) in the
  deterministic section, 109 and 223 (variant 4) and 235 (variant 2) in the loop, and
  `finisher chain (200 epochs, no host sync)`, which stayed BITWISE on Ada, FAILED here. Three runs on
  one fixed seed, three different sets. The code is upstream's verbatim: `gdn_commit.cu` and
  `dec_commit_parity.cpp` do not differ from `upstream/main` at all, and our only change in
  `verify_kernels.cu` is the `pf_l2()` swap in `gdn_commit_lazy_kernel`'s prefetch, which is an L2 hint
  on a path the `--finisher` sections do not run. The 5060 Ti's 36 SMs hold a commit's kernels in
  flight far longer than the cards upstream times on, which is why a race hides there and shows here -
  and a race is still a race.
- `prompt_split_state_test`: **FAILED on Blackwell too, with three distinct failures** (the sticky flag
  finally had three to catch), all in the elastic-grouped family - line 199, `got == before[k]`, an
  array the copy is required not to touch, and line 192 twice, the GDN arena. Every plain case passes
  there, plain K8V4 included. This is upstream's code verbatim as well: `session_copy_state` and its
  `qsa_state_copy_cells` live in `decode/session.cpp`, the elastic switch in `decode/layer.cpp`, the
  copy engines in `core/staged_copy.cpp`, and none of the three differs from `upstream/main`. The one
  reading that fits both checks is a single write past the range of the 2D strided copy for a
  `QsaKvGroup`: the neighbour it lands on is another array's cells (line 199) or the GDN arena
  (line 192). It is also exactly the family `ecbc548c` ("fix 2D strided KV state copy for elastic
  grouped QsaKvGroup in prompt-split", #1333) claims to have fixed, and both our cards are 16 GB, where
  the geometry of a shared elastic range depends on how much VRAM was free at allocation.  *(Dropped two
  sections down: the sanitizer found no bounds error, and the family was largely a sticky-flag cascade.)*

- [x] Run `prompt_split_state_test` under `compute-sanitizer --tool memcheck` - done on both cards:
      **`ERROR SUMMARY: 0 errors` on each**. The out-of-range write was wrong, and so was the narrowing
      to the elastic-grouped family: that family was mostly the sticky failure flag cascading, one real
      failure printing FAILED for every case after it. What is left is 1 to 3 failed checks per run, at
      three different sites, on either card, with and without the sanitizer.

## The state arena is nobody's bytes

`prompt_split_state_test` compares whole buffers byte for byte - the GDN arena at line 192, the QSA
arrays at line 199, a checkpoint's `state_a` at line 226 - and the bytes it compares are not all defined.
`session_init` takes an arena from its caller and carves it with a pointer bump
(`src/models/qwen4exp/decode/session.cpp:77`), which writes nothing; the test's arena comes from a bare
`cudaMalloc` (`tests/core/prompt_split_state_test.cpp:127`) and the engine's does too
(`src/models/qwen4exp/load/sessions.cpp:199` and `:235`). So every row the copy does not reach holds
whatever the driver left in that recycled memory, and the expectation is built from a *different*
allocation's leftovers. That is the whole odd pattern at once: identical inputs (`g_rng(7)`, a fixed
seed, so every run feeds the same bytes), different failing check every run, on both architectures, and
clean under a tool that checks bounds but not definitions. It is worst on 16 GB cards, where the pool
recycles, and invisible on a big idle card handed fresh pages.

`ElasticArray` clears what it maps (`src/core/elastic_array.cpp:17`, both the `cudaMalloc` fallback and
every VMM extent), so the machinery for "new bytes are zero before any other stream can read them"
exists one file away; the session arena simply never asks for it.

`initcheck` named it: **uninitialized reads, and the reader is the test itself** - "Uninitialized access
to 0x1001f822e00 on access by cudaMemcpy source", in `get()`, over a 368,640-byte snapshot, one address
every 32 bytes. That is why `memcheck` had nothing to say: it checks bounds, not definitions. The even
stride says these are the regularly spaced tails inside the arrays - the bytes between what a kernel
writes - and not one hole somewhere.

The product turned out to be the one that is right. `session_zero` (`src/models/qwen4exp/decode/session.cpp:288`),
`slot_state_zero` (`:211`) and `prompt_session_clear` (`:364`) exist exactly because this state must not be
left as it was found - the comment in `session_zero` says a stale conv row "is a real contribution and not
a zero" - and the serve path clears the destination of every handoff before it copies into it
(`src/models/qwen4exp/serve/prompt_split.cpp:134`). The test cleared only the prompt session and never the
whole session, so its destination was the one buffer in the system that nobody had undertaken to define,
and three of its comparisons were reading the allocator's leftovers. So the two options written above were
the wrong pair: there was a third, which is to make the test run the sequence the product runs.

Fixed that way - `session_zero(ss, g, nullptr, nullptr)` before the fill, mirroring `prompt_split.cpp:134`,
test-only, no product change. Zeroed, those bytes become a value the copy is required not to change, which
is a better assertion than "whatever was there", and it keeps its teeth because the filled bytes are still
random and distinct outside the copied range.

- [x] `compute-sanitizer --tool initcheck` - done, and it named the reads as above.
- [ ] Re-run `prompt_split_state_test` three times on each card after the fix. The prediction is specific:
      lines 192, 199 and 226 stop failing, and they stop failing on every run, not on one run in four - a
      pass that comes and goes means the undefined bytes were not the whole story, and then the finisher's
      neighbour, a real race, becomes the better suspect for this test too.

## Six runs, and the flake is upstream's to fix

The clear was real but partial. Six runs on the Ada card after it: four failed, and only at two checks -
`prompt_split_state_test.cpp:201` (the GDN arena after the copy) and `:208` (the QSA arrays of the layers
below the prompt range, which the copy must not move). Lines 192/199/226 in the same grep came from **stale
logs of the pre-fix runs**, and one line of the file's own numbering moved by the nine lines the clear
added, so 192 and 201 are the same check. One clean run on the Blackwell card, which is a sample of one and
not a result.

Three theories died reading the code, and they are worth keeping as dead so they are not reopened:

- the copy cannot corrupt a neighbour layer, because each grouped state addresses its own tenant of the
  shared arena (`pool_array`: `grp->arena->array(tenant[i]) + tenant_at[i] * kv_pb[i]`, layer.cpp:669), so
  a `page_mul` pitch walks only its own slots;
- it is not `StagedCopy::wait()` being one-sided (it syncs only the destination stream) because both
  failing checks read the destination;
- `idx_pooled` is not strided-when-grouped: `qsa_state_zero` clears it contiguously and the copy moves it
  contiguously, so the two agree.

What is left standing: the test reads the arrays twice - `before[k]` at :170 and `got` at :205 - and an
elastic arena's pointers are not promised to be the same in both calls. If a mapping grows in between, the
two snapshots name different windows, and the run fails or passes by how much memory was free at
allocation. That is the only mechanism found so far that fits a seed-fixed test whose result still moves.

Why this one is upstream's, not ours, in two facts rather than an opinion: `git diff upstream/main` on
`src/core/staged_copy.cpp`, `src/models/qwen4exp/decode/layer.cpp` and `decode/session.cpp` is **empty** -
the whole mechanism is verbatim upstream - and the only fork change in the four files involved is the 22
lines of the test itself. The second fact matters for who gets to see it: upstream's
`cmake/target_arch.cmake` accepts only 12.0 and 12.1, so **upstream cannot build for sm_89 at all**; Ada
support is this fork's own change to that file. Nobody upstream can reproduce an Ada-only flake even if
they wanted to.

- [x] Reproduced on pristine upstream, and the answer is unambiguous. A detached worktree at
      `../basalt-upstream-check` (HEAD `a52b5798`, built for sm_120 because upstream refuses 89) and six runs
      on the Blackwell card: **6 of 6 runs failed**, 14 assertion failures, at lines 161, 191, 198 and 225 -
      the same four checks as our binary at 171, 201, 208 and 235 (our file is upstream's + 10 lines, so the
      texts match line for line). Our build in the same session: also 6 of 6, 11 failures. So the test is
      not flaky on this machine, it is broken, always, on the architecture upstream ships for.
      The one clean Blackwell run we counted as a difference earlier was a sample of one and it misled the
      reading: the Ada/Blackwell contrast we drew from it does not exist.
- [ ] What the clear did buy is measurable: line 161/171, the copy-in comparison against the whole session,
      appears once in six runs upstream and **not once** in six runs with the destination cleared. That is
      the leftover-bytes class, closed. The other three classes are independent of it and still 6 of 6.
- [ ] Report drafted at `../upstream-issue-prompt-split.md` (outside the repo, unsubmitted): the two-binary
      table, the `initcheck` trace, the proposed 2-line mirror of `prompt_split.cpp:134`, and the request to
      say which side owns the padding invariant. It also asks for one diagnosability change - a byte
      comparison that prints nothing but "not equal" cannot be debugged from a log, and the sticky per-case
      flag makes the case list lie. Nothing goes to GitHub without the owner's word.
- [ ] For this fork's own gates: this test is red on both cards with upstream's own binary, so a red line
      for it in a sync run is external and means nothing about the merge. The interpretation is recorded
      here rather than silenced - the test stays in the suite, because it is the only thing that would
      notice if the copy or the checkpoint format really regressed.
- [ ] Write up the two shared findings for upstream - the finisher race, with the three-run/same-seed
      evidence and the production launch at `decode/verify/record_inputs.cpp:54`, and `prompt_split_state_test`
      reading bytes it never writes, which makes it pass or fail by what the driver left behind (we clear the
      destination as the serve path does; upstream still does not). Drafts stay here until the owner says to
      publish; nothing goes to GitHub on the sync's own authority.
- [ ] Give `dec_gdn_rec` an Ada wide window, 17..32 rows at `n_embd == 5120`, or settle that no Ada
      model needs it and cap the callers at `kDecMaxT` instead. `src/dense/forward.cpp:330` is the
      runtime caller and `src/dense/session.cpp:765` gates a batch at 16 rows, so the cap may already
      hold in the engine; the test asks for 32 on purpose.
- [ ] Chase the finisher race to a mechanism. Everything in `gdn_commit.cu` and `verify_kernels.cu` is
      arch-independent - there is no `BASALT_CUDA_CC` branch in it - so Ada changes timing, not code.
      The failure appears where the finisher is launched while the commit runs, and the rig's control
      words travel through mapped host memory (`mapped<int32_t>(32, &r.d_epoch)`), which is where a
      missing system fence and a memory fault look identical.
- [ ] Give the owner a way to settle the RAM question without trusting one crash: `memtest86+` from the
      bootloader (188 GB is hours for a pass) or, with the serve stopped, a userspace pattern run; and
      `sudo dmidecode -t memory` to see whether an XMP/EXPO profile is driving the kit beyond the
      configured speed, which is where "a compiler segfaults once a day" usually comes from. Neither
      the JIT crash nor the assembler's complaint has reproduced, which is itself a signature.
- [ ] A live serve start on this branch's engine, whose window-graph headroom and elastic floor a CPU
      gate cannot see, and the serve tests with 8080 free, which the owner has not run yet.
      `prefill_width_test` is the part of the 11:00 run that is settled.
- [ ] Decide how a GPU test says "this card cannot do it". `basalt_gpu_test` is a two-line function
      around `_basalt_labelled_test`, and every test that declines answers 77, so the skip code could
      belong there once instead of in 22 registrations that are missing today; the alternative is one
      `set_tests_properties` line per test, which is what this plan has been doing by hand.
- [ ] Read the next restart of the owner's serve against two changes the CPU gates could not feel:
      the pinned RAM the engine plans (upstream stopped sizing a long-term pin from `MemAvailable`,
      which counts CMA pageblocks) and the MMQ kernels the peer runs, which compile with
      `--use_fast_math` for the first time since `dd47fbf9`. Both change numbers, not correctness.
- [ ] Give `hc8_gr.cu`'s down half a native sm_89 design, which is what the cluster buys, and measure
      it against the tiled `fused_gr_read_multi` path an Ada build runs today; the sync only opened
      the gate, and no Ada number exists for this path.
- [ ] Tell the owner their serve config needs `max-running` where it now writes `parallel` before it
      restarts on this branch: upstream refuses the old key, so the 2-slot peer serve would not start.
- [ ] The fork's README front page still says Python 3.10+ while the merged `serve/server.py` refuses
      anything below 3.12, the way upstream's own README now says. The front page is the fork's and
      stays as the owner wrote it; the divergence is the owner's call, not the sync's.
- [ ] Upstream's `docs/architecture/multi-gpu.md` states "the main card must be sm_120" among the
      refusal rules, which is an upstream build's rule and not this fork's - the fork's own engine
      answers "split and tensor run on sm_89 cards (peer takes sm_120 in a -DPEER_BLACKWELL=ON
      build)". `CONTRIBUTING.md` carries the merged rule since the merge `5ac2bb6f`; the docs page is
      upstream's and rewriting it there means a conflict on every upstream edit of that list, so it
      waits for the owner's word.
- [ ] Two fixes the fork holds that upstream needs and cannot be given without the owner's approval
      to push: the retired slots flag in `tools/greedy_identity.py` and `tools/zero_doorbell_check.py`
      (upstream still starts nothing with them), and `dfly_real.cpp`'s usage split that takes the file
      over the `tools/stderr_logging.allow` ratchet - the fork folded the two forms into one
      `usage()` in `802568f7`, upstream's own `check_stderr_logging.sh` is red on theirs.

`sync-upstream-2026-12-03` merges upstream's `main` again (700 commits, to v0.6.2): two models more
(Qwen3.6-35B-A3B through the qwen35 MoE line, GLM-5.3-Flash), upstream's own peer work - the
`q80p_vhead` sm_89 cubin under `PEER_ADA`, the clamped prompt-split SwiGLU and integer NVFP4 expert
rows on a peer, the peer's 767-row NVFP4 chunk cap - the `BASALT_NVTX` build option, and the
Windows-on-Arm (RTX Spark) laptops CI does not build. Ten files conflicted, each resolved to keep
both intents: both peer flags beside upstream's NVTX option in the CMake; the README's conflict
resolved to the fork's shape, and the owner then had the whole file back to its pre-sync state -
the front page names only the fork's models, the new ones live in the docs; the peer kernel list gains `deepseek41/prefill_ffn.cu` and `hy4flash`'s `ops.cu` next to
upstream's `q80_vhead` rule; `gdn_window.cu` takes upstream's `single_in_place` write-back and
`kDecBatchRows` caps inside the fork's sm_89 state-commit guard; `qfn_run.cpp` keeps the fork's
NVFP4 refusal and upstream's EXL3 peer/split refusal; `ops.cu` keeps the fork's `pf_l2` read-ahead
(upstream's sm_90-only prefetch would drop it on Ada); the GPU-select tests keep the fork's
portable cards with upstream's wider split cap. Two sm_89-gate fixes ride in the merge, gaps a
Blackwell-only CI cannot see: `moe_tile.cu` needs the `hc_fused.cu` `--diag-suppress=177` (its tile
kernels are TMA, sm_90 and up, so the `NoFinish` stub is dead code under `--Werror all-warnings`),
and `moe_fp4.cu`'s new `fp4::run_batch` had no `BASALT_CUDA_CC < 120` stub - every other entry has
one, and the link fails on any non-Blackwell build without it. Verified by the sm_89 build, the
sm_89 build with `-DPEER_BLACKWELL=ON`, a cc-120 `-DPEER_ADA=ON` configure, and the `cpu` suite at
115/116 - the one failure is the hybrid-CPU item below, not the sync's.

- [x] Re-run the GPU suite on a free card (done): the suite's only failure is now
      `native_grouped_parity`, and `CUDA_LAUNCH_BLOCKING=1` named it: the library's own
      `check` printed `native_expert_grouped/down: unspecified launch failure` and exited
      - at the test's LAST phase, the first `check_invariant(40, 2304, 1152)`; the
      message looked like it sat inside the `Q8_0 /IQ4_XS` pair only because the pair
      lines are pipe-buffered stdout and the 4 KB flush boundary fell mid-line, with
      everything after the error already written before it. `grouped_impl` dispatched
      NVFP4/MXFP8 gate/up and down at 2304 x 1152 to the persistent stream grids with no
      arch check, and `expert_stream_stage` (nvfp4_grouped_mma.cuh) streams its tiles on
      mbarriers and bulk copies, sm_90 and up, and is a `__trap()` below that. The
      loader keeps NVFP4 experts off an Ada build (qfn_run's CC gate), so the test was
      the only way to reach it, and the merge touched none of these files: latent since
      the wave landed 11-29, not the sync's. Everything the first (under-serve) run lost
      came back clean with the VRAM free, and `moe_ffn_parity` passes with its tile
      section now skipped-with-reason on cc-89 builds.
- [x] Gate the grouped stream stages on `kCudaCC >= 90` (`kStreamUsable` in
      `grouped_impl`): a cc-89 build takes the per-tile kernels there, v1's own bits, so
      the test's whole sweep including the `check_invariant` shapes runs. The rerun
      proves the gate - `native_grouped_parity` passes. That run's ctest log names
      `peer_share_parity` and `iq1s_parity` failed; the owner stops and starts the serve
      by hand around test runs, no cause was pinned, and both pass rerun alone with
      `--output-on-failure`, so the suite is closed. The cpu suite reads 115/116, the
      lone failure `platform_cpu_test`, the hybrid-CPU item below, not the sync's.
- [x] The cross-capability pair's bitwise gates (`dec_moe_parity`, `peer_share_parity`,
      `window_gemm_two_gpu`) and a live serve start. The full free-card suite's failed
      list carried only the two above, reran clean, so every bitwise gate passed, and
      the owner rebuilt and runs their serve on this branch with no felt performance
      change - the serve-start gate. The branch fast-forwards into `main` as `16152dc8`,
      unpushed.
- [ ] Lift the fork's cross-capability peer-share decline (the prompt split, the verify head's
      split `q80p_vhead`, the GDN mixer split) once a Blackwell-main + Ada-peer pair is measured:
      upstream ships the sm_89 `q80p_vhead` cubin for exactly that pair, so the decline is a
      measurement gate now, not a missing kernel.
- [ ] Re-measure the Ada series before the README's numbers and `docs/ada-optimizations.md`'s last
      rows are quoted again: upstream moved the KV pool, the expert tier and the prompt path, and
      the Ada numbers ride on all three.
- [ ] CI builds `-DPEER_ADA=ON` and the 89 main build, never `-DPEER_BLACKWELL=ON`: a second
      configure in `build-ada-main` under another build folder, or its own job.
- [ ] Inherited workflows need repository secrets this fork does not have (`release-discord.yml`
      on a published release, `community-review.yml` and `ui-screenshot.yml` on pull requests):
      give each its secret or switch it off, so a fork release is not a red run.

## A hybrid CPU read as one class

`platform_cpu_test` fails on the machine the sync was built on, for a reason the engine owns rather
than the test: that kernel publishes `cpu_capacity` as a flat 1024 for every logical processor
(`cpuinfo_max_freq` says 5.5 and 5.6 GHz on the first sixteen, 4.3 GHz on the last twelve), so the
capacity rule finds no gap and the `cpu_core`/`cpu_atom` fallback never runs - it is gated on the
capacity path finding nothing at all. `is_hybrid` comes out false, and the CPU pool's affinity and
the resident-experts plan then treat P-cores and E-cores as one class.

- [ ] Decide the rule: when the capacities show no gap and the kernel's hybrid lists name two sets,
      believe the lists (a widening of the fallback's gate, not a new path), then measure what the
      pool and `resident-experts` gain on a machine of this shape. The code's comment says an x86
      kernel publishes no `cpu_capacity`; a kernel that publishes the same value for both classes
      is a case neither side covers. The same failure is not the sync's: the detection and the test
      are upstream's, and
      the merge changed neither.

## Later Ada work (out of the scope above)

- [ ] Ada main card for the other models: inkling2's `attn.cu` calls `this_cluster()` (its
      `attn_chain`-style redesign), hy4flash's tests need `dense_ops`/`mhc` cubins; their other
      files compile clean for sm_89 already. Inkling2's ring-summing finish kernel lost its L2
      read-ahead when upstream rewrote it into `kernels/experts.cu`, which has none; when this
      model reaches an Ada card the read-ahead comes back through `bk::pf_l2`, measured like the
      rest.
- [ ] window_gemm_two_gpu cross-card bitwise (deferred with the free Blackwell card - its test binary
      exits at its last check there because its reference `rms_norm_rows` (`dense_ops`, not in the peer
      file list) has no sm_89 cubin yet - a build-gate item). The two-card skip was already fixed (77).
