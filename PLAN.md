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

`a37ab31a` + `cf6b0c97` at 14:55 (`7b86d54a`), two commits of community data - a 9800X3D NVFP4 run and a
laptop Ultra 9 275HX run, both Qwen4-35B-A3B, page at 240. No code, so nothing was rebuilt and the four
build directories kept the sm_89 binaries they already held; every other gate ran: `check_benchmarks.py`
ok at 240 runs, the four repo checks, `pytest tools` 538 passed / 6 skipped, the web-log test, ISA
isolation at 0 functions, `--list-flags` byte-identical, cpu suite 110/111 with `platform_cpu_test` still
the only failure. Two numbers in the new rows are worth naming, not fixing: the X3D run puts prefill at
64k (8678.6 t/s) *above* its own 16k figure (7611.1), where the other run moves the expected 1.4% the
other way - two prompt shapes or two orders, most likely, not a speed claim to repeat; and the laptop run
ships `quant: unknown`, which the new registry accepts by design but which leaves that row uncomparable
to every other row of its model.

`5d40f123` + `a6b06b95` + `0cdb22d9` + `57edf198` at 15:30 (`cda5f381`): two more community runs (page at
242) and a piece of CPU-kernel work - the IQ1_S/IQ1_M rows move out of `iq1_avx2.cpp` into
`iq1_avx2_rows.inc` with each width getting its own register frame behind a new
`BASALT_NOINLINE` (`include/basalt/platform/compiler.hpp`), which is what removes the AVX2 spills, plus a
new AVX-VNNI + BMI2 row file called only behind `cpu_avxvnni_ok()`, with its absent-arch stubs in
`x86_absent.cpp`. No conflict, every fork gate greps where it was (`kCudaCC` 20 files, `kStreamUsable`,
`--diag-suppress=177`, `pf_l2` 8, `peer_ada` 10, `elastic_floor_mib` 4, five `< 120` stubs), and our own
`cmake/target_arch.cmake` still takes 8.9. Gates: four builds exit 0 with `bin/` ending sm_89, cpu suite
111/112 with `platform_cpu_test` the only failure and the count up to 112 on upstream's new CPU test,
`pytest tools` 538 passed / 6 skipped, the web-log test, four repo checks, ISA isolation 0 functions,
`--list-flags` byte-identical so no old flag names to chase in `tools/` or `serve/` this time.
`iq1_avx2_test` runs 0.01 s and it is not a skip hiding as a pass - run directly it reports
`[base]`, `[vnni]` and `[disp]` all bit-exact against ggml at 2304 columns; this kernel spells the
capability `avx_vnni` and 28 of 28 CPUs have it, so the new VNNI path really is exercised here, while
AVX-512 is absent on the 14700KF, which is why `-LE avx512` stays in the gate.

`d4c6739d` + `fe03cb21` at 16:00 (`89cf753b`), both in `qwen4exp/serve/qfn_vision.cpp`: `vis_set` used to
move the incoming pictures into the slot before it could fail, so a refused image-table allocation or a
failed upload left the slot holding pictures whose position rows it never owned; now the state is committed
only after the upload succeeds, and a failed embedding read puts the previous pictures and row state back.
This is the `--vision` path our live serve runs, and no test touches it - `grep -rln "vis_set\|slot_embeddings"
tests/` is empty - so the cpu gate proves the build, not the fix; the first thing that will exercise it is a
serve with pictures. Gates as before: four builds exit 0 with `bin/` ending sm_89, cpu suite 111/112 with
`platform_cpu_test` alone, `pytest tools` 538/6, four repo checks, web-log test, ISA isolation 0 functions,
`--list-flags` byte-identical at 135 lines. What to watch next: upstream has an unmerged
`feat/cpu-iq-avx512-vnni-bmi2` branch (`fdfd1ef2`) adding `src/kernels/cpu/iq_avx512.cpp` and editing
`native_expert.cpp` - when it lands, it is the ISA-isolation gate's business, and this 14700KF cannot
execute it, so our cpu run will only prove it links.

`bc703204` and the 21 before it at 17:00 (`c08890a2`): 45 files, +2678/-294, three things at once.
Grammar prunes illegal drafts and proposes forced continuations, gains zero-copy `copy_drafts` and a
greedy check, accepts unordered keys in nested tool-call JSON, keeps `DraftPolicy` calibrated with a gate
on forced extensions, and brings an opt-in `-t grammar` bench fixture. The DFlash 2 draft head scores the
pack's own draft vocabulary, uploads context rows from a staging copy, and makes plan and bind one
decision. And `native_q8_0_mmvq_rows` scores Q8_0 rows picked by id on int8 tensor cores -
`mma.sync.m16n8k32.s8` behind `__CUDA_ARCH__ >= 800`, so Ada runs the tensor-core path rather than being
gated out of it. Also: the ngram reader submits its reads outside the worker lock, a verify window's PLE
rows go out as one request, and a prompt's context rows are capped at 768. Clean auto-merge, every fork
marker greps where it was. Gates: four builds exit 0 with `bin/` ending sm_89 (17:06), cpu suite
113/114 - the count is up two on upstream's new tests and `platform_cpu_test` is still the only failure -
`pytest tools` 539 (up one, the grammar bench fixture), four repo checks, the web-log test, ISA isolation
0 functions, `--list-flags` byte-identical at 135 lines.

`68d371fe` + `84cc024c` six minutes later (`b5e5cad0`): the DFlash 2 plan now counts what load and bind
actually allocate (with `tests/models/qwen4exp/dflash2_plan_test.cpp`, the cpu count up to 115), plus one
community run - 3900X with a 5070 Ti over PCIe 3.0 x16, `h2d_gbps: 14.2`, which is the honest number for
that link. Again clean, again every fork marker where it was; four builds exit 0 (`bin/` sm_89 at 17:17),
cpu suite 114/115 with `platform_cpu_test` alone, `pytest tools` 539/6, repo checks, web-log, ISA 0
functions, `--list-flags` byte-identical, `check_benchmarks.py` ok at 243 runs.

A correction, kept because the first version of the note was wrong and the mistake is the kind worth
remembering. Reading four rows at 19:45, I wrote that `prefill_64k_tps` above `prefill_16k_tps` had to be a
fixture artifact - "a longer prompt does not get cheaper". At 20:45 the whole table says otherwise: 247 rows
carry both numbers, 206 of them (83%) put 64 k above 16 k, median ratio 1.10, 10th to 90th percentile 0.82
to 1.46, and `tools/community_gate.py:36` prints the expectation outright - `RATIO_LOW, RATIO_HIGH = 0.3,
6.0`, "bounded around the spread of the table". Worse for my theory, better for the table's: within one
model the ratio is nearly a constant whatever the quant - giveen's four `qwen3.8-flash-next` rows on one
5090 give 1.10, 1.11, 1.13, 1.21 across EXL3-3.5, NVFP4, NVFP4-QAD and Q8_0 - while across models it ranges
from 0.54 (gemma-4-12b FP8) and 0.72 (qwen3.8-27b) to 1.60 (deepseek-v4.1-flash IQ2_XXS). A cold-graph
ordering would not cluster by model; the shape is the models themselves, where a fixed per-chunk cost
amortizes over four times the tokens and only quadratic attention takes the gain back. So the flag stands as
the rule says - measure the odd number against the distribution - but against the distribution, not against
what seemed obvious at four rows.

`c4f6454b` and the four before it at 20:45 (`b61ea7ba`), 9 files, +269/-132: `gemm.cu` pins a fixed-order
split-K algorithm when no split-K 1 algorithm holds at every width, with the pin candidates in fixed
arrays instead of the search's own containers, and the page gains seven community runs on a 5090 across ten
models. Clean auto-merge, no fork line nearby (both touched files were identical to upstream before it),
markers all where they were. Gates: four builds exit 0, `bin/` sm_89 at 20:45, cpu suite 115/116 with
`platform_cpu_test` alone, `pytest tools` 540, repo checks, web-log, ISA 0 functions, `--list-flags`
byte-identical, `check_benchmarks.py` ok at 247 runs.

`89c94034` and the 23 before it at 19:45 (`b3ba7514`), 38 files, +1461/-131, and the first conflict of the
day. Upstream moved the elastic KV's room into a `read_room()` lambda that adds the window graphs'
headroom, re-reads the driver's telemetry after an unmap (paged drivers report late), and retries the
expert cache's tail cut when unmapping frees less than asked - all three in the same lines where the fork
substitutes its `elastic_floor_mib()` for the asked reserve. Resolution keeps both: their lambda, our
floor, so the file's whole diff against `upstream/main` is that one rule in five places. Verified by
reading that diff, not by hoping.
Everything else in it: deepseek41 aliases disjoint prefill scratch (19*n to 11*n); inkling2 decides the
peer prefill arena per layer from the two cards' rates and indexes its staging mask by slot, not expert id;
serve reconfigures stdout/stderr to UTF-8 for Windows wrappers; `verify_pack` splits merged source tensors
as the converter does; grammar tolerates dangling `$ref`s; the draft-cumulative bin table is recalibrated
to measured acceptance; CI builds only the models a push changed; Windows links only the shared CUDA
runtime; two community rows (page at 245). Fork markers all where they were, and the cross-capability
decline files (`gpu_select.cpp`, `card_model_kernels.hpp`, 50 lines of ours) the merge did not touch at all.
Gates: four builds exit 0 with `bin/` sm_89 at 19:48, cpu suite 115/116 with `platform_cpu_test` alone,
`pytest tools` 540 (+1), repo checks, web-log, ISA 0 functions, `--list-flags` byte-identical.

## The GPU suite on this box: what is red, and whose it is

The first full CUDA-suite run here (serve stopped, `build-sync-89 -L gpu -LE avx512 -j 1`): **154 tests,
132 passed, 15 skipped by the fork's own capability gates, 7 failed**, 12 minutes. A batch log cannot be
read for order - stderr cuts into block-buffered stdout, and a segfault loses its buffered output
entirely - so every failure was then taken one at a time, and the interesting ones on the second card.
Verdicts, each with the evidence that earned it:

- `hc8_parity` - **a fork gap, not a bug.** The down half (`lo`, `inject`) sits under `__CUDA_ARCH__ >=
  900` in `hc8_gr.cu`, so on Ada nothing writes it and the test compares silence against a reference
  (max abs 1.78 against a 1.88 column max) while the up half is bitwise. What is owed here is the native
  sm_89 design, not a fix.
- `dec_moe_parity_a3b` - **a harness gap, fixed.** The test answers 77 below cc-120 and `93045a4b`
  registered the skip code for `--nvfp4` and `--kq` but not `--a3b`, so the suite counted a decline as a
  failure. The same shape waits wider: 22 GPU tests print their own `SKIP: no sm_120 device` and return
  77 with nothing in CMake told about it.
- `peer_share_parity`, `dm_table_put_parity` - **the wrong build, not the wrong code.** Without
  `-DPEER_BLACKWELL` the peer card runs the main card's `compute_89` PTX JIT-compiled for sm_120 - 8.8
  TFLOP/s and 40 MACs per SM-cycle against the main card's 76.4 and 154 - and that JIT is exactly where
  the batch run's segfault landed (`libnvidia-ptxjitcompiler.so.620.73.04`). From `build-peerbw-89` both
  pass (37.4 s, 14.7 s), and `dm_table_put_parity` under `memcheck` is IDENTICAL with 0 errors.
- `dec_gdn_parity` - **a fork gap; crash fixed, window open.** Every case bitwise to the last section
  (CPU error at most 2.5e-06), then the 32-row dense case died on a contract the fork left behind: the
  admission allows 17..32 rows at `n_embd == 5120` for upstream's cluster path, while this build's
  `#else` hands the recurrence to `dec_gdn_rec_split`, whose ceiling is 16 rows - killed two lines later
  by `std::exit(1)` naming the wrong function. The admission is now conditional on the branch that
  implements it (`310ede84`), and the same test **passes on sm_120** with a reference error of
  `2.51704453e-06`, which is the figure an Ada wide window has to reach.
- `dec_commit_parity --finisher` - **upstream's, and a race.** `std::mt19937 rng(23)` draws the same 200
  (n_keep, variant) pairs every run; three runs produced three different epoch sets. In the
  deterministic section only the finisher launched 300 µs into the commit disagrees, while
  `finisher chain (200 epochs, no host sync)` stays bitwise on Ada and FAILED on Blackwell. The path is
  upstream's - `src/models/qwen4exp/kernels/verify_kernels.cu` (there is no `gdn_commit.cu`, an earlier
  reading here named one) and the test are byte-identical to `upstream/main`, with no `BASALT_CUDA_CC`
  branch in it, so a card changes timing, not code: a 36-SM card holds a commit's kernels in flight long
  enough to show what a faster card hides. The production caller is `decode/verify/record_inputs.cpp:52-54`.
  One caveat, learned the hard way while checking the claim: that file does carry a fork delta - `pf_l2`
  where upstream issues `cp.async.bulk.prefetch.L2.global` - but inside `gdn_commit_lazy_kernel`'s
  read-ahead, while the finisher rig runs `gdn_commit_layers_dyn` and `gdn_commit_finish`. So the verdict
  stands for `--finisher`, and `--lazy` is another matter: upstream's bulk prefetch does not compile for
  sm_89, which is why `include/basalt/kernels/l2_pf.cuh` walks 128-byte lines here, so anything a
  lazy-versus-commit difference shows on Ada is fork timing and cannot be quoted at upstream.
- `prompt_split_state_test` - **upstream's, and not flaky: it fails every run here.** Below.

Two traps in reading this suite, both of which cost time here: the harness's result flag in
`prompt_split_state_test` is **sticky**, so one failed check prints `FAILED` for every case after it - the
case list over-reports and the trailing `N failures` under-describes, and only `FAIL file:line` lines are
countable; and a sanitizer run's `Target application returned an error` is the test's own nonzero exit,
not a sanitizer fault.

### prompt_split_state_test: 12 of 12 runs red, upstream's own binary included

The test compares whole buffers byte for byte while not all of those bytes are defined. `session_init`
carves its arena by a pointer bump (`src/models/qwen4exp/decode/session.cpp:77`) and writes nothing; the
arena comes from a bare `cudaMalloc` both in the test (`:127`) and in the engine
(`src/models/qwen4exp/load/sessions.cpp:199`); and the test clears only the prompt session (`:142`) while
its comparisons read the whole one. `compute-sanitizer --tool initcheck` named it - `Uninitialized access
... on access by cudaMemcpy source` inside the test's own `get()`, the flagged addresses stepping by
exactly 0x20 through a 368,640-byte snapshot - and `memcheck` stayed at **0 errors on both cards**, which
is the expected division of labour: bounds against definitions.

The product is the side that is right. `session_zero` (`session.cpp:288`), `slot_state_zero` (`:211`) and
`prompt_session_clear` (`:364`) exist because a stale state row contributes - the comment in `session_zero`
says a stale conv row "is a real contribution and not a zero" - and the serve path clears the destination
of a handoff before copying into it (`serve/prompt_split.cpp:134`). The test never did. Mirroring that one
call, test-only, closes exactly the class it should: the copy-in comparison fires in 1 of 6 upstream runs
and in **0 of 6** of ours.

The rest is not leftovers. Pristine upstream (`a52b5798`, a detached worktree built for sm_120, since
upstream's `cmake/target_arch.cmake` refuses 89) ran **6 of 6 red with 14 assertion failures**, at lines
161, 191, 198 and 225; our binary in the same session, 6 of 6 with 11, at the same four checks (+10 lines
of our own, so the texts match). The fork carries nothing of its own in the mechanism:
`src/core/staged_copy.cpp`, `decode/layer.cpp` and `decode/session.cpp` are byte-identical to
`upstream/main`, and the only fork change in the four files involved is the test's own 22 lines.

Four theories died reading the code, recorded dead so they are not reopened: an out-of-range write
(`memcheck`, 0 errors, both cards); a `page_mul` pitch walking a neighbour's slots (each grouped state
addresses its own tenant - `pool_array`, `layer.cpp:669`); `StagedCopy::wait()` being one-sided (it syncs
the destination stream, and both failing checks read the destination); `idx_pooled` being strided when
grouped (zeroed contiguously, copied contiguously). One survives, and it is the only mechanism that fits a
fixed seed whose result still moves: the test reads the arrays twice, `before[k]` and `got`, through two
separate `arrays()` calls, with an elastic arena's mapping allowed to grow in between. The question that
cannot be answered from a fork is in the report: who owns the padding of a session arena, given that a
checkpoint's `state_a` is the whole GDN arena and so ships bytes that were never written.

- [x] Sanitizers on both cards - `memcheck` 0 errors, `initcheck` names the uninitialized reads.
- [x] Reproduce on pristine upstream - 6 of 6 red, so a red line for this test in a sync run says nothing
      about the merge. The test stays in the suite: it is the only thing that would notice a real
      regression in the state copy or in the checkpoint format.
- [ ] Publish the two reports when the owner says the word. The `prompt_split_state_test` one is written and
      held at `../upstream-issue-prompt-split.md`, outside the repo, and the finisher-race one is written and
      held at `../upstream-issue-finisher-race.md` - the three-runs-one-seed table, the mapped control block,
      and the two questions we cannot answer from a fork (is a mid-commit launch specified at all, and is the
      control block read with system scope). Neither goes out without the owner's word.
- [ ] The destination clear stays as its own commit, `227ee9e7` - nine lines, this file only, reverse-patch
      verified clean against HEAD. Decided with the owner on 2026-12-05: keep the closed class now, and when
      upstream lands their own fix, `git revert 227ee9e7` leaves the test byte-for-byte theirs again. A merge
      that adds their call beside ours is harmless too - clearing twice is the same state.
- [ ] Make the byte comparisons say where: the first differing offset, and the row or page it belongs to.
      A `not equal` without a position is undebuggable from a log, ours or theirs.

## Open items the CPU gates cannot see

These are the ones no amount of building and `ctest -L cpu` can answer; each needs a free card, the
owner's serve, or the owner's decision.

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

## The record of the previous sync, kept short

`sync-upstream-2026-12-03` (700 commits to v0.6.2, merged and fast-forwarded into `main` as `16152dc8`)
brought two models more, upstream's own peer work including the `q80p_vhead` sm_89 cubin under
`PEER_ADA`, `BASALT_NVTX`, and Windows-on-Arm. Ten files conflicted and each resolution kept both
intents - README back to the owner's shape, the fork's `pf_l2` read-ahead inside upstream's prefetch
rework, the fork's NVFP4 refusals beside upstream's EXL3 and peer ones, upstream's `single_in_place`
write-back inside the fork's sm_89 guard. Two sm_89 gaps surfaced in the merge that a Blackwell-only CI
cannot see: `moe_tile.cu` needing `hc_fused.cu`'s `--diag-suppress=177` (TMA tiles are sm_90 and up, so
the `NoFinish` stub is dead code under `--Werror`), and `moe_fp4.cu`'s `fp4::run_batch` having no
`BASALT_CUDA_CC < 120` stub, which fails any non-Blackwell link. The suite that followed closed clean:
`native_grouped_parity` was a latent sm_90 stream stage reached from a test on an Ada build (gate landed,
`kStreamUsable` in `grouped_impl`), and everything else that looked red reran clean once the VRAM was
free. `prefill_width_test` passing is what settles the per-shape pinned cuBLAS algorithm (#132) on Ada.

## Two dropped fork lines, recorded before they are forgotten

Deleted on the owner's word on 2026-12-05, both outside the sync's scope, neither merged here - their 19
commits exist only in `../basalt-removed-branches.bundle` (`git fetch ../basalt-removed-branches.bundle
'refs/heads/*:refs/heads/removed/*'` brings them back to look at):

- `resident-ram-peak`, 14 commits, ending in "a load that runs out of RAM stops its copy, not its start" -
  the behaviour a machine with a 5.9 GiB expert pool needs when a plan reads the room wrong. The open item
  about the pinned RAM the engine plans is the same territory; it now has no code behind it in this branch.
- `dsh-12ec4fb1-fa69`, 5 commits: the hybrid CPU read (a flat `cpu_capacity` on an Intel hybrid made the
  10%-gap rule see one class of cores, so this 8P+12E box sized its pool as a plain machine - 19 workers
  where the hybrid rule wants 13; the fix was the `cpu_core`/`cpu_atom` fallback firing wherever the
  capacities show no gap, hand-verified: `hybrid=1 p_cores=8 p_threads=16 e_cores=12`), the CPU warm-up
  running cold on mixed-size packs, and the `warm-experts 4` / `pool-workers 19` measurement. It never
  touched `platform_cpu_test`, so deleting it changes nothing about that test's standing - but the
  hybrid-CPU section below has lost the only code that answered it, and re-deriving it means reading PMU
  core lists again on a box where `cpu_capacity` lies flat.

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
