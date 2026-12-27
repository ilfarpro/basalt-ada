# Ada (sm_89) optimizations and benchmark series

The working record of making Qwen3.8-Flash-Next fast on an Ada main card ([PLAN.md](../PLAN.md)
holds the plan; this file holds the numbers). Every optimization that claims a win records its
before/after here; a claimed win without a row here did not happen.

## The machine

**Current bench box (since 2026-12):** AMD EPYC 7443 (24 cores / 48 threads, 4 CCXs) on
8-channel DDR4 ECC (owner-installed, enabled - EDAC `amd64_edac` bound and rasdaemon record
zero CE/UE), 128 GB (125.6 GiB `MemTotal`); no reliable MT/s label - bandwidth reads come
from the harness (`109.3 GB/s` RAM read at the 2026-12-23 baseline). Four cards: RTX 4080 SUPER
(`320 W`, `gpu_unlock`: BF16/FP16->FP32 tensor issue 2.00x stock, INT8/dp4a/scalar unchanged;
PCIe 4.0 x16, `26.0 GB/s` H2D) as main + three RTX 5060 Ti (`180 W`, PCIe 4.0 x8, `14.2 GB/s`
H2D); every record up to 2026-12-24 ran the peer tier on two of them
(`--gpu 1,0,2 --gpu-mode peer`) - the third went in on 2026-12-24 and no series has used it
yet. Bus ids renumber between boots and slot moves, so identify a card by its UUID. One
operational trap: `gpu_unlock` takes its card as a PCI bus id, so the id has to be re-pointed
at the 4080 SUPER whenever the card changes slot (after the 2026-12-24 move the target sat on
a 5060 Ti; the owner re-pointed it, effective next boot) - check
`/sys/module/gpu_unlock/parameters/targets` against `lspci -d 10de:` before quoting the
`2.00x` figure. Kernel `7.0.0-48-generic`, boots `kho=off` + THP `madvise`/`defer` (100% 2 MiB
huge pages - see the 2026-12-09 huge-pages follow-up), driver `620.73.04`, CUDA `13.5`. When
the user's serve is up (port 8080) its traffic and pinned RAM are the confounder every series
accounts for; every row carries its serve CPU-seconds.

Some December tracks ran on the **remote 2-GPU box** (also EPYC 7443, 8-ch DDR4, `~110 GB/s`,
4080 SUPER + 5060 Ti).

**Previous box (retired):** Intel i7-14700KF (20 cores) DDR5 host, the first RTX 4080 SUPER +
RTX 5060 Ti, driver `615.71.09` / CUDA `12.x` at the time. Every November row is its row, and the
last rows naming it are the 2026-12-09 hardware pre-checks; from the 2026-12-09 huge-pages
follow-up on the verification lines carry driver `620.73.04` and the EPYC hosts. Its memory
bookkeeping is dropped as moot with the box - the owner raised the RAM speed on the night of
2026-11-26 (the 08:47 swap row, decode `55 -> 67` tok/s, is that change) and replaced the kit
on 2026-11-29; the "at 4000" / "5600" mentions in the November rows are that history. November
rows are comparisons against themselves and must not be cross-quoted against December rows -
the platform changed between them.

## The harness

- **Series (previous box, 2026-11-26; every December series uses the `-p 16384` A/B shape
  below):** `basalt-bench --community --model /mnt/2TB/Basalt/models/Qwen3.8-FN-UD-Q4_K_XL.basalt
  --submitter ada-main --community-dir DIR` (the preset takes the engine flags itself: `--gpu 0
  --max-context 66661 --kv int8`, expert cache auto). Cold process per fixture (conv, struct, prose
  decode; 16k, 64k prefill), no warm-up, no repetition - every number is a cold one.
- **A/B harness for experiments:** `basalt-bench -t conv,struct,prose -r 2 --seed 7 --gpu 0
  -o json --logs DIR -- --kv int8 [the one flag under test]` - one warm engine, two repetitions,
  a fixed sampling seed so both arms sample the same text; judged on ms per decode window, not
  tok/s. int8 KV because that is what the serve runs and what arms the decode path with the fused
  QSA prelude; the fp16 default runs a different engine and is not comparable.
- **ctest hygiene:** GPU `ctest` must run with `CUDA_VISIBLE_DEVICES=0`. A CVD-less run fails
  the multi-device tests environmentally (they touch the peer cards and fight the live serve;
  the list at 11ef05b9: gdn_chunk_parity, prompt_split_state_test, dec_moe_parity_kq,
  cvec_parity, host_registration_test, window_gemm_two_gpu, expert_tier_test, ds41_peer_parity,
  peer_share_parity - all still registered). The previous box's full-suite snapshot was
  **230/231** (2026-11-26, the only failure `platform_cpu_test`, since ruled won't fix); the
  suite has grown since - the current pass state and standing skips (`platform_cpu_test` won't
  fix, `pdl_order` skips on `sm_89`) are tracked in [PLAN.md](../PLAN.md), and that run's
  `/tmp` log and test tree are long gone.
- **Manual reference (the user's runs; previous box, 2026-11-26):** a story-about-the-moon generation, and a 91k-token
  prompt prefill. The user's method (verified 07:35): the serve from the moon section (GPU 0,
  port 18090, ctx 204800, defaults - no temperature manipulation); after the load first a
  short "Привет" turn, then a long Russian moon prompt ("long story about the moon backed by
  real scientific facts, own knowledge, no tools"); the rate is read over a **long**
  generation - 800 tokens is too short to see the stable ceiling. On this build (07:01, HEAD
  3651cfb0) the user measures **55 tok/s decode (52 on the 93045a4b-era build) with the
  prefill unchanged at ~3700** - the interim Ada-main result *of that box*; the canonical
  baselines since 2026-12-23 are the 2-GPU/3-GPU tables below and in PLAN.md.
- **Moon reproduction (2026-11-26, previous box; corrected 06:30 and 07:15):** the one-shot form is
  `bin/basalt --model <pack> --tokens "<ids>" --max-new 800 --kv int8 --vram-reserve-mib 128`
  (there is no `generate` subcommand to pass positionally before the flags - `basalt generate
  ...` is refused as `unknown argument: generate`). moon_ids = the tokens of
  `"Write a short story about the moon."` wrapped in the pack's chat template (16 tokens:
  `248045,846,198,7734,264,2716,3255,883,279,17257,13,248046,198,248045,74455,198`, encoded
  with the repo's own `tools/tokenizer.py`). The one-shot path needs a low cache cap
  to leave graph headroom (see the knife-edge section: `--expert-cache 1200`); with the
  chat-template ids it decodes 800 moon tokens at **45.3 tok/s** (accept 67.5%, 1.83 tokens
  per round - an earlier 86.3 figure came from a raw-ids prompt and is retracted below);
  the user-like serve path (a second serve on GPU 0, ctx 16384, one chat call with
  `max_tokens: 800`) measured 41.8 tok/s end-to-end cold, 66.0 hot (the engine's own tg lines:
  51.3 cold / 66.2 hot, hit 64.5-72.4%) - the user's hand figure of
  52 tok/s sits between (their serve: ctx 200k elastic under live traffic). Texts differ run
  to run (temperature 0.7); the row compares build to build, not the story.

| date | HEAD | decode conv/struct/prose (tok/s) | decode weighted | prefill 16k / 64k (tok/s) | notes |
|---|---|---|---|---|---|
| 2026-11-26 | 93045a4b | 37.1 / 52.6 / 38.0 | 48.3 | 2675 / 2947 | **superseded by the clean row below** - taken before serve CPU-seconds were accounted and the serve had live traffic through it; accept 70.9/98.1/67.7%, draft len 1.7/6.9/1.6; ~231 W of 320 drawn at ~2600 MHz SM while decoding |
| 2026-11-26 04:30 | 09941828 | 57.4 / 89.8 / 61.4 | 80.4 (preset's own) | 3520 / 3758 | **the clean HEAD series**: same preset, same pack, serve 0 CPU-s during the whole 210 s run (verified); accept 69.1/98.1/68.0%, draft len 1.8/6.9/1.5 - the workload is identical to the 93045a4b row, the code differs only in the log warning, so the old row's -35% is contamination (the serve's ~20-core bursts), not the cold preset: these cold-process numbers match the warm A/B harness's steady state (57.5-59.0 / 90.6-91.3 / 61.2-62.2). Page cache hot (pack mapped in 15 s); ram_gbps recorded 56.8 |

Resolved (04:30): the clean cold-process series above sits at the warm harness's steady state,
so the preset is not intrinsically slow - the baseline row sat 35-53% low because the serve's
~20-core bursts ran through it (it predates the per-arm serve accounting). The idle-clock ramp
theory does not survive: with the serve quiet, a cold process on freshly-captured graphs measures
the same as the warm harness. Every row from tonight carries its serve CPU-seconds. Rows dated
2026-11-26 sit on the previous box at its stock RAM speed (the one mid-night change is the
08:47 swap row); the planned post-swap community re-run was overtaken by the December machine
change - the canonical baselines are the 2026-12-23/24 tables.

Manual reference at `93045a4b` (hand run): story generation **52 tok/s decode**, 91k prompt
**3700 tok/s prefill**. The owner re-verified the same way at the 07:01 build (HEAD `3651cfb0`,
their method: "Привет" warm-up turn, long Russian moon story, default sampling, rate read over
the long generation): **55 tok/s decode, prefill ~3700 unchanged** - accepted as the interim
Ada-main result. Re-measured on DDR5-5600 at the same build and method (08:47): **decode 67
tok/s, prefill 4068** - the swap row is under the RAM verdict below. A 32-token cold
`generate` at the same commit: 27.6-27.8 tok/s decode,
37.9-39.1 tok/s prefill, TTFT ~17 s - the short run carries the cold expert windows, the long
runs reach the steady state; both are comparisons against themselves, not against the hand run.

## Q5_K_XL on the previous box's fresh DDR5 kit (2026-11-29, the owner's acceptance run)

The UD-Q5_K_XL acceptance run on the 4080 SUPER, the owner's own method (the manual-reference shape:
a "Привет" warm-up turn, the long Russian moon story, default sampling, rate over a **long**
generation; then the long-prompt prefill), on the worktree sm_89 build (`--gpu 0 --kv int8
--max-context 204800`, ctx 204800, grammar on, shipped default complement - 93.05 GiB page-locked,
2249 pre-filled VRAM slots, `prompt chunk auto: 19200 tokens`). Hand figures, verbatim:

> "Qwen3.8 Flash Next UD-Q5_K_XL 4080 Super DDR5 192GB (188 Gi) @ 4000 MT/s / Decode prose 45.8t/s /
> Prefill agentic 3200 t/s"

The engine-log receipts (`/home/ilfarpro/.cache/basalt/204066cc0553b993/engine.log`, over two
sessions at 12:15:56 and 12:31:32; the worktree profile, `engine 0.5.7`; 93.05 GiB resident RAM,
0 blob reads from the file at every step, 0 SSD traffic):

| window | line (shortened) | tokens |
|---|---|---|
| 12:18:14 | `prompt 10260 tokens = 0 reused + 10260 read in 6370 ms (1610.7 tok/s), 71 generated in 2096 ms (33.9 tok/s)` | warm-up |
| 12:25:06 | `prompt 10374 tokens = 10330 reused + 44 read in 657 ms (66.9 tok/s), 17755 generated in 387947 ms (45.8 tok/s)` | **the 45.8 figure exactly** - 6.5-minute generation, drafts 8214/11917, hit 58.9%, suffix drafts 57/121 |
| 12:30:25 | `prompt 92357 tokens = 9418 reused + 69120 of 82939 read in 21839 ms (3165.0 tok/s), 0 generated` | the 91k prefill, cancelled mid-flight (a double-issued request - 12:30:03 was `prompt 91967 tokens = 9418 reused + 0 of 82549 read in 294 ms`, cancelled immediately) |
| 12:43:02 | `prompt 10340 tokens = 0 reused + 10340 read in 6308 ms (1639.2 tok/s), 27851 generated in 636574 ms (43.8 tok/s)` | second window: 10.6-minute generation, drafts 10765/16317, hit 59.0% |
| 12:53:01 | `prompt 91967 tokens = 9418 reused + 82549 read in 26306 ms (3138.0 tok/s), 3084 generated in 75867 ms (40.7 tok/s)` | the 91k prefill re-run - 3165.0 / 3138.0, both the owner's "3200" |

Flags, honestly:

- **Hand figures, not the clean series.** 45.8 tok/s decode prose / ~3165 tok/s prefill are the
  owner's hand numbers, not a basalt-bench series or the A/B harness - no Q5_K_XL series or arm
  has been run. The 12:43:02 window reads 43.8 tok/s (longer run: 27851 tokens, 10.6 min) - the
  spread is recorded; the 45.8 is the better-measured run of the two and is the owner's number.
- **The "Prefill agentic" label is the owner's own.** The engine line behind it is the ~92k-token
  request (9418 reused + 69k-82k read, ~5 chunks of 19200). The receipts are 3165.0 and 3138.0
  tok/s; the owner's 3200 is the rounded figure. A second attempt (12:53:01) also generated 3084
  tokens at 40.7 tok/s after the prefill.
- A third, older untimestamped session in the same log (top of file, `RTX 5060 Ti`, main-repo
  profile `/home/ilfarpro/basalt/data/profiles/qwen4exp-48x512.prof`: `prompt 9995 tokens = 9951
  reused + 44 read in 658 ms (66.8 tok/s), 19787 generated in 466466 ms (42.4 tok/s)`, prefill
  `prompt 91310 tokens = 9084 reused + 82226 read in 40298 ms (2040.5 tok/s)`) ran the same pack
  on the 5060 Ti with the main repo build - that is not the acceptance run and must not be quoted
  as one. Mentioned only so the log's head does not contradict the two 4080 SUPER sessions.
- The smoke (21.12 tok/s over a three-token prompt with `--resident-budget-gib 40`, 16 tokens decoded) must never be quoted as the acceptance;
  this row is the acceptance.

Sanity: decode 45.8 sits below the same-box Q4_K_XL clean row (61.4 prose) and below the swap
row (67). The pack is larger: ~98.4 GB (91.5 GiB) of experts with ~3.8-4.2 MiB blobs against the Q4 pack's
~2.9 MB average, PLE 54.4 GB vs 28.8 GB. Directionally consistent with the RAM verdict (decode is
RAM-bound: the pack reads more bytes per generated token); accept rates do not explain it -
Q5 accepts 8214/11917 = 68.9% (12:25:06) vs the clean row's 68.0% (prose), near the same
difficulty, so the decode gap is bytes moved, not acceptance. Prefill 3165 sits below the same-era
clean row (3758) - the same direction, bigger blobs. The Q5 expert-cache hit rate (58.9%
this request) is not a like-for-like comparator - the clean row does not record it - and is not
compared across packs (different slot counts: 2249 vs 3040).
Neither direction is a regression to investigate against the smoke; both belong to the
"bigger pack, same memory" regime.

## What the SM-count gates actually hold on this card (2026-11-26, at 93045a4b)

> **Overtaken 2026-12-11:** the first bullet records the state at `93045a4b` - December landed
> native `sm_89` `hc_fused` + `mid_chain` (`hc_fused` now gates at `kCudaCC >= 89`, sm_89 on a
> native `cp.async.cg` pipeline; see the 2026-12-09/11 sections below). The second bullet
> stands: the `sms >= 128` term is live in `qsa_mid.cu` today.

The "re-tune the `sms >= 128` gates" plan item resolves into one live gate and one dead:

- **`hc_fused` / `mid_chain` are not SM-gated, they are architecture-gated.** Both kernels' bodies are
  `#if __CUDA_ARCH__ >= 900` - TMA bulk copies and mbarriers, which Ada sm_89 does not have (only
  Ampere cp.async). `mid_chain_init` reports "not covered (80 SMs, 101376 B optin smem; need 16,
  101376)" but the two numbers it prints both pass; the failing condition is its
  `hc_fused_supported()` guard. Ada runs the unfused hc8 kernels and the mid layer runs as staged
  (`cp.async`), checked bit for bit - no re-tune reaches these. The warning now names the term
  that refused (11ef05b9).
- **`qsa_qproj_half` is genuinely Ada-capable and the one live SM gate.** `qsa_mid.cu`/`dense_tc.cu`
  carry `>= 800` and a `>= 800 && < 900` Ada branch; the fused half path is a performance policy, and
  the only term of the gate that fails at 80 SMs is `sms >= 128`. At this geometry the other two pass
  with room: `(12288+15)/16 = 769 > 80` tiles (the multi-tile layout), and the halves' tiles are
  `2*16*(2560/256)*32 = 10240 B` against a 90 KiB bound. So enabling it on this card is one
  measurement, not a port.

## Is decode RAM-bound on this machine? (2026-11-26, the user's question)

The machine's steady state includes the user's serve (NVFP4 pack on the 5060 Ti): it pins 73.5 GiB
of experts in RAM, its host loop spins a core, and its real traffic arrives in bursts that hold
10-20 cores for minutes at a time - my bench pins another 67.6 GiB, together about 141 of the
pinned GiB, and both engines' expert pools read the same DDR5 channels. The hand benchmark
runs in the same conditions, so the comparison holds.

- Expert traffic, conv fixture: ~597 expert lookups per generated token, cache hit 62.9% at
  3040 VRAM slots of 24576, the average blob 2.9 MB; the dispatcher computes a window's distinct
  experts once, so ~460-640 MB of RAM reads per token. At the measured 57.5 tok/s that is 26-37
  GB/s for one engine; the harness's RAM read rate measures 49.6-56.6 GB/s at DDR5-4000 - 50-75%
  of the ceiling with the serve's pool wanting its share on top.
- The CPU expert pool scales +21% from 8 to 19 workers on conv, then only +2% from 19 to 24;
  28 workers (exactly the hardware-thread count) collapsed to 28.8 tok/s - SMT siblings thrash the
  L1/L2 the AVX-2 kernels stream through. The pool is near its ceiling; more cores do not help.
- The user's own experiment agrees from the other side: DDR5-4000 to 5600 gave +17% decode
  (63.3 -> 74) with prefill flat (2638 -> 2663) on the 5060 Ti.

**Verdict: decode here is RAM-bandwidth-bound; prefill is not.** DDR5-5600 (theoretical +40%)
should give roughly +10-20% on low-acceptance decode (conv, prose, stories), little on
high-acceptance (struct), ~0 on prefill - confirmed by the 08:47 swap row below. (The DIMM
decision flags written here for the old box were dropped with it.) The `--pool-workers` knob
above the auto size changes decode by only a couple of percent here; the bandwidth is the wall.

**Swap measured on the main card (08:47, the owner's run).** DDR5-5600, the same 07:01 engine
binary that measured 55 / ~3700 at DDR5-4000, the same serve command (the user's serve now on
the 4080 SUPER itself), the same method ("Привет" warm-up, long Russian moon story, default
sampling, rate over the long generation; the 91k-prompt prefill): **decode 55 -> 67 tok/s
(+21.8%), prefill 3700 -> 4068 tok/s (+9.1%)**. Decode landed just above the predicted
+10-20% band - the verdict holds. Prefill beating its ~0 prediction has a clean explanation:
the +0 was measured on the 5060 Ti serve running the NVFP4 pack, whose experts have **no
CPU-pool share** (the AVX kernels read i-quant/Q4_K/Q8 rows; NVFP4 decodes on the GPU) - its
prompt path streams them over PCIe, where the probed ~18 GB/s link, not the RAM, is the wall.
The Q4_K_XL serve's prompt path runs ~60% of its experts on the CPU pool (a one-shot night run:
"on the CPU 1564 (share 0.60)"), which streams them straight from the pinned arena - so its
prefill rides the channels and takes ~9% of the +40% theory. (Both serves were in resident RAM
mode throughout: with an expert profile present it is the default - options.cpp - and their
logs say "resident RAM mode ... no file reads"; `--resident-experts` as a flag matters on PCs
where the pack does not fit RAM, sizing a pinned copy instead of refusing or slow-mmap'ing.)
With 67 tok/s at 5600 the earlier per-knob measurements remain closed (the knobs moved
with the wall, not against it); the community series and the harness's ram_gbps predate the
swap and were never re-run - the box was retired in December, so the canonical baselines are
the 2026-12-23/24 tables, not the November community row.

## Optimization: `qsa_qproj_half` at 80 SMs - measured, the gate stands

`qsa_qproj_half` splits the Q-projection GEMV (N=2560 to NH*2*HD=12288) into a query half and a gate
half: the query half runs on block-per-SM (80 blocks), the gate half on 3/8 of the SMs (30 blocks)
beside the indexer-key branch, off the attention's critical path. The kernel's Ada branch had never
run on this card; with the gate lowered past `sms >= 128` for the measurement:

- `qsa_mid_parity --bench` on the 4080: **bitwise against dense_tc for all seven formats** (T 1..8),
  Q6_K/Q8_0 timed at T 1..4: dense_tc 41.6/50.8 us, the halves alone 22.6+26.9 / 26.2+27.2 us -
  the two halves together move the same bytes as dense_tc but need ~19% more time on 110 blocks of
  an 80-SM card; whether the hidden gate-half still wins is an end-to-end question.
- End to end, the only configuration where the path can run (int8 KV makes `fused_pre` true; the
  fp16 runs do not reach it): conv, two repetitions per arm, ms per decode window 40.748/40.796
  with the path ON vs 40.776/40.809 OFF, tok/s 57.6/59.0 vs 57.5/59.0 - the difference is noise.
  At T=1 the Q-projection's share of the 20.5 ms window is what the halves could shorten, and the
  halves' own sum is slower than the whole they replace.

**Verdict: the `sms >= 128` term is right for this card too, confirmed at 80 SMs - no change.**

## dec_moe's designed non-TMA path against the card's limits (`dec_moe_parity --kq --bench`, 02:3x)

The last PLAN bar item measured on the 4080 SUPER, all bitwise:

- resident VRAM grouped call, T=8, 28 groups, 73.8 MB: 108.65 us = 680 GB/s, and its glue alone
  87.14 us = 847 GB/s - at or above the card's measured tile-pattern ceiling (647 GB/s).
- the staged PCIe copy (the streamed-experts path) runs 17.1-19.9 GB/s at 8/16/32/64 blocks
  against the probed link's 18.4 - the link is the limit and the kernel reaches it; staged
  compute of 7 groups is 22.7-25.4 us.

Nothing sits between these kernels and their limits: closed.

## The one-shot VRAM knife-edge (diagnosed 06:35) and what the moon run revealed

The same one-shot command that completed cleanly at 01:1x began failing at
`verify: instantiate: out of memory` at 06:12. Root cause, measured with caps (the ~1-3 GiB
driver-side loss first suspected is retracted - there was none): the expert-cache auto-sizer
grabs essentially all remaining VRAM ("9.94 GiB free" -> a 9.55 GiB cache) and the verify
window (106 MiB), the MTP draft graphs, the PDL capture pool and cuBLAS workspaces then share
~0.3 GiB with the auto-borrowed prompt-path slots - a knife-edge that a few hundred MiB of
driver-side drift (idle `Reserved` read 350 MiB tonight) tips either way. Two facts make this
path brittle: the auto-sizer reserves for "what loads after" but not for the graph pools, and
**one-shot prompt-path borrowing adds ~330-371 slots on top of any `--expert-cache` cap**
(asked 1200 -> 1529 actual, asked 3000 -> 3371; the serve path's cap is exact - 3179 -> 3179
verified) - so caps of 2600-3100 still starved the graphs and looked like lost VRAM. With a
cap low enough to leave graph headroom (`--expert-cache 1200`) the run completes and
story-about-the-moon decodes (default small ctx; TTFT excludes init). The serve path never
hits the knife-edge (elastic KV yields cells to the cache and back): measured 41.8 cold /
66.0 hot tok/s end-to-end at ctx 16384 with the same pack and build.

The 86.30 read from that path is **retracted** (07:15). That run passed a raw 16-token id list
(`1207,318,8261,...` - a pre-tokenization from a foreign vocab, no chat template), and what it
generated drafted at **99.8% accept, 2.92 tokens per round** - the real chat-template moon
prompt runs 59-73% accept, 1.7-2.1 tokens per round. The same one-shot with the chat-template
ids and the same 1200 cap decodes the 800-token story at **45.32 tok/s**, right in the serve
path's cold-to-hot band. The "working set fits the cache" reading was wrong twice over: that
run swapped 3909 experts into the tier mid-decode (constant churn, no fit), and 1529 cache
slots did not make it faster than the serve's 2939. What the numbers say instead: the verify
round rate is near-constant at 25-34 rounds/s across one-shot and serve, 1529 and 2939 slots,
ctx 16k and 200k - and decode tok/s = round rate x tokens per round, so the 45-86 spread
between moon runs is draft acceptance (text difficulty), not the cache. Comparing moon rows
means quoting accept and tokens-per-round next to tok/s.

The serve slot-trade follow-up (smaller `--max-context` or kv-resident returns slots to the
expert cache) is **measured, and it is not a lever** (07:04, serve on GPU 0, quiet window,
0 serve CPU-s): KV is elastic - the ctx-204800 serve holds it in 0.7/3.1 GiB of cuda0 and gets
the same **2939-slot** cache as the ctx-16384 one (cuda0 14.0 vs 14.3 GiB); hot moon tg is
66.1 vs 66.2 tok/s, hit 68.9 vs 72.4%. Context trades nothing. The user's 52 tok/s sits inside
this regime (accept ~59-73%, conversations cold-to-warm); the engine-side lever for moon
remains the round rate itself - RAM bandwidth (the DDR5 verdict) and CPU-pool speed - not
slot counts.

## Basalt vs Strata on the same card and pack (blocked on RAM, found 05:31; dropped by the owner 07:49 - kept as the measured record, do not restage)

Strata was `0.2.21.1` then, installed with the same pack (`Qwen3.8-Flash-Next-UD-Q4_K_XL`, GGUF
shards). The saved run configs behind the profiles were stale (they point at control/0.1.63,
deleted by the update; the installed engine component was then 0.1.68), so an isolated copy was
made (`/tmp/strata_cfg_q4_4080.json`: paths 0.1.63 -> 0.1.68, GPU 0 pinned via
`CUDA_VISIBLE_DEVICES`, port 18080, log in /tmp) and a new profile `ada-night-compare` created
from it - the user's own profiles and configs untouched.
The engine came up (its PCIe probe 18.2 GB/s -> `pcie_frac 0.50`, the same adaptive rule Basalt
computes; KV streaming 32768 of 204800 cells in VRAM) and two seconds into mapping its 72 GiB
pinned complement **systemd-oomd killed the scope** (kernel: "Cannot map memory with base addr
... size of 0x11eedcf pages"; oomd's top candidate was the scope at 89.8 GiB, memory pressure
Avg10 89.6). That is the machine saying no: the serve already pins 73.5 GiB and a second ~72 GiB
engine plus its client does not fit - one engine under that pinning is fine, two are not. The
comparison needs the serve stopped (the user's call, it carries their traffic) or more RAM; it
cannot be had passively overnight. Everything for it is staged: the `standard-v1` suite (short
decode, 4k/16k prefill, concurrency ladder c1-c4 x r1-r3, warmup) is one quiet
`strata bench run --profile ada-night-compare --suite standard-v1` away. Drafters differ by
default (Strata runs `--spec 4 --spec-min-p 0.5`, Basalt the engine default 8) and the protocols
differ (community-1 is cold per fixture, standard-v1 is served state): the comparison will be
per-engine steady states, guarded by an ABBA repetition that guards drift, not protocol. The
320 W power limit gets stated with the row. Decision (07:49): the owner dropped the comparison
and the serve-stopped window; what the section keeps is a machine fact of the previous (retired)
box - its RAM held one engine under ~72 GiB pinning, two never (the current 128 GiB box is not
measured against this).

> **2026-12-24, restaging is not one command away:** the staged config `/tmp/strata_cfg_q4_4080.json`
> is gone and the surviving profile `~/.config/strata/profiles/ada-night-compare.json` still points
> at it as its `source_config`; the installed Strata is now `0.2.23` (engine component `0.1.70`), so
> a re-run means rebuilding that config against the current component, not invoking the old profile.

## The expert cache hit rate and the learned profile (measured: cold-start value only)

The user's serve (read-only log, `/home/ilfarpro/.cache/basalt/aefd5d98dc650ed4/engine.log`,
03:07): decode expert cache hit rate 51.6-60.8% per request window on the bundled static profile,
3304 slots (elastic: shrinks to 3284 when KV needs cells), 279M blobs served from RAM since start,
zero from file. The engine can learn its own ranking (`--expert-profile-save`: heat accumulates
through the session, written at stdin close/QUIT and on a timer; a present file replaces the
model's profile at the next serve start - `load/model.cpp`, `serve/tier_profile.cpp`).

Measured (03:49/03:58, clean paired warm arms, serve 0 and 1 CPU-s): conv 41.59/44.49 ms/window
(OFF) against 40.20/44.46 (ON), struct and prose within noise; per-request hit rates 61-67.5% in
both arms. That is the whole effect and it is small, and the reason is structural: the adaptive
tier already re-places the cache toward live traffic within minutes, so a learned file only
buys the first minutes after a start - on a 14-hour session both arms reach the same placement.
The serve's steady 52-61% is therefore the post-adaptation ceiling for its slot count, not a
deficit a profile can fix; raising it means more VRAM slots, which the card does not have
(the `--expert-cache` cap experiment, above, moved the hit rate zero). Verdict: worth switching
on for the serve (it is free, quality-neutral, and warms the first minutes after every restart),
worth no expectation of steady-state speed. The learned-profile artifact (`/tmp/lp/all.prof` from
conv+struct+prose) was lost with the previous box's `/tmp` and no longer exists.

## Knobs measured and rejected (2026-11-26)

- **Expert cache beyond the auto 3040 slots**: `--expert-cache 3179` is what actually fits on this
  card (auto sits at 96% of that). Paired arms: hit 63.3/62.9% vs 62.5/64.8%, windows 40.0/43.2 vs
  35.1/42.9 ms - inside each other's spread, and 4.6% more slots cannot move a 37% miss rate. Dead.
- **Pool workers**: auto 19 is right; 24 buys ~2% (noise-grade), 8 loses 19%, 28 (the thread count)
  collapses to 28.8 tok/s on SMT thrash. Do not ship a bigger default for hybrid CPUs on evidence
  this thin, and do not let users set the thread count as a "tune".
- **Spec depth**: `--spec` floors at 6, and the pack's drafter drafts 6.9 tokens on struct -
  depth 6 costs struct 12-23% (draft_len caps at 3.0) while conv gains nothing. Default 8 stands.
- **`qsa_qproj_half`**: closed above. **PCIe share**: `pcie_frac` is not a Blackwell constant, it is
  computed at start from the probed link (0.55 x min(1, GB/s / 20); this card: 17.3 -> 0.50) -
  already Ada-adaptive, nothing to retune.
- **`--prefill-cpu-share`**: 0.3 against the default auto (0.6), clean paired prefill arms
  (hot page cache, serve 0 CPU-s both): 3508.8/3779.2 against 3510.9/3781.8 tok/s at 16k/64k -
  identical. The flag does nothing measurable on this 20-core machine; default stands.
  The pair also calibrates the page cache: **hot-cache prefill is ~31% above the cold community
  row** (3510/3780 against 2675/2947) - the user's hand figure (3700 tok/s at 91k) is hot-cache
  territory, since a hand run repeats over a pack the RAM already holds. The community row stays
  the cold canonical; night chains see hot caches after their first load and must not be
  cross-compared to it.

## A second card as the expert tier across capability: sm_89 main + sm_120 peer (measured at ee6dc0d6)

The user's run, the manual-reference method (serve, a short "Привет" turn, the long Russian moon
prompt, rate over a long generation; 91k-prompt prefill): **decode 67 -> 93 tok/s (+38.8%), prefill
4068 -> 4054 - within noise**. That parity is the design, not lost ground: the peer takes decode's
expert rows and the prompt's routed-only chunks **up to 2559 tokens**, and the 91k prompt runs in
21248-token chunks, so the peer card sits the prefill out. The slot is electrically PCIe 4.0 x4
(~6.5-7 GB/s), which moves only the expert load at start and rows that cross.
The first peer serves OOMed on their first prompt: the elastic KV's back-in spends the free VRAM
above the reserve by design, but it read the raw asked reserve while the loader had raised it, and
what the first MMQ launch pays inside that room - lazy modules, cuBLAS's first GEMM, the pool's
stream-k tiles, ~162 MiB measured - was on nobody's ledger; the peer's price held nothing for its
own lazily loaded tier kernels (91 MiB there). Fixed: the strip stops at the reserve as charged,
the peer price holds the same 96 MiB back; verified on the native serve's default reserve.

## Native `sm_89` `hc_fused` + `mid_chain` with FN `out` projection (`split1` MT=2 ring + `tile`, 2026-12-09)

All 36 GDN layers of `Qwen3.8-FN-UD-Q4_K_XL`, `UD-Q5_K_XL`, and `UD-Q6_K_XL` carry `('Q8_0', 'Q8_0', 'Q8_0')`
for `attn_qkv`/`attn_gate`/`ssm_out`. On Ada (`sm_89`, 80 SMs on 4080 SUPER), `ssm_out` (`6144 -> 2560`, 160 tiles)
exceeds `sm_count()`, so `dense_tc` selects `DenseTcLayout::split1` (and `tile` for `IQ3_S`) — previously rejected by
`mid_chain_out_exact`, leaving `ssm_out` unfused. Added native `sm_89` `split1` (MT=2 2-tile-parallel 8-warp compute
+ 4-slot `cp.async.cg` chunk-ring streamed by warps 8..15, `XFrag` overlapped before `cbar()`, `qkv`-first split `-4`
overlapping `z` on 32 SMs with `rec` on 48 SMs) and `tile` support, re-landing `hc_fused` + `mid_chain`.

- **Parity:** `ctest -R 'hc_fused_parity|mid_chain'` 5/5 bitwise green on RTX 4080 SUPER (`CUDA_VISIBLE_DEVICES=0`, 38.6 s).
- **Microbench (4080 SUPER):** `hc_fused` hot T1/T4/T8 = 12.5/17.4/26.2 us vs 19.1/33.6/78.5 old (1.53–3.0x);
  `mid_chain` cold vs 3 kernels: Q6_K T3/T5/T8 = 90.7 / 88.5 / 89.8% (T5 hot 75.0%, 655 GB/s), Q8_0 T3/T5/T8 =
  96.3 / 95.7 / 97.3% (`nsys` actual `k_mid` kernel median 119.7 us for 64.6 MB = 540 GB/s, 87% of 625 GB/s DRAM ceiling).
- **End-to-end A/B (`basalt-bench -t conv,struct,prose -r 2 --seed 7 --gpu 0 -- --kv int8`, clocks 2730/11251 MHz, 320 W, serve stopped):**

| pack | arm | conv (tok/s) | struct (tok/s / ms/win) | prose (tok/s) | notes |
|---|---|---|---|---|---|
| `UD-Q4_K_XL` | OFF (`6430dfbb59`) | 70.67 ± 1.82 | 108.42 ± 0.56 / 71.28 ms | 72.00 ± 0.20 | 0 SSD spills, arena 69329 MiB, accept 71.0 / 97.8 / 64.2% |
| `UD-Q4_K_XL` | ON (`hc_fused` + `mid_chain` w/ `out`) | **72.30 ± 0.94 (+2.3%)** | **112.44 ± 1.63 (+3.7%) / 68.59 ms (−2.69 ms)** | **74.16 ± 0.35 (+3.0%)** | 0 SSD spills, arena 69329 MiB, accept 70.9 / 97.5 / 64.3%; prose T=1 17.51 → 16.63 ms |
| `UD-Q5_K_XL` | OFF (`6430dfbb59`) | 50.45 ± 0.22 | 78.10 ± 0.06 / 98.96 ms | 50.00 ± 1.56 | 1751 SSD spills, accept 71.9 / 97.9 / 64.0% |
| `UD-Q5_K_XL` | ON (`hc_fused` + `mid_chain` w/ `out`) | 51.12 ± 1.63 (+1.3%) | **80.70 ± 0.22 (+3.3%) / 96.34 ms (−2.62 ms)** | 53.21 ± 1.36 (+6.4%) | 1493 SSD spills, accept 68.8 / 98.2 / 66.8%; struct −0.51 ms vs prior `out=false` ON (96.85 ms) |


## Native `sm_89` W8A8 `cp.async.cg` ring (`i8_gemm.cu`, 2026-12-09)

Replaced the `BASALT_CUDA_CC < 90` refusal in `src/prefill/i8_gemm.cu` with a cooperative `cp.async.cg` + bank-conflict-free swizzled SMEM + software-pipelined `ldmatrix`/`mma.sync.aligned.m16n8k32.s8` kernel (all warps participate in staging and compute, single base pointer + bitmask, precomputed SMEM bases folding per-tile displacements into `LDSM`/`LDGSTS` immediates, token/row scales riding in `cp.async` group 0; 0 spills across all 4 configs: `Big 128×256×128 ST=2` 234 regs, `Mid 128×128×128 ST=3` 151 regs, `Small 64×128×64 ST=4 2 CTAs/SM` 96 regs, `Tiny 32×128×64 ST=3 3 CTAs/SM` 100 regs; `nvcc --time` ~4.7 s).

- **Parity & stress (RTX 4080 SUPER, 320 W, `CUDA_VISIBLE_DEVICES=0`):** Full `i8_gemm_epilogue_test` (all `#if BASALT_CUDA_CC < 90` skips removed) green: 0 diffs across all `Store`/`StoreBF16`/`Add` epilogues, all 7 16K shapes vs CPU `int32` reference, persistent 1–4 stages, `tiny`/`small`/`mid`/`split`/`stream-K`, misaligned strides/bases, and `--stress 100` concurrent 64 MiB H2D+D2D copy traffic (`ctest -R i8_gemm_epilogue_test` 10.0 s). `sm_120` compilation verified unbroken.
- **Microbench vs cuBLASLt INT8 (`CUBLAS_COMPUTE_32I`) on RTX 4080 SUPER (320 W, 736 GB/s GDDR6X theoretical, ~418–458 TOP/s INT8 dense):**

| shape | cuBLASLt INT8 | `i8_gemm` `sm_89` | achieved vs HW / cuBLASLt |
|---|---|---|---|
| `GDN in-proj qkv+z` (`16739×12288×2048`, BF16) | 2421.1 µs (348.0 TOP/s) | **2374.9 µs (354.8 TOP/s)** (warm 2488.5 µs) | 97–102% of cuBLASLt |
| `QSA q/k/v` (`16739×9216×2048`, BF16) | 1825.4 µs (346.2 TOP/s) | **1881.5–1914.7 µs (330–336 TOP/s)** | 95–97% of cuBLASLt |
| `GDN ssm_out` (`16739×2048×4096`, BF16) | 776.7 µs (361.6 TOP/s) | **843.8–865.7 µs (324–333 TOP/s)** | 90–92% of cuBLASLt (6.4% 13.1→14 wave quant) |
| K-sweep `16739×12288` (`s` per 128-K stage) | 399.3 TOP/s (`K=4096`) | **1.751 µs FP32 (383.3 TOP/s) / 1.820 µs BF16 (368.7 TOP/s)** | 92–96% of cuBLASLt |
| 16K read total (7 shapes, 170 launches) | — | **142.28 ms** (warm 144.40 ms) | down from 166.6 ms v1 |
| `Tiny T=24 N=2048 K=4096` (no ws / ws) | 15.1 µs (26.7 TOP/s) | **13.0 µs (669 GB/s) / 7.2 µs (ws, L2)** | 116% / 210% of cuBLASLt |
| `Small T=100 N=2048 K=4096` (ws) | 15.2 µs (110.7 TOP/s) | **14.1 µs (118.7 TOP/s, 681 GB/s)** | 108% of cuBLASLt |
| `Mid T=256 N=2048 K=4096` (no ws / ws) | 17.6 µs (243.9 TOP/s) | **30.3 µs / 24.7 µs (173.9 TOP/s)** | 71% of cuBLASLt |
| `Head T=16/32/64 N=152064 K=4096` (623 MB DRAM) | 950.7 µs @ T=32 (655 GB/s) | **920.4 / 941.5 / 987.4 µs (687 / 682 / 671 GB/s)** | **91–93% of 736 GB/s GDDR6X peak (beats cuBLASLt)** |


## Native `sm_89` wide verify windows (`dense_tc_wide.cu` + `dense_sk.cu`, 2026-12-09)

1. **`dense_sk.cu` Ada 80-SM routing (`I8ROW`, `n_in = 2048/4096`, single + pair):** Kept `rows >= 2048` on `dense_sk_mma_kernel` past `T = 8` (`32×32` up to `T=64`, `64×64` at `T=65..128`, `128×64` past `T=128`), fixing the `out I8ROW` (`4096×2048`) regression where `T=16/32` fell back to scalar `dp4a` and `T=128/224` re-read weights in narrow `BN=32` tiles.
2. **`dense_tc_wide.cu` (all 8 GGUF quant types + `I8ROW` + `dense_tc_pair`, `T > 8`):** Dedicated TU (`nvcc --time` ~9.2 s, 0 stack growth, `sm_120` compile verified) staging both 512-value weight chunks and padded (`592 B`/col, 0 bank conflicts, hardware zero-filled tail columns) `q8_1` activation chunks through a double-buffered `cp.async.cg` ring. Each weight block is unpacked once and reused across `NCG` column groups, replaying all 4 exact reduction trees (`tile`, `one`, `split1`, `split2`). Dispatch tuned for Ada (`MT=1, BN=16/32` for `n_out <= 1024`; `MT=2, BN=16/32` at `T <= 32`; `MT=4/3, BN=32` at `T <= 64` for 16/12 warps/SM; `MT=2, BN=48` at `T > 64` for weight-heavy `Q8_0`/`Q6_K`/`I8ROW`, `MT=4, BN=32` for compute/unpack-heavy `Q4_K`/`Q5_K`/`Q3_K`/`Q2_0`/`IQ4_XS`/`IQ3_S`).

- **Parity (RTX 4080 SUPER, 320 W, `CUDA_VISIBLE_DEVICES=0`):** `ctest -R '^(dense_tc_parity|mid_chain|qsa_mid_parity|hc_fused_parity)'` **7/7 passed** (46.1 s); `dense_tc_parity` 0 diffs across all 49 shapes (`T=1..40`), all 15 pairs (`T=1..40`), `swiglu_down`, and `T=41..256` bitwise identity on `I8ROW` + GGUF single/pair shapes (`qkv/out/kv Q8_0`, `qkv Q6_K`, `qkv Q4_K`, `z IQ3_S`, `qkv+z Q8_0`, `qkv Q6_K + z IQ3_S`).
- **Microbench (`dense_tc_parity --bench-only`, L2-cold graph replays, RTX 4080 SUPER, 320 W):**

| shape | T | `native_mmvq` (µs) | old 8-col `dtc` (µs) | **new `dtc` (µs / GB/s)** | speedup vs old / vs `native` |
|---|---|---|---|---|---|
| `qkv Q8_0` (`2560×10240`, 27.9 MB) | 16 / 32 / 64 / 128 / 224 | 53.4 / 116.9 / 214.5 / 409.1 / 704.7 | 65.2 / 107.3 / 191.3 / 360.2 / 616.0 | **42.8 (651) / 47.0 (593) / 76.8 (363) / 131.1 (213) / 210.3 (132)** | **1.5–2.9× / 1.3–3.4×** |
| `out Q8_0` (`6144×2560`, 16.7 MB) | 16 / 32 / 64 / 128 / 224 | 36.9 / 67.9 / 121.1 / 227.2 / 384.4 | 41.4 / 71.3 / 131.0 / 250.8 / 430.2 | **26.3 (637) / 28.2 (593) / 48.5 (345) / 73.5 (227) / 118.3 (141)** | **1.6–3.6× / 1.4–3.3×** |
| `q Q8_0` (`2560×12288`, 33.4 MB) | 16 / 32 / 64 / 128 / 224 | 64.0 / 141.7 / 256.9 / 491.7 / 848.7 | 78.6 / 130.7 / 234.2 / 442.0 / 753.3 | **50.1 (668) / 54.6 (612) / 91.1 (367) / 153.6 (218) / 251.0 (133)** | **1.6–3.0× / 1.3–3.4×** |
| `qkv Q6_K` (`2560×10240`, 21.5 MB) | 16 / 32 / 64 / 128 / 224 | 64.0 / 116.5 / 222.0 / 444.5 / 775.5 | 56.2 / 97.4 / 180.8 / 354.8 / 616.9 | **34.5 (624) / 43.0 (501) / 73.8 (291) / 137.9 (156) / 220.6 (97)** | **1.6–2.8× / 1.9–3.5×** |
| `out Q6_K` (`6144×2560`, 12.9 MB) | 16 / 32 / 64 / 128 / 224 | 37.4 / 67.6 / 125.1 / 246.0 / 422.1 | 35.9 / 65.7 / 128.5 / 244.3 / 424.1 | **20.8 (620) / 23.4 (552) / 34.6 (373) / 71.5 (180) / 119.0 (108)** | **1.7–3.7× / 1.8–3.6×** |
| `qkv Q4_K` (`2560×10240`, 14.7 MB) | 16 / 32 / 64 / 128 / 224 | 49.3 / 119.8 / 228.6 / 443.7 / 772.5 | 43.9 / 81.7 / 154.8 / 303.2 / 525.4 | **26.0 (567) / 44.4 (332) / 73.2 (202) / 138.8 (106) / 234.4 (63)** | **1.7–2.2× / 1.9–3.3×** |
| `z IQ3_S` (`2560×6144`, 6.8 MB) | 16 / 32 / 64 / 128 / 224 | 51.0 / 104.1 / 211.9 / 446.3 / 782.9 | 30.5 / 55.7 / 105.1 / 204.3 / 353.0 | **17.1 (395) / 29.9 (226) / 51.7 (131) / 85.9 (79) / 141.4 (48)** | **1.8–2.5× / 3.0–5.5×** |
| `out I8ROW` (`4096×2048`, 8.4 MB) | 16 / 32 / 64 / 128 / 224 | 17.8 / 19.0 / 22.0 / 27.4 / 40.1 | 25.9 / 41.8 / 18.6 / 35.9 / 51.6 (prev) | **15.8 (532) / 15.8 (532) / 18.7 (449) / 28.0 (300) / 39.9 (210)** | **1.0–2.6× vs prev / 1.0–1.2× vs `native`** |
| `q I8ROW` (`2048×8192`, 16.8 MB) | 16 / 32 / 64 / 128 / 224 | 38.3 / 29.2 / 30.6 / 46.4 / 86.8 | 46.8 / 85.4 / 163.0 / 320.3 / 554.3 | **26.4 (637) / 26.5 (634) / 26.9 (625) / 44.0 (382) / 78.3 (215)** | **1.8–7.1× vs 8-col / 1.05–1.45× vs `native`** |

### End-to-end ABBA on `Qwen3.8-FN-UD-Q4_K_XL.basalt` (2026-12-09, RTX 4080 SUPER 320 W, RAM 79.7 GB/s)

Baseline **A** = `08869f32d` (before `i8_gemm` + `dense_tc_wide`), Candidate **B** = `d03e06987`. Hardware pre-check (`basalt-bench --hardware`): Intel Core i7-14700KF (20 cores), **RAM read 79.7 GB/s** (vs 56.8 GB/s on the 2026-11-26 DDR5-4000 rows), RTX 4080 SUPER PCIe 4.0 x16 H2D 20.5 GB/s.

- **Single-slot `basalt-bench` (`-p 16384 -t conv,struct,prose --seed 7 --gpu 0 -- --kv int8 --expert-cache 2900`; 3130 VRAM slots / 0 SSD spill; cold process per arm):**
  - `pp16384`: A `4277.0 / 4265.0` (mean `4271.0 tok/s`, `3904.5 ms`) vs B `4275.9 / 4271.5` (mean `4273.7 tok/s`, `3902.0 ms`, **+0.06%**). Note: `UD-Q4_K_XL` (and all other Qwen3.8 packs currently on this box) has no `dense_i8` section, so `i8_gemm` is not called.
  - `tg conv / struct / prose`: A `73.22 / 115.11 / 74.90` vs B `72.98 / 114.48 / 75.13 tok/s` (`ms/w`: `28.69 / 67.68 / 29.51` → `28.78 / 68.05 / 29.42`, −0.34% / −0.55% / +0.30%; 100% bitwise identical tokens/drafts across all 4 arms). Single-slot `spec=8` stays `T <= 8`, so `dense_tc_wide` is not called.
- **8-slot continuous batching ABBA (`--serve --max-running 8 --prompt-cache 0 --kv int8 --gpu 0 --max-context 4096 --expert-cache 1800`; 2299 VRAM slots / 91% RAM / 0 SSD spill; batch windows up to `T = 25`; 2048 generated tokens per workload):**
  - **8-slot mixed (`conv/struct/prose`):** A1 `71.81` / B1 `72.79` / B2 `72.88` / A2 `72.00` → mean `71.91 → 72.83 tok/s` (**+1.29%**, `28.48 → 28.12 s`; `A1==B1==B2` bitwise identical, `A2` had 1 host-RAM/swap divergence).
  - **8-slot `struct`:** A1 `92.75` / B1 `94.61` / B2 `94.47` / A2 `91.59` → mean `92.17 → 94.54 tok/s` (**+2.57%**, `22.22 → 21.66 s`; `A1==B1==B2==A2` 100% bitwise identical). Captured batch CUDA graphs also shrank by ~2 MiB (`16 → 14 MiB` at 16 rows, `14 → 12 MiB` at 24–25 rows).

## `Q4_K` `dec_moe_glue` + bit-exact CPU AVX-VNNI + huge-page diagnostics (`q4k-glue-kq-vnni`, 2026-12-09)

Branch `q4k-glue-kq-vnni` (`63fa8882e`, 4 commits over `main` `215e62d28`):

1. **`Q4_K` (`type 12`) in `dec_moe_glue` (`d43467283`):** Wired `dm_glue_gu1_kernel<12>` into `src/models/qwen4exp/kernels/dec_moe_host.cuh`, eliminating the `fallback: glue off for the layer's experts (types 12 / 7)` and `(12 / 8)` warnings on `Qwen3.8-FN-UD-Q4_K_XL` and freeing **34 MiB** of captured CUDA-graph VRAM (`76 → 110 MiB` free).
2. **Bit-exact AVX-VNNI CPU expert rows (`be47f5e54`):** Added `src/kernels/cpu/kq_avx2_rows.inc` + `kq_avx2_vnni.cpp` (`-mavx2 -mfma -mf16c -mavxvnni`), using `vpdpwssd` for `Q2_K..Q6_K` and `vpdpbusd` for `Q5_0`/`Q5_1`/`Q8_0`, and routing `nt == 1` to `kq256_rows` on AVX2+AVX-VNNI CPUs (`i7-14700KF`).
3. **Huge-page diagnostics (`73eed350e`, `63fa8882e`):** Added `basalt::log::warn` when CMA / Linux 7.0 Kexec HandOver (`KHO`, `CmaTotal=0` with `MIGRATE_CMA` pageblocks in `/proc/zoneinfo`) forces `MADV_NOHUGEPAGE`, and when `transparent_hugepage` policy (`enabled=never` or stalling `defrag=madvise`/`always`/`defer+madvise`) clips 2 MiB huge pages on RAM experts.

- **Parity (RTX 4080 SUPER 320 W, `CUDA_VISIBLE_DEVICES=0`, i7-14700KF):**
  - `file_expert_source_test`, `platform_memory_test`, `hc_fused_parity` (`0` diffs), `kq_cpu_rows_test` (`0 failures`, 100% bitwise exact vs `ggml-cpu` for `_base` and `_vnni` across all 8 formats), `dec_moe_parity --kq` (`all bitwise equal`, T=1/3/8), `native_grouped_parity --glue` (`0 failures`, bitwise equal incl. `12/7` & `12/8`).
  - Direct `basalt --spec 8 --prefill 256 --max-new 8 --gpu 0 --kv int8` (`--expert-cache 0` and `2900`): **100% bitwise identical tokens** between `base` and `cand`; CPU `pool multi` **`70.3 → 72.8 GB/s`** (`ec=0`, `pool 18.371 → 17.896 ms/round`, decode `35.86 → 36.47 tok/s`) and **`70.5 → 72.3 GB/s`** (`ec=2900`, `34.25 → 34.81 tok/s`).
- **Microbenches:**
  - `kq_cpu_rows_test --bench` (`1024×5120`, 1 thread, median of 5, `_vnni` vs `_base` / vs `ggml`):
    - `q4_K`: `nt=1/2/3/4/6/8` **`1.05× / 1.12× / 1.21× / 1.31× / 1.29× / 1.21×`** vs `_base` (`278.4 → 212.3 µs` at `nt=4`, `1.86×` vs `ggml`)
    - `q5_K`: up to **`1.28×`** (`nt=4`, `2.25×` vs `ggml`); `q6_K`: up to **`1.19×`** (`nt=6`, `2.20×` vs `ggml`); `q2_K`: up to **`1.25×`**; `q3_K`: up to **`1.17×`**
    - `q8_0`: **`1.00–1.12×`** (`1.56×` vs `ggml` at `nt=8`); `q5_0`: **`1.05–1.09×`** (`2.13×` vs `ggml`); `q5_1`: **`1.00–1.01×`** (fp32 `scale/min` bound; `1.79×` vs `ggml`)
  - `dec_moe_parity --kq --bench`: Layer 0 (`Q4_K/Q5_1`) `T=1/3/8` `27.22→27.20` (landed `25.69`) / `49.34→46.03` (`1268 GB/s`) / `154.87→147.97 µs` (`747 GB/s`); Layer 1 (`Q4_K/Q8_0`) `T=1/3` `36.40→35.06` (`818 GB/s`) / `107.00→101.60 µs` (`776 GB/s`). `native_grouped_parity --glue` (`ff=640`): `12/7` `75.57 µs` (`610 GB/s`), `12/8` `89.53 µs` (`600 GB/s`).

### End-to-end ABBA on `Qwen3.8-FN-UD-Q4_K_XL.basalt` (2026-12-09, single RTX 4080 SUPER 320 W, no peer GPU)

Baseline **A** = `215e62d28` (`main`), Candidate **B** = `63fa8882e` (`q4k-glue-kq-vnni`). Harness: `basalt-bench -p 16384 -t conv,struct,prose -r 1 --seed 7 --gpu 0 -- --kv int8`, two full ABBA cycles (**4×A vs 4×B**, serve stopped, `stages cuda0, ram`, `peer GPU 0.0 GiB`, `0 SSD spill`).

**Host huge-page state during this baseline (for upcoming huge-pages A/B comparison):** Linux `7.0.0-44-generic` with `KHO` active (`7.27 GiB` `MIGRATE_CMA` in `/proc/zoneinfo`, `CmaTotal=0`), `transparent_hugepage/enabled=[madvise]`, `defrag=[madvise]`. With the serve stopped and ample free RAM, `pin_reaches_cma` stayed `false`, so RAM experts (`70.25 GiB`, page-locked) received **2 MiB huge pages for ~55.9–56.0 GiB of 70.26 GiB (~80%)**, with the remaining ~14.3 GiB clipped to 4 KB pages by `defrag=madvise` (live warning fired accurately).

| run | `conv` (tok/s / ms/w) | `struct` (tok/s / ms/w) | `prose` (tok/s / ms/w) | `pp16384` (tok/s / ms) |
|---|---|---|---|---|
| ABBA #1 `A1` / `A2` | 72.7 (29.21) / 72.9 (29.12) | 114.1 (68.60) / 114.4 (68.42) | 74.5 (29.92) / 75.1 (29.68) | 4180.3 (3989) / 4184.1 (3986) |
| ABBA #1 `B1` / `B2` | 75.7 (33.80) / 76.2 (33.57) | 117.1 (66.60) / 117.0 (66.67) | 76.5 (28.64) / 76.7 (28.55) | 4190.1 (3980) / 4204.6 (3966) |
| ABBA #2 `A1` / `A2` | 73.1 (29.04) / 72.7 (29.21) | 114.4 (68.38) / 114.3 (68.43) | 75.1 (29.68) / 75.0 (29.73) | 4176.0 (3993) / 4172.0 (3997) |
| ABBA #2 `B1` / `B2` | 76.1 (33.60) / 75.7 (33.77) | 117.5 (66.38) / 117.5 (66.37) | 76.4 (28.66) / 76.8 (28.50) | 4192.9 (3977) / 4180.9 (3989) |
| **Mean A (4 runs)** | **72.85** (`29.15 ms/w`) | **114.30** (`68.46 ms/w`) | **74.93** (`29.75 ms/w`) | **4178.1** (`3991 ms`) |
| **Mean B (4 runs)** | **75.93** (`33.69 ms/w`)\* | **117.28** (`66.51 ms/w`) | **76.60** (`28.59 ms/w`) | **4192.1** (`3978 ms`) |
| **Delta B vs A** | **+4.2% tok/s**\* | **+2.6% tok/s / −2.85% ms/w** | **+2.2% tok/s / −3.9% ms/w** | **+0.34%** (flat) |

\* **Slot-count / trajectory note:** Freeing 34 MiB on captured CUDA graphs (`76 → 110 MiB` free) allowed elastic KV to retain **+11 VRAM expert slots** (`3130 → 2893` in B vs `3130 → 2882` in A). Both new kernels are 100% bitwise identical to baseline, and runs are deterministic within each arm (`A1==A2`, `B1==B2`), but moving 11 experts from CPU to GPU shifts float accumulation order at `~1e-4` and changes open-ended sampling trajectories (`conv` `dl 1.57 → 2.19`, `794 → 1018` tok; `prose` `1072 → 1189` tok). `struct` kept the exact same `7230` tokens (`dl 6.93 vs 6.91`), giving a clean **+2.6% tok/s (−2.85% ms/w)** measure of the pure kernel win.

### Huge-pages follow-up (`kho=off` + `defrag=defer`, 2026-12-09, same binary `63fa8882e1`, single RTX 4080 SUPER)

After rebooting the main bench box with `kho=off` (`CmaTotal=0`, `CmaFree=0`, `/proc/zoneinfo` `cma=0` in every zone) and `transparent_hugepage/defrag=[defer]` (`enabled=[madvise]`, `RAM read 79.7 GB/s` unchanged):

- **Verified 100.0% 2 MiB huge pages:** All CMA/KHO and THP warnings disappeared. Live `/proc/meminfo` sampling during `ec=0` (`63.29 GiB` RAM experts) measured **`AnonHugePages = 66,367,488 kB` (`63.293 GiB` = 100.0%)**.
- **Load & registration:** `FileExpertSource` allocated and pinned `70.27 GiB` in **14 s** (`registration 0.7 s`, `engine ready 16 s`, down from `15 s` / `17 s`).
- **End-to-end (`basalt-bench -p 16384 -t conv,struct,prose -r 1 --seed 7 --gpu 0 -- --kv int8 --expert-cache 2600`, 2 runs `H1`/`H2`, identical token counts & accept rates between H1/H2):**

| run / condition | `conv` (tok/s / ms/w) | `struct` (tok/s / ms/w) | `prose` (tok/s / ms/w) | `pp16384` (tok/s / ms) |
|---|---|---|---|---|
| Before (`KHO` on, `defrag=madvise`, ~80% HP, mean of 4 B runs) | 75.93 (`33.69 ms/w`, `dl 2.19`) | 117.28 (`66.51 ms/w`, `acc 98.2%`) | 76.60 (`28.59 ms/w`) | 4192.1 (`3978 ms`) |
| After `H1` (`kho=off`, `defrag=defer`, 100% HP) | 72.5 (`30.43 ms/w`, `dl 1.75`) | 115.5 (`67.39 ms/w`, `acc 97.6%`) | 76.9 (`28.42 ms/w`) | **4345.0 (`3838 ms`)** |
| After `H2` (`kho=off`, `defrag=defer`, 100% HP) | 72.6 (`30.39 ms/w`, `dl 1.75`) | 116.1 (`67.03 ms/w`, `acc 97.6%`) | 77.0 (`28.40 ms/w`) | **4336.4 (`3846 ms`)** |
| **Mean H (100% HP) vs Mean B (~80% HP)** | `72.55` (`30.41 ms/w`)\* | `115.80` (`67.21 ms/w`)\* | **`76.95` (`28.41 ms/w`, −0.6%)** | **`4340.7` (`3842 ms`, +3.55% / −136 ms)** |

\* **Interpretation & flagged oddities:**
- **`pp16384` gained +148.6 tok/s (+3.55%, −136 ms)** to **4341 tok/s** (highest recorded on this box): 16K prefill sweeps the full 70 GiB expert arena across both the CPU pool and PCIe DMA, so eliminating the remaining ~14.3 GiB of 4 KB pages cuts TLB misses and DMA scatter-gather overhead directly.
- **Why decode moved slightly / shifted trajectories (`conv` `1018 → 988` tok, `struct` `acc 98.2% → 97.6%`, `66.51 → 67.21 ms/w`):** First, the before-reboot B runs (serve stopped, ample free RAM) *already* had ~80% of RAM experts (`55.9 / 70.26 GiB`) in 2 MiB huge pages, so this comparison is **80% → 100% huge pages** (not the 0% `MADV_NOHUGEPAGE` fallback that `KHO` triggered under a live serve). Second, post-reboot initial VRAM free shifted by ~20 MiB (`FileExpertSource 70.25 → 70.27 GiB`, initial `3146` slots), altering adaptive-swap trajectory (`struct` `acc 98.2% → 97.6%`, `conv` `dl 2.19 → 1.75`). `prose` still improved `28.59 → 28.41 ms/w` (`76.6 → 77.0 tok/s`).

## Headless VRAM maximization + peer OOM fix (`vram-maximize`, `b8cc333c3`, 2026-12-09)

Branch `vram-maximize` (`b8cc333c3` over `main` `c6491d0ea`) reclaims wasted VRAM headroom on both primary and peer GPUs without sacrificing stability:

1. **NVML headless auto-reserve (`gpu_mem_info.hpp`, `state.hpp`, `helpers.hpp`, `qfn_run.cpp`):** Added `device_is_headless(int dev)` (`!gpu_memory_pages()`, discrete GPU, `displayActive == 0`, `displayMode == 0`, `graphicsRunningProcesses == 0`; conservatively `false` on error). On headless non-paged Linux GPUs, unset `--vram-reserve-mib` defaults to `vram_floor_mib()` (`64 MiB`, down from `700 MiB`) and unset `--peer-reserve-mib` defaults to `peer_floor_mib()` (`64 MiB`, down from `600 MiB`); desktop and paged Windows/WSL2 GPUs keep the original `700 / 600 MiB` defaults. (Note: NVML hardware/GSP firmware reserves `380 MiB` on the 4080 SUPER and `401 MiB` on the 5060 Ti as unallocatable, so `nvidia-smi` `used` tops out around `15934 / 16376 MiB` and `15842 / 16311 MiB`.)
2. **Removed dead duplicate graph & idle elastic overhead (`verify.cpp`, `cache_size.cpp`, `sessions.cpp`, `kv.cpp`, `qfn_engine.hpp`, `qfn_solo.cpp`, `batch.cpp`):**
   - Eliminated the dead ~74 MiB duplicate solo CUDA graph set in pooled serve mode (`ver.warm_graphs()` skipped when `bslot_ss` is non-empty; slot 0's `warm_solo_graphs()` already captures the live set).
   - Unmapped slot 0's initial 4096-cell KV (~70 MiB) to 0 cells before `cache_size()` in pooled elastic mode (matching slots `1..N-1`).
   - Moved `sampler_wide_bytes` (~45 MiB, only needed for `top_k == 0 || top_k > 64`) out of upfront `first_b` into on-demand `ensure_wide_sampler()` via `graph_room()`.
   - Fixed stale `elastic_floor_mib()` (removed obsolete `+96 MiB` / `+24 MiB` raises) and `pool_headroom()` (`0` on 1-slot configs, saving `112 MiB`; unspent delta only on `o.batch >= 2`).
3. **Fixed peer VRAM ledger & `Q5`/`Q6` GPU 1 OOM (`verify.hpp`, `expert_resources.cpp`, `resident_plan.cpp`, `cache_size.cpp`, `cache_fill.cpp`):**
   - Under `--peer-excl` (default on 2-GPU peer), `open_peer()` ran before `resident_load()`, so `src->pin_pending()` was `0` and host pin-mapping cost (`2.00 MiB/GiB`, measured directly on both GPUs) plus `Verifier::dm_peer_bytes()` (~64 MiB, mostly `warm_router` 48 MiB) and peer prompt runtime (`24 MiB`) were uncharged on GPU 1. On `Q5_K_XL` and `Q6_K_XL` 2-GPU, GPU 1 dropped to `2–9 MiB` free and crashed with `mmq: out of memory (device 1, 2 MiB free)` on the first prompt (`Q6_K_XL` also spilled 108 experts / 0.4 GiB to SSD). Now all three terms are priced accurately against `peer_floor_mib()` (`64 MiB`): **0 OOMs, 0 SSD spills**, and GPU 1 settles at `69–85 MiB` free even under a 2525-token peer prompt + `top_k=0` wide sampler.

- **Verification (RTX 4080 SUPER 320 W + RTX 5060 Ti 180 W, driver `620.73.04`, CUDA `13.5`):**
  - `tools/check_stderr_logging.sh`: ok.
  - Full `-L gpu` suite (`CUDA_VISIBLE_DEVICES=0`): **165/165 green** (149 passed, 16 designed skips; 1 transient `dec_commit_finisher` failure passed on immediate rerun in 24.1 s).
  - Peer / 2-GPU suite (`peer|expert_tier|window_gemm_two_gpu`): **6/6 green** (5 passed, `window_gemm_two_gpu` skipped by design on mixed CC).
  - Greedy 128-token decode (`Q4_K_XL`, `ctx 8192`, `kv int8`, `--expert-cache 2000`): **100% bitwise identical** tokens vs `main` (`c6491d0ea`).
  - Live serve VRAM stress (all 0 errors/OOMs, tested with short + ~2300–6662 tok prompts + `top_k=0` wide sampler):
    - `Q4_K_XL 1GPU` (untouched config → auto `64 MiB`): GPU 0 `813 → 63 MiB` free, `2780 → 3056` slots (**+276 slots / +810 MiB**).
    - `Q4_K_XL 2GPU-1SLOT` (`64/64`): GPU 0 `65 MiB` free (`3059 → 3050` slots), GPU 1 `85 MiB` free (`5101` slots).
    - `Q4_K_XL 2GPU-2SLOT` (`64/64`, 2 concurrent requests + `top_k=0`): GPU 0 `83 MiB` free (`3049 → 2921` under 2 active slots + 7 batch graphs + wide sampler), GPU 1 `85 MiB` free (`5100` slots).
    - `Q5_K_XL 2GPU-1SLOT` (`64/64`, previously OOM-crashed on GPU 1): GPU 0 `65 MiB` free (`2383 → 2376` slots, **+87 slots**), GPU 1 `89 MiB` free (`3988` slots).
    - `Q6_K_XL 2GPU-1SLOT` (auto `64/64`, previously OOM-crashed on GPU 1 + 108 SSD spills): GPU 0 `63 MiB` free (`2137 → 2130` slots, **+137 slots**), GPU 1 `69 MiB` free after 2525-tok peak peer chunk (`3591` experts, `14.88 GiB`), **0 SSD spills**.

### End-to-end ABBA on `Qwen3.8-FN-UD-Q4_K_XL.basalt` (2026-12-09, `c6491d0ea9` vs `b8cc333c3d`)

Harness: `basalt-bench -p 16384 -t conv,struct,prose -r 2 --seed 7 -- --kv int8 --max-context 204800` (4 arms `A1, B1, B2, A2`, 2 repetitions per arm = **4×A vs 4×B**, serve stopped, 100% 2 MiB huge pages, `0 SSD spill`, RTX 4080 SUPER `320 W` + RTX 5060 Ti `180 W`, driver `620.73.04`, CUDA `13.5`).

#### 1-GPU (RTX 4080 SUPER 320 W, `--gpu 0`)

- **Placement:** A = `2803` initial (`2701–2702` post-pp) slots (`8353 MiB` / `8.2 GiB`, `11%`, `790–792 MiB` free) → B = `3063` initial (`2976` post-pp) slots (`9128 MiB` / `8.9 GiB`, `12%`, **`86 MiB` free**; **+260 init / +275 post-pp slots, +775 MiB VRAM**).

| fixture | A mean (`A1 r1, r2; A2 r1, r2`) | B mean (`B1 r1, r2; B2 r1, r2`) | delta B vs A | notes |
|---|---|---|---|---|
| `tg conv` | **75.40 tok/s** (`77.33, 74.87; 72.45, 76.94`) · `30.84 ms/w` · `32.49 p/s` | **79.82 tok/s** (`80.31, 79.60; 80.83, 78.57`) · `31.95 ms/w`\* · `31.34 p/s`\* | **+5.87% tok/s** (`+3.59% ms/w`\*) | \*`mean_t` shifted `2.850 → 3.141` (`dl 1.850 → 2.141`) from +260 GPU experts; per-`T` `verify_ms_by_t` is **−4.3% to −11.2% faster** for every `T ≥ 3` (`T=3/4/5/6/7/8`: `−4.3 / −6.2 / −5.7 / −11.2 / −9.0 / −9.9%`) |
| `tg struct` | **115.08 tok/s** (`115.67, 115.22; 114.18, 115.25`) · `67.28 ms/w` · `14.86 p/s` | **120.38 tok/s** (`120.10, 120.65; 119.77, 121.00`) · **`64.41 ms/w`** · **`15.53 p/s`** | **+4.60% tok/s · −4.27% ms/w · +4.46% p/s** | `7230` tokens identical all 8 runs (`mean_t 7.901 vs 7.905`, `acc 97.76 → 97.84%`, `T=8`: `65.01 → 61.76 ms`, −5.00%) |
| `tg prose` | **75.12 tok/s** (`74.86, 74.09; 76.55, 74.97`) · `28.75 ms/w` · `34.80 p/s` | **80.15 tok/s** (`79.97, 80.31; 80.02, 80.30`) · **`27.54 ms/w`** · **`36.32 p/s`** | **+6.70% tok/s · −4.20% ms/w · +4.36% p/s** | `mean_t` matched (`2.840 vs 2.833`); `T=1..6` all −3.3% to −12.0%, plus `acc 63.14 → 66.26%` |
| `pp16384` | **4816.7 tok/s** (`4698.8, 4893.2; 4767.3, 4907.6`) · `3463.2 ms` | **4898.7 tok/s** (`4830.8, 4954.2; 4840.6, 4969.0`) · **`3404.8 ms`** | **+1.70% tok/s · −1.69% ms (−58.5 ms)** | wall `4740.0 → 4813.6 tok/s` |

#### 2-GPU Peer (RTX 4080 SUPER 320 W + RTX 5060 Ti 180 W, `--gpu 0,1 --gpu-mode peer`)

- **Placement:** A = `7767` initial GPU slots (`2803` primary `8.2 GiB` + `4964` peer `14.5 GiB` = `22.7 GiB` / `31%`, GPU 0 `788 MiB` free) → B = `8170` initial GPU slots (`3063` primary `8.9 GiB` + `5107` peer `14.9 GiB` = `23.8 GiB` / `33%`, GPU 0 **`84 MiB` free**; **+403 init / +418 post-pp GPU slots: +260/+275 primary, +143 peer, +1.2 GiB total**).

| fixture | A mean (`A1 r1, r2; A2 r1, r2`) | B mean (`B1 r1, r2; B2 r1, r2`) | delta B vs A | notes |
|---|---|---|---|---|
| `tg conv` | **112.29 tok/s** (`114.70, 112.94; 113.38, 108.14`) · `21.56 ms/w` · `46.61 p/s` | **113.72 tok/s** (`114.40, 111.44; 114.38, 114.66`) · **`19.96 ms/w`** · **`50.14 p/s`** | **+1.27% tok/s · −7.40% ms/w · +7.58% p/s** | `mean_t` shifted down `3.068 → 2.899` (`acc 69.09 → 67.37%`), masking part of the raw per-`T` speedup (`T=1/2/3/4/6/8`: `−6.3 / −5.8 / −6.0 / −7.5 / −9.8 / −16.8%`) |
| `tg struct` | **229.20 tok/s** (`228.35, 228.47; 230.04, 229.94`) · `33.79 ms/w` · `29.59 p/s` | **238.43 tok/s** (`235.71, 239.37; 237.85, 240.78`) · **`32.59 ms/w`** · **`30.69 p/s`** | **+4.02% tok/s · −3.55% ms/w · +3.69% p/s** | `7230` tokens identical all 8 runs (`mean_t 7.926 vs 7.932`, `acc 97.46 → 97.72%`, `T=8`: `30.01 → 29.07 ms`, −3.15%; all 4 B runs cleanly above all 4 A runs) |
| `tg prose` | **109.47 tok/s** (`109.10, 109.88; 107.80, 111.12`) · `19.70 ms/w` · `50.77 p/s` | **115.20 tok/s** (`111.16, 120.89; 113.56, 115.17`) · **`19.31 ms/w`** · **`51.81 p/s`** | **+5.23% tok/s · −1.99% ms/w · +2.06% p/s** | `T=2..7` all −2.1% to −3.9%, plus `acc 62.42 → 64.41%` |
| `pp16384` | **4457.9 tok/s** (`4423.3, 4513.1; 4396.5, 4498.5`) · `3741.2 ms` | **4525.6 tok/s** (`4472.0, 4562.5; 4482.8, 4585.1`) · **`3685.2 ms`** | **+1.52% tok/s · −1.50% ms (−56.0 ms)** | wall `4422.7 → 4488.8 tok/s`; 2-GPU `pp16384` sits ~7% below 1-GPU due to PCIe 4.0 x4 peer overhead on routed chunks |

## Universal per-layer multi-GPU expert tier balancing (`feat/peer-tier-balance`, 2026-12-10)

Branch `feat/peer-tier-balance` over `main` (`228d48f07`, engine `b8cc333c3`) eliminates early flat-layer GPU 0 starvation and enables class-safe cross-layer runtime adaptation under `--peer-exclusive` without hardcoded GPU models, counts, or layer indices:

1. **Hardware-agnostic initial placement (`tier_balance.hpp`, `cache_size.cpp`, `peers.cpp`, `peer_hooks.hpp`):** Before `xcache.open_sized()`, rebalances the exact baseline GPU-resident expert set across cards `0..C-1` using each card's live usable VRAM room and memory bandwidth (NVML max clock × bus width, CUDA attribute fallback, equal fallback if unknown), minimizing $\sum_l \max_c(\text{expected\_bytes}(l, c) / \text{bw}_c)$ with per-layer normalized rank weights and window distinct-blob reuse $1 - (1 - q)^T$. Preserves strict within-layer heat ordering on faster/equal main GPUs (never displacing hot experts onto a slower peer; shifts hot work to the peer only when the peer is strictly faster), preserves total GPU expert count, orders each tier hottest-first for the elastic-KV / prompt-loan tail, and is a strict no-op on 1-GPU or explicit `--gpu-share`.
2. **Class-aware cross-layer adaptation & bandwidth-aware peer-lag feedback (`tier_rank.hpp`, `tiers.cpp`, `qfn_engine.hpp`, `batch.cpp`):** Enables `xq_across` on single-peer setups (including `--peer-exclusive` and mixed `blob_bytes`) by grouping layers into exact same-`blob_bytes` classes. Ranks `CPU → Main` misses (plus standard `kPromoteMargin` promotions on faster/equal main GPUs) first, then promotes `Peer → Main` from lagging layers (`peer_share > s_peer * 1.05`) using cold victims from low-peer-load donor layers (`peer_share < min(0.70 * s_peer, 0.28)`) in the same class with strict usage gain (`c.usage >= v.usage + 1.5f`, capped at 8/round). Also fixes the cross-layer lent-tail `p2p` victim substitution in `QfnEngine::xq_round()` (`s.lout` instead of `s.layer`) and tracks live EMA decode window width. Strict no-op on 1-GPU and non-lagging/faster peers; zero new user flags.

- **Verification (RTX 4080 SUPER 320 W + RTX 5060 Ti 180 W, driver `620.73.04`, CUDA `13.5`):**
  - `tools/check_stderr_logging.sh` & `tools/check_cu_includes.sh`: ok.
  - Unit & peer tests: `qwen4exp_tier_balance_test`, `qwen4exp_tier_rank_test` (1088/1088 legacy parity + 6 new suites), `multi_gpu_test`, `peer_reassign_test`, `peer_share_parity`, `ds41_peer_parity`, `expert_cache*`, `file_expert*` — **15/15 green**; CPU suite 134/135 (`loader_test` fails identically on baseline `228d48f07`).
  - **1-GPU no-op check (`Q4_K_XL`, `--gpu 0`, `--kv int8`):** Greedy 128-token output (`--expert-cache 2000`) **100% bitwise identical** to baseline; `tg struct` (`ctx 204800`, `--seed 7`): A = `122.15 tok/s` (`63.51 ms/w`, `3063` slots, `86 MiB` free, `7230` tok) vs B = `122.26 tok/s` (`63.45 ms/w`, `3063` slots, `86 MiB` free, `7230` tok).
  - **2-GPU `--wait-stats` diagnostic (`Q4_K_XL`, `tg struct`, window 200–400, `T≈8.0`):** `L0..L2` peer entries `47.4 / 46.4 / 47.7 → 26.0 / 23.5 / 28.0`, `L0..L2` `peer-late` **`423.5 / 379.0 / 499.2 → 162.1 / 111.7 / 213.9 µs`**, total wait **`8.71 → 6.97 ms/w` (−1.74 ms/w)** (`peer-late 6.76 → 5.24 ms/w`, `CPU-late 4.23 → 3.41 ms/w`), GPU 0 hit rate **`88.1% → 89.3%`**, peer share **`28.0% → 25.9%`**, `tg struct` (with `--wait-stats`) `221.71 → 231.26 tok/s` (+4.31%).
  - **2-GPU `Q5_K_XL` / `Q6_K_XL` smoke (`ctx 204800`, `kv int8`, `tg prose`):** `Q5_K_XL` `6376` GPU slots (`2383` main + `3993` peer, `92 / 150 MiB` free, `0` spill, `88.82 tok/s`, `24.21 ms/w`); `Q6_K_XL` `5729` GPU slots (`2134` main + `3595` peer, `84 / 152 MiB` free, `0` spill, `80.13 tok/s`, `27.18 ms/w`).

### End-to-end 2-GPU ABBA on `Qwen3.8-FN-UD-Q4_K_XL.basalt` (2026-12-10, `b8cc333c3d` vs `feat/peer-tier-balance`)

Harness: `basalt-bench -p 16384 -t conv,struct,prose -r 2 --seed 7 --gpu 0,1 --gpu-mode peer -- --kv int8 --max-context 204800` (4 arms `A1, B1, B2, A2`, 2 repetitions per arm = **4×A vs 4×B**, serve stopped, 100% 2 MiB huge pages, `0 SSD spill`, RTX 4080 SUPER `320 W` + RTX 5060 Ti `180 W`, driver `620.73.04`, CUDA `13.5`).

- **Placement:** A = `8170` GPU slots (`3063` primary + `5107` peer, GPU 0 `84 MiB` free) → B = `8170` GPU slots (`3052` primary + `5118` peer, GPU 0 `84 MiB` free; exact same total GPU experts, `0` SSD spills).

| fixture | A mean (`A1 r1, r2; A2 r1, r2`) | B mean (`B1 r1, r2; B2 r1, r2`) | delta B vs A | notes |
|---|---|---|---|---|
| `tg conv` | **112.82 tok/s** (`113.96, 110.90; 114.46, 111.97`) · `19.84 ms/w` · `50.42 p/s` | **119.95 tok/s** (`119.12, 119.34; 120.17, 121.16`) · `20.92 ms/w`\* · `47.81 p/s`\* | **+6.32% tok/s** | \*`mean_t` shifted `2.868 → 3.106` (`acc 66.75 → 72.06%`); all 4 B runs above all 4 A runs; wide `verify_ms_by_t` `T=5/6/7/8`: **−3.1 / −7.5 / −16.0 / −15.3%** |
| `tg struct` | **238.83 tok/s** (`237.87, 240.35; 236.73, 240.38`) · `32.51 ms/w` · `30.76 p/s` | **246.89 tok/s** (`248.97, 245.76; 246.67, 246.15`) · **`31.43 ms/w`** · **`31.82 p/s`** | **+3.37% tok/s · −3.32% ms/w · +3.42% p/s** | `7230` tokens identical all 8 runs (`mean_t 7.926 vs 7.923`, `acc 97.72 vs 97.69%`, `T=8`: `29.05 → 27.98 ms`, **−3.7%**; all 4 B runs cleanly above all 4 A runs) |
| `tg prose` | **112.20 tok/s** (`113.00, 114.09; 111.31, 110.38`) · `19.08 ms/w` · `52.42 p/s` | **115.23 tok/s** (`118.56, 114.02; 114.45, 113.88`) · `19.23 ms/w`\* · `52.01 p/s`\* | **+2.70% tok/s** | \*`mean_t` shifted `2.822 → 2.927`; every `verify_ms_by_t` for `T ≥ 2` is faster (`T=2/3/4/5/6/7/8`: **−2.7 / −3.7 / −1.3 / −4.9 / −1.6 / −16.7 / −7.4%**) |
| `pp16384` | **4529.3 tok/s** (`4486.4, 4576.3; 4476.8, 4577.6`) · `3682.2 ms` | **4525.2 tok/s** (`4484.0, 4560.0; 4476.8, 4580.1`) · `3685.5 ms` | **−0.09%** (flat) | wall `4482.6 → 4485.3 tok/s` (+0.06%) |

> **2026-12-24:** the follow-ups to this track (initial `tier_balance` CPU-miss / `L_8 + SwapPQ`
> / isolated-class `L2` lag-promo re-balancing) were measured and **rejected** on `UD-Q6_K_XL`
> ABBA (`tb_q6` `struct +0.40%`, `tb2_q6` `struct +0.39%`); the track is closed - PLAN.md
> "Closed tracks - do not re-propose without new measurements". What landed above stands as
> the record.

---

## 1b Investigation & Rejected Experiment: Peer Swap Pacing (2026-12-10)

### 1b Root-cause findings (RTX 4080 SUPER + RTX 5060 Ti, `Qwen3.8-FN-UD-Q4_K_XL.basalt`)

1. **`dm_peer_kernel` (`dec_moe_peer.cuh`) bandwidth gap:** Measured RTX 5060 Ti GDDR7 streaming read ceiling = `425.6 GB/s` (nominal `448 GB/s`). Monolithic `dm_peer_kernel` compiles to `228,245` SASS insns, `REG:64`, `STACK:480 B` (`936 B` on `sm_89`), `792 STL` + `1,724 LDL`, `SHARED:33,280 B` (3 blk/SM = 108 blks), achieving only **`273–292 GB/s`** (`64–69%` GDDR7). A dedicated K-quant variant (`gu ∈ {12,13,14,8}`, `d ∈ {6,7,8,13,14}`) with aliased `CompactShared` (`12.3 KB` → 4 blk/SM = 144 blks) + `dm_grid_sync` + 1× global SwiGLU microbenched at **0 spills, `385–391 GB/s` (`90.5–91.8%` GDDR7)** on RTX 5060 Ti and **`609–615 GB/s`** on RTX 4080 SUPER; PCIe 4.0 x4 write-back (`rows_m`) added `0 µs` penalty.
2. **`L0` `CPU-late` spike (`+260 µs` over `L1` in `conv`/`prose`):** Caused by `execution.cpp` synchronously running `take_post_launch()` and `ple_early` `gather_batch()` (`228–230 µs` NVMe reads) after `cudaGraphLaunch` and before `run_serve()`.

### Rejected experiment: Peer swap pacing (`feat/peer-swap-pacing`, `504afe8f0` vs `7b5b1a132`)

Tested link-rate scaling of `peer_adapt_swaps` (`96 → 13` on PCIe 4.0 x4 `7.0 GB/s`) combined with `256 KiB` chunked `cudaMemcpyAsync` + `cudaLaunchHostFunc` yields on decode-concurrent peer swap copies. Unit tests (`peer_pacing_test`, `peer_reassign_test` with fast and `3.5 GB/s` multi-chunk paths) passed, but end-to-end 2-GPU ABBA regressed decode by **−15.1%**:

Harness: `basalt-bench --community --submitter abba --model /mnt/2TB/Basalt/models/Qwen3.8-FN-UD-Q4_K_XL.basalt --gpu 0,1 --gpu-mode peer` (`A1, B1, B2, A2`, RTX 4080 SUPER `320 W` + RTX 5060 Ti `180 W`, PCIe 4.0 x16 `20.6 GB/s` + PCIe 4.0 x4 `7.0 GB/s`, RAM `79.5–79.7 GB/s`).

| metric | Baseline `7b5b1a132` (`A1 / A2`) | Candidate `504afe8f0` (`B1 / B2`) | delta B vs A |
|---|---:|---:|---:|
| **decode (total)** | **193.3 / 193.2 tok/s** | **163.7 / 164.3 tok/s** | **−15.1%** |
| `tg conv` | 115.9 / 118.2 tok/s | 105.9 / 105.0 tok/s | −9.9% |
| `tg struct` | 242.8 / 241.0 tok/s | 199.7 / 201.0 tok/s | −17.2% |
| `tg prose` | 115.5 / 116.6 tok/s | 103.6 / 102.7 tok/s | −11.1% |
| `pp16384` | 4520.5 / 4508.2 tok/s | 4500.9 / 4499.7 tok/s | −0.3% |
| `pp65536` | 4913.5 / 4909.1 tok/s | 4917.5 / 4914.9 tok/s | +0.1% |

**Isolation ablations (both mechanisms hurt live decode):**
- **`cudaLaunchHostFunc` copy chunking (−6% to −27%):** On `504afe8f0` (`tg conv`), `--peer-adapt-swaps 96` dropped to `85.8 tok/s` (−27%), default `13` was `105.5 tok/s` (−10%), and `--peer-adapt-swaps 0` (leaving only `reassign`/`copy_to` chunked) was `110.1 tok/s` (−6%). Unlike idle-CPU `dec_moe_parity`, live decode saturates CPU cores with AVX2 expert GEMVs, so hundreds of CUDA host callbacks per round contend with the worker pool and driver lock.
- **Throttling `peer_adapt_swaps` (`96 → 13`, −12.5% on `tg struct`):** On baseline `7b5b1a132` (whole copies, no host callbacks) with `--peer-adapt-swaps 13`: `tg conv` `117.6 tok/s` (flat), `tg prose` `113.4 tok/s` (−2.3%), **`tg struct` `211.8 tok/s`** (**−12.5%** vs `241.9 tok/s`). Slowing peer adaptation 7× leaves `struct`'s shifted expert working set on the CPU instead of promoting it to the peer GPU.

Branch `feat/peer-swap-pacing` was dropped without merging.

---

## Dedicated K-quant `dm_peer_kernel` (2026-12-10)

Added a dedicated K-quant persistent peer window kernel (`dec_moe_peer_kq.cuh`, compiled in two small TUs `dec_moe_peer_kq_m0.cu` / `dec_moe_peer_kq_m1.cu` and added to `BASALT_PEER_KERNEL_SOURCES`) for models whose layers are all K-quant (`gu ∈ {12, 13, 14, 8}`, `d ∈ {6, 7, 8, 13, 14}`, `up == gu`), automatically selected in `Verifier::dm_init` and `probe_peer.cpp`:

1. **Compact aliased shared memory (`DmKqShared`, `11,520 B`):** Removes the unused IQ codebook grid and per-block `hq` buffer, aliases grouping scratch (`dm_group_keys`), down output staging, and L2 warm-up staging in one union (`SHARED: 11,552 B` on `sm_89` / `12,576 B` on `sm_120` vs `32,256 / 33,280 B` monolithic), raising cooperative occupancy from **3 → 4 blocks/SM** (**108 → 144 blocks** on RTX 5060 Ti, **240 → 320 blocks** on RTX 4080 SUPER).
2. **Two `dm_grid_sync` barriers + 1× global SwiGLU:** Replaces per-item `__threadfence()` + `atomicAdd(done + g, 1u)` and redundant per-block `dm_swiglu_q8` recomputation with a single grid-strided global SwiGLU + `q8_1` pass into `a.scratch` (`+180 KiB` in `dec_moe_peer_scratch_bytes`), read from L2 by `dm_kq_down`.
3. **Reduced stack/spills (`dec_moe.cuh`, `dec_moe_peer_kq.cuh`):** Eliminated dynamic local-array indexing (`s2[lane]`) in `dm_gu_row`/`dm_down_item`, recomputed scratch pointers and `DmWatch` on demand from constant memory, and narrowed `dm_warm_impl`'s parameter list. `dm_peer_kq_kernel<false>` compiles to `REG:64`, `STACK: 112 B` (`sm_89`) / `96 B` (`sm_120`) vs `704 B / 528 B` monolithic (`gpu stack limit` drops `1344 → 1120 B/thread`, freeing ~30 MiB VRAM / +11 GPU expert slots).
4. **TU compile times (`nvcc --time`, `sm_89` + `sm_120`):** `dec_moe_peer_kq_m0.cu` **11.8 s**, `dec_moe_peer_kq_m1.cu` **24.5 s**.

- **Verification (RTX 4080 SUPER 320 W + RTX 5060 Ti 180 W, driver `620.73.04` / CUDA `13.5`):**
  - `tools/check_stderr_logging.sh` & `tools/check_cu_includes.sh`: ok.
  - `dec_moe_parity --kq --bench` (`2560 × 640`: `12/7, 12/8, 13/8, 8/8, 14/8`) and `--a3b-kq` (`2048 × 512`: `12/13, 12/14, 13/14, 14/14, 8/8`): **100% bitwise equal** on both `dev 0` (`sm_89`) and `dev 1` (`sm_120`) against monolithic `dm_peer_kernel`, `native_expert_grouped` at `T=12`, warm-up on/off, and width/position invariance (`T = 1, 3, 8, 12`); CPU double-precision reference `worst row rel 6.7e-3 – 1.4e-2` (all ok).
  - Peer/dec_moe `ctest` (2-GPU): **12/12 green** (8 passed, 4 designed skips). Single-GPU (`CUDA_VISIBLE_DEVICES=0`) `dec_moe|hc_fused|mid_chain|mixed_gu`: **10/10 green** (8 passed, 2 designed skips).
  - Greedy 128-token identity (`Q4_K_XL`, `--gpu 0,1 --gpu-mode peer --kv int8 --max-context 8192 --expert-cache 2000 --greedy --reproducible`): **100% bitwise identical** tokens vs baseline `7b5b1a132`.
  - **Cold-L2 kernel microbench (`dec_moe_parity --kq --bench`, 24 groups / ring, 64-blob pool):**
    - RTX 5060 Ti (`dev 1`, `425.6 GB/s` GDDR7 ceiling, `108 → 144` blk):
      - `Q4_K/Q5_1` (`73.7 MB`): `T=3` (24 ent) `233.7 → 181.5 µs` (`315.5 → 406.2 GB/s`, **95.4% GDDR7**, rt `250.8 → 198.0 µs`); `T=8` (80 ent) `466.5 → 355.1 µs` (**+31.4%**, rt `495.7 → 382.3 µs`).
      - `Q4_K/Q8_0` (`86.0 MB`): `T=3` `288.1 → 217.6 µs` (`298.6 → 395.4 GB/s`, **92.9% GDDR7**); `T=8` `546.1 → 430.7 µs` (**+26.8%**).
      - `Q5_K/Q8_0` (`95.8 MB`): `T=3` `304.7 → 242.3 µs` (`314.6 → 395.6 GB/s`, **93.0% GDDR7**); `T=8` `606.9 → 446.3 µs` (**+36.0%**).
      - `Q6_K/Q8_0` (`106.3 MB`): `T=3` `356.4 → 272.9 µs` (`298.2 → 389.5 GB/s`, **91.5% GDDR7**); `T=8` `670.1 → 550.8 µs` (**+21.7%**).
    - RTX 4080 SUPER (`dev 0`, `240 → 320` blk): `Q4_K/Q8_0` `T=3` `579.3 → 617.6 GB/s`, `T=8` `398.1 → 506.0 GB/s` (**+27.1%**); `Q5_K/Q8_0` `T=3` `581.4 → 615.8 GB/s`, `T=8` `433.3 → 537.9 GB/s` (**+24.1%**).
  - **2-GPU `--wait-stats` diagnostic (`Q4_K_XL`, `tg struct`, window 200–400, `T≈8.0`, `7230` identical tokens):** peer kernel `108 → 144` blocks, `peer-late` **`5.218 → 2.743 ms/w` (−2.475 ms/w, −47.4%)**, total wait **`6.958 → 5.010 ms/w` (−1.948 ms/w, −28.0%)**, `L0..L3` peer done `367/323/436/327 → 300/270/352/261 µs`, `tg struct` (with `--wait-stats`) `232.4 → 244.8 tok/s` (+5.34%).
  - **2-GPU `Q5_K_XL` / `Q6_K_XL` smoke (`ctx 204800`, `kv int8`, `tg prose`, `144` peer blocks):** `Q5_K_XL` `6385` GPU slots (`2387` main + `3998` peer, `150 MiB` peer free, `0` spill, **`91.6 tok/s`** vs `88.8`); `Q6_K_XL` `5739` GPU slots (`2142` main + `3597` peer, `152 MiB` peer free, `0` spill, **`81.5 tok/s`** vs `80.1`).

### End-to-end 2-GPU ABBA on `Qwen3.8-FN-UD-Q4_K_XL.basalt` (2026-12-10, `7b5b1a132` vs dedicated K-quant peer)

Harness: `basalt-bench -p 16384 -t conv,struct,prose -r 2 --seed 7 --gpu 0,1 --gpu-mode peer -- --kv int8 --max-context 204800` (4 arms `A1, B1, B2, A2`, 2 repetitions per arm = **4×A vs 4×B**, serve stopped, `0 SSD spill`, RTX 4080 SUPER `320 W` + RTX 5060 Ti `180 W`, CUDA `13.5`).

- **Placement & peer blocks:** A = `8170` GPU slots (`3052` main + `5118` peer, `108` peer blocks, `150 MiB` peer free) → B = `8181` GPU slots (`3059` main + `5122` peer, **`144` peer blocks**, `150 MiB` peer free; +11 slots from lower thread stack limit `1344 → 1120 B`).

| fixture | A mean (`A1 r1, r2; A2 r1, r2`) | B mean (`B1 r1, r2; B2 r1, r2`) | delta B vs A | notes |
|---|---|---|---|---|
| `tg conv` | **118.63 tok/s** (`120.18, 118.89; 120.40, 115.07`) · `20.802 ms/w` · `48.12 p/s` | **120.35 tok/s** (`121.83, 117.95; 122.54, 119.09`) · **`20.179 ms/w`** · **`49.57 p/s`** | **+1.45% tok/s · −3.00% ms/w · +3.01% p/s** | `mean_t` matched (`3.086 vs 3.060`); `T=1..4` (~80% of windows) **−5.5 / −6.9 / −5.8 / −6.4%** |
| `tg struct` | **247.88 tok/s** (`247.54, 247.16; 247.91, 248.89`) · `31.355 ms/w` · `31.89 p/s` | **255.93 tok/s** (`256.24, 254.47; 254.84, 258.18`) · **`30.328 ms/w`** · **`32.97 p/s`** | **+3.25% tok/s · −3.27% ms/w · +3.39% p/s** | `7230` tokens identical all 8 runs (`mean_t 7.922 vs 7.927`); median `T=8` verify `27.97 → 25.80 ms` (**−7.8% / −2.17 ms**); all 4 B runs cleanly above all 4 A runs (mean gain −1.03 ms vs median −2.17 ms because ~25% swap-burst windows remain PCIe 4.0 x4 copy-bound) |
| `tg prose` | **114.55 tok/s** (`115.53, 113.48; 114.19, 114.98`) · `18.964 ms/w` · `52.74 p/s` | **119.10 tok/s** (`116.89, 120.31; 119.39, 119.80`) · **`18.725 ms/w`** · **`53.42 p/s`** | **+3.97% tok/s · −1.26% ms/w · +1.30% p/s** | `mean_t` matched (`2.887 vs 2.910`); all 4 B runs cleanly above all 4 A runs |
| `pp16384` | **4515.80 tok/s** (`4437.47, 4581.32; 4474.38, 4570.02`) · `3693.5 ms` | **4529.55 tok/s** (`4482.80, 4571.27; 4482.80, 4581.32`) · `3682.0 ms` | **+0.30%** (flat) | wall `4479.2 → 4489.8 tok/s` (+0.24%) |

---

## Async `ple_early` + `post_launch` & native quantized `ple_key` on `ple_side` (1b, 2026-12-11)

Two fixes closing the `L0` `CPU-late` spike on `Qwen3.8-FN-UD-*` (`466577b41` + `f4acb77c2` over `0cc0e1c48` / `5c65fa944`):

1. **Async `ple_early` + `post_launch` (`include/basalt/core/job_runner.hpp`, `verify.hpp`, `execution.cpp`, `lifecycle.cpp`, `pipeline.cpp`):** Promoted `JobRunner` into `basalt::core` (shared with `engine_local.hpp`) and moved `!ar_on()` post-launch `ple_early` `gather_batch()` + `raise_flag(h_flag_ + 8, 1)` and `take_post_launch()` adaptive copies onto `Verifier::launch_thr_` (joined at the end of `serve_poll()`, `run_end()`, error exits, and `~Verifier()`), so `run_serve()` polls layer 0's ring immediately after `cudaGraphLaunch`.
2. **Native quantized `ple_key` on `ple_side` (`record_inputs.cpp`):** All three `Qwen3.8-FN-UD-*` packs store `blk.1.ple_key.weight` as `Q8_0` (`key_native_data`, `key_bf16 == nullptr`). `record_inputs.cpp` previously gated `ple_side` on `key_bf16 != nullptr`, disabling the PLE side stream completely and forcing `gather_batch()` onto `execution.cpp`'s synchronous `k == 0` path (holding `*flag = 1` for ~200 µs) and running `ple_key`/`ple_val` serially at Layer 1. Replaced the BF16-only call in `ple_fork()` with `ple_key_rows(v_.ple_, T, ss.ple.w, v_.ple_key_, v_.ple_q8_, v_.ple_s_)` and enabled `ple_side` whenever `key_bf16 != nullptr || (key_native_data != nullptr && ple_q8_ != nullptr && native_mmvq_multi_exact())`.

- **Verification (RTX 4080 SUPER 320 W + RTX 5060 Ti 180 W, driver `620.73.04` / CUDA `13.5`):**
  - `tools/check_stderr_logging.sh` & `tools/check_cu_includes.sh`: ok.
  - PLE tests (`CUDA_VISIBLE_DEVICES=0`): `native_dense_ple_key_test`, `ple_win_parity`, `ple_key_rows_parity`, `ple_reader_ram_test`, `ple_reader_concurrency_test`, `ple_gather_pool_test` — **6/6 green**.
  - Greedy 128-token identity (`Q4_K_XL`, `--gpu 0,1 --gpu-mode peer --kv int8 --max-context 8192 --expert-cache 2000 --greedy --reproducible`): **100% bitwise identical** tokens vs `0cc0e1c48`.
  - **2-GPU `--wait-stats` (`Q4_K_XL`, `tg conv`, `T≈3.1`):** Window 0–200 `L0 wait` **`566.1 → 372.2 µs` (−193.9 µs)**, `L0 CPU-late` **`562.2 → 357.9 µs` (−204.3 µs)**, total wait `7.354 → 7.159 ms/w`; Window 200–400 `L0 wait` **`485.4 → 305.5 µs` (−179.9 µs)**, `L0 CPU-late` **`480.8 → 286.3 µs` (−194.5 µs)**.

### End-to-end 2-GPU ABBA on `Qwen3.8-FN-UD-Q4_K_XL.basalt` (2026-12-11, `0cc0e1c48` vs `f4acb77c2`)

Harness: `basalt-bench -p 16384 -t conv,struct,prose -r 2 --seed 7 --gpu 0,1 --gpu-mode peer -- --kv int8 --max-context 204800` (4 arms `A1, B1, B2, A2`, 2 repetitions per arm = **4×A vs 4×B**, serve stopped, `0 SSD spill`, RTX 4080 SUPER `320 W` + RTX 5060 Ti `180 W`, CUDA `13.5`). Placement identical in both arms (`3059` main + `5122` peer = `8181` GPU slots).

| fixture | A mean (`A1 r1, r2; A2 r1, r2`) | B mean (`B1 r1, r2; B2 r1, r2`) | delta B vs A | notes |
|---|---|---|---|---|
| `tg conv` | `123.22 tok/s` (`121.74, 125.08; 122.18, 123.86`) · `20.199 ms/w` · `mix_verify 17.825 ms` | `122.96 tok/s` (`121.56, 123.94; 121.30, 125.04`) · **`20.000 ms/w`** · **`mix_verify 17.610 ms`** | **−0.99% ms/w · +1.23% p/s · −0.166 ms (−0.93%) fixed-`T`** | `acc 71.53 → 71.05%` (`mean_t 3.094 → 3.067`) masks `tok/s`; `T=1..7` all faster (−0.11 to −0.58 ms) |
| `tg struct` | `257.68 tok/s` (`257.27, 257.91; 257.38, 258.15`) · `30.137 ms/w` · `mix_verify 25.856 ms` | `257.55 tok/s` (`256.53, 258.78; 257.65, 257.22`) · `30.121 ms/w` · **`mix_verify 25.668 ms`** | **−0.188 ms (−0.73%) `mix_verify` · −0.173 ms (−0.67%) fixed-`T`** | `7230` tokens identical all 8 runs; all 4 B `mix_verify` runs (`25.60–25.75`) cleanly below all 4 A (`25.77–25.90`); mean `ms/w` flat because ~25% swap-burst windows dominate variance |
| `tg prose` | `121.53 tok/s` (`118.10, 122.93; 123.42, 121.68`) · `19.055 ms/w` · `mix_verify 16.593 ms` | `120.54 tok/s` (`117.68, 121.17; 121.46, 121.84`) · **`18.591 ms/w`** · **`mix_verify 16.175 ms`** | **−2.43% ms/w · +2.50% p/s · −0.150 ms (−0.90%) fixed-`T`** | all 4 B `mix_verify` (`16.08–16.28`) cleanly below all 4 A (`16.31–16.99`); `mean_t 3.037 → 2.933` (`acc 64.67 → 64.23%`) shifts open-ended `tok/s` |
| `pp16384` | `4527.15 tok/s` (`4475.6, 4580.1; 4479.2, 4573.8`) | `4516.27 tok/s` (`4446.9, 4578.8; 4475.6, 4563.8`) | −0.24% (flat, within ±70 stddev) | — |

---

## Native `sm_89` tensor-core `hc_fused` `down`, 80-SM 1-wave fit & coalesced `hc_up_cp` (1c-1, 2026-12-11)

Replaced the scalar FP32 `cn_dot` path and 2-wave SM spills in `src/models/qwen4exp/kernels/hc_fused.cu` (`BASALT_CUDA_CC < 90`, shared by `hc_fused_a3b.cu`, leaving `sm_120` unchanged):

1. **Tensor-core `down` & `w_inject` (`cn_dot_mma` / `cn_dot_inj_mma`):** Pre-splits `xv = R' * w_norm` into exact FP16 hi+lo pairs (`split_f16`, 22-bit mantissa, matching `hc_up_main_mma8`) inside `cn_x` into padded SMEM (`CN_XSTR4 = CN_W / 4 + 1`), stages int8 weights with `+16 B` row padding (`CN_WSTR = CN_W + 16`, 0 bank conflicts on 32-bit loads) and contiguous f16 scales, and executes 2 row-halves × 4 K-warps of `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32`. Compiles with **0 local spills** (`REG: 252`, `STACK: 128 B`, `LOCAL: 0` at `T=8`; largest qwen4exp stack stays `1120 B`).
2. **80-SM 1-wave fit:** Folded the 4 `w_inject` rows into down items `d < CN_HS` (`CN_ND = 88 → 80` for Flash Next, `72 → 64` for A3B) and narrowed router items `NRT = 81 → 79` (`79 + 1 top-10 = 80`; `hc_fused_pub_arrivals()` automatically reports `79`), eliminating the 2nd serial wave on RTX 4080 SUPER's 80 SMs.
3. **Coalesced `hc_up_cp`:** Inverted loop order (`slot` outer, `ck` inner) so consecutive threads issue contiguous 16-byte `cp.async.cg` loads along each `q_up` row instead of 320-byte-strided reads.

- **Verification (RTX 4080 SUPER 320 W + RTX 5060 Ti 180 W, driver `620.73.04` / CUDA `13.5`):**
  - `tools/check_stderr_logging.sh` & `tools/check_cu_includes.sh`: ok.
  - `sm_120` dry compile (`-arch=sm_120 -DBASALT_CUDA_CC=120`): `hc_fused.cu` `30.2 s`, `hc_fused_a3b.cu` `25.0 s`, 0 errors/warnings. `sm_89` compile (`nvcc --time`): `hc_fused.cu` `38.1 s` (`cicc 17.3 s, ptxas 18.0 s`), `hc_fused_a3b.cu` `34.5 s`.
  - Parity (`CUDA_VISIBLE_DEVICES=0`): `hc_fused_parity`, `mid_chain_parity`, `mid_chain_parity_a3b`, `mid_chain_hold`, `mid_chain_hold_abort`, `qsa_mid_parity` — **6/6 green**. `hc_fused_parity --tol --stress 50`: max relative error vs FP32 reference **`1.49e-7`** (limit `2e-6`), **0** routed experts differing, **0** differing stress reads (64/64), **0** differing window-size / reversal / counting / shared-expert cases.
  - **Paired self-KLD check (`Qwen3.8-FN-UD-Q4_K_XL`, `--adapt-swaps 0 --prefill-cpu-share 0`, `ppl_t=8`, 511 model-generated assistant tokens from `conv.ids`, `PPL = 1.297`):** `A vs B` `KLD = 1.084e-3` (median `2.51e-4`, p99 `8.63e-3`), `top1 = 505/511 (98.83%)`, `PPL ratio = 1.0017` — tighter than the same-binary tier-placement control `A vs A(--expert-cache 1000)` (`KLD = 1.835e-3`, p99 `1.24e-2`, `top1 = 503/511 = 98.43%`). Note: no stored BF16 `ref.safetensors` exists on this host, so full BF16 quality-suite KLD was not run.
  - **Microbench (`hc_fused_parity`, RTX 4080 SUPER, `CUDA_VISIBLE_DEVICES=0`):**
    - Single-call cold (with L2 evict + event sync): `T=1 read` `30.8 → 28.1 µs`, `T=3 read+router` `46.6 → 40.7 µs`, `T=8 read` **`51.1 → 33.1 µs` (1.54×)**, `T=8 read+router` **`76.7 → 57.6 µs` (1.33×)**.
    - Rotating-weight cold (`--rot 16`, back-to-back across 16 weight sets > 64 MB L2): `T=1 read` **`17.1 µs` (`410 GB/s`)**, `T=1 read+router` **`23.6 µs` (`409 GB/s`)**, `T=3 read/router` **`18.6 / 26.5 µs` (`378 / 364 GB/s`)**, `T=8 read/router` **`23.7 / 35.7 µs` (`296 / 269 GB/s`)**; L2-hot `T=1` `11.6 µs` (`606 GB/s`), `T=8 read` `18.4 µs` (`381 GB/s`).
  - **`nsys` node-level spot-check (`tg struct`, RTX 4080 SUPER):** `hc_fused_kernel<8>` **`50.79 → 40.40 µs/call` (−20.5%, `4.927 → 3.919 ms/w`, −1.008 ms/w)**; `hc_fused_kernel<1>` (MTP) `22.23 → 21.13 µs/call` (−5.0%).

### End-to-end 2-GPU ABBA on `Qwen3.8-FN-UD-Q4_K_XL.basalt` (2026-12-11, `59b62f97f9` vs `58788b3d1b`)

Harness: `basalt-bench -p 16384 -t conv,struct,prose -r 2 --seed 7 --gpu 0,1 --gpu-mode peer -- --kv int8 --max-context 204800` (4 arms `A1, B1, B2, A2`, 2 repetitions per arm = **4×A vs 4×B**, serve stopped, `0 SSD spill`, RTX 4080 SUPER `320 W` + RTX 5060 Ti `180 W`, CUDA `13.5`, clocks `2715/11251 MHz`). Placement bit-identical across all 4 arms (`3059` main + `5122` peer = `8181` GPU slots).

| fixture | A mean (`A1 r1, r2; A2 r1, r2`) | B mean (`B1 r1, r2; B2 r1, r2`) | delta B vs A | notes |
|---|---|---|---|---|
| `tg conv` | `123.54 tok/s` (`121.55, 126.17; 121.54, 124.90`) · `20.339 ms/w` · `mix_verify 18.018 ms` | **`126.80 tok/s`** (`125.21, 135.76; 123.01, 123.20`) · **`19.436 ms/w`** · **`mix_verify 17.226 ms`** | **+2.63% tok/s · +4.68% p/s · −4.44% ms/w · −0.792 ms (−4.40%) `mix_verify`** | fixed-`T`: `T=3` `−0.471 ms` (−2.8%), `T=4` `−1.192 ms` (−6.2%), `T=5` `−2.086 ms` (−8.9%), `T=8` `−3.465 ms` (−9.0%) |
| `tg struct` | `255.01 tok/s` (`257.12, 252.90; 254.14, 255.87`) · `30.373 ms/w` · `mix_verify 26.040 ms` | **`268.23 tok/s`** (`264.34, 273.53; 268.55, 266.48`) · **`28.980 ms/w`** · **`mix_verify 24.672 ms`** | **+5.18% tok/s · +4.81% p/s · −4.59% ms/w · −1.367 ms (−5.25%) `mix_verify`** | `7230` tokens identical all 8 runs; fixed-`T=8` verify **`25.907 → 24.537 ms` (−1.370 ms, −5.29%)**; all 4 B runs cleanly above all 4 A runs |
| `tg prose` | `118.53 tok/s` (`116.02, 122.71; 114.95, 120.44`) · `18.360 ms/w` · `mix_verify 16.052 ms` | **`121.98 tok/s`** (`120.85, 120.94; 125.92, 120.23`) · **`18.065 ms/w`** · **`mix_verify 15.758 ms`** | **+2.91% tok/s · +1.64% p/s · −1.61% ms/w · −0.294 ms (−1.83%) `mix_verify`** | fixed-`T`: `T=1` `−0.199 ms`, `T=2` `−0.256 ms`, `T=3` `−0.525 ms` (−3.4%), `T=6` `−1.402 ms` (−5.6%) |
| `pp16384` | `4524.3 tok/s` (`4462, 4584; 4477, 4574`) | `4527.5 tok/s` (`4485, 4581; 4476, 4568`) | +0.07% (flat) | — |

---

## Post-verify GPU idle: per-step MTP graphs on `sm_89` & sparse kernel-arg `dm_sync` (2026-12-11)

Two changes targeting exposed host/GPU idle between verify windows on Ada (`sm_89`), leaving `sm_120` conditional MTP graphs unchanged:

1. **Per-step MTP graphs on `sm_89` (`src/models/qwen4exp/decode/mtp/load.cpp`, `conditional.cpp`, `graphs.cpp`):** Disabled CUDA conditional draft graphs when `cc_major < 9` (`cond_off_ = true`), prewarmed `round_exec_` + `step_exec_` in `MtpDrafter::prewarm()`, and switched `capture_round` / `capture_step` to stage all `2 * max_t_` `step_`/`pos_` rows once in `mtp_stage` (eliminating 2 `copy_i32_from_mapped` launches per draft step).
2. **Sparse kernel-arg residency updates (`include/basalt/models/qwen4exp/kernels/dec_moe.hpp`, `src/models/qwen4exp/kernels/dec_moe_host.cuh`, `src/models/qwen4exp/decode/verify/expert_plan.cpp`, `src/models/qwen4exp/serve/tiers.cpp`):** Added `DmResPut` / `dec_moe_res_put` (`kDmResPutMax = 224`, warmed in `dec_moe_table_load`, stack limit unchanged at `1120 B`) so `Verifier::dm_sync()` updates `d->res0`, `hits_.d_res`, `d->ptab0`, and peer `d->res1` / `x.res` via one-block kernel-arg launches instead of `copy_small` 16 KB `cudaMemcpyAsync` bursts (~14 calls/w spanning `119 µs`). Skipped redundant synchronous `res_upload()` (`98 KB` `cudaMemcpy` + `cudaStreamSynchronize(cudaStreamLegacy)` on 67% of windows) in `xq_advance` when `ver.dm_active() && stages.empty()` already updated `d_res` via `dm_presync` (with `xq_drain()` still syncing `res_upload()` between requests).

- **Verification (RTX 4080 SUPER 320 W + RTX 5060 Ti 180 W, driver `620.73.04` / CUDA `13.5`):**
  - `tools/check_stderr_logging.sh` & `tools/check_cu_includes.sh`: ok.
  - Tests (`CUDA_VISIBLE_DEVICES=0`): `mtp_plan_bytes_test`, `mtp_store_span_test`, `hc_fused_parity`, `mid_chain_parity`, `mid_chain_parity_a3b`, `mid_chain_hold`, `mid_chain_hold_abort`, `dec_moe_parity_kq`, `dec_moe_parity_a3b_kq` — **9/9 green** (2 designed skips).
  - Greedy 128-token identity (`Q4_K_XL`, `--gpu 0,1 --gpu-mode peer --kv int8 --max-context 8192 --expert-cache 2000 --greedy --reproducible`): **100% bitwise identical** tokens, window sizes, accepted counts, and adaptive swap counts.
  - **`nsys` spot-check (`tg struct`, 882 steady-state windows):** small post-MTP `cudaMemcpyAsync` burst **`14.0/w → 0.00/w`** (4 total across 882 windows); normal-window `mtp_end → next verify_start` **`347.1 → 226.6 µs` (−120.5 µs/w)**. Note: `nsys --cuda-graph-trace=node` heavily inflates conditional-graph IF-node stalls (`−533 µs` under `nsys` vs `−31 µs` `draft_ms` without `nsys`); most of the unprofiled wall-clock gain comes from eliminating the copy-engine `dm_sync` burst, synchronous `res_put`, and skipped conditional-node overhang.

### End-to-end 2-GPU ABBA on `Qwen3.8-FN-UD-Q4_K_XL.basalt` (2026-12-11, `9ab37bb98` vs post-verify opt)

Harness: `basalt-bench -p 16384 -t conv,struct,prose -r 2 --seed 7 --gpu 0,1 --gpu-mode peer -- --kv int8 --max-context 204800` (4 arms `A1, B1, B2, A2`, 2 repetitions per arm = **4×A vs 4×B**, serve stopped, `0 SSD spill`, RTX 4080 SUPER `320 W` + RTX 5060 Ti `180 W`, CUDA `13.5`).

| fixture | A mean (`A1 r1, r2; A2 r1, r2`) | B mean (`B1 r1, r2; B2 r1, r2`) | delta B vs A | notes |
|---|---|---|---|---|
| `tg conv` | `127.20 tok/s` (`125.0, 133.5; 125.8, 124.5`) · `ver+dr 18.927 ms/w` | `126.48 tok/s` (`124.5, 131.5; 125.1, 124.8`) · **`ver+dr 18.545 ms/w`** | **−0.383 ms/w (−2.02%) `ver+dr`** (`verify −0.341`, `draft −0.041`) | lower open-ended `mean_T` (`3.149 → 3.020`) masks `tok/s`; fixed-`T` `T=1..4` all faster (`−0.225, −0.066, −0.131, −0.600 ms`) |
| `tg struct` | `266.50 tok/s` (`263.5, 269.5; 264.8, 268.2`) · `ver+dr 28.708 ms/w` | **`271.05 tok/s`** (`268.6, 274.3; 268.7, 272.6`) · **`ver+dr 28.321 ms/w`** | **+1.71% tok/s · −0.493 ms/w wall · −0.387 ms/w (−1.35%) `ver+dr`** | `7230` tokens identical all 8 runs; fixed-`T=8` **`28.623 → 28.182 ms` (−0.441 ms, −1.54%)**; all 4 cold/warm pairs cleanly faster (`cold 264.2 → 268.7`, `warm 268.9 → 273.5`) |
| `tg prose` | `123.35 tok/s` (`123.8, 120.2; 124.7, 124.7`) · `ver+dr 17.597 ms/w` | `122.85 tok/s` (`123.6, 126.8; 120.7, 120.3`) · `ver+dr 17.725 ms/w` | flat (`T=1..3` fixed-`T`: `−0.061 / +0.032 / −0.003 ms`) | `mean_T 2.899 → 2.931` |
| `pp16384` | `4509.8 tok/s` (`4480, 4589; 4384, 4586`) | `4531.3 tok/s` (`4470, 4576; 4496, 4583`) | +0.48% (flat) | — |

---

## Rejected: short-K `ffn_down_shexp` (`native_q80_mma_kernel` & `native_q80_short_kernel`, 2026-12-11)

Investigated optimizing `ffn_down_shexp` (`640 -> 2560`, `nb = 20`, `Q8_0` across all 48 layers of `Qwen3.8-FN-UD-Q4_K_XL` / `Q5_K_XL` / `Q6_K_XL`), which previously ran `native_mmvq_multi_kernel<SmallTraits<Q80Block, 8>, NCOLS, 4, 2>` with `1,280` blocks on `sh_stream` (`2.84 s` / `65.7 µs/call` avg in `nsys` `tg struct`). Two designs were built and tested, and both were **reverted / closed**:

1. **Short-K `native_q80_mma_kernel` (`cp.async` 8B/4B staging, `160` blocks):**
   - `ptxas` (`sm_89`): 75 regs, `17,408 B` SMEM, 0 spills; `mmvq_multi_parity` passed `385,903/385,903` outputs + 8 short-K edge cases (`0` diffs) on both RTX 4080 SUPER (`sm_89`) and RTX 5060 Ti (`sm_120`).
   - Standalone microbench (`640 -> 2560`, weights cycled past L2): on RTX 4080 SUPER (`736 GB/s` peak), `5.64–5.84 µs` (`308.5–298.3 GB/s`, 40.5% peak) vs baseline `4.36–6.46 µs` (`398.9–269.3 GB/s`) — slower at `T=2..6`, tie at `T=7`, only `−9.6%` at `T=8` (and `512 -> 2560` `aligned16` also hit `4.73–5.02 µs` / `294.6–277.2 GB/s`, showing `q80_mma_body`'s `17.4 KB` SMEM / 5 barriers / `16 KB` transpose bounds short K). On RTX 5060 Ti (`425.6 GB/s`), `7.88–8.09 µs` (`221.0–215.1 GB/s`) vs baseline `5.79–11.09 µs` (crossover at `T=5`, `−27.1%` at `T=8`).
2. **Single-warp-per-row `native_q80_short_kernel<NCOLS, ROWS_PER_WARP>` (`160` blocks, SM-count `ROWS_PER_WARP = 2` vs `1`):**
   - `ptxas` (`sm_89`): 38–48 regs (`48` at `T=8, ROWS_PER_WARP=2`), `2,304–9,216 B` SMEM, 0 spills (`sm_120` dry compile: 0 errors, 0 warnings, 0 spills). Bitwise parity passed (`385,903/385,903` + 10 Q8_0 edge cases on both GPUs); `ctest -R "mmvq|iq_parity|shared_expert"` 5/5 green; 128-token greedy identity (`Q4_K_XL`, `--gpu 0,1 --gpu-mode peer --kv int8 --max-context 8192 --expert-cache 2000`): `GREEDY IDENTICAL` (`384/384` tokens).
   - Standalone microbench: on 4080 SUPER `640 -> 2560` `4.72–5.89 µs` (`368.6–295.6 GB/s`), `640 -> 5120` `7.10–8.74 µs` (`490.3–398.2 GB/s`; incremental `+2.38 µs` = `731 GB/s` at `T=2`, `+2.85 µs` = `611 GB/s` at `T=8` vs baseline `369 GB/s` incremental). On 5060 Ti `640 -> 2560` `5.98–10.61 µs` (`291.1–164.1 GB/s`), `640 -> 5120` `10.52–17.01 µs`.
   - **`nsys` A vs B (`tg struct`, `Qwen3.8-FN-UD-Q4_K_XL.basalt`, 2-GPU peer):** `ffn_down_shexp` raw GPU time dropped **−76%** (`2.837 s` / `65.67 µs` avg → `0.681 s` / `15.79 µs` avg, `8.26 µs` median), **but** baseline A showed `ffn_down_shexp` finished before `native_down_multi_kernel` in **`7,554 / 7,554` steady-state layers (`0` exposed)** while `dm_combine4_kernel` still waited `108.7 µs` median for peer/CPU experts. Meanwhile, changing `sh_stream` shifted CUDA graph scheduling so `dm_glue_gu1_kernel` started **`+7.0 µs/layer` later** after `hc_fused_kernel` (`1.98 → 8.93 µs` median) and stretched (`103.9 → 202.1 µs` avg, `4.556 → 8.882 s`), alongside `gdn_commit_lazy_kernel` (`236.7 → 325.4 µs` avg, `10.379 → 14.301 s`).

### End-to-end 2-GPU ABBA on `Qwen3.8-FN-UD-Q4_K_XL.basalt` (2026-12-11, `767e22110` vs `native_q80_short_kernel`)

Harness: `basalt-bench -p 16384 -t conv,struct,prose -r 2 --seed 7 --gpu 0,1 --gpu-mode peer -- --kv int8 --max-context 204800` (4 arms `A1, B1, B2, A2`, 2 repetitions per arm = **4×A vs 4×B**, serve stopped, `0 SSD spill`, RTX 4080 SUPER `320 W` + RTX 5060 Ti `180 W`, CUDA `13.5`). Placement identical (`3059` main + `5122` peer = `8181` GPU slots).

| fixture | A mean (`A1 r1, r2; A2 r1, r2`) | B mean (`B1 r1, r2; B2 r1, r2`) | delta B vs A | notes |
|---|---|---|---|---|
| `tg conv` | `125.80 tok/s` (`125.1, 133.9; 124.3, 119.9`) · `conv1 ver 17.287 ms` | `126.30 tok/s` (`125.4, 125.1; 125.4, 129.3`) · `conv1 ver 17.240 ms` | flat (`−0.047 ms` on deterministic `conv1`) | `conv1` (`418` windows, `mean_T 2.950`): `T=1..6` flat (`−0.01..0.05 ms`), `T=7..8` `+0.10..0.14 ms` |
| `tg struct` | **`267.05 tok/s`** (`267.8, 264.6; 268.4, 267.4`) · `T=8 ver 26.29 ms` | `265.75 tok/s` (`265.4, 267.5; 264.6, 265.5`) · `T=8 ver 26.50 ms` | **−0.49% tok/s · +0.21 ms `T=8 ver`** | `7230` tokens identical all 8 runs; all 4 B `T=8 ver` (`26.41–26.60`) slower than A (`26.17–26.52`) |
| `tg prose` | `122.20 tok/s` (`123.5, 121.6; 123.6, 120.1`) | `120.83 tok/s` (`119.2, 122.3; 119.8, 122.0`) | flat / noisy open-ended `mean_T` | — |
| `pp16384` | `4524.0 tok/s` (`4464, 4566; 4480, 4585`) | `4510.0 tok/s` (`4486, 4583; 4380, 4591`) | −0.31% (flat) | — |

**Conclusion:** Reverted `native_mmvq.cu` and `mmvq_multi_parity.cpp`; `ffn_down_shexp` is closed as non-critical-path on 2-GPU decode.

## 16-row `Q8_0` sub-warp down rows (`row_dot_80_sub16`, `native_down_multi_kernel<8>`, 1c-4, 2026-12-12)

`Q8_0` (`TD == 8`) has `QK8_0 = 32`, `QR8_0 = 1` (`QI8_0 = 8`), and `VDR_Q8_0 = 2`, so `Fmt<8>::ipb = 4` and an `n_ff = 640` (`nb = 20`) down row takes **`K = 80` calls**, not `40` (the initial commit `12f4d0b9b` routed `TD == 8` through `row_dot_40_sub8`, dropping `k = 40..79` and failing all 5 `dt == 8, FF == 640` pairs in `iq_multi_parity`). Replacing it with `row_dot_80_sub16` runs 16 lanes per row (`k = t, t+32, t+64` into `s[c]`, `k = t+16, t+48` into `s16[c]`, `__fadd_rn(s[c], s16[c])`, then XOR shuffle `8, 4, 2, 1`; `16` rows/block, `gridX` `320 → 160` at `n_embd = 2560`), bitwise identical to `row_dot_multi`. A shared `down_multi_rows(t, n_ff)` helper drives `DEP` prefetch, `grouped_impl`, `dec_moe_glue`, and `dec_moe_vram` (guarding `L.n_ff == 640` on all host sites).

**Evaluated and rejected alternatives:**
1. **`native_down_sub8_kernel<8, DEP, 80>` (0 SMEM, `64` regs / `0` spills on `sm_89`):** passed parity and L2-warm `iq_multi_parity --bench` (`Q4_K/Q8_0` `m=1..8`: `44.1 / 53.0 / 83.2 / 96.3 / 157.8 µs`), but lost to `row_dot_80_sub16` on every cold-DRAM 48-layer `native_grouped_parity` test (`10g/32e` `37.86` vs `30.80 µs`; `1g/2e` `6.87` vs `4.52 µs`; `28g/40e` `74.62` vs `73.56 µs`; `glue 12/8 T=3/8` `87.95 / 138.84` vs `86.52 / 134.44 µs`; `glue 13/8 T=3/8` `102.16 / 137.77` vs `100.54 / 132.63 µs`).
2. **Fused `dm_down_item<8>` (`row_dot_80_sub16`, `dm_down_rows<8>() = 16` in `dec_moe.cuh`):** introduced new spills in `dm_vram_kernel<8, 8>` (`68 B` stores/loads `sm_89`, `32/36 B` `sm_120`), `dm_vram_kernel<13, 8>` (`32/40 B` `sm_120`), `dm_peer_kq_kernelILb0EE`, `dm_warm_impl`, and `dm_peer_kq_kernelILb1EE` on `sm_120` (`0 → 904 B / 3316 B`), so `dec_moe.cuh` stays unchanged at `05a68980c`.

- **Compile & static checks (CUDA `13.5`, `sm_89` + `sm_120`):**
  - `tools/check_stderr_logging.sh` & `tools/check_cu_includes.sh`: ok; `-DBASALT_CUDA_CC=120` dry compile clean; `nvcc --time` dual-arch `iq_kernels.cu` ~86 s, `dec_moe.cu` ~84 s.
  - `ptxas -v`: `native_down_multi_kernel<8, {false, true}, 0>` on `sm_89` uses `128` regs, `0` spills, `8 B` stack frame, `4,320 B` smem (2 blocks/SM); `0` new `sm_89` spills across `iq_kernels.cu` and `dec_moe.cu` vs `05a68980c` (`sm_120` `native_down_multi_kernel<8>` `12/20–24 B → 16/24–28 B` spills).
- **Parity & greedy identity (RTX 4080 SUPER `320 W` + RTX 5060 Ti `180 W`):**
  - `iq_multi_parity`: `0` failures; added CPU double-precision check `Q4_K/Q8_0 2560 × 640` bitwise equal to old kernel (`max abs 6.73e-04`, `rel 6.64e-08`, `worst entry rel 1.30e-07`).
  - `native_grouped_parity`, `native_grouped_parity --glue`, `mixed_gu_parity`, `dec_moe_parity --kq`, `dec_moe_parity --a3b-kq`: all passed / bitwise equal.
  - `ctest -L gpu` (`CUDA_VISIBLE_DEVICES=0`): `162/163` passed/designed-skipped on first pass; isolated `prefill_mmq_mxfp4_test` (`iq2_xs` D2H compare) passed `1/1` on rerun.
  - 128-token greedy identity (`UD-Q4_K_XL`, `--gpu 0,1 --gpu-mode peer --kv int8 --max-context 8192 --expert-cache 2000 --greedy --reproducible`): **100% bitwise identical** tokens, window sizes (`T1:14 T2:21 T3:22 T4:5 T5:2 T8:1`), accepted counts, adaptive swaps (`1536`), and `--draft-log`.
- **Microbench (RTX 4080 SUPER `320 W`, `CUDA_VISIBLE_DEVICES=0`, `05a68980c` → `row_dot_80_sub16`):**
  - `iq_multi_parity --bench` (`16` groups, `m=1,2,3,4,8`): `Q4_K/Q8_0` `66.2/80.1/113.9/127.7/209.2 → 51.1/61.4/89.6/101.0/163.4 µs` (`866/716/503/449/274 → 1123/934/640/567/351 GB/s`), `Q5_K/Q8_0` `66.2/81.4/117.2/132.0/219.0 → 50.9/62.7/92.8/105.3/173.0 µs`, `Q8_0/Q8_0` `130.2/134.7/158.6/169.1/251.1 → 129.7/129.8/138.7/146.4/207.9 µs`, `IQ3_S/Q8_0` `74.9/87.7/110.3/127.1/204.8 → 59.9/69.3/86.3/100.9/159.5 µs`, `IQ4_XS/Q8_0` `66.4/78.9/106.4/118.7/197.6 → 51.2/60.3/82.1/92.0/151.9 µs`.
  - `native_grouped_parity` (`48` layers cold DRAM): down-only `10g/32e` (`T=8`) `41.26 → 30.80 µs` (**−25.4%**), `28g/40e` (`T=4`) `75.97 → 73.56 µs` (−3.2%), `1g/2e` `5.56 → 4.52 µs` (−18.7%); `--glue` `Q4_K/Q8_0 T=3/8` `89.39/152.38 → 86.52/134.44 µs` (`601/423 → 621/480 GB/s`), `Q5_K/Q8_0 T=3/8` `105.24/152.43 → 100.54/132.63 µs` (`607/472 → 636/542 GB/s`).
- **`nsys` spot-check (`UD-Q5_K_XL`, `tg struct`, 934/935 windows, all 48 layers `Q8_0` down):** `native_down_multi_kernel<8>` raw GPU time dropped **−26.4%** (`4.528 s / 101.0 µs avg / 98.0 µs med → 3.336 s / 74.3 µs avg / 71.6 µs med`, **−1.28 ms/w**), and `gdn_commit_lazy_kernel` dropped `297.0 → 273.8 µs` avg, **but** `dm_combine4_kernel` spun **`+32.9 µs/layer` longer** (`464.2 → 497.1 µs` avg) waiting for peer GPU (`dm_peer_kq_kernel` `41.1–41.4 ms/w`) and CPU experts.

### End-to-end 2-GPU ABBA (`05a68980c` vs `row_dot_80_sub16`)

Harness: `basalt-bench -p 16384 -t conv,struct,prose -r 2 --seed 7 --gpu 0,1 --gpu-mode peer -- --kv int8 --max-context 204800` (4 arms `A1, B1, B2, A2`, 2 repetitions per arm = **4×A vs 4×B**, `0` SSD spill, RTX 4080 SUPER `320 W` + RTX 5060 Ti `180 W`, CUDA `13.5`).

**`Qwen3.8-FN-UD-Q5_K_XL.basalt`** (all 48 layers `Q8_0` down; identical placement `2389` main + `3999` peer = `6388` GPU slots):

| fixture | A mean (`A1 r1, r2; A2 r1, r2`) | B mean (`B1 r1, r2; B2 r1, r2`) | delta B vs A | notes |
|---|---|---|---|---|
| `tg conv` | `81.36 tok/s` (`77.31, 82.75; 81.20, 84.17`) · `29.15 ms/w` | `82.27 tok/s` (`79.70, 82.34; 85.98, 81.05`) · `29.86 ms/w` | +1.12% tok/s · +2.41% ms/w | `mean_t 2.934 → 3.021`; open-ended hit rate `~73.7% → ~71.5%` |
| `tg struct` | `174.33 tok/s` (`177.47, 173.89; 173.99, 171.97`) · `T=8 ver 39.805 ms` | `174.82 tok/s` (`177.69, 170.36; 178.59, 172.63`) · `T=8 ver 39.803 ms` | **flat (0.00% `T=8 ver`)** · −0.12% ms/w | `7230` tokens identical; hidden behind peer/CPU wait |
| `tg prose` | `84.18 tok/s` (`82.51, 88.52; 82.26, 83.43`) · `25.84 ms/w` | `85.40 tok/s` (`84.19, 88.32; 83.93, 85.17`) · `25.36 ms/w` | +1.45% tok/s · −1.84% ms/w | `mix_ver 20.20 → 19.88 ms` |
| `pp16384` | `3441.0 tok/s` (`3405, 3510; 3387, 3462`) | `3439.9 tok/s` (`3399, 3489; 3367, 3505`) | −0.03% (flat) | — |

**`Qwen3.8-FN-UD-Q4_K_XL.basalt`** (4 of 48 layers `Q8_0` down; identical placement `3059` main + `5122` peer = `8181` GPU slots):

| fixture | A mean (`A1 r1, r2; A2 r1, r2`) | B mean (`B1 r1, r2; B2 r1, r2`) | delta B vs A | notes |
|---|---|---|---|---|
| `tg conv` | `124.61 tok/s` (`125.31, 130.88; 114.43, 127.81`) · `19.40 ms/w` | `126.09 tok/s` (`125.45, 130.90; 125.53, 122.47`) · `19.09 ms/w` | +1.19% tok/s · −1.56% ms/w | `mix_ver 17.29 → 16.86 ms` (−2.49%); `mean_t 3.013 vs 3.016` |
| `tg struct` | `269.78 tok/s` (`269.50, 269.94; 268.03, 271.63`) · `T=8 ver 24.516 ms` | `270.09 tok/s` (`268.17, 271.87; 269.51, 270.79`) · `T=8 ver 24.419 ms` | +0.12% tok/s · **−0.40% `T=8 ver`** | `7230` tokens identical; `ms/w 28.77 → 28.79` (flat) |
| `tg prose` | `122.69 tok/s` (`122.29, 121.16; 120.92, 126.39`) · `18.06 ms/w` | `123.26 tok/s` (`123.61, 125.55; 123.09, 120.80`) · `17.85 ms/w` | +0.47% tok/s · −1.16% ms/w | `mix_ver 15.75 → 15.60 ms` (−0.96%) |
| `pp16384` | `4533.4 tok/s` (`4468, 4580; 4491, 4594`) | `4527.9 tok/s` (`4467, 4589; 4478, 4578`) | −0.12% (flat) | — |

## Native `sm_89` block-32 `Q8_0` prefill GEMM (`q8_gemm.cu`, 2026-12-17)

Upstream `v0.8.0` (`27e02db1b`) moved `qwen4exp` native `Q8_0` dense prefill projections onto `prefill::q8`, which previously had `not_built()` stubs under `BASALT_CUDA_CC < 120`. Replaced the refusal stubs in `src/prefill/q8_gemm.cu` with a native Ada `cp.async.cg` + bank-conflict-free swizzled SMEM + software-pipelined `ldmatrix.x4` / `mma.sync.aligned.m16n8k32.s8` path (all 7 helper kernels `quantize*`, `from_q8_0`, `transpose_scales` shared across `sm_89` and `sm_120+`; wide 16-byte `Store`/`StoreBF16` epilogue when `dst`/`ld`/`rows` align; exact K-order `(float)c` + `fmaf` matching Blackwell). Re-enabled `prefill_q8` in `cmake/model_libs.cmake` kernel stack scan (largest stack unchanged at `1104 B`).

- **Compile & static checks (CUDA `13.5`, `sm_89` + `sm_120a`):**
  - `Tile128` (`128×128×128`, `4×4` warps, `ST=2`, `1` CTA/SM, `70 KiB` SMEM): **`128` regs, `0 B` stack, `0` spills**.
  - `Tile64` (`64×64×64`, `2×2` warps, `ST=3`, `3` CTAs/SM, `78.75 KiB` SMEM): **`155` regs, `0 B` stack, `0` spills**.
  - All 7 helper kernels: `12–27` regs, `0` spills. `nvcc --time` total **`2.93 s`**. Standalone `sm_120a` (`-DBASALT_CUDA_CC=120`) compile clean. `tools/check_stderr_logging.sh` and `tools/check_cu_includes.sh` pass.
- **Parity & GPU tests (RTX 4080 SUPER `320 W`, `CUDA_VISIBLE_DEVICES=0`):**
  - `q8_gemm_test`: all CPU double-precision parity checks (`rel <= 3.77e-07`), row-count invariance (`1..2049` tokens across `Tile64`/`Tile128` boundary, wide & narrow `rows=1058`, `K=2112` 2-block tail), 3-segment bitwise equality, `from_q8_0`, `quantize_h`, and `StoreBF16` pass.
  - `ctest -L gpu -R "q8_gemm_test|prefill|qwen4exp"`: `22/22` passed (`20` passed, `2` designed Blackwell skips).
- **Microbench (`q8_gemm_test --bench`, RTX 4080 SUPER `320 W`, `CUDA_VISIBLE_DEVICES=0`):**
  - On `sm_89`, each `IMMA.16832` (`8192` ops) is followed by `4× I2FP` + `4× FMUL` + `4× FFMA` (`~209–213 TOP/s` XU/FP32 ceiling at `2.55–2.60 GHz`):

| shape | `q8` `sm_89` | `mmq` `sm_89` | speedup |
|---|---|---|---|
| `q4 GDN qkv / attn q [8192×2048] T=4096` | **651.2 µs (211.1 TOP/s)** | 853.1 µs (161.1 TOP/s) | **1.31×** |
| `q4 GDN z [4096×2048] T=4096` | **329.2 µs (208.7 TOP/s)** | 430.1 µs (159.8 TOP/s) | **1.31×** |
| `w.proj Q [6552×2304] T=4096` | **595.1 µs (207.8 TOP/s)** | 791.2 µs (156.3 TOP/s) | **1.33×** |
| `w.proj fused [8664×2304] T=2048` | **393.5 µs (207.8 TOP/s)** | 546.4 µs (149.7 TOP/s) | **1.39×** |
| `q4 GDN out / attn o [2048×4096] T=4096` | **332.4 µs (206.7 TOP/s)** | 423.1 µs (162.4 TOP/s) | **1.27×** |
| `w.proj fused [8664×2304] T=4096` | **797.3 µs (205.1 TOP/s)** | 1089.3 µs (150.1 TOP/s) | **1.37×** |
| `w.out [2304×3072] T=4096` | **290.4 µs (199.7 TOP/s)** | 366.9 µs (158.0 TOP/s) | **1.26×** |
| `q4 hc down [256×8192] T=4096` | **93.8 µs (183.2 TOP/s)** | 110.2 µs (155.9 TOP/s) | **1.18×** |
| `w.proj K/V [1056×2304] T=4096` | **111.6 µs (178.7 TOP/s)** | 148.9 µs (133.8 TOP/s) | **1.33×** |
| `q4 attn k, v [512×2048] T=4096` | **51.7 µs (166.0 TOP/s)** | 64.1 µs (134.0 TOP/s) | **1.24×** |

- **End-to-end verification (`Qwen3.8-FN-UD-Q6_K_XL.basalt`, RTX 4080 SUPER `320 W` solo, `--kv int8`, VRAM `8.9 GiB` + RAM `92.8 GiB`, `0` SSD):**
  - `basalt-bench -p 16384 -t conv -r 1 --seed 7 -- --kv int8`: `pp16384` **`1890 tok/s`** (`16676` tokens in `8823 ms`), `tg conv` **`66.3 tok/s`** (`1055` tokens, accept `72.9%`, draft len `1.86`).

## AVX2 `Q6_K` `bsums[16]` + selective non-VNNI `nt == 1` + `Q8_0` `R=1` sequential streaming (2026-12-19)

Three CPU expert-pool changes targeting `UD-Q6_K_XL` (`Q6_K/Q8_0` layers 0–1 and 3–47, `Q8_0/Q8_0` layer 2, `H=2560`, `FF=640`) on AVX2 CPUs without AVX-512 / AVX-VNNI (`AMD EPYC 7443`, 23 pool workers, ~110 GB/s DDR4, the remote box, baseline `17570612a3`):

- **`q6k_dot<NT>` (`src/kernels/cpu/kq_avx2_rows.inc`):** Replaced per-subblock `vpmaddubsw(32, y) + vpsubw` with `block_q8_K::bsums[16]` (`neg_sc32 = -(scales16 << 5)` folded into `kq_acc_i16` in Half 1 for `NT >= 2` and `a0..a3` for `NT == 1`), accumulating into the 8-lane `AccStore<NT, (NT > 2)>`. Added `kq_eval_i256` at the end of Half 1 so GCC evaluates `a0 + a1` before Half 2 instead of spilling `4 × NT` partials across the split (`q6k_dot<4>` stack frame `0x320 → 0x1a0`, eliminating the `nt=3` spill cliff where `q6_K` dropped from `17.2 → 14.2 µs` on 23-thread cold DRAM). Bitwise identical across `NT = 1..8` and `_base` vs `_vnni`; differs from `ggml` only in the last float bits.
- **Selective non-VNNI `nt == 1` routing (`src/kernels/cpu/native_expert.cpp`):** `kq256_use_type` routes `GGML_TYPE_Q6_K` (and mixed K-quant pairs containing `Q6_K`) for all `nt >= 1` on every AVX2 CPU for width invariance. On non-AVX-512 non-VNNI CPUs it routes `nt == 1` only for measured winners (`Q2_K`, `Q6_K`, `Q5_0`, `Q5_1`, `Q8_0`), leaving `Q3_K` (`0.96×`), `Q4_K` (`0.89×`), and `Q5_K` (`0.93×`) on `ggml`. AVX-VNNI keeps routing all 8 formats at `nt == 1`.
- **`rows_q8_0<NT>` (`src/kernels/cpu/kq_avx2_rows.inc`):** Replaced `R=2` (`nt=1..2` in baseline) with a single-row `R=1` loop (`q8_0_dot<NT, Packed>`) for all `NT = 1..8`, keeping each worker on one contiguous DRAM stream instead of interleaving strided `680 B` rows. Bit-exact against `ggml`.

**Evaluated and rejected alternatives:**
1. **`q6k_dot` per-block `hsum_i32_8` + scalar `_mm_fmadd_ss`:** regressed `-4%..-11%` vs baseline on EPYC 7443 (`169.6 → 191.4 µs` at `nt=1`) due to XMM↔GPR round-trips.
2. **`q8_0` `abs(qy)` sign-flip:** not bit-exact when `qx == -128 && qy < 0` (int8 negation wraparound); rejected.
3. **`rows_q8_0` `R=2`/`R=3` multi-row striping:** won 1-thread L1/L2-hot microbench (`+4–11%`), but created 46–69 concurrent strided DRAM streams across 23 cores, collapsing DDR4 bandwidth `-26%..-41%` on cold DRAM (`22.6–28.2 µs` vs `17.4–19.9 µs` at `R=1`) and regressing `tg struct` (`179.76 → 177.18 tok/s`, `T=8` `38.90 → 39.80 ms`).

- **Parity & hygiene (the remote box):**
  - `kq_cpu_rows_test --bench`: `0` failures (`memcmp == 0` vs `ggml` for the 7 bit-exact formats; `Q6_K` bitwise width/position/ISA invariant, `error / sum|terms|` vs double `1.83e-8..3.04e-8`, boundary extremes pass).
  - `ctest --test-dir build -L cpu -j12`: `162/162` passed.
  - `CUDA_VISIBLE_DEVICES=0 build/native_expert_parity --synthetic q6_K/q8_0 q4_K/q5_1 q5_K/q8_0 q8_0/q8_0`: `0` failures, `0` width-invariance diffs.
  - `tools/check_stderr_logging.sh` & `tools/check_model_layering.sh`: passed.

### Microbenchmarks (EPYC 7443, non-VNNI AVX2)

**1-thread `kq_cpu_rows_test --bench` (median of 5):**

| shape / format | `nt=1` | `nt=2` | `nt=3` | `nt=4` | `nt=5` | `nt=6` | `nt=7` | `nt=8` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `q6_K 1024×5120` base `17570612a3` (µs) | 169.6 | 258.8 | 337.4 | 415.6 | 494.8 | 573.4 | 656.8 | 791.1 |
| `q6_K 1024×5120` cand (µs) | **156.0** | **201.9** | **256.9** | **323.9** | **370.8** | **433.4** | **486.8** | **553.5** |
| `q6_K 1024×5120` cand / base (vs `ggml`) | 1.09× (1.19×) | 1.28× (1.83×) | 1.31× (2.13×) | 1.28× (2.25×) | 1.33× (2.46×) | 1.32× (2.52×) | 1.35× (2.63×) | **1.43× (2.64×)** |
| `q6_K 640×2560` cand (µs, vs `ggml`) | 49.7 (1.20×) | 64.7 (1.82×) | 82.8 (2.13×) | 104.6 (2.24×) | 120.0 (2.44×) | 135.6 (2.59×) | 150.6 (2.71×) | 174.2 (2.68×) |
| `q8_0 1024×5120` base `17570612a3` (µs) | 164.4 | 287.9 | 383.8 | 498.1 | 609.6 | 734.7 | 849.4 | 972.1 |
| `q8_0 1024×5120` cand `R=1` (µs, vs `ggml`) | 168.9 (1.08×) | 275.7 (1.33×) | 381.3 (1.43×) | 497.3 (1.45×) | 613.3 (1.47×) | 737.0 (1.46×) | 848.6 (1.48×) | 969.0 (1.48×) |
| `q8_0 2560×640` cand `R=1` (µs, vs `ggml`) | 56.0 (1.23×) | 90.8 (1.50×) | 127.2 (1.60×) | 164.2 (1.66×) | 199.3 (1.70×) | 233.5 (1.75×) | 266.7 (1.79×) | 303.0 (1.80×) |

**23-thread cold-DRAM ABBA (`base1, cand1, cand2, base2`, mean of 2 arms per side):**

| bench | `nt=1` | `nt=2` | `nt=3` | `nt=4` | `nt=5` | `nt=6` | `nt=7` | `nt=8` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `split q6_K 640×2560` base (µs) | 13.03 | 14.42 | 14.40 | 14.18 | 14.53 | 15.02 | 15.73 | 17.73 |
| `split q6_K 640×2560` cand (µs) | 12.22 | 14.53 | 14.17 | 14.52 | 14.80 | 14.92 | 15.24 | **15.97** |
| `split q8_0 2560×640` base (µs) | 20.27 | **25.71** | 18.54 | 18.14 | 18.54 | 18.86 | 19.04 | 19.80* |
| `split q8_0 2560×640` cand (µs) | **16.93 (−16.5%)** | **17.28 (−32.8%)** | **17.72 (−4.4%)** | **17.29 (−4.7%)** | 18.08 | 18.66 | 18.77 | 19.69 |
| `pool_ab 567 MB` base (µs/exp) | 54.78 | **79.26** | 75.79 | 77.50 | 82.01 | 88.89 | 94.13 | 103.78 |
| `pool_ab 567 MB` cand (µs/exp) | **53.11 (−3.1%)** | **64.99 (−18.0%)** | **71.71 (−5.4%)** | **75.53 (−2.5%)** | **79.18 (−3.5%)** | **84.99 (−4.4%)** | 93.96 (−0.2%) | 102.89 (−0.9%) |

`*` `split_base base1 nt=8` had one outlier (`32.68 µs`); `base2 nt=8` was `19.80 µs`.

### Paired KLD (`Qwen3.8-FN-UD-Q6_K_XL.basalt` vs `flashnext-bf16-base.kld`, `T=3`, no adapt)

100 chunks (`25,500` rows, `2163` main slots, `0.0 GiB` SSD, `--adapt-swaps 0 --peer-adapt-swaps 0`):

| arm | PPL | KLD mean | KLD median | KLD p99 | KLD max | same top-1 | `decode ms/chunk` |
|---|---:|---:|---:|---:|---:|---:|---:|
| base `17570612a3` | 3.2874 ± 0.0434 | 0.02192 | 0.00457 | 0.2634 | 2.7271 | 95.06% | 3741 |
| cand (bit-identical `Q6_K`) | 3.2866 ± 0.0433 | 0.02173 | 0.00452 | 0.2434 | 5.1422 | 95.28% | 3760 (first cand `R=3`) / **3656** (final `R=1`, 5-chunk) |

- **Paired (`cand − base`, 25,500 rows, 1.96·SE):** `dKLD = −0.000188 ± 0.000710` (95% CI `[−0.000899, +0.000522]`), `dNLL = −0.000229 ± 0.002608`, `dTop-1 = +0.216% ± 0.243%` — **lossless**. (`cand` vs `base` agrees on `24431/25500` top-1 tokens; `max |dKLD| = 4.53` from ~1-ULP `Q6_K` rounding flipping rare top-10 MoE router ties.)
- **5-chunk bit-identity check (`kld_check5` vs first 5 chunks of `kld_cand/rows.tsv`):** **0 diffs** (confirms the 100-chunk KLD applies bit-for-bit to the final `R=1` + `kq_eval_i256` binary).

### End-to-end 2-GPU ABBA (`17570612a3` vs final cand)

Harness: `basalt-bench -p 16384 -t conv,struct,prose -r 2 --seed 7 --gpu 0,1 --gpu-mode peer -- --kv int8 --max-context 204800` (4 arms `A1, B1, B2, A2`, RTX 4080 SUPER `320 W` + RTX 5060 Ti `180 W`, identical placement `2105` main / `8.71 GiB` + `3583` peer / `14.8 GiB` + RAM `78.2 GiB`, `0.0 GiB` SSD, `23` pool workers):

| fixture | A mean (`A1 r1,r2; A2 r1,r2`) | B mean (`B1 r1,r2; B2 r1,r2`) | delta B vs A | notes |
|---|---|---|---|---|
| `pp16384` | `3533.0 tok/s` (`3436, 3631; 3431, 3634`) | `3528.4 tok/s` (`3414, 3634; 3431, 3636`) | −0.13% (flat) | — |
| `tg struct` (`temp=0`, `7230` tok) | `179.76 tok/s` (`181.31, 177.28; 177.74, 182.72`) · `43.15 ms/w` · `mix_v 38.91` | **`183.56 tok/s`** (`182.79, 184.53; 184.59, 182.33`) · **`42.21 ms/w`** · **`mix_v 38.23`** | **+2.11% tok/s · −2.18% ms/w · −1.75% mix_v** | `meanT 7.891 vs 7.883`; `T=8` `39.19 → 38.48 ms` (**−1.80%**, 93–94% share) |
| `tg prose` (sampled) | `103.61 tok/s` · `21.27 ms/w` · `mix_v 18.62` | `103.12 tok/s` · **`21.09 ms/w`** · **`mix_v 18.32`** | −0.48% tok/s · **−0.87% ms/w · −1.58% mix_v** | `meanT 2.833 vs 2.858`; `verify_ms_by_t`: `T=3` **−2.74%**, `T=4` **−3.99%**, `T=6` **−4.59%**, `T=7` **−9.75%** (`T=1` −0.32%, `T=2` +0.06%) |
| `tg conv` (sampled)* | `99.11 tok/s` · `22.74 ms/w` · `mix_v 20.00` | `108.36 tok/s` · `24.90 ms/w` · `mix_v 22.19` | +9.33% tok/s · +9.54% ms/w* | *diverged text after 1-ULP `Q6_K` flip: `1195` vs `998` toks, `meanT 3.24 vs 2.77`, `T=1..3` `+2.11/+1.70/+1.61%`, `batch adapt` `8.23` vs `7.92/8.09` CPU experts/layer-window |

`*` The `+9.33%` `tg conv` `tok/s` headline and `+1.6..+2.1%` `T=1..3` `verify_ms_by_t` shift are confounded by the sampled sequence divergence (`meanT 3.24` vs `2.77` and slightly higher CPU-miss share `8.23` vs `7.92/8.09` experts/layer-window in `B1/B2`). Fixed-sequence `T=3` (`kld_check5` vs `kld_base`) improved `3741 → 3656 ms/chunk` (`−2.28%`), and deterministic `tg struct` (`temp=0`, `7230` tokens) improved `+2.11% tok/s` / `−2.18% ms/w`.

## Restore post-`v0.8.0` `late_bytes` VRAM sizing & `dec_moe_res_put` in `dm_sync` (2026-12-23)

Two `v0.8.0` merge regressions restored on `qwen4exp`:

1. **`late_bytes` VRAM sizing (`late_bytes.hpp`, `late_bytes.cpp`, `cache_size.cpp`, `memory_plan.cpp`, `sessions.cpp`):** Dropped the duplicate `2 × kSoloGraphBytes` charge (`verify.cpp` skips `ver.warm_graphs()` in pooled mode) and deferred `sampler_wide_bytes` (~45 MiB) when `elastic_kv` (`kv_floor > 0`, handled on demand by `ensure_wide_sampler()` via `graph_room()`), reclaiming **`+117 MiB` VRAM** (`252 → 128–130 MiB` free after load; `UD-Q4_K_XL` `3021 → 3061` main slots **+40**, `UD-Q6_K_XL` `2105 → 2134` main slots **+29**, `0` OOM, `0` SSD spills).
2. **Sparse kernel-arg `dm_sync` (`expert_plan.cpp`):** Restored `dec_moe_res_put` for `d->res0` + `hits_.d_res` mirror + `d->ptab0` (1 launch instead of 2, keeping `hits_.d_res` in sync when `tiers.cpp` skips `res_upload()`), `d->res1`, and `x.res` (eliminating `copy_small` 16 KiB `cudaMemcpyAsync` bursts behind copy-engine traffic), preserving `mirror_unknown()` recovery on failure.

- **Verification (AMD EPYC 7443 `109.3 GB/s` 8-channel RAM + RTX 4080 SUPER `320 W` + RTX 5060 Ti `180 W`, CUDA `13.5`):**
  - `tools/check_stderr_logging.sh` & `tools/check_cu_includes.sh`: ok.
  - Unit & parity tests: `qwen4exp_verify_table_puts_test`, `qwen4exp_late_sizes_test`, `dm_table_put_parity` (extended with `dec_moe_res_put` full + `res`-only checks across `1..1283` entries: `IDENTICAL`), `memory_plan_test` — **4/4 passed**.
  - Microbench (`dm_table_put_parity --bench`, RTX 4080 SUPER): `res put kernel (96 entries)` **`5.8 µs`** alone (`span copy ~190 KB` `12.1 µs`), **`8.2 µs`** behind a 40-expert copy burst (`span copy` **`4873.0 µs`**).
  - Greedy 128-token identity (`UD-Q4_K_XL`, `--gpu 0,1 --gpu-mode peer --kv int8 --max-context 8192 --expert-cache 2000 --greedy --reproducible`): **100% bitwise identical** tokens, window sizes, drafts, and 1152 adaptive swaps (`1743.0 → 1728.2 ms`).
  - **Pinned-cache 2-GPU ABBA (`828932866` vs candidate, `--expert-cache 2373`, `-t struct -r 2 --seed 7 --gpu 0,1 --gpu-mode peer -- --kv int8 --max-context 204800`, 100% identical `934/930` windows & `97.18%/97.78%` accept, pure `dec_moe_res_put`):**
    - `r1`: A `275.77 / 277.26` (`276.52 tok/s`, `27.995 ms/w`) → B **`278.15 / 278.33`** (**`278.24 tok/s`, `+0.62%`**, **`27.821 ms/w`, `−0.174 ms/w`**).
    - `r2`: A `285.33 / 287.83` (`286.58 tok/s`, `27.128 ms/w`) → B **`287.41 / 288.32`** (**`287.87 tok/s`, `+0.45%`**, **`27.006 ms/w`, `−0.122 ms/w`**).
    - Overall: `281.55 → 283.05 tok/s` (**`+0.53%`**, `27.561 → 27.414 ms/w`, `−0.147 ms/w`).
  - **Full auto-placement 2-GPU ABBA (`828932866` vs candidate, `-p 16384 -t conv,struct,prose -r 2 --seed 7 --gpu 0,1 --gpu-mode peer -- --kv int8 --max-context 204800`):**
    - `tg conv`: A `130.90 tok/s` (`18.067 ms/w`, `3021` slots) → B **`134.32 tok/s`** (**`+2.6%`**, `18.311 ms/w`, `mean_t 2.995 → 3.042`, `3061` slots).
    - `tg struct`: A `278.87 tok/s` (`27.848 ms/w`, `931` windows, no shrink) vs B `277.06 tok/s` (`27.969 ms/w`, `934/932` windows, elastic KV shrink `3061 → 3041` at 8k cells).
    - `tg prose`: A `130.87 tok/s` (`17.262 ms/w`, `acc 65.19%`) vs B `127.93 tok/s` (`17.371 ms/w`, `acc 64.27%`).
    - `pp16384`: A `4724.2 tok/s` (`4477, 4957; 4507, 4956`) → B **`4738.5 tok/s`** (`4510, 4957; 4530, 4957`, `+0.30%`).
  - **`UD-Q6_K_XL` VRAM safety smoke (`-t prose -r 1`, 2-GPU peer, `--kv int8 --max-context 204800`):** `2134` main + `3582` peer = `5716` GPU slots (`+29` main slots vs `v0.8.0`), `0.0 GiB` SSD spill, `130 MiB` free VRAM, `tg prose 102.9 tok/s`.

## 2-GPU Peer Baselines for Multi-GPU Scaling (2026-12-23, commit `5e27805f6`)

Reference 2-GPU baselines before adding further peer GPUs. Hardware: AMD EPYC 7443 (24 cores, 128 GiB 8-channel DDR4, `109.3 GB/s` RAM read, 100% 2 MiB huge pages), RTX 4080 SUPER (`320 W`, PCIe 4.0 x16 `26.0 GB/s` H2D) main + RTX 5060 Ti (`180 W`, PCIe 4.0 x8 `14.2 GB/s` H2D) peer, CUDA `13.5`, `0` SSD spills.

Command:
`basalt-bench --model <PACK> -p 16384 -t conv,struct,prose -r 2 --seed 7 --gpu 0,1 --gpu-mode peer -- --kv int8 --max-context 204800`

| pack | placement (main + peer = GPU / RAM) | fixture | tok/s (`r1, r2`) | ms/w | passes/s | `mix_verify` / `T8` (ms) | accept % / draft len |
|---|---|---|---:|---:|---:|---:|---:|
| `UD-Q4_K_XL` | `3061` (`8.94 GiB`) + `5117` (`14.91 GiB`) = `8178` (`33%`) / `47.8 GiB` RAM, `128 MiB` free | `pp16384` | **4738.5** (`4510, 4957`; wall `4674`) | — | — | — | — |
| | | `tg conv` | **134.3** (`134.2, 134.3`; 4-run mean) | `18.31` | `54.6` | `16.07` / `31.82` | `72.0%` / `2.04` |
| | | `tg struct` | **277.1** (`275.4, 277.2`; 4-run mean) | `27.97` | `35.8` | `23.94` / `24.02` | `97.7%` / `6.91` |
| | | `tg prose` | **127.9** (`127.6, 127.6`; 4-run mean) | `17.37` | `57.6` | `15.20` / `27.85` | `64.3%` / `1.91` |
| `UD-Q6_K_XL` | `2134` (`8.83 GiB`) + `3582` (`14.83 GiB`) = `5716` (`23%`) / `78.1 GiB` RAM, `130 MiB` free | `pp16384` | **3526.0** (`3422, 3630`; wall `3485`) | — | — | — | — |
| | | `tg conv` | **103.6** (`101.8, 105.5`) | `22.39` | `44.7` | `19.88` / `44.95` | `72.1%` / `1.84` |
| | | `tg struct` | **184.3** (`183.1, 185.6`) | `42.00` | `23.8` | `37.85` / `38.17` | `98.0%` / `6.88` |
| | | `tg prose` | **103.3** (`106.5, 100.2`) | `20.85` | `48.0` | `18.10` / `38.47` | `64.2%` / `1.81` |

### 3-GPU Peer (`4080 SUPER` + `2× 5060 Ti`, `--gpu 1,0,2 --gpu-mode peer`, 2026-12-23, commit `5e27805f6`)

Added a second RTX 5060 Ti (`180 W`, PCIe 4.0 x8 `14.1 GB/s` H2D); `4080 SUPER` moved to `0000:81:00.0` (note: `gpu_unlock.targets=0000:01:00.0` was inactive on the 4080 SUPER during this run). Both peer cards run 144-block persistent K-quant kernels (`tier_balance` across 3 GPUs: est bottleneck `−14.8%` Q4 / `−17.3%` Q6), `0` SSD spills.

| pack | placement (main + peer1 + peer2 = GPU / RAM) | fixture | 3-GPU tok/s (`r1, r2`) | vs 2-GPU tok/s | 3-GPU ms/w (`p/s`) | vs 2-GPU `p/s` | `mix_v` / `T8` (ms) | hit % (2→3 GPU) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `UD-Q4_K_XL` | `3072` + `5103` + `5166` = `13341` (`54%`) / `32.8 GiB` RAM, `130 MiB` free | `pp16384` | **4739.0** (`4519, 4959`) | `+0.0%` | — | — | — | — |
| | | `tg conv` | **137.2** (`130.4, 144.1`) | `+2.2%`\* | `17.41` (`57.6`) | **`+5.4%`** | `15.33` / `36.07` | `81.5 → 89.4%` |
| | | `tg struct` | **300.4** (`298.0, 302.8`) | **`+8.4%`** | `25.85` (`38.7`) | **`+8.1%`** | `22.53` / `22.56` | `89.1 → 95.1%` |
| | | `tg prose` | **131.2** (`128.7, 133.6`) | `+2.5%`\* | `16.51` (`60.6`) | **`+5.2%`** | `14.73` / `33.41` | `84.6 → 90.5%` |
| `UD-Q6_K_XL` | `2132` + `3577` + `3628` = `9337` (`38%`) / `63.1 GiB` RAM, `132 MiB` free | `pp16384` | **3535.2** (`3428, 3643`) | `+0.3%` | — | — | — | — |
| | | `tg conv` | **114.4** (`116.5, 112.2`) | **`+10.4%`** | `20.74` (`48.2`) | **`+8.0%`** | `17.90` / `37.78` | `72.9 → 81.0%` |
| | | `tg struct` | **248.8** (`248.5, 249.2`) | **`+35.0%`** | `31.26` (`32.0`) | **`+34.4%`** | `26.63` / `26.73` | `78.2 → 89.9%` |
| | | `tg prose` | **109.1** (`107.7, 110.6`) | **`+5.6%`**\* | `19.20` (`52.1`) | **`+8.6%`** | `16.82` / `35.80` | `77.2 → 83.2%` |

\* Open-ended `conv`/`prose` acceptance shifted slightly lower (`Q4 conv 72.0→68.9%`, `Q4 prose 64.3→62.3%`, `Q6 prose dl 1.81→1.74`), so `passes/s` (`+5.2%..+8.6%`) is the cleaner speed readout.

### 3-GPU Peer — Unlocked `4080 SUPER` + Multi-Peer Adaptation, Async `rank_ahead` & Async `cudaGraphLaunch` (2026-12-24, commits `1ecef7544..0bef4ef5c`)

With `gpu_unlock` active on the RTX 4080 SUPER (`ad103_experimental=Y`, main bench box - its bus id that day was `0000:81:00.0`, and ids renumber, see The machine), four commits landed and were verified end-to-end:

1. **`1ecef7544` (`dec_moe_wait` 3+ GPU `--wait-stats` deadlock fix):** Added `DmPlan::peer_counts[1 + kDmMaxX]` and passed `xpeer_done0`/`xpeer_done1` into `dm_wait_kernel`/`dm_poll_tiers` so the `stats != nullptr` branch honors `skip_peer` (`trigger & 2`) and polls every active peer instead of deadlocking on layer 8.
2. **`99a2c84f0` (3+ GPU adaptation & cross-layer ranking):** Passed all peer tiers' residency (not only `peer.residency()`) into `rank_input()` and re-enabled cross-layer adaptation (`xq_across`) when `!xpeers.empty()`. Cut `--wait-stats` waits (`Q4 conv`: `3.21/2.87 → 2.00/1.86 ms/w`, `−36%`; `peer-late −42%`, `CPU-late −36%`; `struct B4-B6`: `1.27/1.70/2.01 → 0.71/0.94/1.09 ms/w`, `−45%`, `peer-late −56%`; `prose`: `1.94/1.43 → 1.31/1.18 ms/w`, `−26%`).
3. **`da91ccd75` (faster `SwapRanker::across` + overlapped `rank_ahead`):** Added `one_minus_pow`, Stage 1 `pairs` cap, `cand_used_`, and ran `rank_ahead` on `ba_thr` overlapped with drafts, eliminating the every-3rd-window `+0.6–0.83 ms` spike (`struct gap`: Q4 `2.44 → 2.15 ms/w`, Q6 `2.36 → 2.14 ms/w`).
4. **`0bef4ef5c` (async `cudaGraphLaunch` on `launch_thr_`):** Moved synchronous `cudaGraphLaunch` onto `launch_thr_` to eliminate the `L0` host-arrival stall: `L0 imm` dropped **`100.0% → 0.0%`** across all 18/18 blocks (3,600 windows) on both packs; `L0 CPU-late` dropped Q4 `conv 214.1/159.6 → 40.3/28.9 µs` (`−81%/−82%`), Q4 `prose 202.1/179.3 → 47.4/25.6 µs` (`−77%/−86%`), Q4 `struct 6.8/15.3/28.1 → 0.9/0.6/0.8 µs`, Q6 `conv 532/546 → 329.5/379.0 µs` (`−38%/−31%`), Q6 `prose 334/230 → 200.4/113.5 µs` (`−40%/−51%`), Q6 `struct 54.6/82/67 → 8.7/15.5/9.9 µs` (`−81%..−85%`).

Command (`-r 2`, `--seed 7`, `--gpu 1,0,2 --gpu-mode peer --kv int8 --max-context 204800`, `0` SSD spills, logs `/tmp/bench_3gpu_l0fix_q{4,6}`; `pp16384` not re-run in `l0fix`, last measured on `99a2c84f0` Q6 at `3523 tok/s` = `3400/3646`):

| pack | placement (main + peer1 + peer2 = GPU / RAM) | fixture | 3-GPU tok/s (`r1, r2`) | vs 2-GPU tok/s | 3-GPU ms/w (`p/s`) | vs 2-GPU `p/s` | `ver / gap / T8` (ms) | hit % (`r1, r2`) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `UD-Q4_K_XL` | `3072` (`8.94 GiB`) + `5099` (`14.90 GiB`) + `5170` (`15.08 GiB`) = `13341` (`54%`) / `32.8 GiB` RAM, `130 MiB` free | `tg conv` | **147.7** (`149.6, 145.7`) | **`+9.9%`** | `16.39` (`61.0`) | **`+11.7%`** | `15.42 / 0.97 / —` | `90.4%` (`91.8, 88.9`) |
| | | `tg struct` | **309.5** (`307.3, 311.6`) | **`+11.7%`** | `24.64` (`40.6`) | **`+13.4%`** | `22.49 / 2.15 / 22.51` | `95.7%` (`95.6, 95.7`) |
| | | `tg prose` | **130.6** (`129.3, 131.9`) | `+2.1%`\* | `15.84` (`63.2`) | **`+9.6%`** | `14.92 / 0.92 / —` | `91.0%` (`91.1, 90.9`) |
| `UD-Q6_K_XL` | `2132` (`8.83 GiB`) + `3580` (`14.83 GiB`) + `3626` (`15.02 GiB`) = `9338` (`38%`) / `63.1 GiB` RAM, `132 MiB` free | `pp16384`† | **3523** (`3400, 3646`) | `−0.1%` | — | — | — | — |
| | | `tg conv` | **118.1** (`124.5, 111.7`) | **`+14.0%`**\* | `18.39` (`54.5`) | **`+21.8%`** | `17.53 / 0.86 / —` | `83.1%` (`83.2, 82.9`) |
| | | `tg struct` | **258.4** (`259.2, 257.5`) | **`+40.2%`** | `29.72` (`33.7`) | **`+41.6%`** | `27.57 / 2.14 / 27.56` | `90.7%` (`90.8, 90.5`) |
| | | `tg prose` | **117.9** (`119.0, 116.7`) | **`+14.1%`** | `18.46` (`54.2`) | **`+12.9%`** | `17.57 / 0.90 / —` | `84.6%` (`84.6, 84.5`) |

- `r1, r2` `tok/s` are from `engine.log` (`basalt serve: prompt ... generated in ...`); `ms/w`, `p/s`, `ver`, `gap`, `T8` are from `draft.log` (with checkpoint-split `struct r1` segments recombined).
- \* Sampling variance: `Q4 prose` acceptance dropped to `59.5%` (`60.2, 58.9%`, `dl 1.90` vs 2-GPU `64.3%`), and `Q6 conv r2` sampled shorter draft chains (`dl 1.55`, `869` tok vs `r1` `dl 2.04`, `1090` tok); `passes/s` (`+9.6%` Q4 prose, `+21.8%` Q6 conv) reflects the underlying decode speed.
- † `pp16384` (`prompt 16676 tokens`) measured on `99a2c84f0` (`/tmp/bench_3gpu_adapt_q6`); `da91ccd75` and `0bef4ef5c` do not touch prefill. Note: only the `basalt` target was rebuilt, so `basalt-bench` still prints stale `build 8289328664`.
- **Verification on `0bef4ef5c` (temporary `L0/L1` probe removed before commit):** `tools/check_stderr_logging.sh` ok, `tools/check_cu_includes.sh` exit 0, `ctest -R "qwen4exp_tier_rank_test|peer_reassign_test"` 2/2 PASS (`0.38 s`, `0.79 s`), `0` runtime errors/warnings/timeouts/reassign failures across all 4 `l0fix` logs (only the two standard non-AVX-512 / prefill-gemm startup notices).

### 3-GPU Peer — L3/CCX `ExpertPool`, Adaptive Mixed-Pack `CpuWarm`, and Cross-Layer Peer Adaptation (2026-12-24, commits `14bfdac75..c08975db3`)

Four commits targeting `CPU-late` and `peer-late` stalls on `UD-Q6_K_XL` and `UD-Q4_K_XL`:

1. **`14bfdac75` (L3/CCX-grouped `ExpertPool` `mode_ = 9`):** Enabled `mode_ = 9` inside `ExpertPool::run_split_multi_native_locked` (extracted `begin_grouped_batch`) and called `split_by_groups(cpu_l3_groups())` in `qwen4exp` (`resident_plan.cpp`, logged `expert pool pinned to 4 L3 groups`). `pool_native_test --bench` L3-warm throughput (`Q6_K/Q8_0`): `15×2` `1761.2 → 943.8 µs` (`37.7 → 70.4 GB/s`), `15×8` `1979.7 → 1174.2 µs` (`33.6 → 56.6 GB/s`).
2. **`647507ab9` (Mixed-pack CCX-aligned `CpuWarm`):** Replaced `f.bytes == lay.fmt[0].bytes && f.down_off == lay.fmt[0].down_off` with `!any_per_expert` + per-layer `fmts`, added `xres[kDmMaxX]` filtering for 3+ GPUs, and upgraded to per-CCX 64 KiB `Span` lists in compute order (`gate -> up -> down` via `ExpertPool::group_rows`, `kMaxWarm = 4`).
3. **`b0e0c025b` (Class-safe cross-layer `PeerExperts::adapt`):** Extended `PeerExperts::adapt(..., prof_rank, across)` with exact `blob_bytes` classes (isolating per-expert layers and `L2` 5.22 MB), `Evict::lout` for cross-layer exclusive mode, `prof_rank` tiebreak, hysteresis bar `vict.u < 0.0f ? 2.0f : vict.u * 1.25f + 1.5f`, and per-layer `layer_u[t][l] / bw[t]` miss partitioning across multiple peer GPUs in `Engine::adapt_peers`.
4. **`c08975db3` (Doorbell-stop & duty-gated `CpuWarm`):** Stopped `warm_pool_->idle_stop()` immediately upon doorbell arrival in `execution.cpp` (eliminating `plan`/`actq` contention: greedy `dispatch plan 0.170/0.142 → 0.139 ms/r`, `actq 0.373/0.304 → 0.296 ms/r`), added inner-loop `stop` checks in `warm_logits`, and gated per-layer warming + `max_warm` budget by per-layer CPU duty (`kDutyOn = 0.26`, `kDutyOff = 0.20`) and distinct CPU-miss EWMA (`kMinMisses = 0.5`, `kEmaAlpha = 0.25`). Eliminated the `CpuWarm` contention regression on `T=8` low-CPU-miss workloads (`Q4 struct` 1-rep isolation: `base 24.625 → s1 24.560 → s2 25.133 → s3 24.799 → s3v2 24.360 ms/w`).

**Per-stage Q6 4-arm ABBA (`s1_abba`, `s2_abba`, `s3_abba`, `-r 2 --seed 7`, `ms/w` / `passes/s` / `tok/s` / `hit%`):**
- Stage 1 (`feece3bf3 → 14bfdac75`): `conv` `18.891→18.921 (+0.16%)` / `53.04→52.86` / `120.4→126.2`; `struct` `29.894→29.581 (−1.05%)` / `33.45→33.81` / `256.6→259.9`; `prose` `18.285→18.044 (−1.32%)` / `54.69→55.43` / `116.7→119.8`.
- Stage 2 (`14bfdac75 → 647507ab9` `w4`, before `c08975db3`): `conv` `18.825→18.665 (−0.85%)` / `121.5→128.6`; `struct` `29.679→29.764 (+0.28%)` / `259.0→257.7`; `prose` `18.115→17.895 (−1.22%)` / `118.8→120.7`.
- Stage 3 (`647507ab9 → b0e0c025b`): `conv` `18.354→18.084 (−1.47%)` / `124.3→127.9` (`hit 81.3→83.2%`); `struct` `29.781→29.379 (−1.35%)` / `257.8→260.4` (`hit 90.8→91.4%`); `prose` `17.868→17.698 (−0.95%)` / `119.5→122.4` (`hit 84.5→85.2%`).

**Final cumulative 4-arm ABBA (`feece3bf3` vs `c08975db3`):**
- Hardware: AMD EPYC 7443 (24 cores, 4 CCXs × 32 MiB L3, 8-ch DDR4 `109.3 GB/s`), RTX 4080 SUPER (`320 W`, `gpu_unlock`) + `2×` RTX 5060 Ti (`180 W` each), `--gpu 1,0,2 --gpu-mode peer --kv int8 --max-context 204800`, `--expert-profile data/profiles/qwen4exp-48x512.prof`, `-t conv,struct,prose -r 2 --seed 7`, `A1, B1, B2, A2`, `0` SSD spills, `0` runtime errors/warnings across all logs (`/tmp/final_q{4,6}_*`, `/tmp/final_pp_q{4,6}_*`).

| pack | placement (main + peer1 + peer2 = GPU / RAM) | fixture | `tok/s` (A → B, delta) | `ms/w` (A → B, delta) | `p/s` (A → B, delta) | `ver / gap / T8` (ms) | hit % (A → B) |
|---|---|---|---|---|---|---|---|
| `UD-Q6_K_XL` | `2132` + `3580` + `3626` = `9338` / `63.1 GiB` RAM | `pp16384` | `3502.3` (`3432, 3573`) → **`3514.4`** (`3451, 3578`, `+0.35%`) | — | — | — | — |
| | | `tg conv`\* | `123.7` → **`125.4`** (`+1.35%`) | `19.138` → **`17.914`** (**`−6.40%`**) | `52.34` → **`55.84`** (**`+6.70%`**) | `18.20/0.94/35.79` → **`16.99/0.93/32.19`** (`T8 −10.05%`) | `81.4 → 82.9%` |
| | | `tg struct` | `257.4` → **`263.3`** (**`+2.30%`**) | `29.784` → **`29.048`** (**`−2.47%`**) | `33.58` → **`34.43`** (**`+2.53%`**) | `27.61/2.18/27.55` → **`26.88/2.17/26.84`** (`T8 −2.58%`) | `90.7 → 91.3%` |
| | | `tg prose` | `117.6` → **`121.5`** (**`+3.32%`**) | `18.234` → **`17.620`** (**`−3.37%`**) | `54.84` → **`56.76`** (**`+3.49%`**) | `17.33/0.90/34.87` → **`16.70/0.92/29.91`** (`T8 −14.24%`) | `84.9 → 85.5%` |
| `UD-Q4_K_XL` | `3072` + `5108` + `5160` = `13340` / `32.8 GiB` RAM | `pp16384` | `4713.8` (`4572, 4856`) → **`4711.1`** (`4549, 4874`, `−0.06%`) | — | — | — | — |
| | | `tg conv` | `150.8` → **`151.2`** (`+0.28%`) | `16.712` → **`16.517`** (**`−1.17%`**) | `59.90` → **`60.55`** (**`+1.08%`**) | `15.69/1.02/25.81` → **`15.50/1.02/24.82`** (`T8 −3.86%`) | `90.3 → 89.9%` |
| | | `tg struct` | `308.0` → **`313.4`** (**`+1.74%`**) | `24.639` → **`24.300`** (**`−1.37%`**) | `40.59` → **`41.15`** (**`+1.39%`**) | `22.48/2.16/22.49` → **`22.16/2.14/22.19`** (`T8 −1.34%`) | `95.7 → 96.5%` |
| | | `tg prose` | `135.1` → **`136.6`** (`+1.11%`) | `16.097` → **`15.822`** (**`−1.71%`**) | `62.13` → **`63.21`** (**`+1.74%`**) | `15.14/0.96/25.50` → **`14.88/0.95/25.55`** | `91.0 → 90.7%` |

- `UD-Q6_K_XL` `ver` improved at every window width `T=1..8` (`−2.40%` to `−7.78%`); `UD-Q4_K_XL` `ver` improved at every width `T=1..8` (`−1.10%` to `−4.91%`). `gap` stayed flat (`−0.020..+0.013 ms/w`).
- **Wait-stats (`--wait-stats -r 1`, `/tmp/final_q{4,6}ws_{A,B}`):**
  - `UD-Q6_K_XL`: `CPU-late` `conv` `4.629/3.922 → 2.860/1.872 ms/w` (`−38%/−52%`), `struct` `1.994/2.603/3.228 → 0.885/1.497/2.026 ms/w` (`−56%/−43%/−37%`), `prose` `2.534/1.807 → 1.871/1.122 ms/w` (`−26%/−38%`); `peer-late` `conv` `1.504/1.579 → 1.239/0.963` (`−18%/−39%`), `struct` `1.674/1.972/2.256 → 1.380/1.723/2.046` (`−18%/−13%/−9%`), `prose` `1.026/0.838 → 0.855/0.736` (`−17%/−12%`).
  - `UD-Q4_K_XL`: `CPU-late` `conv` `1.478/1.442 → 0.993/0.992 ms/w` (`−33%/−31%`), `struct` `0.237/0.336/0.398 → 0.117/0.118/0.127 ms/w` (`−51%/−65%/−68%`), `prose` `0.820/0.663 → 0.809/0.590 ms/w` (`−1%/−11%`); `peer-late` `conv` `0.864/0.653 → 0.736/0.569` (`−15%/−13%`), `struct` `0.516/0.712/0.891 → 0.198/0.262/0.344` (`−62%/−63%/−61%`), `prose`† `0.494/0.360 → 0.570/0.367`.
- \* `Q6 conv` `tok/s` rose `+1.35%` while `p/s` rose `+6.70%` because sampled `meanT` shifted `2.992 → 2.918`.
- † Minor single-rep variance in `final_q4ws_B` `prose` block 0 (`peer-late 0.494 → 0.570 ms/w`); in the 4-arm ABBA `Q4 prose` improved `ms/w −1.71%` (`+1.74% p/s`).
- **Verification:** `tools/check_stderr_logging.sh`, `tools/check_cu_includes.sh`, `tools/check_model_layering.sh` PASS; `ctest -R "^(peer_reassign_test|qwen4exp_tier_rank_test|pool_native_test|qwen4exp_cpu_warm_test)$"` 4/4 PASS (`0.78 s`, `0.38 s`, `24.73 s`, `0.06 s`); 64-tok greedy check on `UD-Q6_K_XL` (`--max-context 8192 --expert-cache 1200 --greedy --reproducible --adapt-swaps 0 --peer-adapt-swaps 0`) matched identically on tokens, window sizes, drafts, and accepted/round (`pool multi 108.4 → 126.3 GB/s`, `decode 57.33 → 64.08 tok/s`).

## Multi-peer MMQ prefill with BF16 host reduction (`perf/qwen4exp-multi-peer-prefill`, `5015d13b2`, 2026-12-27)

On mixed-architecture rigs (`sm_89` main + `sm_120` peers), `prompt split` is off and `main` only ran peer GPU 1 on routed-only chunks (`T <= 2559`), leaving all 3 peer GPUs idle on large prompt chunks while CUDA0 re-streamed ~44 GiB of peer-resident experts from RAM over a single PCIe link (`pp16384` `~3435 tok/s`, constrained `--prefill 6656` `~1529 tok/s`).

### Architecture & optimizations (`5015d13b2`)
- **Shared `PeerShare` extensions (`peer_share.hpp`, `peer_share.cpp`):** Added `Dims::shared_input`, `SharedInput { hxq, hw, ev_xq }`, `input_done_event()`, `acc_out_event()`, and `Reduce::host_acc_bf16` (peer accumulates in full FP32 `d_acc`, converts each slice via `f32_to_bf16_bulk` into double-buffered `m.out[si & 1]` waiting on `ev_out[ob]` only for `si >= 2`, and DMAs 2 B/elem to caller-owned portable pinned memory with per-slice events).
- **`qwen4exp` `MultiPeerPrefill` (`peer.hpp`, `peer.cpp`, `peer_plan.hpp`, `stream.cpp`, `routing.cpp`, `peer_experts.cpp`, `combine.cpp`):**
  - Connects all peer GPUs (`kPeerMaxTokens = 20480`, `kPeerLaunchExperts = 6`, `kPeerStageBufs = 3`, `kPeerLaunchRows = 2048`, `kPeerReduceSlice = 2048`) across MMQ chunks (gated off on `fused_layout`, `fp4_every_layer`, `mx8_any`).
  - Broadcasts layer activations and routing weights once (`start_peer_bcast`) right after `route()` to overlap with `shared_expert`.
  - Pure testable `plan_multi_peer_layer` splits pinned-RAM experts across all 4 PCIe links using per-layer GDN/QSA pre-MoE lead times (`3.3e5 / 4.6e5` SM-cycles/tok calibrated from `nsys`), capping peer prestage by `main_lead_s`, serializing `t_act_h2d` ahead of `max(ram_h2d_t, rows / rate)`, and pricing `copy_from_mapped` upload at `0.55 * link0`.
  - `order_peer_experts` interleaves contiguous `group_size = 6` blocks so pure-home groups batch via `mmq::gather_native_group` and pure-RAM groups do pure DMA H2D.
  - Persistent `HostReducer` (`min(16, max(4, hw/2))` threads) performs pipelined per-slice FP32 accumulation with runtime-dispatched `__attribute__((target("avx2")))` (`add_range_bf16_avx2`, avoiding scalar fallback when `model_qwen4exp_prefill` compiles without `-mavx2`), uploading finished BF16 slices over `s_upload` to CUDA0's `Dm` tail; `moe_combine_acc_kernel` starts FP32 sum from `bfv(peer_acc_bf16[i])` and skips negative slots.
  - Preloads peer MMQ kernels and reserves `peer_bytes(chunk, dev)` (~`361 MiB`/peer at `T=16384`) on every peer card consistently across `cache_size.cpp`, `resident_plan.cpp`, `memory_plan.cpp`, and `serve/prompt.cpp`.

### `nsys` hardware-limit breakdown (`pp16384`, `16669` tokens, RTX 4080 SUPER + 3× RTX 5060 Ti)
- Measured non-expert floor on `pp16384`: **`2238 ms`** (`1402 ms` `dev=0` pre-MoE compute `29.2 ms/L` + `400 ms` PLE NVMe read + `345 ms` borrowed-cache refill + `91 ms` `moe_combine`).
- Switching peer accumulator transport from FP32 to BF16:
  - Peer D2H (`st=92/96/100`): `12.4 → 6.1–6.4 ms/L` (**2.0×**)
  - Main-card `st=89` H2D bandwidth: `20.8 → 24.2 GB/s` (`53.5 → 43.3 ms/L`)
  - Main-card `st=103` `copy_from_mapped` GPU time: `12.34 → 4.95 ms/L` (**2.5×**)
- Fixing the runtime AVX2 dispatch in `peer.cpp` eliminated the `~3.13 ms/slice × 8 = 25 ms/L` scalar CPU stall observed in the intermediate `v3` trace (`/tmp/qwen-mp-v3.sqlite`, `pp16384` `3717 → 4512 tok/s`, `pp65536` `4088 → 5105 tok/s`).

### 4-arm ABBA (`Qwen3.8-FN-UD-Q6_K_XL.basalt`, 4-GPU peer, EPYC 7443)
Baseline **A** = `7c65450ecb` (`main`), Candidate **B** = `5015d13b2d` (`perf/qwen4exp-multi-peer-prefill`), order `A1, B1, B2, A2`, `--gpu 1,0,2,3 --gpu-mode peer --kv int8 --max-context 204800 --seed 7`, `0.0 GiB` SSD spill and 0 runtime errors/warnings across all 8 arms (logs `/tmp/qwen-mp-abba/{A1,B1,B2,A2,6656_A1,6656_B1,6656_B2,6656_A2}`).

| benchmark | A1 | B1 | B2 | A2 | Mean A | Mean B | Delta (B vs A) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`pp16384` (auto, chunk `16896`)** | `3442.0` (`4845 ms`) | `4484.4` (`3719 ms`) | `4549.7` (`3665 ms`) | `3427.8` (`4865 ms`) | `3434.9` (`4855 ms`) | **`4517.1`** (`3692 ms`) | **`+31.5%` (`−1163 ms`)** |
| **`pp65536` (auto, chunk `13568`)** | `3195.7` (`20846 ms`) | `5094.2` (`13077 ms`) | `5094.2` (`13077 ms`) | `3200.2` (`20817 ms`) | `3198.0` (`20832 ms`) | **`5094.2`** (`13077 ms`) | **`+59.3%` (`−7755 ms`)** |
| **`pp16384` (`--prefill 6656`, chunk `5632`)** | `1532.2` (`10884 ms`) | `3060.7` (`5449 ms`) | `3031.0` (`5502 ms`) | `1525.1` (`10935 ms`) | `1528.7` (`10910 ms`) | **`3045.9`** (`5476 ms`) | **`+99.2%` (`1.99×`)** |
| `tg struct` (`7230` tok, `temp=0`) | `289.4` (`24980 ms`) | `288.0` (`25106 ms`) | `288.1` (`25092 ms`) | `287.3` (`25166 ms`) | `288.4` (`25073 ms`) | `288.1` (`25099 ms`) | **`−0.10%` (flat)** |
| `tg conv` (sampled)\* | `136.4` (`1077` tok) | `130.7` (`898` tok) | `134.3` (`994` tok) | `136.6` (`1073` tok) | `136.5` | `132.5` | `−2.9%`\* |
| `tg prose` (sampled)\* | `127.2` (`1200` tok) | `125.3` (`1107` tok) | `124.9` (`1200` tok) | `128.4` (`1116` tok) | `127.8` | `125.1` | `−2.1%`\* |

\* Notes: A1 had a cold first-request `p=38` prompt (`2058 ms` vs `174–180 ms` in A2/B1/B2). Peer decode slots dropped ~1.0% on peers 2–3 (`3625–3627 → 3510–3515`) to hold the `~361 MiB` prefill buffers; deterministic `tg struct` remained flat (`−0.10%`), while open-ended sampled `conv`/`prose` varied in length (`conv`: `1077/1073 → 898/994`, `prose`: `1200/1116 → 1107/1200`).

### Parity & tests
- **2-GPU `peer_share_parity` (`CUDA_VISIBLE_DEVICES=1,0`):** PASS (`shared_input+host_acc: max abs 4.79e-07, max rel 3.11e-07`; `shared_input+host_acc_bf16: max abs 0.00781, max rel 0.00385`).
- **Greedy 32-token parity (`A = 7c65450ec` vs `B = 5015d13b2`, `--adapt-swaps 0 --peer-adapt-swaps 0 --reproducible`):**
  - `p512` (routed-only): **3/3 exact matches** (`[5793, 9830, 248046]`), prefill **`264.3 → 756.3 tok/s` (`2.86×`)**.
  - `p16384` (full 32-token continuation, ending on `struct.ids`): **25/32 exact matches** (`first_diff=25` from BF16 `peer_acc` rounding and 4-GPU accumulation order), prefill **`3676.0 → 5104.5 tok/s`** (`+38.9%` on `16294` tok) and **`2934.0 → 4352.4 tok/s`** (`+48.3%` on `16383` tok).
  - **No Qwen3.8 `.kld` reference file exists on disk** (`/mnt/2TB/Basalt`, `data/`), so KLD-100 is not claimed.
- **Test suites:** Hygiene scripts (`check_stderr_logging.sh`, `check_cu_includes.sh`, `check_model_layering.sh`) PASS; **13/13** targeted CPU/unit tests PASS (`qwen4exp_peer_plan_test`, `qwen4exp_peer_deal_test`, `qwen4exp_tier_rank_test`, `qwen4exp_late_sizes_test`, `prefill_plan_test`, `prefill_pinned_copy_test`, `peer_take_test`, `share_rates_test`, `model_layering`, `layout_check_test`, `multi_gpu_test`, `memory_plan_test`, `chunk_plan_test`); **2/2** 2-GPU peer tests PASS (`peer_reassign_test`, `peer_share_parity`); **3/3** `sm_89` parity tests PASS (`hc_fused_parity`, `mid_chain_parity`, `mid_chain_hold`).
