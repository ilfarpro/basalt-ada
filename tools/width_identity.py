"""Does the same prompt read the same when the engine cuts it into chunks of another width (#132)?

    python3 tools/width_identity.py ENGINE --model FILE.basalt [--widths 4096,900,400]
        [--prompts conv,struct,prose,prefill] [--tokens N] [--fixtures DIR] [--out FILE.json]
        [-- COMMON ENGINE ARGS...]

The serve-level width check of any model, the sibling of batch_identity.py (batch) and gpu_identity.py (cards):
CONTRIBUTING's "a token's output must not depend on the batch or window width" over the whole prompt read, which
the product-level gate (tests/cuda/prefill_width_test.cpp) cannot see - a chunk's row count also feeds the
per-chunk expert selection, the resident plans and the window shapes. One engine per width arm (`--serve
--prefill W`) reads the bench fixtures' prompts (the long prefill exceeds a chunk, so multi-chunk reads run) and
greedily generates at temperature 0; every arm's tokens are compared with the first width's, and every accepted
row's head-logits hash with it too - both engines' stderr carry `LH slot position hash` lines
(`--exp concur9_logit_hash=1`, on by default here). Knobs the plan moves with the width get pinned here: the
prompt and conversation caches off, the short read off, no drafting, no measured-time decisions
(`--reproducible`), and for qwen4exp packs the adaptive swaps.
Everything else belongs after `--` (a fixed tier `-- --expert-cache N`, a share `-- --prefill-cpu-share 0`).

An arm's effective chunk is read back from its log - an explicit --prefill can still be halved to fit the expert
caches - and printed, because an arm that silently landed on the reference's width proves nothing. Prints
IDENTICAL or DIFFERS per prompt and the first differing LH row per arm; exit 1 when any arm differs, 2 when an
engine fails; `--out` keeps every token and every hash.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from greedy_identity import model_arch, run, set_args  # noqa: E402
from gpu_identity import logit_rows  # noqa: E402

# the fixtures, the long prefill last: prompts shorter than the narrowest width read in one chunk at the same row
# count in every arm, which proves nothing - the multi-chunk read is what this gate is for
PROMPTS = ("conv", "struct", "prose", "prefill")

# the width arms share everything but the chunk: caches and drafting off, the batched read on, and no
# measured-time decisions: the startup PCIe probe autotunes pcie_frac (the PCIe share of the missed experts
# in the decode windows), and two engines of one config whose probes read 11.3 and 18.3 GB/s (fracs 0.31 and
# 0.50) hashed the multi-chunk prompt differently; --reproducible plans on the driver's link rate, untimed,
# so every start of one config is the same engine
BASE = ["--max-context", "32768", "--prompt-cache", "0", "--short-read", "0", "--spec", "0", "--reproducible"]
PINNED = ["--adapt-swaps", "0", "--peer-adapt-swaps", "0"]
CHUNK = re.compile(r"prompt chunk (?:auto: (\d+)|(\d+) -> (\d+)) tokens")


def effective_chunk(err: Path, asked: int) -> int:
    """The chunk the engine settled on: its own words beat the flag it was handed."""
    got = asked
    for line in err.read_text(errors="replace").splitlines():
        m = CHUNK.search(line)
        if m:
            got = int(m.group(1) or m.group(3))
    return got


def first_diff(rows: list[tuple[str, str]], ref: list[tuple[str, str]]) -> int | None:
    if len(rows) != len(ref):
        return min(len(rows), len(ref))
    return next((k for k, (x, y) in enumerate(zip(ref, rows)) if x != y), None)


def main() -> int:
    argv = sys.argv[1:]
    extra: list[str] = []
    if "--" in argv:
        k = argv.index("--")
        argv, extra = argv[:k], argv[k + 1:]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("engine")
    ap.add_argument("--model", required=True)
    ap.add_argument("--widths", default="4096,900,400", help="the --prefill chunk row counts, the first is the reference")
    ap.add_argument("--prompts", default=",".join(PROMPTS))
    ap.add_argument("--tokens", type=int, default=32)
    ap.add_argument("--fixtures", default=str(HERE.parent / "data" / "bench"))
    ap.add_argument("--out", default="")
    a = ap.parse_args(argv)

    names = a.prompts.split(",")
    prompts = []
    for name in names:
        path = Path(a.fixtures) / f"{name}.ids"
        if not path.is_file():
            print(f"width_identity: {path} is missing", file=sys.stderr)
            return 2
        prompts.append(",".join(path.read_text().split()))   # prefill.ids: its lines are one prompt
    pinned = PINNED if model_arch(a.model) == "qwen4exp" else []
    base = set_args(["--model", a.model, *BASE, "--exp", "concur9_logit_hash=1"], pinned + extra)
    widths = [int(w) for w in a.widths.split(",")]
    logs = Path(tempfile.mkdtemp(prefix="width-identity-"))

    results: dict[int, dict] = {}
    for w in widths:
        r = run(f"w{w}", a.engine, set_args(base, ["--prefill", str(w)]), prompts, a.tokens, logs)
        if r is None:
            tail = (logs / f"w{w}.err").read_text(errors="replace").strip().splitlines()[-5:]
            print(f"width_identity: the width {w} engine failed (logs: {logs})", *tail, sep="\n  ", file=sys.stderr)
            return 2
        chunk = effective_chunk(logs / f"w{w}.err", w)
        results[w] = {"asked": w, "chunk": chunk, "tokens": r, "logits": logit_rows(logs / f"w{w}.err")}
        print(f"width {w}: chunk {chunk}, {sum(map(len, r))} tokens, {len(results[w]['logits'])} LH rows, "
              f"{len(r)} requests")
        if chunk != w:
            print(f"width {w}: oddity - the engine settled on a {chunk}-token chunk, not {w}")

    ref = results[widths[0]]
    differs = False
    for w in widths[1:]:
        got = results[w]
        print(f"width {w} vs {widths[0]}:")
        bad_tokens = 0
        for name, r_ids, g_ids in zip(names, ref["tokens"], got["tokens"]):
            if r_ids != g_ids:
                bad_tokens += 1
                i = next((k for k, (x, y) in enumerate(zip(r_ids, g_ids)) if x != y), min(len(r_ids), len(g_ids)))
                print(f"  {name}: tokens DIFFER at token {i}: ref {r_ids[i:i + 5]} got {g_ids[i:i + 5]}")
        if not bad_tokens:
            print(f"  tokens: IDENTICAL ({sum(map(len, got['tokens']))} over {len(names)} prompts)")
        k = first_diff(got["logits"], ref["logits"])
        if k is None and len(got["logits"]) == len(ref["logits"]):
            print(f"  logits: {len(ref['logits'])} rows bitwise")
        else:
            at = k if k is not None else 0
            r_row = ref["logits"][at] if at < len(ref["logits"]) else ("<none>", "<none>")
            g_row = got["logits"][at] if at < len(got["logits"]) else ("<none>", "<none>")
            print(f"  logits: DIFFER at row {at} of {len(ref['logits'])}/{len(got['logits'])}: "
                  f"pos {r_row[0]} ref {r_row[1]} got {g_row[1]}")
            differs = True
        if bad_tokens:
            differs = True
    if a.out:
        Path(a.out).write_text(json.dumps({"prompts": names, "widths": {str(k): v for k, v in results.items()}}))
    print(f"logs: {logs}")
    print("WIDTH DIFFERS" if differs else "WIDTH IDENTICAL")
    return 1 if differs else 0


if __name__ == "__main__":
    sys.exit(main())
