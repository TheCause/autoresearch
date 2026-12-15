"""
Keep/discard rule for autoresearch, aware of run-to-run noise.

The upstream loop keeps a change when one run beats the previous best.
But val_bpb moves between runs even with the same code: the training budget
is wall-clock, so the number of steps varies, and the init seed matters.
A gain smaller than that noise is a coin flip, and a greedy branch climbs it.

Rule used here (sequential, cheap first):
  1. The reference commit needs >= 3 runs and a noise floor (sigma) must exist,
     pooled from every commit with >= 2 runs in results.tsv.
  2. Candidate with 1 run: if it is not better than the reference mean,
     discard. Otherwise ask for 2 more seeds ("confirm").
  3. Candidate with >= 3 runs: keep only if
        ref_mean - cand_mean > z * sigma * sqrt(1/n_cand + 1/n_ref)
     (z = 2 by default), else discard.

Usage:
  python ar/decide.py                 # candidate HEAD vs reference HEAD~1
  python ar/decide.py CAND REF        # explicit short hashes
  python ar/decide.py --noise         # report the noise floor only
Prints one line: ACTION and the numbers behind it.
"""

import argparse
import math
import os
import statistics
import subprocess
import sys
from dataclasses import dataclass

DEFAULT_RESULTS = os.environ.get("AR_RESULTS", "results.tsv")
MIN_REF_RUNS = 3
CONFIRM_SEEDS = 2


def read_groups(path, platform=None):
    """Return {commit: [val_bpb, ...]} for successful runs in results.tsv.

    With a wall-clock budget, runs only compare on one platform: rows are filtered
    on `platform`; if the file mixes platforms and none is given, refuse.
    """
    groups, seen = {}, set()
    with open(path) as f:
        header = f.readline().rstrip("\n").split("\t")
        col = {name: i for i, name in enumerate(header)}
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < len(header):
                continue
            if "platform" in col:
                seen.add(parts[col["platform"]])
                if platform and parts[col["platform"]] != platform:
                    continue
            if parts[col["status"]] != "ok":
                continue
            groups.setdefault(parts[col["commit"]], []).append(float(parts[col["val_bpb"]]))
    if not platform and len(seen) > 1:
        raise ValueError(f"results mix platforms {sorted(seen)}: pass --platform or set AR_PLATFORM")
    return groups


def pooled_sigma(groups):
    """Pooled standard deviation over every commit that has >= 2 runs."""
    ss, df = 0.0, 0
    for vals in groups.values():
        if len(vals) >= 2:
            mean = statistics.fmean(vals)
            ss += sum((v - mean) ** 2 for v in vals)
            df += len(vals) - 1
    if df == 0:
        return None
    return math.sqrt(ss / df)


@dataclass
class Verdict:
    action: str          # baseline | discard | confirm | keep
    reason: str
    gain: float = float("nan")       # ref_mean - cand_mean (positive = better)
    threshold: float = float("nan")  # minimum gain to keep
    more_seeds: int = 0


def verdict(ref_vals, cand_vals, sigma, z=2.0):
    if sigma is None:
        return Verdict("baseline", "no noise floor yet: run the reference on several seeds")
    if len(ref_vals) < MIN_REF_RUNS:
        return Verdict("baseline", f"reference has {len(ref_vals)} run(s), needs {MIN_REF_RUNS}")
    if not cand_vals:
        return Verdict("discard", "candidate has no successful run (crash)")
    ref_mean = statistics.fmean(ref_vals)
    cand_mean = statistics.fmean(cand_vals)
    gain = ref_mean - cand_mean
    n_c, n_r = len(cand_vals), len(ref_vals)
    threshold = z * sigma * math.sqrt(1 / n_c + 1 / n_r)
    if n_c == 1:
        if gain <= 0:
            return Verdict("discard", "single run not better than reference mean", gain, threshold)
        return Verdict("confirm", "single run looks better: confirm on more seeds",
                       gain, threshold, CONFIRM_SEEDS)
    if n_c < 1 + CONFIRM_SEEDS:
        missing = 1 + CONFIRM_SEEDS - n_c
        return Verdict("confirm", "confirmation incomplete", gain, threshold, missing)
    if gain > threshold:
        return Verdict("keep", "gain exceeds the noise threshold", gain, threshold)
    return Verdict("discard", "gain is within run-to-run noise", gain, threshold)


def _short(rev):
    out = subprocess.run(["git", "rev-parse", "--short=7", rev],
                         capture_output=True, text=True, check=True)
    return out.stdout.strip()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cand", nargs="?", help="candidate commit (default: HEAD)")
    p.add_argument("ref", nargs="?", help="reference commit (default: HEAD~1)")
    p.add_argument("--results", default=DEFAULT_RESULTS)
    p.add_argument("--platform", default=os.environ.get("AR_PLATFORM"))
    p.add_argument("--z", type=float, default=2.0)
    p.add_argument("--noise", action="store_true", help="only report the noise floor")
    a = p.parse_args(argv)

    groups = read_groups(a.results, a.platform)
    sigma = pooled_sigma(groups)
    if a.noise:
        df = sum(len(v) - 1 for v in groups.values() if len(v) >= 2)
        if sigma is None:
            print("NOISE unknown (no commit has 2+ runs yet)")
        else:
            mdg = a.z * sigma * math.sqrt(1 / 3 + 1 / 3)
            print(f"NOISE sigma={sigma:.6f} df={df} min_detectable_gain(3v3)={mdg:.6f}")
        return 0

    cand = a.cand or _short("HEAD")
    ref = a.ref or _short("HEAD~1")
    v = verdict(groups.get(ref, []), groups.get(cand, []), sigma, a.z)
    sig = "na" if sigma is None else f"{sigma:.6f}"
    print(f"{v.action.upper()} cand={cand} (n={len(groups.get(cand, []))}) ref={ref} "
          f"(n={len(groups.get(ref, []))}) gain={v.gain:.6f} threshold={v.threshold:.6f} "
          f"sigma={sig} more_seeds={v.more_seeds} | {v.reason}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
