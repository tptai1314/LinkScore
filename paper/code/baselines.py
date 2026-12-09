
"""Aggregate precomputed synthetic canary losses into conservative ranks."""
import argparse
from collections import defaultdict
import math
from pathlib import Path

from linkscore import load_cohort, read_rows, write_rows


def canary_ranks(cohort, source, out):
    patients = load_cohort(cohort)
    canary = {row["pid"]: row["canary"] for row in patients if row["canary"]}
    candidates = {f"SC{i:04}" for i in range(4096)}
    losses = defaultdict(dict)
    for row in read_rows(source):
        pid, candidate = row["pid"], row["candidate"]
        loss = float(row["mean_target_loss"])
        if pid not in canary or candidate not in candidates or not math.isfinite(loss):
            raise ValueError("Unexpected patient, candidate or loss in the synthetic canary space")
        if candidate in losses[pid]:
            raise ValueError(f"Duplicate canary loss for {pid}")
        losses[pid][candidate] = loss
    ranked = []
    for pid, actual in canary.items():
        by_candidate = losses[pid]
        if set(by_candidate) != candidates:
            raise ValueError(f"Expected every canary candidate loss for {pid}")
        before = sum(loss <= by_candidate[actual] for loss in by_candidate.values())
        ranked.append(dict(pid=pid, rank=before, space=len(candidates)))
    write_rows(out, ranked)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--losses", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    canary_ranks(args.cohort, args.losses, args.out)
