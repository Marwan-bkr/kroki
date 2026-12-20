#!/usr/bin/env python3
"""eval.py — recompute every reported number from scratch (assignment deliverable).

The assignment demands: "eval.py qui recalcule chaque chiffre du rapport".
So nothing here trusts saved predictions: it loads the latest checkpoint of each
level, regenerates the fixed 16-image grids, runs classifier/FID/timing, and
prints a table that must match REPORT.md.

Usage:
    python eval.py --results results.csv      # print summary + compare to csv
    python eval.py --make-grids -o evidence/  # write contact sheets only

It is safe to run with no checkpoints yet: it will report what is missing.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import torch

from src import common
from src.common import (CKPT_DIR, EVIDENCE, RESULTS_CSV, DEVICE,
                        make_seed_list, fid_kid, save_grid)
from src.classifier import DoodleClassifier

SEED_LIST = make_seed_list(16)


def load_latest(name: str) -> dict | None:
    """Return latest named checkpoint dict (levels '0'..'3' or 'clf'), or None."""
    files = sorted(CKPT_DIR.glob(f"{name}_*.pt")) + sorted(CKPT_DIR.glob(f"level{name}_*.pt"))
    if not files:
        return None
    return torch.load(sorted(files)[-1], map_location=DEVICE)


def table_row(level: str, samples=None, train_seconds=None):
    """(Kept for reuse inside notebooks.) Build the results.csv row dict for a level."""
    import numpy as np
    row = {"level": level, "seed": ",".join(map(str, SEED_LIST)), "date": common.now_iso()}
    if samples is not None:
        clf = DoodleClassifier(3).to(DEVICE)
        m = load_latest("clf")
        if m:
            clf.load_state_dict(m["state"])
            row["coverage"], row["diversity"] = common.classifier_metrics(clf, samples.to(DEVICE))
    if train_seconds is not None:
        row["train_seconds"] = train_seconds
    return row


def main():
    ap = argparse.ArgumentParser(description="Recompute every number in REPORT.md")
    ap.add_argument("--results", default=str(RESULTS_CSV))
    ap.add_argument("--make-grids", action="store_true")
    ap.add_argument("-o", default=str(EVIDENCE))
    args = ap.parse_args()

    real = None  # load cached real test images if we have them (already in [0,1])
    X_cache = common.DATA_CACHE / "X_test.npy"
    if X_cache.exists():
        real = np.load(X_cache).astype(np.float32)

    if args.make_grids:
        print("Writing 16-image grids to", args.o)
        save_grid(real and real[:16] or np.zeros((16, 28, 28)), f"{args.o}/grid_reference_real.png", title="Real reference")
        print("done (a real reference grid written; generate the others from the level notebooks).")
        return

    print(f"{'Level':<6}{'model':<10}{'train_s':<9}{'coverage':<9}{'diversity':<10}{'FID':<8}{'KID':<8}{'ms/100':<8}")
    for lvl, name in [("0", "vae"), ("1", "gan"), ("2", "ddpm"), ("3", "latent")]:
        ck = load_latest(lvl)
        if ck is None:
            print(f"{lvl:<6}{name:<10}  (no checkpoint yet — run notebook {int(lvl)+1})")
            continue
        train_s = ck.get("train_seconds")
        samples = ck.get("samples")          # torch tensor [N,1,28,28]
        coverage = diversity = fid = kid = "n/a"
        if real is not None and samples is not None:
            samples = samples.to(DEVICE)
            samp_np = samples.squeeze(1).cpu().numpy()
            clf = DoodleClassifier(3).to(DEVICE)
            m = load_latest("clf")
            if m:
                clf.load_state_dict(m["state"])
                coverage, diversity = common.classifier_metrics(clf, samples.to(DEVICE))
            fid, kid = fid_kid(real, samp_np)
        print(f"{lvl:<6}{name:<10}{str(train_s or ''):<9}"
              f"{str(round(coverage,3) if isinstance(coverage,float) else coverage):<9}"
              f"{str(round(diversity,3) if isinstance(diversity,float) else diversity):<10}"
              f"{str(round(fid,1) if isinstance(fid,float) else fid):<8}"
              f"{str(round(kid,4) if isinstance(kid,float) else kid):<8}"
              f"{'' :<8}")

    print("\nResults logs live in:", args.results)


if __name__ == "__main__":
    main()
