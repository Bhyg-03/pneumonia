"""
02_split_kermany.py
====================
Phase 2 — Lock the data contract.

Reads:  data/kermany_processed/manifest.csv (from 01_verify_kermany.py)
Writes: data/kermany_processed/kermany_{train,val,test}.csv
        data/kermany_processed/class_map.json
        data/kermany_processed/split_summary.json

Splits manifest into 70/15/15 stratified by label, seed=42. Discards the
Kaggle-provided val/ and test/ splits (val has only 16 images total —
useless for early stopping).

CSV columns:
    filepath, label, split, source_split

class_map.json:
    {"NORMAL": 0, "PNEUMONIA_virus": 1, "PNEUMONIA_bacterial": 2}

Usage:
    python scripts/02_split_kermany.py
"""

from __future__ import annotations

import csv
import json
import sys
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
IN_DIR = PROJECT_ROOT / "data" / "kermany_processed"
MANIFEST = IN_DIR / "manifest.csv"

CLASS_MAP = {
    "NORMAL": 0,
    "PNEUMONIA_virus": 1,
    "PNEUMONIA_bacterial": 2,
}

SEED = 42
TRAIN_FRAC = 0.70
VAL_FRAC = 0.15
TEST_FRAC = 0.15

assert abs(TRAIN_FRAC + VAL_FRAC + TEST_FRAC - 1.0) < 1e-9


def stratified_split(rows: list[dict]) -> tuple[list[dict], list[dict], list[dict]]:
    """Manual stratified split (no sklearn dependency)."""
    import random

    by_label: dict[str, list[dict]] = {}
    for r in rows:
        by_label.setdefault(r["label"], []).append(r)

    rng = random.Random(SEED)
    train, val, test = [], [], []
    for label, group in by_label.items():
        shuffled = group[:]
        rng.shuffle(shuffled)
        n = len(shuffled)
        n_train = int(round(n * TRAIN_FRAC))
        n_val = int(round(n * VAL_FRAC))
        # remainder goes to test
        n_test = n - n_train - n_val
        train.extend(shuffled[:n_train])
        val.extend(shuffled[n_train:n_train + n_val])
        test.extend(shuffled[n_train + n_val:n_train + n_val + n_test])
    return train, val, test


def main() -> int:
    if not MANIFEST.exists():
        print(f"[FATAL] run 01_verify_kermany.py first ({MANIFEST})", file=sys.stderr)
        return 1

    with MANIFEST.open() as fh:
        rows = list(csv.DictReader(fh))
    print(f"[INFO] loaded {len(rows)} rows from manifest")

    train, val, test = stratified_split(rows)

    for name, split in (("train", train), ("val", val), ("test", test)):
        out = IN_DIR / f"kermany_{name}.csv"
        with out.open("w", newline="") as fh:
            writer = csv.DictWriter(
                fh, fieldnames=["filepath", "label", "split", "source_split"]
            )
            writer.writeheader()
            for r in split:
                writer.writerow(
                    {
                        "filepath": r["filepath"],
                        "label": r["label"],
                        "split": name,
                        "source_split": r["source_split"],
                    }
                )
        print(f"[OK] {name}: {len(split)} rows → {out.relative_to(PROJECT_ROOT)}")

    # class_map.json
    class_map_path = IN_DIR / "class_map.json"
    class_map_path.write_text(json.dumps(CLASS_MAP, indent=2) + "\n")
    print(f"[OK] wrote {class_map_path.relative_to(PROJECT_ROOT)}")

    # split_summary.json
    def by_label(split_rows: list[dict]) -> dict[str, int]:
        c = Counter(r["label"] for r in split_rows)
        return {k: c.get(k, 0) for k in CLASS_MAP}

    summary = {
        "seed": SEED,
        "fractions": {"train": TRAIN_FRAC, "val": VAL_FRAC, "test": TEST_FRAC},
        "class_map": CLASS_MAP,
        "counts": {
            "train": by_label(train),
            "val": by_label(val),
            "test": by_label(test),
        },
        "totals": {
            "train": len(train),
            "val": len(val),
            "test": len(test),
            "all": len(train) + len(val) + len(test),
        },
    }
    summary_path = IN_DIR / "split_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"[OK] wrote {summary_path.relative_to(PROJECT_ROOT)}")

    # Sanity: every test filepath exists on disk
    for split_name, split in (("train", train), ("val", val), ("test", test)):
        missing = [r["filepath"] for r in split
                   if not (PROJECT_ROOT / r["filepath"]).exists()]
        if missing:
            print(f"[FAIL] {split_name}: {len(missing)} missing files on disk",
                  file=sys.stderr)
            for m in missing[:5]:
                print(f"  - {m}", file=sys.stderr)
            return 2

    # Sanity: no overlap
    train_paths = {r["filepath"] for r in train}
    val_paths = {r["filepath"] for r in val}
    test_paths = {r["filepath"] for r in test}
    if train_paths & val_paths or train_paths & test_paths or val_paths & test_paths:
        print("[FAIL] overlap between splits", file=sys.stderr)
        return 3

    print("[OK] all assertions passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
