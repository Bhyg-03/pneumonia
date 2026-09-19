"""
06_rsna_split_and_yaml.py
==========================
Phase 4c — Lock YOLO train/val/test splits + emit rsna.yaml.

Reads:  data/rsna_processed/yolo_index.csv
        data/rsna_processed/images/train/<uid>.jpg
        data/rsna_processed/labels/train/<uid>.txt

Writes: data/rsna_processed/splits/train.txt   (one image path per line)
        data/rsna_processed/splits/val.txt
        data/rsna_processed/splits/test.txt
        data/rsna_processed/rsna.yaml          (ultralytics dataset config)

Splitting strategy:
    80/15/5 stratified by has_box (so val/test have both pos and neg samples).
    seed = 42 to match the Kermany split for cross-experiment reproducibility.

Usage:
    python scripts/06_rsna_split_and_yaml.py
"""

from __future__ import annotations

import csv
import random
import sys
from pathlib import Path

import yaml  # PyYAML — comes with most ML envs

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROC = PROJECT_ROOT / "data" / "rsna_processed"
INDEX = PROC / "yolo_index.csv"
IMAGES_DIR = PROC / "images" / "train"
LABELS_DIR = PROC / "labels" / "train"

SPLITS_DIR = PROC / "splits"
SPLITS_DIR.mkdir(parents=True, exist_ok=True)
YAML_OUT = PROC / "rsna.yaml"

SEED = 42
TRAIN_FRAC = 0.80
VAL_FRAC = 0.15
TEST_FRAC = 0.05
assert abs(TRAIN_FRAC + VAL_FRAC + TEST_FRAC - 1.0) < 1e-9


def main() -> int:
    if not INDEX.exists():
        print(f"[FATAL] missing {INDEX} — run 05 first", file=sys.stderr)
        return 1

    pos: list[str] = []
    neg: list[str] = []
    with INDEX.open() as fh:
        for row in csv.DictReader(fh):
            (pos if row["has_box"] == "1" else neg).append(row["image_id"])
    print(f"[INFO] total: pos={len(pos)} neg={len(neg)}")

    rng = random.Random(SEED)

    def split_group(group: list[str]) -> tuple[list[str], list[str], list[str]]:
        s = group[:]
        rng.shuffle(s)
        n = len(s)
        n_train = int(round(n * TRAIN_FRAC))
        n_val = int(round(n * VAL_FRAC))
        n_test = n - n_train - n_val
        return s[:n_train], s[n_train:n_train + n_val], s[n_train + n_val:]

    train_ids, val_ids, test_ids = [], [], []
    for grp in (pos, neg):
        t, v, e = split_group(grp)
        train_ids.extend(t)
        val_ids.extend(v)
        test_ids.extend(e)

    print(f"[INFO] splits: train={len(train_ids)} val={len(val_ids)} "
          f"test={len(test_ids)}")

    # Write txt files with absolute paths (ultralytics accepts these)
    def write_split(name: str, ids: list[str]) -> None:
        path = SPLITS_DIR / f"{name}.txt"
        with path.open("w") as fh:
            for uid in ids:
                img = IMAGES_DIR / f"{uid}.jpg"
                if not img.exists():
                    print(f"[WARN] missing image {img}", file=sys.stderr)
                    continue
                fh.write(f"{img.resolve()}\n")
        print(f"[OK] {name}: {len(ids)} → {path.relative_to(PROJECT_ROOT)}")

    write_split("train", train_ids)
    write_split("val", val_ids)
    write_split("test", test_ids)

    # rsna.yaml
    cfg = {
        "path": str(PROC.resolve()),
        "train": str((SPLITS_DIR / "train.txt").resolve()),
        "val": str((SPLITS_DIR / "val.txt").resolve()),
        "test": str((SPLITS_DIR / "test.txt").resolve()),
        "names": {0: "opacity"},
        "nc": 1,
    }
    YAML_OUT.write_text(yaml.safe_dump(cfg, sort_keys=False))
    print(f"[OK] wrote {YAML_OUT.relative_to(PROJECT_ROOT)}")

    # Sanity: every image referenced has a matching label file
    missing_labels = []
    for name, ids in (("train", train_ids), ("val", val_ids), ("test", test_ids)):
        for uid in ids:
            if not (LABELS_DIR / f"{uid}.txt").exists():
                missing_labels.append((name, uid))
    if missing_labels:
        print(f"[FAIL] {len(missing_labels)} ids missing .txt labels",
              file=sys.stderr)
        return 2
    print("[OK] all images have matching label files")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
