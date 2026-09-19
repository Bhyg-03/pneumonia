"""
10_preprocess_kermany.py
==========================
Phase 2.5 — Resize every Kermany image to 224x224 RGB JPG and emit a
single canonical PneumoClassifierDataset manifest.

Reads:  data/kermany_processed/kermany_{train,val,test}.csv
        data/kermany_processed/class_map.json
Writes: data/kermany_processed/processed/<split>/<label>/<uid>.jpg
        data/kermany_processed/processed_index.csv

Conventions:
    - all images resized to 224x224 (matches EfficientFormerV2-S2 default)
    - RGB (3-channel)
    - JPEG quality = 95
    - skip-if-exists (resumable)
    - processed_index.csv columns: filepath, label, label_idx, split, source_filepath

The output tree looks like:
    data/kermany_processed/processed/
        train/
            NORMAL/<uid>.jpg
            PNEUMONIA_virus/<uid>.jpg
            PNEUMONIA_bacterial/<uid>.jpg
        val/...
        test/...

This mirrors torchvision's ImageFolder layout, so PneumoClassifierDataset
can use either ImageFolder-style or our explicit CSV.

Usage:
    python scripts/10_preprocess_kermany.py
    python scripts/10_preprocess_kermany.py --size 320   # custom size
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROC = PROJECT_ROOT / "data" / "kermany_processed"
SPLITS_CSV = {
    "train": PROC / "kermany_train.csv",
    "val": PROC / "kermany_val.csv",
    "test": PROC / "kermany_test.csv",
}
CLASS_MAP = json.loads((PROC / "class_map.json").read_text())
PROCESSED_ROOT = PROC / "processed"
PROCESSED_INDEX = PROC / "processed_index.csv"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--quality", type=int, default=95)
    args = ap.parse_args()

    for p in SPLITS_CSV.values():
        if not p.exists():
            print(f"[FATAL] missing {p} — run 02_split_kermany.py first",
                  file=sys.stderr)
            return 1

    PROCESSED_ROOT.mkdir(parents=True, exist_ok=True)

    rows_out: list[dict] = []
    total = 0
    skipped = 0
    failed = 0

    for split, csv_path in SPLITS_CSV.items():
        with csv_path.open() as fh:
            entries = list(csv.DictReader(fh))

        for entry in entries:
            src = PROJECT_ROOT / entry["filepath"]
            if not src.exists():
                print(f"[WARN] missing source: {src}", file=sys.stderr)
                failed += 1
                continue

            label = entry["label"]
            label_idx = CLASS_MAP[label]
            uid = src.stem

            dst_dir = PROCESSED_ROOT / split / label
            dst_dir.mkdir(parents=True, exist_ok=True)
            dst = dst_dir / f"{uid}.jpg"
            if dst.exists():
                skipped += 1
            else:
                try:
                    with Image.open(src) as im:
                        im = im.convert("RGB")
                        im = im.resize((args.size, args.size),
                                       Image.BILINEAR)
                        im.save(dst, format="JPEG", quality=args.quality)
                    total += 1
                except Exception as exc:
                    print(f"[WARN] failed {src}: {exc}", file=sys.stderr)
                    failed += 1
                    continue

            rows_out.append({
                "filepath": str(dst.relative_to(PROJECT_ROOT)),
                "label": label,
                "label_idx": label_idx,
                "split": split,
                "source_filepath": entry["filepath"],
            })

    PROCESSED_INDEX.parent.mkdir(parents=True, exist_ok=True)
    with PROCESSED_INDEX.open("w", newline="") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=["filepath", "label", "label_idx", "split",
                        "source_filepath"],
        )
        writer.writeheader()
        writer.writerows(rows_out)

    print(f"[OK] wrote {total} new + reused {skipped}; {failed} failed")
    print(f"[OK] index: {PROCESSED_INDEX.relative_to(PROJECT_ROOT)} "
          f"({len(rows_out)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
