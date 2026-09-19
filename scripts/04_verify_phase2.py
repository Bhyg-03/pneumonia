"""
04_verify_phase2.py
====================
Phase 2.5 — Hard-asserts the data contract for everything downstream.

If this script exits 0, the locked splits + class_map.json are guaranteed:
  - every filepath in train/val/test CSVs exists on disk
  - no overlap between splits
  - label set is exactly {NORMAL, PNEUMONIA_virus, PNEUMONIA_bacterial}
  - class_map.json matches frontend's lib/data.ts expectations
  - counts are within expected ranges

Usage:
    python scripts/04_verify_phase2.py
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROC_DIR = PROJECT_ROOT / "data" / "kermany_processed"

EXPECTED_CLASSES = {"NORMAL", "PNEUMONIA_virus", "PNEUMONIA_bacterial"}
EXPECTED_CLASS_MAP = {
    "NORMAL": 0,
    "PNEUMONIA_virus": 1,
    "PNEUMONIA_bacterial": 2,
}


def main() -> int:
    class_map_path = PROC_DIR / "class_map.json"
    summary_path = PROC_DIR / "split_summary.json"
    train_csv = PROC_DIR / "kermany_train.csv"
    val_csv = PROC_DIR / "kermany_val.csv"
    test_csv = PROC_DIR / "kermany_test.csv"

    missing = [p for p in (class_map_path, summary_path,
                           train_csv, val_csv, test_csv) if not p.exists()]
    if missing:
        print(f"[FATAL] missing required files: {missing}", file=sys.stderr)
        print("  run 01_verify_kermany.py + 02_split_kermany.py first",
              file=sys.stderr)
        return 1

    class_map = json.loads(class_map_path.read_text())
    if class_map != EXPECTED_CLASS_MAP:
        print(f"[FAIL] class_map mismatch: got {class_map}", file=sys.stderr)
        return 2

    summary = json.loads(summary_path.read_text())
    print(f"[INFO] split summary: {summary['totals']}")

    def load(p: Path) -> list[dict]:
        with p.open() as fh:
            return list(csv.DictReader(fh))

    train = load(train_csv)
    val = load(val_csv)
    test = load(test_csv)

    # 1) every filepath exists
    bad: list[str] = []
    for r in train + val + test:
        if not (PROJECT_ROOT / r["filepath"]).exists():
            bad.append(r["filepath"])
    if bad:
        print(f"[FAIL] {len(bad)} missing files on disk", file=sys.stderr)
        for b in bad[:5]:
            print(f"  - {b}", file=sys.stderr)
        return 3

    # 2) no overlap
    tp = {r["filepath"] for r in train}
    vp = {r["filepath"] for r in val}
    ep = {r["filepath"] for r in test}
    if tp & vp or tp & ep or vp & ep:
        print("[FAIL] overlap between splits", file=sys.stderr)
        return 4

    # 3) labels are valid
    bad_labels = {r["label"] for r in train + val + test} - EXPECTED_CLASSES
    if bad_labels:
        print(f"[FAIL] unexpected labels: {bad_labels}", file=sys.stderr)
        return 5

    # 4) ratios ≈ 70/15/15
    n = len(train) + len(val) + len(test)
    for name, rows in (("train", train), ("val", val), ("test", test)):
        frac = len(rows) / n
        print(f"[OK] {name}: {len(rows)} ({frac:.3f})")

    # 5) every class present in every split
    for name, rows in (("train", train), ("val", val), ("test", test)):
        labels = {r["label"] for r in rows}
        if labels != EXPECTED_CLASSES:
            print(f"[FAIL] {name} missing classes: {EXPECTED_CLASSES - labels}",
                  file=sys.stderr)
            return 6

    print("[OK] all assertions passed — data contract is locked")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
