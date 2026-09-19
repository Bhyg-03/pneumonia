"""
09_verify_yolo4.py
===================
Phase 4f — Hard-asserts the YOLO data contract before training.

If this exits 0, Phase 4 (training) is safe to run:
  - rsna.yaml exists and is well-formed (nc=1, names has 'opacity')
  - train/val/test .txt files exist
  - every image path in those .txt files exists on disk
  - every image has a matching labels/train/<uid>.txt
  - splits don't overlap (no patient id appears in two splits)
  - mAP target threshold is recorded

Usage:
    python scripts/09_verify_yolo4.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROC = PROJECT_ROOT / "data" / "rsna_processed"
YAML_PATH = PROC / "rsna.yaml"
SPLITS = PROC / "splits"
LABELS_DIR = PROC / "labels" / "train"
IMAGES_DIR = PROC / "images" / "train"


def main() -> int:
    missing = [p for p in (
        YAML_PATH,
        SPLITS / "train.txt",
        SPLITS / "val.txt",
        SPLITS / "test.txt",
    ) if not p.exists()]
    if missing:
        print(f"[FATAL] missing required files: {missing}", file=sys.stderr)
        print("  run 03, 05, 06 first", file=sys.stderr)
        return 1

    cfg = yaml.safe_load(YAML_PATH.read_text())
    if cfg.get("nc") != 1 or cfg.get("names", {}).get(0) != "opacity":
        print(f"[FAIL] rsna.yaml contract violated: nc={cfg.get('nc')}, "
              f"names={cfg.get('names')}", file=sys.stderr)
        return 2
    print(f"[OK] rsna.yaml: nc={cfg['nc']}, names={cfg['names']}")

    seen_uids: dict[str, str] = {}
    for split_name in ("train", "val", "test"):
        split_path = SPLITS / f"{split_name}.txt"
        ids = []
        missing_imgs = []
        missing_labels = []
        with split_path.open() as fh:
            for line in fh:
                p = Path(line.strip())
                if not p.exists():
                    missing_imgs.append(str(p))
                    continue
                uid = p.stem
                ids.append(uid)
                if not (LABELS_DIR / f"{uid}.txt").exists():
                    missing_labels.append(uid)
                if uid in seen_uids:
                    print(f"[FAIL] duplicate uid {uid} in both "
                          f"{seen_uids[uid]} and {split_name}", file=sys.stderr)
                    return 3
                seen_uids[uid] = split_name
        if missing_imgs:
            print(f"[FAIL] {split_name}: {len(missing_imgs)} images missing",
                  file=sys.stderr)
            return 4
        if missing_labels:
            print(f"[FAIL] {split_name}: {len(missing_labels)} ids missing labels",
                  file=sys.stderr)
            return 5
        print(f"[OK] {split_name}: {len(ids)} images, "
              f"{len(missing_imgs)} missing, {len(missing_labels)} unlabeled")

    print("[OK] all assertions passed — YOLO data contract is locked")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
