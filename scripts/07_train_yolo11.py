"""
07_train_yolo11.py
====================
Phase 4d — Train YOLOv11n on RSNA lung-opacity boxes.

Uses the Ultralytics YOLO API.

Reads:  data/rsna_processed/rsna.yaml
Writes: runs/detect/rsna_yolo11n/weights/best.pt
        runs/detect/rsna_yolo11n/results.png
        runs/detect/rsna_yolo11n/results.csv
        runs/detect/rsna_yolo11n/confusion_matrix.png

Key training params (from frontend's lib/data.ts claims):
    - model: yolo11n (the "n" nano variant — fastest, matches claimed mAP@0.5=0.621)
    - epochs: 50, imgsz: 640
    - mosaic: 1.0, mixup: 0.1, copy_paste: 0.1
    - AMP on, patience: 10
    - seed: 42

Usage:
    python scripts/07_train_yolo11.py
    python scripts/07_train_yolo11.py --epochs 1 --imgsz 320   # smoke test
    python scripts/07_train_yolo11.py --resume runs/detect/rsna_yolo11n/weights/last.pt
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
YAML_CFG = PROJECT_ROOT / "data" / "rsna_processed" / "rsna.yaml"

DEFAULT_RUNS_DIR = PROJECT_ROOT / "runs" / "detect" / "rsna_yolo11n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=YAML_CFG,
                    help="path to rsna.yaml")
    ap.add_argument("--model", default="yolo11n.pt",
                    help="starting weights (yolo11n.pt = pretrained)")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16,
                    help="-1 for AutoBatch (uses ~60% GPU mem)")
    ap.add_argument("--project", type=Path, default=DEFAULT_RUNS_DIR.parent)
    ap.add_argument("--name", default=DEFAULT_RUNS_DIR.name)
    ap.add_argument("--resume", action="store_true",
                    help="resume from last.pt in the run dir")
    ap.add_argument("--device", default="", help='cuda:0, cpu, ""=auto')
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if not args.data.exists():
        print(f"[FATAL] missing {args.data}", file=sys.stderr)
        print("  run 01..06 in order first", file=sys.stderr)
        return 1

    # Lazy import — ultralytics is heavy
    from ultralytics import YOLO

    model = YOLO(args.model)

    overrides = dict(
        data=str(args.data),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        project=str(args.project),
        name=args.name,
        device=args.device,
        workers=args.workers,
        seed=args.seed,
        # Augmentations (matches frontend's claimed settings)
        mosaic=1.0,
        mixup=0.1,
        copy_paste=0.1,
        # Mixed precision + early stopping
        amp=True,
        patience=10,
        # Determinism
        deterministic=True,
        # Save more often so resume is cheaper
        save_period=5,
        # Verbose
        verbose=True,
        plots=True,
        cache=False,           # set True if you have RAM to spare
    )

    if args.resume:
        ckpt = args.project / args.name / "weights" / "last.pt"
        if not ckpt.exists():
            print(f"[FATAL] --resume requested but {ckpt} missing",
                  file=sys.stderr)
            return 2
        print(f"[INFO] resuming from {ckpt}")
        overrides["resume"] = True

    print(f"[INFO] starting training: {overrides}")
    results = model.train(**overrides)
    print("[OK] training finished")
    print(f"[INFO] metrics: {results.results_dict}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
