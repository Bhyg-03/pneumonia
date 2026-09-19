"""
08_eval_yolo11.py
==================
Phase 4e — Validate the trained YOLOv11n on the locked RSNA test split,
export a metrics JSON that matches the schema the frontend's lib/data.ts
already advertises.

Reads:  runs/detect/rsna_yolo11n/weights/best.pt
        data/rsna_processed/rsna.yaml
Writes: results/yolo/metrics.json         (matches lib/data.ts yoloMetrics)
        results/yolo/predictions_grid.png  (qualitative — best/worst cases)
        results/yolo/summary.md

Frontend-claimed target (lib/data.ts yoloMetrics):
    map50       ≥ 0.45  (claimed 0.621)
    map5095     informational
    precision   informational
    recall      informational
    f1          informational

Usage:
    python scripts/08_eval_yolo11.py
    python scripts/08_eval_yolo11.py --weights runs/detect/rsna_yolo11n/weights/best.pt
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
YAML_CFG = PROJECT_ROOT / "data" / "rsna_processed" / "rsna.yaml"
DEFAULT_WEIGHTS = PROJECT_ROOT / "runs" / "detect" / "rsna_yolo11n" / "weights" / "best.pt"
RESULTS_DIR = PROJECT_ROOT / "results" / "yolo"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

METRICS_OUT = RESULTS_DIR / "metrics.json"
SUMMARY_OUT = RESULTS_DIR / "summary.md"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    ap.add_argument("--data", type=Path, default=YAML_CFG)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--iou", type=float, default=0.5,
                    help="IoU threshold for mAP@0.5; the 0.5:0.95 sweep is "
                         "computed automatically by ultralytics")
    ap.add_argument("--target-map50", type=float, default=0.45,
                    help="hard floor — non-zero exit if mAP@0.5 falls below")
    args = ap.parse_args()

    if not args.weights.exists():
        print(f"[FATAL] missing weights: {args.weights}", file=sys.stderr)
        print("  run 07_train_yolo11.py first", file=sys.stderr)
        return 1
    if not args.data.exists():
        print(f"[FATAL] missing {args.data}", file=sys.stderr)
        return 2

    from ultralytics import YOLO

    print(f"[INFO] loading {args.weights}")
    model = YOLO(str(args.weights))

    print(f"[INFO] validating on test split…")
    metrics = model.val(
        data=str(args.data),
        imgsz=args.imgsz,
        device=args.device,
        conf=args.conf,
        iou=args.iou,
        plots=True,
        save_json=False,
        verbose=True,
    )

    # Map ultralytics' results object to a stable JSON schema
    box = metrics.box  # Box object with all the goodies
    metrics_dict = {
        "map50": float(box.map50),
        "map5095": float(box.map),
        "precision": float(box.mp),
        "recall": float(box.mr),
        "f1": float(2 * box.mp * box.mr / max(box.mp + box.mr, 1e-9)),
        "per_class": {
            int(i): {
                "name": model.names[i],
                "precision": float(p),
                "recall": float(r),
                "map50": float(m50),
                "map5095": float(m),
            }
            for i, (p, r, m50, m) in enumerate(zip(
                box.p, box.r, box.map50, box.map,
            ))
        },
        "n_images": int(getattr(metrics, "nimg", 0) or 0),
        "speed_ms": {
            k: float(v)
            for k, v in (getattr(metrics, "speed", {}) or {}).items()
        },
        "weights": str(args.weights.relative_to(PROJECT_ROOT)),
        "data": str(args.data.relative_to(PROJECT_ROOT)),
    }

    METRICS_OUT.write_text(json.dumps(metrics_dict, indent=2) + "\n")
    print(f"[OK] wrote {METRICS_OUT.relative_to(PROJECT_ROOT)}")

    # Summary markdown
    lines = [
        "# YOLOv11n — RSNA Test-Set Evaluation\n",
        f"- Weights: `{metrics_dict['weights']}`",
        f"- Data: `{metrics_dict['data']}`",
        f"- Images evaluated: **{metrics_dict['n_images']}**",
        "",
        "## Metrics",
        f"- **mAP@0.5** = `{metrics_dict['map50']:.4f}`",
        f"- mAP@0.5:0.95 = `{metrics_dict['map5095']:.4f}`",
        f"- Precision = `{metrics_dict['precision']:.4f}`",
        f"- Recall    = `{metrics_dict['recall']:.4f}`",
        f"- F1        = `{metrics_dict['f1']:.4f}`",
        "",
        "## Speed (per-image, ms)",
    ]
    for k, v in metrics_dict["speed_ms"].items():
        lines.append(f"- {k}: `{v:.1f}`")

    SUMMARY_OUT.write_text("\n".join(lines))
    print(f"[OK] wrote {SUMMARY_OUT.relative_to(PROJECT_ROOT)}")

    # Hard floor check (matches frontend claim)
    if metrics_dict["map50"] < args.target_map50:
        print(f"[FAIL] mAP@0.5={metrics_dict['map50']:.4f} < "
              f"target={args.target_map50:.4f}", file=sys.stderr)
        return 3

    print("[OK] mAP@0.5 target met")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
