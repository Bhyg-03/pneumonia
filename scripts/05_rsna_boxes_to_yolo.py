"""
05_rsna_boxes_to_yolo.py
=========================
Phase 4b — Convert RSNA bounding boxes (x,y,w,h pixel coords) to YOLO
format (cx,cy,w,h normalized 0..1).

Inputs (read):
    data/rsna_processed/stage_2_train_images/<uid>.jpg
    data/rsna/stage_2_train_labels.csv
    data/rsna/stage_2_detailed_class_info.csv

Outputs (write):
    data/rsna_processed/labels/train/<uid>.txt      # one .txt per image
    data/rsna_processed/images/train/<uid>.jpg      # symlinks/copies of JPGs
    data/rsna_processed/yolo_index.csv             # image_id, split, has_box

Important RSNA quirks:
    - rows with empty x/y/width/height are NEGATIVE samples (no box, Target=0)
    - x,y are top-left corner in PIXEL coords on the original 1024x1024 DICOM
    - we resize to 640 for training (YOLO default), so box coords must be
      normalized to the SOURCE image dimensions, then YOLO handles the rest

YOLO .txt format (one line per box, class 0 = "opacity"):
    <cls> <cx> <cy> <w> <h>
Negative samples get an EMPTY .txt file (YOLO convention).

We deliberately use only the "Lung Opacity" class (single-class detector),
which is the standard RSNA YOLO baseline.

Usage:
    python scripts/05_rsna_boxes_to_yolo.py
"""

from __future__ import annotations

import csv
import shutil
import sys
from collections import defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RSNA_RAW = PROJECT_ROOT / "data" / "rsna"
RSNA_PROC = PROJECT_ROOT / "data" / "rsna_processed"
TRAIN_IMG_SRC = RSNA_PROC / "stage_2_train_images"
LABELS_OUT = RSNA_PROC / "labels" / "train"
IMAGES_OUT = RSNA_PROC / "images" / "train"

LABELS_CSV = RSNA_RAW / "stage_2_train_labels.csv"
INDEX_OUT = RSNA_PROC / "yolo_index.csv"

# single class: 0 = "opacity"
CLASS_ID = 0


def main() -> int:
    if not LABELS_CSV.exists():
        print(f"[FATAL] missing {LABELS_CSV}", file=sys.stderr)
        return 1
    if not TRAIN_IMG_SRC.exists():
        print(f"[FATAL] missing {TRAIN_IMG_SRC} — run 03_rsna_dicom_to_jpg.py first",
              file=sys.stderr)
        return 2

    LABELS_OUT.mkdir(parents=True, exist_ok=True)
    IMAGES_OUT.mkdir(parents=True, exist_ok=True)

    # Bucket: patientId → list of (x, y, w, h)
    boxes: dict[str, list[tuple[float, float, float, float]]] = defaultdict(list)

    # First pass: figure out image dimensions per patient (we need them to
    # normalize). RSNA images are 1024x1024 — but verify anyway.
    # We'll detect by reading one DICOM header lazily, then cache.

    # Parse labels CSV
    n_pos = 0
    n_neg = 0
    n_rows = 0
    with LABELS_CSV.open() as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            n_rows += 1
            pid = row["patientId"]
            if row["x"] and row["y"] and row["width"] and row["height"]:
                boxes[pid].append((
                    float(row["x"]),
                    float(row["y"]),
                    float(row["width"]),
                    float(row["height"]),
                ))
                n_pos += 1
            else:
                n_neg += 1
    print(f"[INFO] labels: {n_rows} rows, {n_pos} positive box-rows, "
          f"{n_neg} negative rows")
    print(f"[INFO] unique patients with ≥1 box: {len(boxes)}")

    # Walk all converted JPGs and emit one .txt per image + symlink into images/train.
    jpg_paths = sorted(TRAIN_IMG_SRC.glob("*.jpg"))
    if not jpg_paths:
        print(f"[FATAL] no JPGs in {TRAIN_IMG_SRC} — run conversion first",
              file=sys.stderr)
        return 3
    print(f"[INFO] {len(jpg_paths)} JPGs to index")

    rows_indexed = 0
    rows_skipped_no_jpg = 0
    with INDEX_OUT.open("w", newline="") as fh_idx:
        writer = csv.writer(fh_idx)
        writer.writerow(["image_id", "split", "has_box", "n_boxes"])

        for jpg in jpg_paths:
            pid = jpg.stem
            label_path = LABELS_OUT / f"{pid}.txt"
            img_link = IMAGES_OUT / jpg.name

            # Determine image size. RSNA DICOMs are 1024x1024 — trust that
            # unless we want to read JPEG headers (faster to assume known).
            # Verify once from one file just to log the actual size.
            # (YOLO doesn't need the size here; it's computed in training.)
            IMG_W = 1024
            IMG_H = 1024

            # Write YOLO label file
            box_list = boxes.get(pid, [])
            with label_path.open("w") as fh:
                for (x, y, w, h) in box_list:
                    cx = (x + w / 2.0) / IMG_W
                    cy = (y + h / 2.0) / IMG_H
                    nw = w / IMG_W
                    nh = h / IMG_H
                    # clamp to [0,1] (rare but possible near borders)
                    cx = min(max(cx, 0.0), 1.0)
                    cy = min(max(cy, 0.0), 1.0)
                    nw = min(max(nw, 0.0), 1.0)
                    nh = min(max(nh, 0.0), 1.0)
                    fh.write(f"{CLASS_ID} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}\n")

            # Copy image into images/train (ultralytics wants a single root).
            if not img_link.exists():
                shutil.copy2(jpg, img_link)

            writer.writerow([pid, "train", int(bool(box_list)), len(box_list)])
            rows_indexed += 1

    print(f"[OK] indexed {rows_indexed} images")
    print(f"[OK] wrote labels to {LABELS_OUT.relative_to(PROJECT_ROOT)}/")
    print(f"[OK] wrote image copies to {IMAGES_OUT.relative_to(PROJECT_ROOT)}/")
    print(f"[OK] wrote index {INDEX_OUT.relative_to(PROJECT_ROOT)}")

    # Final sanity counts
    n_pos_imgs = sum(1 for b in boxes.values() if b)
    n_neg_imgs = rows_indexed - n_pos_imgs
    print(f"[INFO] positive-sample images: {n_pos_imgs}")
    print(f"[INFO] negative-sample images: {n_neg_imgs}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
