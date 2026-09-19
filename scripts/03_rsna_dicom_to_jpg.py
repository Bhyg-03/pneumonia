"""
03_rsna_dicom_to_jpg.py
========================
Phase 4 prep — Convert RSNA .dcm (DICOM) files to .jpg for use with
torchvision / ultralytics.

Reads:  data/rsna/stage_2_train_images/*.dcm
        data/rsna/stage_2_test_images/*.dcm
Writes: data/rsna_processed/stage_2_train_images/<uid>.jpg
        data/rsna_processed/stage_2_test_images/<uid>.jpg
        data/rsna_processed/dicom_card.md

Uses pydicom to read DICOM pixels. Handles MONOCHROME1 (inverted) photometric
interpretation. Caches pixel_array already loaded for skip-if-exists.

Install (one-time):
    pip install pydicom pillow numpy

Usage:
    python scripts/03_rsna_dicom_to_jpg.py
    python scripts/03_rsna_dicom_to_jpg.py --max 100   # smoke test
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pydicom
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RSNA_ROOT = PROJECT_ROOT / "data" / "rsna"
OUT_ROOT = PROJECT_ROOT / "data" / "rsna_processed"


def dcm_to_jpeg_array(dcm_path: Path) -> np.ndarray:
    """Return 8-bit RGB uint8 array suitable for JPEG encoding."""
    ds = pydicom.dcmread(str(dcm_path))
    arr = ds.pixel_array

    # Handle MONOCHROME1 (rare in RSNA but possible)
    photometric = getattr(ds, "PhotometricInterpretation", "MONOCHROME2")
    if photometric == "MONOCHROME1":
        arr = arr.max() - arr

    # Normalize to 0..255 with robust percentiles (clip outliers)
    lo, hi = np.percentile(arr, [1, 99])
    if hi <= lo:
        lo, hi = arr.min(), arr.max()
    arr = np.clip((arr - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
    arr8 = (arr * 255.0).astype(np.uint8)

    # Stack grayscale into 3 channels
    if arr8.ndim == 2:
        arr8 = np.stack([arr8, arr8, arr8], axis=-1)
    return arr8


def convert_split(src_dir: Path, dst_dir: Path, max_n: int | None) -> tuple[int, int]:
    dst_dir.mkdir(parents=True, exist_ok=True)
    paths = sorted(src_dir.glob("*.dcm"))
    if max_n is not None:
        paths = paths[:max_n]

    ok = 0
    fail = 0
    t0 = time.time()
    for i, p in enumerate(paths, 1):
        out = dst_dir / (p.stem + ".jpg")
        if out.exists():
            ok += 1
            continue
        try:
            arr = dcm_to_jpeg_array(p)
            Image.fromarray(arr).save(out, format="JPEG", quality=92)
            ok += 1
        except Exception as exc:
            print(f"[WARN] {p.name}: {exc.__class__.__name__}: {exc}",
                  file=sys.stderr)
            fail += 1

        if i % 1000 == 0:
            elapsed = time.time() - t0
            print(f"  ... {i}/{len(paths)} ({elapsed:.1f}s, {ok} ok, {fail} fail)")
    return ok, fail


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max", type=int, default=None,
                    help="cap per split (for smoke testing)")
    args = ap.parse_args()

    if not RSNA_ROOT.exists():
        print(f"[FATAL] RSNA root not found: {RSNA_ROOT}", file=sys.stderr)
        return 1

    splits = {
        "train": RSNA_ROOT / "stage_2_train_images",
        "test": RSNA_ROOT / "stage_2_test_images",
    }
    totals = {}
    for name, src in splits.items():
        if not src.exists():
            print(f"[WARN] missing split dir: {src}")
            continue
        dst = OUT_ROOT / f"stage_2_{name}_images"
        print(f"[INFO] converting {src.name} → {dst.relative_to(PROJECT_ROOT)}")
        ok, fail = convert_split(src, dst, args.max)
        totals[name] = (ok, fail)
        print(f"[OK] {name}: {ok} converted, {fail} failed")

    # data card
    card = OUT_ROOT / "dicom_card.md"
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    lines = ["# RSNA — DICOM Conversion Card\n"]
    for name, (ok, fail) in totals.items():
        lines.append(f"- {name}: {ok} JPGs ({fail} failed)")
    lines.append("")
    lines.append("Source: data/rsna/stage_2_{train,test}_images/*.dcm")
    lines.append("Output: data/rsna_processed/stage_2_{train,test}_images/*.jpg")
    lines.append("Pipeline: pydicom.pixel_array → percentile-clip → 8-bit RGB JPEG q=92")
    card.write_text("\n".join(lines))

    print(f"[OK] wrote {card.relative_to(PROJECT_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
