"""
01_verify_kermany.py
====================
Phase 1 — Verify integrity of Kermany dataset.

- Recursively walks data/kermany/chest_xray/{train,test,val}/{NORMAL,PNEUMONIA}/
- PIL-verifies each image (catches truncated/corrupt files)
- Re-classifies by filename prefix into 3 classes (NORMAL / PNEUMONIA_virus /
  PNEUMONIA_bacterial) — this is what the frontend's lib/data.ts advertises.
- Drops images that fail verification.
- Writes data/kermany_processed/manifest.csv with columns:
    filepath, label, split_orig, source_split
- Writes data/kermany_processed/data_card.md with counts + integrity summary.

Usage:
    python scripts/01_verify_kermany.py
"""

from __future__ import annotations

import csv
import hashlib
import sys
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

# ---- Paths ---------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
KERMANY_ROOT = PROJECT_ROOT / "data" / "kermany" / "chest_xray"
OUT_DIR = PROJECT_ROOT / "data" / "kermany_processed"
OUT_DIR.mkdir(parents=True, exist_ok=True)

MANIFEST_CSV = OUT_DIR / "manifest.csv"
DATA_CARD_MD = OUT_DIR / "data_card.md"

CLASS_NAME_MAP = {
    "NORMAL": "NORMAL",
    "PNEUMONIA": None,  # resolved by filename prefix below
}

# Subclass detection from filename prefix (Kermany convention).
SUBCLASS_PREFIXES = ("virus_", "bacteria_")
SUBCLASS_FROM_PREFIX = {
    "virus_": "PNEUMONIA_virus",
    "bacteria_": "PNEUMONIA_bacterial",
}


def reclassify_from_filename(name: str) -> str | None:
    """Inspect a PNEUMONIA/* filename and return its 3-class label."""
    lower = name.lower()
    for prefix in SUBCLASS_PREFIXES:
        if prefix in lower:
            return SUBCLASS_FROM_PREFIX[prefix]
    return None


def md5_of(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.md5()
    with path.open("rb") as fh:
        while True:
            buf = fh.read(chunk)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def main() -> int:
    if not KERMANY_ROOT.exists():
        print(f"[FATAL] Kermany root not found: {KERMANY_ROOT}", file=sys.stderr)
        return 1

    rows: list[dict] = []
    duplicates: set[str] = set()
    seen_hashes: dict[str, str] = {}
    corrupt: list[str] = []
    unclassifiable: list[str] = []

    counts_by_label: Counter = Counter()
    counts_by_split: Counter = Counter()

    for split in ("train", "test", "val"):
        split_dir = KERMANY_ROOT / split
        if not split_dir.exists():
            print(f"[WARN] missing split dir: {split_dir}")
            continue
        for cls_dir in sorted(p for p in split_dir.iterdir() if p.is_dir()):
            top_class = cls_dir.name
            for img_path in sorted(cls_dir.iterdir()):
                if img_path.suffix.lower() not in {".jpeg", ".jpg", ".png"}:
                    continue

                # 1) Verify integrity via PIL
                try:
                    with Image.open(img_path) as im:
                        im.verify()
                except Exception as exc:
                    corrupt.append(f"{img_path}  ({exc.__class__.__name__})")
                    continue

                # 2) Re-classify
                if top_class == "NORMAL":
                    label = "NORMAL"
                elif top_class == "PNEUMONIA":
                    label = reclassify_from_filename(img_path.name)
                    if label is None:
                        unclassifiable.append(str(img_path))
                        continue
                else:
                    print(f"[WARN] unexpected top-level class folder: {cls_dir}")
                    continue

                # 3) Dedup via md5
                try:
                    digest = md5_of(img_path)
                except OSError:
                    corrupt.append(f"{img_path}  (read-error)")
                    continue
                if digest in seen_hashes:
                    duplicates.add(str(img_path))
                    continue
                seen_hashes[digest] = str(img_path)

                rows.append(
                    {
                        "filepath": str(img_path.relative_to(PROJECT_ROOT)),
                        "label": label,
                        "split_orig": split,
                        "source_split": split,
                    }
                )
                counts_by_label[label] += 1
                counts_by_split[split] += 1

    # Write manifest
    MANIFEST_CSV.parent.mkdir(parents=True, exist_ok=True)
    with MANIFEST_CSV.open("w", newline="") as fh:
        writer = csv.DictWriter(
            fh, fieldnames=["filepath", "label", "split_orig", "source_split"]
        )
        writer.writeheader()
        writer.writerows(rows)

    # Write data_card.md
    lines = []
    lines.append("# Kermany — Data Card\n")
    lines.append(f"- Root: `{KERMANY_ROOT.relative_to(PROJECT_ROOT)}`")
    lines.append(f"- Manifest: `{MANIFEST_CSV.relative_to(PROJECT_ROOT)}`")
    lines.append(f"- Total kept: **{len(rows)}**\n")

    lines.append("## Class counts (after re-classification)")
    for label in ("NORMAL", "PNEUMONIA_virus", "PNEUMONIA_bacterial"):
        lines.append(f"- {label}: **{counts_by_label[label]}**")
    lines.append("")

    lines.append("## Original-split counts (informational only — will be re-split)")
    for split in ("train", "test", "val"):
        lines.append(f"- {split}: **{counts_by_split[split]}**")
    lines.append("")

    lines.append("## Integrity")
    lines.append(f"- Corrupt images dropped: **{len(corrupt)}**")
    lines.append(f"- Duplicates dropped: **{len(duplicates)}**")
    lines.append(f"- Unclassifiable PNEUMONIA files: **{len(unclassifiable)}**")
    if corrupt:
        lines.append("\n### Corrupt samples (first 20)")
        for c in corrupt[:20]:
            lines.append(f"- `{c}`")
    if unclassifiable:
        lines.append("\n### Unclassifiable samples (first 20)")
        for u in unclassifiable[:20]:
            lines.append(f"- `{u}`")

    DATA_CARD_MD.write_text("\n".join(lines))

    print(f"[OK] kept {len(rows)} images")
    print(f"[OK] by label: {dict(counts_by_label)}")
    print(f"[OK] corrupt={len(corrupt)} duplicates={len(duplicates)} "
          f"unclassifiable={len(unclassifiable)}")
    print(f"[OK] wrote {MANIFEST_CSV.relative_to(PROJECT_ROOT)}")
    print(f"[OK] wrote {DATA_CARD_MD.relative_to(PROJECT_ROOT)}")

    # Hard-fail if anything is suspicious.
    if len(rows) < 5800:
        print("[FAIL] expected ~5856 images; got suspiciously few", file=sys.stderr)
        return 2
    if counts_by_label["NORMAL"] < 1500:
        print("[FAIL] NORMAL count too low", file=sys.stderr)
        return 3
    if counts_by_label["PNEUMONIA_virus"] < 1300:
        print("[FAIL] virus count too low", file=sys.stderr)
        return 4
    if counts_by_label["PNEUMONIA_bacterial"] < 2700:
        print("[FAIL] bacterial count too low", file=sys.stderr)
        return 5
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
