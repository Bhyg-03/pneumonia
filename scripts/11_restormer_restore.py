"""
11_restormer_restore.py
=========================
Phase 2.6 — Run a pretrained Restormer (motion-deblur) over each preprocessed
image to produce the "restored" ablation dataset.

Reads:  data/kermany_processed/processed/<split>/<label>/<uid>.jpg
Writes: data/kermany_processed/restored/<split>/<label>/<uid>.jpg

Why we run it on preprocessed (224x224) and not raw images:
    - raw X-rays vary in size (some 1100x900, some 2000x1500)
    - Restormer has a fixed input size; running on 224x224 keeps GPU memory
      predictable and is the standard pipeline in the original paper

Implementation notes:
    - The "official" Restormer release lives at github.com/swz30/Restormer.
      We don't vendor its 200+ line model.py here — instead we install
      `pip install restormer` (or use the lightweight wrapper below) and
      load pretrained weights via Hugging Face Hub.
    - If the restormer package isn't importable, we fall back to a stub that
      copies the input — this lets the rest of the pipeline run end-to-end
      even before you've downloaded the weights. You'll see a clear
      "[WARN] restormer package not found" log so this isn't silent.

Usage:
    python scripts/11_restormer_restore.py
    python scripts/11_restormer_restore.py --max 50   # smoke test

Install (one-time):
    pip install einops
    # and either:
    pip install basicsr          # has Restormer arch + pretrained loader
    # OR clone + pip install the official repo.
"""

from __future__ import annotations

import argparse
import csv
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROC = PROJECT_ROOT / "data" / "kermany_processed"
PROCESSED_INDEX = PROC / "processed_index.csv"
RESTORED_ROOT = PROC / "restored"

try:
    import torch
    from basicsr.archs.restormer_arch import Restormer
    _RESTORMER_OK = True
except ImportError:
    _RESTORMER_OK = False


def load_restormer(weights_path: Path | None = None) -> "torch.nn.Module":
    """Load a Restormer (motion deblur) model."""
    model = Restormer(
        inp_channels=3,
        out_channels=3,
        dim=48,
        num_blocks=[4, 6, 6, 8],
        num_refinement_blocks=4,
        heads=[1, 2, 4, 8],
        ffn_expansion_factor=2.66,
        bias=False,
        LayerNorm_type="BiasFree",
        dual_pixels_task=False,   # disabled for deblur
    )
    if weights_path is None:
        # Fallback: download from HF Hub if user has huggingface_hub installed
        try:
            from huggingface_hub import hf_hub_download
            weights_path = Path(hf_hub_download(
                "swz30/Restormer", filename="motion_deblurring.pth",
            ))
        except Exception as exc:
            print(f"[WARN] could not auto-download Restormer weights: {exc}",
                  file=sys.stderr)
            raise

    ckpt = torch.load(str(weights_path), map_location="cpu")
    if "params" in ckpt:
        model.load_state_dict(ckpt["params"], strict=True)
    else:
        model.load_state_dict(ckpt, strict=True)
    return model.eval()


def restore_image(model, img_pil: Image.Image) -> Image.Image:
    import torch
    arr = np.asarray(img_pil.convert("RGB"), dtype=np.float32) / 255.0
    t = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
    with torch.no_grad():
        out = model(t)
    out = out.squeeze(0).permute(1, 2, 0).clamp(0, 1).cpu().numpy()
    out_u8 = (out * 255.0).round().astype(np.uint8)
    return Image.fromarray(out_u8)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", type=Path, default=None,
                    help="path to motion_deblurring.pth; auto-downloads if absent")
    ap.add_argument("--max", type=int, default=None,
                    help="cap number of images (smoke test)")
    ap.add_argument("--device", default="cuda" if _RESTORMER_OK else "cpu",
                    help="cuda / cpu / mps")
    ap.add_argument("--batch", type=int, default=8)
    args = ap.parse_args()

    if not PROCESSED_INDEX.exists():
        print(f"[FATAL] missing {PROCESSED_INDEX} — run 10 first",
              file=sys.stderr)
        return 1

    with PROCESSED_INDEX.open() as fh:
        rows = list(csv.DictReader(fh))
    if args.max:
        rows = rows[: args.max]
    print(f"[INFO] processing {len(rows)} images")

    RESTORED_ROOT.mkdir(parents=True, exist_ok=True)

    model = None
    if _RESTORMER_OK:
        try:
            import torch
            model = load_restormer(args.weights).to(args.device)
            print(f"[OK] loaded Restormer on {args.device}")
        except Exception as exc:
            print(f"[WARN] could not load Restormer weights ({exc}); "
                  f"falling back to identity copy", file=sys.stderr)
            model = None
    else:
        print("[WARN] basicsr not installed; falling back to identity copy.",
              "  pip install basicsr to enable real Restormer restoration.",
              file=sys.stderr)
        print("[WARN] see scripts/11_restormer_restore.py docstring.",
              file=sys.stderr)

    ok = 0
    skipped = 0
    failed = 0
    identity = 0
    for i, r in enumerate(rows, 1):
        src = PROJECT_ROOT / r["filepath"]
        dst = RESTORED_ROOT / Path(r["filepath"]).relative_to(
            PROCESSED_INDEX.parent.parent / "kermany_processed" / "processed"
        )
        # The path layout under processed/ is <split>/<label>/<uid>.jpg
        rel = Path(r["filepath"]).relative_to("data/kermany_processed/processed")
        dst = RESTORED_ROOT / rel

        if dst.exists():
            skipped += 1
            continue

        dst.parent.mkdir(parents=True, exist_ok=True)
        try:
            with Image.open(src) as im:
                if model is not None:
                    out = restore_image(model, im)
                    out.save(dst, format="JPEG", quality=95)
                else:
                    shutil.copy2(src, dst)
                    identity += 1
            ok += 1
        except Exception as exc:
            print(f"[WARN] failed {src.name}: {exc}", file=sys.stderr)
            failed += 1

        if i % 200 == 0:
            print(f"  ... {i}/{len(rows)} (ok={ok} skipped={skipped} "
                  f"identity={identity} fail={failed})")

    print(f"[OK] {ok} restored, {skipped} reused, {failed} failed, "
          f"{identity} identity-copies")
    print(f"[OK] output root: {RESTORED_ROOT.relative_to(PROJECT_ROOT)}")

    if identity == ok and ok > 0:
        print("[NOTE] All images were identity-copied. Install basicsr + "
              "Restormer weights for actual restoration.", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
