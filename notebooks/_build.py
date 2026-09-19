"""Build script for notebooks/train_effformer_kermany.ipynb

Run:  python notebooks/_build.py
Writes: notebooks/train_effformer_kermany.ipynb
        (also copies to ~/Downloads/train_effformer_kermany.ipynb)
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

cells: list[dict] = []


def md(text: str) -> None:
    cells.append({
        "cell_type": "markdown",
        "metadata": {},
        "source": text.splitlines(keepends=True),
        "execution_count": None,
        "outputs": [],
    })


def code(text: str) -> None:
    cells.append({
        "cell_type": "code",
        "metadata": {},
        "source": text.splitlines(keepends=True),
        "execution_count": None,
        "outputs": [],
    })


# ─────────────────────────────────────────────────────────────────────
# Cell 1 — Title
# ─────────────────────────────────────────────────────────────────────
md("""# Training EfficientFormerV2-S2 on Kermany (Step 1 of 3)

**Goal:** Train `timm: efficientformer_v2.s2` on the 2-class Kermany chest X-ray dataset
(NORMAL vs PNEUMONIA), save `best.pt`, and copy it to Google Drive / Kaggle Output.

**Pipeline:**
1. Detect environment (Kaggle vs Colab) and mount Drive if needed
2. Download Kermany via `kagglehub`
3. Verify class counts
4. Preprocess: resize to 224×224, build `processed_index.csv`
5. **Smoke test** — 1 epoch, image size 160, tiny batch
6. Full training — 25 epochs, warmup + cosine LR, AMP fp16
7. Test-set evaluation (acc, macro-F1, AUC)
8. Save `best.pt` + `last.pt` to `/content/drive/MyDrive/pneumonia_checkpoints/kermany_effformer_v2s2/` (Colab)
   or `/kaggle/working/pneumonia_checkpoints/kermany_effformer_v2s2/` (Kaggle)

**Hardware estimates:**
- Kaggle T4 / Colab T4: ~45–60 min
- Colab A100: ~10–15 min

> **Tip:** Run the smoke test first (Cell 12), then set `SMOKE = False` and re-run for full training.
""")


# ─────────────────────────────────────────────────────────────────────
# Cell 2 — Install
# ─────────────────────────────────────────────────────────────────────
code("""!pip install -q timm kagglehub kaggle scikit-learn matplotlib seaborn tqdm
import torch, timm, sklearn
print(f"torch={torch.__version__}  timm={timm.__version__}  sklearn={sklearn.__version__}")
""")


# ─────────────────────────────────────────────────────────────────────
# Cell 3 — Step 1 header
# ─────────────────────────────────────────────────────────────────────
md("""## Step 1 — Detect environment and set output paths

`kagglehub` requires Kaggle API credentials. On **Kaggle** they are pre-configured.
On **Colab** you need to either upload `kaggle.json` to `/content/` or set
`KAGGLE_USERNAME` / `KAGGLE_KEY` env vars before running this cell.
""")


# ─────────────────────────────────────────────────────────────────────
# Cell 4 — Detect env
# ─────────────────────────────────────────────────────────────────────
code("""import os, sys

ON_KAGGLE = os.path.exists("/kaggle")
ON_COLAB  = "google.colab" in sys.modules

print(f"ON_KAGGLE = {ON_KAGGLE}")
print(f"ON_COLAB  = {ON_COLAB}")

if ON_COLAB:
    from google.colab import drive
    drive.mount("/content/drive", force_remount=False)
    ROOT = "/content/drive/MyDrive/pneumonia_checkpoints"
elif ON_KAGGLE:
    ROOT = "/kaggle/working/pneumonia_checkpoints"
else:
    ROOT = "./pneumonia_checkpoints"

os.makedirs(ROOT, exist_ok=True)
print(f"Output root: {ROOT}")
""")


# ─────────────────────────────────────────────────────────────────────
# Cell 5 — Step 2 header
# ─────────────────────────────────────────────────────────────────────
md("""## Step 2 — Download Kermany via kagglehub
""")


# ─────────────────────────────────────────────────────────────────────
# Cell 6 — Download
# ─────────────────────────────────────────────────────────────────────
code("""import kagglehub, glob

kermany_path = kagglehub.dataset_download(
    "paultimothymooney/chest-xray-pneumonia"
)
print("Kermany path:", kermany_path)

# Walk to find the chest_xray directory (kagglehub caches one level deeper).
candidates = glob.glob(os.path.join(kermany_path, "**", "chest_xray"), recursive=True)
print("chest_xray candidates:", candidates)
KERM = candidates[0] if candidates else kermany_path
print("Using KERM =", KERM)
print()
for split in ["train", "val", "test"]:
    for cls in ["NORMAL", "PNEUMONIA"]:
        d = os.path.join(KERM, split, cls)
        n = len(os.listdir(d)) if os.path.isdir(d) else 0
        print(f"  {split}/{cls}: {n}")
""")


# ─────────────────────────────────────────────────────────────────────
# Cell 7 — Step 3 header
# ─────────────────────────────────────────────────────────────────────
md("""## Step 3 — Verify class counts

Kermany's official `val` and `test` splits have only **16 images each** — too small for
reliable metrics. The next cell does a **stratified 80/10/10 re-split** so evaluation
is meaningful.
""")


# ─────────────────────────────────────────────────────────────────────
# Cell 8 — Step 4 header
# ─────────────────────────────────────────────────────────────────────
md("""## Step 4 — Preprocess (resize to 224×224, build index CSV)
""")


# ─────────────────────────────────────────────────────────────────────
# Cell 9 — Preprocess
# ─────────────────────────────────────────────────────────────────────
code("""import csv, random
from pathlib import Path
from PIL import Image
from tqdm import tqdm

random.seed(42)
IMG_SIZE   = 224
PROC_DIR   = Path("./data/kermany_processed/processed")
PROC_DIR.mkdir(parents=True, exist_ok=True)
class_to_idx = {"NORMAL": 0, "PNEUMONIA": 1}

# Collect every JPEG with class label
all_rows = []
for split in ["train", "val", "test"]:
    for cls in ["NORMAL", "PNEUMONIA"]:
        src = Path(KERM) / split / cls
        if not src.exists():
            continue
        for f in src.iterdir():
            if f.suffix.lower() in {".jpeg", ".jpg", ".png"}:
                all_rows.append((str(f), class_to_idx[cls], cls))

print(f"Total source images: {len(all_rows)}")

# Stratified 80/10/10 split
def stratified_split(rows, val_frac=0.1, test_frac=0.1):
    by_cls = {}
    for r in rows:
        by_cls.setdefault(r[1], []).append(r)
    train, val, test = [], [], []
    for _, rs in by_cls.items():
        rs = list(rs); random.shuffle(rs)
        n = len(rs); n_test = int(n * test_frac); n_val = int(n * val_frac)
        test.extend(rs[:n_test])
        val.extend(rs[n_test:n_test + n_val])
        train.extend(rs[n_test + n_val:])
    return train, val, test

train_rows, val_rows, test_rows = stratified_split(all_rows)
print(f"Split sizes — train={len(train_rows)}  val={len(val_rows)}  test={len(test_rows)}")

# Resize + write
def process_one(src, dst, size=IMG_SIZE):
    dst.parent.mkdir(parents=True, exist_ok=True)
    Image.open(src).convert("RGB").resize((size, size)).save(dst, quality=95)

processed_index = []
for split_name, rows in [("train", train_rows), ("val", val_rows), ("test", test_rows)]:
    for src, lbl, cls in tqdm(rows, desc=split_name):
        dst = PROC_DIR / split_name / cls / Path(src).name
        process_one(src, dst)
        processed_index.append({
            "filepath":  str(dst.resolve()),
            "label_idx": lbl,
            "split":     split_name,
            "class":     cls,
        })

csv_path = Path("./data/kermany_processed/processed_index.csv")
csv_path.parent.mkdir(parents=True, exist_ok=True)
with csv_path.open("w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=["filepath", "label_idx", "split", "class"])
    w.writeheader(); w.writerows(processed_index)
print(f"Wrote {csv_path} ({len(processed_index)} rows)")
""")


# ─────────────────────────────────────────────────────────────────────
# Cell 10 — Step 5 header
# ─────────────────────────────────────────────────────────────────────
md("""## Step 5 — Smoke test (1 epoch, image size 160, tiny batch)

Sanity-check that the model trains end-to-end before committing to the full 25-epoch run.
This should finish in **under 2 minutes** and proves the data path, forward pass,
backward pass, and metrics are all wired up.
""")


# ─────────────────────────────────────────────────────────────────────
# Cell 11 — Build model + smoke test
# ─────────────────────────────────────────────────────────────────────
code("""import timm, torch.nn as nn, time
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torch.optim import AdamW
from sklearn.metrics import f1_score, accuracy_score

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("device:", device)

CLASS_NAMES    = ["NORMAL", "PNEUMONIA"]
IMAGENET_MEAN  = (0.485, 0.456, 0.406)
IMAGENET_STD   = (0.229, 0.224, 0.225)

# Build the real model once — smoke test will train it briefly, then full training rebuilds fresh.
model = timm.create_model("efficientformer_v2.s2", pretrained=True,
                          num_classes=len(CLASS_NAMES)).to(device)
print(f"{sum(p.numel() for p in model.parameters()) / 1e6:.2f} M params")

SMOKE = True

if SMOKE:
    IMG_S = 160
    train_t = transforms.Compose([
        transforms.Resize((IMG_S, IMG_S)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    eval_t = transforms.Compose([
        transforms.Resize((IMG_S, IMG_S)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])

    import csv as _csv
    with open("./data/kermany_processed/processed_index.csv") as fh:
        all_rows = list(_csv.DictReader(fh))
    train_rows_s = [r for r in all_rows if r["split"] == "train"][:64]
    val_rows_s   = [r for r in all_rows if r["split"] == "val"][:32]

    class _W(Dataset):
        def __init__(s, rows, t): s.rows, s.t = rows, t
        def __len__(s): return len(s.rows)
        def __getitem__(s, i):
            r = s.rows[i]
            return s.t(Image.open(r["filepath"]).convert("RGB")), int(r["label_idx"])

    s_loaders = {
        "train": DataLoader(_W(train_rows_s, train_t), batch_size=16, shuffle=True,  num_workers=2),
        "val":   DataLoader(_W(val_rows_s,   eval_t),   batch_size=16, shuffle=False, num_workers=2),
    }

    opt   = AdamW(model.parameters(), lr=1e-3)
    crit  = nn.CrossEntropyLoss()
    t0    = time.time()
    for ep in range(1):
        model.train()
        for x, y in s_loaders["train"]:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = crit(model(x), y)
            loss.backward()
            opt.step()
        model.eval()
        preds, labels = [], []
        with torch.no_grad():
            for x, y in s_loaders["val"]:
                preds.extend(model(x.to(device)).argmax(1).cpu().tolist())
                labels.extend(y.tolist())
        f1  = f1_score(labels, preds, average="macro", zero_division=0)
        acc = accuracy_score(labels, preds)
        print(f"SMOKE ep 0: f1={f1:.3f}  acc={acc:.3f}  ({time.time() - t0:.1f}s)")
    print("✅ SMOKE OK — set SMOKE = False in the next cell for full training.")
""")


# ─────────────────────────────────────────────────────────────────────
# Cell 12 — Step 6 header
# ─────────────────────────────────────────────────────────────────────
md("""## Step 6 — Full training (25 epochs)

- `timm: efficientformer_v2.s2` (pretrained ImageNet)
- 3 warmup epochs with backbone frozen, head-only training
- Discriminative LRs after warmup: backbone 1e-4, head 5e-4
- AdamW, weight_decay=0.05, CosineAnnealingLR
- CrossEntropyLoss with label_smoothing=0.1
- AMP fp16 (auto-disabled on CPU)
- Early stop on val macro-F1, patience=5
- Saves `best.pt` and `last.pt` in the notebook working directory
""")


# ─────────────────────────────────────────────────────────────────────
# Cell 13 — Full training
# ─────────────────────────────────────────────────────────────────────
code("""from torch.cuda.amp import autocast, GradScaler
from torch.optim.lr_scheduler import CosineAnnealingLR

SMOKE = False  # ← flip to False to run

if not SMOKE:
    EPOCHS, WARMUP, PATIENCE, BATCH = 25, 3, 5, 32
    LR_HEAD, LR_BACK, WD             = 5e-4, 1e-4, 0.05

    # Full-resolution loaders
    train_t = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(brightness=0.1, contrast=0.1),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    eval_t = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])

    import csv as _csv
    with open("./data/kermany_processed/processed_index.csv") as fh:
        all_rows = list(_csv.DictReader(fh))
    train_full = [r for r in all_rows if r["split"] == "train"]
    val_full   = [r for r in all_rows if r["split"] == "val"]
    test_full  = [r for r in all_rows if r["split"] == "test"]

    class _W(Dataset):
        def __init__(s, rows, t): s.rows, s.t = rows, t
        def __len__(s): return len(s.rows)
        def __getitem__(s, i):
            r = s.rows[i]
            return s.t(Image.open(r["filepath"]).convert("RGB")), int(r["label_idx"])

    loaders = {
        "train": DataLoader(_W(train_full, train_t), batch_size=BATCH, shuffle=True,
                            num_workers=2, pin_memory=True, drop_last=True),
        "val":   DataLoader(_W(val_full,   eval_t),   batch_size=BATCH, shuffle=False,
                            num_workers=2, pin_memory=True),
        "test":  DataLoader(_W(test_full,  eval_t),   batch_size=BATCH, shuffle=False,
                            num_workers=2, pin_memory=True),
    }
    print(f"Train={len(train_full)}  Val={len(val_full)}  Test={len(test_full)}")

    # Fresh model
    model = timm.create_model("efficientformer_v2.s2", pretrained=True,
                              num_classes=len(CLASS_NAMES)).to(device)

    def freeze_backbone(m, head_attr="head"):
        for n, p in m.named_parameters():
            if not n.startswith(head_attr):
                p.requires_grad = False

    def discrim_groups(m, head_attr="head", lr_b=LR_BACK, lr_h=LR_HEAD, wd=WD):
        b, h = [], []
        for n, p in m.named_parameters():
            if not p.requires_grad: continue
            (h if n.startswith(head_attr) else b).append(p)
        return [{"params": b, "lr": lr_b, "weight_decay": wd},
                {"params": h, "lr": lr_h, "weight_decay": wd}]

    # Phase A: warmup — backbone frozen, head only
    freeze_backbone(model)
    opt = AdamW([p for p in model.parameters() if p.requires_grad],
                lr=LR_HEAD, weight_decay=WD)
    sched  = None
    scaler = GradScaler(enabled=device.type == "cuda")
    crit   = nn.CrossEntropyLoss(label_smoothing=0.1)

    best_f1       = -1.0
    patience_left = PATIENCE

    for epoch in range(EPOCHS):
        # Phase B: unfreeze + discriminative LR after warmup
        if epoch == WARMUP:
            for p in model.parameters(): p.requires_grad = True
            opt   = AdamW(discrim_groups(model), weight_decay=WD)
            sched = CosineAnnealingLR(opt, T_max=EPOCHS - WARMUP)
            print(f"== unfroze backbone at epoch {epoch} ==")

        # Train
        model.train()
        tot, correct, lsum = 0, 0, 0.0
        t0 = time.time()
        for x, y in loaders["train"]:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with autocast(enabled=device.type == "cuda"):
                logits = model(x)
                loss   = crit(logits, y)
            if device.type == "cuda":
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt); scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            if sched is not None: sched.step()
            lsum   += loss.item() * x.size(0); tot += x.size(0)
            correct += (logits.argmax(1) == y).sum().item()
        train_loss = lsum / tot
        train_acc  = correct / tot

        # Val
        model.eval()
        preds, labels = [], []
        with torch.no_grad():
            for x, y in loaders["val"]:
                preds.extend(model(x.to(device)).argmax(1).cpu().tolist())
                labels.extend(y.tolist())
        val_f1  = f1_score(labels, preds, average="macro", zero_division=0)
        val_acc = accuracy_score(labels, preds)
        print(f"[ep {epoch:02d}] loss={train_loss:.4f} acc={train_acc:.4f}  "
              f"val_acc={val_acc:.4f} val_f1={val_f1:.4f}  ({time.time() - t0:.1f}s)")

        torch.save({"model": model.state_dict(), "epoch": epoch + 1,
                    "best_f1": best_f1}, "last.pt")

        if val_f1 > best_f1:
            best_f1       = val_f1
            patience_left = PATIENCE
            torch.save({"model": model.state_dict(), "epoch": epoch + 1,
                        "best_f1": best_f1}, "best.pt")
            print(f"  ★ new best val_f1={best_f1:.4f} → best.pt")
        else:
            patience_left -= 1
            if patience_left == 0:
                print("early stop")
                break

    print(f"\\nTraining done. best_val_f1 = {best_f1:.4f}")
""")


# ─────────────────────────────────────────────────────────────────────
# Cell 14 — Step 7 header
# ─────────────────────────────────────────────────────────────────────
md("""## Step 7 — Test-set evaluation
""")


# ─────────────────────────────────────────────────────────────────────
# Cell 15 — Test eval
# ─────────────────────────────────────────────────────────────────────
code("""from sklearn.metrics import (classification_report, confusion_matrix,
                                    roc_auc_score, f1_score, accuracy_score)
import json

ckpt = torch.load("best.pt", map_location=device)
model.load_state_dict(ckpt["model"])
model.eval()

preds, labels, probs = [], [], []
with torch.no_grad():
    for x, y in loaders["test"]:
        logits = model(x.to(device))
        preds.extend(logits.argmax(1).cpu().tolist())
        labels.extend(y.tolist())
        probs.extend(torch.softmax(logits, 1).cpu().numpy().tolist())

print(classification_report(labels, preds, target_names=CLASS_NAMES, digits=4))
print("AUC (OvR):", roc_auc_score(labels, probs, multi_class="ovr"))

metrics = {
    "test_acc":      float(accuracy_score(labels, preds)),
    "test_macro_f1": float(f1_score(labels, preds, average="macro", zero_division=0)),
    "test_auc":      float(roc_auc_score(labels, probs, multi_class="ovr")),
    "best_val_f1":   float(best_f1),
    "confusion":     confusion_matrix(labels, preds).tolist(),
    "class_names":   CLASS_NAMES,
}
with open("metrics.json", "w") as fh:
    json.dump(metrics, fh, indent=2)
print("Saved metrics.json")
""")


# ─────────────────────────────────────────────────────────────────────
# Cell 16 — Step 8 header
# ─────────────────────────────────────────────────────────────────────
md("""## Step 8 — Save checkpoints to Drive / Kaggle Output
""")


# ─────────────────────────────────────────────────────────────────────
# Cell 17 — Save
# ─────────────────────────────────────────────────────────────────────
code("""import shutil

DEST = os.path.join(ROOT, "kermany_effformer_v2s2")
os.makedirs(DEST, exist_ok=True)

artifacts = ["best.pt", "last.pt", "metrics.json"]
for a in artifacts:
    if os.path.exists(a):
        shutil.copy(a, os.path.join(DEST, a))
        print(f"✅ {a} → {DEST}/{a}")

print(f"\\n📦 Final artifacts in: {DEST}")
for f in sorted(os.listdir(DEST)):
    p = os.path.join(DEST, f)
    print(f"  {f}  ({os.path.getsize(p) / 1024 / 1024:.1f} MB)")

# On Kaggle, /kaggle/working contents surface in the Output tab for download.
if ON_KAGGLE:
    for a in artifacts:
        if os.path.exists(a):
            shutil.copy(a, f"/kaggle/working/{a}")
    print("\\n📦 /kaggle/working/ has best.pt / last.pt / metrics.json for download.")
""")


# ─────────────────────────────────────────────────────────────────────
# Assemble + write
# ─────────────────────────────────────────────────────────────────────
nb = {
    "cells":      cells,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language":     "python",
            "name":         "python3",
        },
        "language_info": {
            "name": "python",
            "version": "3.10",
        },
    },
    "nbformat":         4,
    "nbformat_minor":   5,
}

NB_PATH = Path("C:/Users/bhagg/Desktop/pneumonia/notebooks/train_effformer_kermany.ipynb")
NB_PATH.parent.mkdir(parents=True, exist_ok=True)
NB_PATH.write_text(json.dumps(nb, indent=1) + "\n", encoding="utf-8")

# Copy to Downloads
DL = Path("C:/Users/bhagg/Downloads/train_effformer_kermany.ipynb")
DL.parent.mkdir(parents=True, exist_ok=True)
shutil.copy(NB_PATH, DL)

print(f"Wrote: {NB_PATH}  ({NB_PATH.stat().st_size / 1024:.1f} KB, {len(cells)} cells)")
print(f"Copied: {DL}")
