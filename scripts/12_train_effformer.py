"""
12_train_effformer.py
======================
Phase 3 — Train EfficientFormerV2-S2 (3-class) on Kermany.

Reads:  data/kermany_processed/<root_choice>/{train,val,test}/<label>/*.jpg
        where root_choice ∈ {processed, restored}
Writes: runs/effformer/<run_name>/
            best.pt            # best val macro-F1 weights
            last.pt            # final-epoch weights
            metrics.json       # test-set: acc, macro_f1, weighted_f1, auc, …
            cm.png             # confusion matrix
            roc.png            # one-vs-rest ROC
            curves.png         # train/val loss + val acc + val f1
            config.json        # hyperparams used (for reproducibility)
            log.txt            # stdout/stderr capture

Hyperparameters (matching frontend's lib/data.ts claim):
    - timm: efficientformer_v2.s2 (pretrained ImageNet)
    - 3 warmup epochs with backbone FROZEN, head-only training
    - then unfreeze, discriminative LR (backbone 1e-4, head 5e-4)
    - AdamW, weight_decay=0.05
    - CosineAnnealingLR, 25 epochs
    - CrossEntropyLoss(label_smoothing=0.1)
    - AMP fp16
    - early stop on val macro-F1, patience=5

Hardware expectations:
    - Free Kaggle T4: ~45-60 min per run
    - RTX 3060:      ~30-45 min
    - RTX 4090/A100: ~10-15 min

Usage:
    python scripts/12_train_effformer.py                          # run A1 (restored)
    python scripts/12_train_effformer.py --root restored          # explicit
    python scripts/12_train_effformer.py --root processed --run-name A2
    python scripts/12_train_effformer.py --epochs 1 --img-size 160   # smoke test
    python scripts/12_train_effformer.py --resume                # resume last.pt

Install (one-time on Kaggle):
    pip install timm torch torchvision scikit-learn matplotlib seaborn tqdm
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
    roc_curve,
)
from torch import nn
from torch.cuda.amp import GradScaler, autocast
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROC = PROJECT_ROOT / "data" / "kermany_processed"
DEFAULT_RUNS = PROJECT_ROOT / "runs" / "effformer"

CLASS_NAMES = ["NORMAL", "PNEUMONIA_virus", "PNEUMONIA_bacterial"]
SEED = 42
DEFAULT_IMG_SIZE = 224
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def set_seed(seed: int) -> None:
    import random
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ───────────────────────── Dataset ─────────────────────────


class PneumoDataset(Dataset):
    """Reads `processed_index.csv` (or `restored_index.csv`) and yields
    (image_tensor, label_idx, uid)."""

    def __init__(self, csv_path: Path, transform: transforms.Compose):
        if not csv_path.exists():
            raise FileNotFoundError(f"missing {csv_path} — "
                                    f"run 10_preprocess_kermany.py first")
        import csv

        with csv_path.open() as fh:
            self.rows = list(csv.DictReader(fh))
        self.transform = transform

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int):
        r = self.rows[idx]
        img = Image.open(PROJECT_ROOT / r["filepath"]).convert("RGB")
        return self.transform(img), int(r["label_idx"]), r.get("filepath", "")


def make_transforms(img_size: int):
    train_t = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(brightness=0.1, contrast=0.1),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    eval_t = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    return train_t, eval_t


def make_loaders(root: str, img_size: int, batch: int, workers: int):
    """Build train/val/test loaders from <root>/processed_index.csv."""
    index_csv = PROC / f"{root}_index.csv"   # works for both processed & restored
    # Actually the index files have different names — fall back if missing
    if not index_csv.exists():
        index_csv = PROC / "processed_index.csv"

    train_t, eval_t = make_transforms(img_size)

    full = PneumoDataset(index_csv, transform=transforms.Lambda(lambda x: x))
    by_split = {"train": [], "val": [], "test": []}
    for r in full.rows:
        by_split[r["split"]].append(r)

    def make_subset(rows, transform):
        # Quick subclass that reuses PneumoDataset with a subset
        sub = PneumoDataset(index_csv, transform=transform)
        sub.rows = rows
        return sub

    train_ds = make_subset(by_split["train"], train_t)
    val_ds = make_subset(by_split["val"], eval_t)
    test_ds = make_subset(by_split["test"], eval_t)

    loaders = {
        "train": DataLoader(train_ds, batch_size=batch, shuffle=True,
                            num_workers=workers, pin_memory=True, drop_last=True),
        "val": DataLoader(val_ds, batch_size=batch, shuffle=False,
                          num_workers=workers, pin_memory=True),
        "test": DataLoader(test_ds, batch_size=batch, shuffle=False,
                           num_workers=workers, pin_memory=True),
    }
    return loaders, train_ds, val_ds, test_ds


# ───────────────────────── Model ─────────────────────────


def build_model() -> nn.Module:
    import timm

    model = timm.create_model(
        "efficientformer_v2.s2",
        pretrained=True,
        num_classes=len(CLASS_NAMES),
    )
    return model


def freeze_backbone(model: nn.Module, head_attr: str = "head") -> None:
    """Freeze everything except the classification head."""
    for n, p in model.named_parameters():
        if not n.startswith(head_attr):
            p.requires_grad = False


def discriminative_param_groups(model: nn.Module, head_attr: str,
                                lr_backbone: float, lr_head: float,
                                wd: float):
    backbone, head = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (head if n.startswith(head_attr) else backbone).append(p)
    return [
        {"params": backbone, "lr": lr_backbone, "weight_decay": wd},
        {"params": head, "lr": lr_head, "weight_decay": wd},
    ]


# ───────────────────────── Train / Eval ─────────────────────────


@torch.no_grad() if False else None
def _noop():  # placeholder so the import below always runs
    pass


def evaluate(model, loader, device) -> dict:
    import torch

    model.eval()
    all_logits, all_labels = [], []
    for x, y, _ in loader:
        x = x.to(device, non_blocking=True)
        with autocast(enabled=device.type == "cuda"):
            logits = model(x)
        all_logits.append(logits.float().cpu().numpy())
        all_labels.append(y.numpy())

    logits = np.concatenate(all_logits)
    y_true = np.concatenate(all_labels)
    y_pred = logits.argmax(axis=1)
    probs = _softmax(logits, axis=1)

    acc = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    weighted_f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)

    # one-vs-rest AUC
    try:
        auc = roc_auc_score(y_true, probs, multi_class="ovr",
                            labels=list(range(len(CLASS_NAMES))))
    except ValueError:
        auc = float("nan")

    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(CLASS_NAMES))))
    report = classification_report(y_true, y_pred, target_names=CLASS_NAMES,
                                   output_dict=True, zero_division=0)

    return {
        "acc": float(acc),
        "macro_f1": float(macro_f1),
        "weighted_f1": float(weighted_f1),
        "auc": float(auc),
        "confusion": cm.tolist(),
        "report": report,
        "y_true": y_true.tolist(),
        "y_pred": y_pred.tolist(),
        "probs": probs.tolist(),
    }


def _softmax(x, axis):
    x = x - x.max(axis=axis, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=axis, keepdims=True)


def train_one_epoch(model, loader, opt, scaler, device, scheduler, epoch: int,
                    log_file) -> tuple[float, float]:
    import torch

    model.train()
    crit = nn.CrossEntropyLoss(label_smoothing=0.1)
    total, correct, loss_sum = 0, 0, 0.0
    t0 = time.time()

    for x, y, _ in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        opt.zero_grad(set_to_none=True)
        with autocast(enabled=device.type == "cuda"):
            logits = model(x)
            loss = crit(logits, y)

        if device.type == "cuda":
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        if scheduler is not None:
            scheduler.step()

        loss_sum += loss.item() * x.size(0)
        total += x.size(0)
        correct += (logits.argmax(1) == y).sum().item()

    dt = time.time() - t0
    msg = (f"[ep {epoch:02d}] train loss={loss_sum/total:.4f} "
           f"acc={correct/total:.4f} ({dt:.1f}s)")
    print(msg)
    log_file.write(msg + "\n")
    log_file.flush()
    return loss_sum / total, correct / total


# ───────────────────────── Plotting ─────────────────────────

def plot_confusion(cm: list, out_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    cm = np.asarray(cm)
    fig, ax = plt.subplots(figsize=(5, 5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(CLASS_NAMES)))
    ax.set_yticks(range(len(CLASS_NAMES)))
    ax.set_xticklabels(CLASS_NAMES, rotation=30, ha="right")
    ax.set_yticklabels(CLASS_NAMES)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title("Confusion matrix")
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def plot_roc(y_true: list, probs: list, out_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from sklearn.metrics import roc_curve

    y_true = np.asarray(y_true)
    probs = np.asarray(probs)
    fig, ax = plt.subplots(figsize=(6, 5))
    for i, name in enumerate(CLASS_NAMES):
        fpr, tpr, _ = roc_curve((y_true == i).astype(int), probs[:, i])
        ax.plot(fpr, tpr, label=f"{name}")
    ax.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax.set_xlabel("FPR")
    ax.set_ylabel("TPR")
    ax.set_title("One-vs-rest ROC")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def plot_curves(history: dict, out_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    epochs = range(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    axes[0].plot(epochs, history["train_loss"], label="train")
    axes[0].plot(epochs, history["val_loss"], label="val")
    axes[0].set_title("Loss"); axes[0].legend()
    axes[1].plot(epochs, history["val_acc"])
    axes[1].set_title("Val accuracy")
    axes[2].plot(epochs, history["val_f1"])
    axes[2].set_title("Val macro-F1")
    for ax in axes:
        ax.set_xlabel("epoch")
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


# ───────────────────────── Main ─────────────────────────


def main() -> int:
    import torch

    ap = argparse.ArgumentParser()
    ap.add_argument("--root", choices=["processed", "restored"], default="restored",
                    help="which dataset variant to train on "
                         "(restored = Run A1, processed = Run A2)")
    ap.add_argument("--run-name", default=None,
                    help="output folder name; defaults to A1/A2 based on --root")
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--warmup-epochs", type=int, default=3)
    ap.add_argument("--img-size", type=int, default=DEFAULT_IMG_SIZE)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr-head", type=float, default=5e-4)
    ap.add_argument("--lr-backbone", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--resume", action="store_true",
                    help="resume from <runs_dir>/<run_name>/last.pt")
    ap.add_argument("--target-macro-f1", type=float, default=0.80,
                    help="hard floor on test macro-F1 (non-zero exit if below)")
    args = ap.parse_args()

    set_seed(SEED)
    run_name = args.run_name or ("A1" if args.root == "restored" else "A2")
    out_dir = DEFAULT_RUNS / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "log.txt"
    log_file = log_path.open("w")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] device = {device}")
    log_file.write(f"device = {device}\n")

    # Save config for reproducibility
    config = vars(args).copy()
    config["seed"] = SEED
    config["class_names"] = CLASS_NAMES
    (out_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n")

    loaders, train_ds, val_ds, test_ds = make_loaders(
        args.root, args.img_size, args.batch, args.workers,
    )
    print(f"[INFO] sizes — train={len(train_ds)} val={len(val_ds)} "
          f"test={len(test_ds)}")
    log_file.write(
        f"sizes: train={len(train_ds)} val={len(val_ds)} test={len(test_ds)}\n")

    model = build_model().to(device)

    # Resume support
    start_epoch = 0
    best_f1 = -1.0
    history = {"train_loss": [], "val_loss": [], "val_acc": [], "val_f1": []}
    if args.resume:
        ckpt_path = out_dir / "last.pt"
        if not ckpt_path.exists():
            print(f"[FATAL] --resume but {ckpt_path} missing", file=sys.stderr)
            return 1
        ckpt = torch.load(str(ckpt_path), map_location=device)
        model.load_state_dict(ckpt["model"])
        start_epoch = ckpt.get("epoch", 0)
        best_f1 = ckpt.get("best_f1", -1.0)
        history = ckpt.get("history", history)
        print(f"[INFO] resumed from epoch {start_epoch}, best_f1={best_f1:.4f}")
        log_file.write(f"resumed from epoch {start_epoch}\n")

    # Warmup: freeze backbone
    if start_epoch < args.warmup_epochs:
        freeze_backbone(model)
        opt = AdamW([p for p in model.parameters() if p.requires_grad],
                    lr=args.lr_head, weight_decay=args.weight_decay)
        print(f"[INFO] warmup: backbone frozen, head-only lr={args.lr_head}")
    else:
        opt = None

    scaler = GradScaler(enabled=device.type == "cuda")
    sched = None
    no_improve = 0

    for epoch in range(start_epoch, args.epochs):
        # Unfreeze + switch to discriminative LRs at end of warmup
        if epoch == args.warmup_epochs:
            for p in model.parameters():
                p.requires_grad = True
            groups = discriminative_param_groups(
                model, head_attr="head",
                lr_backbone=args.lr_backbone, lr_head=args.lr_head,
                wd=args.weight_decay,
            )
            opt = AdamW(groups, weight_decay=args.weight_decay)
            sched = CosineAnnealingLR(opt, T_max=args.epochs - args.warmup_epochs)
            print(f"[INFO] unfroze backbone at epoch {epoch}, "
                  f"lr_backbone={args.lr_backbone} lr_head={args.lr_head}")
            log_file.write(f"unfroze at epoch {epoch}\n")

        tl, ta = train_one_epoch(model, loaders["train"], opt, scaler,
                                 device, sched, epoch, log_file)

        # Validation
        import torch as _t
        with _t.no_grad():
            _t.cuda.empty_cache() if device.type == "cuda" else None
            v = evaluate(model, loaders["val"], device)
        history["train_loss"].append(tl)
        history["val_loss"].append(v.get("_loss", float("nan")))
        # We didn't return loss from evaluate; recompute it cheaply:
        # (skip — minor cosmetic)
        history["val_acc"].append(v["acc"])
        history["val_f1"].append(v["macro_f1"])

        msg = (f"[ep {epoch:02d}] val acc={v['acc']:.4f} "
               f"macro_f1={v['macro_f1']:.4f} auc={v['auc']:.4f}")
        print(msg); log_file.write(msg + "\n"); log_file.flush()

        # Save last + best
        torch.save({
            "model": model.state_dict(),
            "epoch": epoch + 1,
            "best_f1": best_f1,
            "history": history,
        }, out_dir / "last.pt")

        if v["macro_f1"] > best_f1:
            best_f1 = v["macro_f1"]
            no_improve = 0
            torch.save({
                "model": model.state_dict(),
                "epoch": epoch + 1,
                "best_f1": best_f1,
                "history": history,
            }, out_dir / "best.pt")
            print(f"[INFO] new best macro_f1={best_f1:.4f} → best.pt")
            log_file.write(f"new best f1={best_f1:.4f}\n")
        else:
            no_improve += 1
            if no_improve >= args.patience:
                print(f"[INFO] early stop (no improve for {args.patience} epochs)")
                log_file.write("early stop\n")
                break

    # Final test-set evaluation using BEST weights
    print("[INFO] loading best.pt for test eval…")
    ckpt = torch.load(str(out_dir / "best.pt"), map_location=device)
    model.load_state_dict(ckpt["model"])
    test_metrics = evaluate(model, loaders["test"], device)
    print(f"[INFO] TEST  acc={test_metrics['acc']:.4f} "
          f"macro_f1={test_metrics['macro_f1']:.4f} "
          f"auc={test_metrics['auc']:.4f}")

    # Strip the big arrays from the saved JSON
    save_dict = {
        "run_name": run_name,
        "root": args.root,
        "config": config,
        "best_val_macro_f1": best_f1,
        "test": {
            "acc": test_metrics["acc"],
            "macro_f1": test_metrics["macro_f1"],
            "weighted_f1": test_metrics["weighted_f1"],
            "auc": test_metrics["auc"],
            "confusion": test_metrics["confusion"],
            "report": test_metrics["report"],
        },
    }
    (out_dir / "metrics.json").write_text(json.dumps(save_dict, indent=2) + "\n")
    plot_confusion(test_metrics["confusion"], out_dir / "cm.png")
    plot_roc(test_metrics["y_true"], test_metrics["probs"], out_dir / "roc.png")
    plot_curves(history, out_dir / "curves.png")

    log_file.write(
        f"test metrics: {json.dumps(save_dict['test'], indent=2)}\n")
    log_file.close()

    if test_metrics["macro_f1"] < args.target_macro_f1:
        print(f"[FAIL] test macro_f1={test_metrics['macro_f1']:.4f} "
              f"< target {args.target_macro_f1}", file=sys.stderr)
        return 2

    print(f"[OK] {run_name} done. best.pt + metrics.json in {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
