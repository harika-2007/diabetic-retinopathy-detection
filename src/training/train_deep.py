"""Train and evaluate a deep model for 5-grade DR classification.

Examples::

    # the original MobileNetV2 transfer-learning experiment, on IDRiD
    python -m src.training.train_deep --arch mobilenet_v2 --name mobilenet_v2

    # pre-train on APTOS, then fine-tune that checkpoint on IDRiD
    python -m src.training.train_deep --arch mobilenet_v2 --name mobilenet_v2_aptos_pre \
        --train-datasets aptos --image-size 224 --epochs 15
    python -m src.training.train_deep --arch mobilenet_v2 --name mobilenet_v2_aptos_ft \
        --init-from models/mobilenet_v2_aptos_pre.pt
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import cohen_kappa_score
from torch.utils.data import DataLoader

from ..data.dataset_loader import FundusDataset, load_manifest
from ..models.deep_models import ARCHS, IMAGENET_MEAN, IMAGENET_STD, build_model
from ..utils.config import Config
from ..utils.metrics import compute_metrics

LABELS = {"custom_cnn": "Custom CNN (from scratch)", "mobilenet_v2": "MobileNetV2",
          "efficientnet_b0": "EfficientNet-B0"}


class GPUAugment(nn.Module):
    """Batch augmentation on the GPU, followed by ImageNet normalisation.

    One bilinear resampling applies a random rotation, zoom, shift and flips;
    brightness, contrast and saturation are then jittered. Fundus photographs
    have no canonical orientation, so flips and rotations are label-preserving.
    Running this on the GPU keeps an epoch to a few seconds.
    """

    def __init__(self, train: bool):
        super().__init__()
        self.augment = train
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.float() / 255.0
        if self.augment:
            b, dev = x.shape[0], x.device

            def uniform(lo, hi):
                return torch.empty(b, device=dev).uniform_(lo, hi)

            def sign():
                return torch.where(torch.rand(b, device=dev) < 0.5, -1.0, 1.0)

            angle = torch.deg2rad(uniform(-25, 25))
            inv_zoom = 1.0 / uniform(1.0, 1.25)
            cos, sin = torch.cos(angle) * inv_zoom, torch.sin(angle) * inv_zoom
            theta = torch.stack([
                torch.stack([cos * sign(), -sin, uniform(-0.06, 0.06)], dim=1),
                torch.stack([sin, cos * sign(), uniform(-0.06, 0.06)], dim=1),
            ], dim=1)
            grid = nn.functional.affine_grid(theta, list(x.shape), align_corners=False)
            x = nn.functional.grid_sample(x, grid, mode="bilinear", padding_mode="zeros",
                                          align_corners=False)
            x = x * uniform(0.8, 1.2).view(b, 1, 1, 1)                          # brightness
            mean = x.mean(dim=(1, 2, 3), keepdim=True)
            x = (x - mean) * uniform(0.8, 1.2).view(b, 1, 1, 1) + mean          # contrast
            gray = x.mean(dim=1, keepdim=True)
            x = (x - gray) * uniform(0.8, 1.2).view(b, 1, 1, 1) + gray          # saturation
            x = x.clamp(0, 1)
        return (x - self.mean) / self.std


@torch.no_grad()
def predict(model, loader, device, tta: bool = True):
    """Class probabilities, true labels and mean loss. ``tta`` averages the
    prediction with that of the horizontally flipped image."""
    model.eval()
    prep = GPUAugment(train=False).to(device)
    probs, labels, loss_sum = [], [], 0.0
    for x, y in loader:
        x = prep(x.to(device, non_blocking=True))
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            logits = model(x)
            p = torch.softmax(logits.float(), 1)
            if tta:
                p = (p + torch.softmax(model(torch.flip(x, dims=[3])).float(), 1)) / 2
        loss_sum += nn.functional.cross_entropy(logits.float().cpu(), y, reduction="sum").item()
        probs.append(p.cpu().numpy())
        labels.append(y.numpy())
    labels = np.concatenate(labels)
    return np.concatenate(probs), labels, loss_sum / len(labels)


def train(args) -> dict:
    seed = Config.TRAINING["random_state"] if args.seed is None else args.seed
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    augment = GPUAugment(train=True).to(device)
    size = args.image_size

    train_df = load_manifest(split="train")
    train_df = train_df[train_df["dataset"].isin(args.train_datasets)]
    val_df = load_manifest(split="val")
    val_df = val_df[val_df["dataset"].isin(args.train_datasets)]
    train_ds, val_ds = FundusDataset(train_df, size), FundusDataset(val_df, size)
    gen = torch.Generator().manual_seed(seed)
    train_dl = DataLoader(train_ds, args.batch_size, shuffle=True, drop_last=True, generator=gen,
                          pin_memory=device.type == "cuda")
    val_dl = DataLoader(val_ds, args.batch_size * 2)

    init = None
    if args.init_from:
        init = torch.load(args.init_from, map_location="cpu")
        model = build_model(init["arch"], pretrained=False)
        model.load_state_dict(init["state_dict"])
        args.arch = init["arch"]
    else:
        model = build_model(args.arch, pretrained=not args.no_pretrained)
    model.to(device)

    # Square-root inverse-frequency class weights: rare grades count for more
    # without letting the 16 "Mild" training images dominate the loss.
    counts = np.bincount(train_ds.labels, minlength=Config.NUM_CLASSES).astype(float)
    weights = np.sqrt(counts.sum() / (Config.NUM_CLASSES * np.maximum(counts, 1)))
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float, device=device),
                                    label_smoothing=0.1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    steps = args.epochs * len(train_dl)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=args.lr, total_steps=steps,
                                                    pct_start=0.15, anneal_strategy="cos")
    scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda")

    history = {k: [] for k in ("train_loss", "train_accuracy", "val_loss", "val_accuracy", "val_qwk")}
    best = {"qwk": -2.0, "loss": float("inf"), "epoch": 0, "state": None}
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        t_epoch = time.time()
        model.train()
        run_loss, correct, seen = 0.0, 0, 0
        for x, y in train_dl:
            x, y = augment(x.to(device, non_blocking=True)), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                logits = model(x)
                loss = criterion(logits.float(), y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            run_loss += loss.item() * len(y)
            correct += (logits.argmax(1) == y).sum().item()
            seen += len(y)

        probs, labels, val_loss = predict(model, val_dl, device, tta=False)
        pred = probs.argmax(1)
        qwk = float(cohen_kappa_score(labels, pred, weights="quadratic"))
        history["train_loss"].append(run_loss / seen)
        history["train_accuracy"].append(correct / seen)
        history["val_loss"].append(val_loss)
        history["val_accuracy"].append(float((pred == labels).mean()))
        history["val_qwk"].append(qwk)
        improved = qwk > best["qwk"] + 1e-4 or (abs(qwk - best["qwk"]) <= 1e-4 and val_loss < best["loss"])
        if improved:
            best = {"qwk": qwk, "loss": val_loss, "epoch": epoch,
                    "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}
        print(f"epoch {epoch:3d}/{args.epochs}  train loss {run_loss / seen:.3f} acc {correct / seen:.3f}  "
              f"val loss {val_loss:.3f} acc {history['val_accuracy'][-1]:.3f} qwk {qwk:.3f}"
              f"  {time.time() - t_epoch:.1f}s{'  *' if improved else ''}", flush=True)
        if epoch - best["epoch"] >= args.patience:
            print(f"No validation improvement for {args.patience} epochs - stopping early.")
            break
    train_seconds = time.time() - t0

    model.load_state_dict(best["state"])
    ckpt_path = Path(Config.MODELS_DIR) / f"{args.name}.pt"
    ckpt_path.parent.mkdir(exist_ok=True)
    torch.save({"arch": args.arch, "state_dict": best["state"], "image_size": args.image_size,
                "class_names": Config.CLASS_NAMES, "mean": IMAGENET_MEAN, "std": IMAGENET_STD,
                "name": args.name}, ckpt_path)

    results = Path(Config.RESULTS_DIR)
    (results / "metrics").mkdir(parents=True, exist_ok=True)
    (results / "predictions").mkdir(parents=True, exist_ok=True)
    report = {
        "name": args.name, "label": args.label or LABELS[args.arch], "family": "deep",
        "arch": args.arch, "description": args.description or "",
        "train_data": " + ".join(d.upper() if d != "idrid" else "IDRiD" for d in args.train_datasets)
                      + f" train split ({len(train_ds)} images)",
        "init_from": Path(args.init_from).name if args.init_from else
                     ("random" if args.arch == "custom_cnn" or args.no_pretrained else "ImageNet"),
        "params": {"image_size": args.image_size, "batch_size": args.batch_size, "lr": args.lr,
                   "weight_decay": args.weight_decay, "epochs_run": len(history["val_qwk"]),
                   "best_epoch": best["epoch"], "seed": seed,
                   "n_parameters": sum(p.numel() for p in model.parameters())},
        "history": history, "train_seconds": round(train_seconds, 1),
        "checkpoint_mb": round(ckpt_path.stat().st_size / 1e6, 1),
        "val": {}, "test": {},
    }
    for ds_name in args.eval_datasets:
        for split in ("val", "test"):
            df = load_manifest(ds_name, split)
            dl = DataLoader(FundusDataset(df, size), args.batch_size * 2)
            probs, labels, _ = predict(model, dl, device, tta=True)
            report[split][ds_name] = compute_metrics(labels, probs)
            if split == "test":
                pred = pd.DataFrame(probs, columns=[f"p{i}" for i in range(Config.NUM_CLASSES)])
                pred.insert(0, "grade", labels)
                pred.insert(0, "image_id", df["image_id"].to_numpy())
                pred.to_csv(results / "predictions" / f"{args.name}_{ds_name}_test.csv", index=False)
        m = report["test"][ds_name]
        print(f"[{args.name}] {ds_name} test: acc {m['accuracy']:.3f}  QWK {m['qwk']:.3f}  "
              f"macro-F1 {m['macro_f1']:.3f}  referable AUC {m['referable_auc']:.3f}")
    (results / "metrics" / f"{args.name}.json").write_text(json.dumps(report, indent=2))
    del model, optimizer
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return report


def parse_args(argv=None):
    mp = Config.MODEL_PARAMS
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--arch", choices=ARCHS, default="mobilenet_v2")
    p.add_argument("--name", required=True, help="run name; used for the checkpoint and result files")
    p.add_argument("--label", default=None, help="display name for reports")
    p.add_argument("--description", default=None)
    p.add_argument("--train-datasets", nargs="+", default=["idrid"], choices=["idrid", "aptos", "aptos_hr"])
    p.add_argument("--eval-datasets", nargs="+", default=["idrid"], choices=["idrid", "aptos", "aptos_hr"])
    p.add_argument("--init-from", default=None, help="checkpoint to fine-tune from")
    p.add_argument("--no-pretrained", action="store_true", help="skip ImageNet weights")
    p.add_argument("--image-size", type=int, default=mp["image_size"])
    p.add_argument("--batch-size", type=int, default=mp["batch_size"])
    p.add_argument("--epochs", type=int, default=mp["epochs"])
    p.add_argument("--lr", type=float, default=mp["learning_rate"])
    p.add_argument("--weight-decay", type=float, default=mp["weight_decay"])
    p.add_argument("--patience", type=int, default=12)
    p.add_argument("--seed", type=int, default=None)
    return p.parse_args(argv)


if __name__ == "__main__":
    train(parse_args())
