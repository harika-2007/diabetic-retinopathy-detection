"""K-fold cross-validated ensemble on IDRiD.

The 413 official training images are split into K stratified folds. K models
are trained, each on K-1 folds, with a fixed schedule and no checkpoint
picking, so every training image gets exactly one prediction from a model
that never saw it ("out-of-fold"). That gives:

* an honest validation estimate on all 413 images instead of 83, and
* K models whose averaged probabilities are scored once on the official test set.

    python -m src.training.train_cv --name effb0_cv --init-from models/efficientnet_b0_aptos_pre.pt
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
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader, Subset

from ..data.dataset_loader import FundusDataset, load_manifest
from ..models.deep_models import ARCHS, IMAGENET_MEAN, IMAGENET_STD, build_model
from ..utils.config import Config
from ..utils.metrics import compute_metrics
from .train_deep import LABELS, GPUAugment, predict

K = Config.NUM_CLASSES


def _new_model(args):
    if args.init_from:
        init = torch.load(args.init_from, map_location="cpu")
        model = build_model(init["arch"], pretrained=False)
        model.load_state_dict(init["state_dict"])
        args.arch = init["arch"]
        return model
    return build_model(args.arch, pretrained=True)


def fit_fold(args, dev_ds, train_idx, val_idx, device, seed):
    """Train one model for a fixed number of epochs; return its final weights."""
    torch.manual_seed(seed)
    model = _new_model(args).to(device)
    augment = GPUAugment(train=True).to(device)
    gen = torch.Generator().manual_seed(seed)
    train_dl = DataLoader(Subset(dev_ds, train_idx), args.batch_size, shuffle=True, drop_last=True,
                          generator=gen, pin_memory=device.type == "cuda")
    val_dl = DataLoader(Subset(dev_ds, val_idx), args.batch_size * 2)

    counts = np.bincount(dev_ds.labels[train_idx], minlength=K).astype(float)
    weights = np.sqrt(counts.sum() / (K * np.maximum(counts, 1)))
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float, device=device),
                                    label_smoothing=0.1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=args.lr, pct_start=0.15,
                                                    total_steps=args.epochs * len(train_dl))
    scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda")

    hist = {"train_loss": [], "train_accuracy": [], "val_loss": [], "val_accuracy": []}
    for _ in range(args.epochs):
        model.train()
        loss_sum, correct, seen = 0.0, 0, 0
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
            loss_sum += loss.item() * len(y)
            correct += (logits.argmax(1) == y).sum().item()
            seen += len(y)
        # Monitoring only: these numbers never decide which weights are kept.
        probs, labels, val_loss = predict(model, val_dl, device, tta=False)
        hist["train_loss"].append(loss_sum / seen)
        hist["train_accuracy"].append(correct / seen)
        hist["val_loss"].append(val_loss)
        hist["val_accuracy"].append(float((probs.argmax(1) == labels).mean()))
    return model, hist


def run(args) -> dict:
    seed = Config.TRAINING["random_state"] if args.seed is None else args.seed
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dev_df = load_manifest("idrid", ["train", "val"])
    test_df = load_manifest("idrid", "test")
    dev_ds, test_ds = FundusDataset(dev_df, args.image_size), FundusDataset(test_df, args.image_size)
    test_dl = DataLoader(test_ds, args.batch_size * 2)
    y_dev, y_test = dev_ds.labels, test_ds.labels

    oof = np.zeros((len(y_dev), K))
    test_probs, states, hists, folds = [], [], [], []
    t0 = time.time()
    skf = StratifiedKFold(args.folds, shuffle=True, random_state=seed)
    for f, (tr, va) in enumerate(skf.split(np.zeros(len(y_dev)), y_dev)):
        model, hist = fit_fold(args, dev_ds, tr, va, device, seed + f)
        oof[va], _, _ = predict(model, DataLoader(Subset(dev_ds, va), args.batch_size * 2), device)
        p_test, _, _ = predict(model, test_dl, device)
        test_probs.append(p_test)
        hists.append(hist)
        states.append({k: v.detach().cpu().half() if v.is_floating_point() else v.detach().cpu()
                       for k, v in model.state_dict().items()})
        fv, ft = compute_metrics(y_dev[va], oof[va], n_boot=0), compute_metrics(y_test, p_test, n_boot=0)
        folds.append({"fold": f + 1, "n_val": int(len(va)), "val_accuracy": fv["accuracy"], "val_qwk": fv["qwk"],
                      "val_referable_auc": fv["referable_auc"], "test_accuracy": ft["accuracy"],
                      "test_qwk": ft["qwk"]})
        print(f"[{args.name}] fold {f + 1}/{args.folds}: held-out acc {fv['accuracy']:.3f} qwk {fv['qwk']:.3f}"
              f"  | this model alone on test: acc {ft['accuracy']:.3f} qwk {ft['qwk']:.3f}", flush=True)
        n_params = sum(p.numel() for p in model.parameters())
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    oof_m = compute_metrics(y_dev, oof)
    test_m = compute_metrics(y_test, np.mean(test_probs, axis=0))
    ckpt = Path(Config.MODELS_DIR) / f"{args.name}.pt"
    ckpt.parent.mkdir(exist_ok=True)
    torch.save({"arch": args.arch, "state_dicts": states, "image_size": args.image_size,
                "class_names": Config.CLASS_NAMES, "mean": IMAGENET_MEAN, "std": IMAGENET_STD,
                "name": args.name}, ckpt)

    def spread(key):
        v = [x[key] for x in folds]
        return {"mean": float(np.mean(v)), "std": float(np.std(v))}

    history = {k: np.mean([h[k] for h in hists], axis=0).tolist() for k in hists[0]}
    report = {
        "name": args.name, "family": "deep", "arch": args.arch, "ensemble": args.folds,
        "label": args.label or f"{LABELS[args.arch]} {args.folds}-fold ensemble",
        "description": args.description or "",
        "train_data": f"IDRiD train+val (413 images), {args.folds}-fold cross-validation",
        "init_from": Path(args.init_from).name if args.init_from else "ImageNet",
        "params": {"image_size": args.image_size, "batch_size": args.batch_size, "lr": args.lr,
                   "weight_decay": args.weight_decay, "epochs_run": args.epochs, "best_epoch": args.epochs,
                   "seed": seed, "n_parameters": n_params * args.folds},
        "history": history, "train_seconds": round(time.time() - t0, 1),
        "checkpoint_mb": round(ckpt.stat().st_size / 1e6, 1),
        "cv": {"folds": folds, "oof": oof_m,
               "fold_val_qwk": spread("val_qwk"), "fold_val_accuracy": spread("val_accuracy"),
               "single_model_test_qwk": spread("test_qwk"),
               "single_model_test_accuracy": spread("test_accuracy")},
        "val": {"idrid": oof_m}, "test": {"idrid": test_m},
    }
    results = Path(Config.RESULTS_DIR)
    (results / "metrics").mkdir(parents=True, exist_ok=True)
    (results / "predictions").mkdir(parents=True, exist_ok=True)
    (results / "metrics" / f"{args.name}.json").write_text(json.dumps(report, indent=2))
    for tag, df, y, p in (("idrid_test", test_df, y_test, np.mean(test_probs, axis=0)),
                          ("idrid_oof", dev_df, y_dev, oof)):
        out = pd.DataFrame(p, columns=[f"p{i}" for i in range(K)])
        out.insert(0, "grade", y)
        out.insert(0, "image_id", df["image_id"].to_numpy())
        out.to_csv(results / "predictions" / f"{args.name}_{tag}.csv", index=False)
    print(f"[{args.name}] out-of-fold (413): acc {oof_m['accuracy']:.3f} qwk {oof_m['qwk']:.3f} "
          f"auc {oof_m['referable_auc']:.3f} || ensemble on test (103): acc {test_m['accuracy']:.3f} "
          f"qwk {test_m['qwk']:.3f} macro-F1 {test_m['macro_f1']:.3f} auc {test_m['referable_auc']:.3f}", flush=True)
    return report


def parse_args(argv=None):
    mp = Config.MODEL_PARAMS
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--arch", choices=ARCHS, default="efficientnet_b0")
    p.add_argument("--name", required=True)
    p.add_argument("--label", default=None)
    p.add_argument("--description", default=None)
    p.add_argument("--init-from", default=None, help="checkpoint to fine-tune every fold from")
    p.add_argument("--folds", type=int, default=Config.TRAINING["cv_folds"])
    p.add_argument("--image-size", type=int, default=mp["image_size"])
    p.add_argument("--batch-size", type=int, default=mp["batch_size"])
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--weight-decay", type=float, default=mp["weight_decay"])
    p.add_argument("--seed", type=int, default=None)
    return p.parse_args(argv)


if __name__ == "__main__":
    run(parse_args())
