"""Reproduce every experiment end to end.

    python -m src.pipeline                 # download, prepare, train all, report
    python -m src.pipeline --skip-existing # resume: keep runs that already have results
    python -m src.pipeline --only report   # just rebuild the summary and figures

Steps: download -> prepare -> classical -> deep -> cv -> report

The optional full-resolution APTOS experiment needs `python -m src.data.aptos_hr`
(about 9 GB of downloads) first; its runs are skipped when that data is absent.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from .utils.config import Config

STEPS = ("download", "prepare", "classical", "deep", "cv", "report")

# Each deep experiment is a list of command-line arguments for train_deep.
DEEP_RUNS = [
    ["--arch", "custom_cnn", "--name", "custom_cnn", "--lr", "5e-4", "--epochs", "60", "--patience", "60",
     "--description", "The original notebook's 3-convolution network, trained from scratch on IDRiD."],
    ["--arch", "mobilenet_v2", "--name", "mobilenet_v2",
     "--description", "ImageNet-pretrained MobileNetV2 fine-tuned end to end on IDRiD at 448 px "
                      "(the original project's transfer-learning idea, completed)."],
    ["--arch", "efficientnet_b0", "--name", "efficientnet_b0",
     "--description", "ImageNet-pretrained EfficientNet-B0 fine-tuned end to end on IDRiD at 448 px."],
    # Domain pre-training on the larger APTOS set, then fine-tuning on IDRiD.
    ["--arch", "mobilenet_v2", "--name", "mobilenet_v2_aptos_pre", "--label", "MobileNetV2 (APTOS only)",
     "--train-datasets", "aptos", "--eval-datasets", "aptos", "idrid", "--image-size", "224",
     "--batch-size", "32", "--epochs", "20",
     "--description", "MobileNetV2 trained only on APTOS 2019 at 224 px. Its IDRiD score is a "
                      "zero-shot cross-dataset test: it never saw an IDRiD image."],
    ["--name", "mobilenet_v2_aptos_ft", "--label", "MobileNetV2 (APTOS pre-training + IDRiD)",
     "--init-from", str(Path(Config.MODELS_DIR) / "mobilenet_v2_aptos_pre.pt"), "--lr", "2e-4",
     "--description", "The APTOS-trained MobileNetV2 fine-tuned on IDRiD at 448 px."],
    ["--arch", "efficientnet_b0", "--name", "efficientnet_b0_aptos_pre", "--label", "EfficientNet-B0 (APTOS only)",
     "--train-datasets", "aptos", "--eval-datasets", "aptos", "idrid", "--image-size", "224",
     "--batch-size", "32", "--epochs", "20",
     "--description", "EfficientNet-B0 trained only on APTOS 2019 at 224 px; IDRiD score is zero-shot."],
    ["--name", "efficientnet_b0_aptos_ft", "--label", "EfficientNet-B0 (APTOS pre-training + IDRiD)",
     "--init-from", str(Path(Config.MODELS_DIR) / "efficientnet_b0_aptos_pre.pt"), "--lr", "2e-4",
     "--description", "The APTOS-trained EfficientNet-B0 fine-tuned on IDRiD at 448 px."],
]


M = Path(Config.MODELS_DIR)

# Optional pre-training on full-resolution APTOS (only if src.data.aptos_hr has been run).
HR_RUNS = [
    ["--arch", "efficientnet_b0", "--name", "efficientnet_b0_aptoshr_pre",
     "--label", "EfficientNet-B0 (full-res APTOS only)", "--train-datasets", "aptos_hr",
     "--image-size", "448", "--epochs", "12",
     "--description", "EfficientNet-B0 trained only on full-resolution APTOS 2019 at 448 px; "
                      "its IDRiD score is zero-shot."],
]

# 5-fold cross-validated ensembles on IDRiD (arguments for train_cv).
CV_RUNS = [
    ["--name", "mnv2_cv5", "--arch", "mobilenet_v2",
     "--description", "Five ImageNet-pretrained MobileNetV2 models, one per cross-validation fold, averaged."],
    ["--name", "effb0_cv5", "--arch", "efficientnet_b0",
     "--description", "Five ImageNet-pretrained EfficientNet-B0 models, one per cross-validation fold, averaged."],
    ["--name", "effb0_aptos_cv5", "--init-from", str(M / "efficientnet_b0_aptos_pre.pt"),
     "--label", "EfficientNet-B0 5-fold ensemble (APTOS 224 px pre-training)",
     "--description", "Five EfficientNet-B0 models started from the APTOS (224 px) checkpoint, one per fold, averaged."],
    ["--name", "effb0_aptoshr_cv5", "--init-from", str(M / "efficientnet_b0_aptoshr_pre.pt"),
     "--label", "EfficientNet-B0 5-fold ensemble (full-res APTOS pre-training)",
     "--description", "Five EfficientNet-B0 models started from the full-resolution APTOS checkpoint, "
                      "one per fold, averaged."],
]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="+", choices=STEPS, default=list(STEPS))
    ap.add_argument("--skip-existing", action="store_true")
    args = ap.parse_args()
    metrics_dir = Path(Config.RESULTS_DIR) / "metrics"

    if "download" in args.only:
        from .data.download import download
        download(["idrid", "aptos"])
    if "prepare" in args.only:
        from .data.prepare import MANIFEST, prepare
        if not (args.skip_existing and MANIFEST.exists()):
            prepare()
    if "classical" in args.only:
        if not (args.skip_existing and (metrics_dir / "classical_svm.json").exists()):
            from .training.train_classical import main as train_classical
            train_classical()
    if "deep" in args.only:
        from .training.train_deep import parse_args, train
        for run in DEEP_RUNS:
            name = run[run.index("--name") + 1]
            if args.skip_existing and (metrics_dir / f"{name}.json").exists():
                print(f"[skip] {name}")
                continue
            print(f"\n=== {name} ===", flush=True)
            train(parse_args(run))
    if "cv" in args.only:
        from .data.dataset_loader import load_manifest
        from .training import train_cv, train_deep

        have_hr = (load_manifest()["dataset"] == "aptos_hr").any()
        for run in HR_RUNS if have_hr else []:
            name = run[run.index("--name") + 1]
            if not (args.skip_existing and (metrics_dir / f"{name}.json").exists()):
                print(f"\n=== {name} ===", flush=True)
                train_deep.train(train_deep.parse_args(run + ["--eval-datasets", "idrid"]))
        for run in CV_RUNS:
            name = run[run.index("--name") + 1]
            if "--init-from" in run and not Path(run[run.index("--init-from") + 1]).exists():
                print(f"[skip] {name}: starting checkpoint not available")
                continue
            if args.skip_existing and (metrics_dir / f"{name}.json").exists():
                print(f"[skip] {name}")
                continue
            print(f"\n=== {name} ===", flush=True)
            train_cv.run(train_cv.parse_args(run))
    if "report" in args.only:
        from .training.report import build_report
        build_report()


if __name__ == "__main__":
    main()
