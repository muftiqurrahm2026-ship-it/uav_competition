#python train_yolo_model.py --model both --weights "models/yolov8.pt" --epochs 200 --batch 16 --imgsz 960 --device 0 --run-dir "runs/experiment_80_20"
"""Train separate vehicle and people detectors using disjoint prepared train/val splits.

Run prepare_training_data.py before training. This script validates every epoch,
logs periodic summaries, and retains checkpoints at a configurable interval.

Examples:
    python train_yolo_model.py --check
    python train_yolo_model.py --model both --epochs 200 --batch 16
    python train_yolo_model.py --model vehicles --resume
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any
PROJECT = Path(os.environ.get("UAV_PROJECT_ROOT", Path.cwd())).expanduser().resolve()
CLASSES = {
    "vehicles": ["car", "truck", "bus"],
    "people": ["pedestrian", "people"],
}
METRIC_KEYS = {
    "precision": "metrics/precision(B)",
    "recall": "metrics/recall(B)",
    "mAP50": "metrics/mAP50(B)",
    "mAP50_95": "metrics/mAP50-95(B)",
}
VAL_COLUMNS = ["epoch", "precision", "recall", "mAP50", "mAP50_95"]
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def project_path(raw: str) -> Path:
    p = Path(raw).expanduser()
    return p if p.is_absolute() else PROJECT / p


def check_dataset(task: str, root: Path) -> Path:
    """Check converted YOLO data and class names; use the converted task-specific class IDs."""
    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError("Missing PyYAML. Run: python -m pip install pyyaml") from exc

    folder = root / task
    data_yaml = folder / "data.yaml"
    if not data_yaml.is_file():
        raise FileNotFoundError(
            f"Missing {data_yaml}. Run prepare_training_data.py first."
        )
    config = yaml.safe_load(data_yaml.read_text(encoding="utf-8")) or {}
    names = config.get("names")
    if isinstance(names, dict):
        names = [names[k] for k in sorted(names, key=lambda x: int(x))]
    actual = [str(x).lower().strip() for x in names] if isinstance(names, list) else None
    if actual != CLASSES[task]:
        raise ValueError(
            f"Incorrect classes in {data_yaml}: {names!r}; expected {CLASSES[task]!r}. "
            "Re-run prepare_training_data.py."
        )
    for split in ("train", "val"):
        image_dir = folder / "images" / split
        label_dir = folder / "labels" / split
        if not image_dir.is_dir() or not label_dir.is_dir():
            raise FileNotFoundError(f"Missing prepared {split} images/labels in {folder}")
        if not any(p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES for p in image_dir.iterdir()):
            raise FileNotFoundError(f"No images found in {image_dir}")
    train_stems = {p.stem.casefold() for p in (folder / "images" / "train").iterdir()
                   if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES}
    val_stems = {p.stem.casefold() for p in (folder / "images" / "val").iterdir()
                 if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES}
    if train_stems & val_stems:
        raise ValueError(f"{task}: train/val image overlap detected")
    if not train_stems or not val_stems:
        raise ValueError(f"{task}: both train and validation splits must be non-empty")
    for split, stems in (("train", train_stems), ("val", val_stems)):
        label_stems = {p.stem.casefold() for p in (folder / "labels" / split).iterdir()
                       if p.is_file() and p.suffix.lower() == ".txt"}
        if label_stems != stems:
            raise ValueError(f"{task}: {split} image/label stems do not match")
    print(f"  Prepared splits: {len(train_stems)} training / {len(val_stems)} validation")
    print(f"[OK] {task}: {actual} | {data_yaml}", flush=True)
    return data_yaml


def _is_logged(output: Path, epoch: int) -> bool:
    """Avoid duplicate rows when resuming or when final validation fires a callback."""
    if not output.is_file():
        return False
    with output.open("r", newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            try:
                if int(row["epoch"]) == epoch:
                    return True
            except (KeyError, TypeError, ValueError):
                continue
    return False


def record_validation(trainer: Any, interval: int) -> None:
    """Log already-computed epoch validation scores every `interval` epochs."""
    completed = int(trainer.epoch) + 1
    if completed % interval != 0:
        return
    output = Path(trainer.save_dir) / f"validation_every_{interval}.csv"
    try:
        if _is_logged(output, completed):
            return
    except PermissionError:
        print(f"[WARNING] Validation CSV is locked: {output}; skipping this log", flush=True)
        return

    metrics = trainer.metrics or {}
    values = {field: metrics.get(key) for field, key in METRIC_KEYS.items()}
    if not any(v is not None for v in values.values()):
        # Don't silently write a row that looks like a real validation result.
        print(f"[WARNING] Validation metrics unavailable at epoch {completed}; skipping summary.",
              flush=True)
        return

    output.parent.mkdir(parents=True, exist_ok=True)
    row = {"epoch": completed, **values}
    try:
        with output.open("a", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=VAL_COLUMNS)
            if handle.tell() == 0:
                writer.writeheader()
            writer.writerow(row)
    except PermissionError:
        print(f"[WARNING] Validation CSV is locked: {output}; skipping this log", flush=True)
        return
    summary = ", ".join(f"{name}={value:.4f}" for name, value in values.items()
                        if isinstance(value, (int, float)))
    print(f"\n[VALIDATION SUMMARY] epoch {completed}: {summary}\n  {output}\n", flush=True)


def save_epoch_checkpoint(trainer: Any, interval: int) -> None:
    """Copy checkpoint AFTER Ultralytics updates last.pt for this epoch."""
    completed = int(trainer.epoch) + 1
    if completed % interval != 0:
        return
    source = Path(trainer.last)
    destination = Path(trainer.wdir) / f"epoch_{completed:04d}.pt"
    if destination.exists():
        print(f"[CHECKPOINT] Existing epoch {completed} checkpoint retained: {destination}",
              flush=True)
        return
    if not source.is_file():
        raise FileNotFoundError(f"Epoch {completed} last.pt not found: {source}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".tmp")
    shutil.copy2(source, temporary)
    temporary.replace(destination)
    print(f"\n[CHECKPOINT] Saved {completed} epochs -> {destination}\n", flush=True)


def train(args: argparse.Namespace) -> None:
    if args.epochs < 1 or args.batch < 1:
        raise ValueError("--epochs and --batch must be >= 1")
    if args.val_every < 1 or args.save_every < 1:
        raise ValueError("--val-every and --save-every must be >= 1")
    if args.imgsz < 320 or args.imgsz % 32:
        raise ValueError("--imgsz must be >= 320 and divisible by 32")
    if args.workers < 0 or args.patience < 0:
        raise ValueError("--workers and --patience must be >= 0")
    if args.resume and args.model == "both":
        raise ValueError("Resume one detector at a time with --model vehicles or --model people")

    tasks = ["vehicles", "people"] if args.model == "both" else [args.model]
    original = project_path(args.weights)
    data_root = project_path(args.data_dir)
    run_root = project_path(args.run_dir)
    save_root = project_path(args.save_dir)

    datasets = {task: check_dataset(task, data_root) for task in tasks}
    if not original.is_file() and not args.resume:
        raise FileNotFoundError(f"Pretrained checkpoint missing: {original}")
    for task in tasks:
        run = run_root / task
        if args.resume:
            previous = run / "weights" / "last.pt"
            if not previous.is_file():
                raise FileNotFoundError(f"No resumable checkpoint: {previous}")
        elif run.exists():
            raise FileExistsError(
                f"Run folder already exists: {run}. Use a new --run-dir or --resume."
            )

    print(f"Pretrained weights: {original}")
    print(f"Models (in order): {', '.join(tasks)}")
    print(f"Epochs/model: {args.epochs}, batch: {args.batch}, imgsz: {args.imgsz}")
    print("Ultralytics validation: every epoch")
    print(f"Extra validation CSV summary: every {args.val_every} epochs")
    print(f"Additional weight checkpoints: every {args.save_every} epochs")
    print(f"Output directory: {run_root}", flush=True)
    if args.check:
        print("CHECK PASSED. No training started.")
        return

    try:
        import torch
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError("Install dependencies: python -m pip install ultralytics torch pyyaml") from exc
    if args.device != "cpu" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Check the PyTorch installation and GPU drivers.")
    if torch.cuda.is_available() and args.device != "cpu":
        print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)

    results = {}
    for task in tasks:
        run_folder = run_root / task
        initial_weights = run_folder / "weights" / "last.pt" if args.resume else original
        print(f"\n{'=' * 68}\nTRAINING {task.upper()} FROM {initial_weights}\n{'=' * 68}",
              flush=True)
        model = YOLO(str(initial_weights))

        def validation_callback(trainer: Any, interval: int = args.val_every) -> None:
            record_validation(trainer, interval)

        def checkpoint_callback(trainer: Any, interval: int = args.save_every) -> None:
            save_epoch_checkpoint(trainer, interval)

        model.add_callback("on_fit_epoch_end", validation_callback)
        model.add_callback("on_model_save", checkpoint_callback)

        if args.resume:
            # Ultralytics restores optimizer, scheduler, epoch number, etc. from last.pt.
            model.train(resume=True, device=args.device)
        else:
            model.train(
                data=str(datasets[task].resolve()),
                epochs=args.epochs,
                patience=args.patience,
                batch=args.batch,
                imgsz=args.imgsz,
                device=args.device,
                workers=args.workers,
                fraction=1.0,
                project=str(run_root.resolve()),
                name=task,
                exist_ok=True,
                save=True,
                save_period=-1,  # Custom on_model_save callback names exact completed epochs.
                val=True,         # Validation is performed each epoch during training.
                amp=True,
                cache=False,
                plots=True,
                seed=42,
            )

        best = run_folder / "weights" / "best.pt"
        if not best.is_file():
            raise RuntimeError(f"Training finished, but best.pt was not found: {best}")
        save_root.mkdir(parents=True, exist_ok=True)
        final_best = save_root / f"{task}_{args.epochs}epochs_best.pt"
        shutil.copy2(best, final_best)
        results[task] = str(final_best)
        print(f"[BEST] Copied {task} model -> {final_best}", flush=True)

    print("\nTRAINING COMPLETE. Best checkpoints:")
    print(json.dumps(results, indent=2))


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="YOLO fine-tuning: 2 independent detectors, checkpoint and validation logging"
    )
    parser.add_argument("--weights", default="models/yolov8.pt")
    parser.add_argument("--data-dir", default="prepared_data")
    parser.add_argument("--run-dir", default="runs/notebook_training")
    parser.add_argument("--save-dir", default="models")
    parser.add_argument("--model", choices=["both", "vehicles", "people"], default="both")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--device", default="0")
    parser.add_argument("--workers", type=int, default=0, help="Zero is a portable, conservative default")
    parser.add_argument("--val-every", type=int, default=25,
                        help="Log the normal validation metrics every N epochs")
    parser.add_argument("--save-every", type=int, default=25,
                        help="Keep separate model weights every N completed epochs")
    parser.add_argument("--patience", type=int, default=200)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--resume", action="store_true",
                        help="Resume one detector from its existing last.pt")
    return parser


if __name__ == "__main__":  # Safe main guard for multiprocessing.
    try:
        train(make_parser().parse_args())
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
