#!/usr/bin/env python3
"""Prepare a reproducible 80/20 train/validation split for two YOLO detectors.

Input defaults (relative to the project directory):
    data/images/    source images (104 in the current project)
    data/labels/    matching source annotations

Both training and validation are drawn ONLY from the source image/label pairs.
Default 104 images with a 20% holdout yields 83 train / 21 validation.
For a 100-image experiment, use --sample-size 100 (80 train / 20 val).

Supported input labels:
    1. Standard ten-class YOLO: class x_center y_center width height
       Classes: 0=pedestrian, 1=people, 3=car, 5=truck, 8=bus.
    2. Eight-field source annotations (pixel xywh,score,category,...).
       Categories: 1=pedestrian, 2=people, 4=car, 6=truck, 9=bus.

Outputs are generated under prepared_data/ and can be regenerated. Original
images and annotations are never renamed, deleted, or modified.

Usage:
    python prepare_training_data.py --check
    python prepare_training_data.py
    python prepare_training_data.py --force-rebuild
    python prepare_training_data.py --sample-size 100 --force-rebuild
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import shutil
import sys
from collections import Counter
from pathlib import Path

try:
    from PIL import Image
except ImportError as exc:
    raise SystemExit("Pillow is required: python -m pip install pillow") from exc

PROJECT = Path(os.environ.get("UAV_PROJECT_ROOT", Path.cwd())).expanduser().resolve()
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
CLASS_NAMES = {"vehicles": ["car", "truck", "bus"], "people": ["pedestrian", "people"]}
# These two schemes differ by 1 for source class IDs; never confuse them.
CLASS_MAPS = {
    "yolo10": {"vehicles": {3: 0, 5: 1, 8: 2}, "people": {0: 0, 1: 1}},
    "source8": {"vehicles": {4: 0, 6: 1, 9: 2}, "people": {1: 0, 2: 1}},
}


def resolve(value: str) -> Path:
    path = Path(value).expanduser()
    return (path if path.is_absolute() else PROJECT / path).resolve()


def image_files(directory: Path) -> list[Path]:
    if not directory.is_dir():
        raise FileNotFoundError(f"Image directory not found: {directory}")
    return sorted(
        (p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in EXTENSIONS),
        key=lambda p: p.name.casefold(),
    )


def ensure_pairs(images: list[Path], label_dir: Path, split: str) -> None:
    if not label_dir.is_dir():
        raise FileNotFoundError(f"{split} annotation directory not found: {label_dir}")
    stems = [p.stem.casefold() for p in images]
    if len(stems) != len(set(stems)):
        raise ValueError(f"Duplicate image filename stem in {split} images")
    missing = [p.name for p in images if not (label_dir / f"{p.stem}.txt").is_file()]
    if missing:
        raise FileNotFoundError(f"{split}: {len(missing)} missing labels. Examples: {missing[:10]}")


def parse_annotation(text: str, dims: tuple[int, int], fmt: str, filename: str):
    """Return (vehicle labels, person labels, annotation format).

    `fmt=auto` detects five-space-column YOLO vs eight-column source labels.
    Note: detection cannot certify semantic class names, which must match the
    class maps documented at top of this script.
    """
    labels = {"vehicles": [], "people": []}
    detected = None
    iw, ih = dims
    for line_no, raw in enumerate(text.splitlines(), 1):
        line = raw.strip().lstrip("\ufeff")
        if not line:
            continue
        pieces = [t.strip() for t in line.split(",")] if "," in line else line.split()
        while pieces and not pieces[-1]:
            pieces.pop()  # trailing comma in eight-field labels
        if len(pieces) == 5 and "," not in line:
            line_fmt = "yolo10"
        elif len(pieces) == 8:
            line_fmt = "source8"
        else:
            raise ValueError(f"{filename}:{line_no}: expected 5 YOLO or 8 source fields, got {len(pieces)}: {line!r}")
        if fmt != "auto" and fmt != line_fmt:
            raise ValueError(f"{filename}:{line_no}: detected {line_fmt}, but --format={fmt}")
        if detected is not None and line_fmt != detected:
            raise ValueError(f"{filename}:{line_no}: mixed annotation formats within one file")
        detected = line_fmt
        try:
            if line_fmt == "yolo10":
                cls_value = float(pieces[0])
                if not cls_value.is_integer():
                    raise ValueError("class ID must be an integer")
                cls = int(cls_value)
                if not 0 <= cls <= 9:
                    raise ValueError(f"ten-class YOLO class ID must be 0..9; got {cls}")
                cx, cy, w, h = map(float, pieces[1:])
                if not all(math.isfinite(n) for n in (cx, cy, w, h)):
                    raise ValueError("non-finite bounding box")
                if w <= 0 or h <= 0:
                    continue
                x1, y1 = max(0.0, cx - w / 2), max(0.0, cy - h / 2)
                x2, y2 = min(1.0, cx + w / 2), min(1.0, cy + h / 2)
            else:
                left, top, w_px, h_px = map(float, pieces[:4])
                score = float(pieces[4])
                cls_value = float(pieces[5])
                if not cls_value.is_integer():
                    raise ValueError("class ID must be an integer")
                cls = int(cls_value)
                if not 0 <= cls <= 11:
                    raise ValueError(f"source class ID must be 0..11; got {cls}")
                if not all(math.isfinite(n) for n in (left, top, w_px, h_px, score)):
                    raise ValueError("non-finite bounding box or score")
                if score == 0 or cls in (0, 11) or w_px <= 0 or h_px <= 0:
                    continue
                x1, y1 = max(0.0, left / iw), max(0.0, top / ih)
                x2, y2 = min(1.0, (left + w_px) / iw), min(1.0, (top + h_px) / ih)
        except ValueError as exc:
            raise ValueError(f"{filename}:{line_no}: {exc}") from exc
        if x2 <= x1 or y2 <= y1:
            continue
        encoded = f"{(x1+x2)/2:.6f} {(y1+y2)/2:.6f} {x2-x1:.6f} {y2-y1:.6f}"
        for target, mapping in CLASS_MAPS[line_fmt].items():
            if cls in mapping:
                labels[target].append(f"{mapping[cls]} {encoded}")
    return labels, detected or (fmt if fmt != "auto" else "empty")


def safe_output(out: Path, inputs: list[Path]):
    if out == PROJECT or out in PROJECT.parents:
        raise ValueError("Output cannot be the project directory or one of its parents")
    if out == PROJECT / "data":
        raise ValueError("Output cannot overwrite raw data directory")
    for source in inputs:
        if out == source or out in source.parents or source in out.parents:
            raise ValueError(f"Output overlaps an input folder: {out} vs {source}")


def write_yaml(directory: Path, names: list[str]) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    # Prepared datasets are local-only; absolute path makes Ultralytics reliable.
    root = directory.resolve().as_posix().replace("'", "''")
    lines = [f"path: '{root}'", "train: images/train", "val: images/val", "names:"]
    lines.extend(f"  {index}: '{name}'" for index, name in enumerate(names))
    (directory / "data.yaml").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_manifest(destination: Path, rows: list[dict]) -> None:
    with destination.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["Image", "vehicles", "people"])
        writer.writeheader()
        writer.writerows(rows)


def build(args) -> None:
    if args.sample_size < 2:
        raise ValueError("--sample-size must be at least 2 to create train and validation splits")
    if not 0 < args.val_ratio < 1:
        raise ValueError("--val-ratio must be strictly between 0 and 1")

    source_images = resolve(args.train_images)
    source_labels = resolve(args.train_labels)
    out = resolve(args.output)
    safe_output(out, [source_images, source_labels])

    candidates = image_files(source_images)
    if len(candidates) < args.sample_size:
        raise ValueError(f"Only {len(candidates)} source images; requested {args.sample_size}")
    ensure_pairs(candidates, source_labels, "source")

    # First sample the requested number of images; then hold out a disjoint
    # random portion for validation. Deterministic with the supplied seed.
    rng = random.Random(args.seed)
    selected = rng.sample(candidates, args.sample_size)
    n_val = max(1, min(args.sample_size - 1, round(args.sample_size * args.val_ratio)))
    validation = sorted(selected[:n_val], key=lambda p: p.name.casefold())
    training = sorted(selected[n_val:], key=lambda p: p.name.casefold())

    overlap = {p.stem.casefold() for p in training} & {p.stem.casefold() for p in validation}
    if overlap:
        raise ValueError(f"Train/validation image overlap detected: {sorted(overlap)[:5]}")

    print(f"Project:            {PROJECT}")
    print(f"Image source:       {source_images} ({len(candidates)} images)")
    print(f"Annotation source:  {source_labels}")
    print(f"Selected subset:    {len(selected)} images (seed={args.seed})")
    print(f"Training split:     {len(training)} images")
    print(f"Validation split:   {len(validation)} images ({args.val_ratio:.0%} holdout)")
    print(f"Output:             {out}")
    print(f"Input format:       {args.format} (auto supports YOLO ten-class and source eight-field)")
    print("Class mapping: YOLO 0/1 persons, 3/5/8 vehicles; source 1/2 persons, 4/6/9 vehicles")

    # Parse and validate all labels BEFORE creating or replacing any output.
    prepared = {"train": [], "val": []}
    fmt_counts = Counter()
    box_counts = Counter()
    for split, images in (("train", training), ("val", validation)):
        for index, img in enumerate(images, 1):
            with Image.open(img) as handle:
                iw, ih = handle.size
            label_path = source_labels / (img.stem + ".txt")
            labels, found_format = parse_annotation(
                label_path.read_text(encoding="utf-8-sig"), (iw, ih), args.format, label_path.name
            )
            fmt_counts[(split, found_format)] += 1
            for target, values in labels.items():
                box_counts[(split, target)] += len(values)
            prepared[split].append((img, labels))
            if index == 1 or index % 100 == 0 or index == len(images):
                print(f"[{split}] verified {index}/{len(images)}", flush=True)

    print("Detected annotation formats:", dict(fmt_counts))
    print("Object totals:", dict(box_counts))
    if args.check:
        print("CHECK PASSED: inputs valid. No output files were written.")
        return

    marker = out / ".generated_by_prepare_training_data"
    if out.exists() and any(out.iterdir()):
        if not args.force_rebuild:
            train_manifest = out / "train_manifest.csv"
            val_manifest = out / "val_manifest.csv"
            if not train_manifest.is_file() or not val_manifest.is_file():
                raise FileExistsError(f"Output already exists without both manifests: {out}; choose new --output")
            with train_manifest.open(encoding="utf-8-sig", newline="") as fh:
                existing_train = [r["Image"] for r in csv.DictReader(fh)]
            with val_manifest.open(encoding="utf-8-sig", newline="") as fh:
                existing_val = [r["Image"] for r in csv.DictReader(fh)]
            if existing_train != [img.name for img in training] or existing_val != [img.name for img in validation]:
                raise ValueError("Existing prepared data use a different split. Run --force-rebuild to replace generated data.")
            for task in CLASS_NAMES:
                folder = out / task
                if not (folder / "data.yaml").is_file():
                    raise ValueError(f"Missing prepared YAML: {folder}; use --force-rebuild")
                for split, images in (("train", training), ("val", validation)):
                    prepared_images = image_files(folder / "images" / split)
                    if len(prepared_images) != len(images):
                        raise ValueError("Incomplete prepared dataset; use --force-rebuild")
            print(f"REUSED existing prepared data: {out}")
            return
        if not marker.is_file():
            raise ValueError("Refusing to erase existing output without generated-data marker. Choose a new --output.")
        shutil.rmtree(out)

    out.mkdir(parents=True, exist_ok=True)
    marker.write_text("Generated by prepare_training_data.py\n", encoding="utf-8")
    for target, names in CLASS_NAMES.items():
        write_yaml(out / target, names)
    for split, records in prepared.items():
        manifest_rows = []
        for img, labels in records:
            for target, lines in labels.items():
                img_dest = out / target / "images" / split / img.name
                label_dest = out / target / "labels" / split / f"{img.stem}.txt"
                img_dest.parent.mkdir(parents=True, exist_ok=True)
                label_dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(img, img_dest)
                label_dest.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
            manifest_rows.append({"Image": img.name, "vehicles": len(labels["vehicles"]), "people": len(labels["people"])})
        write_manifest(out / f"{split}_manifest.csv", manifest_rows)

    (out / "preparation_summary.json").write_text(json.dumps({
        "total_source_images": len(candidates),
        "sample_size": args.sample_size,
        "train_images": len(training),
        "val_images": len(validation),
        "validation_fraction_requested": args.val_ratio,
        "random_seed": args.seed,
        "input_formats": {f"{split}:{format_name}": number for (split, format_name), number in fmt_counts.items()},
        "class_box_totals": {f"{split}:{name}": number for (split, name), number in box_counts.items()},
        "class_map_note": "YOLO standard 10 classes: 0,1=people; 3,5,8=vehicles; source 8-field: 1,2=people; 4,6,9=vehicles",
    }, indent=2), encoding="utf-8")
    print(f"READY: {len(training)} training and {len(validation)} validation images (total {args.sample_size})")
    print(f"Vehicle dataset: {out / 'vehicles' / 'data.yaml'}")
    print(f"People dataset:  {out / 'people' / 'data.yaml'}")
    print(f"Manifest: {out / 'train_manifest.csv'} and {out / 'val_manifest.csv'}")


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Create disjoint 80/20 YOLO train/validation splits from one image folder")
    p.add_argument("--train-images", default="data/images", help="Source images for BOTH training and validation")
    p.add_argument("--train-labels", default="data/labels", help="Matching annotations for source images")
    p.add_argument("--output", default="prepared_data")
    p.add_argument("--sample-size", type=int, default=104, help="Images to sample before splitting (104 by default)")
    p.add_argument("--val-ratio", type=float, default=0.20, help="Fraction held out for validation (default 0.20)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--format", choices=["auto", "yolo10", "source8"], default="auto")
    p.add_argument("--check", action="store_true", help="Inspect source images and annotations without writing output")
    p.add_argument("--force-rebuild", action="store_true", help="Replace generated output only; raw images and labels are never modified")
    return p


if __name__ == "__main__":
    try:
        build(parser().parse_args())
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
