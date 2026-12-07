#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import os
import sys
from pathlib import Path
from typing import Any

PROJECT = Path(os.environ.get("UAV_PROJECT_ROOT", Path.cwd())).expanduser().resolve()
COLUMNS = ["Image", "vehicles", "people"]
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
EXPECTED_NAMES = {
    "vehicles": ["car", "truck", "bus"],
    "people": ["pedestrian", "people"],
}


def project_path(value: str) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else PROJECT / path


def find_sample_csv(argument: str) -> Path:
    path = project_path(argument)
    if path.is_file():
        return path
    if argument.replace("\\", "/") in {"data/sample-solution.csv", "data/sample-solution.csv"}:
        for candidate in (
            PROJECT / "data" / "sample-solution.csv",
            PROJECT / "dataset" / "sample-solution.csv",
            PROJECT / "sample-solution.csv",
            PROJECT / "dataset" / "sample-solution(1).csv",
            PROJECT / "sample-solution(1).csv",
        ):
            if candidate.is_file():
                return candidate
    raise FileNotFoundError(f"Sample submission CSV not found: {path}")


def sample_image_names(path: Path) -> list[str]:
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != COLUMNS:
            raise ValueError(f"Sample CSV columns must be {COLUMNS}, got {reader.fieldnames}")
        image_names = [row["Image"].strip() for row in reader]
    if not image_names:
        raise ValueError(f"Sample CSV is empty: {path}")
    for name in image_names:
        if not name or name in {".", ".."} or Path(name).name != name:
            raise ValueError(f"Invalid Image filename in sample CSV: {name!r}")
        if Path(name).suffix.lower() not in IMAGE_SUFFIXES:
            raise ValueError(f"Unexpected image extension in sample CSV: {name!r}")
    keys = [name.casefold() for name in image_names]
    if len(keys) != len(set(keys)):
        raise ValueError("Sample CSV contains duplicate Image filenames")
    return image_names


def index_images(folders: list[Path]) -> dict[str, Path]:
    """Index all images from one or more folders, including nested folders."""
    image_files: dict[str, Path] = {}
    for folder in folders:
        if not folder.is_dir():
            raise FileNotFoundError(f"Image directory not found: {folder}")
        for file in folder.rglob("*"):
            if not file.is_file() or file.suffix.lower() not in IMAGE_SUFFIXES:
                continue
            key = file.name.casefold()
            if key in image_files and image_files[key].resolve() != file.resolve():
                raise ValueError(
                    f"Duplicate image filename in different locations: {file.name}\n"
                    f"  {image_files[key]}\n  {file}\n"
                    "Remove the duplicate or specify narrower image directories."
                )
            image_files[key] = file
    if not image_files:
        raise ValueError("No image files found in the supplied image directories")
    return image_files


def check_inputs(args: argparse.Namespace) -> tuple[list[str], dict[str, Path], Path, Path, Path]:
    sample_csv = find_sample_csv(args.sample)
    image_names = sample_image_names(sample_csv)
    if args.expected_rows is not None and len(image_names) != args.expected_rows:
        raise ValueError(
            f"Sample CSV contains {len(image_names)} rows; expected {args.expected_rows}"
        )

    if args.imgsz < 32 or args.max_det < 1:
        raise ValueError("--imgsz must be >= 32 and --max-det must be >= 1")
    if not (0 < args.vehicle_conf <= 1 and 0 < args.people_conf <= 1 and 0 < args.iou <= 1):
        raise ValueError("Confidence and IoU values must be within (0, 1]")

    vehicle_weights = project_path(args.vehicle_weights)
    people_weights = project_path(args.people_weights)
    for description, path in (("Vehicle weights", vehicle_weights), ("People weights", people_weights)):
        if not path.is_file():
            raise FileNotFoundError(f"{description} not found: {path}")

    image_dirs = [project_path(args.images)] + [project_path(p) for p in args.extra_images]
    indexed = index_images(image_dirs)
    missing = [name for name in image_names if name.casefold() not in indexed]
    if args.missing_vehicles < 0 or args.missing_people < 0:
        raise ValueError("Fallback counts must be non-negative integers")

    print(f"Project:          {PROJECT}")
    print(f"Sample CSV:       {sample_csv}")
    print(f"Submission rows:  {len(image_names)}")
    print(f"Image directories: {', '.join(str(p) for p in image_dirs)}")
    print(f"Images available: {len(image_names) - len(missing)} / {len(image_names)}")
    print(f"Vehicle weights:  {vehicle_weights}")
    print(f"People weights:   {people_weights}")
    print(f"Rows needing temporary counts: {len(missing)}")
    if missing:
        preview = ", ".join(missing[:5])
        print(f"Unavailable image examples: {preview}")
        if args.require_all_images:
            raise FileNotFoundError(
                f"{len(missing)} images are missing, but --require-all-images was set. "
                "Add --extra-images DIR for every missing image."
            )
        print(f"Temporary counts for missing images: "
              f"vehicles={args.missing_vehicles}, people={args.missing_people}")

    output = project_path(args.output)
    audit = project_path(args.audit)
    if output.resolve() == sample_csv.resolve() or audit.resolve() == sample_csv.resolve():
        raise ValueError("Output paths must not overwrite the sample submission template")
    if output.resolve() == audit.resolve():
        raise ValueError("--audit and --output must be different files")
    return image_names, indexed, vehicle_weights, people_weights, output


def model_names(model: Any) -> list[str]:
    names = model.names
    if isinstance(names, dict):
        names = [name for _, name in sorted(names.items(), key=lambda item: int(item[0]))]
    return [str(name).strip().lower() for name in names]


def count_detections(model: Any, image_path: Path, args: argparse.Namespace, conf: float) -> int:
    results = model.predict(
        source=str(image_path),
        device=args.device,
        imgsz=args.imgsz,
        conf=conf,
        iou=args.iou,
        max_det=args.max_det,
        verbose=False,
        save=False,
    )
    if len(results) != 1:
        raise RuntimeError(f"Expected one inference result for {image_path.name}, got {len(results)}")
    boxes = results[0].boxes
    prediction = 0 if boxes is None else len(boxes)
    if prediction >= args.max_det:
        print(f"WARNING: {image_path.name} reached max_det={args.max_det}", flush=True)
    return int(prediction)


def write_csv(output: Path, rows: list[dict[str, object]], columns: list[str]) -> None:
    """Write a CSV atomically so an interrupted run leaves no partial result."""
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".partial")
    try:
        with temporary.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)
        os.replace(temporary, output)
    finally:
        if temporary.exists():
            temporary.unlink()


def run(args: argparse.Namespace, *, models: tuple[Any, Any] | None = None) -> Path | None:
    image_names, indexed, vehicle_weights, people_weights, output = check_inputs(args)
    if args.check:
        available = sum(name.casefold() in indexed for name in image_names)
        print(f"[CHECK PASSED] {available} image(s) ready for inference; "
              f"{len(image_names) - available} will use temporary counts. No predictions run.")
        return None

    if models is None:
        from ultralytics import YOLO
        vehicle_model, people_model = YOLO(str(vehicle_weights)), YOLO(str(people_weights))
    else:
        vehicle_model, people_model = models

    for task, model in (("vehicles", vehicle_model), ("people", people_model)):
        names = model_names(model)
        if names != EXPECTED_NAMES[task]:
            raise ValueError(
                f"Unexpected {task} detector classes {names!r}; expected {EXPECTED_NAMES[task]!r}. "
                "Use the separately trained vehicle and people checkpoints."
            )

    results: list[dict[str, object]] = []
    audit_rows: list[dict[str, object]] = []
    model_count = 0
    fallback_count = 0
    for index, filename in enumerate(image_names, start=1):
        path = indexed.get(filename.casefold())
        if path is None:
            vehicles, people = args.missing_vehicles, args.missing_people
            source = "temporary_fallback"
            fallback_count += 1
        else:
            vehicles = count_detections(vehicle_model, path, args, args.vehicle_conf)
            people = count_detections(people_model, path, args, args.people_conf)
            source = "model_prediction"
            model_count += 1

        results.append({"Image": filename, "vehicles": vehicles, "people": people})
        audit_rows.append({"Image": filename, "vehicles": vehicles, "people": people,
                           "source": source})
        if index == 1 or index % 25 == 0 or index == len(image_names):
            print(f"[{index}/{len(image_names)}] {filename}: "
                  f"vehicles={vehicles}, people={people} ({source})", flush=True)

    # The submission preserves the required Kaggle columns and exact sample order.
    write_csv(output, results, COLUMNS)
    audit_output = project_path(args.audit)
    write_csv(audit_output, audit_rows, COLUMNS + ["source"])
    print("\n========== SUBMISSION CREATED ==========")
    print(f"File:             {output}")
    print(f"Rows:             {len(results)}")
    print(f"Model predictions: {model_count}")
    print(f"Temporary counts: {fallback_count}")
    print(f"Audit:            {audit_output}")
    print("Columns:          Image,vehicles,people")
    if fallback_count:
        print("For test data use in command prompt --extra-images")
    return output


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Predict available images and fill missing Kaggle sample IDs with temporary counts; no labels needed."
    )
    parser.add_argument("--sample", default="data/sample-solution.csv")
    parser.add_argument("--images", default="data/validation",
                        help="Primary directory containing input images")
    parser.add_argument("--extra-images", action="append", default=[], metavar="DIR",
                        help="Additional input image directory (may be specified repeatedly)")
    parser.add_argument("--vehicle-weights", default="runs/vehicle_stage2_from_best/vehicles/weights/best.pt")
    parser.add_argument("--people-weights", default="runs/people_stage3_from_last/people/weights/best.pt")
    parser.add_argument("--device", default="0")
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--vehicle-conf", type=float, default=0.30)
    parser.add_argument("--people-conf", type=float, default=0.20)
    parser.add_argument("--iou", type=float, default=0.70)
    parser.add_argument("--max-det", type=int, default=1000)
    parser.add_argument("--expected-rows", type=int, default=669,
                        help="Expected number of sample IDs; use 0 to disable this check")
    parser.add_argument("--output", default="submission.csv")
    parser.add_argument("--audit", default="submission_audit.csv",
                        help="CSV identifying model-predicted versus temporary rows")
    parser.add_argument("--missing-vehicles", type=int, default=10,
                        help="Temporary vehicle count when an image is unavailable (default: 10)")
    parser.add_argument("--missing-people", type=int, default=5,
                        help="Temporary people count when an image is unavailable (default: 5)")
    parser.add_argument("--require-all-images", action="store_true",
                        help="Fail if any sample image is unavailable; useful for final true-predictions-only run")
    parser.add_argument("--check", action="store_true", help="Verify inputs and show how many rows need temporary counts")
    return parser


def main() -> None:
    args = make_parser().parse_args()
    if args.expected_rows == 0:
        args.expected_rows = None
    try:
        run(args)
    except (FileNotFoundError, ValueError, RuntimeError, OSError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(1) from error


if __name__ == "__main__":
    main()
