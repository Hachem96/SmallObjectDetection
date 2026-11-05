"""Export a random high-altitude UAVDT subset from train and test by default.

All frames in high-altitude sequences qualify, including occluded objects,
out-of-view objects, and frames with no detection objects. The required size
sets the maximum number of randomly selected images, without replacement.
Weather and altitude are sequence-level flags, not per-frame measurements.
Original frame names/IDs, complete selected-frame GT, and ignore regions are
preserved in the layout used by eval_yolo26_uav.py.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse
import csv
import json
import math
import random
import re
import secrets
import shutil
from collections import Counter, defaultdict
from pathlib import Path


WEATHER = {"day": 0, "night": 1, "fog": 2}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}


def read_rows(path, columns):
    rows = []
    with path.open(encoding="utf-8-sig") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = [float(value.strip()) for value in line.strip().rstrip(",").split(",")]
            except ValueError as exc:
                raise ValueError(f"{path}:{number}: invalid numeric row") from exc
            if len(row) != columns or not all(math.isfinite(value) for value in row):
                raise ValueError(f"{path}:{number}: expected {columns} finite columns")
            rows.append(row)
    return rows


def collect_candidates(root, weather, split="train"):
    if split == "all":
        candidates, sequences = [], {}
        for source_split in ("train", "test"):
            source_candidates, source_sequences = collect_candidates(root, weather, source_split)
            new_sequences = set(source_sequences) - set(sequences)
            candidates.extend(item for item in source_candidates if item["sequence"] in new_sequences)
            for name, data in source_sequences.items():
                if name in sequences:
                    if sequences[name]["flags"] != data["flags"]:
                        raise ValueError(f"Conflicting train/test attributes for {name}")
                    sequences[name]["splits"].append(source_split)
                else:
                    sequences[name] = data
        return candidates, sequences
    attributes = root / "M_attr" / split
    images = root / "UAV-benchmark-M"
    annotations = root / "UAV-benchmark-MOTD_v1.0" / "GT"
    for folder in (attributes, images, annotations):
        if not folder.is_dir():
            raise FileNotFoundError(f"Missing dataset directory: {folder}")
    attribute_files = sorted(attributes.glob("*_attr.txt"))
    if not attribute_files:
        raise ValueError(f"No {split} attribute files in {attributes}")
    candidates, sequences = [], {}
    for attr_path in attribute_files:
        rows = read_rows(attr_path, 10)
        if len(rows) != 1 or any(value not in (0, 1) for value in rows[0]):
            raise ValueError(f"{attr_path}: expected one row of ten binary flags")
        flags = [int(value) for value in rows[0]]
        conditions = [name for name, index in WEATHER.items() if flags[index] == 1]
        if flags[5] != 1:
            continue
        sequence = attr_path.stem[:-5].strip()  # Some original names have spaces.
        if sequence in sequences:
            raise ValueError(f"Duplicate attributes for {sequence}")
        folder = images / sequence
        if not folder.is_dir():
            raise FileNotFoundError(f"Missing sequence directory: {folder}")
        frames = {}
        for image in sorted(folder.iterdir()):
            if image.suffix.lower() not in IMAGE_SUFFIXES:
                continue
            match = re.fullmatch(r"img(\d+)", image.stem, re.IGNORECASE)
            if not match:
                raise ValueError(f"Unexpected image filename: {image}")
            frame = int(match[1])
            if frame < 1 or frame in frames:
                raise ValueError(f"Invalid or duplicate frame ID: {image}")
            frames[frame] = image
        if not frames:
            raise ValueError(f"No images in {folder}")
        gt = defaultdict(list)
        for row in read_rows(annotations / f"{sequence}_gt_whole.txt", 9):
            frame, target, x, y, width, height, out, occ, category = row
            if (any(value != int(value) for value in (frame, target, out, occ, category))
                    or int(frame) not in frames or width <= 0 or height <= 0
                    or out not in (1, 2, 3) or occ not in (1, 2, 3, 4)
                    or category not in (1, 2, 3)):
                raise ValueError(f"Invalid detection annotation for {sequence}: {row}")
            gt[int(frame)].append(row)
        ignore = defaultdict(list)
        for row in read_rows(annotations / f"{sequence}_gt_ignore.txt", 9):
            if row[0] != int(row[0]) or int(row[0]) not in frames or row[4] <= 0 or row[5] <= 0:
                raise ValueError(f"Invalid ignore annotation for {sequence}: {row}")
            ignore[int(row[0])].append(row)
        sequences[sequence] = dict(flags=flags, gt=gt, ignore=ignore, splits=[split])
        for frame, image in sorted(frames.items()):
            candidates.append(dict(sequence=sequence, frame=frame,
                                   image=image, weather=conditions))
    return candidates, sequences


def sample_candidates(candidates, size, weather, seed):
    """Export all candidates, or uniformly sample a requested maximum size."""
    rng = random.Random(seed)
    if not candidates:
        raise ValueError("No eligible high-altitude frames.")
    if size is not None and size <= 0:
        raise ValueError("Subset size must be positive.")
    count = len(candidates) if size is None else min(size, len(candidates))
    selected = rng.sample(candidates, count)
    # Sorting only organizes the export; the chosen image IDs remain random.
    return sorted(selected, key=lambda item: (item["sequence"], item["frame"]))


def write_rows(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerows([[format(value, ".15g") for value in row] for row in rows])


def export_subset(root, output, selected, sequences, weather, seed, split="train", requested_size=None):
    if output == root or output in root.parents:
        raise ValueError("Output must not be the input root or one of its parent directories.")
    # A nonempty output can mix old data with the subset or overwrite source files.
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError(f"Output must be a new or empty directory: {output}")
    output.mkdir(parents=True, exist_ok=True)
    grouped = defaultdict(list)
    for item in selected:
        grouped[item["sequence"]].append(item)
    gt_folder = output / "UAV-benchmark-MOTD_v1.0" / "GT"
    gt_folder.mkdir(parents=True)
    for source_split in (("train", "test") if split == "all" else (split,)):
        (output / "M_attr" / source_split).mkdir(parents=True)
    manifest = []
    for sequence, items in grouped.items():
        image_folder = output / "UAV-benchmark-M" / sequence
        image_folder.mkdir(parents=True)
        data = sequences[sequence]
        for source_split in data["splits"]:
            attr_folder = output / "M_attr" / source_split
            attr_folder.mkdir(parents=True, exist_ok=True)
            write_rows(attr_folder / f"{sequence}_attr.txt", [data["flags"]])
        for suffix, key in (("whole", "gt"), ("ignore", "ignore")):
            write_rows(gt_folder / f"{sequence}_gt_{suffix}.txt",
                       [row for item in items for row in data[key][item["frame"]]])
        for item in items:
            destination = image_folder / item["image"].name
            shutil.copy2(item["image"], destination)
            manifest.append(dict(sequence=sequence, frame=item["frame"],
                                 split=";".join(data["splits"]),
                                 image=destination.relative_to(output).as_posix(),
                                 weather=";".join(item["weather"]),
                                 objects=len(data["gt"][item["frame"]])))
    with (output / "subset_manifest.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["sequence", "frame", "split", "image", "weather", "objects"])
        writer.writeheader()
        writer.writerows(manifest)
    counts = Counter(name for item in selected for name in item["weather"])
    metadata = dict(input_root=str(root), split=split, size=len(selected), seed=seed,
                    requested_size=requested_size,
                    sampling="Uniform random without replacement from the combined source splits",
                    weather=weather, weather_counts=dict(counts), altitude="high",
                    policy="High-altitude sequence flag=1; no weather or object visibility filters; all selected-frame annotations retained.",
                    attribute_scope="Weather and altitude are sequence-level flags.")
    (output / "subset_info.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", required=True, type=Path, help="UAV_Dataset root directory")
    parser.add_argument("--output", required=True, type=Path, help="New or empty output directory; created if missing")
    parser.add_argument("--size", required=True, type=int,
                        help="Maximum images to select randomly from the combined source splits")
    parser.add_argument("--split", choices=("train", "test", "all"), default="all",
                        help="Source splits (default: all, includes train and test)")
    parser.add_argument("--seed", type=int, help="Optional fixed seed; omitted means a fresh random sample each run")
    parser.add_argument("--dry-run", action="store_true", help="Check eligibility and sampling without copying files")
    args = parser.parse_args()
    if args.size is not None and args.size <= 0:
        parser.error("--size must be positive")
    weather = list(WEATHER)
    seed = args.seed if args.seed is not None else secrets.randbits(64)
    root, output = args.root.expanduser().resolve(), args.output.expanduser().resolve()
    try:
        candidates, sequences = collect_candidates(root, weather, args.split)
        counts = Counter(name for item in candidates for name in item["weather"])
        print(f"Eligible unique images: {len(candidates)}", flush=True)
        print("Weather availability: " + ", ".join(f"{name}={counts[name]}" for name in weather), flush=True)
        for source_split in (("train", "test") if args.split == "all" else (args.split,)):
            count = sum(source_split in sequences[item["sequence"]]["splits"] for item in candidates)
            print(f"High-altitude {source_split} images: {count}", flush=True)
        if candidates and args.size is not None and args.size > len(candidates):
            print(f"Requested {args.size}; only {len(candidates)} qualify. Exporting all eligible frames.", flush=True)
        print(f"Source split: {args.split}; random seed: {seed}", flush=True)
        selected = sample_candidates(candidates, args.size, weather, seed)
        if args.dry_run:
            print(f"Dry run: can extract {len(selected)} images.")
        else:
            export_subset(root, output, selected, sequences, weather, seed, args.split, args.size)
            print(f"Extracted {len(selected)} images to {output}")
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
