"""Count original VisDrone detection annotations by class and bounding-box area.

Train, test-dev, and train+test are reported separately. Validation is excluded.
Categories 0 (ignore regions) and 11 (others) are excluded, like the evaluator.
No filtering by score, occlusion, or truncation is applied, like the evaluator.
Percentages for size groups use all objects of that class in the given split.
avg_size (also called average) overlaps medium and part of large.
"""

import argparse
import csv
import json
import math
from pathlib import Path

from common.visdrone_definitions import CLASS_NAMES, SIZE_RANGES


def empty_counts():
    return {name: {"total": 0, **{size: 0 for size in SIZE_RANGES}}
            for name in CLASS_NAMES}


def count_annotations(folder):
    if not folder.is_dir():
        raise FileNotFoundError(f"Missing original annotations directory: {folder}")
    files = sorted(folder.glob("*.txt"))
    if not files:
        raise ValueError(f"No annotation .txt files in {folder}")
    counts = empty_counts()
    skipped = {"ignored_regions": 0, "others": 0, "invalid_boxes": 0}
    for path in files:
        with path.open(encoding="utf-8-sig") as stream:
            for number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                try:
                    values = [float(value.strip()) for value in line.strip().rstrip(",").split(",")]
                except ValueError as exc:
                    raise ValueError(f"{path}:{number}: expected original numeric annotations") from exc
                if len(values) != 8 or not all(math.isfinite(value) for value in values):
                    raise ValueError(f"{path}:{number}: expected eight finite columns")
                category = values[5]
                if category != int(category) or not 0 <= category <= 11:
                    raise ValueError(f"{path}:{number}: invalid category {category}")
                if category in (0, 11):
                    skipped["ignored_regions" if category == 0 else "others"] += 1
                    continue
                width, height = values[2:4]
                if width <= 0 or height <= 0:
                    skipped["invalid_boxes"] += 1
                    continue
                area = width * height
                row = counts[CLASS_NAMES[int(category) - 1]]
                row["total"] += 1
                for size, (minimum, maximum) in SIZE_RANGES.items():
                    row[size] += minimum <= area < maximum
    return counts, dict(annotation_files=len(files), **skipped)


def combined_counts(first, second):
    return {name: {key: first[name][key] + second[name][key] for key in first[name]}
            for name in CLASS_NAMES}


def report_rows(split, counts):
    total = {key: sum(row[key] for row in counts.values()) for key in next(iter(counts.values()))}
    rows = []
    for name, data in [*counts.items(), ("all_classes", total)]:
        row = dict(split=split, class_name=name, total_count=data["total"],
                   class_percent_of_split=round(100 * data["total"] / total["total"], 4) if total["total"] else 0.0)
        for size in SIZE_RANGES:
            row[f"{size}_count"] = data[size]
            row[f"{size}_percent"] = round(100 * data[size] / data["total"], 4) if data["total"] else 0.0
        rows.append(row)
    return rows


def text_report(rows):
    lines = [
        "VisDrone object counts by class and bounding-box area",
        "Size percentage denominator: all objects of the row's class and split.",
        "Class % denominator: all objects in the split. Overall = train + test; validation excluded.",
        "small: area < 256; medium: 256 <= area < 1024; large: area >= 1024.",
        "avg_size (average): 256 <= area < 4096; overlaps medium and part of large.",
        "Excluded: category 0, category 11, nonpositive width/height. No visibility/score filters.",
    ]
    for split in ("train", "test", "overall"):
        lines.extend(["", split.upper(),
                      f"{'class':<18} {'total':>9} {'class %':>8} "
                      + " ".join(f'{size + " count (%)":>19}' for size in SIZE_RANGES)])
        for row in rows:
            if row["split"] != split:
                continue
            groups = [f'{row[size + "_count"]:,} ({row[size + "_percent"]:.2f}%)' for size in SIZE_RANGES]
            lines.append(f'{row["class_name"]:<18} {row["total_count"]:>9,} {row["class_percent_of_split"]:>7.2f}% '
                         + " ".join(f'{group:>19}' for group in groups))
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", required=True, type=Path, help="Root containing VisDrone2019-DET-* directories")
    parser.add_argument("--output", type=Path, default=Path("visdrone_size_counts"), help="Report directory, created if missing")
    parser.add_argument("--train-dir", type=Path, help="Override original training annotation directory")
    parser.add_argument("--test-dir", type=Path, help="Override original test annotation directory (default: test-dev)")
    args = parser.parse_args()
    root = args.root.expanduser().resolve()
    train_dir = (args.train_dir or root / "VisDrone2019-DET-train" / "annotations").expanduser().resolve()
    test_dir = (args.test_dir or root / "VisDrone2019-DET-test-dev" / "annotations").expanduser().resolve()
    output = args.output.expanduser().resolve()
    try:
        counts, audit = {}, {}
        for split, folder in (("train", train_dir), ("test", test_dir)):
            print(f"Counting {split}: {folder}", flush=True)
            counts[split], audit[split] = count_annotations(folder)
        counts["overall"] = combined_counts(counts["train"], counts["test"])
        rows = [row for split, data in counts.items() for row in report_rows(split, data)]
        report = text_report(rows)
        output.mkdir(parents=True, exist_ok=True)
        with (output / "counts.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        metadata = dict(train_annotations=str(train_dir), test_annotations=str(test_dir),
                        overall="train + test; validation excluded", audit=audit,
                        size_ranges={name: [low, None if math.isinf(high) else high] for name, (low, high) in SIZE_RANGES.items()},
                        percentages="size: within class/split; class_percent_of_split: within split",
                        average_alias="avg_size", rows=rows)
        (output / "counts.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        (output / "counts.txt").write_text(report, encoding="utf-8")
        print(report)
        print(f"Reports saved to: {output}")
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
