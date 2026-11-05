"""Count original VisDrone DET attributes without loading images or ML packages."""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path

from common.visdrone_definitions import CLASS_NAMES

MERGED = {1: 'Person', 2: 'Person', 3: 'Twowheeler', 7: 'Twowheeler',
          8: 'Twowheeler', 10: 'Twowheeler', 4: 'vehicle', 5: 'vehicle',
          6: 'vehicle', 9: 'vehicle'}


def count_attributes(root):
    counts = defaultdict(Counter)
    audit = {}
    directories = sorted(Path(root).glob('*/annotations'))
    if not directories:
        raise ValueError(f'No split/annotations directories under {root}')
    for directory in directories:
        split = directory.parent.name
        info = Counter()
        for path in sorted(directory.glob('*.txt')):
            info['annotation_files'] += 1
            for line_number, line in enumerate(path.read_text().splitlines(), 1):
                if not line.strip():
                    continue
                try:
                    values = [int(v.strip()) for v in line.rstrip(',').split(',')]
                    if len(values) != 8:
                        raise ValueError('expected eight fields')
                    x, y, w, h, score, category, truncation, occlusion = values
                    if category not in range(12):
                        raise ValueError('invalid category')
                    if category not in range(1, 11):
                        info[f'excluded_category_{category}'] += 1
                        continue
                    if occlusion not in (0, 1, 2) or truncation not in (0, 1):
                        raise ValueError('invalid visibility attributes')
                except ValueError as exc:
                    raise ValueError(f'{path}:{line_number}: {exc}') from exc
                info['objects'] += 1
                info['score_zero_objects'] += score == 0
                info['nonpositive_area_objects'] += w <= 0 or h <= 0
                for scope in (split, 'all'):
                    for taxonomy, name in (('overall', 'all'), ('original', CLASS_NAMES[category-1]),
                                           ('merged', MERGED[category])):
                        counts[scope, taxonomy, name][occlusion, truncation] += 1
        audit[split] = dict(info)
    rows, joint_rows = [], []
    for (split, taxonomy, name), counter in sorted(counts.items()):
        total = sum(counter.values())
        row = dict(split=split, taxonomy=taxonomy, semantic_class=name, objects=total)
        groups = {f'occlusion_{o}': sum(n for (occ, _), n in counter.items() if occ == o)
                  for o in (0, 1, 2)}
        groups.update(occluded=sum(n for (o, _), n in counter.items() if o > 0),
                      truncated=sum(n for (_, t), n in counter.items() if t == 1),
                      occluded_and_truncated=sum(n for (o, t), n in counter.items() if o > 0 and t == 1))
        for key, count in groups.items():
            row[key + '_count'] = count
            row[key + '_percent'] = 100 * count / total if total else None
        rows.append(row)
        for o in (0, 1, 2):
            for t in (0, 1):
                count = counter[o, t]
                joint_rows.append(dict(split=split, taxonomy=taxonomy, semantic_class=name,
                                       occlusion=o, truncation=t, objects=count,
                                       percent=100 * count / total if total else None))
    return dict(dataset_root=str(Path(root).resolve()),
                denominator='All annotated category 1..10 instances; categories 0 and 11 excluded. '
                            'Includes score-zero and nonpositive-area objects, separately audited.',
                audit=audit, summary=rows, joint=joint_rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--output', default='reports/visdrone_attributes')
    args = parser.parse_args()
    report = count_attributes(args.dataset)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    (output / 'statistics.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    for key in ('summary', 'joint'):
        with (output / f'{key}.csv').open('w', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(report[key][0]))
            writer.writeheader()
            writer.writerows(report[key])
    for row in report['summary']:
        if row['split'] == 'all' and row['taxonomy'] != 'merged':
            print(f"{row['semantic_class']:18} {row['objects']:8,d}  "
                  f"none={row['occlusion_0_percent']:.2f}%  partial={row['occlusion_1_percent']:.2f}%  "
                  f"heavy={row['occlusion_2_percent']:.2f}%  occluded={row['occluded_percent']:.2f}%  "
                  f"truncated={row['truncated_percent']:.2f}%")


if __name__ == '__main__':
    main()
