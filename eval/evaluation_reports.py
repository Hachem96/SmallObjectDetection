"""Macro detection summaries, class-agnostic AP and localization-first labels."""
import numpy as np
import csv
from html import escape
from itertools import product
from pathlib import Path
import re

from eval.detection_metrics import ALL_SIZES, evaluate_group_multi_iou, overlap_matrices, selected_mask
from eval.visdrone_threshold_metrics import fixed_threshold_metrics
from eval.gt_condition_metrics import gt_events, summarize_gt


AP_KEYS = ("AP50", "mAP50_95")
VISDRONE_AXES = {"occlusion": ("occlusion", (0, 1, 2)), "truncation": ("truncation", (0, 1))}


def save_classification_reports(output, rows):
    """Metrics-only CSV, square count CSVs, and readable confusion matrix HTML."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    rows = list(rows)
    metrics = [row for row in rows if row.get("record_type") != "confusion_matrix"]
    if metrics:
        fields = list(dict.fromkeys(key for row in metrics for key in row))
        with (output / "metrics_classification_evaluation.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(metrics)
    groups = {}
    for row in rows:
        if row.get("record_type") == "confusion_matrix":
            key = tuple(row.get(field) for field in ("taxonomy", "configuration", "split"))
            groups.setdefault(key, []).append(row)
    sections = []
    for key, cells in groups.items():
        names = list(dict.fromkeys(cell["true_class"] for cell in cells))
        names.extend(name for name in dict.fromkeys(cell["predicted_class"] for cell in cells) if name not in names)
        counts = {}
        for cell in cells:
            pair = (cell["true_class"], cell["predicted_class"])
            counts[pair] = counts.get(pair, 0) + int(cell["count"])
        suffix = "_".join(re.sub(r"[^A-Za-z0-9_-]+", "_", str(value)) for value in key if value is not None)
        filename = f"confusion_matrix_{suffix}.csv"
        with (output / filename).open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["true_class / predicted_class", *names])
            writer.writerows([true, *[counts.get((true, predicted), 0) for predicted in names]] for true in names)
        title = " / ".join(str(value) for value in key if value is not None)
        threshold = cells[0].get("metric_confidence")
        condition = "all saved predictions" if threshold is None else f"confidence >= {threshold}"
        table = ['<table><thead><tr><th>True \\ Predicted</th>']
        table.extend(f'<th scope="col">{escape(name)}</th>' for name in names)
        table.append('</tr></thead><tbody>')
        for true in names:
            total = sum(counts.get((true, predicted), 0) for predicted in names)
            table.append(f'<tr><th scope="row">{escape(true)}</th>')
            for predicted in names:
                count = counts.get((true, predicted), 0)
                fraction = count / total if total else 0.
                color = "34, 139, 84" if true == predicted else "205, 85, 55"
                table.append(f'<td style="background:rgba({color},{fraction * .65:.3f})">'
                             f'{count:,}<small>{fraction:.1%}</small></td>')
            table.append('</tr>')
        table.append('</tbody></table>')
        sections.append(f'<section><h2>{escape(title)}</h2><p>IoU {escape(cells[0].get("iou_comparison", ">"))} '
                        f'{cells[0].get("metric_iou", .5)}; {escape(condition)}. '
                        f'<a href="{filename}">Download count matrix CSV</a></p><div class="scroll">'
                        + ''.join(table) + '</div></section>')
    html = ('<!doctype html><html><head><meta charset="utf-8"><title>Classification confusion matrices</title>'
            '<style>body{font:15px system-ui,sans-serif;margin:32px;color:#20252c;background:#fafafa}'
            'section{margin:32px 0}.scroll{overflow:auto}table{border-collapse:collapse;background:white}'
            'th,td{border:1px solid #d4d8dd;padding:10px;text-align:right;white-space:nowrap}'
            'th{background:#edf0f4}tbody th{text-align:left}small{display:block;color:#4b5563;font-size:11px}'
            'a{color:#175caf}</style></head><body><h1>Classification confusion matrices</h1>'
            '<p>Rows = ground truth; columns = predictions. Cells show counts and percentages within each row. '
            'Green diagonal = correct class. Background column = missed objects; background row = unmatched predictions. '
            'Empty rows show zero counts and 0%.</p>' + ''.join(sections) + '</body></html>')
    (output / "confusion_matrices.html").write_text(html, encoding="utf-8")


def observed_attribute_axes(ground_truth, candidates):
    """Use actual XML values; choose the first available source for each axis."""
    axes = {}
    for column, sources in candidates.items():
        for source in sources:
            values = sorted({str(value) for gt in ground_truth.values() for value in gt.get(source, [])})
            if any(value != "unknown" for value in values):
                axes[column] = (source, tuple(values))
                break
    return axes


def attribute_groups(axes):
    for levels in product(*[(None, *values) for _, values in axes.values()]):
        labels = dict(occlusion="all", truncation="all")
        filters = {}
        for (column, (source, _)), level in zip(axes.items(), levels):
            labels[column] = "all" if level is None else level
            if level is not None:
                filters[source] = level
        yield labels, filters


def detection_csv_rows(rows, *, group_columns_first=False):
    """Pooled class-agnostic AP plus optional GT-conditioned detection recall."""
    excluded = {"taxonomy", "semantic_class", "occlusion", "truncation", "evaluation_mode"}
    exported = []
    for row in rows:
        if row.get("evaluation") == "class_agnostic":
            item = dict({key: value for key, value in row.items() if key not in excluded},
                        record_type="class_agnostic_ap")
            if group_columns_first:
                item.update(semantic="all", occlusion=row.get("occlusion", "all"),
                            truncation=row.get("truncation", "all"))
            exported.append(item)
        elif row.get("record_type") == "detection_recall":
            exported.append(dict(row))
    if group_columns_first:
        leading = ("semantic", "size", "occlusion", "truncation")
        if any("out_of_view" in row for row in exported):
            leading += ("out_of_view",)
        leading += ("AP@0.50", "mAP@0.50:0.95")
        exported = [dict({key: row.get(key, row.get("semantic_class", "all") if key == "semantic" else None)
                          for key in leading},
                         **{key: value for key, value in row.items() if key not in leading})
                    for row in exported]
    return exported


def detection_recall_report(predictions, ground_truth, class_names, size_ranges, *,
                            merged_class_names=None, original_to_merged=None,
                            attribute_axes=None, taxonomy="original"):
    """Match once without labels; condition recall on true GT attributes.

    All saved post-NMS predictions participate, ordered by confidence. Greedy
    one-to-one matching across all eligible GT at IoU >= .5 prevents a box from
    detecting several objects or being reused independently in subgroup rows.
    Predicted labels never enter matching. No extra confidence cutoff is used.
    """
    axes = VISDRONE_AXES if attribute_axes is None else attribute_axes
    sources = list(dict.fromkeys(source for source, _ in axes.values()))
    populations = []
    for image_id, gt in ground_truth.items():
        eligible = selected_mask(gt, ALL_SIZES)
        indices = np.flatnonzero(eligible)
        gt_boxes = np.asarray(gt["boxes"]).reshape(-1, 4)
        detected = np.zeros(len(indices), dtype=bool)
        pred = predictions.get(image_id)
        if pred is not None and len(indices):
            ious, _ = overlap_matrices(pred["boxes"], gt_boxes[indices])
            for index in np.argsort(-pred["scores"], kind="stable"):
                available = np.where(detected, -1., ious[index])
                best = int(available.argmax())
                if available[best] >= .5:
                    detected[best] = True
        boxes = gt_boxes[indices]
        populations.append(dict(classes=gt["classes"][indices], detected=detected,
                                area=(boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]),
                                **{source: gt[source][indices] for source in sources}))
    data = {key: np.concatenate([population[key] for population in populations])
            if populations else np.empty(0, dtype=bool if key == "detected" else int)
            for key in ("classes", "detected", "area", *sources)}
    taxonomies = [(taxonomy, class_names, data["classes"])]
    if merged_class_names is not None:
        mapping = np.asarray(original_to_merged, dtype=int)
        taxonomies.append(("merged", merged_class_names, mapping[data["classes"].astype(int)]))
    rows = []
    for taxonomy, names, classes in taxonomies:
        for cls, name in enumerate(names):
            for size, (lower, upper) in {"all": ALL_SIZES, **size_ranges}.items():
                base = (classes == cls) & (data["area"] >= lower) & (data["area"] < upper)
                for labels, filters in attribute_groups(axes):
                    mask = base.copy()
                    for source, level in filters.items():
                        mask &= data[source] == level
                    count = int(mask.sum())
                    tp = int(data["detected"][mask].sum())
                    rows.append(dict(record_type="detection_recall", evaluation="class_agnostic_recall",
                                     taxonomy=taxonomy, semantic_class=name, size=size,
                                     **labels, GT=count, TP=tp, FN=count - tp,
                                     recall=tp / count if count else None,
                                     metric_iou=.5, metric_confidence=None,
                                     confidence_scope="all_saved_predictions",
                                     aggregation="detected_GT/GT"))
    return rows


def mean_defined(values):
    values = [float(value) for value in values if value is not None]
    return float(np.mean(values)) if values else None


def macro_ap(target, children):
    for key in AP_KEYS:
        target[key] = mean_defined([child[key] for child in children])


def average_group_rows(rows, attribute_groups):
    """Macro class/category AP for UAV/DroneVehicle's flat report schema.

    Input contains a pooled parent and per-class rows for each attribute/size.
    Keep confidence and split references fixed; fixed-threshold counts remain
    object totals, while category averages have AP/count support only.
    """
    references = ("split", "metric_confidence", "size", "group", "attribute")
    def key(row):
        normalized = dict(row)
        if row["group"] == "vehicle_class":
            normalized.update(group="overall", attribute="all")
        return tuple(normalized.get(field) for field in references)
    children = {}
    for row in rows:
        if row["semantic_class"] not in ("all", "pooled"):
            children.setdefault(key(row), []).append(row)
    for row in rows:
        if row["semantic_class"] in ("all", "pooled"):
            macro_ap(row, children.get(key(row), []))
            row["semantic_class"] = "all"
    summaries = []
    # Average size levels within each fixed attribute/class reference.
    size_groups = {}
    for row in rows:
        if row["size"] in ("small", "medium", "large"):
            group_key = tuple(row.get(field) for field in
                              ("split", "metric_confidence", "group", "attribute", "semantic_class"))
            size_groups.setdefault(group_key, []).append(row)
    def summary(children, **labels):
        row = {field: children[0][field] for field in
               ("split", "metric_confidence", "group", "attribute", "semantic_class", "size")
               if field in children[0]}
        row.update(labels)
        macro_ap(row, children)
        row.update(GT=sum(child["GT"] for child in children),
                   objects=sum(child["GT"] for child in children),
                   count_definition="sum of subgroup GT support; overlapping sequence groups can repeat objects",
                   groups_in_mean=sum(child["AP50"] is not None for child in children))
        return row
    summaries.extend(summary(group, size="overall", average_over="size") for group in size_groups.values())
    for axis in attribute_groups:
        groups = {}
        for row in rows:
            if row["group"] == axis:
                group_key = tuple(row.get(field) for field in
                                  ("split", "metric_confidence", "size", "semantic_class"))
                groups.setdefault(group_key, []).append(row)
        summaries.extend(summary(group, attribute="overall", average_over=axis) for group in groups.values())
    rows.extend(summaries)
    for row in rows:
        row["aggregation"] = ("mean_over_" + row["average_over"] if row.get("average_over")
                              else "mean_over_classes" if row["semantic_class"] == "all" else "per_class")
        row["AP@0.50"] = row["AP50"]
        row["mAP@0.50:0.95"] = row["mAP50_95"]
    return rows


def detection_report(results, class_names, size_ranges, taxonomy):
    """Replace pooled AP with macro class AP; retain pooled fixed-point counts.

    Explicit average_over rows average one category axis, holding every other
    reference fixed. Empty populations are undefined and excluded from means.
    avg_size is a diagnostic overlapping interval, never a size-average member.
    """
    macro_ap(results["overall"], list(results["per_class_overall"].values()))
    for size in size_ranges:
        macro_ap(results["size_pooled"][size], list(results["class_by_size"][size].values()))
    attributes = results["attribute_metrics"]
    lookup = {(r["semantic_class"], r["size"], r["occlusion"], r["truncation"]): r
              for r in attributes}
    for row in attributes:
        if row["semantic_class"] == "all":
            macro_ap(row, [lookup[(name, row["size"], row["occlusion"], row["truncation"])]
                           for name in class_names])
    rows = []
    for size in ("all", *size_ranges):
        values = results["overall"] if size == "all" else results["size_pooled"][size]
        rows.append(dict(taxonomy=taxonomy, evaluation="class_aware", semantic_class="all",
                         size=size, occlusion="all", truncation="all", **values))
        for name in class_names:
            values = (results["per_class_overall"][name] if size == "all"
                      else results["class_by_size"][size][name])
            rows.append(dict(taxonomy=taxonomy, evaluation="class_aware", semantic_class=name,
                             size=size, occlusion="all", truncation="all", **values))
    rows.extend(dict(row, evaluation="class_aware") for row in attributes)
    # A category overall is a separate row from the all-population class mean.
    for axis, levels in (("size", ("small", "medium", "large")),
                         ("occlusion", (0, 1, 2)), ("truncation", (0, 1))):
        groups = {}
        other = [key for key in ("semantic_class", "size", "occlusion", "truncation") if key != axis]
        for row in rows:
            if row.get("average_over") or row[axis] not in levels:
                continue
            groups.setdefault(tuple(row[key] for key in other), []).append(row)
        for key, children in groups.items():
            row = dict(zip(other, key), taxonomy=taxonomy, evaluation="class_aware",
                       average_over=axis, **{axis: "overall"})
            macro_ap(row, children)
            row["GT"] = sum(child["GT"] for child in children)
            row["groups_in_mean"] = sum(child["AP50"] is not None for child in children)
            rows.append(row)
    for row in rows:
        row["AP@0.50"] = row["AP50"]
        row["mAP@0.50:0.95"] = row["mAP50_95"]
        row["aggregation"] = ("mean_over_" + row["average_over"] if row.get("average_over")
                              else "mean_over_classes" if row["semantic_class"] == "all" else "per_class")
    results["metric_definitions"]["AP_aggregation"] = (
        "AP is averaged equally over classes with GT. Category overall rows average category APs; "
        "size overall uses small/medium/large only. Empty groups are excluded. "
        "Fixed-threshold counts/precision remain pooled; category-average rows have AP and GT only.")
    return rows


def agnostic_report(predictions, ground_truth, size_ranges, ap_function, *, region_overlap="iou",
                    include_attributes=False, attribute_axes=None):
    predictions = {key: dict(pred, classes=np.zeros(len(pred["classes"]), dtype=int))
                   for key, pred in predictions.items()}
    ground_truth = {key: dict(gt, classes=np.zeros(len(gt["classes"]), dtype=int))
                    for key, gt in ground_truth.items()}
    axes = (VISDRONE_AXES if include_attributes else {}) if attribute_axes is None else attribute_axes
    events = gt_events(predictions, ground_truth)
    rows = []
    for size, area_range in {"overall": ALL_SIZES, **size_ranges}.items():
        for labels, filters in attribute_groups(axes):
            count = sum(int(selected_mask(gt, area_range, object_filter=filters).sum())
                        for gt in ground_truth.values())
            if filters:
                info = summarize_gt(events, ground_truth, area_range, None, filters)
                correct = info['correct GT']
                rate = correct / count if count else None
                aps = [None] * 10
                values = dict(GT=count, TP=correct, FN=count-correct, FP=None, precision=None,
                              recall=rate, accuracy=rate, weighted_accuracy=rate,
                              metric_iou=.5, iou_comparison='>', metric_confidence=None)
            elif count or not axes:
                aps, matches = evaluate_group_multi_iou(
                    predictions, ground_truth, area_range, object_filter=filters,
                    thresholds=np.linspace(.5, .95, 10), region_overlap=region_overlap,
                    ap_function=ap_function, return_matches=True, progress=False)
                values = fixed_threshold_metrics(matches)
            else:
                aps = [None] * 10
                values = dict(GT=0, TP=0, FN=0, FP=None, precision=None, recall=None,
                              accuracy=None, metric_iou=.5, metric_confidence=.5)
            rows.append(dict(taxonomy="class_agnostic", evaluation="class_agnostic", size=size,
                             semantic_class="all", **labels,
                             aggregation="pooled_objects", **{"AP@0.50": aps[0],
                             "mAP@0.50:0.95": mean_defined(aps)}, **values))
    return rows


def classification_report(predictions, ground_truth, class_names, ap_function, taxonomy,
                          *, region_overlap="iou", confidence_threshold=None):
    """Localization-first classification over all GT, with optional score floor.

    AP uses returned top-label confidence (not unavailable full class scores)
    and all eligible GT as recall denominator. Missed GT are false negatives;
    wrong labels and unmatched/duplicate predictions contribute false positives.
    Ignored regions/crop-excluded objects are omitted. Matrix axes are
    true label (rows), predicted label (columns), with background last.
    """
    if confidence_threshold is not None and not 0 <= confidence_threshold <= 1:
        raise ValueError("Classification confidence threshold must be in [0, 1]")
    n = len(class_names)
    support = np.zeros(n, dtype=int)
    for gt in ground_truth.values():
        support += np.bincount(gt["classes"][selected_mask(gt, ALL_SIZES)], minlength=n)

    def assign(confidence):
        matrix = np.zeros((n + 1, n + 1), dtype=int)
        candidates = [[] for _ in class_names]
        for image_id, gt in ground_truth.items():
            eligible = selected_mask(gt, ALL_SIZES)
            indices = np.flatnonzero(eligible)
            matched = np.zeros(len(indices), dtype=bool)
            pred = predictions.get(image_id)
            if pred is not None:
                ious, ioas = overlap_matrices(pred["boxes"], gt["boxes"])
                region_iou, region_ioa = overlap_matrices(pred["boxes"], gt.get("ignored_boxes", []))
                region = region_ioa if region_overlap == "ioa" else region_iou
                for index in np.argsort(-pred["scores"], kind="stable"):
                    score = float(pred["scores"][index])
                    if score < confidence:
                        continue
                    label = int(pred["classes"][index])
                    available = np.where(matched, -1., ious[index, indices])
                    best = int(available.argmax()) if len(available) else -1
                    if best >= 0 and available[best] >= .5:
                        matched[best] = True
                        true = int(gt["classes"][indices[best]])
                        matrix[true, label] += 1
                        candidates[label].append((score, true == label))
                    elif ((region.shape[1] and region[index].max() >= .5)
                          or ((~eligible).any() and ioas[index, ~eligible].max() >= .5)):
                        continue
                    else:
                        matrix[n, label] += 1
                        candidates[label].append((score, False))
            for true in gt["classes"][indices[~matched]]:
                matrix[int(true), n] += 1
        return matrix, candidates

    matrix, candidates = assign(-np.inf if confidence_threshold is None else confidence_threshold)
    ap_support = support
    localized_total = int(matrix[:n, :n].sum())
    rows = []
    for cls, name in enumerate(class_names):
        tp = int(matrix[cls, cls])
        fp = int(matrix[:, cls].sum()) - tp
        fn = int(support[cls]) - tp
        tn = int(matrix.sum()) - tp - fp - fn
        ranked = sorted(candidates[cls], key=lambda item: -item[0])
        positives = np.asarray([item[1] for item in ranked], dtype=bool)
        cumulative = np.cumsum(positives)
        ap = (ap_function(cumulative / ap_support[cls], cumulative / np.arange(1, len(ranked) + 1))
              if ap_support[cls] and ranked else 0. if ap_support[cls] else None)
        rows.append(dict(taxonomy=taxonomy, record_type="class_metrics", semantic_class=name,
                         GT=int(support[cls]), predicted_count=int(matrix[:, cls].sum()),
                         localized_count=int(matrix[cls, :n].sum()), AP50=ap,
                         AP_support=int(ap_support[cls]),
                         missed_count=int(matrix[cls, n]), unmatched_prediction_count=int(matrix[n, cls]),
                         precision=tp / (tp + fp) if tp + fp else None,
                         recall=tp / (tp + fn) if tp + fn else None,
                         F1=2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
                         TP=tp, FP=fp, FN=fn, TN=tn))
    summary = dict(taxonomy=taxonomy, record_type="macro_metrics", semantic_class="all",
                   GT=int(support.sum()), predicted_count=int(matrix[:, :n].sum()),
                   localized_count=localized_total, AP_support=int(ap_support.sum()),
                   label_accuracy=float(np.trace(matrix[:n, :n])) / int(support.sum()) if support.sum() else None)
    for metric in ("AP50", "precision", "recall", "F1"):
        summary[metric] = mean_defined([row[metric] for row in rows])
    rows.append(summary)
    names = [*class_names, "background"]
    rows.extend(dict(taxonomy=taxonomy, record_type="confusion_matrix", true_class=true,
                     predicted_class=predicted, count=int(matrix[i, j]))
                for i, true in enumerate(names) for j, predicted in enumerate(names))
    for row in rows:
        row["metric_iou"] = .5
        row["metric_confidence"] = confidence_threshold
        row["confidence_scope"] = "all_saved_predictions" if confidence_threshold is None else "classification_confidence_filter"
        row["recall_definition"] = "correctly localized and classified GT / all eligible GT of class"
        row["iou_comparison"] = ">"
        row["AP_definition"] = "localization-first top-label AP; all eligible GT denominator; unmatched predictions FP; IoU >= 0.5"
        if confidence_threshold is not None:
            row["AP_definition"] += f"; input confidence >= {confidence_threshold}"
        if "AP50" in row:
            row["AP@0.50"] = row["AP50"]
    return rows
