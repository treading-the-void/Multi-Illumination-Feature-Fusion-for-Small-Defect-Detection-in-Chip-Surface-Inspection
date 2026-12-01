#!/usr/bin/env python3
"""Evaluate a D-FINE detector as chip-level four-label classification.

For each chip and defect category, the label is positive when at least one
predicted box of that category reaches ``--score-threshold``.  No box/GT IoU
matching is used.  The checkpoint is the required model argument; use
``--config`` only when evaluating a model whose architecture differs from the
default spatial-gate model.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import torch


PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "tools"))
from paired_inference import infer  # noqa: E402


DEFAULT_CONFIG = PROJECT / "configs/dfine/custom/proposed.yml"
DEFAULT_ANNOTATION = PROJECT / "datasets/chip_multiview/instances_val_multiview.json"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, help="Path to the .pth checkpoint.")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG), help="Matching model YAML.")
    parser.add_argument("--annotation", default=str(DEFAULT_ANNOTATION))
    parser.add_argument("--score-threshold", type=float, default=0.55)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument(
        "--predictions-cache",
        default=None,
        help="Optional existing predictions JSON. If omitted, a cache is created beside the checkpoint.",
    )
    parser.add_argument(
        "--reuse-cache", action="store_true", help="Reuse the default checkpoint-specific cache."
    )
    parser.add_argument("--output", default=None, help="Output Markdown path; JSON is written beside it.")
    return parser.parse_args()


def divide(numerator, denominator):
    return numerator / denominator if denominator else 0.0


def markdown(report):
    overall = report["overall"]
    lines = [
        "# 芯片级多标签分类统计",
        "",
        f"- checkpoint: `{report['checkpoint']}`",
        f"- config: `{report['config']}`",
        f"- 芯片数：{report['chips']}；置信度阈值：{report['score_threshold']:.2f}",
        "- 判定：同一芯片只要出现任意一个同类别预测框达到阈值，即判定该芯片存在该类缺陷；不使用 IoU 匹配。",
        "",
        "| 总体指标 | 数值 |",
        "|---|---:|",
        f"| 四类标签集合完全一致准确率 | {overall['exact_set_accuracy']:.2%} ({overall['exact_set_correct']}/{report['chips']}) |",
        f"| 标签级准确率（Hamming） | {overall['labelwise_accuracy']:.2%} |",
        f"| Micro Precision | {overall['micro']['precision']:.2%} |",
        f"| Micro Recall | {overall['micro']['recall']:.2%} |",
        f"| Micro F1 | {overall['micro']['f1']:.2%} |",
        f"| Macro Precision | {overall['macro']['precision']:.2%} |",
        f"| Macro Recall | {overall['macro']['recall']:.2%} |",
        f"| Macro F1 | {overall['macro']['f1']:.2%} |",
        "",
        "| 缺陷类别 | Support | TP | FP | FN | Accuracy | Precision | Recall | F1 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, row in report["per_class"].items():
        lines.append(
            f"| {name} | {row['support']} | {row['TP']} | {row['FP']} | {row['FN']} | "
            f"{row['accuracy']:.2%} | {row['precision']:.2%} | {row['recall']:.2%} | {row['f1']:.2%} |"
        )
    return "\n".join(lines) + "\n"


def main():
    args = parse_args()
    if not 0.0 <= args.score_threshold <= 1.0:
        raise ValueError("--score-threshold must be in [0, 1]")
    checkpoint = Path(args.checkpoint).resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    annotation = Path(args.annotation).resolve()
    output = Path(args.output).resolve() if args.output else PROJECT / "output" / (
        f"{checkpoint.stem}_chip_multilabel_score{args.score_threshold:.2f}.md"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    cache = Path(args.predictions_cache).resolve() if args.predictions_cache else PROJECT / "output" / (
        f"{checkpoint.stem}_chip_multilabel_predictions.json"
    )
    cache.parent.mkdir(parents=True, exist_ok=True)
    if args.predictions_cache or (args.reuse_cache and cache.is_file()):
        predictions = json.loads(cache.read_text(encoding="utf-8"))
        print(f"Using cached predictions: {cache}")
    else:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is required for inference")
        predictions = infer(
            str(Path(args.config).resolve()), str(checkpoint), annotation,
            (640, 640), args.batch_size, torch.device("cuda")
        )
        cache.write_text(json.dumps(predictions), encoding="utf-8")
        print(f"Saved predictions cache: {cache}")

    dataset = json.loads(annotation.read_text(encoding="utf-8"))
    image_ids = [int(item["id"]) for item in dataset["images"]]
    names = {int(item["id"]): item["name"] for item in dataset["categories"]}
    gt = {image_id: set() for image_id in image_ids}
    pred = {image_id: set() for image_id in image_ids}
    for item in dataset["annotations"]:
        gt[int(item["image_id"])].add(int(item["category_id"]))
    for item in predictions:
        if item["score"] >= args.score_threshold:
            pred[int(item["image_id"])].add(int(item["category_id"]))

    per_class, totals = {}, defaultdict(int)
    for category_id in sorted(names):
        tp = fp = fn = tn = 0
        for image_id in image_ids:
            actual, predicted = category_id in gt[image_id], category_id in pred[image_id]
            if actual and predicted:
                tp += 1
            elif predicted:
                fp += 1
            elif actual:
                fn += 1
            else:
                tn += 1
        for key, value in (("TP", tp), ("FP", fp), ("FN", fn), ("TN", tn)):
            totals[key] += value
        per_class[names[category_id]] = {
            "TP": tp, "FP": fp, "FN": fn, "TN": tn,
            "support": tp + fn,
            "predicted_positive": tp + fp,
            "accuracy": divide(tp + tn, len(image_ids)),
            "precision": divide(tp, tp + fp),
            "recall": divide(tp, tp + fn),
            "f1": divide(2 * tp, 2 * tp + fp + fn),
        }

    exact = sum(gt[image_id] == pred[image_id] for image_id in image_ids)
    labelwise = sum(
        (category_id in gt[image_id]) == (category_id in pred[image_id])
        for image_id in image_ids for category_id in names
    )
    tp, fp, fn = totals["TP"], totals["FP"], totals["FN"]
    report = {
        "checkpoint": str(checkpoint), "config": str(Path(args.config).resolve()),
        "annotation": str(annotation), "score_threshold": args.score_threshold,
        "chips": len(image_ids), "prediction_cache": str(cache), "per_class": per_class,
        "overall": {
            "exact_set_accuracy": divide(exact, len(image_ids)), "exact_set_correct": exact,
            "labelwise_accuracy": divide(labelwise, len(image_ids) * len(names)),
            "micro": {"TP": tp, "FP": fp, "FN": fn, "precision": divide(tp, tp + fp), "recall": divide(tp, tp + fn), "f1": divide(2 * tp, 2 * tp + fp + fn)},
            "macro": {key: sum(row[key] for row in per_class.values()) / len(per_class) for key in ("accuracy", "precision", "recall", "f1")},
        },
    }
    text = markdown(report)
    output.write_text(text, encoding="utf-8")
    output.with_suffix(".json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(text)
    print(f"Markdown: {output}")
    print(f"JSON: {output.with_suffix('.json')}")


if __name__ == "__main__":
    main()
