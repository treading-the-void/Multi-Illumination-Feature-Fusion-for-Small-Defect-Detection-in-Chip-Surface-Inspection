#!/usr/bin/env python3
"""Build one-chip-per-record COCO files with merged four-view annotations."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]


def iou_xywh(a, b):
    ax1, ay1, aw, ah = map(float, a)
    bx1, by1, bw, bh = map(float, b)
    ax2, ay2, bx2, by2 = ax1 + aw, ay1 + ah, bx1 + bw, by1 + bh
    iw = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    ih = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def merge_boxes(items, threshold=0.5):
    by_class = defaultdict(list)
    for item in items:
        by_class[int(item["category_id"])].append(item)
    merged = []
    for category_id in sorted(by_class):
        boxes = by_class[category_id]
        used = set()
        for index, seed in enumerate(boxes):
            if index in used:
                continue
            group = [index]
            used.add(index)
            for other in range(index + 1, len(boxes)):
                if other not in used and iou_xywh(seed["bbox"], boxes[other]["bbox"]) > threshold:
                    group.append(other)
                    used.add(other)
            coords = [boxes[item]["bbox"] for item in group]
            mean_box = [sum(float(box[d]) for box in coords) / len(coords) for d in range(4)]
            if mean_box[2] > 0 and mean_box[3] > 0:
                merged.append({"category_id": category_id, "bbox": mean_box})
    return merged


def load_view(split, view):
    path = PROJECT / f"datasets/chip_view{view}/instances_{split}_view{view}.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    images = {item["id"]: item for item in data["images"]}
    annotations = defaultdict(list)
    for ann in data["annotations"]:
        annotations[ann["image_id"]].append(ann)
    groups = {}
    for image_id, image in images.items():
        group = image.get("chip_group_id")
        if not group or group in groups:
            raise RuntimeError(f"view{view} {split}: bad group {group}")
        groups[group] = (image, annotations[image_id])
    return data, groups


def build(split, output_dir):
    loaded = [load_view(split, view) for view in range(4)]
    group_sets = [set(groups) for _, groups in loaded]
    if any(groups != group_sets[0] for groups in group_sets[1:]):
        raise RuntimeError(f"{split}: the four group sets do not match")
    categories = loaded[0][0]["categories"]
    if {int(cat["id"]) for cat in categories} != {0, 1, 2, 3}:
        raise RuntimeError(f"{split}: expected category IDs 0..3")

    images_out, annotations_out = [], []
    annotation_id = 1
    for image_id, group in enumerate(sorted(group_sets[0]), start=1):
        records = [loaded[view][1][group][0] for view in range(4)]
        if len({(item["width"], item["height"]) for item in records}) != 1:
            raise RuntimeError(f"{split} {group}: dimensions differ")
        images_out.append(
            {
                "id": image_id,
                "file_name": records[0]["file_name"],
                "view_file_names": [item["file_name"] for item in records],
                "width": records[0]["width"],
                "height": records[0]["height"],
                "chip_group_id": group,
            }
        )
        all_annotations = []
        for view in range(4):
            all_annotations.extend(loaded[view][1][group][1])
        for merged in merge_boxes(all_annotations):
            box = merged["bbox"]
            annotations_out.append(
                {
                    "id": annotation_id,
                    "image_id": image_id,
                    "category_id": merged["category_id"],
                    "bbox": box,
                    "area": box[2] * box[3],
                    "iscrowd": 0,
                }
            )
            annotation_id += 1
    result = {
        "images": images_out,
        "annotations": annotations_out,
        "categories": categories,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"instances_{split}_multiview.json"
    path.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
    print(f"{split}: {len(images_out)} chips, {len(annotations_out)} merged boxes -> {path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-dir", type=Path, default=PROJECT / "datasets/chip_multiview"
    )
    args = parser.parse_args()
    build("train", args.output_dir)
    build("val", args.output_dir)


if __name__ == "__main__":
    main()
