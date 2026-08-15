#!/usr/bin/env python3
"""
Dataset verification utility for ultrasound needle COCO data.
"""

import argparse
import json
from pathlib import Path


def load_json(path: Path):
    with open(path, "r") as f:
        return json.load(f)


def verify_split(split_dir: Path, target_category_id: int):
    ann_path = split_dir / "_annotations.coco.json"
    if not ann_path.exists():
        raise FileNotFoundError(f"Missing annotation file: {ann_path}")

    data = load_json(ann_path)
    images = data.get("images", [])
    anns = data.get("annotations", [])
    categories = data.get("categories", [])

    category_counts = {}
    for ann in anns:
        cid = ann.get("category_id", -1)
        category_counts[cid] = category_counts.get(cid, 0) + 1

    filtered_anns = [a for a in anns if a.get("category_id") == target_category_id]
    missing_masks = sum(1 for a in filtered_anns if not a.get("segmentation"))

    print(f"\n[{split_dir.name}]")
    print(f"  images: {len(images)}")
    print(f"  annotations: {len(anns)}")
    print(f"  filtered_annotations(category={target_category_id}): {len(filtered_anns)}")
    print(f"  missing_segmentation_in_filtered: {missing_masks}")
    print(f"  categories: {categories}")
    print(f"  category_distribution: {category_counts}")

    if filtered_anns:
        first = filtered_anns[0]
        print(f"  sample_bbox_xywh: {first.get('bbox')}")
        print(f"  sample_has_polygon: {isinstance(first.get('segmentation'), list)}")


def main():
    parser = argparse.ArgumentParser(description="Verify ultrasound needle COCO dataset.")
    parser.add_argument("--data-dir", type=str, default="data", help="Dataset root with train/valid/test")
    parser.add_argument("--target-category-id", type=int, default=1, help="Needle category id to keep")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    for split in ["train", "valid", "test"]:
        split_dir = data_dir / split
        if not split_dir.exists():
            print(f"\n[{split}] missing (skipped)")
            continue
        verify_split(split_dir, args.target_category_id)

    print("\nVerification complete.")
    print("Training augmentations are configured in configs/needle_ultrasound_config.yaml")
    print("and applied on-the-fly by COCOSegmentDataset in train_sam3_lora_native.py.")


if __name__ == "__main__":
    main()
