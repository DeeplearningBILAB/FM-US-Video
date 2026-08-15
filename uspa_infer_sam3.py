#!/usr/bin/env python3
"""
Batch SAM3 + LoRA inference runner for needle ultrasound images.

Default usage:
    python uspa_infer_sam3.py

This runs inference on all default image folders:
  - data/200912
  - data/210826
  - data/223540

Single folder:
    python uspa_infer_sam3.py --input-dir data/210826

Custom folders:
    python uspa_infer_sam3.py --input-dirs data/210826 data/223540
"""

import argparse
import os
import re
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

from infer_sam import SAM3LoRAInference

DEFAULT_INPUT_DIRS = [
    "data/200912",
    "data/210826",
    "data/223540",
    "data/invivo_human",
]
DEFAULT_OUTPUT_BASE = "outputs/needle_ultrasound_5sets_train80_val20"


def resolve_script_relative(path_str: str, script_dir: Path) -> Path:
    """Resolve relative paths against this script's directory."""
    path = Path(path_str)
    if path.is_absolute():
        return path
    return script_dir / path


def natural_key(path: Path):
    """Sort files naturally: No.2.jpg before No.10.jpg."""
    return [int(x) if x.isdigit() else x.lower() for x in re.split(r"(\d+)", path.name)]


def list_jpgs(input_dir: Path) -> List[Path]:
    return sorted(
        [p for p in input_dir.iterdir() if p.is_file() and p.suffix.lower() == ".jpg"],
        key=natural_key,
    )


def box_iou_xyxy(box_a: np.ndarray, box_b: np.ndarray) -> float:
    """IoU for two boxes in [x1, y1, x2, y2] format."""
    ax1, ay1, ax2, ay2 = box_a.tolist()
    bx1, by1, bx2, by2 = box_b.tolist()
    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter_area
    if union <= 0.0:
        return 0.0
    return inter_area / union


def mask_to_box_xyxy(mask: np.ndarray):
    """Convert binary mask to tight [x1, y1, x2, y2] box."""
    ys, xs = np.where(mask.astype(bool))
    if len(xs) == 0 or len(ys) == 0:
        return None
    x1, x2 = float(xs.min()), float(xs.max())
    y1, y2 = float(ys.min()), float(ys.max())
    return np.array([x1, y1, x2, y2], dtype=np.float32)


def filter_tracking_result(results: dict, prev_box: Optional[np.ndarray]) -> Tuple[dict, Optional[np.ndarray]]:
    """
    Keep one stable detection for sequence frames.
    - Frame 1: highest confidence.
    - Later frames: best combined score from confidence + IoU with previous box.
    - If a mask exists, use a mask-derived tight box for better shaft fit.
    """
    if 0 not in results:
        return results, prev_box

    prompt_result = results[0]
    if prompt_result["num_detections"] == 0:
        return results, prev_box

    boxes = prompt_result["boxes"]
    scores = prompt_result["scores"]
    masks = prompt_result["masks"]

    if boxes is None or scores is None or len(scores) == 0:
        return results, prev_box

    if prev_box is None:
        best_idx = int(np.argmax(scores))
    else:
        ious = np.array([box_iou_xyxy(b, prev_box) for b in boxes], dtype=np.float32)
        rank_score = (0.65 * scores.astype(np.float32)) + (0.35 * ious)
        best_idx = int(np.argmax(rank_score))

    best_box = boxes[best_idx].astype(np.float32)
    best_score = float(scores[best_idx])
    best_mask = None

    if masks is not None:
        best_mask = masks[best_idx]
        mask_box = mask_to_box_xyxy(best_mask)
        if mask_box is not None:
            best_box = mask_box

    prompt_result["boxes"] = np.expand_dims(best_box, axis=0)
    prompt_result["scores"] = np.array([best_score], dtype=np.float32)
    prompt_result["masks"] = np.expand_dims(best_mask, axis=0) if best_mask is not None else None
    prompt_result["num_detections"] = 1
    return results, best_box


def output_dir_for_input(input_dir: Path, output_base: Path) -> Path:
    return output_base / f"inference_{input_dir.name}"


def run_dataset(
    inferencer: SAM3LoRAInference,
    input_dir: Path,
    output_dir: Path,
    prompt: str,
    show_boxes: bool,
    show_masks: bool,
    show_labels: bool,
    independent_frames: bool,
    label_font_size: int,
    label_top_margin: int,
) -> int:
    image_paths = list_jpgs(input_dir)
    if not image_paths:
        print(f"Skipping {input_dir}: no .jpg files found.")
        return 0

    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("Needle ultrasound batch inference")
    print(f"Input dir : {input_dir}")
    print(f"Output dir: {output_dir}")
    print(f"Images    : {len(image_paths)}")
    print(f"Prompt    : {prompt}")
    print("=" * 72)

    total_detections = 0
    prev_box = None
    for idx, image_path in enumerate(image_paths, start=1):
        results = inferencer.predict(str(image_path), [prompt])
        if not independent_frames:
            results, prev_box = filter_tracking_result(results, prev_box)
        per_image_detections = int(results[0]["num_detections"])
        total_detections += per_image_detections

        output_path = output_dir / f"{image_path.stem}_infer.png"
        inferencer.visualize(
            results=results,
            output_path=str(output_path),
            show_boxes=show_boxes,
            show_masks=show_masks,
            show_labels=show_labels,
            label_font_size=label_font_size,
            label_position="center_top",
            label_top_margin=label_top_margin,
            label_bold=True,
        )
        print(
            f"[{idx}/{len(image_paths)}] {image_path.name} -> {output_path.name} "
            f"(detections={per_image_detections})"
        )

    print(f"Saved {len(image_paths)} outputs to: {output_dir}")
    print(f"Total detections in {input_dir.name}: {total_detections}")
    return total_detections


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run batch SAM3 LoRA inference on a folder of ultrasound JPG images."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/needle_ultrasound_config.yaml",
        help="Path to model config YAML.",
    )
    parser.add_argument(
        "--weights",
        type=str,
        default="outputs/needle_ultrasound_5sets_train80_val20/best_lora_weights.pt",
        help="Path to LoRA weights file.",
    )
    parser.add_argument(
        "--input-dir",
        type=str,
        default=None,
        help="Run one input folder (e.g. data/210826).",
    )
    parser.add_argument(
        "--input-dirs",
        type=str,
        nargs="+",
        default=None,
        help="Run multiple input folders (e.g. data/210826 data/223540).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Output folder for a single --input-dir run. Ignored for multiple folders.",
    )
    parser.add_argument(
        "--output-base",
        type=str,
        default=DEFAULT_OUTPUT_BASE,
        help="Base output folder used for multi-dataset runs.",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default="needle",
        help='Text prompt used for inference (default: "needle").',
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.1,
        help="Detection confidence threshold (default: 0.1).",
    )
    parser.add_argument(
        "--nms-iou",
        type=float,
        default=0.5,
        help="NMS IoU threshold (default: 0.5).",
    )
    parser.add_argument(
        "--resolution",
        type=int,
        default=1008,
        help="Model input resolution (default: 1008).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help='Device override, e.g. "cuda" or "cpu".',
    )
    parser.add_argument(
        "--show-boxes",
        action="store_true",
        help="Show bounding boxes in saved visualizations (default: hidden).",
    )
    parser.add_argument(
        "--no-boxes",
        action="store_true",
        help="Backward-compatible alias to keep bounding boxes hidden.",
    )
    parser.add_argument(
        "--no-masks",
        action="store_true",
        help="Hide segmentation masks in saved visualizations.",
    )
    parser.add_argument(
        "--show-labels",
        action="store_true",
        help="Show yellow needle/score text on saved images (default: hidden).",
    )
    parser.add_argument(
        "--independent-frames",
        action="store_true",
        help="Disable sequence tracking and keep all detections per image.",
    )
    parser.add_argument(
        "--label-font-size",
        type=int,
        default=48,
        help="Font size for yellow needle/score label (default: 48).",
    )
    parser.add_argument(
        "--label-top-margin",
        type=int,
        default=8,
        help="Pixels from top edge for center-top label (default: 8).",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    script_dir = Path(__file__).resolve().parent

    if args.input_dirs:
        input_dirs = [resolve_script_relative(p, script_dir) for p in args.input_dirs]
    elif args.input_dir:
        input_dirs = [resolve_script_relative(args.input_dir, script_dir)]
    else:
        input_dirs = [resolve_script_relative(p, script_dir) for p in DEFAULT_INPUT_DIRS]

    config_path = resolve_script_relative(args.config, script_dir)
    weights_path = resolve_script_relative(args.weights, script_dir)
    output_base = resolve_script_relative(args.output_base, script_dir)
    dataset_jobs = []
    for input_dir in input_dirs:
        if not input_dir.exists():
            raise FileNotFoundError(f"Input folder not found: {input_dir}")
        if len(input_dirs) == 1 and args.output_dir:
            output_dir = resolve_script_relative(args.output_dir, script_dir)
        else:
            output_dir = output_dir_for_input(input_dir, output_base)
        dataset_jobs.append((input_dir, output_dir))

    inferencer = SAM3LoRAInference(
        config_path=str(config_path),
        weights_path=str(weights_path),
        resolution=args.resolution,
        detection_threshold=args.threshold,
        nms_iou_threshold=args.nms_iou,
        device=args.device,
    )

    total_detections = 0
    for input_dir, output_dir in dataset_jobs:
        total_detections += run_dataset(
            inferencer=inferencer,
            input_dir=input_dir,
            output_dir=output_dir,
            prompt=args.prompt,
            show_boxes=args.show_boxes and not args.no_boxes,
            show_masks=not args.no_masks,
            show_labels=args.show_labels,
            independent_frames=args.independent_frames,
            label_font_size=args.label_font_size,
            label_top_margin=args.label_top_margin,
        )

    print("=" * 72)
    print("Done.")
    print(f"Datasets processed: {len(dataset_jobs)}")
    print(f"Total detections across all datasets: {total_detections}")
    print("=" * 72)


if __name__ == "__main__":
    main()
