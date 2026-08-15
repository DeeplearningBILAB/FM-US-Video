#!/usr/bin/env python3
"""
Evaluate invivo_human frames against manually labeled JPG overlays.

Assumes:
- original frames: data/invivo_human/*.jpg
- labeled overlays: data/invivo_human/label/*.jpg (same file names)

GT mask is extracted by absolute RGB difference between original and label image.
"""

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from PIL import Image as PILImage
from tqdm import tqdm

from eval_non_coco_sets import (
    SAM3LoRAInference,
    _IMPORT_ERROR,
    clean_binary_mask,
    compute_tolerant_overlap_metrics,
    detect_one_mask,
    list_jpgs,
    save_debug_overlay,
    summarize_gt_metrics,
    write_csv,
)
from metrics import compute_mask_metrics


def extract_gt_mask_from_label_pair(
    image_rgb: np.ndarray,
    label_rgb: np.ndarray,
    diff_threshold: int,
    gt_clean_mode: str,
    gt_min_component_area: int,
) -> np.ndarray:
    if label_rgb.shape[:2] != image_rgb.shape[:2]:
        label_pil = PILImage.fromarray(label_rgb)
        label_pil = label_pil.resize((image_rgb.shape[1], image_rgb.shape[0]), resample=PILImage.NEAREST)
        label_rgb = np.asarray(label_pil, dtype=np.uint8)

    diff = np.abs(label_rgb.astype(np.int16) - image_rgb.astype(np.int16)).sum(axis=2)
    gt_raw = diff > int(diff_threshold)
    gt_mask = clean_binary_mask(
        gt_raw,
        clean_mode=gt_clean_mode,
        min_component_area=gt_min_component_area,
    )
    return gt_mask.astype(bool)


def evaluate_invivo_with_labels(
    inferencer: SAM3LoRAInference,
    image_dir: Path,
    label_dir: Path,
    results_dir: Path,
    prompt: str,
    independent_frames: bool,
    metric_mask_mode: str,
    pixel_to_mm_ratio: float,
    gt_clean_mode: str,
    gt_min_component_area: int,
    tolerance_px: int,
    diff_threshold: int,
    debug_overlay_dir: Optional[Path],
    debug_overlay_max_frames: int,
) -> Dict:
    image_paths = list_jpgs(image_dir)
    if not image_paths:
        raise ValueError(f"No JPG files found in {image_dir}")
    if not label_dir.exists():
        raise FileNotFoundError(f"Label folder not found: {label_dir}")

    rows: List[Dict] = []
    prev_box = None

    for i, img_path in enumerate(tqdm(image_paths, desc="Eval invivo_human_labeled")):
        lbl_path = label_dir / img_path.name
        if not lbl_path.exists():
            # Skip frames without labels; still keep process robust if user labels subset.
            continue

        image_rgb = np.asarray(PILImage.open(img_path).convert("RGB"), dtype=np.uint8)
        label_rgb = np.asarray(PILImage.open(lbl_path).convert("RGB"), dtype=np.uint8)
        gt_mask = extract_gt_mask_from_label_pair(
            image_rgb=image_rgb,
            label_rgb=label_rgb,
            diff_threshold=diff_threshold,
            gt_clean_mode=gt_clean_mode,
            gt_min_component_area=gt_min_component_area,
        )

        pil = PILImage.fromarray(image_rgb)
        pred_mask, score, prev_box = detect_one_mask(
            inferencer=inferencer,
            pil_image=pil,
            prompt=prompt,
            independent_frames=independent_frames,
            prev_box=prev_box,
            metric_mask_mode=metric_mask_mode,
            gt_mask_for_matching=gt_mask,
        )

        metrics = compute_mask_metrics(
            pred_mask,
            gt_mask,
            threshold=0.5,
            pixel_to_mm_ratio=pixel_to_mm_ratio,
        )
        tol = compute_tolerant_overlap_metrics(pred_mask, gt_mask, tolerance_px=tolerance_px)
        if tolerance_px > 0 and not np.isnan(tol["dice_tol"]) and not np.isnan(tol["iou_tol"]):
            dice_out = float(tol["dice_tol"])
            iou_out = float(tol["iou_tol"])
        else:
            dice_out = float(metrics["dice"])
            iou_out = float(metrics["iou"])

        if debug_overlay_dir is not None and len(rows) < debug_overlay_max_frames:
            save_debug_overlay(
                image_rgb=image_rgb,
                gt_mask=gt_mask,
                pred_mask=pred_mask,
                out_path=debug_overlay_dir / f"frame_{img_path.stem.zfill(4)}_overlay.png",
                dice=dice_out,
                iou=iou_out,
                mhd_mm=float(metrics["mhd_mm"]),
            )

        rows.append(
            {
                "frame_index": i,
                "file_name": img_path.name,
                "label_file": lbl_path.name,
                "detected": int(score > 0),
                "score": float(score),
                "dice": dice_out,
                "iou": iou_out,
                "mhd_px": float(metrics["mhd_px"]),
                "mhd_mm": float(metrics["mhd_mm"]),
                "pred_area_px": int(metrics["pred_area_px"]),
                "gt_area_px": int(metrics["gt_area_px"]),
                "intersection_px": int(metrics["intersection_px"]),
                "union_px": int(metrics["union_px"]),
            }
        )

    if not rows:
        raise ValueError(
            f"No evaluable frames found. Ensure labels exist in {label_dir} "
            "with same file names as source images."
        )

    csv_path = results_dir / "invivo_human_labeled_per_frame_metrics.csv"
    write_csv(
        csv_path,
        rows,
        fieldnames=[
            "frame_index",
            "file_name",
            "label_file",
            "detected",
            "score",
            "dice",
            "iou",
            "mhd_px",
            "mhd_mm",
            "pred_area_px",
            "gt_area_px",
            "intersection_px",
            "union_px",
        ],
    )

    summary = summarize_gt_metrics(rows)
    summary.update(
        {
            "dataset_name": "invivo_human_labeled",
            "dataset_type": "with_gt_manual_jpg",
            "source_image_dir": str(image_dir),
            "source_label_dir": str(label_dir),
            "num_frames_with_labels": len(rows),
            "metric_mask_mode": metric_mask_mode,
            "gt_clean_mode": gt_clean_mode,
            "gt_min_component_area": int(gt_min_component_area),
            "tolerance_px": int(tolerance_px),
            "label_diff_threshold": int(diff_threshold),
            "per_frame_metrics_file": str(csv_path),
            "debug_overlay_dir": str(debug_overlay_dir) if debug_overlay_dir is not None else None,
        }
    )
    return summary


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Evaluate invivo_human with manual JPG label overlays.")
    p.add_argument("--config", type=str, default="configs/needle_ultrasound_config.yaml")
    p.add_argument(
        "--weights",
        type=str,
        default="outputs/needle_ultrasound_5sets_train80_val20/best_lora_weights.pt",
    )
    p.add_argument("--image-dir", type=str, default="data/invivo_human")
    p.add_argument("--label-dir", type=str, default="data/invivo_human/label")
    p.add_argument("--results-dir", type=str, default="results/invivo_human_labeled_eval")
    p.add_argument("--prompt", type=str, default="needle")
    p.add_argument("--threshold", type=float, default=0.1)
    p.add_argument("--nms-iou", type=float, default=0.5)
    p.add_argument("--resolution", type=int, default=1008)
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--independent-frames", action="store_true")
    p.add_argument(
        "--metric-mask-mode",
        type=str,
        default="best_iou",
        choices=["top1", "union", "best_iou"],
    )
    p.add_argument(
        "--gt-clean-mode",
        type=str,
        default="largest_min_area",
        choices=["none", "min_area", "largest", "largest_min_area"],
    )
    p.add_argument("--gt-min-component-area", type=int, default=20)
    p.add_argument("--tolerance-px", type=int, default=2)
    p.add_argument(
        "--label-diff-threshold",
        type=int,
        default=40,
        help="Pixel-difference threshold used to extract GT mask from labeled JPG vs original.",
    )
    p.add_argument("--pixel-to-mm-ratio", type=float, default=0.1)
    p.add_argument("--save-debug-overlays", action="store_true")
    p.add_argument("--debug-overlay-max-frames", type=int, default=100)
    return p


def main():
    args = build_parser().parse_args()
    if _IMPORT_ERROR is not None:
        raise RuntimeError(
            "Required runtime dependencies for SAM3 inference are missing. "
            "Activate your project environment first (e.g., sam3uspa\\Scripts\\Activate.ps1), "
            f"then re-run. Original import error: {_IMPORT_ERROR}"
        )

    root = Path(__file__).resolve().parent
    image_dir = (root / args.image_dir).resolve()
    label_dir = (root / args.label_dir).resolve()
    results_dir = (root / args.results_dir).resolve()
    results_dir.mkdir(parents=True, exist_ok=True)

    inferencer = SAM3LoRAInference(
        config_path=args.config,
        weights_path=args.weights,
        resolution=args.resolution,
        detection_threshold=args.threshold,
        nms_iou_threshold=args.nms_iou,
        device=args.device,
    )

    debug_dir = None
    if args.save_debug_overlays:
        debug_dir = results_dir / "debug_overlays"

    summary = evaluate_invivo_with_labels(
        inferencer=inferencer,
        image_dir=image_dir,
        label_dir=label_dir,
        results_dir=results_dir,
        prompt=args.prompt,
        independent_frames=args.independent_frames,
        metric_mask_mode=args.metric_mask_mode,
        pixel_to_mm_ratio=args.pixel_to_mm_ratio,
        gt_clean_mode=args.gt_clean_mode,
        gt_min_component_area=args.gt_min_component_area,
        tolerance_px=args.tolerance_px,
        diff_threshold=args.label_diff_threshold,
        debug_overlay_dir=debug_dir,
        debug_overlay_max_frames=args.debug_overlay_max_frames,
    )

    summary_path = results_dir / "invivo_human_labeled_eval_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 80)
    print("INVIVO HUMAN LABELED EVALUATION COMPLETE")
    print("=" * 80)
    print(f"Saved summary: {summary_path}")
    print(
        f"invivo_human_labeled: Dice={summary['dice_mean']:.4f}, "
        f"IoU={summary['iou_mean']:.4f}, MHD(mm)={summary['mhd_mm_mean']:.4f}, "
        f"detection_rate={summary['detection_rate']:.4f}"
    )


if __name__ == "__main__":
    main()
