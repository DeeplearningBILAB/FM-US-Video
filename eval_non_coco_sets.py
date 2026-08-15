#!/usr/bin/env python3
"""
Evaluate non-COCO datasets for SAM3 + LoRA.

This script supports two scenarios:
1) Datasets with GT masks (computes Dice / IoU / MHD):
   - data/test/test_set.npz              (GT: arr_1)
   - data/exp_set_sequence_21            (GT: Sequence21_label/*.mat)
   - data/exp_set_sequence_23            (GT: New_labels_XH/*.mat)
2) Datasets without GT masks (reports proxy quality stats only):
   - data/210826
   - data/223540
   - data/invivo_human
"""

import argparse
import csv
import json
import re
from pathlib import Path
from statistics import mean
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image as PILImage
from scipy.io import loadmat
from tqdm import tqdm

from metrics import compute_mask_metrics

try:
    from infer_sam import SAM3LoRAInference
    from uspa_infer_sam3_npz import frame_to_uint8_rgb, predict_from_pil, select_sequence_detection
    _IMPORT_ERROR = None
except Exception as exc:
    SAM3LoRAInference = None  # type: ignore[assignment]
    frame_to_uint8_rgb = None  # type: ignore[assignment]
    predict_from_pil = None  # type: ignore[assignment]
    select_sequence_detection = None  # type: ignore[assignment]
    _IMPORT_ERROR = exc


def natural_key(path: Path):
    return [int(x) if x.isdigit() else x.lower() for x in re.split(r"(\d+)", path.name)]


def list_jpgs(input_dir: Path) -> List[Path]:
    return sorted(
        [p for p in input_dir.iterdir() if p.is_file() and p.suffix.lower() == ".jpg"],
        key=natural_key,
    )


def mat_mask_to_bool(mask: np.ndarray) -> np.ndarray:
    arr = np.asarray(mask)
    if arr.ndim == 3 and arr.shape[-1] == 1:
        arr = arr[..., 0]
    if arr.max() > 1:
        return arr > 127
    return arr > 0.5


def read_mat_mask(path: Path) -> np.ndarray:
    data = loadmat(path)
    for key in ("data", "da", "mask", "label", "arr_0"):
        if key in data:
            return mat_mask_to_bool(data[key])
    # Fallback: pick first non-metadata key.
    keys = [k for k in data.keys() if not k.startswith("__")]
    if not keys:
        raise ValueError(f"No mask array found in {path}")
    return mat_mask_to_bool(data[keys[0]])


def np_mask_to_bool(mask: np.ndarray) -> np.ndarray:
    arr = np.asarray(mask)
    if arr.ndim == 3 and arr.shape[-1] == 1:
        arr = arr[..., 0]
    if arr.max() > 1:
        return arr > 127
    return arr > 0.5


def clean_binary_mask(mask: np.ndarray, clean_mode: str = "none", min_component_area: int = 20) -> np.ndarray:
    """
    Clean binary GT masks to reduce speckle-label artifacts.

    clean_mode:
      - none: no post-processing
      - min_area: keep all components >= min_component_area
      - largest: keep only largest connected component
      - largest_min_area: first min_area filter, then keep largest
    """
    mask_u8 = mask.astype(np.uint8)
    if clean_mode == "none":
        return mask_u8.astype(bool)

    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask_u8, connectivity=8)
    if n_labels <= 1:
        return mask_u8.astype(bool)

    comp_stats = stats[1:]  # exclude background
    comp_areas = comp_stats[:, cv2.CC_STAT_AREA]
    comp_ids = np.arange(1, n_labels)

    keep_ids = comp_ids.copy()
    if clean_mode in ("min_area", "largest_min_area"):
        keep_ids = comp_ids[comp_areas >= max(1, int(min_component_area))]
        if len(keep_ids) == 0:
            keep_ids = np.array([comp_ids[int(np.argmax(comp_areas))]])

    if clean_mode in ("largest", "largest_min_area"):
        if len(keep_ids) == 0:
            keep_ids = np.array([comp_ids[int(np.argmax(comp_areas))]])
        else:
            areas_kept = np.array([comp_areas[i - 1] for i in keep_ids], dtype=np.int64)
            keep_ids = np.array([keep_ids[int(np.argmax(areas_kept))]])

    out = np.isin(labels, keep_ids)
    return out.astype(bool)


def detect_one_mask(
    inferencer: SAM3LoRAInference,
    pil_image: PILImage.Image,
    prompt: str,
    independent_frames: bool,
    prev_box: Optional[np.ndarray],
    metric_mask_mode: str,
    gt_mask_for_matching: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, float, Optional[np.ndarray]]:
    frame_result = predict_from_pil(inferencer, pil_image, prompt)
    if (
        metric_mask_mode == "top1"
        and not independent_frames
        and frame_result["num_detections"] > 0
    ):
        frame_result, prev_box = select_sequence_detection(frame_result, prev_box)

    if frame_result["num_detections"] > 0 and frame_result["masks"] is not None:
        masks = frame_result["masks"].astype(bool)
        scores = frame_result["scores"]
        if metric_mask_mode == "union":
            pred_mask = np.any(masks, axis=0)
            score = float(np.max(scores)) if scores is not None else 0.0
        elif metric_mask_mode == "best_iou":
            # Oracle selection for analysis: choose detection with highest IoU
            # against GT on this frame. This is an optimistic upper bound.
            if gt_mask_for_matching is None:
                best_idx = 0
            else:
                ious = []
                gt_bool = gt_mask_for_matching.astype(bool)
                for m in masks:
                    inter = np.logical_and(m, gt_bool).sum()
                    union = np.logical_or(m, gt_bool).sum()
                    iou = float(inter / (union + 1e-6))
                    ious.append(iou)
                best_idx = int(np.argmax(ious)) if len(ious) > 0 else 0
            pred_mask = masks[best_idx]
            score = float(scores[best_idx]) if scores is not None else 0.0
        else:
            pred_mask = masks[0]
            score = float(scores[0]) if scores is not None else 0.0
    else:
        pred_mask = np.zeros((pil_image.height, pil_image.width), dtype=bool)
        score = 0.0
    return pred_mask, score, prev_box


def save_debug_overlay(
    image_rgb: np.ndarray,
    gt_mask: np.ndarray,
    pred_mask: np.ndarray,
    out_path: Path,
    dice: float,
    iou: float,
    mhd_mm: float,
) -> None:
    canvas = image_rgb.copy()
    gt_bool = gt_mask.astype(bool)
    pred_bool = pred_mask.astype(bool)
    tp = np.logical_and(gt_bool, pred_bool)
    fn = np.logical_and(gt_bool, np.logical_not(pred_bool))
    fp = np.logical_and(pred_bool, np.logical_not(gt_bool))

    # Fill map for direct error inspection:
    # TP (yellow), FN (green), FP (red)
    canvas[tp] = (0.70 * canvas[tp] + 0.30 * np.array([255, 255, 0], dtype=np.float32)).astype(np.uint8)
    canvas[fn] = (0.70 * canvas[fn] + 0.30 * np.array([0, 255, 0], dtype=np.float32)).astype(np.uint8)
    canvas[fp] = (0.70 * canvas[fp] + 0.30 * np.array([255, 0, 0], dtype=np.float32)).astype(np.uint8)

    gt_u8 = (gt_mask.astype(np.uint8) * 255)
    pred_u8 = (pred_mask.astype(np.uint8) * 255)

    gt_contours, _ = cv2.findContours(gt_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    pred_contours, _ = cv2.findContours(pred_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # GT green, prediction red
    cv2.drawContours(canvas, gt_contours, -1, (0, 255, 0), 2)
    cv2.drawContours(canvas, pred_contours, -1, (255, 0, 0), 2)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))


def compute_tolerant_overlap_metrics(pred_mask: np.ndarray, gt_mask: np.ndarray, tolerance_px: int) -> Dict[str, float]:
    """
    Compute relaxed overlap metrics by dilating both masks with tolerance radius.
    Useful for thin structures where 1-2 px shifts cause large strict Dice/IoU drops.
    """
    if tolerance_px <= 0:
        return {"dice_tol": np.nan, "iou_tol": np.nan}

    pred_u8 = pred_mask.astype(np.uint8)
    gt_u8 = gt_mask.astype(np.uint8)
    k = int(max(1, tolerance_px))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1))
    pred_d = cv2.dilate(pred_u8, kernel, iterations=1).astype(bool)
    gt_d = cv2.dilate(gt_u8, kernel, iterations=1).astype(bool)

    inter = int(np.logical_and(pred_d, gt_d).sum())
    union = int(np.logical_or(pred_d, gt_d).sum())
    p_area = int(pred_d.sum())
    g_area = int(gt_d.sum())

    dice_tol = float((2.0 * inter) / (p_area + g_area + 1e-6))
    iou_tol = float(inter / (union + 1e-6))
    return {"dice_tol": dice_tol, "iou_tol": iou_tol}


def write_csv(path: Path, rows: List[Dict], fieldnames: List[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def summarize_gt_metrics(rows: List[Dict]) -> Dict:
    if not rows:
        return {}
    dices = [r["dice"] for r in rows]
    ious = [r["iou"] for r in rows]
    mhd_px = [r["mhd_px"] for r in rows]
    mhd_mm = [r["mhd_mm"] for r in rows]
    detected = [r["detected"] for r in rows]
    return {
        "num_frames": len(rows),
        "detection_rate": float(sum(detected) / len(detected)),
        "dice_mean": float(mean(dices)),
        "iou_mean": float(mean(ious)),
        "mhd_px_mean": float(mean(mhd_px)),
        "mhd_mm_mean": float(mean(mhd_mm)),
        "dice_min": float(min(dices)),
        "iou_min": float(min(ious)),
        "mhd_mm_max": float(max(mhd_mm)),
    }


def evaluate_npz_with_gt(
    inferencer: SAM3LoRAInference,
    dataset_name: str,
    npz_path: Path,
    results_dir: Path,
    prompt: str,
    independent_frames: bool,
    pixel_to_mm_ratio: float,
    metric_mask_mode: str,
    gt_clean_mode: str,
    gt_min_component_area: int,
    gt_frame_offset: int = 0,
    tolerance_px: int = 0,
    debug_overlay_dir: Optional[Path] = None,
    debug_overlay_max_frames: int = 0,
) -> Dict:
    data = np.load(npz_path, allow_pickle=True)
    if "arr_0" not in data.files or "arr_1" not in data.files:
        raise ValueError(f"{npz_path} must contain arr_0 frames and arr_1 GT masks.")

    frames = data["arr_0"]
    gt_stack = data["arr_1"]
    n = len(frames)
    rows = []
    prev_box = None

    for i in tqdm(range(n), desc=f"Eval {dataset_name}"):
        gt_idx = i + int(gt_frame_offset)
        if gt_idx < 0 or gt_idx >= len(gt_stack):
            continue
        frame = frame_to_uint8_rgb(frames[i])
        pil = PILImage.fromarray(frame)
        gt_mask = clean_binary_mask(
            np_mask_to_bool(gt_stack[gt_idx]),
            clean_mode=gt_clean_mode,
            min_component_area=gt_min_component_area,
        )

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
        if debug_overlay_dir is not None and i < debug_overlay_max_frames:
            save_debug_overlay(
                image_rgb=frame,
                gt_mask=gt_mask,
                pred_mask=pred_mask,
                out_path=debug_overlay_dir / f"frame_{i + 1:04d}_overlay.png",
                dice=dice_out,
                iou=iou_out,
                mhd_mm=float(metrics["mhd_mm"]),
            )
        rows.append(
            {
                "frame_index": i,
                "gt_index": int(gt_idx),
                "detected": int(score > 0),
                "score": score,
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

    csv_path = results_dir / f"{dataset_name}_per_frame_metrics.csv"
    write_csv(
        csv_path,
        rows,
        fieldnames=[
            "frame_index",
            "gt_index",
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
            "dataset_name": dataset_name,
            "dataset_type": "with_gt",
            "source": str(npz_path),
            "metric_mask_mode": metric_mask_mode,
            "gt_clean_mode": gt_clean_mode,
            "gt_min_component_area": int(gt_min_component_area),
            "gt_frame_offset": int(gt_frame_offset),
            "tolerance_px": int(tolerance_px),
            "per_frame_metrics_file": str(csv_path),
            "debug_overlay_dir": str(debug_overlay_dir) if debug_overlay_dir is not None else None,
        }
    )
    return summary


def evaluate_sequence_with_gt(
    inferencer: SAM3LoRAInference,
    dataset_name: str,
    npz_path: Path,
    labels_dir: Path,
    results_dir: Path,
    prompt: str,
    independent_frames: bool,
    pixel_to_mm_ratio: float,
    metric_mask_mode: str,
    gt_clean_mode: str,
    gt_min_component_area: int,
    gt_frame_offset: int = 0,
    tolerance_px: int = 0,
    debug_overlay_dir: Optional[Path] = None,
    debug_overlay_max_frames: int = 0,
) -> Dict:
    data = np.load(npz_path, allow_pickle=True)
    if "arr_0" not in data.files:
        raise ValueError(f"{npz_path} must contain arr_0 frames.")

    frames = data["arr_0"]
    gt_from_npz = "arr_1" in data.files
    if gt_from_npz:
        gt_stack = data["arr_1"]
        n = len(frames)
        gt_source_name = "npz_arr_1"
    else:
        mat_paths = sorted([p for p in labels_dir.iterdir() if p.suffix.lower() == ".mat"], key=natural_key)
        if not mat_paths:
            raise ValueError(f"No .mat GT files found in {labels_dir}")
        n = len(frames)
        gt_source_name = "mat_labels"
    rows = []
    prev_box = None

    for i in tqdm(range(n), desc=f"Eval {dataset_name}"):
        gt_idx = i + int(gt_frame_offset)
        if gt_from_npz:
            if gt_idx < 0 or gt_idx >= len(gt_stack):
                continue
        else:
            if gt_idx < 0 or gt_idx >= len(mat_paths):
                continue
        frame = frame_to_uint8_rgb(frames[i])
        pil = PILImage.fromarray(frame)
        if gt_from_npz:
            gt_mask = clean_binary_mask(
                np_mask_to_bool(gt_stack[gt_idx]),
                clean_mode=gt_clean_mode,
                min_component_area=gt_min_component_area,
            )
            gt_file = ""
        else:
            gt_mask = clean_binary_mask(
                read_mat_mask(mat_paths[gt_idx]),
                clean_mode=gt_clean_mode,
                min_component_area=gt_min_component_area,
            )
            gt_file = mat_paths[gt_idx].name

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
        if debug_overlay_dir is not None and i < debug_overlay_max_frames:
            save_debug_overlay(
                image_rgb=frame,
                gt_mask=gt_mask,
                pred_mask=pred_mask,
                out_path=debug_overlay_dir / f"frame_{i + 1:04d}_overlay.png",
                dice=dice_out,
                iou=iou_out,
                mhd_mm=float(metrics["mhd_mm"]),
            )
        rows.append(
            {
                "frame_index": i,
                "gt_index": int(gt_idx),
                "gt_file": gt_file,
                "detected": int(score > 0),
                "score": score,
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

    csv_path = results_dir / f"{dataset_name}_per_frame_metrics.csv"
    write_csv(
        csv_path,
        rows,
        fieldnames=[
            "frame_index",
            "gt_index",
            "gt_file",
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
            "dataset_name": dataset_name,
            "dataset_type": "with_gt",
            "gt_source": gt_source_name,
            "source_npz": str(npz_path),
            "source_labels_dir": str(labels_dir),
            "frames_used": n,
            "frames_npz": int(len(frames)),
            "frames_labels": int(len(mat_paths)) if not gt_from_npz else None,
            "metric_mask_mode": metric_mask_mode,
            "gt_clean_mode": gt_clean_mode,
            "gt_min_component_area": int(gt_min_component_area),
            "gt_frame_offset": int(gt_frame_offset),
            "tolerance_px": int(tolerance_px),
            "per_frame_metrics_file": str(csv_path),
            "debug_overlay_dir": str(debug_overlay_dir) if debug_overlay_dir is not None else None,
        }
    )
    return summary


def evaluate_jpg_folder_no_gt(
    inferencer: SAM3LoRAInference,
    dataset_name: str,
    image_dir: Path,
    results_dir: Path,
    prompt: str,
    independent_frames: bool,
    metric_mask_mode: str,
) -> Dict:
    image_paths = list_jpgs(image_dir)
    if not image_paths:
        raise ValueError(f"No JPG files found in {image_dir}")

    rows = []
    prev_box = None
    prev_pred = None

    for i, image_path in enumerate(tqdm(image_paths, desc=f"No-GT {dataset_name}")):
        pil = PILImage.open(image_path).convert("RGB")
        pred_mask, score, prev_box = detect_one_mask(
            inferencer=inferencer,
            pil_image=pil,
            prompt=prompt,
            independent_frames=independent_frames,
            prev_box=prev_box,
            metric_mask_mode=metric_mask_mode,
        )
        area_px = int(pred_mask.sum())
        area_ratio = float(area_px / float(pred_mask.shape[0] * pred_mask.shape[1]))

        temporal_iou = None
        if prev_pred is not None:
            inter = int(np.logical_and(prev_pred, pred_mask).sum())
            union = int(np.logical_or(prev_pred, pred_mask).sum())
            temporal_iou = float(inter / (union + 1e-6))
        prev_pred = pred_mask

        rows.append(
            {
                "frame_index": i,
                "file_name": image_path.name,
                "detected": int(score > 0),
                "score": score,
                "pred_area_px": area_px,
                "pred_area_ratio": area_ratio,
                "temporal_iou_prev": temporal_iou,
            }
        )

    csv_path = results_dir / f"{dataset_name}_no_gt_proxy_metrics.csv"
    write_csv(
        csv_path,
        rows,
        fieldnames=[
            "frame_index",
            "file_name",
            "detected",
            "score",
            "pred_area_px",
            "pred_area_ratio",
            "temporal_iou_prev",
        ],
    )

    detection_rate = float(sum(r["detected"] for r in rows) / len(rows))
    scores = [r["score"] for r in rows]
    areas = [r["pred_area_ratio"] for r in rows]
    temporal = [r["temporal_iou_prev"] for r in rows if r["temporal_iou_prev"] is not None]

    return {
        "dataset_name": dataset_name,
        "dataset_type": "no_gt",
        "source": str(image_dir),
        "num_frames": len(rows),
        "detection_rate": detection_rate,
        "mean_score": float(mean(scores)),
        "mean_pred_area_ratio": float(mean(areas)),
        "mean_temporal_iou_prev": float(mean(temporal)) if temporal else None,
        "proxy_metrics_file": str(csv_path),
        "note": "No GT available. These are proxy quality/stability indicators only.",
    }


def build_parser():
    parser = argparse.ArgumentParser(
        description="Evaluate non-COCO datasets with/without GT for SAM3 + LoRA."
    )
    parser.add_argument("--config", type=str, default="configs/needle_ultrasound_config.yaml")
    parser.add_argument(
        "--weights",
        type=str,
        default="outputs/needle_ultrasound_5sets_train80_val20/best_lora_weights.pt",
    )
    parser.add_argument("--prompt", type=str, default="needle")
    parser.add_argument("--threshold", type=float, default=0.1)
    parser.add_argument("--nms-iou", type=float, default=0.5)
    parser.add_argument("--resolution", type=int, default=1008)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--independent-frames", action="store_true")
    parser.add_argument(
        "--metric-mask-mode",
        type=str,
        default="union",
        choices=["top1", "union", "best_iou"],
        help="How predicted masks are converted for metrics: top1, union, or best_iou (oracle upper-bound).",
    )
    parser.add_argument(
        "--gt-clean-mode",
        type=str,
        default="largest_min_area",
        choices=["none", "min_area", "largest", "largest_min_area"],
        help="GT mask cleaning mode to suppress speckle labels before metric computation.",
    )
    parser.add_argument(
        "--gt-min-component-area",
        type=int,
        default=20,
        help="Minimum connected-component area (pixels) used by gt clean modes with min_area.",
    )
    parser.add_argument(
        "--gt-frame-offset",
        type=int,
        default=0,
        help="GT frame offset relative to prediction frame index (gt_index = frame_index + offset).",
    )
    parser.add_argument(
        "--tolerance-px",
        type=int,
        default=0,
        help="Relaxed overlap tolerance radius in pixels (0 = strict only, 1-2 recommended for thin needles).",
    )
    parser.add_argument("--pixel-to-mm-ratio", type=float, default=0.1)
    parser.add_argument(
        "--save-debug-overlays",
        action="store_true",
        help="Save per-frame debug overlays (GT contour green, pred contour red) for GT datasets.",
    )
    parser.add_argument(
        "--debug-overlay-max-frames",
        type=int,
        default=100,
        help="Maximum number of overlay images saved per GT dataset.",
    )
    parser.add_argument(
        "--results-dir",
        type=str,
        default="results/non_coco_eval",
        help="Directory to save JSON summaries and CSV per-frame metrics.",
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=[
            "test_set",
            "exp_set_sequence_21",
            "exp_set_sequence_23",
            "210826",
            "223540",
            "invivo_human",
        ],
        choices=[
            "test_set",
            "exp_set_sequence_21",
            "exp_set_sequence_23",
            "210826",
            "223540",
            "invivo_human",
            # Backward-compatible aliases:
            "test",
            "seq21",
            "seq23",
            "all",
        ],
        help="Datasets to run. Use full names (preferred) or aliases. Use 'all' for every supported dataset.",
    )
    return parser


def main():
    args = build_parser().parse_args()
    if _IMPORT_ERROR is not None:
        raise RuntimeError(
            "Required runtime dependencies for SAM3 inference are missing. "
            "Activate your project environment first (e.g., sam3uspa\\Scripts\\Activate.ps1), "
            f"then re-run. Original import error: {_IMPORT_ERROR}"
        )

    # Always resolve dataset paths from this script's project folder so the
    # command works whether launched from the repo root or this folder.
    root = Path(__file__).resolve().parent
    results_dir = Path(args.results_dir).resolve()
    results_dir.mkdir(parents=True, exist_ok=True)

    alias_map = {
        "test": "test_set",
        "seq21": "exp_set_sequence_21",
        "seq23": "exp_set_sequence_23",
    }
    selected = {alias_map.get(name, name) for name in set(args.datasets)}
    if "all" in selected:
        selected = {
            "test_set",
            "exp_set_sequence_21",
            "exp_set_sequence_23",
            "210826",
            "223540",
            "invivo_human",
        }

    inferencer = SAM3LoRAInference(
        config_path=args.config,
        weights_path=args.weights,
        resolution=args.resolution,
        detection_threshold=args.threshold,
        nms_iou_threshold=args.nms_iou,
        device=args.device,
    )

    summaries = []

    if "test_set" in selected:
        debug_dir = None
        if args.save_debug_overlays:
            debug_dir = results_dir / "debug_overlays" / "test_set"
        summaries.append(
            evaluate_npz_with_gt(
                inferencer=inferencer,
                dataset_name="test_set",
                npz_path=root / "data/test/test_set.npz",
                results_dir=results_dir,
                prompt=args.prompt,
                independent_frames=args.independent_frames,
                pixel_to_mm_ratio=args.pixel_to_mm_ratio,
                metric_mask_mode=args.metric_mask_mode,
                gt_clean_mode=args.gt_clean_mode,
                gt_min_component_area=args.gt_min_component_area,
                gt_frame_offset=args.gt_frame_offset,
                tolerance_px=args.tolerance_px,
                debug_overlay_dir=debug_dir,
                debug_overlay_max_frames=args.debug_overlay_max_frames,
            )
        )

    if "exp_set_sequence_21" in selected:
        debug_dir = None
        if args.save_debug_overlays:
            debug_dir = results_dir / "debug_overlays" / "exp_set_sequence_21"
        summaries.append(
            evaluate_sequence_with_gt(
                inferencer=inferencer,
                dataset_name="exp_set_sequence_21",
                npz_path=root / "data/exp_set_sequence_21/exp_set_sequence_21.npz",
                labels_dir=root / "data/exp_set_sequence_21/Sequence21_label",
                results_dir=results_dir,
                prompt=args.prompt,
                independent_frames=args.independent_frames,
                pixel_to_mm_ratio=args.pixel_to_mm_ratio,
                metric_mask_mode=args.metric_mask_mode,
                gt_clean_mode=args.gt_clean_mode,
                gt_min_component_area=args.gt_min_component_area,
                gt_frame_offset=args.gt_frame_offset,
                tolerance_px=args.tolerance_px,
                debug_overlay_dir=debug_dir,
                debug_overlay_max_frames=args.debug_overlay_max_frames,
            )
        )

    if "exp_set_sequence_23" in selected:
        debug_dir = None
        if args.save_debug_overlays:
            debug_dir = results_dir / "debug_overlays" / "exp_set_sequence_23"
        summaries.append(
            evaluate_sequence_with_gt(
                inferencer=inferencer,
                dataset_name="exp_set_sequence_23",
                npz_path=root / "data/exp_set_sequence_23/exp_set_sequence_23.npz",
                labels_dir=root / "data/exp_set_sequence_23/New_labels_XH",
                results_dir=results_dir,
                prompt=args.prompt,
                independent_frames=args.independent_frames,
                pixel_to_mm_ratio=args.pixel_to_mm_ratio,
                metric_mask_mode=args.metric_mask_mode,
                gt_clean_mode=args.gt_clean_mode,
                gt_min_component_area=args.gt_min_component_area,
                gt_frame_offset=args.gt_frame_offset,
                tolerance_px=args.tolerance_px,
                debug_overlay_dir=debug_dir,
                debug_overlay_max_frames=args.debug_overlay_max_frames,
            )
        )

    if "210826" in selected:
        summaries.append(
            evaluate_jpg_folder_no_gt(
                inferencer=inferencer,
                dataset_name="210826",
                image_dir=root / "data/210826",
                results_dir=results_dir,
                prompt=args.prompt,
                independent_frames=args.independent_frames,
                metric_mask_mode=args.metric_mask_mode,
            )
        )

    if "223540" in selected:
        summaries.append(
            evaluate_jpg_folder_no_gt(
                inferencer=inferencer,
                dataset_name="223540",
                image_dir=root / "data/223540",
                results_dir=results_dir,
                prompt=args.prompt,
                independent_frames=args.independent_frames,
                metric_mask_mode=args.metric_mask_mode,
            )
        )

    if "invivo_human" in selected:
        summaries.append(
            evaluate_jpg_folder_no_gt(
                inferencer=inferencer,
                dataset_name="invivo_human",
                image_dir=root / "data/invivo_human",
                results_dir=results_dir,
                prompt=args.prompt,
                independent_frames=args.independent_frames,
                metric_mask_mode=args.metric_mask_mode,
            )
        )

    summary_path = results_dir / "non_coco_eval_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "config": str(Path(args.config).resolve()),
                "weights": str(Path(args.weights).resolve()),
                "prompt": args.prompt,
                "threshold": args.threshold,
                "nms_iou": args.nms_iou,
                "metric_mask_mode": args.metric_mask_mode,
                "gt_clean_mode": args.gt_clean_mode,
                "gt_min_component_area": int(args.gt_min_component_area),
                "gt_frame_offset": int(args.gt_frame_offset),
                "tolerance_px": int(args.tolerance_px),
                "pixel_to_mm_ratio": args.pixel_to_mm_ratio,
                "datasets": summaries,
            },
            f,
            indent=2,
        )

    print("\n" + "=" * 80)
    print("NON-COCO EVALUATION COMPLETE")
    print("=" * 80)
    print(f"Saved summary: {summary_path}")
    for ds in summaries:
        if ds["dataset_type"] == "with_gt":
            print(
                f"{ds['dataset_name']}: Dice={ds['dice_mean']:.4f}, IoU={ds['iou_mean']:.4f}, "
                f"MHD(mm)={ds['mhd_mm_mean']:.4f}, detection_rate={ds['detection_rate']:.4f}"
            )
        else:
            print(
                f"{ds['dataset_name']}: no GT | detection_rate={ds['detection_rate']:.4f}, "
                f"mean_score={ds['mean_score']:.4f}, mean_temporal_iou_prev={ds['mean_temporal_iou_prev']}"
            )


if __name__ == "__main__":
    main()
