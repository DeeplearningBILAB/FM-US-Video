#!/usr/bin/env python3
"""
DINOv3 needle-line detection check for all images under data/PA.

This script does NOT output bounding boxes.
It reports whether each image contains a needle-like line candidate
based on unsupervised feature saliency and shape filters.
"""

import argparse
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from transformers import AutoImageProcessor, AutoModel


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Check needle-line detectability on all data/PA images with DINOv3."
    )
    parser.add_argument(
        "--input-root",
        type=str,
        default="data/PA",
        help="Root folder containing PA image subfolders.",
    )
    parser.add_argument(
        "--model-id",
        type=str,
        default="facebook/dinov3-vits16-pretrain-lvd1689m",
        help="DINOv3 model id.",
    )
    parser.add_argument(
        "--mask-quantile",
        type=float,
        default=0.995,
        help="Top saliency quantile for binary candidate mask.",
    )
    parser.add_argument(
        "--min-mask-pixels",
        type=int,
        default=40,
        help="Minimum candidate pixels to be considered.",
    )
    parser.add_argument(
        "--max-area-ratio",
        type=float,
        default=0.03,
        help="Reject masks above this frame-area fraction.",
    )
    parser.add_argument(
        "--min-elongation",
        type=float,
        default=6.0,
        help="Require elongated shape (major/minor variance ratio).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="qwen_outputs",
        help="Output directory for reports.",
    )
    parser.add_argument(
        "--hf-cache-dir",
        type=str,
        default="qwen/hf_cache",
        help="Hugging Face cache directory.",
    )
    parser.add_argument(
        "--preview-count",
        type=int,
        default=60,
        help="How many top-scoring images to export as debug previews.",
    )
    return parser.parse_args()


def resolve_project_relative(path_str: str) -> Path:
    script_dir = Path(__file__).resolve().parent
    project_root = script_dir.parent
    path = Path(path_str)
    if path.is_absolute():
        return path
    return project_root / path


def list_images_recursive(root: Path) -> List[Path]:
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    paths: List[Path] = []
    for dp, _, files in os.walk(root):
        for f in files:
            p = Path(dp) / f
            if p.suffix.lower() in exts:
                paths.append(p)
    return sorted(paths)


def infer_patch_grid(last_hidden_state: torch.Tensor, input_aspect: float) -> torch.Tensor:
    tokens = last_hidden_state[0]
    n_tokens = tokens.shape[0]

    def infer_hw(n: int, aspect: float) -> Tuple[int, int]:
        candidates: List[Tuple[float, int, int]] = []
        for h in range(1, int(np.sqrt(n)) + 1):
            if n % h != 0:
                continue
            w = n // h
            score = abs((w / h) - aspect)
            candidates.append((score, h, w))
        if not candidates:
            raise ValueError(f"Cannot factor patch token count={n}")
        candidates.sort(key=lambda x: x[0])
        _, h_best, w_best = candidates[0]
        return h_best, w_best

    if n_tokens > 1:
        n_patches = n_tokens - 1
        try:
            gh, gw = infer_hw(n_patches, input_aspect)
            return tokens[1:].reshape(gh, gw, -1)
        except ValueError:
            pass

    gh, gw = infer_hw(n_tokens, input_aspect)
    return tokens.reshape(gh, gw, -1)


def saliency_from_patch_features(patch_feats: torch.Tensor) -> torch.Tensor:
    mean_feat = patch_feats.mean(dim=(0, 1), keepdim=True)
    diff = patch_feats - mean_feat
    sal = torch.linalg.norm(diff, dim=-1)
    sal = sal - sal.min()
    sal = sal / (sal.max() + 1e-6)
    return sal


def upsample_saliency(saliency: torch.Tensor, out_h: int, out_w: int) -> np.ndarray:
    t = saliency.unsqueeze(0).unsqueeze(0)
    up = F.interpolate(t, size=(out_h, out_w), mode="bilinear", align_corners=False)
    return up.squeeze(0).squeeze(0).detach().cpu().numpy()


def mask_elongation(mask: np.ndarray) -> float:
    ys, xs = np.where(mask)
    if len(xs) < 3:
        return 0.0
    pts = np.stack([xs.astype(np.float32), ys.astype(np.float32)], axis=1)
    pts = pts - pts.mean(axis=0, keepdims=True)
    cov = (pts.T @ pts) / max(1, pts.shape[0] - 1)
    eigvals = np.linalg.eigvalsh(cov)
    lam_min = float(max(eigvals[0], 1e-6))
    lam_max = float(max(eigvals[1], lam_min))
    return lam_max / lam_min


def render_overlay(frame_rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    img = frame_rgb.copy()
    alpha = 0.35
    cyan = np.array([0.0, 255.0, 255.0], dtype=np.float32)
    if mask.any():
        region = img[mask].astype(np.float32)
        img[mask] = np.clip((1.0 - alpha) * region + alpha * cyan, 0, 255).astype(np.uint8)
    pil = Image.fromarray(img)
    draw = ImageDraw.Draw(pil)
    draw.text((6, 6), "DINOv3 line-candidate overlay", fill=(255, 255, 0))
    return np.asarray(pil, dtype=np.uint8)


def analyze_image(
    model: AutoModel,
    processor: AutoImageProcessor,
    pil_img: Image.Image,
) -> Tuple[np.ndarray, int, float, float, float]:
    w, h = pil_img.size
    inputs = processor(images=pil_img, return_tensors="pt")
    inputs = {k: v.to(model.device) for k, v in inputs.items()}
    with torch.inference_mode():
        outputs = model(**inputs)

    input_h, input_w = inputs["pixel_values"].shape[-2:]
    patch_feats = infer_patch_grid(outputs.last_hidden_state, input_aspect=float(input_w / input_h))
    sal_patch = saliency_from_patch_features(patch_feats)
    sal_map = upsample_saliency(sal_patch, out_h=h, out_w=w)
    return sal_map, h, w, input_h, input_w


def main() -> None:
    args = parse_args()
    input_root = resolve_project_relative(args.input_root)
    output_root = resolve_project_relative(args.output_dir)
    hf_cache_dir = resolve_project_relative(args.hf_cache_dir)
    output_root.mkdir(parents=True, exist_ok=True)
    hf_cache_dir.mkdir(parents=True, exist_ok=True)

    if not input_root.exists():
        raise FileNotFoundError(f"Input folder not found: {input_root}")

    image_paths = list_images_recursive(input_root)
    if not image_paths:
        raise ValueError(f"No images found under: {input_root}")

    print("=" * 72)
    print("DINOv3 PA needle-line check")
    print(f"Model      : {args.model_id}")
    print(f"Input root : {input_root}")
    print(f"Images     : {len(image_paths)}")
    print(f"HF cache   : {hf_cache_dir}")
    print("=" * 72)

    processor = AutoImageProcessor.from_pretrained(args.model_id, cache_dir=str(hf_cache_dir))
    model = AutoModel.from_pretrained(
        args.model_id,
        cache_dir=str(hf_cache_dir),
        device_map="auto",
        attn_implementation="sdpa",
    )
    model.eval()

    run_dir = output_root / "pa_dinov3_needle_line_check"
    run_dir.mkdir(parents=True, exist_ok=True)

    image_rows: List[Dict[str, Any]] = []
    folder_stats: Dict[str, Dict[str, int]] = {}

    for i, img_path in enumerate(image_paths):
        pil_img = Image.open(img_path).convert("RGB")
        sal_map, h, w, _, _ = analyze_image(model=model, processor=processor, pil_img=pil_img)

        threshold = float(np.quantile(sal_map, args.mask_quantile))
        mask = sal_map >= threshold
        fg_pixels = int(mask.sum())
        area_ratio = float(fg_pixels / max(1, h * w))
        elongation = float(mask_elongation(mask)) if fg_pixels >= 3 else 0.0
        score = float((1.0 - min(1.0, area_ratio / max(1e-6, args.max_area_ratio))) * min(1.0, elongation / max(1e-6, args.min_elongation)))

        needle_line_detected = (
            fg_pixels >= args.min_mask_pixels
            and area_ratio <= args.max_area_ratio
            and elongation >= args.min_elongation
        )

        rel_parent = str(img_path.parent.relative_to(input_root))
        if rel_parent not in folder_stats:
            folder_stats[rel_parent] = {"images": 0, "detected": 0}
        folder_stats[rel_parent]["images"] += 1
        folder_stats[rel_parent]["detected"] += int(needle_line_detected)

        image_rows.append(
            {
                "image_path": str(img_path),
                "folder": rel_parent,
                "needle_line_detected": int(needle_line_detected),
                "line_score": score,
                "foreground_pixels": fg_pixels,
                "area_ratio": area_ratio,
                "elongation": elongation,
                "threshold": threshold,
            }
        )

        if (i + 1) % 100 == 0 or (i + 1) == len(image_paths):
            print(f"Processed {i + 1}/{len(image_paths)} images")

    folder_rows: List[Dict[str, Any]] = []
    total_detected = 0
    for folder, stats in sorted(folder_stats.items()):
        images_n = stats["images"]
        detected_n = stats["detected"]
        total_detected += detected_n
        folder_rows.append(
            {
                "folder": folder,
                "images": images_n,
                "detected": detected_n,
                "detection_rate": float(detected_n / max(1, images_n)),
            }
        )

    summary = {
        "model_id": args.model_id,
        "input_root": str(input_root),
        "total_images": len(image_paths),
        "detected_images": total_detected,
        "overall_detection_rate": float(total_detected / max(1, len(image_paths))),
        "mask_quantile": args.mask_quantile,
        "min_mask_pixels": args.min_mask_pixels,
        "max_area_ratio": args.max_area_ratio,
        "min_elongation": args.min_elongation,
        "note": (
            "Detection is an unsupervised line-likeness heuristic from DINOv3 features, "
            "not supervised needle segmentation."
        ),
    }

    preview_dir = run_dir / "preview_top_candidates"
    preview_masks_dir = preview_dir / "masks"
    preview_overlays_dir = preview_dir / "overlays"
    preview_dir.mkdir(parents=True, exist_ok=True)
    preview_masks_dir.mkdir(parents=True, exist_ok=True)
    preview_overlays_dir.mkdir(parents=True, exist_ok=True)

    top_rows = sorted(image_rows, key=lambda r: float(r["line_score"]), reverse=True)[: max(0, args.preview_count)]
    preview_rows: List[Dict[str, Any]] = []
    for rank, row in enumerate(top_rows, start=1):
        img_path = Path(row["image_path"])
        pil_img = Image.open(img_path).convert("RGB")
        sal_map, h, w, _, _ = analyze_image(model=model, processor=processor, pil_img=pil_img)
        threshold = float(row["threshold"])
        mask = sal_map >= threshold

        rel_name = f"rank_{rank:03d}_{img_path.stem}.png"
        mask_path = preview_masks_dir / rel_name
        overlay_path = preview_overlays_dir / rel_name

        Image.fromarray((mask.astype(np.uint8) * 255), mode="L").save(mask_path)
        overlay = render_overlay(np.asarray(pil_img, dtype=np.uint8), mask)
        Image.fromarray(overlay).save(overlay_path)

        preview_rows.append(
            {
                "rank": rank,
                "image_path": str(img_path),
                "line_score": row["line_score"],
                "needle_line_detected": row["needle_line_detected"],
                "mask_path": str(mask_path),
                "overlay_path": str(overlay_path),
            }
        )

    summary_path = run_dir / "summary.json"
    folder_path = run_dir / "folder_results.json"
    image_path = run_dir / "image_results.json"
    preview_path = run_dir / "preview_index.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    with open(folder_path, "w", encoding="utf-8") as f:
        json.dump(folder_rows, f, indent=2)
    with open(image_path, "w", encoding="utf-8") as f:
        json.dump(image_rows, f, indent=2)
    with open(preview_path, "w", encoding="utf-8") as f:
        json.dump(preview_rows, f, indent=2)

    print("=" * 72)
    print(f"Summary          : {summary_path}")
    print(f"Per-folder       : {folder_path}")
    print(f"Per-image        : {image_path}")
    print(f"Preview index    : {preview_path}")
    print(f"Preview overlays : {preview_overlays_dir}")
    print(f"Preview masks    : {preview_masks_dir}")
    print(f"Detected images  : {total_detected}/{len(image_paths)}")
    print("=" * 72)


if __name__ == "__main__":
    main()
