#!/usr/bin/env python3
"""
Run DINOv3 image inference on folder(s) and save mask + confidence-map outputs.

This mirrors the SAM3 image-test style, but DINOv3 is unsupervised:
- No text grounding head (prompt is metadata label only).
- Needle score is a heuristic line-likeness confidence.
"""

import argparse
import csv
import os
import re
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont
from transformers import AutoImageProcessor, AutoModel

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate DINOv3 on image folder(s) with needle confidence maps."
    )
    parser.add_argument(
        "--input-dir",
        type=str,
        default=None,
        help="Single input image folder (legacy option).",
    )
    parser.add_argument(
        "--input-dirs",
        type=str,
        nargs="+",
        default=None,
        help="One or more input image folders.",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default="needle",
        help='Prompt label for outputs (DINOv3 itself is not prompt-conditioned).',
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
        help="Top saliency quantile used to form binary mask candidate.",
    )
    parser.add_argument(
        "--min-mask-pixels",
        type=int,
        default=40,
        help="Minimum foreground pixels to count as candidate detection.",
    )
    parser.add_argument(
        "--max-area-ratio",
        type=float,
        default=0.03,
        help="Reject masks larger than this fraction of frame area.",
    )
    parser.add_argument(
        "--min-elongation",
        type=float,
        default=6.0,
        help="Require major/minor axis ratio above this value.",
    )
    parser.add_argument(
        "--max-images",
        type=int,
        default=None,
        help="Optional max number of images per folder for quick tests.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="qwen_outputs",
        help="Base output directory.",
    )
    parser.add_argument(
        "--hf-cache-dir",
        type=str,
        default="qwen/hf_cache",
        help="Hugging Face cache directory.",
    )
    return parser.parse_args()


def resolve_project_relative(path_str: str) -> Path:
    path = Path(path_str)
    if path.is_absolute():
        return path
    return PROJECT_ROOT / path


def natural_key(path: Path):
    return [int(x) if x.isdigit() else x.lower() for x in re.split(r"(\d+)", path.name)]


def list_images(input_dir: Path) -> List[Path]:
    supported = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    images = [p for p in input_dir.iterdir() if p.is_file() and p.suffix.lower() in supported]
    return sorted(images, key=natural_key)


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


def score_from_shape(area_ratio: float, elongation: float, max_area_ratio: float, min_elongation: float) -> float:
    area_term = 1.0 - min(1.0, area_ratio / max(1e-6, max_area_ratio))
    elong_term = min(1.0, elongation / max(1e-6, min_elongation))
    return float(max(0.0, area_term * elong_term))


def to_heatmap_rgb(sal_map: np.ndarray) -> np.ndarray:
    # Lightweight blue->cyan->yellow->red heatmap
    x = np.clip(sal_map, 0.0, 1.0).astype(np.float32)
    r = np.clip(2.0 * x - 0.5, 0.0, 1.0)
    g = np.clip(2.0 * np.minimum(x, 1.0 - x) + 0.1, 0.0, 1.0)
    b = np.clip(1.2 - 2.0 * x, 0.0, 1.0)
    rgb = np.stack([r, g, b], axis=-1)
    return (rgb * 255.0).astype(np.uint8)


def render_overlay(image: Image.Image, mask_uint8: np.ndarray, label: str) -> Image.Image:
    image_np = np.asarray(image, dtype=np.uint8).copy()
    mask = mask_uint8.astype(bool)

    alpha = 0.35
    cyan = np.array([0.0, 255.0, 255.0], dtype=np.float32)
    if mask.any():
        region = image_np[mask].astype(np.float32)
        image_np[mask] = np.clip((1.0 - alpha) * region + alpha * cyan, 0, 255).astype(np.uint8)

    overlay_img = Image.fromarray(image_np)
    draw = ImageDraw.Draw(overlay_img)

    font = None
    for font_name in ("arial.ttf", "DejaVuSans.ttf"):
        try:
            font = ImageFont.truetype(font_name, 14)
            break
        except OSError:
            continue
    if font is None:
        font = ImageFont.load_default()

    draw.text((6, 6), label, fill=(255, 255, 0), font=font)
    return overlay_img


def analyze_image(
    model: AutoModel,
    processor: AutoImageProcessor,
    image: Image.Image,
    args: argparse.Namespace,
) -> Tuple[np.ndarray, np.ndarray, float, int]:
    w, h = image.size
    inputs = processor(images=image, return_tensors="pt")
    inputs = {k: v.to(model.device) for k, v in inputs.items()}

    with torch.inference_mode():
        outputs = model(**inputs)

    input_h, input_w = inputs["pixel_values"].shape[-2:]
    patch_feats = infer_patch_grid(outputs.last_hidden_state, input_aspect=float(input_w / input_h))
    sal_patch = saliency_from_patch_features(patch_feats)
    sal_map = upsample_saliency(sal_patch, out_h=h, out_w=w)

    threshold = float(np.quantile(sal_map, args.mask_quantile))
    mask = sal_map >= threshold
    fg_pixels = int(mask.sum())
    area_ratio = float(fg_pixels / max(1, h * w))
    elongation = float(mask_elongation(mask)) if fg_pixels >= 3 else 0.0
    needle_score = score_from_shape(
        area_ratio=area_ratio,
        elongation=elongation,
        max_area_ratio=args.max_area_ratio,
        min_elongation=args.min_elongation,
    )

    detected = int(
        fg_pixels >= args.min_mask_pixels
        and area_ratio <= args.max_area_ratio
        and elongation >= args.min_elongation
    )

    metrics = np.array([needle_score, fg_pixels, area_ratio, elongation], dtype=np.float64)
    return sal_map, mask.astype(np.uint8), float(threshold), detected, metrics


def main() -> None:
    args = parse_args()
    output_base = resolve_project_relative(args.output_dir)
    hf_cache_dir = resolve_project_relative(args.hf_cache_dir)
    output_base.mkdir(parents=True, exist_ok=True)
    hf_cache_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HOME", str(hf_cache_dir))

    if args.input_dirs:
        input_dirs = [resolve_project_relative(p) for p in args.input_dirs]
    elif args.input_dir:
        input_dirs = [resolve_project_relative(args.input_dir)]
    else:
        input_dirs = [
            resolve_project_relative("data/200912"),
            resolve_project_relative("data/210826"),
            resolve_project_relative("data/223540"),
            resolve_project_relative("data/invivo_human"),
        ]

    for input_dir in input_dirs:
        if not input_dir.exists():
            raise FileNotFoundError(f"Input folder not found: {input_dir}")

    print("=" * 72)
    print("DINOv3 image needle test")
    print(f"Input dirs  : {len(input_dirs)}")
    for d in input_dirs:
        print(f"  - {d}")
    print(f"Prompt label: {args.prompt}")
    print(f"Model       : {args.model_id}")
    print(f"HF cache    : {hf_cache_dir}")
    print("=" * 72)

    processor = AutoImageProcessor.from_pretrained(args.model_id, cache_dir=str(hf_cache_dir))
    model = AutoModel.from_pretrained(
        args.model_id,
        cache_dir=str(hf_cache_dir),
        device_map="auto",
        attn_implementation="sdpa",
    )
    model.eval()

    for input_dir in input_dirs:
        image_paths = list_images(input_dir)
        if not image_paths:
            print(f"Skipping {input_dir}: no supported images found.")
            continue
        if args.max_images is not None:
            image_paths = image_paths[: max(0, args.max_images)]

        run_dir = output_base / f"{input_dir.name}_dinov3_{args.prompt}"
        overlay_dir = run_dir / "overlays"
        mask_dir = run_dir / "masks"
        conf_dir = run_dir / "confidence_maps"
        overlay_dir.mkdir(parents=True, exist_ok=True)
        mask_dir.mkdir(parents=True, exist_ok=True)
        conf_dir.mkdir(parents=True, exist_ok=True)

        print("-" * 72)
        print(f"Processing folder: {input_dir}")
        print(f"Images           : {len(image_paths)}")

        rows = []
        detected_count = 0
        for idx, image_path in enumerate(image_paths, start=1):
            image = Image.open(image_path).convert("RGB")
            sal_map, mask_uint8, threshold, detected, metrics = analyze_image(
                model=model, processor=processor, image=image, args=args
            )
            needle_score, fg_pixels, area_ratio, elongation = metrics.tolist()

            detected_count += detected
            label = f"{args.prompt}: {needle_score:.3f}"
            overlay = render_overlay(image=image, mask_uint8=mask_uint8, label=label)
            conf_rgb = to_heatmap_rgb(sal_map)

            mask_png_path = mask_dir / f"{image_path.stem}_mask.png"
            overlay_png_path = overlay_dir / f"{image_path.stem}_overlay.png"
            conf_png_path = conf_dir / f"{image_path.stem}_conf.png"
            Image.fromarray(mask_uint8 * 255).save(mask_png_path)
            overlay.save(overlay_png_path)
            Image.fromarray(conf_rgb).save(conf_png_path)

            rows.append(
                {
                    "image_name": image_path.name,
                    "detected": int(detected),
                    "needle_score": float(needle_score),
                    "threshold": float(threshold),
                    "foreground_pixels": int(fg_pixels),
                    "area_ratio": float(area_ratio),
                    "elongation": float(elongation),
                    "mask_path": str(mask_png_path),
                    "overlay_path": str(overlay_png_path),
                    "confidence_map_path": str(conf_png_path),
                }
            )
            print(
                f"[{idx}/{len(image_paths)}] {image_path.name} -> "
                f"detected={detected}, needle_score={needle_score:.3f}"
            )

        csv_path = run_dir / "scores.csv"
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "image_name",
                    "detected",
                    "needle_score",
                    "threshold",
                    "foreground_pixels",
                    "area_ratio",
                    "elongation",
                    "mask_path",
                    "overlay_path",
                    "confidence_map_path",
                ],
            )
            writer.writeheader()
            writer.writerows(rows)

        print(f"Done. Images processed: {len(image_paths)}")
        print(f"Detected images      : {detected_count}")
        print(f"Detection rate       : {detected_count / len(image_paths):.3f}")
        print(f"CSV                  : {csv_path}")
        print(f"Masks                : {mask_dir}")
        print(f"Overlays             : {overlay_dir}")
        print(f"Confidence maps      : {conf_dir}")


if __name__ == "__main__":
    main()
