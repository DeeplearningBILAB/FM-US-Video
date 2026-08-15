#!/usr/bin/env python3
"""
Run DINOv3 on sampled video frames and derive a needle candidate mask/bbox.

Important:
- DINOv3 is a feature encoder, not a segmentation model.
- This script uses a heuristic saliency map from patch embeddings.
- Output is a "candidate" needle region, not ground-truth segmentation.
"""

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import av
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from transformers import AutoImageProcessor, AutoModel


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="DINOv3 needle candidate localization on ultrasound video."
    )
    parser.add_argument(
        "--video",
        type=str,
        default="data/video_912.mp4",
        help="Input video path (relative to project root by default).",
    )
    parser.add_argument(
        "--model-id",
        type=str,
        default="facebook/dinov3-vits16-pretrain-lvd1689m",
        help="DINOv3 model id.",
    )
    parser.add_argument(
        "--sample-frames",
        type=int,
        default=12,
        help="How many frames to sample across the video.",
    )
    parser.add_argument(
        "--mask-quantile",
        type=float,
        default=0.985,
        help="Top saliency quantile used to form binary mask candidate.",
    )
    parser.add_argument(
        "--min-mask-pixels",
        type=int,
        default=80,
        help="Minimum foreground pixels to count as detected.",
    )
    parser.add_argument(
        "--max-area-ratio",
        type=float,
        default=0.15,
        help="Reject masks larger than this fraction of frame area.",
    )
    parser.add_argument(
        "--min-elongation",
        type=float,
        default=3.0,
        help="Require major/minor axis ratio above this value.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="qwen_outputs",
        help="Directory for reports and overlays.",
    )
    parser.add_argument(
        "--hf-cache-dir",
        type=str,
        default="qwen/hf_cache",
        help="Hugging Face cache directory.",
    )
    return parser.parse_args()


def resolve_project_relative(path_str: str) -> Path:
    script_dir = Path(__file__).resolve().parent
    project_root = script_dir.parent
    path = Path(path_str)
    if path.is_absolute():
        return path
    return project_root / path


def extract_frames(video_path: Path) -> Tuple[List[np.ndarray], float]:
    frames: List[np.ndarray] = []
    with av.open(str(video_path)) as container:
        video_stream = next(s for s in container.streams if s.type == "video")
        fps = float(video_stream.average_rate) if video_stream.average_rate else 30.0
        for frame in container.decode(video=0):
            frames.append(frame.to_ndarray(format="rgb24"))
    return frames, fps


def sample_indices(total_frames: int, sample_frames: int) -> List[int]:
    if total_frames <= 0:
        return []
    n = max(1, min(sample_frames, total_frames))
    if n == 1:
        return [total_frames // 2]
    vals = np.linspace(0, total_frames - 1, n)
    return sorted({int(round(v)) for v in vals})


def infer_patch_grid(last_hidden_state: torch.Tensor, input_aspect: float) -> torch.Tensor:
    tokens = last_hidden_state[0]  # [N, D]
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

    # Prefer class-token layout if factorable.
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
    # Use outlierness in feature space as a generic saliency proxy.
    # patch_feats: [gh, gw, d]
    mean_feat = patch_feats.mean(dim=(0, 1), keepdim=True)
    diff = patch_feats - mean_feat
    sal = torch.linalg.norm(diff, dim=-1)  # [gh, gw]
    sal = sal - sal.min()
    sal = sal / (sal.max() + 1e-6)
    return sal


def upsample_saliency(saliency: torch.Tensor, out_h: int, out_w: int) -> np.ndarray:
    t = saliency.unsqueeze(0).unsqueeze(0)  # [1,1,gh,gw]
    up = F.interpolate(t, size=(out_h, out_w), mode="bilinear", align_corners=False)
    return up.squeeze(0).squeeze(0).detach().cpu().numpy()


def mask_to_bbox(mask: np.ndarray) -> Tuple[int, int, int, int]:
    ys, xs = np.where(mask)
    x1, x2 = int(xs.min()), int(xs.max())
    y1, y2 = int(ys.min()), int(ys.max())
    return x1, y1, x2, y2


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


def render_overlay(frame: np.ndarray, mask: np.ndarray, bbox: Tuple[int, int, int, int]) -> np.ndarray:
    img = frame.copy()
    alpha = 0.35
    red = np.array([255.0, 0.0, 0.0], dtype=np.float32)
    if mask.any():
        region = img[mask].astype(np.float32)
        img[mask] = np.clip((1.0 - alpha) * region + alpha * red, 0, 255).astype(np.uint8)

    pil = Image.fromarray(img)
    draw = ImageDraw.Draw(pil)
    if bbox is not None:
        draw.rectangle([(bbox[0], bbox[1]), (bbox[2], bbox[3])], outline=(255, 255, 0), width=2)
    return np.asarray(pil, dtype=np.uint8)


def main() -> None:
    args = parse_args()

    video_path = resolve_project_relative(args.video)
    output_root = resolve_project_relative(args.output_dir)
    hf_cache_dir = resolve_project_relative(args.hf_cache_dir)
    output_root.mkdir(parents=True, exist_ok=True)
    hf_cache_dir.mkdir(parents=True, exist_ok=True)

    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")

    print("=" * 72)
    print("DINOv3 video needle candidate probe")
    print(f"Model      : {args.model_id}")
    print(f"Video      : {video_path}")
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

    frames, fps = extract_frames(video_path)
    total_frames = len(frames)
    if total_frames == 0:
        raise ValueError(f"No frames decoded from video: {video_path}")
    indices = sample_indices(total_frames, args.sample_frames)

    print(f"Decoded frames: {total_frames}")
    print(f"Sampled frames: {len(indices)}")
    print(f"FPS          : {fps:.2f}")

    run_dir = output_root / f"{video_path.stem}_dinov3_probe"
    overlays_dir = run_dir / "overlays"
    masks_dir = run_dir / "masks"
    run_dir.mkdir(parents=True, exist_ok=True)
    overlays_dir.mkdir(parents=True, exist_ok=True)
    masks_dir.mkdir(parents=True, exist_ok=True)

    rows: List[Dict[str, Any]] = []
    detected_frames = 0

    for i, idx in enumerate(indices):
        frame = frames[idx]
        h, w = frame.shape[:2]

        pil_img = Image.fromarray(frame)
        inputs = processor(images=pil_img, return_tensors="pt")
        inputs = {k: v.to(model.device) for k, v in inputs.items()}

        with torch.inference_mode():
            outputs = model(**inputs)

        input_h, input_w = inputs["pixel_values"].shape[-2:]
        patch_feats = infer_patch_grid(outputs.last_hidden_state, input_aspect=float(input_w / input_h))
        sal_patch = saliency_from_patch_features(patch_feats)
        sal_map = upsample_saliency(sal_patch, out_h=h, out_w=w)

        thr = float(np.quantile(sal_map, args.mask_quantile))
        mask = sal_map >= thr
        fg_pixels = int(mask.sum())
        confidence = float(sal_map.max())

        frame_area = h * w
        area_ratio = float(fg_pixels / max(1, frame_area))
        elongation = float(mask_elongation(mask)) if fg_pixels >= 3 else 0.0

        bbox = None
        detected = False
        if (
            fg_pixels >= args.min_mask_pixels
            and area_ratio <= args.max_area_ratio
            and elongation >= args.min_elongation
        ):
            bbox = mask_to_bbox(mask)
            detected = True
            detected_frames += 1

        mask_img = (mask.astype(np.uint8) * 255)
        Image.fromarray(mask_img, mode="L").save(masks_dir / f"frame_{idx:05d}.png")
        overlay = render_overlay(frame, mask, bbox)
        Image.fromarray(overlay).save(overlays_dir / f"frame_{idx:05d}.png")

        rows.append(
            {
                "sample_idx": i,
                "frame_idx": idx,
                "detected_candidate": int(detected),
                "foreground_pixels": fg_pixels,
                "area_ratio": area_ratio,
                "elongation": elongation,
                "confidence": confidence,
                "bbox_xyxy": list(bbox) if bbox is not None else None,
                "mask_path": str(masks_dir / f"frame_{idx:05d}.png"),
                "overlay_path": str(overlays_dir / f"frame_{idx:05d}.png"),
            }
        )
        print(
            f"[{i + 1}/{len(indices)}] frame={idx} detected={detected} "
            f"fg_pixels={fg_pixels} area={area_ratio:.3f} elong={elongation:.2f} conf={confidence:.3f}"
        )

    summary = {
        "model_id": args.model_id,
        "video_path": str(video_path),
        "frames_total": total_frames,
        "frames_sampled": len(indices),
        "candidate_detected_frames": detected_frames,
        "candidate_detection_rate": float(detected_frames / max(1, len(indices))),
        "fps": fps,
        "mask_quantile": args.mask_quantile,
        "min_mask_pixels": args.min_mask_pixels,
        "max_area_ratio": args.max_area_ratio,
        "min_elongation": args.min_elongation,
        "note": (
            "This is an unsupervised DINOv3 feature-saliency heuristic, not supervised needle "
            "segmentation. Use as a probe/baseline only."
        ),
    }

    summary_path = run_dir / "summary.json"
    results_path = run_dir / "frame_results.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)

    print("=" * 72)
    print(f"Summary          : {summary_path}")
    print(f"Frame results    : {results_path}")
    print(f"Mask overlays    : {overlays_dir}")
    print(f"Binary masks     : {masks_dir}")
    print("=" * 72)


if __name__ == "__main__":
    main()
