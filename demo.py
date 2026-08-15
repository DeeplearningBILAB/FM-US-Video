#!/usr/bin/env python3
"""
Needle Detection and Segmentation demo for ultrasound needle video.

  python demo.py --backend frame --video USPASAM3/data/video_912.mp4 --prompt needle --threshold 0.1
  python demo.py --video USPASAM3/data/video_912.mp4 --prompt needle --threshold 0.1 --show-video
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent
USPASAM3 = REPO_ROOT / "USPASAM3"
if str(USPASAM3) not in sys.path:
    sys.path.insert(0, str(USPASAM3))

# Meta MV UI: one fuchsia color for box + mask (not SAM3 per-image palette).
FUCHSIA_RGB = (255, 0, 255)
FUCHSIA_BGR = (255, 0, 255)
SIDE_BY_SIDE_LABEL_FONT_SCALE = 1.1
# Caption strip under the split-screen video (not burned onto the ultrasound).
SIDE_BY_SIDE_LEFT_CAPTION = "Input Video"
SIDE_BY_SIDE_RIGHT_CAPTION = "Segmented Output"
CAPTION_BAR_RGB = (28, 28, 28)
CAPTION_TEXT_RGB = (255, 255, 255)
DIVIDER_RGB = (180, 180, 180)

DEFAULT_WEIGHTS = USPASAM3 / "outputs" / "needle_ultrasound_5sets_train80_val20" / "best_lora_weights.pt"
DEFAULT_CONFIG = USPASAM3 / "configs" / "needle_ultrasound_config.yaml"
DEFAULT_OUTPUT = REPO_ROOT / "demo_verifier_output"

MV_LABELS = {
    "A": "Accept",
    "B": "Reject",
    "C": "No detection",
}

AI_MV_PROMPT = """You are an expert annotator of ultrasound imaging to detect and segment needles.
From an ultrasound video or image dataset, you must evaluate them to find needle region and label them.

Rules:
`Accept`: label matches and mask covers the needle with reasonable boundaries and cropped them.
`Reject`: wrong region, poor boundaries, or misses important needle parts.
`No detection`: no needle in the video frame or image but a mask was predicted, OR needle is visible but no useful mask.

When any needle region of interest is detected in the frame from given user input data, highlight a bounding box and label the needle instance based on the above rule set.

Rate the fuchsia mask for the label "{prompt}":"""


def get_mv_prompt(prompt: str, strict: bool = False) -> str:
    """MV verifier text prompt (strict recommended for paper eval)."""
    template = AI_MV_PROMPT_STRICT if strict else AI_MV_PROMPT
    return template.format(prompt=prompt)


# Stricter rubric for paper eval (use --strict-prompt or MV_USE_STRICT_PROMPT=1).
AI_MV_PROMPT_STRICT = """You are a strict quality-control reviewer for ultrasound needle segmentation.
Phrase to verify: "{prompt}".

You see TWO panels: LEFT = region of interest (fuchsia box); RIGHT = segmentation mask (fuchsia overlay on zoom).
Your job is to REJECT masks that would fail clinical or expert review, not to approve by default.

Choose exactly ONE letter:

(A) Accept — The fuchsia mask clearly covers the needle shaft and/or tip; boundaries are mostly correct.
    Minor boundary error is OK only if the needle is still clearly and fully represented.

(B) Reject — ANY of: mask on wrong structure (tissue, catheter shadow, rib, artifact); mask misses a visible
    needle; mask is fragmented with large gaps along the needle; mask is clearly too small or shifted;
    boundaries are so poor that an expert would redraw the mask.

(C) No detection — No needle is visible in the ultrasound frame but a mask was drawn, OR the needle is
    visible but the mask is empty/useless.

Important:
- If uncertain between Accept and Reject, choose (B) Reject.
- High model confidence does NOT mean Accept; judge only the mask geometry in the image.
- Answer with a single letter: A, B, or C only."""


@dataclass
class FramePrediction:
    frame_idx: int
    score: float
    box_xyxy: Optional[np.ndarray]
    mask: Optional[np.ndarray]
    num_detections: int


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Meta-style MV demo for needle video + LoRA.")
    p.add_argument("--video", type=str, required=False, help="Input MP4 path.")
    p.add_argument("--prompt", type=str, default="needle")
    p.add_argument("--output", type=str, default=str(DEFAULT_OUTPUT))
    p.add_argument("--config", type=str, default=str(DEFAULT_CONFIG))
    p.add_argument("--weights", type=str, default=None)
    p.add_argument(
        "--backend",
        type=str,
        choices=["frame", "memory"],
        default="frame",
        help="frame=video_inference NeedleVideoTracker (default) | memory=video_inference_memory (experimental)",
    )
    p.add_argument("--threshold", type=float, default=0.1)
    p.add_argument("--nms-iou", type=float, default=0.5)
    p.add_argument("--resolution", type=int, default=1008)
    p.add_argument("--start-frame", type=int, default=0, help="Seed frame for memory backend.")
    p.add_argument("--max-frames", type=int, default=-1)
    p.add_argument("--sample-every", type=int, default=1, help="Export every Nth frame for MV review.")
    p.add_argument("--human-review", action="store_true", help="Interactive terminal rating of human_annotation PNGs.")
    p.add_argument(
        "--accept-all",
        action="store_true",
        help="Mark every exported sample Accept (no per-frame review). Implies saving human_mv_ratings.csv.",
    )
    p.add_argument("--reject-all", action="store_true", help="Mark every exported sample Reject.")
    p.add_argument("--ai-verify", action="store_true", help="Run AI verifier on exported MV PNGs (Qwen 3.5 / Ollama / OpenAI).")
    p.add_argument(
        "--strict-prompt",
        action="store_true",
        help="Use strict MV rubric (reject when uncertain); recommended for paper eval.",
    )
    p.add_argument(
        "--vlm-backend",
        type=str,
        default="hf",
        choices=["auto", "hf", "local", "qwen", "dashscope", "ollama", "openai"],
        help="Vision-LM for --ai-verify (default hf: local Qwen3-VL-2B-Instruct).",
    )
    p.add_argument(
        "--vlm-model",
        type=str,
        default="Qwen/Qwen3-VL-2B-Instruct",
        help="HF repo id or cloud model name.",
    )
    p.add_argument("--ai-model", type=str, default=None, help="Deprecated alias for --vlm-model.")
    p.add_argument("--ema-alpha", type=float, default=0.3, help="Box smoothing (frame backend only).")
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--show-video", action="store_true", help="Live side-by-side preview while inferring.")
    return p.parse_args()


def resolve_weights(path: Optional[str]) -> Path:
    if path:
        p = Path(path)
        if not p.is_absolute():
            p = REPO_ROOT / p
        if not p.exists():
            raise FileNotFoundError(f"Weights not found: {p}")
        return p
    if DEFAULT_WEIGHTS.exists():
        return DEFAULT_WEIGHTS
    hits = sorted(USPASAM3.glob("outputs/**/best_lora_weights.pt"), key=lambda x: x.stat().st_mtime, reverse=True)
    if not hits:
        raise FileNotFoundError("Pass --weights (no best_lora_weights.pt found).")
    return hits[0]


def load_video_frames(video_path: Path, max_frames: int) -> Tuple[List[np.ndarray], float]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    frames: List[np.ndarray] = []
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        if max_frames > 0 and len(frames) >= max_frames:
            break
    cap.release()
    if not frames:
        raise RuntimeError("Video has zero frames.")
    return frames, fps


def run_frame_backend(
    video_path: Path,
    config: Path,
    weights: Path,
    prompt: str,
    threshold: float,
    nms_iou: float,
    resolution: int,
    ema_alpha: float,
    device: str,
    max_frames: int,
) -> Tuple[List[FramePrediction], object]:
    """Same path as needle_agent_app / video_inference.py NeedleVideoTracker."""
    from video_inference import NeedleVideoTracker

    tracker = NeedleVideoTracker(
        config_path=str(config),
        weights_path=str(weights),
        prompt=prompt,
        threshold=threshold,
        nms_iou=nms_iou,
        resolution=resolution,
        ema_alpha=ema_alpha,
        device=device,
    )
    rows = tracker.collect_predictions(str(video_path), max_frames=max_frames)
    preds = [
        FramePrediction(
            frame_idx=int(r["frame_id"]),
            score=float(r["score"]),
            box_xyxy=r["box_xyxy"],
            mask=r["mask"],
            num_detections=int(r["num_detections"]),
        )
        for r in rows
    ]
    return preds, tracker


def run_memory_backend(
    video_path: Path,
    config: Path,
    weights: Path,
    prompt: str,
    start_frame: int,
    max_frames: int,
) -> List[FramePrediction]:
    from video_inference_memory import MemoryNeedleVideoTracker

    # Memory predictor may assume USPASAM3-relative assets; run from that directory.
    prev_cwd = os.getcwd()
    os.chdir(USPASAM3)
    try:
        frames, _ = load_video_frames(video_path, max_frames)
        n_frames = len(frames)
        tracker = MemoryNeedleVideoTracker(
            config_path=str(config),
            weights_path=str(weights),
            prompt=prompt,
            start_frame=start_frame,
        )
        h, w = frames[0].shape[:2]

        session = tracker.predictor.handle_request(
            request={"type": "start_session", "resource_path": str(video_path.resolve())}
        )
        session_id = session["session_id"]

        try:
            tracker.predictor.handle_request(
                request={
                    "type": "add_prompt",
                    "session_id": session_id,
                    "frame_index": start_frame,
                    "text": prompt,
                }
            )
            outputs_per_frame: Dict[int, dict] = {}
            for resp in tracker.predictor.handle_stream_request(
                request={
                    "type": "propagate_in_video",
                    "session_id": session_id,
                    "propagation_direction": "forward",
                    "start_frame_index": start_frame,
                }
            ):
                outputs_per_frame[int(resp["frame_index"])] = resp["outputs"]

            preds: List[FramePrediction] = []
            for idx in range(n_frames):
                out = outputs_per_frame.get(
                    idx,
                    {
                        "out_obj_ids": np.array([]),
                        "out_probs": np.array([]),
                        "out_boxes_xywh": np.array([]),
                        "out_binary_masks": np.array([]),
                    },
                )
                obj_ids = out.get("out_obj_ids", [])
                if len(obj_ids) == 0:
                    preds.append(FramePrediction(idx, 0.0, None, None, 0))
                    continue

                best_i = 0
                if len(obj_ids) > 1:
                    probs = out.get("out_probs", np.array([]))
                    best_i = int(np.argmax(probs))

                score = float(out["out_probs"][best_i]) if len(out.get("out_probs", [])) > best_i else 0.0
                box_xywh = np.asarray(out["out_boxes_xywh"][best_i])
                x, y, bw, bh = box_xywh.astype(np.float32).tolist()
                box = np.array([x * w, y * h, (x + bw) * w, (y + bh) * h], dtype=np.float32)

                mask = out["out_binary_masks"][best_i]
                if mask.shape[:2] != (h, w):
                    mask = cv2.resize(mask.astype(np.float32), (w, h), interpolation=cv2.INTER_NEAREST) > 0.5
                mask = mask.astype(bool)

                preds.append(FramePrediction(idx, score, box, mask, len(obj_ids)))
        finally:
            try:
                tracker.predictor.handle_request({"type": "close_session", "session_id": session_id})
            except Exception:
                pass
            tracker.predictor.shutdown()

        return preds
    finally:
        os.chdir(prev_cwd)


def _pad_bbox(
    x1: int, y1: int, x2: int, y2: int, height: int, width: int, pad_ratio: float = 0.25, min_pad: int = 16
) -> Tuple[int, int, int, int]:
    bw = max(1, x2 - x1)
    bh = max(1, y2 - y1)
    px = max(min_pad, int(bw * pad_ratio))
    py = max(min_pad, int(bh * pad_ratio))
    return (
        max(0, x1 - px),
        max(0, y1 - py),
        min(width - 1, x2 + px),
        min(height - 1, y2 + py),
    )


def _resize_to_height(img_bgr: np.ndarray, target_h: int) -> np.ndarray:
    h, w = img_bgr.shape[:2]
    if h == target_h:
        return img_bgr
    scale = target_h / float(h)
    new_w = max(1, int(w * scale))
    return cv2.resize(img_bgr, (new_w, target_h), interpolation=cv2.INTER_AREA)


def overlay_segmentation(frame_rgb: np.ndarray, pred: FramePrediction, prompt: str = "needle") -> np.ndarray:
    """Same look as NeedleVideoTracker._draw_result: red mask + needle/frame/conf text."""
    out = frame_rgb.copy()
    if pred.mask is not None and pred.mask.any():
        overlay = np.zeros_like(out)
        overlay[pred.mask.astype(bool)] = (180, 0, 0)  # RGB match of BGR (0, 0, 180)
        out = cv2.addWeighted(out, 1.0, overlay, 0.55, 0)
        ys, xs = np.where(pred.mask.astype(bool))
        label_x, label_y = int(np.median(xs)), max(18, int(np.median(ys)) - 8)
    elif pred.box_xyxy is not None:
        x1, y1, _, _ = pred.box_xyxy.astype(int).tolist()
        label_x, label_y = x1, max(18, y1 - 8)
    else:
        return out

    min_label_y = int(20 * SIDE_BY_SIDE_LABEL_FONT_SCALE / 0.55)
    label_y = max(min_label_y, label_y)
    cv2.putText(
        out,
        f"{prompt} id=1 frame={pred.frame_idx} conf={pred.score:.2f}",
        (label_x, label_y),
        cv2.FONT_HERSHEY_SIMPLEX,
        SIDE_BY_SIDE_LABEL_FONT_SCALE,
        (255, 255, 0),
        max(2, int(round(2 * SIDE_BY_SIDE_LABEL_FONT_SCALE / 0.55))),
        cv2.LINE_AA,
    )
    return out


def _draw_centered_caption(bar: np.ndarray, text: str, font_scale: float, thickness: int) -> None:
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
    h, w = bar.shape[:2]
    x = max(8, (w - tw) // 2)
    y = (h + th) // 2
    cv2.putText(bar, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, font_scale, CAPTION_TEXT_RGB, thickness, cv2.LINE_AA)


def compose_labeled_side_by_side(
    left_rgb: np.ndarray,
    right_rgb: np.ndarray,
    left_caption: str = SIDE_BY_SIDE_LEFT_CAPTION,
    right_caption: str = SIDE_BY_SIDE_RIGHT_CAPTION,
) -> np.ndarray:
    """
    Split-screen RGB frame: input | segmented output, with a caption bar under each panel.
    """
    if left_rgb.shape != right_rgb.shape:
        right_rgb = cv2.resize(right_rgb, (left_rgb.shape[1], left_rgb.shape[0]), interpolation=cv2.INTER_AREA)

    h, w = left_rgb.shape[:2]
    divider_w = 4  # even width so mp4v accepts the frame size
    caption_h = max(52, int(round(h * 0.11)))
    if (h + caption_h) % 2:
        caption_h += 1

    font_scale = max(0.7, min(1.6, caption_h / 48.0))
    thickness = max(2, int(round(2 * font_scale)))

    left_bar = np.full((caption_h, w, 3), CAPTION_BAR_RGB, dtype=np.uint8)
    right_bar = np.full((caption_h, w, 3), CAPTION_BAR_RGB, dtype=np.uint8)
    _draw_centered_caption(left_bar, left_caption, font_scale, thickness)
    _draw_centered_caption(right_bar, right_caption, font_scale, thickness)

    left_panel = np.concatenate([left_rgb, left_bar], axis=0)
    right_panel = np.concatenate([right_rgb, right_bar], axis=0)
    divider = np.full((left_panel.shape[0], divider_w, 3), DIVIDER_RGB, dtype=np.uint8)
    return np.concatenate([left_panel, divider, right_panel], axis=1)


def export_ai_verifier_panel(frame_rgb: np.ndarray, prompt: str, pred: FramePrediction, out_path: Path) -> bool:
    """
    Meta AI-verifier input: left = fuchsia box on crop, right = same fuchsia on mask zoom-in.
    Uses fixed fuchsia (not SAM3 dynamic palette) so box and mask colors always match.
    """
    del prompt  # label is carried in manifest / AI prompt text, not burned into pixels
    if pred.mask is None or not pred.mask.any():
        return False

    mask_bool = pred.mask.astype(bool)
    h, w = frame_rgb.shape[:2]
    ys, xs = np.where(mask_bool)
    bx1, by1, bx2, by2 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())

    cx1, cy1, cx2, cy2 = _pad_bbox(bx1, by1, bx2, by2, h, w, pad_ratio=0.25, min_pad=20)
    zx1, zy1, zx2, zy2 = _pad_bbox(bx1, by1, bx2, by2, h, w, pad_ratio=0.45, min_pad=28)

    left_rgb = frame_rgb[cy1 : cy2 + 1, cx1 : cx2 + 1].copy()
    left_bgr = cv2.cvtColor(left_rgb, cv2.COLOR_RGB2BGR)
    cv2.rectangle(
        left_bgr,
        (bx1 - cx1, by1 - cy1),
        (bx2 - cx1, by2 - cy1),
        FUCHSIA_BGR,
        2,
        cv2.LINE_AA,
    )

    right_rgb = frame_rgb[zy1 : zy2 + 1, zx1 : zx2 + 1].copy()
    mask_crop = mask_bool[zy1 : zy2 + 1, zx1 : zx2 + 1]
    overlay = np.zeros_like(right_rgb)
    overlay[mask_crop] = FUCHSIA_RGB
    right_rgb = cv2.addWeighted(right_rgb, 1.0, overlay, 0.45, 0)
    mask_u8 = mask_crop.astype(np.uint8) * 255
    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    right_bgr = cv2.cvtColor(right_rgb, cv2.COLOR_RGB2BGR)
    cv2.drawContours(right_bgr, contours, -1, FUCHSIA_BGR, 2, cv2.LINE_AA)

    panel_h = max(left_bgr.shape[0], right_bgr.shape[0])
    panel = np.concatenate(
        [_resize_to_height(left_bgr, panel_h), _resize_to_height(right_bgr, panel_h)],
        axis=1,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), panel)
    return True


def export_human_annotation_panel(
    frame_rgb: np.ndarray, prompt: str, pred: FramePrediction, out_path: Path
) -> bool:
    """Human rater view: full frame + fuchsia mask only (no on-image rating text)."""
    del prompt
    if pred.mask is None or not pred.mask.any():
        return False
    out = frame_rgb.copy()
    mask_bool = pred.mask.astype(bool)
    overlay = np.zeros_like(out)
    overlay[mask_bool] = FUCHSIA_RGB
    out = cv2.addWeighted(out, 1.0, overlay, 0.45, 0)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), cv2.cvtColor(out, cv2.COLOR_RGB2BGR))
    return True


def export_mv_panel(frame_rgb: np.ndarray, prompt: str, pred: FramePrediction, out_path: Path) -> bool:
    """Deprecated alias — use export_ai_verifier_panel."""
    return export_ai_verifier_panel(frame_rgb, prompt, pred, out_path)


def draw_debug_overlay(frame_rgb: np.ndarray, pred: FramePrediction, prompt: str) -> np.ndarray:
    out = frame_rgb.copy()
    if pred.mask is not None and pred.mask.any():
        overlay = np.zeros_like(out)
        overlay[pred.mask] = (0, 255, 255)
        out = cv2.addWeighted(out, 1.0, overlay, 0.5, 0)
        contours, _ = cv2.findContours(pred.mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, contours, -1, (0, 255, 0), 2)
    # if pred.box_xyxy is not None:
    #     x1, y1, x2, y2 = pred.box_xyxy.astype(int).tolist()
    #     cv2.rectangle(out, (x1, y1), (x2, y2), (255, 0, 255), 2)
    status = "DETECTED" if pred.mask is not None and pred.mask.any() else "EMPTY"
    cv2.putText(
        out,
        f"{status} | {prompt} conf={pred.score:.3f} dets={pred.num_detections}",
        (8, 48),
        cv2.FONT_HERSHEY_SIMPLEX,
        SIDE_BY_SIDE_LABEL_FONT_SCALE,
        (255, 255, 0),
        max(2, int(round(2 * SIDE_BY_SIDE_LABEL_FONT_SCALE / 0.55))),
        cv2.LINE_AA,
    )
    return out


def apply_bulk_ratings(manifest_rows: List[dict], label: str) -> Dict[str, str]:
    return {row["sample_id"]: label for row in manifest_rows}


def human_review_mv(
    human_paths: List[Path], manifest_rows: List[dict], ratings_path: Path
) -> None:
    if not human_paths:
        print("No human annotation panels to review.")
        return

    ratings: Dict[str, str] = {}
    if ratings_path.exists():
        with open(ratings_path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                ratings[row["sample_id"]] = row["human_rating"]

    title = "Human MV review (view only — type rating in terminal below)"
    cv2.namedWindow(title, cv2.WINDOW_NORMAL)

    print("\n" + "=" * 60)
    print("HUMAN REVIEW: image popup for viewing; type rating in THIS terminal.")
    print("  a = Accept one   b = Reject one   c = No detection   s = Skip")
    print("  all = Accept ALL remaining   rejall = Reject ALL remaining   q = Quit & save")
    print("=" * 60)

    pending = []
    for png in human_paths:
        row = next(r for r in manifest_rows if r["human_annotation_png"] == str(png))
        if row["sample_id"] not in ratings:
            pending.append(png)

    idx = 0
    while idx < len(pending):
        png = pending[idx]
        row = next(r for r in manifest_rows if r["human_annotation_png"] == str(png))
        sid = row["sample_id"]

        bgr = cv2.imread(str(png))
        if bgr is not None:
            cv2.imshow(title, bgr)
            cv2.waitKey(1)

        print(f"\n[{idx + 1}/{len(pending)}] {sid} frame={row['frame_idx']} conf={row['score']}")

        choice = input("Rating (a/b/c/s/all/rejall/q)> ").strip().lower()
        if choice in ("all", "accept-all", "accept all"):
            for p in pending[idx:]:
                r = next(x for x in manifest_rows if x["human_annotation_png"] == str(p))
                ratings[r["sample_id"]] = "Accept"
            print(f"Accepted all {len(pending) - idx} remaining samples.")
            break
        if choice in ("rejall", "reject-all", "reject all"):
            for p in pending[idx:]:
                r = next(x for x in manifest_rows if x["human_annotation_png"] == str(p))
                ratings[r["sample_id"]] = "Reject"
            print(f"Rejected all {len(pending) - idx} remaining samples.")
            break
        if choice in ("a", "accept"):
            ratings[sid] = "Accept"
        elif choice in ("b", "reject"):
            ratings[sid] = "Reject"
        elif choice in ("c", "no", "no detection", "none"):
            ratings[sid] = "No detection"
        elif choice in ("s", "skip", ""):
            pass
        elif choice in ("q", "quit"):
            cv2.destroyAllWindows()
            _write_ratings(manifest_rows, ratings, ratings_path, kind="human")
            print(f"Human ratings saved: {ratings_path}")
            return
        else:
            print("  Invalid. Use: a b c s | all | rejall | q")
            continue
        idx += 1

    cv2.destroyAllWindows()
    _write_ratings(manifest_rows, ratings, ratings_path, kind="human")
    print(f"Human ratings saved: {ratings_path}")


def _write_ratings(manifest_rows: List[dict], ratings: Dict[str, str], path: Path, kind: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    field = f"{kind}_rating"
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "sample_id",
                "frame_idx",
                "score",
                "ai_verifier_png",
                "human_annotation_png",
                field,
            ],
        )
        writer.writeheader()
        for row in manifest_rows:
            writer.writerow(
                {
                    "sample_id": row["sample_id"],
                    "frame_idx": row["frame_idx"],
                    "score": row["score"],
                    "ai_verifier_png": row.get("ai_verifier_png", ""),
                    "human_annotation_png": row.get("human_annotation_png", ""),
                    field: ratings.get(row["sample_id"], ""),
                }
            )


def ai_verify_mv(
    ai_paths: List[Path],
    manifest_rows: List[dict],
    prompt: str,
    model: Optional[str],
    out_path: Path,
    vlm_backend: str = "auto",
    strict_prompt: bool = False,
) -> None:
    from mv_vlm_client import MV_LABELS as VLM_LABELS, preload_hf_model, rate_mv_panel, resolve_backend

    ratings: Dict[str, str] = {}
    env_strict = os.environ.get("MV_USE_STRICT_PROMPT", "").strip() in ("1", "true", "yes")
    text_prompt = get_mv_prompt(prompt, strict=strict_prompt or env_strict)

    if resolve_backend(vlm_backend) == "hf":
        preload_hf_model(model)

    for png in ai_paths:
        row = next(r for r in manifest_rows if r["ai_verifier_png"] == str(png))
        sid = row["sample_id"]
        try:
            letter = rate_mv_panel(png, text_prompt, backend=vlm_backend, model=model)
        except Exception as exc:
            print(f"AI verify failed on {sid}: {exc}")
            letter = "?"
        ratings[sid] = VLM_LABELS.get(letter, letter)
        print(f"AI {sid}: {letter} -> {ratings[sid]}")

    _write_ratings(manifest_rows, ratings, out_path, kind="ai")
    print(f"AI ratings saved: {out_path}")


def main() -> None:
    args = parse_args()
    video = args.video or input("MP4 path: ").strip()
    video_path = Path(video)
    if not video_path.is_absolute():
        video_path = (REPO_ROOT / video_path).resolve()
    if not video_path.exists():
        raise FileNotFoundError(video_path)

    output_dir = Path(args.output)
    if not output_dir.is_absolute():
        output_dir = REPO_ROOT / output_dir
    ai_dir = output_dir / "ai_verifier"
    human_dir = output_dir / "human_annotation"
    debug_dir = output_dir / "debug_overlays"
    compare_dir = output_dir / "side_by_side"
    for d in (ai_dir, human_dir, debug_dir, compare_dir):
        d.mkdir(parents=True, exist_ok=True)

    config = Path(args.config)
    if not config.is_absolute():
        config = REPO_ROOT / config
    weights = resolve_weights(args.weights)

    print(f"Backend : {args.backend} ({'video_inference_memory' if args.backend == 'memory' else 'video_inference'})")
    print(f"Video   : {video_path}")
    print(f"LoRA    : {weights}")
    print(f"Output  : {output_dir}")

    tracker = None
    if args.backend == "memory":
        print(
            "WARNING: --backend memory uses SAM3 video tracker + LoRA. "
            "Your LoRA was trained on the image model; use --backend frame (default) "
            "for the same path as video_inference.py / needle_agent_app."
        )
        preds = run_memory_backend(
            video_path, config, weights, args.prompt, args.start_frame, args.max_frames
        )
    else:
        preds, tracker = run_frame_backend(
            video_path,
            config,
            weights,
            args.prompt,
            args.threshold,
            args.nms_iou,
            args.resolution,
            args.ema_alpha,
            args.device,
            args.max_frames,
        )

    frames, fps = load_video_frames(video_path, args.max_frames)
    manifest_rows: List[dict] = []
    ai_paths: List[Path] = []
    human_paths: List[Path] = []

    h, w = frames[0].shape[:2]
    sample_compare = compose_labeled_side_by_side(frames[0], frames[0])
    compare_h, compare_w = sample_compare.shape[:2]
    writer = cv2.VideoWriter(
        str(output_dir / "annotated_side_by_side.mp4"),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (compare_w, compare_h),
    )
    if not writer.isOpened():
        raise RuntimeError(
            f"Could not open VideoWriter for side-by-side MP4 "
            f"({compare_w}x{compare_h} @ {fps:.2f} fps)."
        )
    tracked_writer = None
    if tracker is not None:
        tracked_writer = cv2.VideoWriter(
            str(output_dir / "needle_tracked.mp4"),
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (w, h),
        )

    for pred in preds:
        frame = frames[pred.frame_idx]
        if tracker is not None:
            frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            debug_bgr = tracker._draw_result(
                frame_bgr,
                pred.box_xyxy,
                pred.score,
                pred.mask,
                object_id=1,
                frame_idx=pred.frame_idx,
                show_boxes=False,
                show_masks=True,
                show_label=True,
                label_font_scale=SIDE_BY_SIDE_LABEL_FONT_SCALE,
            )
            debug = cv2.cvtColor(debug_bgr, cv2.COLOR_BGR2RGB)
            if tracked_writer is not None:
                tracked_writer.write(debug_bgr)
        else:
            debug = overlay_segmentation(frame, pred, args.prompt)
        compare = compose_labeled_side_by_side(frame, debug)
        cv2.imwrite(str(debug_dir / f"{pred.frame_idx:05d}.jpg"), cv2.cvtColor(debug, cv2.COLOR_RGB2BGR))
        cv2.imwrite(str(compare_dir / f"{pred.frame_idx:05d}.jpg"), cv2.cvtColor(compare, cv2.COLOR_RGB2BGR))
        writer.write(cv2.cvtColor(compare, cv2.COLOR_RGB2BGR))

        if pred.frame_idx % max(1, args.sample_every) != 0:
            continue
        ai_png = ai_dir / f"frame_{pred.frame_idx:05d}_ai.png"
        human_png = human_dir / f"frame_{pred.frame_idx:05d}_human.png"
        if export_ai_verifier_panel(frame, args.prompt, pred, ai_png) and export_human_annotation_panel(
            frame, args.prompt, pred, human_png
        ):
            sid = f"{video_path.stem}_f{pred.frame_idx:05d}"
            manifest_rows.append(
                {
                    "sample_id": sid,
                    "frame_idx": pred.frame_idx,
                    "score": f"{pred.score:.4f}",
                    "num_detections": pred.num_detections,
                    "ai_verifier_png": str(ai_png.resolve()),
                    "human_annotation_png": str(human_png.resolve()),
                    "prompt": args.prompt,
                    "backend": args.backend,
                }
            )
            ai_paths.append(ai_png)
            human_paths.append(human_png)

        if args.show_video:
            cv2.imshow("Input Video | Segmented Output", cv2.cvtColor(compare, cv2.COLOR_RGB2BGR))
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    writer.release()
    if tracked_writer is not None:
        tracked_writer.release()
    if args.show_video:
        cv2.destroyAllWindows()

    manifest_path = output_dir / "mv_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest_rows, f, indent=2)

    detected = sum(1 for p in preds if p.mask is not None and p.mask.any())
    print(f"\nFrames: {len(preds)} | detected: {detected} | MV samples: {len(manifest_rows)}")
    print(f"MV manifest      : {manifest_path}")
    print(f"AI verifier PNGs : {ai_dir}  (two-panel zoom, for VLM)")
    print(f"Human annot PNGs : {human_dir}  (full-frame mask, for human rater)")
    print(f"Debug JPGs  : {debug_dir}")
    print(f"Side-by-side: {compare_dir}  (Input Video | Segmented Output, labeled)")
    print(f"Preview MP4 : {output_dir / 'annotated_side_by_side.mp4'}  (split-screen with captions)")
    if tracker is not None:
        print(f"Tracked MP4 : {output_dir / 'needle_tracked.mp4'}  (same style as video_inference.py)")

    human_path = output_dir / "human_mv_ratings.csv"
    if args.accept_all and args.reject_all:
        raise ValueError("Use only one of --accept-all or --reject-all.")
    if args.accept_all:
        bulk = apply_bulk_ratings(manifest_rows, "Accept")
        _write_ratings(manifest_rows, bulk, human_path, kind="human")
        print(f"Bulk Accept all {len(bulk)} samples -> {human_path}")
    elif args.reject_all:
        bulk = apply_bulk_ratings(manifest_rows, "Reject")
        _write_ratings(manifest_rows, bulk, human_path, kind="human")
        print(f"Bulk Reject all {len(bulk)} samples -> {human_path}")
    elif args.human_review:
        human_review_mv(human_paths, manifest_rows, human_path)

    if args.ai_verify:
        vlm_model = args.vlm_model or args.ai_model
        ai_verify_mv(
            ai_paths,
            manifest_rows,
            args.prompt,
            vlm_model,
            output_dir / "ai_mv_ratings.csv",
            vlm_backend=args.vlm_backend,
            strict_prompt=args.strict_prompt,
        )


if __name__ == "__main__":
    main()
