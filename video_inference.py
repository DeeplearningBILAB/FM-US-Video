#!/usr/bin/env python3
"""
US ultrasound needle tracking.
"""

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np
import torch
from PIL import Image as PILImage

from infer_sam import SAM3LoRAInference
from sam3.train.data.collator import collate_fn_api
from sam3.model.utils.misc import copy_data_to_device
from torchvision.ops import nms


class EMATemporalSmoother:
    def __init__(self, alpha: float = 0.3):
        self.alpha = alpha
        self.prev_box: Optional[np.ndarray] = None

    def update(self, box_xyxy: np.ndarray) -> np.ndarray:
        if self.prev_box is None:
            self.prev_box = box_xyxy.astype(np.float32)
        else:
            self.prev_box = self.alpha * box_xyxy + (1.0 - self.alpha) * self.prev_box
        return self.prev_box.copy()


class NeedleVideoTracker:
    def __init__(
        self,
        config_path: str,
        weights_path: str,
        prompt: str = "needle",
        threshold: float = 0.3,
        nms_iou: float = 0.5,
        resolution: int = 1008,
        ema_alpha: float = 0.3,
        device: str = "cuda",
    ):
        self.prompt = prompt
        self.inferencer = SAM3LoRAInference(
            config_path=config_path,
            weights_path=weights_path,
            resolution=resolution,
            detection_threshold=threshold,
            nms_iou_threshold=nms_iou,
            device=device,
        )
        self.smoother = EMATemporalSmoother(alpha=ema_alpha)

    def _label_position(self, mask: Optional[np.ndarray], box: Optional[np.ndarray]) -> tuple[int, int]:
        if mask is not None and mask.any():
            ys, xs = np.where(mask.astype(bool))
            return int(np.median(xs)), max(18, int(np.median(ys)) - 8)
        if box is not None:
            x1, y1, _, _ = box.astype(int).tolist()
            return x1, max(18, y1 - 8)
        return 12, 24

    def _draw_result(
        self,
        frame: np.ndarray,
        box: Optional[np.ndarray],
        score: float,
        mask: Optional[np.ndarray],
        object_id: int = 1,
        frame_idx: Optional[int] = None,
        show_boxes: bool = True,
        show_masks: bool = True,
        show_label: bool = True,
        label_font_scale: float = 0.55,
    ) -> np.ndarray:
        out = frame.copy()
        if show_masks and mask is not None:
            mask_bool = mask.astype(bool)
            overlay = np.zeros_like(out)
            overlay[mask_bool] = (0, 0, 180)
            out = cv2.addWeighted(out, 1.0, overlay, 0.55, 0)
        if show_boxes and box is not None:
            x1, y1, x2, y2 = box.astype(int).tolist()
            cv2.rectangle(out, (x1, y1), (x2, y2), (0, 255, 255), 2)
        if show_label and (box is not None or mask is not None):
            label_x, label_y = self._label_position(mask, box)
            min_label_y = int(20 * label_font_scale / 0.55)
            label_y = max(min_label_y, label_y)
            label_thickness = max(2, int(round(2 * label_font_scale / 0.55)))
            cv2.putText(
                out,
                f"{self.prompt} id={object_id} frame={frame_idx} conf={score:.2f}"
                if frame_idx is not None
                else f"{self.prompt} id={object_id} conf={score:.2f}",
                (label_x, label_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                label_font_scale,
                (0, 255, 255),
                label_thickness,
                cv2.LINE_AA,
            )
        return out

    def collect_predictions(
        self,
        video_path: str,
        max_frames: int = -1,
    ) -> List[Dict]:
        """
        Per-frame LoRA inference (same logic as process_video) without writing output.

        Returns one dict per frame:
          frame_id, score, box_xyxy, mask, num_detections
        """
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open input video: {video_path}")

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        rows: List[Dict] = []
        frame_idx = 0

        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if max_frames > 0 and frame_idx >= max_frames:
                break

            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil = PILImage.fromarray(frame_rgb)
            datapoint = self.inferencer.create_datapoint(pil, [self.prompt])
            datapoint = self.inferencer.transform(datapoint)
            batch = collate_fn_api([datapoint], dict_key="input")["input"]
            batch = copy_data_to_device(batch, self.inferencer.device, non_blocking=True)
            with torch.no_grad():
                outputs = self.inferencer.model(batch)

            last_output = outputs[-1]
            pred_logits = last_output["pred_logits"][0]
            pred_boxes = last_output["pred_boxes"][0]
            pred_masks = last_output.get("pred_masks", None)
            scores = torch.sigmoid(pred_logits).max(dim=-1)[0]
            keep = scores > self.inferencer.detection_threshold

            result = {"num_detections": 0, "boxes": None, "scores": None, "masks": None}
            if keep.sum().item() > 0:
                boxes_cxcywh = pred_boxes[keep]
                kept_scores = scores[keep]
                cx, cy, w, h = boxes_cxcywh.unbind(-1)
                x1 = (cx - w / 2.0) * width
                y1 = (cy - h / 2.0) * height
                x2 = (cx + w / 2.0) * width
                y2 = (cy + h / 2.0) * height
                boxes_xyxy = torch.stack([x1, y1, x2, y2], dim=-1)
                keep_nms = nms(boxes_xyxy, kept_scores, self.inferencer.nms_iou_threshold)
                boxes_xyxy = boxes_xyxy[keep_nms]
                kept_scores = kept_scores[keep_nms]
                masks_np = None
                if pred_masks is not None:
                    masks_small = (torch.sigmoid(pred_masks[0, keep][keep_nms]) > 0.5).float()
                    masks_big = torch.nn.functional.interpolate(
                        masks_small.unsqueeze(0), size=(height, width), mode="bilinear", align_corners=False
                    ).squeeze(0) > 0.5
                    masks_np = masks_big.detach().cpu().numpy()
                result = {
                    "num_detections": len(keep_nms),
                    "boxes": boxes_xyxy.detach().cpu().numpy(),
                    "scores": kept_scores.detach().cpu().numpy(),
                    "masks": masks_np,
                }

            box = None
            score = 0.0
            mask = None
            if result["num_detections"] > 0:
                best_idx = int(np.argmax(result["scores"]))
                raw_box = result["boxes"][best_idx]
                box = self.smoother.update(raw_box)
                score = float(result["scores"][best_idx])
                if result["masks"] is not None:
                    mask = result["masks"][best_idx]

            rows.append(
                {
                    "frame_id": frame_idx,
                    "score": score,
                    "box_xyxy": box,
                    "mask": mask,
                    "num_detections": int(result["num_detections"]),
                }
            )
            frame_idx += 1

        cap.release()
        return rows

    def process_video(
        self,
        video_path: str,
        output_path: str,
        tracks_path: Optional[str] = None,
        show_boxes: bool = True,
        show_masks: bool = True,
        show_label: bool = True,
        metrics_path: Optional[str] = None,
        output_fps: Optional[float] = None,
    ) -> Dict[str, float]:
        output_path = str(Path(output_path))
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open input video: {video_path}")

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        fps_out = float(output_fps) if output_fps and output_fps > 0 else float(fps)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(output_path, fourcc, fps_out, (width, height))

        frame_idx = 0
        tracks: List[Dict] = []
        video_start = time.perf_counter()
        total_model_forward_s = 0.0
        total_frame_s = 0.0
        while True:
            frame_start = time.perf_counter()
            ok, frame = cap.read()
            if not ok:
                break

            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil = PILImage.fromarray(frame_rgb)
            datapoint = self.inferencer.create_datapoint(pil, [self.prompt])
            datapoint = self.inferencer.transform(datapoint)
            batch = collate_fn_api([datapoint], dict_key="input")["input"]
            batch = copy_data_to_device(batch, self.inferencer.device, non_blocking=True)
            model_forward_start = time.perf_counter()
            with torch.no_grad():
                outputs = self.inferencer.model(batch)
            total_model_forward_s += time.perf_counter() - model_forward_start
            last_output = outputs[-1]
            pred_logits = last_output["pred_logits"][0]
            pred_boxes = last_output["pred_boxes"][0]
            pred_masks = last_output.get("pred_masks", None)
            scores = torch.sigmoid(pred_logits).max(dim=-1)[0]
            keep = scores > self.inferencer.detection_threshold

            result = {"num_detections": 0, "boxes": None, "scores": None, "masks": None}
            if keep.sum().item() > 0:
                boxes_cxcywh = pred_boxes[keep]
                kept_scores = scores[keep]
                cx, cy, w, h = boxes_cxcywh.unbind(-1)
                x1 = (cx - w / 2.0) * width
                y1 = (cy - h / 2.0) * height
                x2 = (cx + w / 2.0) * width
                y2 = (cy + h / 2.0) * height
                boxes_xyxy = torch.stack([x1, y1, x2, y2], dim=-1)
                keep_nms = nms(boxes_xyxy, kept_scores, self.inferencer.nms_iou_threshold)
                boxes_xyxy = boxes_xyxy[keep_nms]
                kept_scores = kept_scores[keep_nms]
                masks_np = None
                if pred_masks is not None:
                    masks_small = (torch.sigmoid(pred_masks[0, keep][keep_nms]) > 0.5).float()
                    masks_big = torch.nn.functional.interpolate(
                        masks_small.unsqueeze(0), size=(height, width), mode="bilinear", align_corners=False
                    ).squeeze(0) > 0.5
                    masks_np = masks_big.detach().cpu().numpy()
                result = {
                    "num_detections": len(keep_nms),
                    "boxes": boxes_xyxy.detach().cpu().numpy(),
                    "scores": kept_scores.detach().cpu().numpy(),
                    "masks": masks_np,
                }

            box = None
            score = 0.0
            mask = None
            if result["num_detections"] > 0:
                best_idx = int(np.argmax(result["scores"]))
                raw_box = result["boxes"][best_idx]
                box = self.smoother.update(raw_box)
                score = float(result["scores"][best_idx])
                if result["masks"] is not None:
                    mask = result["masks"][best_idx]

            annotated = self._draw_result(
                frame,
                box,
                score,
                mask,
                object_id=1,
                frame_idx=frame_idx,
                show_boxes=show_boxes,
                show_masks=show_masks,
                show_label=show_label,
            )
            writer.write(annotated)
            tracks.append(
                {
                    "frame_id": frame_idx,
                    "obj_id": 1 if box is not None else None,
                    "det_count": int(result["num_detections"]),
                    "score": score,
                    "bbox_xyxy": box.tolist() if box is not None else None,
                    "mask_area": int(mask.sum()) if mask is not None else 0,
                }
            )

            frame_idx += 1
            total_frame_s += time.perf_counter() - frame_start

        cap.release()
        writer.release()

        if tracks_path is None:
            tracks_path = str(Path(output_path).with_suffix(".tracks.json"))
        Path(tracks_path).parent.mkdir(parents=True, exist_ok=True)
        with open(tracks_path, "w") as f:
            json.dump(tracks, f, indent=2)

        total_runtime_s = time.perf_counter() - video_start
        if frame_idx > 0:
            avg_frame_ms = (total_frame_s / frame_idx) * 1000.0
            avg_model_forward_ms = (total_model_forward_s / frame_idx) * 1000.0
            effective_fps = frame_idx / total_runtime_s if total_runtime_s > 0 else 0.0
        else:
            avg_frame_ms = 0.0
            avg_model_forward_ms = 0.0
            effective_fps = 0.0

        metrics = {
            "input_video": str(video_path),
            "output_video": str(output_path),
            "source_fps": float(fps),
            "output_fps": float(fps_out),
            "frames_processed": int(frame_idx),
            "total_runtime_s": float(total_runtime_s),
            "effective_fps": float(effective_fps),
            "avg_frame_ms": float(avg_frame_ms),
            "avg_model_forward_ms": float(avg_model_forward_ms),
            "tracks_path": str(tracks_path),
        }

        if metrics_path is None:
            metrics_path = str(Path(output_path).with_suffix(".metrics.json"))
        Path(metrics_path).parent.mkdir(parents=True, exist_ok=True)
        with open(metrics_path, "w") as f:
            json.dump(metrics, f, indent=2)
        metrics["metrics_path"] = str(metrics_path)
        return metrics


def main():
    parser = argparse.ArgumentParser(description="Video inference for ultrasound needle tracking.")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--weights", type=str, required=True)
    parser.add_argument("--video", type=str, required=True)
    parser.add_argument("--output", type=str, required=True)
    parser.add_argument("--prompt", type=str, default="needle")
    parser.add_argument("--threshold", type=float, default=0.3)
    parser.add_argument("--nms-iou", type=float, default=0.5)
    parser.add_argument("--resolution", type=int, default=1008)
    parser.add_argument("--ema-alpha", type=float, default=0.3)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--no-boxes", action="store_true", help="Hide bounding boxes in output video.")
    parser.add_argument("--no-masks", action="store_true", help="Hide segmentation masks in output video.")
    parser.add_argument("--no-label", action="store_true", help="Hide text label in output video.")
    parser.add_argument(
        "--metrics-json",
        type=str,
        default=None,
        help="Optional metrics JSON output path (default: <output>.metrics.json).",
    )
    parser.add_argument(
        "--output-fps",
        type=float,
        default=None,
        help="Output annotated video FPS (default: source FPS).",
    )
    args = parser.parse_args()

    tracker = NeedleVideoTracker(
        config_path=args.config,
        weights_path=args.weights,
        prompt=args.prompt,
        threshold=args.threshold,
        nms_iou=args.nms_iou,
        resolution=args.resolution,
        ema_alpha=args.ema_alpha,
        device=args.device,
    )
    result = tracker.process_video(
        args.video,
        args.output,
        show_boxes=not args.no_boxes,
        show_masks=not args.no_masks,
        show_label=not args.no_label,
        metrics_path=args.metrics_json,
        output_fps=args.output_fps,
    )
    print(f"Processed {result['frames_processed']} frames")
    print(f"Tracks saved: {result['tracks_path']}")
    print(f"Runtime: {result['total_runtime_s']:.2f}s")
    print(f"Effective FPS: {result['effective_fps']:.2f}")
    print(f"Avg frame latency: {result['avg_frame_ms']:.2f} ms/frame")
    print(f"Avg model forward: {result['avg_model_forward_ms']:.2f} ms/frame")
    print(f"Metrics saved: {result['metrics_path']}")


if __name__ == "__main__":
    main()
