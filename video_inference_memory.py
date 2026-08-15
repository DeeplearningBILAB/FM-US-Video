#!/usr/bin/env python3
"""
Video inference with memory propagation.
"""

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np
import torch
import yaml

from lora_layers import LoRAConfig, apply_lora_to_model, load_lora_weights
from sam3.model_builder import build_sam3_video_predictor

_SCRIPT_DIR = Path(__file__).resolve().parent
_BPE_PATH = _SCRIPT_DIR / "sam3" / "assets" / "bpe_simple_vocab_16e6.txt.gz"


class MemoryNeedleVideoTracker:
    def __init__(
        self,
        config_path: str,
        weights_path: str,
        prompt: str = "needle",
        start_frame: int = 0,
        device: str = "cuda",
    ):
        with open(config_path, "r") as f:
            self.config = yaml.safe_load(f)

        self.prompt = prompt
        self.start_frame = int(start_frame)
        self.device = device

        if not Path(weights_path).exists():
            raise FileNotFoundError(f"LoRA weights not found: {weights_path}")

        # Detection thresholds — intentionally lowered for a small fine-tuned dataset.
        # score_threshold_detection: minimum score to enter NMS/tracking (0.5 is stock default).
        # new_det_thresh: minimum score to add a *new* tracked object (0.7 is stock default).
        # hotstart_delay: frames held back before output starts (15 is stock default).
        # These can be overridden via the config under inference.score_threshold / inference.new_det_thresh.
        infer_cfg = self.config.get("inference", {})
        score_thr = float(infer_cfg.get("score_threshold", 0.1))
        new_det_thr = float(infer_cfg.get("new_det_thresh", 0.2))
        hotstart = int(infer_cfg.get("hotstart_delay", 0))

        # Single-GPU predictor process on the currently selected device.
        # apply_temporal_disambiguation=False removes the hotstart heuristics
        # (hotstart_unmatch_thresh, recondition_every_nth_frame) that can suppress
        # valid detections on short videos with a small fine-tuned model.
        self.predictor = build_sam3_video_predictor(
            gpus_to_use=[torch.cuda.current_device()],
            bpe_path=str(_BPE_PATH),
            apply_temporal_disambiguation=False,
            score_threshold_detection=score_thr,
            new_det_thresh=new_det_thr,
            hotstart_delay=hotstart,
        )
        print(f"Inference thresholds: score={score_thr}, new_det={new_det_thr}, hotstart_delay={hotstart}")

        # Apply LoRA adapters to video model and load learned LoRA parameters.
        lora_cfg = self.config["lora"]
        lora_config = LoRAConfig(
            rank=lora_cfg["rank"],
            alpha=lora_cfg["alpha"],
            dropout=0.0,
            target_modules=lora_cfg["target_modules"],
            apply_to_vision_encoder=lora_cfg["apply_to_vision_encoder"],
            apply_to_text_encoder=lora_cfg["apply_to_text_encoder"],
            apply_to_geometry_encoder=lora_cfg["apply_to_geometry_encoder"],
            apply_to_detr_encoder=lora_cfg["apply_to_detr_encoder"],
            apply_to_detr_decoder=lora_cfg["apply_to_detr_decoder"],
            apply_to_mask_decoder=lora_cfg["apply_to_mask_decoder"],
        )
        self.predictor.model = apply_lora_to_model(self.predictor.model, lora_config)
        load_lora_weights(self.predictor.model, weights_path)
        # LoRA params are created on CPU; move everything back to GPU after loading.
        gpu_device = torch.device(f"cuda:{torch.cuda.current_device()}")
        self.predictor.model = self.predictor.model.to(gpu_device)
        self.predictor.model.eval()


    @staticmethod
    def _xywh_rel_to_xyxy_px(box_xywh: np.ndarray, width: int, height: int) -> np.ndarray:
        x, y, w, h = box_xywh.astype(np.float32).tolist()
        x1 = np.clip(x * width, 0, width - 1)
        y1 = np.clip(y * height, 0, height - 1)
        x2 = np.clip((x + w) * width, 0, width - 1)
        y2 = np.clip((y + h) * height, 0, height - 1)
        return np.array([x1, y1, x2, y2], dtype=np.float32)

    def _draw_outputs(self, frame: np.ndarray, outputs: Dict, frame_idx: Optional[int] = None) -> np.ndarray:
        out = frame.copy()
        h, w = frame.shape[:2]

        obj_ids = outputs.get("out_obj_ids", np.array([]))
        probs = outputs.get("out_probs", np.array([]))
        boxes = outputs.get("out_boxes_xywh", np.array([]))
        masks = outputs.get("out_binary_masks", np.array([]))

        for idx in range(len(obj_ids)):
            obj_id = int(obj_ids[idx])
            score = float(probs[idx]) if len(probs) > idx else 0.0
            box_xyxy = self._xywh_rel_to_xyxy_px(np.asarray(boxes[idx]), w, h)

            mask = masks[idx]
            if mask.shape[:2] != (h, w):
                mask = cv2.resize(mask.astype(np.float32), (w, h), interpolation=cv2.INTER_NEAREST) > 0.5
            else:
                mask = mask.astype(bool)

            color = (0, 0, 180) if idx == 0 else (0, 0, 120)
            overlay = np.zeros_like(out)
            overlay[mask] = color
            out = cv2.addWeighted(out, 1.0, overlay, 0.55, 0)

            if mask.any():
                ys, xs = np.where(mask)
                label_pos = (int(np.median(xs)), max(18, int(np.median(ys)) - 8))
            else:
                x1, y1, _, _ = box_xyxy.astype(int).tolist()
                label_pos = (x1, max(18, y1 - 8))
            cv2.putText(
                out,
                f"{self.prompt} id={obj_id} frame={frame_idx} conf={score:.2f}"
                if frame_idx is not None
                else f"{self.prompt} id={obj_id} conf={score:.2f}",
                label_pos,
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 255),
                2,
                cv2.LINE_AA,
            )

        return out

    def process_video(self, video_path: str, output_path: str, tracks_path: Optional[str] = None) -> Dict[str, float]:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open input video: {video_path}")

        frames_bgr: List[np.ndarray] = []
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frames_bgr.append(frame)
        cap.release()
        if len(frames_bgr) == 0:
            raise RuntimeError("Video has zero readable frames.")

        h, w = frames_bgr[0].shape[:2]
        writer = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

        session_resp = self.predictor.handle_request(
            request={"type": "start_session", "resource_path": video_path}
        )
        session_id = session_resp["session_id"]

        try:
            prompt_resp = self.predictor.handle_request(
                request={
                    "type": "add_prompt",
                    "session_id": session_id,
                    "frame_index": self.start_frame,
                    "text": self.prompt,
                }
            )
            # Log what the detector found on the seed frame so we can diagnose empty results.
            _prompt_out = prompt_resp.get("outputs", {})
            _ids = _prompt_out.get("out_obj_ids", [])
            _probs = _prompt_out.get("out_probs", [])
            print(f"[add_prompt] frame={self.start_frame}: detected {len(_ids)} object(s), scores={list(_probs)}")

            outputs_per_frame: Dict[int, Dict] = {}
            for response in self.predictor.handle_stream_request(
                request={
                    "type": "propagate_in_video",
                    "session_id": session_id,
                    "propagation_direction": "forward",
                    "start_frame_index": self.start_frame,
                }
            ):
                frame_idx = int(response["frame_index"])
                outputs_per_frame[frame_idx] = response["outputs"]

            tracks = []
            for frame_idx in range(len(frames_bgr)):
                frame = frames_bgr[frame_idx]
                outputs = outputs_per_frame.get(
                    frame_idx,
                    {"out_obj_ids": np.array([]), "out_probs": np.array([]), "out_boxes_xywh": np.array([]), "out_binary_masks": np.array([])},
                )
                annotated = self._draw_outputs(frame, outputs, frame_idx=frame_idx)
                writer.write(annotated)

                obj_ids = outputs.get("out_obj_ids", np.array([]))
                probs = outputs.get("out_probs", np.array([]))
                boxes = outputs.get("out_boxes_xywh", np.array([]))
                masks = outputs.get("out_binary_masks", np.array([]))
                objects = []
                for i in range(len(obj_ids)):
                    box_xyxy = self._xywh_rel_to_xyxy_px(np.asarray(boxes[i]), w, h)
                    mask = masks[i]
                    if mask.shape[:2] != (h, w):
                        mask = cv2.resize(mask.astype(np.float32), (w, h), interpolation=cv2.INTER_NEAREST) > 0.5
                    objects.append(
                        {
                            "obj_id": int(obj_ids[i]),
                            "score": float(probs[i]) if len(probs) > i else 0.0,
                            "bbox_xyxy": box_xyxy.tolist(),
                            "mask_area": int(mask.sum()),
                        }
                    )
                tracks.append({"frame_id": frame_idx, "objects": objects})

            if tracks_path is None:
                tracks_path = str(Path(output_path).with_suffix(".tracks.json"))
            with open(tracks_path, "w") as f:
                json.dump(tracks, f, indent=2)

            return {"frames": len(frames_bgr), "tracks_path": tracks_path}
        finally:
            try:
                self.predictor.handle_request(request={"type": "close_session", "session_id": session_id})
            except Exception:
                pass
            self.predictor.shutdown()
            writer.release()


def main():
    parser = argparse.ArgumentParser(description="Memory-based SAM3 video inference with LoRA.")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--weights", type=str, required=True)
    parser.add_argument("--video", type=str, required=True)
    parser.add_argument("--output", type=str, required=True)
    parser.add_argument("--prompt", type=str, default="needle")
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    tracker = MemoryNeedleVideoTracker(
        config_path=args.config,
        weights_path=args.weights,
        prompt=args.prompt,
        start_frame=args.start_frame,
        device=args.device,
    )
    result = tracker.process_video(args.video, args.output)
    print(f"Processed {result['frames']} frames")
    print(f"Tracks saved: {result['tracks_path']}")


if __name__ == "__main__":
    main()
