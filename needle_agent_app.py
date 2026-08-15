#!/usr/bin/env python3
"""
Agentic multimodal (image/video) needle segmentation app.
"""

import argparse
import json
import re
import shutil
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image as PILImage

from infer_sam import SAM3LoRAInference
from video_inference import NeedleVideoTracker

try:
    import gradio as gr
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "Gradio is required for needle_agent_app.py. Install with: pip install gradio"
    ) from exc


APP_OUTPUT_DIR = Path("outputs/needle_agent_app")
APP_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def _auto_resolve_defaults(
    config_path: Optional[str],
    weights_path: Optional[str],
    prompt_path: Optional[str],
) -> Tuple[str, str, str]:
    base_dir = Path(__file__).resolve().parent
    default_config = base_dir / "configs" / "needle_ultrasound_config.yaml"
    default_prompt = base_dir / "prompts" / "needle_agent_system_prompt.md"
    default_weights = base_dir / "outputs" / "needle_ultrasound_5sets_train80_val20" / "best_lora_weights.pt"

    if config_path is None:
        config_path = str(default_config)
    if prompt_path is None:
        prompt_path = str(default_prompt)

    if weights_path is None:
        if default_weights.exists():
            weights_path = str(default_weights)
        else:
            candidates = sorted(
                base_dir.glob("outputs/**/best_lora_weights.pt"),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
            if not candidates:
                raise FileNotFoundError(
                    "No default weights found. Please set --weights or place best_lora_weights.pt under outputs/."
                )
            weights_path = str(candidates[0])
    return config_path, weights_path, prompt_path


def _load_agent_prompt_text(prompt_path: str) -> str:
    path = Path(prompt_path)
    if not path.exists():
        return (
            "Needle Agent Prompt file not found. Using fallback behavior: "
            "segment needle, inspect masks, return final mask/bbox/confidence."
        )
    return path.read_text(encoding="utf-8")


def _parse_instruction(query: str) -> Dict[str, object]:
    q = (query or "").strip().lower()
    show_boxes = any(k in q for k in ["bbox", "bounding box", "box"])
    show_masks = True
    if "mask only" in q:
        show_boxes = False
        show_masks = True
    if any(k in q for k in ["bbox only", "box only", "only bbox", "only box"]):
        show_boxes = True
        show_masks = False
    need_frame_conf = ("confidence" in q) and any(
        k in q for k in ["frame", "frame-by-frame", "per frame"]
    )
    use_all_detections = any(k in q for k in ["all needles", "all detections", "all instances"])

    threshold_override = None
    thr_match = re.search(r"threshold\s*(?:to|=)?\s*([0-9]*\.?[0-9]+)", q)
    if thr_match:
        threshold_override = float(thr_match.group(1))

    prompt_override = None
    prompt_match = re.search(r"prompt\s*[:=]\s*([a-z0-9 _-]+)", q)
    if prompt_match:
        prompt_override = prompt_match.group(1).strip()

    return {
        "show_boxes": show_boxes,
        "show_masks": show_masks,
        "need_frame_conf": need_frame_conf,
        "use_all_detections": use_all_detections,
        "threshold_override": threshold_override,
        "prompt_override": prompt_override,
    }


def _draw_image_predictions(
    image_rgb: np.ndarray,
    boxes: Optional[np.ndarray],
    scores: Optional[np.ndarray],
    masks: Optional[np.ndarray],
    show_boxes: bool,
    show_masks: bool,
    use_all_detections: bool,
    prompt: str,
) -> Tuple[np.ndarray, List[Dict[str, object]]]:
    out = image_rgb.copy()
    detections: List[Dict[str, object]] = []
    if boxes is None or scores is None or len(scores) == 0:
        return out, detections

    if use_all_detections:
        keep_ids = list(range(len(scores)))
    else:
        keep_ids = [int(np.argmax(scores))]

    for i, det_id in enumerate(keep_ids, start=1):
        box = boxes[det_id].astype(np.float32)
        score = float(scores[det_id])
        mask = masks[det_id] if masks is not None else None

        if show_masks and mask is not None:
            mask_bool = mask.astype(bool)
            overlay = np.zeros_like(out, dtype=np.uint8)
            overlay[mask_bool] = (255, 0, 0)
            out = cv2.addWeighted(out, 1.0, overlay, 0.35, 0)

        if show_boxes:
            x1, y1, x2, y2 = box.astype(int).tolist()
            cv2.rectangle(out, (x1, y1), (x2, y2), (255, 255, 0), 2)
            cv2.putText(
                out,
                f"{prompt} {score:.2f}",
                (x1, max(18, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 0),
                2,
                cv2.LINE_AA,
            )

        detections.append(
            {
                "id": i,
                "score": score,
                "bbox_xyxy": [float(v) for v in box.tolist()],
                "mask_area": int(mask.sum()) if mask is not None else 0,
            }
        )
    return out, detections


def _summarize_tracks(tracks_path: Path) -> str:
    rows = json.loads(tracks_path.read_text(encoding="utf-8"))
    if not rows:
        return "No video frames were processed."
    frame_count = len(rows)
    detected_scores = [float(r.get("score", 0.0)) for r in rows if r.get("obj_id") is not None]
    detected_frames = len(detected_scores)
    mean_conf = float(np.mean(detected_scores)) if detected_scores else 0.0
    max_conf = float(np.max(detected_scores)) if detected_scores else 0.0
    return (
        f"Frames: {frame_count}\n"
        f"Frames with needle: {detected_frames}\n"
        f"Mean confidence (detected frames): {mean_conf:.4f}\n"
        f"Max confidence: {max_conf:.4f}"
    )


def _frame_confidence_preview(tracks_path: Path, max_rows: int = 12) -> str:
    rows = json.loads(tracks_path.read_text(encoding="utf-8"))
    if not rows:
        return "No frame-wise confidence available."
    lines = ["Frame confidence preview:"]
    for row in rows[:max_rows]:
        lines.append(
            f"- frame={int(row.get('frame_id', 0))} score={float(row.get('score', 0.0)):.4f} det_count={int(row.get('det_count', 0))}"
        )
    if len(rows) > max_rows:
        lines.append(f"- ... ({len(rows) - max_rows} more frames)")
    return "\n".join(lines)


def _build_agentic_plan_text(
    media_type: str,
    prompt: str,
    threshold: float,
    det_count: Optional[int] = None,
    need_frame_conf: bool = False,
) -> str:
    if media_type == "video":
        plan = [
            f"1) segment_phrase: run prompt='{prompt}' per frame with threshold={threshold:.3f}.",
            "2) examine_each_mask: if multiple candidates in frame, keep highest-confidence stable candidate.",
            "3) select_masks_and_return: render final mask/bbox on output video.",
        ]
        if need_frame_conf:
            plan.append("4) export frame confidence timeline (frame_id, score, det_count) as CSV.")
        return "Agentic Plan:\n" + "\n".join(f"- {line}" for line in plan)

    if det_count is None:
        det_count = 0
    if det_count == 0:
        return (
            "Agentic Plan:\n"
            f"- 1) segment_phrase: run prompt='{prompt}' with threshold={threshold:.3f}.\n"
            "- 2) examine_each_mask: no valid masks found.\n"
            "- 3) report_no_mask: return no needle mask at current threshold."
        )
    return (
        "Agentic Plan:\n"
        f"- 1) segment_phrase: run prompt='{prompt}' with threshold={threshold:.3f}.\n"
        "- 2) examine_each_mask: evaluate candidate masks and remove non-needle masks.\n"
        "- 3) select_masks_and_return: return final needle mask(s), bbox, and confidence."
    )


class NeedleAgent:
    def __init__(self):
        self._cache_key: Optional[Tuple] = None
        self._inferencer: Optional[SAM3LoRAInference] = None
        self.last_image_path: Optional[str] = None
        self.last_video_path: Optional[str] = None

    def _ensure_inferencer(
        self,
        config_path: str,
        weights_path: str,
        resolution: int,
        threshold: float,
        nms_iou: float,
        device: str,
    ) -> SAM3LoRAInference:
        key = (config_path, weights_path, resolution, device)
        if self._inferencer is None or self._cache_key != key:
            self._inferencer = SAM3LoRAInference(
                config_path=config_path,
                weights_path=weights_path,
                resolution=resolution,
                detection_threshold=threshold,
                nms_iou_threshold=nms_iou,
                device=device,
            )
            self._cache_key = key
        else:
            # Keep inference thresholds mutable for chat tuning without full reload.
            self._inferencer.detection_threshold = float(threshold)
            self._inferencer.nms_iou_threshold = float(nms_iou)
        return self._inferencer

    def run_image(
        self,
        image_path: str,
        prompt: str,
        config_path: str,
        weights_path: str,
        resolution: int,
        threshold: float,
        nms_iou: float,
        device: str,
        show_boxes: bool,
        show_masks: bool,
        use_all_detections: bool,
    ) -> Tuple[np.ndarray, str]:
        inferencer = self._ensure_inferencer(
            config_path=config_path,
            weights_path=weights_path,
            resolution=resolution,
            threshold=threshold,
            nms_iou=nms_iou,
            device=device,
        )
        results = inferencer.predict(image_path, [prompt])
        pil_image = results["_image"]
        image_rgb = np.array(pil_image.convert("RGB"))
        result = results[0]
        rendered, detections = _draw_image_predictions(
            image_rgb=image_rgb,
            boxes=result["boxes"],
            scores=result["scores"],
            masks=result["masks"],
            show_boxes=show_boxes,
            show_masks=show_masks,
            use_all_detections=use_all_detections,
            prompt=prompt,
        )

        if not detections:
            return rendered, f"No detections for prompt '{prompt}' at threshold={threshold:.3f}."
        lines = [f"Image detections: {len(detections)} | threshold={threshold:.3f} | prompt='{prompt}'"]
        for d in detections:
            lines.append(
                f"- id={d['id']} conf={d['score']:.4f} bbox={d['bbox_xyxy']} mask_area={d['mask_area']}"
            )
        return rendered, "\n".join(lines)

    def run_video(
        self,
        video_path: str,
        prompt: str,
        config_path: str,
        weights_path: str,
        resolution: int,
        threshold: float,
        nms_iou: float,
        ema_alpha: float,
        device: str,
        show_boxes: bool,
        show_masks: bool,
    ) -> Tuple[str, str, str]:
        tracker = NeedleVideoTracker(
            config_path=config_path,
            weights_path=weights_path,
            prompt=prompt,
            threshold=threshold,
            nms_iou=nms_iou,
            resolution=resolution,
            ema_alpha=ema_alpha,
            device=device,
        )
        stem = Path(video_path).stem
        out_video = APP_OUTPUT_DIR.resolve() / f"{stem}_agent_output_{int(time.time() * 1000)}.mp4"
        result = tracker.process_video(
            video_path=video_path,
            output_path=str(out_video),
            show_boxes=show_boxes,
            show_masks=show_masks,
            show_label=True,
        )
        playable_video = _prepare_video_for_gradio(str(out_video))
        tracks_path = Path(result["tracks_path"])
        summary = _summarize_tracks(tracks_path)
        return playable_video, summary, str(tracks_path)


def _save_uploaded_image(image_np: np.ndarray) -> str:
    APP_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix="needle_agent_img_", suffix=".png", dir=str(APP_OUTPUT_DIR))
    try:
        import os

        os.close(fd)
    except OSError:
        pass
    PILImage.fromarray(image_np.astype(np.uint8)).save(tmp_path)
    return tmp_path


def _materialize_video_path(video_path: str) -> str:
    src = Path(video_path)
    APP_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    dst = APP_OUTPUT_DIR / f"input_video_{int(time.time() * 1000)}_{src.name}"
    shutil.copy2(src, dst)
    return str(dst)


def _prepare_video_for_gradio(video_path: str) -> str:
    src = Path(video_path).resolve()
    if not src.exists():
        raise FileNotFoundError(f"Segmented video not found: {src}")
    if src.stat().st_size <= 0:
        raise RuntimeError(f"Segmented video is empty: {src}")
    # Fresh copy avoids occasional Windows handle/cache issues while Gradio serves media.
    dst = APP_OUTPUT_DIR / f"playback_{int(time.time() * 1000)}_{src.name}"
    shutil.copy2(src, dst)
    return str(dst.resolve())


def _extract_video_path(video_input: object) -> Optional[str]:
    if video_input is None:
        return None
    if isinstance(video_input, str):
        return video_input
    if isinstance(video_input, dict):
        for key in ("path", "name"):
            val = video_input.get(key)
            if isinstance(val, str):
                return val
    return None


def _select_media(
    image_np: Optional[np.ndarray],
    video_input: object,
    state: Dict[str, object],
    query: str,
) -> Tuple[Optional[str], Optional[str]]:
    chosen_image = None
    chosen_video = None
    new_image_uploaded = image_np is not None

    if image_np is not None:
        chosen_image = _save_uploaded_image(image_np)
        state["last_image_path"] = chosen_image
    elif state.get("last_image_path"):
        chosen_image = str(state["last_image_path"])

    uploaded_video_path = _extract_video_path(video_input)
    new_video_uploaded = uploaded_video_path is not None
    if uploaded_video_path:
        chosen_video = _materialize_video_path(uploaded_video_path)
        state["last_video_path"] = chosen_video
    elif state.get("last_video_path"):
        chosen_video = str(state["last_video_path"])

    # Always prioritize whichever media was newly uploaded this turn.
    if new_video_uploaded and chosen_video is not None:
        return None, chosen_video
    if new_image_uploaded and chosen_image is not None:
        return chosen_image, None

    q = (query or "").lower()
    if chosen_video and not chosen_image:
        return None, chosen_video
    if chosen_image and not chosen_video:
        return chosen_image, None
    if chosen_image and chosen_video:
        if any(k in q for k in ["video", "frame", "timeline", "confidence"]):
            return None, chosen_video
        return chosen_image, None
    return None, None


def _append_chat_pair(
    chat_history: Optional[List[object]],
    user_text: str,
    assistant_text: str,
) -> List[Dict[str, str]]:
    normalized: List[Dict[str, str]] = []
    for item in chat_history or []:
        if isinstance(item, dict) and "role" in item and "content" in item:
            normalized.append({"role": str(item["role"]), "content": str(item["content"])})
        elif isinstance(item, (list, tuple)) and len(item) == 2:
            normalized.append({"role": "user", "content": str(item[0])})
            normalized.append({"role": "assistant", "content": str(item[1])})
    normalized.append({"role": "user", "content": user_text})
    normalized.append({"role": "assistant", "content": assistant_text})
    return normalized


def _handle_chat(
    message: str,
    chat_history: Optional[List[object]],
    image_np: Optional[np.ndarray],
    video_path: object,
    state: Dict[str, object],
    config_path: str,
    weights_path: str,
    prompt_default: str,
    threshold: float,
    nms_iou: float,
    resolution: int,
    ema_alpha: float,
    device: str,
    agent_prompt_path: str,
):
    if state.get("agent") is None:
        state["agent"] = NeedleAgent()

    agent: NeedleAgent = state["agent"]
    instruction = _parse_instruction(message)

    if instruction["threshold_override"] is not None:
        threshold = float(instruction["threshold_override"])
    prompt = instruction["prompt_override"] or prompt_default
    image_path, selected_video = _select_media(image_np, video_path, state, message)

    if image_path is None and selected_video is None:
        reply = (
            "Upload an image or video first, then ask something like:\n"
            "- 'find needle mask'\n"
            "- 'show bbox for needle'\n"
            "- 'video confidence frame by frame'"
        )
        chat_history = _append_chat_pair(chat_history, message, reply)
        return chat_history, None, None, state

    out_image = None
    out_video = None

    if selected_video is not None:
        out_video, summary, tracks_path = agent.run_video(
            video_path=selected_video,
            prompt=prompt,
            config_path=config_path,
            weights_path=weights_path,
            resolution=int(resolution),
            threshold=float(threshold),
            nms_iou=float(nms_iou),
            ema_alpha=float(ema_alpha),
            device=device,
            show_boxes=bool(instruction["show_boxes"]),
            show_masks=bool(instruction["show_masks"]),
        )
        reply = (
            f"Processed video with prompt='{prompt}', threshold={float(threshold):.3f}, "
            f"nms_iou={float(nms_iou):.3f}.\n{summary}"
        )
        reply = (
            f"{_build_agentic_plan_text('video', prompt, float(threshold), need_frame_conf=bool(instruction['need_frame_conf']))}\n\n"
            f"{reply}\n\n"
            f"(System prompt loaded from: {agent_prompt_path})"
        )
        if instruction["need_frame_conf"]:
            reply += f"\n\n{_frame_confidence_preview(Path(tracks_path))}"
    else:
        out_image, summary = agent.run_image(
            image_path=image_path,
            prompt=prompt,
            config_path=config_path,
            weights_path=weights_path,
            resolution=int(resolution),
            threshold=float(threshold),
            nms_iou=float(nms_iou),
            device=device,
            show_boxes=bool(instruction["show_boxes"]),
            show_masks=bool(instruction["show_masks"]),
            use_all_detections=bool(instruction["use_all_detections"]),
        )
        match = re.search(r"Image detections:\s*(\d+)", summary)
        det_count = int(match.group(1)) if match else 0
        reply = (
            f"{_build_agentic_plan_text('image', prompt, float(threshold), det_count=det_count)}\n\n"
            f"{summary}\n\n"
            f"(System prompt loaded from: {agent_prompt_path})"
        )

    chat_history = _append_chat_pair(chat_history, message, reply)
    return chat_history, out_image, out_video, state


def build_app(
    default_config: str,
    default_weights: str,
    default_prompt: str,
    default_threshold: float,
    default_nms_iou: float,
    default_resolution: int,
    default_ema_alpha: float,
    default_device: str,
    default_agent_prompt_path: str,
):
    with gr.Blocks(title="Needle Segmentation Agent") as demo:
        gr.Markdown(
            "## Needle Segmentation Agent\n"
            "Upload image/video and chat commands like `find needle`, `show bbox`, "
            "or `video confidence frame by frame`."
        )
        state = gr.State({"agent": None, "last_image_path": None, "last_video_path": None})

        with gr.Row():
            with gr.Column(scale=1):
                threshold = gr.Slider(label="Threshold", minimum=0.01, maximum=0.5, value=default_threshold, step=0.01)
                nms_iou = gr.Slider(label="NMS IoU", minimum=0.1, maximum=0.9, value=default_nms_iou, step=0.05)
                resolution = gr.Number(label="Resolution", value=default_resolution, precision=0)
                ema_alpha = gr.Slider(label="EMA Alpha (video)", minimum=0.05, maximum=0.95, value=default_ema_alpha, step=0.05)

            with gr.Column(scale=1):
                image_input = gr.Image(label="Input Image", type="numpy")
                video_input = gr.File(label="Input Video File", file_types=["video"], type="filepath")

            with gr.Column(scale=1):
                chatbot = gr.Chatbot(label="Agent Chat", height=360)
                message = gr.Textbox(
                    label="Message",
                    placeholder="Examples: find needle mask | show bbox | video confidence frame by frame | threshold to 0.2 | prompt: needle tip",
                )
                send_btn = gr.Button("Run")
                out_image = gr.Image(label="Latest Segmented Image", type="numpy")
                out_video = gr.Video(label="Latest Segmented Video")

        def _run_chat(
            message_text,
            chat_hist,
            img,
            vid,
            state_obj,
            thr,
            nms,
            res,
            ema,
        ):
            return _handle_chat(
                message=message_text,
                chat_history=chat_hist,
                image_np=img,
                video_path=vid,
                state=state_obj,
                config_path=default_config,
                weights_path=default_weights,
                prompt_default=default_prompt,
                threshold=thr,
                nms_iou=nms,
                resolution=res,
                ema_alpha=ema,
                device=default_device,
                agent_prompt_path=default_agent_prompt_path,
            )

        send_btn.click(
            fn=_run_chat,
            inputs=[
                message,
                chatbot,
                image_input,
                video_input,
                state,
                threshold,
                nms_iou,
                resolution,
                ema_alpha,
            ],
            outputs=[chatbot, out_image, out_video, state],
        )
    return demo


def parse_args():
    parser = argparse.ArgumentParser(description="Launch a chat-style multimodal needle segmentation app.")
    parser.add_argument("--config", type=str, default=None, help="Defaults to local configs/needle_ultrasound_config.yaml.")
    parser.add_argument(
        "--weights",
        type=str,
        default=None,
        help="Defaults to known weights path or newest outputs/**/best_lora_weights.pt",
    )
    parser.add_argument(
        "--agent-prompt",
        type=str,
        default=None,
        help="Path to agentic system prompt file (.md/.txt).",
    )
    parser.add_argument("--prompt", type=str, default="needle")
    parser.add_argument("--threshold", type=float, default=0.1)
    parser.add_argument("--nms-iou", type=float, default=0.5)
    parser.add_argument("--resolution", type=int, default=1008)
    parser.add_argument("--ema-alpha", type=float, default=0.3)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    config_path, weights_path, prompt_file = _auto_resolve_defaults(
        config_path=args.config,
        weights_path=args.weights,
        prompt_path=args.agent_prompt,
    )
    app = build_app(
        default_config=config_path,
        default_weights=weights_path,
        default_prompt=args.prompt,
        default_threshold=args.threshold,
        default_nms_iou=args.nms_iou,
        default_resolution=args.resolution,
        default_ema_alpha=args.ema_alpha,
        default_device=args.device,
        default_agent_prompt_path=prompt_file,
    )
    app.launch(server_name=args.host, server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
