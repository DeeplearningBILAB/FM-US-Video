#!/usr/bin/env python3
"""
Human vs AI needle QC viewer.

This is a simple tool to compare human vs AI needle annotations.

Usage:
  python needle_qc_viewer.py --session-dir results/qc_viewer/video_912
  python needle_qc_viewer.py --session-dir results/qc_viewer/video_912 --rater expert1
  python needle_qc_viewer.py --session-dir results/qc_viewer/video_912 --rater expert1 --backend memory
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image, ImageTk
import tkinter as tk
from tkinter import ttk

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent
USPASAM3 = REPO_ROOT / "USPASAM3"
if str(USPASAM3) not in sys.path:
    sys.path.insert(0, str(USPASAM3))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from demo import (  # noqa: E402
    DEFAULT_CONFIG,
    DEFAULT_WEIGHTS,
    FramePrediction,
    load_video_frames,
    run_frame_backend,
)
from metrics import dice_coefficient  # noqa: E402


def stratified_indices(scores: List[float], n_total: int) -> List[int]:
    order = np.argsort(scores)
    n = len(order)
    if n_total >= n:
        return list(range(n))
    thirds = n_total // 3
    rem = n_total - 3 * thirds
    low = order[: max(1, n // 3)]
    mid = order[n // 3 : 2 * n // 3]
    high = order[2 * n // 3 :]
    picks: List[int] = []
    for bucket, extra in (
        (low, thirds + (1 if rem > 0 else 0)),
        (mid, thirds + (1 if rem > 1 else 0)),
        (high, thirds),
    ):
        k = min(len(bucket), extra)
        if k > 0:
            idx = np.linspace(0, len(bucket) - 1, k, dtype=int)
            picks.extend(int(bucket[i]) for i in idx)
    return sorted(set(picks))[:n_total]


def overlay_mask_bgr(bgr: np.ndarray, mask: Optional[np.ndarray], color: Tuple[int, int, int], alpha: float = 0.45) -> np.ndarray:
    out = bgr.copy()
    if mask is None or not np.any(mask):
        return out
    m = mask.astype(bool)
    c = np.array(color, dtype=np.float32)
    out[m] = (out[m].astype(np.float32) * (1.0 - alpha) + c * alpha).astype(np.uint8)
    return out


def save_mask_png(path: Path, mask: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), (mask.astype(np.uint8) * 255))


def load_mask_png(path: Path, shape: Tuple[int, int]) -> np.ndarray:
    if not path.exists():
        return np.zeros(shape, dtype=bool)
    m = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if m is None:
        return np.zeros(shape, dtype=bool)
    if m.shape[:2] != shape:
        m = cv2.resize(m, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
    return m > 127


def save_frame_png(path: Path, rgb: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))


def load_frame_png(path: Path) -> np.ndarray:
    bgr = cv2.imread(str(path))
    if bgr is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


class QCSession:
    def __init__(self, session_dir: Path):
        self.session_dir = session_dir.resolve()
        manifest_path = self.session_dir / "qc_manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError(f"Missing {manifest_path}. Run: prepare ...")
        self.manifest: List[Dict[str, Any]] = json.loads(manifest_path.read_text(encoding="utf-8"))
        meta_path = self.session_dir / "session_meta.json"
        self.meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}

    def human_mask_path(self, sample_id: str, rater_id: str) -> Path:
        return self.session_dir / "human_masks" / rater_id / f"{sample_id}.png"


def prepare_from_mv_session(mv_session_dir: Path, out_dir: Path) -> QCSession:
    """Build QC session from an existing mv_simulator export (re-infer only listed frames)."""
    mv_session_dir = mv_session_dir.resolve()
    manifest_path = mv_session_dir / "mv_manifest.json"
    meta_path = mv_session_dir / "session_meta.json"
    if not manifest_path.exists():
        raise FileNotFoundError(manifest_path)
    mv_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    video = Path(meta.get("video_path", ""))
    if not video.exists():
        raise FileNotFoundError(f"Video not found: {video}")
    prompt = meta.get("prompt", "needle")
    threshold = float(meta.get("threshold", 0.1))

    out_dir.mkdir(parents=True, exist_ok=True)
    frames_dir = out_dir / "frames"
    ai_dir = out_dir / "ai_masks"
    frames_dir.mkdir(parents=True, exist_ok=True)
    ai_dir.mkdir(parents=True, exist_ok=True)

    from video_inference import NeedleVideoTracker

    tracker = NeedleVideoTracker(
        config_path=str(DEFAULT_CONFIG),
        weights_path=str(DEFAULT_WEIGHTS),
        prompt=prompt,
        threshold=threshold,
        nms_iou=0.5,
        resolution=1008,
        ema_alpha=0.3,
        device="cuda",
    )

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video}")

    manifest: List[Dict[str, Any]] = []
    for row in mv_manifest:
        fi = int(row["frame_idx"])
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
        ok, bgr = cap.read()
        if not ok:
            print(f"Skip frame {fi}: cannot read")
            continue
        from PIL import Image as PILImage
        from sam3.train.data.collator import collate_fn_api
        from sam3.model.utils.misc import copy_data_to_device
        import torch
        from torchvision.ops import nms

        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        pil = PILImage.fromarray(rgb)
        datapoint = tracker.inferencer.create_datapoint(pil, [prompt])
        datapoint = tracker.inferencer.transform(datapoint)
        batch = collate_fn_api([datapoint], dict_key="input")["input"]
        batch = copy_data_to_device(batch, tracker.inferencer.device, non_blocking=True)
        h, w = rgb.shape[:2]
        with torch.no_grad():
            outputs = tracker.inferencer.model(batch)
        last_output = outputs[-1]
        pred_logits = last_output["pred_logits"][0]
        pred_boxes = last_output["pred_boxes"][0]
        pred_masks = last_output.get("pred_masks", None)
        scores_t = torch.sigmoid(pred_logits).max(dim=-1)[0]
        keep = scores_t > tracker.inferencer.detection_threshold
        ai_mask = np.zeros((h, w), dtype=bool)
        score = 0.0
        if keep.sum().item() > 0:
            boxes_cxcywh = pred_boxes[keep]
            kept_scores = scores_t[keep]
            cx, cy, bw, bh = boxes_cxcywh.unbind(-1)
            x1 = (cx - bw / 2.0) * w
            y1 = (cy - bh / 2.0) * h
            x2 = (cx + bw / 2.0) * w
            y2 = (cy + bh / 2.0) * h
            boxes_xyxy = torch.stack([x1, y1, x2, y2], dim=-1)
            keep_nms = nms(boxes_xyxy, kept_scores, tracker.inferencer.nms_iou_threshold)
            top = int(torch.argmax(kept_scores[keep_nms]))
            score = float(kept_scores[keep_nms][top])
            if pred_masks is not None:
                masks_small = (torch.sigmoid(pred_masks[0, keep][keep_nms]) > 0.5).float()
                masks_big = torch.nn.functional.interpolate(
                    masks_small.unsqueeze(0), size=(h, w), mode="bilinear", align_corners=False
                ).squeeze(0) > 0.5
                ai_mask = masks_big[top].detach().cpu().numpy().astype(bool)

        sid = row.get("sample_id", f"{video.stem}_f{fi:05d}")
        frame_png = frames_dir / f"{sid}.png"
        ai_png = ai_dir / f"{sid}.png"
        save_frame_png(frame_png, rgb)
        save_mask_png(ai_png, ai_mask)
        manifest.append(
            {
                "sample_id": sid,
                "frame_idx": fi,
                "score": row.get("score", f"{score:.4f}"),
                "frame_png": str(frame_png.resolve()),
                "ai_mask_png": str(ai_png.resolve()),
                "gt_mask_png": None,
            }
        )
        print(f"  frame {fi}: score={score:.4f} mask_px={int(ai_mask.sum())}")

    cap.release()
    _write_session(
        out_dir,
        manifest,
        source="mv_import",
        video_path=str(video),
        mv_session=str(mv_session_dir),
        prompt=prompt,
        threshold=threshold,
    )
    print(f"Imported {len(manifest)} frames -> {out_dir}")
    return QCSession(out_dir)


def export_side_by_side_panels(session_dir: Path, out_subdir: str = "side_by_side") -> Path:
    """Export static Human|AI PNGs for paper figures (no interaction needed)."""
    session = QCSession(session_dir)
    out_dir = session_dir / out_subdir
    out_dir.mkdir(parents=True, exist_ok=True)
    for row in session.manifest:
        rgb = load_frame_png(Path(row["frame_png"]))
        h, w = rgb.shape[:2]
        ai = load_mask_png(Path(row["ai_mask_png"]), (h, w))
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        human_vis = bgr.copy()
        ai_vis = overlay_mask_bgr(bgr, ai, (255, 0, 255))
        cv2.putText(human_vis, "HUMAN (draw needle here)", (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 220, 0), 2, cv2.LINE_AA)
        cv2.putText(ai_vis, "AI LoRA SAM3", (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 255), 2, cv2.LINE_AA)
        panel = np.hstack([human_vis, ai_vis])
        out_path = out_dir / f"{row['sample_id']}_compare.png"
        cv2.imwrite(str(out_path), panel)
    print(f"Exported {len(session.manifest)} panels -> {out_dir}")
    return out_dir


def prepare_from_video(
    video: Path,
    out_dir: Path,
    n_panels: int,
    prompt: str,
    threshold: float,
    nms_iou: float,
    max_frames: int,
) -> QCSession:
    out_dir.mkdir(parents=True, exist_ok=True)
    frames_dir = out_dir / "frames"
    ai_dir = out_dir / "ai_masks"
    gt_dir = out_dir / "gt_masks"
    frames_dir.mkdir(parents=True, exist_ok=True)
    ai_dir.mkdir(parents=True, exist_ok=True)

    config = Path(DEFAULT_CONFIG)
    weights = Path(DEFAULT_WEIGHTS)
    mf = max_frames if max_frames > 0 else -1
    preds, _ = run_frame_backend(
        video, config, weights, prompt, threshold, nms_iou, 1008, 0.3, "cuda", mf
    )
    frames, _ = load_video_frames(video, mf)
    frame_by_idx = {i: frames[i] for i in range(len(frames))}

    detected = [p for p in preds if p.mask is not None and p.mask.any()]
    if not detected:
        raise RuntimeError("No needle detections; lower --threshold or check video.")

    if n_panels <= 0 or n_panels >= len(detected):
        pick_local = list(range(len(detected)))
    else:
        pick_local = stratified_indices([p.score for p in detected], n_panels)
    manifest: List[Dict[str, Any]] = []
    for loc in pick_local:
        pred = detected[loc]
        fi = pred.frame_idx
        sid = f"{video.stem}_f{fi:05d}"
        frame_png = frames_dir / f"{sid}.png"
        ai_png = ai_dir / f"{sid}.png"
        rgb = frame_by_idx[fi]
        save_frame_png(frame_png, rgb)
        save_mask_png(ai_png, pred.mask.astype(bool))
        manifest.append(
            {
                "sample_id": sid,
                "frame_idx": fi,
                "score": f"{pred.score:.4f}",
                "frame_png": str(frame_png.resolve()),
                "ai_mask_png": str(ai_png.resolve()),
                "gt_mask_png": None,
            }
        )

    _write_session(out_dir, manifest, source="video", video_path=str(video.resolve()), prompt=prompt, threshold=threshold)
    print(f"Prepared {len(manifest)} QC frames -> {out_dir}")
    return QCSession(out_dir)


def prepare_from_dataset(
    dataset: str,
    out_dir: Path,
    n_panels: int,
    prompt: str,
    threshold: float,
    nms_iou: float,
    max_frames: int,
) -> QCSession:
    from run_architecture_ablation import load_sequence_gt
    from uspa_infer_sam3_npz import frame_to_uint8_rgb, predict_from_pil
    from infer_sam import SAM3LoRAInference
    from PIL import Image as PILImage

    out_dir.mkdir(parents=True, exist_ok=True)
    frames_dir = out_dir / "frames"
    ai_dir = out_dir / "ai_masks"
    gt_dir = out_dir / "gt_masks"
    frames_dir.mkdir(parents=True, exist_ok=True)
    ai_dir.mkdir(parents=True, exist_ok=True)
    gt_dir.mkdir(parents=True, exist_ok=True)

    frames, gt_list, _ = load_sequence_gt(dataset)
    n = len(frames) if max_frames <= 0 else min(len(frames), max_frames)

    inferencer = SAM3LoRAInference(
        config_path=str(DEFAULT_CONFIG),
        weights_path=str(DEFAULT_WEIGHTS),
        detection_threshold=threshold,
        nms_iou_threshold=nms_iou,
        device="cuda",
    )

    scored: List[Tuple[int, float, np.ndarray, np.ndarray]] = []
    for i in range(n):
        rgb = frame_to_uint8_rgb(frames[i])
        pil = PILImage.fromarray(rgb)
        pred = predict_from_pil(inferencer, pil, prompt)
        masks = pred.get("masks")
        scores = pred.get("scores")
        if masks is None or len(masks) == 0:
            continue
        top_idx = int(np.argmax(scores)) if scores is not None and len(scores) else 0
        mask = masks[top_idx].astype(bool)
        score = float(scores[top_idx]) if scores is not None and len(scores) else 0.0
        if mask.any():
            scored.append((i, score, rgb, mask))

    if not scored:
        raise RuntimeError(f"No detections in {dataset}; lower --threshold.")

    pick = stratified_indices([s[1] for s in scored], min(n_panels, len(scored)))
    manifest: List[Dict[str, Any]] = []
    for loc in pick:
        fi, score, rgb, ai_mask = scored[loc]
        sid = f"{dataset}_f{fi:05d}"
        frame_png = frames_dir / f"{sid}.png"
        ai_png = ai_dir / f"{sid}.png"
        gt_png = gt_dir / f"{sid}.png"
        save_frame_png(frame_png, rgb)
        save_mask_png(ai_png, ai_mask)
        gt_mask = gt_list[fi]
        save_mask_png(gt_png, gt_mask)
        manifest.append(
            {
                "sample_id": sid,
                "frame_idx": fi,
                "score": f"{score:.4f}",
                "frame_png": str(frame_png.resolve()),
                "ai_mask_png": str(ai_png.resolve()),
                "gt_mask_png": str(gt_png.resolve()),
            }
        )

    _write_session(out_dir, manifest, source="dataset", dataset=dataset, prompt=prompt, threshold=threshold)
    print(f"Prepared {len(manifest)} QC frames (with PA GT) -> {out_dir}")
    return QCSession(out_dir)


def _write_session(out_dir: Path, manifest: List[Dict[str, Any]], **meta_extra: Any) -> None:
    (out_dir / "qc_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    meta = {
        "prepared_at": datetime.now(timezone.utc).isoformat(),
        **meta_extra,
        "n_panels": len(manifest),
    }
    (out_dir / "session_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


class NeedleQCViewer:
    """Tkinter reviewer: draw on LEFT canvas (accurate mouse), AI on RIGHT."""

    MAX_PANEL = 720
    HELP = (
        "Draw on LEFT panel: drag LMB paint | RMB erase | [ ] brush | l line mode (click points, Enter) | "
        "f copy AI mask | c clear | Prev/Next buttons or n/p keys | s save | q quit"
    )

    def __init__(self, session: QCSession, rater_id: str):
        self.session = session
        self.rater_id = rater_id
        self.idx = 0
        self.brush = 12
        self.drawing = False
        self.erasing = False
        self.line_mode = False
        self.line_pts: List[Tuple[int, int]] = []
        self.human_mask: Optional[np.ndarray] = None
        self.ai_mask: Optional[np.ndarray] = None
        self.rgb: Optional[np.ndarray] = None
        self.gt_mask: Optional[np.ndarray] = None
        self.img_h = 0
        self.img_w = 0
        self.scale = 1.0
        self.disp_w = 0
        self.disp_h = 0
        self._photo_human: Optional[ImageTk.PhotoImage] = None
        self._photo_ai: Optional[ImageTk.PhotoImage] = None
        self.root: Optional[tk.Tk] = None
        self.status_var: Optional[tk.StringVar] = None
        self.frame_var: Optional[tk.IntVar] = None
        self._slider_ignore = False
        self._load_frame(0, announce=True)

    def _goto_frame(self, idx: int, announce: bool = True) -> None:
        new_idx = int(np.clip(idx, 0, len(self.session.manifest) - 1))
        if new_idx != self.idx:
            self._save_current()
        self._load_frame(new_idx, announce=announce)
        if self.root is not None:
            self._sync_ui()

    def _load_frame(self, idx: int, announce: bool = False) -> None:
        self.idx = int(np.clip(idx, 0, len(self.session.manifest) - 1))
        row = self.session.manifest[self.idx]
        self.rgb = load_frame_png(Path(row["frame_png"]))
        self.img_h, self.img_w = self.rgb.shape[:2]
        self.scale = min(1.0, self.MAX_PANEL / max(self.img_w, self.img_h))
        self.disp_w = max(1, int(self.img_w * self.scale))
        self.disp_h = max(1, int(self.img_h * self.scale))
        self.ai_mask = load_mask_png(Path(row["ai_mask_png"]), (self.img_h, self.img_w))
        gt_path = row.get("gt_mask_png")
        self.gt_mask = load_mask_png(Path(gt_path), (self.img_h, self.img_w)) if gt_path else None
        human_path = self.session.human_mask_path(row["sample_id"], self.rater_id)
        self.human_mask = load_mask_png(human_path, (self.img_h, self.img_w))
        self.line_pts = []
        self.line_mode = False
        if announce:
            print(
                f"Frame {self.idx + 1}/{len(self.session.manifest)} | "
                f"video_idx={row['frame_idx']} | id={row['sample_id']} | score={row.get('score', '?')}"
            )

    def _save_current(self) -> None:
        if self.human_mask is None:
            return
        row = self.session.manifest[self.idx]
        path = self.session.human_mask_path(row["sample_id"], self.rater_id)
        save_mask_png(path, self.human_mask)

    def _canvas_to_image(self, cx: float, cy: float) -> Tuple[int, int]:
        ix = int(cx / self.scale)
        iy = int(cy / self.scale)
        ix = int(np.clip(ix, 0, self.img_w - 1))
        iy = int(np.clip(iy, 0, self.img_h - 1))
        return ix, iy

    def _paint_at(self, ix: int, iy: int) -> None:
        layer = self.human_mask.astype(np.uint8)
        cv2.circle(layer, (ix, iy), self.brush, 0 if self.erasing else 1, -1)
        self.human_mask = layer.astype(bool)
        self._refresh_canvases()

    def _finish_polyline(self) -> None:
        if len(self.line_pts) < 2:
            return
        layer = (self.human_mask.astype(np.uint8) * 255)
        thick = max(3, self.brush * 2)
        for i in range(1, len(self.line_pts)):
            cv2.line(layer, self.line_pts[i - 1], self.line_pts[i], 255, thickness=thick)
        self.human_mask = layer > 127
        self.line_pts = []
        self.line_mode = False
        self._refresh_canvases()

    def _overlay_rgb(self, mask: np.ndarray, color: Tuple[int, int, int]) -> np.ndarray:
        out = self.rgb.copy()
        if mask is not None and np.any(mask):
            m = mask.astype(bool)
            blend = out[m].astype(np.float32) * 0.5 + np.array(color, dtype=np.float32) * 0.5
            out[m] = np.clip(blend, 0, 255).astype(np.uint8)
        return out

    def _human_pil(self) -> Image.Image:
        vis = self._overlay_rgb(self.human_mask, (0, 220, 0))
        if self.line_mode and self.line_pts:
            bgr = cv2.cvtColor(vis, cv2.COLOR_RGB2BGR)
            for pt in self.line_pts:
                cv2.circle(bgr, pt, 4, (0, 255, 255), -1)
            for i in range(1, len(self.line_pts)):
                cv2.line(bgr, self.line_pts[i - 1], self.line_pts[i], (0, 255, 255), 2)
            vis = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(vis)
        if self.scale < 1.0:
            pil = pil.resize((self.disp_w, self.disp_h), Image.Resampling.BILINEAR)
        return pil

    def _ai_pil(self) -> Image.Image:
        vis = self._overlay_rgb(self.ai_mask, (255, 0, 255))
        pil = Image.fromarray(vis)
        if self.scale < 1.0:
            pil = pil.resize((self.disp_w, self.disp_h), Image.Resampling.BILINEAR)
        return pil

    def _refresh_canvases(self) -> None:
        if self.root is None:
            return
        self._photo_human = ImageTk.PhotoImage(self._human_pil())
        self._photo_ai = ImageTk.PhotoImage(self._ai_pil())
        self.canvas_human.delete("all")
        self.canvas_ai.delete("all")
        self.canvas_human.create_image(0, 0, anchor=tk.NW, image=self._photo_human)
        self.canvas_ai.create_image(0, 0, anchor=tk.NW, image=self._photo_ai)
        self._update_status()

    def _update_status(self) -> None:
        if self.status_var is None:
            return
        row = self.session.manifest[self.idx]
        parts = [
            f"Panel {self.idx + 1}/{len(self.session.manifest)}",
            f"video frame {row['frame_idx']}",
            f"brush={self.brush}",
            "LINE MODE" if self.line_mode else "PAINT",
        ]
        if self.gt_mask is not None and np.any(self.gt_mask) and np.any(self.ai_mask):
            parts.append(f"AI Dice={dice_coefficient(self.ai_mask, self.gt_mask):.2f}")
        if self.gt_mask is not None and np.any(self.gt_mask) and np.any(self.human_mask):
            parts.append(f"your Dice={dice_coefficient(self.human_mask, self.gt_mask):.2f}")
        self.status_var.set(" | ".join(parts))

    def _sync_ui(self) -> None:
        if self.frame_var is not None:
            self._slider_ignore = True
            self.frame_var.set(self.idx)
            self._slider_ignore = False
        self.canvas_human.config(width=self.disp_w, height=self.disp_h)
        self.canvas_ai.config(width=self.disp_w, height=self.disp_h)
        self._refresh_canvases()

    def _clear_mask(self) -> None:
        self.human_mask[:] = False
        self._refresh_canvases()

    def _copy_ai_mask(self) -> None:
        self.human_mask = self.ai_mask.copy()
        self._refresh_canvases()

    def _toggle_line_mode(self) -> None:
        self.line_mode = not self.line_mode
        self.line_pts = []
        print("Line mode:", "ON — click on LEFT image, Enter to finish" if self.line_mode else "OFF")
        self._update_status()

    def _on_slider(self, value: str) -> None:
        if self._slider_ignore:
            return
        i = int(float(value))
        if i != self.idx:
            self._goto_frame(i)

    def _on_canvas_press(self, event: tk.Event) -> None:
        ix, iy = self._canvas_to_image(event.x, event.y)
        if self.line_mode:
            self.line_pts.append((ix, iy))
            self._refresh_canvases()
            return
        if event.num == 1:
            self.drawing = True
            self.erasing = False
        else:
            self.erasing = True
            self.drawing = False
        self._paint_at(ix, iy)

    def _on_canvas_drag(self, event: tk.Event) -> None:
        if self.line_mode or not (self.drawing or self.erasing):
            return
        ix, iy = self._canvas_to_image(event.x, event.y)
        self._paint_at(ix, iy)

    def _on_canvas_release(self, _event: tk.Event) -> None:
        self.drawing = False
        self.erasing = False

    def _on_key(self, event: tk.Event) -> None:
        k = event.keysym.lower()
        if k in ("q", "escape"):
            self._save_current()
            self.root.quit()
        elif k in ("n", "right", "d"):
            self._goto_frame(self.idx + 1)
        elif k in ("p", "left", "a"):
            self._goto_frame(self.idx - 1)
        elif k == "s":
            self._save_current()
            print(f"Saved {self.session.manifest[self.idx]['sample_id']}")
        elif k == "c":
            self.human_mask[:] = False
            self._refresh_canvases()
        elif k == "f":
            self.human_mask = self.ai_mask.copy()
            self._refresh_canvases()
        elif k == "l":
            self.line_mode = not self.line_mode
            self.line_pts = []
            print("Line mode:", "ON — click on LEFT image, Enter to finish" if self.line_mode else "OFF")
            self._update_status()
        elif k == "return":
            self._finish_polyline()
        elif k == "bracketleft":
            self.brush = max(2, self.brush - 2)
            self._update_status()
        elif k == "bracketright":
            self.brush = min(40, self.brush + 2)
            self._update_status()

    def run(self) -> None:
        n = len(self.session.manifest)
        print(self.HELP)
        print(f"Session: {self.session.session_dir} | {n} frames")

        self.root = tk.Tk()
        self.root.title("Needle QC — draw LEFT (green) | compare AI RIGHT (magenta)")
        self.root.bind("<Key>", self._on_key)

        self.status_var = tk.StringVar()
        ttk.Label(self.root, textvariable=self.status_var, font=("Segoe UI", 10)).pack(fill=tk.X, padx=8, pady=4)

        panels = ttk.Frame(self.root)
        panels.pack(padx=8, pady=4)
        left = ttk.LabelFrame(panels, text="YOU — draw needle here (drag mouse)")
        left.pack(side=tk.LEFT, padx=4)
        right = ttk.LabelFrame(panels, text="AI — LoRA SAM3 (read-only)")
        right.pack(side=tk.LEFT, padx=4)

        self.canvas_human = tk.Canvas(left, width=self.disp_w, height=self.disp_h, cursor="cross", bg="#111")
        self.canvas_human.pack()
        self.canvas_ai = tk.Canvas(right, width=self.disp_w, height=self.disp_h, bg="#111")
        self.canvas_ai.pack()

        for cv in (self.canvas_human,):
            cv.bind("<ButtonPress-1>", self._on_canvas_press)
            cv.bind("<B1-Motion>", self._on_canvas_drag)
            cv.bind("<ButtonRelease-1>", self._on_canvas_release)
            cv.bind("<ButtonPress-3>", self._on_canvas_press)
            cv.bind("<B3-Motion>", self._on_canvas_drag)
            cv.bind("<ButtonRelease-3>", self._on_canvas_release)

        ctrl = ttk.Frame(self.root)
        ctrl.pack(fill=tk.X, padx=8, pady=6)
        ttk.Button(ctrl, text="◀ Prev (p)", command=lambda: self._goto_frame(self.idx - 1)).pack(side=tk.LEFT, padx=2)
        ttk.Button(ctrl, text="Next ▶ (n)", command=lambda: self._goto_frame(self.idx + 1)).pack(side=tk.LEFT, padx=2)
        ttk.Button(ctrl, text="Save (s)", command=lambda: (self._save_current(), print("saved"))).pack(side=tk.LEFT, padx=2)
        ttk.Button(ctrl, text="Clear (c)", command=self._clear_mask).pack(side=tk.LEFT, padx=2)
        ttk.Button(ctrl, text="From AI (f)", command=self._copy_ai_mask).pack(side=tk.LEFT, padx=2)
        ttk.Button(ctrl, text="Line (l)", command=self._toggle_line_mode).pack(side=tk.LEFT, padx=2)

        self.frame_var = tk.IntVar(value=self.idx)
        if n > 1:
            ttk.Label(ctrl, text="Frame:").pack(side=tk.LEFT, padx=(12, 2))
            ttk.Scale(
                ctrl,
                from_=0,
                to=n - 1,
                orient=tk.HORIZONTAL,
                variable=self.frame_var,
                command=self._on_slider,
                length=280,
            ).pack(side=tk.LEFT, padx=4)

        ttk.Label(self.root, text=self.HELP, wraplength=900, font=("Segoe UI", 9)).pack(padx=8, pady=4)
        self._sync_ui()
        self.root.mainloop()
        self.root.destroy()


def summarize_session(session_dir: Path, rater_id: str = "expert1") -> Dict[str, Any]:
    session = QCSession(session_dir)
    rows: List[Dict[str, Any]] = []
    dice_h_gt: List[float] = []
    dice_a_gt: List[float] = []
    dice_a_gt_all: List[float] = []
    dice_h_a: List[float] = []
    ai_better = 0
    has_gt = False
    n_human = 0

    for item in session.manifest:
        sid = item["sample_id"]
        rgb = load_frame_png(Path(item["frame_png"]))
        h, w = rgb.shape[:2]
        ai = load_mask_png(Path(item["ai_mask_png"]), (h, w))
        human_path = session.human_mask_path(sid, rater_id)
        human = load_mask_png(human_path, (h, w)) if human_path.exists() else np.zeros((h, w), dtype=bool)
        if human_path.exists() and np.any(human):
            n_human += 1

        entry: Dict[str, Any] = {
            "sample_id": sid,
            "frame_idx": item["frame_idx"],
            "score": item.get("score", ""),
            "human_annotated": bool(human_path.exists() and np.any(human)),
            "human_pixels": int(human.sum()),
            "ai_pixels": int(ai.sum()),
        }
        if np.any(human) and np.any(ai):
            dha = dice_coefficient(human, ai)
            dice_h_a.append(dha)
            entry["dice_human_ai"] = dha

        gt_path = item.get("gt_mask_png")
        if gt_path:
            gt = load_mask_png(Path(gt_path), (h, w))
            if np.any(gt):
                has_gt = True
                if np.any(ai):
                    da = dice_coefficient(ai, gt)
                    dice_a_gt_all.append(da)
                    entry["dice_ai_gt"] = da
                if np.any(human):
                    dh = dice_coefficient(human, gt)
                    dice_h_gt.append(dh)
                    entry["dice_human_gt"] = dh
                    if np.any(ai):
                        dice_a_gt.append(da)
                        if da > dh:
                            ai_better += 1
                        entry["ai_better_than_human"] = da > dh
        rows.append(entry)

    def mean(xs: List[float]) -> Optional[float]:
        return float(np.mean(xs)) if xs else None

    summary: Dict[str, Any] = {
        "session_dir": str(session_dir),
        "rater_id": rater_id,
        "n_manifest": len(session.manifest),
        "n_human_annotated": n_human,
        "mean_dice_human_ai": mean(dice_h_a),
        "has_pa_gt": has_gt,
        "mean_dice_ai_gt_all_frames": mean(dice_a_gt_all),
        "mean_dice_human_gt": mean(dice_h_gt),
        "mean_dice_ai_gt": mean(dice_a_gt) if dice_a_gt else mean(dice_a_gt_all),
        "mean_ai_minus_human_gt": (
            mean(dice_a_gt) - mean(dice_h_gt) if dice_a_gt and dice_h_gt else None
        ),
        "n_ai_better_than_human": ai_better if dice_h_gt else None,
    }

    csv_path = session_dir / f"qc_comparison_{rater_id}.csv"
    if rows:
        with csv_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    md = [
        "# Human vs AI needle QC (short paper snippet)",
        "",
        f"Session: `{session_dir}` | Rater: `{rater_id}` | Human drawn: **{n_human}** / {len(session.manifest)}",
        "",
    ]
    if has_gt and dice_h_gt and dice_a_gt:
        mh, ma = mean(dice_h_gt), mean(dice_a_gt)
        md.append(
            f"On stratified held-out frames with PA ground truth, mean Dice was "
            f"**{ma:.3f}** (LoRA SAM3) vs **{mh:.3f}** (manual US annotation), "
            f"Δ = **{ma - mh:+.3f}**; AI higher on **{ai_better}/{n_human}** annotated frames."
        )
        md.append("")
        md.append(
            "> *Paper sentence:* Manual needle delineation on US B-mode frames was difficult "
            "(mean Dice vs PA reference {:.2f}), whereas the PA-supervised LoRA model achieved "
            "{:.2f} on the same stratified subset, supporting automated training labels over "
            "expert US tracing for this acquisition.".format(mh, ma)
        )
    elif has_gt and dice_a_gt_all:
        ma = mean(dice_a_gt_all)
        md.append(
            f"PA ground truth available. LoRA SAM3 mean Dice on stratified subset: **{ma:.3f}** "
            f"({len(dice_a_gt_all)} frames). Run `review` and draw human masks to compare manual US tracing."
        )
    else:
        md.append(
            "No PA ground truth (video-only). Side-by-side panels exported under `side_by_side/`."
        )
        if dice_h_a:
            md.append(f"Mean Dice(human, AI) overlap: **{mean(dice_h_a):.3f}**.")

    md_path = session_dir / "paper_snippet_qc_human_vs_ai.md"
    json_path = session_dir / "qc_summary.json"
    md_path.write_text("\n".join(md) + "\n", encoding="utf-8")
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Summary: {json_path}")
    print(f"Paper snippet: {md_path}")
    if has_gt and summary.get("mean_dice_ai_gt_all_frames") is not None:
        print(f"PA GT — AI Dice (all frames): {summary['mean_dice_ai_gt_all_frames']:.3f}")
    if has_gt and summary["mean_dice_human_gt"] is not None:
        print(
            f"PA GT — AI Dice {summary['mean_dice_ai_gt']:.3f} | "
            f"Human Dice {summary['mean_dice_human_gt']:.3f}"
        )
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description="Human draw vs AI needle QC (Tkinter).")
    sub = p.add_subparsers(dest="cmd", required=True)

    imp = sub.add_parser("import-mv", help="Build QC session from mv_simulator manifest (fast, 30 frames)")
    imp.add_argument("--mv-session-dir", type=str, default="results/mv_simulator/video_912")
    imp.add_argument("--out-dir", type=str, default=None)

    exp = sub.add_parser("export-panels", help="Export static Human|AI PNG montage")
    exp.add_argument("--session-dir", type=str, required=True)

    prep = sub.add_parser("prepare", help="Export stratified frames + AI masks (+ optional PA GT)")
    src = prep.add_mutually_exclusive_group(required=True)
    src.add_argument("--video", type=str, help="MP4 path (no GT)")
    src.add_argument("--dataset", type=str, help="NPZ dataset name, e.g. test_set (with PA GT)")
    prep.add_argument("--out-dir", type=str, default=None)
    prep.add_argument("--n-panels", type=int, default=30, help="Stratified count; use 0 for ALL detected frames")
    prep.add_argument("--prompt", type=str, default="needle")
    prep.add_argument("--threshold", type=float, default=0.1)
    prep.add_argument("--nms-iou", type=float, default=0.5)
    prep.add_argument("--max-frames", type=int, default=-1)

    rev = sub.add_parser("review", help="Tkinter human draw + AI compare viewer")
    rev.add_argument("--session-dir", type=str, required=True)
    rev.add_argument("--rater", type=str, default="expert1")

    summ = sub.add_parser("summarize", help="Dice: human vs AI vs PA GT")
    summ.add_argument("--session-dir", type=str, required=True)
    summ.add_argument("--rater", type=str, default="expert1")

    args = p.parse_args()

    if args.cmd == "import-mv":
        mv_dir = Path(args.mv_session_dir)
        if not mv_dir.is_absolute():
            mv_dir = (REPO_ROOT / mv_dir).resolve()
        out_dir = Path(args.out_dir) if args.out_dir else REPO_ROOT / "results" / "qc_viewer" / mv_dir.name
        if not out_dir.is_absolute():
            out_dir = (REPO_ROOT / out_dir).resolve()
        prepare_from_mv_session(mv_dir, out_dir)
        export_side_by_side_panels(out_dir)
        print(f"\nNext: python needle_qc_viewer.py review --session-dir {out_dir}")

    elif args.cmd == "export-panels":
        session_dir = Path(args.session_dir)
        if not session_dir.is_absolute():
            session_dir = (REPO_ROOT / session_dir).resolve()
        export_side_by_side_panels(session_dir)

    elif args.cmd == "prepare":
        if args.out_dir:
            out_dir = Path(args.out_dir)
            if not out_dir.is_absolute():
                out_dir = (REPO_ROOT / out_dir).resolve()
        elif args.video:
            out_dir = REPO_ROOT / "results" / "qc_viewer" / Path(args.video).stem
        else:
            out_dir = REPO_ROOT / "results" / "qc_viewer" / args.dataset

        if args.video:
            video = Path(args.video)
            if not video.is_absolute():
                video = (REPO_ROOT / video).resolve()
            prepare_from_video(
                video, out_dir, args.n_panels, args.prompt, args.threshold, args.nms_iou, args.max_frames
            )
        else:
            prepare_from_dataset(
                args.dataset, out_dir, args.n_panels, args.prompt, args.threshold, args.nms_iou, args.max_frames
            )
        print(f"\nNext: python needle_qc_viewer.py review --session-dir {out_dir}")

    elif args.cmd == "review":
        session_dir = Path(args.session_dir)
        if not session_dir.is_absolute():
            session_dir = (REPO_ROOT / session_dir).resolve()
        NeedleQCViewer(QCSession(session_dir), args.rater).run()

    elif args.cmd == "summarize":
        session_dir = Path(args.session_dir)
        if not session_dir.is_absolute():
            session_dir = (REPO_ROOT / session_dir).resolve()
        summarize_session(session_dir, args.rater)


if __name__ == "__main__":
    main()
