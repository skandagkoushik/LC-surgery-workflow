"""1 FPS OpenCV video ingest, preprocessing, and frame annotation."""

from __future__ import annotations

import base64
from pathlib import Path
from typing import Iterator, Optional, Tuple

import cv2
import numpy as np
import torch

from app.config import FRAME_HEIGHT, FRAME_WIDTH
from app.models.cbd_tracker import CBDTrackState

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def preprocess_for_resnet(frame_bgr: np.ndarray) -> torch.Tensor:
    """Resize and ImageNet-normalize a BGR frame to [1, 3, 224, 224]."""
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (FRAME_WIDTH, FRAME_HEIGHT))
    norm = (resized.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(norm).permute(2, 0, 1).unsqueeze(0)


def _draw_hud_overlay(
    frame_bgr: np.ndarray,
    phase_label: str,
    cbd_state: CBDTrackState,
    clipper_alert: bool,
    font_scale: float = 0.5,
) -> np.ndarray:
    """Render CBD bounding box/landmarks, uncertainty warning, and phase HUD."""
    vis = frame_bgr.copy()
    if cbd_state.initialized:
        if cbd_state.status == "tracking" and cbd_state.bbox is not None:
            bx, by, bw, bh = cbd_state.bbox
            color = (0, 220, 120)
            cv2.rectangle(vis, (bx, by), (bx + bw, by + bh), color, 2)
            if cbd_state.center_xy is not None:
                cv2.circle(vis, cbd_state.center_xy, 4, color, -1)
            if cbd_state.landmarks:
                for lx, ly in cbd_state.landmarks:
                    cv2.circle(vis, (lx, ly), 2, (120, 255, 200), -1)
            cv2.putText(
                vis,
                f"CBD ({cbd_state.confidence:.2f})",
                (max(4, bx), max(16, by - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                color,
                1,
                cv2.LINE_AA,
            )
        elif cbd_state.status == "uncertain":
            warn_color = (0, 165, 255)
            cv2.putText(
                vis,
                f"CBD: UNCERTAIN ({cbd_state.confidence:.2f})",
                (8, vis.shape[0] - 12),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                warn_color,
                1,
                cv2.LINE_AA,
            )
        elif cbd_state.center_xy is not None:
            color = (0, 165, 255)
            cv2.circle(vis, cbd_state.center_xy, 14, color, 2)

    if clipper_alert:
        cv2.rectangle(vis, (2, 2), (vis.shape[1] - 3, vis.shape[0] - 3), (0, 0, 255), 3)

    cv2.putText(
        vis,
        phase_label,
        (8, 20 if font_scale <= 0.5 else 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        (240, 248, 255),
        1,
        cv2.LINE_AA,
    )
    return vis


def annotate_and_encode_jpeg(
    frame_bgr: np.ndarray,
    phase_label: str,
    cbd_state: CBDTrackState,
    clipper_alert: bool,
) -> str:
    """Draw CBD landmark overlay and safety status on frame and return base64 JPEG."""
    vis = _draw_hud_overlay(frame_bgr, phase_label, cbd_state, clipper_alert, font_scale=0.5)
    ok, buf = cv2.imencode(".jpg", vis, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
    if not ok:
        return ""
    return base64.b64encode(buf.tobytes()).decode("ascii")


def iter_video_frames_1fps(video_path: Path) -> Iterator[Tuple[int, np.ndarray]]:
    """Yield (second_idx, frame_bgr) sampled at 1 FPS from an MP4/AVI file."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 1.0
    step = max(1, int(round(fps)))
    raw_idx = 0
    sec_idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if raw_idx % step == 0:
                yield sec_idx, frame
                sec_idx += 1
            raw_idx += 1
    finally:
        cap.release()


def iter_live_capture_continuous(source: int | str = 0) -> Iterator[Tuple[int, np.ndarray]]:
    """Yield (frame_idx, frame_bgr) at maximum native capture-card/camera FPS."""
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open live capture source: {source}")
    frame_idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            yield frame_idx, frame
            frame_idx += 1
    finally:
        cap.release()


def iter_video_frames_continuous(video_path: Path) -> Iterator[Tuple[int, int, float, np.ndarray]]:
    """Yield (raw_idx, sec_idx, fps, frame_bgr) at native video FPS for continuous playback."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    if fps <= 1.0:
        fps = 24.0
    step = max(1, int(round(fps)))
    raw_idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            sec_idx = raw_idx // step
            yield raw_idx, sec_idx, float(fps), frame
            raw_idx += 1
    finally:
        cap.release()


def encode_mjpeg_frame(
    frame_bgr: np.ndarray,
    phase_label: str,
    cbd_state: CBDTrackState,
    clipper_alert: bool,
) -> bytes:
    """Annotate frame with HUD overlay and encode as raw JPEG bytes for MJPEG streaming."""
    vis = _draw_hud_overlay(frame_bgr, phase_label, cbd_state, clipper_alert, font_scale=0.55)
    ok, buf = cv2.imencode(".jpg", vis, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
    return buf.tobytes() if ok else b""
