"""Common Bile Duct (CBD) Origin Tracking (Proposed Enhancement).

Initializes a visual reference from the clearest dissection view, tracks 2D
landmarks via Lucas-Kanade optical flow across frames, flags suspected
movement or loss of visibility, and surfaces uncertainty if occluded.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np


@dataclass
class CBDTrackState:
    initialized: bool
    center_xy: Optional[Tuple[int, int]]
    displacement_px: float
    confidence: float
    status: str  # "uninitialized" | "tracking" | "uncertain" | "occluded"
    warning: Optional[str]


class CBDOriginTracker:
    """2D optical-flow landmark tracker for the Common Bile Duct region."""

    def __init__(self) -> None:
        self.prev_gray: Optional[np.ndarray] = None
        self.points: Optional[np.ndarray] = None
        self.origin_center: Optional[Tuple[float, float]] = None
        self.current_center: Optional[Tuple[float, float]] = None

    def reset(self) -> None:
        self.prev_gray = None
        self.points = None
        self.origin_center = None
        self.current_center = None

    def initialize(self, frame_bgr: np.ndarray, roi_center: Optional[Tuple[int, int]] = None) -> None:
        """Initialize landmark keypoints around the CBD origin region."""
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape
        cx, cy = roi_center or (int(w * 0.49), int(h * 0.72))
        mask = np.zeros_like(gray)
        cv2.circle(mask, (cx, cy), max(24, min(h, w) // 8), 255, -1)

        pts = cv2.goodFeaturesToTrack(gray, maxCorners=16, qualityLevel=0.05, minDistance=5, mask=mask)
        if pts is None or len(pts) < 3:
            # Fallback grid around the CBD anatomical zone
            pts = np.array(
                [[[cx + dx, cy + dy]] for dx in (-8, 0, 8) for dy in (-8, 0, 8)],
                dtype=np.float32,
            )
        self.prev_gray = gray
        self.points = pts
        mean_xy = pts.reshape(-1, 2).mean(axis=0)
        self.origin_center = (float(mean_xy[0]), float(mean_xy[1]))
        self.current_center = self.origin_center

    def update(self, frame_bgr: np.ndarray, active_phase_idx: int) -> CBDTrackState:
        """Update 2D CBD landmark track on the latest frame."""
        if active_phase_idx < 1:
            return CBDTrackState(
                initialized=False,
                center_xy=None,
                displacement_px=0.0,
                confidence=0.0,
                status="uninitialized",
                warning=None,
            )

        if self.prev_gray is None or self.points is None:
            self.initialize(frame_bgr)
            assert self.current_center is not None
            return CBDTrackState(
                initialized=True,
                center_xy=(int(self.current_center[0]), int(self.current_center[1])),
                displacement_px=0.0,
                confidence=0.92,
                status="tracking",
                warning=None,
            )

        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        next_pts, st, _ = cv2.calcOpticalFlowPyrLK(
            self.prev_gray,
            gray,
            self.points,
            None,
            winSize=(15, 15),
            maxLevel=2,
        )

        if next_pts is None or st is None:
            return CBDTrackState(
                initialized=True,
                center_xy=None,
                displacement_px=0.0,
                confidence=0.15,
                status="occluded",
                warning="CBD landmark visibility lost — verify anatomy visually.",
            )

        good_new = next_pts[st == 1]
        total = max(1, len(self.points))
        track_ratio = len(good_new) / total

        if len(good_new) < 2 or track_ratio < 0.35:
            self.prev_gray = gray
            return CBDTrackState(
                initialized=True,
                center_xy=(
                    (int(self.current_center[0]), int(self.current_center[1]))
                    if self.current_center
                    else None
                ),
                displacement_px=0.0,
                confidence=round(float(track_ratio), 2),
                status="occluded",
                warning="CBD landmarks occluded or out of view — uncertainty high.",
            )

        mean_xy = good_new.mean(axis=0)
        self.current_center = (float(mean_xy[0]), float(mean_xy[1]))
        self.prev_gray = gray
        self.points = good_new.reshape(-1, 1, 2)

        assert self.origin_center is not None
        disp = float(
            np.hypot(
                self.current_center[0] - self.origin_center[0],
                self.current_center[1] - self.origin_center[1],
            )
        )
        conf = round(min(0.98, max(0.35, track_ratio)), 2)
        status = "tracking"
        warning = None
        if disp > 28.0:
            status = "uncertain"
            warning = f"Suspected CBD landmark shift ({disp:.1f} px) — re-verify origin."

        return CBDTrackState(
            initialized=True,
            center_xy=(int(self.current_center[0]), int(self.current_center[1])),
            displacement_px=round(disp, 1),
            confidence=conf,
            status=status,
            warning=warning,
        )
