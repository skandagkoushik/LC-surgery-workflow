"""Common Bile Duct (CBD) Identification with 3D Reference Anchor & 2D Temporal Memory.

Initializes a reference anchor on the clearest initial dissection view (storing
spatial bounding box/polygon, ORB visual descriptors/keypoints, and anatomical
landmarks with relative scale/depth proxy). Tracks across subsequent frames via
bidirectional Lucas-Kanade optical flow + reference descriptor matching fused
over a sliding temporal window and EMA smoothing. Explicitly sets
``status = "uncertain"`` with a warning whenever tracking confidence drops
below threshold or the duct is occluded.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Deque, List, Optional, Tuple

import cv2
import numpy as np


@dataclass
class CBDTrackState:
    initialized: bool
    center_xy: Optional[Tuple[int, int]]
    displacement_px: float
    confidence: float
    status: str  # "uninitialized" | "tracking" | "uncertain"
    warning: Optional[str]
    bbox: Optional[List[int]] = None  # [x, y, w, h]
    polygon: Optional[List[List[int]]] = None
    landmarks: Optional[List[List[int]]] = None
    reference_clarity: float = 0.0
    anchor_locked: bool = False


class CBDOriginTracker:
    """3D-referenced & 2D-temporally-smoothed tracker for the Common Bile Duct."""

    CONFIDENCE_THRESHOLD = 0.55
    VISIBILITY_THRESHOLD = 0.25
    MAX_UNVERIFIED_DISPLACEMENT_PX = 42.0
    MAX_FRAME_JUMP_PX = 28.0
    EMA_BOX_ALPHA = 0.45
    EMA_CONF_ALPHA = 0.50
    WINDOW_SIZE = 5
    ANCHOR_REFINEMENT_WINDOW = 6

    def __init__(self) -> None:
        self._orb = cv2.ORB_create(nfeatures=160, scaleFactor=1.2, nlevels=4, edgeThreshold=11)
        self._matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
        self._clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
        self.reset()

    def reset(self) -> None:
        self.prev_gray: Optional[np.ndarray] = None
        self.points: Optional[np.ndarray] = None
        self.origin_center: Optional[Tuple[float, float]] = None
        self.current_center: Optional[Tuple[float, float]] = None

        # Reference anchor memory (clearest initial view)
        self.reference_clarity: float = 0.0
        self.reference_bbox: Optional[List[int]] = None
        self.reference_polygon: Optional[List[List[int]]] = None
        self.reference_landmarks: Optional[np.ndarray] = None  # shape [K, 2]
        self.reference_keypoints: List[cv2.KeyPoint] = []
        self.reference_descriptors: Optional[np.ndarray] = None
        self.reference_patch: Optional[np.ndarray] = None
        self.reference_scale_spread: float = 1.0
        self.frames_since_init: int = 0
        self.anchor_locked: bool = False

        # Temporal smoothing memory
        self._ema_bbox: Optional[np.ndarray] = None  # [x, y, w, h] float
        self._ema_confidence: Optional[float] = None
        self._bbox_window: Deque[np.ndarray] = deque(maxlen=self.WINDOW_SIZE)
        self._conf_window: Deque[float] = deque(maxlen=self.WINDOW_SIZE)

    @staticmethod
    def _default_roi(h: int, w: int, roi_center: Optional[Tuple[int, int]] = None) -> Tuple[int, int, int, int]:
        cx, cy = roi_center or (int(w * 0.49), int(h * 0.68))
        box_w = max(28, int(w * 0.16))
        box_h = max(24, int(h * 0.14))
        x = max(0, min(w - box_w, cx - box_w // 2))
        y = max(0, min(h - box_h, cy - box_h // 2))
        return x, y, box_w, box_h

    @staticmethod
    def _bbox_to_polygon(bbox: List[int]) -> List[List[int]]:
        x, y, bw, bh = bbox
        # Hexagonal anatomical duct envelope inside bbox
        return [
            [int(x + 0.15 * bw), int(y)],
            [int(x + 0.85 * bw), int(y)],
            [int(x + bw), int(y + 0.50 * bh)],
            [int(x + 0.85 * bw), int(y + bh)],
            [int(x + 0.15 * bw), int(y + bh)],
            [int(x), int(y + 0.50 * bh)],
        ]

    @staticmethod
    def _build_landmarks(cx: float, cy: float, bw: int, bh: int) -> np.ndarray:
        """Create 5 anatomical landmarks along CBD axis + lateral walls."""
        dx = max(4.0, bw * 0.25)
        dy = max(4.0, bh * 0.28)
        return np.array(
            [
                [cx, cy - dy],       # proximal duct
                [cx, cy],            # mid CBD origin
                [cx, cy + dy],       # distal duct
                [cx - dx, cy],       # medial border
                [cx + dx, cy],       # lateral border
            ],
            dtype=np.float32,
        )

    @staticmethod
    def _compute_view_clarity(gray: np.ndarray, roi: Tuple[int, int, int, int]) -> Tuple[float, float]:
        """Return (clarity_score [0..1], occlusion_free_visibility [0..1]) for the ROI."""
        x, y, bw, bh = roi
        h, w = gray.shape
        x0, y0 = max(0, x), max(0, y)
        x1, y1 = min(w, x + bw), min(h, y + bh)
        patch = gray[y0:y1, x0:x1]
        if patch.size == 0:
            return 0.0, 0.0

        mean_val = float(patch.mean())
        std_val = float(patch.std())
        lap_var = float(cv2.Laplacian(patch, cv2.CV_64F).var())
        gx = cv2.Sobel(patch, cv2.CV_64F, 1, 0, ksize=3)
        gy = cv2.Sobel(patch, cv2.CV_64F, 0, 1, ksize=3)
        grad_energy = float(np.sqrt(gx * gx + gy * gy).mean())

        # Detect severe glare washout or deep darkness / blood occlusion
        overexposed_frac = float((patch > 245).mean())
        underexposed_frac = float((patch < 18).mean())
        exposure_penalty = max(0.0, 1.0 - 1.6 * (overexposed_frac + underexposed_frac))

        # Low contrast + low gradient indicates smoke/fluid blur or flat occlusion
        contrast_score = min(1.0, std_val / 32.0)
        sharpness_score = min(1.0, lap_var / 140.0)
        edge_score = min(1.0, grad_energy / 24.0)

        visibility = float(np.clip(exposure_penalty * (0.55 * contrast_score + 0.45 * edge_score), 0.0, 1.0))
        clarity = float(np.clip(exposure_penalty * (0.45 * sharpness_score + 0.30 * contrast_score + 0.25 * edge_score), 0.0, 1.0))
        return clarity, visibility

    def _extract_flow_points(self, gray: np.ndarray, roi: Tuple[int, int, int, int]) -> np.ndarray:
        x, y, bw, bh = roi
        h, w = gray.shape
        mask = np.zeros_like(gray)
        cx, cy = x + bw // 2, y + bh // 2
        cv2.ellipse(mask, (cx, cy), (max(12, bw // 2), max(10, bh // 2)), 0, 0, 360, 255, -1)
        pts = cv2.goodFeaturesToTrack(gray, maxCorners=20, qualityLevel=0.04, minDistance=4, mask=mask)
        if pts is None or len(pts) < 4:
            # Deterministic anatomical grid fallback inside ROI
            step_x = max(4, bw // 4)
            step_y = max(4, bh // 4)
            pts = np.array(
                [
                    [[float(np.clip(cx + dx, 2, w - 3)), float(np.clip(cy + dy, 2, h - 3))]]
                    for dx in (-step_x, 0, step_x)
                    for dy in (-step_y, 0, step_y)
                ],
                dtype=np.float32,
            )
        return pts

    def _extract_orb_in_roi(
        self, gray: np.ndarray, roi: Tuple[int, int, int, int], margin: int = 16
    ) -> Tuple[List[cv2.KeyPoint], Optional[np.ndarray]]:
        h, w = gray.shape
        x, y, bw, bh = roi
        enhanced = self._clahe.apply(gray)
        mask = np.zeros_like(enhanced)
        x0, y0 = max(0, x - margin), max(0, y - margin)
        x1, y1 = min(w, x + bw + margin), min(h, y + bh + margin)
        mask[y0:y1, x0:x1] = 255
        kps, desc = self._orb.detectAndCompute(enhanced, mask)
        return list(kps or []), desc

    def _set_reference_anchor(
        self,
        gray: np.ndarray,
        roi: Tuple[int, int, int, int],
        clarity: float,
    ) -> None:
        x, y, bw, bh = roi
        cx = x + bw / 2.0
        cy = y + bh / 2.0
        pts = self._extract_flow_points(gray, roi)
        kps, desc = self._extract_orb_in_roi(gray, roi, margin=20)

        bbox = [int(x), int(y), int(bw), int(bh)]
        landmarks = self._build_landmarks(cx, cy, bw, bh)
        spread = float(np.std(landmarks, axis=0).mean())

        self.prev_gray = gray
        self.points = pts
        self.origin_center = (float(cx), float(cy))
        self.current_center = (float(cx), float(cy))

        self.reference_clarity = clarity
        self.reference_bbox = bbox
        self.reference_polygon = self._bbox_to_polygon(bbox)
        self.reference_landmarks = landmarks
        self.reference_keypoints = kps
        self.reference_descriptors = desc
        self.reference_patch = self._clahe.apply(gray[y : y + bh, x : x + bw].copy())
        self.reference_scale_spread = max(1.0, spread)
        self.frames_since_init = 0

        self._ema_bbox = np.array(bbox, dtype=np.float32)
        self._bbox_window.clear()
        self._bbox_window.append(np.array(bbox, dtype=np.float32))

    def initialize(self, frame_bgr: np.ndarray, roi_center: Optional[Tuple[int, int]] = None) -> None:
        """Initialize the CBD reference anchor on the clearest available view."""
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape
        roi = self._default_roi(h, w, roi_center)
        clarity, _ = self._compute_view_clarity(gray, roi)
        self._set_reference_anchor(gray, roi, clarity)
        self._ema_confidence = None
        self._conf_window.clear()

    def _match_reference_anchor(
        self, gray: np.ndarray, search_roi: Tuple[int, int, int, int]
    ) -> Tuple[Optional[Tuple[float, float]], float, float]:
        """Match current frame against stored reference ORB descriptors & multi-scale patch.

        Returns (estimated_center_xy, match_score [0..1], relative_scale).
        """
        if self.origin_center is None:
            return None, 0.0, 1.0

        best_orb_score = 0.0
        if self.reference_descriptors is not None and len(self.reference_keypoints) >= 3:
            for margin in (56, 140):
                kps_cur, desc_cur = self._extract_orb_in_roi(gray, search_roi, margin=margin)
                if desc_cur is None or len(kps_cur) < 3:
                    continue
                try:
                    knn = self._matcher.knnMatch(self.reference_descriptors, desc_cur, k=2)
                except cv2.error:
                    continue

                good_matches = []
                for pair in knn:
                    if len(pair) == 2:
                        m, n = pair
                        if m.distance < 0.80 * n.distance:
                            good_matches.append(m)
                    elif len(pair) == 1 and pair[0].distance < 52:
                        good_matches.append(pair[0])

                if len(good_matches) < 3:
                    best_orb_score = max(best_orb_score, len(good_matches) / 8.0)
                    continue

                src_pts = np.array([self.reference_keypoints[m.queryIdx].pt for m in good_matches], dtype=np.float32)
                dst_pts = np.array([kps_cur[m.trainIdx].pt for m in good_matches], dtype=np.float32)
                shifts = dst_pts - src_pts
                med_shift = np.median(shifts, axis=0)
                residuals = np.linalg.norm(shifts - med_shift, axis=1)
                inliers = residuals < 18.0
                inlier_count = int(inliers.sum())
                if inlier_count >= 3:
                    refined_shift = np.median(shifts[inliers], axis=0)
                    est_cx = float(self.origin_center[0] + refined_shift[0])
                    est_cy = float(self.origin_center[1] + refined_shift[1])
                    src_spread = float(np.std(src_pts[inliers], axis=0).mean()) + 1e-5
                    dst_spread = float(np.std(dst_pts[inliers], axis=0).mean()) + 1e-5
                    rel_scale = float(np.clip(dst_spread / src_spread, 0.5, 2.0))
                    match_ratio = min(1.0, inlier_count / max(5.0, len(self.reference_keypoints) * 0.35))
                    return (est_cx, est_cy), float(match_ratio), rel_scale

        # Multi-scale CLAHE template matching fallback for 1 FPS pans / lighting shifts
        if self.reference_patch is not None and self.reference_patch.size > 0:
            ph, pw = self.reference_patch.shape[:2]
            gh, gw = gray.shape[:2]
            sx, sy, sw, sh = search_roi
            pad = 120
            x0 = max(0, sx - pad)
            y0 = max(0, sy - pad)
            x1 = min(gw, sx + sw + pad)
            y1 = min(gh, sy + sh + pad)
            region = self._clahe.apply(gray[y0:y1, x0:x1])
            if float(region.std()) > 6.0:
                best_val = 0.0
                best_center: Optional[Tuple[float, float]] = None
                best_scale = 1.0
                for scale in (0.85, 1.0, 1.15):
                    tw = max(12, int(round(pw * scale)))
                    th = max(12, int(round(ph * scale)))
                    if region.shape[0] <= th or region.shape[1] <= tw:
                        continue
                    tmpl = (
                        self.reference_patch
                        if scale == 1.0
                        else cv2.resize(self.reference_patch, (tw, th))
                    )
                    res = cv2.matchTemplate(region, tmpl, cv2.TM_CCOEFF_NORMED)
                    _, max_val, _, max_loc = cv2.minMaxLoc(res)
                    if max_val > best_val:
                        best_val = float(max_val)
                        best_center = (
                            float(x0 + max_loc[0] + tw / 2.0),
                            float(y0 + max_loc[1] + th / 2.0),
                        )
                        best_scale = scale
                if best_val >= 0.45 and best_center is not None:
                    return best_center, float(min(1.0, best_val)), best_scale

        return None, best_orb_score, 1.0

    def _track_optical_flow(
        self, gray: np.ndarray
    ) -> Tuple[Optional[Tuple[float, float]], float, Optional[np.ndarray]]:
        """Forward-backward LK optical flow with outlier rejection."""
        if self.prev_gray is None or self.points is None or len(self.points) < 2:
            return None, 0.0, None

        next_pts, st_fwd, _ = cv2.calcOpticalFlowPyrLK(
            self.prev_gray,
            gray,
            self.points,
            None,
            winSize=(25, 25),
            maxLevel=3,
        )
        if next_pts is None or st_fwd is None:
            return None, 0.0, None

        back_pts, st_bwd, _ = cv2.calcOpticalFlowPyrLK(
            gray,
            self.prev_gray,
            next_pts,
            None,
            winSize=(25, 25),
            maxLevel=3,
        )
        if back_pts is None or st_bwd is None:
            return None, 0.0, None

        fb_err = np.linalg.norm(self.points.reshape(-1, 2) - back_pts.reshape(-1, 2), axis=1)
        valid = (st_fwd.reshape(-1) == 1) & (st_bwd.reshape(-1) == 1) & (fb_err < 2.5)
        total = max(1, len(self.points))

        good_prev = self.points.reshape(-1, 2)[valid]
        good_new = next_pts.reshape(-1, 2)[valid]
        if len(good_new) < 3:
            return None, float(len(good_new)) / total, None

        # Reject moving-tool outliers via median shift consistency
        deltas = good_new - good_prev
        med_delta = np.median(deltas, axis=0)
        dev = np.linalg.norm(deltas - med_delta, axis=1)
        inliers = dev < 8.0
        if int(inliers.sum()) >= 2:
            good_new = good_new[inliers]
            deltas = deltas[inliers]

        flow_ratio = min(1.0, float(len(good_new)) / total)
        if self.current_center is not None:
            shift = np.median(deltas, axis=0)
            est_center = (float(self.current_center[0] + shift[0]), float(self.current_center[1] + shift[1]))
        else:
            mean_xy = good_new.mean(axis=0)
            est_center = (float(mean_xy[0]), float(mean_xy[1]))

        return est_center, flow_ratio, good_new.reshape(-1, 1, 2)

    def _uncertain_state(
        self,
        confidence: float,
        displacement_px: float,
        warning: str,
    ) -> CBDTrackState:
        return CBDTrackState(
            initialized=True,
            center_xy=None,
            displacement_px=round(displacement_px, 1),
            confidence=round(float(np.clip(confidence, 0.0, 1.0)), 2),
            status="uncertain",
            warning=warning,
            bbox=None,
            polygon=None,
            landmarks=None,
            reference_clarity=round(self.reference_clarity, 2),
            anchor_locked=self.anchor_locked,
        )

    def update(self, frame_bgr: np.ndarray, active_phase_idx: int) -> CBDTrackState:
        """Update 3D-referenced / 2D-smoothed CBD tracking on the latest frame."""
        if active_phase_idx < 1:
            return CBDTrackState(
                initialized=False,
                center_xy=None,
                displacement_px=0.0,
                confidence=0.0,
                status="uninitialized",
                warning=None,
                bbox=None,
                polygon=None,
                landmarks=None,
                reference_clarity=0.0,
                anchor_locked=False,
            )

        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape

        # Initial anchor setup on clearest initial view
        if self.prev_gray is None or self.reference_bbox is None:
            roi = self._default_roi(h, w)
            clarity, visibility = self._compute_view_clarity(gray, roi)
            self._set_reference_anchor(gray, roi, clarity)
            init_conf = float(np.clip(0.50 + 0.40 * clarity + 0.10 * visibility, 0.0, 0.96))
            self._ema_confidence = init_conf
            self._conf_window.append(init_conf)

            if visibility < self.VISIBILITY_THRESHOLD or init_conf < self.CONFIDENCE_THRESHOLD:
                return self._uncertain_state(
                    init_conf,
                    0.0,
                    "Initial CBD view unclear or occluded — awaiting clearer anatomical view.",
                )

            assert self.current_center is not None and self.reference_landmarks is not None
            return CBDTrackState(
                initialized=True,
                center_xy=(int(round(self.current_center[0])), int(round(self.current_center[1]))),
                displacement_px=0.0,
                confidence=round(init_conf, 2),
                status="tracking",
                warning=None,
                bbox=list(self.reference_bbox),
                polygon=list(self.reference_polygon or []),
                landmarks=[[int(round(p[0])), int(round(p[1]))] for p in self.reference_landmarks],
                reference_clarity=round(self.reference_clarity, 2),
                anchor_locked=self.anchor_locked,
            )

        self.frames_since_init += 1
        ref_x, ref_y, ref_w, ref_h = self.reference_bbox
        cur_cx, cur_cy = self.current_center or self.origin_center or (w * 0.49, h * 0.68)
        search_roi = (
            int(np.clip(cur_cx - ref_w / 2.0, 0, max(0, w - ref_w))),
            int(np.clip(cur_cy - ref_h / 2.0, 0, max(0, h - ref_h))),
            ref_w,
            ref_h,
        )

        clarity, visibility = self._compute_view_clarity(gray, search_roi)

        # Upgrade reference anchor if a much clearer initial view appears early in dissection
        if not self.anchor_locked and self.frames_since_init <= self.ANCHOR_REFINEMENT_WINDOW:
            if clarity > max(0.35, self.reference_clarity * 1.25):
                self._set_reference_anchor(gray, search_roi, clarity)
            elif self.frames_since_init == self.ANCHOR_REFINEMENT_WINDOW or self.reference_clarity >= 0.65:
                self.anchor_locked = True

        flow_center, flow_ratio, good_new = self._track_optical_flow(gray)
        ref_center, ref_score, rel_scale = self._match_reference_anchor(gray, search_roi)

        # Fuse optical flow + reference descriptor match (only fuse ref_center when confident)
        if flow_center is not None and ref_center is not None and ref_score >= 0.35:
            fused_cx = 0.65 * flow_center[0] + 0.35 * ref_center[0]
            fused_cy = 0.65 * flow_center[1] + 0.35 * ref_center[1]
            candidate_center: Optional[Tuple[float, float]] = (fused_cx, fused_cy)
        elif flow_center is not None:
            candidate_center = flow_center
        elif ref_center is not None and ref_score >= 0.42:
            # Re-localize from 3D/2D reference descriptor memory after transient flow loss
            candidate_center = ref_center
        else:
            candidate_center = None

        # Only advance prev_gray on visible frames so transient occlusion frames don't poison LK flow
        if visibility >= self.VISIBILITY_THRESHOLD:
            self.prev_gray = gray

        # Check severe occlusion or complete loss of track
        if candidate_center is None or visibility < self.VISIBILITY_THRESHOLD:
            if visibility < self.VISIBILITY_THRESHOLD:
                self.points = None
            raw_conf = min(0.42, 0.35 * flow_ratio + 0.35 * ref_score + 0.30 * visibility)
            self._ema_confidence = (
                raw_conf
                if self._ema_confidence is None
                else self.EMA_CONF_ALPHA * raw_conf + (1.0 - self.EMA_CONF_ALPHA) * self._ema_confidence
            )
            self._conf_window.append(raw_conf)
            uncertain_conf = min(self._ema_confidence, self.CONFIDENCE_THRESHOLD - 0.05)
            return self._uncertain_state(
                uncertain_conf,
                0.0,
                "CBD occluded or visual landmarks lost — status uncertain, verify anatomy visually.",
            )

        # Anti-flicker / anti-false-switch jump guard
        step_jump = float(np.hypot(candidate_center[0] - cur_cx, candidate_center[1] - cur_cy))
        jump_penalty = 0.0
        if step_jump > self.MAX_FRAME_JUMP_PX and ref_score < 0.55:
            # Dampen sudden single-frame jump to avoid switching onto an adjacent structure
            scale = self.MAX_FRAME_JUMP_PX / step_jump
            candidate_center = (
                cur_cx + (candidate_center[0] - cur_cx) * scale,
                cur_cy + (candidate_center[1] - cur_cy) * scale,
            )
            jump_penalty = 0.25

        # Scale/depth consistency penalty (only when reference match is reliable)
        scale_penalty = 0.15 if (ref_score >= 0.35 and (rel_scale < 0.65 or rel_scale > 1.55)) else 0.0

        # Compute raw confidence [0.0, 1.0]
        vis_clarity = max(visibility, clarity)
        if flow_center is None and ref_center is not None:
            raw_conf = 0.65 * ref_score + 0.35 * vis_clarity
        elif self.reference_descriptors is not None and len(self.reference_keypoints) >= 4:
            fused_conf = 0.45 * flow_ratio + 0.30 * ref_score + 0.25 * vis_clarity
            flow_only_conf = 0.62 * flow_ratio + 0.33 * vis_clarity if flow_ratio >= 0.45 else 0.0
            raw_conf = max(fused_conf, flow_only_conf)
        else:
            # Low-texture / synthetic fallback frames without rich ORB keypoints
            raw_conf = 0.65 * flow_ratio + 0.35 * vis_clarity
        raw_conf = float(np.clip(raw_conf - jump_penalty - scale_penalty, 0.0, 0.98))

        self._conf_window.append(raw_conf)
        window_conf = float(np.mean(self._conf_window))
        if self._ema_confidence is None:
            self._ema_confidence = window_conf
        else:
            self._ema_confidence = (
                self.EMA_CONF_ALPHA * window_conf + (1.0 - self.EMA_CONF_ALPHA) * self._ema_confidence
            )
        smoothed_conf = float(np.clip(self._ema_confidence, 0.0, 1.0))

        # Compute candidate bbox [x, y, w, h] and smooth over sliding window + EMA
        bw = int(np.clip(round(ref_w * (0.7 + 0.3 * rel_scale)), max(20, int(w * 0.10)), int(w * 0.35)))
        bh = int(np.clip(round(ref_h * (0.7 + 0.3 * rel_scale)), max(18, int(h * 0.09)), int(h * 0.30)))
        bx = float(np.clip(candidate_center[0] - bw / 2.0, 0, max(0, w - bw)))
        by = float(np.clip(candidate_center[1] - bh / 2.0, 0, max(0, h - bh)))
        cand_box = np.array([bx, by, float(bw), float(bh)], dtype=np.float32)

        self._bbox_window.append(cand_box)
        med_box = np.median(np.stack(list(self._bbox_window), axis=0), axis=0)
        if self._ema_bbox is None:
            self._ema_bbox = med_box
        else:
            self._ema_bbox = self.EMA_BOX_ALPHA * med_box + (1.0 - self.EMA_BOX_ALPHA) * self._ema_bbox

        sx, sy, sw, sh = [int(round(v)) for v in self._ema_bbox]
        sx = max(0, min(w - max(1, sw), sx))
        sy = max(0, min(h - max(1, sh), sy))
        smoothed_bbox = [sx, sy, max(1, sw), max(1, sh)]

        smoothed_cx = sx + smoothed_bbox[2] / 2.0
        smoothed_cy = sy + smoothed_bbox[3] / 2.0
        self.current_center = (smoothed_cx, smoothed_cy)

        # Replenish LK keypoints when track is healthy or re-localized via reference anchor
        if good_new is not None and len(good_new) >= 8:
            self.points = good_new
        elif ref_center is not None or smoothed_conf >= self.CONFIDENCE_THRESHOLD:
            self.points = self._extract_flow_points(gray, tuple(smoothed_bbox))  # type: ignore[arg-type]

        assert self.origin_center is not None
        disp = float(
            np.hypot(
                smoothed_cx - self.origin_center[0],
                smoothed_cy - self.origin_center[1],
            )
        )

        # Never guess if confidence drops below threshold or unverified shift is excessive
        if smoothed_conf < self.CONFIDENCE_THRESHOLD:
            return self._uncertain_state(
                smoothed_conf,
                disp,
                f"CBD confidence dropped below threshold ({smoothed_conf:.2f} < {self.CONFIDENCE_THRESHOLD:.2f}) — verify anatomy visually.",
            )

        if disp > self.MAX_UNVERIFIED_DISPLACEMENT_PX and ref_score < 0.45:
            return self._uncertain_state(
                min(smoothed_conf, 0.49),
                disp,
                f"Suspected CBD landmark shift ({disp:.1f} px) without reference confirmation — verify origin.",
            )

        landmarks = self._build_landmarks(smoothed_cx, smoothed_cy, smoothed_bbox[2], smoothed_bbox[3])
        return CBDTrackState(
            initialized=True,
            center_xy=(int(round(smoothed_cx)), int(round(smoothed_cy))),
            displacement_px=round(disp, 1),
            confidence=round(smoothed_conf, 2),
            status="tracking",
            warning=None,
            bbox=smoothed_bbox,
            polygon=self._bbox_to_polygon(smoothed_bbox),
            landmarks=[[int(round(p[0])), int(round(p[1]))] for p in landmarks],
            reference_clarity=round(self.reference_clarity, 2),
            anchor_locked=self.anchor_locked,
        )

