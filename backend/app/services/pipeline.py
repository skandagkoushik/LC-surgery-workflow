"""Live 1 FPS surgical safety pipeline orchestrating AI inference, rules, and WebSockets."""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any, Dict, List, Optional, Set

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from fastapi import WebSocket

from app.config import CHOLEC80_PHASES, CHOLEC80_TOOLS, TECNO_CHECKPOINT_PATH
from app.datasets.cholec80_loader import SurgicalCase, discover_cases
from app.models.cbd_tracker import CBDOriginTracker, CBDTrackState
from app.models.feature_extractor import ResNet50ToolEncoder
from app.models.tecno_tcn import PhaseAntiFlickerSmoother, TeCNOCausalTCN
from app.services.event_store import EventStore
from app.services.rules_engine import SafetyRulesEngine
from app.services.video_ingest import (
    annotate_and_encode_jpeg,
    encode_mjpeg_frame,
    iter_live_capture_continuous,
    iter_video_frames_1fps,
    iter_video_frames_continuous,
    preprocess_for_resnet,
)

logger = logging.getLogger(__name__)


class SurgicalSafetyPipeline:
    """Stateful singleton managing model inference, rules evaluation, and live streaming."""

    def __init__(self) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        ckpt = None
        if TECNO_CHECKPOINT_PATH.exists():
            ckpt = torch.load(TECNO_CHECKPOINT_PATH, map_location=self.device, weights_only=True)
        arch = ckpt.get("arch", "resnet50") if ckpt else "resnet50"
        num_stages = int(ckpt.get("num_stages", 2)) if ckpt else 2
        num_layers = int(ckpt.get("num_layers", 4)) if ckpt else 4
        f_maps = int(ckpt.get("f_maps", 64)) if ckpt else 64

        self.encoder = ResNet50ToolEncoder(
            pretrained=(ckpt is None),
            arch=arch,
        ).to(self.device)
        self.tecno = TeCNOCausalTCN(
            in_dim=self.encoder.embed_dim,
            num_classes=len(CHOLEC80_PHASES),
            num_stages=num_stages,
            num_layers=num_layers,
            f_maps=f_maps,
        ).to(self.device)
        self._has_cvs_head: bool = False
        self._load_checkpoint(ckpt)
        self.encoder.eval()
        self.tecno.eval()

        self.rules = SafetyRulesEngine()
        self.events = EventStore()
        self.cbd_tracker = CBDOriginTracker()
        self.phase_smoother = PhaseAntiFlickerSmoother(
            window_size=5,
            min_votes=3,
            hysteresis_margin=0.08,
            ema_alpha=0.65,
        )

        self.clients: Set[WebSocket] = set()
        self._stream_task: Optional[asyncio.Task[None]] = None
        self._stop_event = asyncio.Event()
        self.running: bool = False
        self.current_case_id: Optional[str] = None
        self.current_frame_idx: int = 0
        self.playback_speed: float = 1.0
        self._feature_history: List[torch.Tensor] = []
        self._ema_probs: Optional[torch.Tensor] = None
        self._active_phase_id_for_timer: str = CHOLEC80_PHASES[0]["id"]
        self._active_phase_entry_frame: int = 0
        self._last_visual_cues: Dict[str, float] = {}
        self._last_cvs_scores: Optional[Dict[str, float]] = None
        self.latest_mjpeg_bytes: bytes = b""
        self._frame_seq: int = 0
        self._frame_event = asyncio.Event()
        self._last_cbd_state = CBDTrackState(False, None, 0.0, 0.0, "uninitialized", None)

        self.latest_state: Dict[str, Any] = self._empty_state()

    def _load_checkpoint(self, ckpt: Optional[Dict[str, Any]] = None) -> None:
        if ckpt is None and TECNO_CHECKPOINT_PATH.exists():
            ckpt = torch.load(TECNO_CHECKPOINT_PATH, map_location=self.device, weights_only=True)
        if ckpt is not None:
            if "backbone" in ckpt:
                self.encoder.backbone.load_state_dict(ckpt["backbone"])
            self.encoder.tool_head.load_state_dict(ckpt["tool_head"])
            if "cvs_head" in ckpt:
                self.encoder.cvs_head.load_state_dict(ckpt["cvs_head"])
                self._has_cvs_head = True
            if "anatomy_head" in ckpt:
                self.encoder.anatomy_head.load_state_dict(ckpt["anatomy_head"])
            self.tecno.load_state_dict(ckpt["tecno"])
            logger.info(
                "Loaded fine-tuned %s + TeCNO checkpoint from %s",
                ckpt.get("arch", "resnet50"),
                TECNO_CHECKPOINT_PATH,
            )
        else:
            logger.warning("Checkpoint not found at %s; using uninitialized weights.", TECNO_CHECKPOINT_PATH)

    @staticmethod
    def _format_cbd_payload(cbd_state: CBDTrackState) -> Dict[str, Any]:
        return {
            "initialized": cbd_state.initialized,
            "status": cbd_state.status,
            "confidence": cbd_state.confidence,
            "bbox": cbd_state.bbox,
            "center_xy": cbd_state.center_xy,
            "displacement_px": cbd_state.displacement_px,
            "polygon": cbd_state.polygon,
            "landmarks": cbd_state.landmarks,
            "reference_clarity": cbd_state.reference_clarity,
            "anchor_locked": cbd_state.anchor_locked,
            "warning": cbd_state.warning,
        }

    @staticmethod
    def _extract_frame_cvs_cues(frame_bgr: np.ndarray) -> Dict[str, float]:
        """Compute lightweight visual CVS cues from the laparoscopic frame."""
        h, w = frame_bgr.shape[:2]
        hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)

        # 1) Hepatocystic triangle clearance ROI (central-lower Calot window)
        calot_hsv = hsv[int(h * 0.35) : int(h * 0.80), int(w * 0.25) : int(w * 0.75)]
        calot_gray = gray[int(h * 0.35) : int(h * 0.80), int(w * 0.25) : int(w * 0.75)]
        if calot_hsv.size > 0:
            # Dense yellow adipose tissue has hue ~15..35 and higher saturation
            hue = calot_hsv[:, :, 0]
            sat = calot_hsv[:, :, 1]
            fat_mask = (hue >= 12) & (hue <= 38) & (sat >= 85)
            fat_free = 1.0 - float(fat_mask.mean())
            window_contrast = min(1.0, float(calot_gray.std()) / 42.0)
            triangle_clearance = float(np.clip(0.55 * fat_free + 0.45 * window_contrast, 0.0, 1.0))
        else:
            triangle_clearance = 0.0

        # 2) Cystic plate separation ROI (upper-central gallbladder-liver bed)
        plate_gray = gray[int(h * 0.18) : int(h * 0.55), int(w * 0.28) : int(w * 0.72)]
        if plate_gray.size > 0:
            edges = cv2.Canny(plate_gray, 40, 120)
            edge_density = min(1.0, float((edges > 0).mean()) / 0.14)
            grad_y = np.abs(cv2.Sobel(plate_gray, cv2.CV_32F, 0, 1, ksize=3)).mean()
            sep_strength = min(1.0, float(grad_y) / 22.0)
            cystic_plate_separation = float(np.clip(0.5 * edge_density + 0.5 * sep_strength, 0.0, 1.0))
        else:
            cystic_plate_separation = 0.0

        # 3) Two-structures-only signal in Calot pedicle band (1D smoothed edge profile)
        band_gray = gray[int(h * 0.42) : int(h * 0.76), int(w * 0.30) : int(w * 0.70)]
        if band_gray.size > 0:
            gx = np.abs(cv2.Sobel(band_gray, cv2.CV_32F, 1, 0, ksize=3))
            col_profile = gx.mean(axis=0)
            if len(col_profile) >= 7:
                kernel = np.ones(7, dtype=np.float32) / 7.0
                col_profile = np.convolve(col_profile, kernel, mode="same")
            thresh = float(col_profile.mean() + 0.5 * col_profile.std())
            # Count distinct peak clusters across horizontal scan
            above = col_profile > thresh
            transitions = int(np.sum((~above[:-1]) & above[1:])) + (1 if above[0] else 0)
            # Peak score when ~2..4 vertical wall edges (2 tubular structures) appear
            if transitions in (2, 3, 4):
                structure_match = 0.85
            elif transitions in (1, 5):
                structure_match = 0.50
            else:
                structure_match = 0.25
            profile_contrast = min(1.0, float(col_profile.max()) / 30.0)
            two_structures_score = float(np.clip(0.65 * structure_match + 0.35 * profile_contrast, 0.0, 1.0))
        else:
            two_structures_score = 0.0

        return {
            "triangle_clearance": round(triangle_clearance, 3),
            "cystic_plate_separation": round(cystic_plate_separation, 3),
            "two_structures_score": round(two_structures_score, 3),
        }

    def _empty_state(self) -> Dict[str, Any]:
        eval_state = self.rules.evaluate("P1", [])
        cbd_payload = self._format_cbd_payload(
            CBDTrackState(False, None, 0.0, 0.0, "uninitialized", None)
        )
        return {
            "running": False,
            "case_id": None,
            "frame_idx": 0,
            "total_frames": 0,
            "predicted_phase": CHOLEC80_PHASES[0],
            "active_phase": CHOLEC80_PHASES[0],
            "current_phase": CHOLEC80_PHASES[0],
            "phase_auto_evaluated": True,
            "phase_confidence": 0.0,
            "phase_elapsed_seconds": 0.0,
            "phase_probabilities": {p["id"]: 0.0 for p in CHOLEC80_PHASES},
            "detected_tools": [],
            "tool_probabilities": {t: 0.0 for t in CHOLEC80_TOOLS},
            "cbd_track": cbd_payload,
            "cbd_tracking": cbd_payload,
            "automated_cvs": eval_state["automated_cvs"],
            "rules": eval_state,
            "latency_ms": 0.0,
            "frame_jpeg": "",
            "phases_catalog": self.rules.pack.get("phases", CHOLEC80_PHASES),
            "pack_name": self.rules.pack.get("name", "Laparoscopic Cholecystectomy"),
        }

    def get_case(self, case_id: str) -> Optional[SurgicalCase]:
        for c in discover_cases():
            if c.case_id == case_id:
                return c
        return None

    def reset_temporal_state(self) -> None:
        self.rules.reset_case_state()
        self.cbd_tracker.reset()
        self.phase_smoother.reset()
        self._feature_history.clear()
        self._ema_probs = None
        self._active_phase_id_for_timer = CHOLEC80_PHASES[0]["id"]
        self._active_phase_entry_frame = 0
        self._last_visual_cues = {}
        self._last_cvs_scores = None

    async def start_case(self, case_id: str, speed: float = 1.0) -> Dict[str, Any]:
        await self.stop()
        case = self.get_case(case_id)
        if case is None:
            raise ValueError(f"Unknown case_id: {case_id}")

        self.reset_temporal_state()
        self.current_case_id = case_id
        self.current_frame_idx = 0
        self.playback_speed = 0.0 if speed <= 0 else max(0.25, min(10.0, speed))
        self._stop_event.clear()
        self.running = True
        self.events.log(case_id, 0, "P1", "case_started", actor="system", details={"speed": self.playback_speed})

        self._stream_task = asyncio.create_task(self._run_case_loop(case))
        return {"status": "started", "case_id": case_id, "speed": self.playback_speed}

    async def start_live_camera(self, source: int | str = 0) -> Dict[str, Any]:
        await self.stop()
        self.reset_temporal_state()
        case_id = f"live_capture_{source}"
        self.current_case_id = case_id
        self.current_frame_idx = 0
        self.playback_speed = 1.0
        self._stop_event.clear()
        self.running = True
        self.events.log(case_id, 0, "P1", "live_capture_started", actor="system", details={"source": str(source)})
        self._stream_task = asyncio.create_task(self._run_live_capture_loop(source, case_id))
        return {"status": "started", "case_id": case_id}

    async def _run_live_capture_loop(self, source: int | str, case_id: str) -> None:
        last_ai_ts = 0.0
        sec_idx = 0
        try:
            for _, frame in iter_live_capture_continuous(source):
                if self._stop_event.is_set():
                    break
                now = time.monotonic()
                if now - last_ai_ts >= 1.0:
                    last_ai_ts = now
                    self.process_frame(frame, sec_idx, total_frames=0)
                    sec_idx += 1
                    await self.broadcast_state()

                active_phase = self.latest_state["active_phase"]
                clipper_alert = bool(self.latest_state["rules"]["clipper_alert_active"])
                self.latest_mjpeg_bytes = encode_mjpeg_frame(
                    frame,
                    f"{active_phase['id']} {active_phase['name']}",
                    self._last_cbd_state,
                    clipper_alert,
                )
                self._frame_seq += 1
                self._frame_event.set()
                await asyncio.sleep(0)
        except Exception as exc:
            logger.exception("Live capture error: %s", exc)
        finally:
            self.running = False
            self.latest_state["running"] = False
            await self.broadcast_state()

    async def stop(self) -> None:
        if self._stream_task is not None and not self._stream_task.done():
            self._stop_event.set()
            try:
                await asyncio.wait_for(self._stream_task, timeout=2.0)
            except asyncio.TimeoutError:
                self._stream_task.cancel()
        self.running = False
        self.latest_state["running"] = False
        await self.broadcast_state()

    @torch.no_grad()
    def process_frame(self, frame_bgr: Any, frame_idx: int, total_frames: int = 0) -> Dict[str, Any]:
        """Run 1 FPS inference (ResNet-50 + TeCNO Causal TCN + CBD tracker + Rules)."""
        t0 = time.perf_counter()
        if self._ema_probs is None:
            self.phase_smoother.reset()
            self._active_phase_entry_frame = frame_idx

        tensor = preprocess_for_resnet(frame_bgr).to(self.device)
        feats, tool_logits = self.encoder(tensor)
        self._feature_history.append(feats.squeeze(0))

        # Keep causal window up to 60 past frames
        if len(self._feature_history) > 60:
            self._feature_history.pop(0)

        seq = torch.stack(self._feature_history, dim=0).unsqueeze(0).permute(0, 2, 1)  # [1, D, T]
        phase_logits = self.tecno(seq)[-1][:, :, -1]  # [1, C] at current causal step t
        probs = F.softmax(phase_logits, dim=-1).squeeze(0)

        # Anti-flicker sliding-window majority-vote + hysteresis smoothing
        pred_idx, pred_conf, ema_probs, _ = self.phase_smoother.update(probs, frame_idx)
        self._ema_probs = ema_probs
        pred_phase = CHOLEC80_PHASES[pred_idx]

        tool_probs = torch.sigmoid(tool_logits).squeeze(0)
        detected_tools = [
            CHOLEC80_TOOLS[i] for i, p in enumerate(tool_probs.tolist()) if p >= 0.5
        ]
        phase_probabilities = {
            CHOLEC80_PHASES[i]["id"]: round(float(ema_probs[i].item()), 3)
            for i in range(len(CHOLEC80_PHASES))
        }
        tool_probabilities = {
            CHOLEC80_TOOLS[i]: round(float(tool_probs[i].item()), 3)
            for i in range(len(CHOLEC80_TOOLS))
        }

        # Resolve effective phase for CBD tracking before rules evaluation
        effective_phase_id = self.rules.manual_phase_override or pred_phase["id"]
        effective_phase = next(
            (p for p in self.rules.pack.get("phases", CHOLEC80_PHASES) if p["id"] == effective_phase_id),
            pred_phase,
        )

        # CBD origin tracking (3D reference + 2D temporal memory)
        cbd_state = self.cbd_tracker.update(frame_bgr, effective_phase["index"])
        self._last_cbd_state = cbd_state
        cbd_payload = self._format_cbd_payload(cbd_state)

        # Automated CVS + Rules evaluation
        visual_cues = self._extract_frame_cvs_cues(frame_bgr)
        self._last_visual_cues = visual_cues
        frame_signals: Dict[str, Any] = {
            "frame_visual_cues": visual_cues,
            "phase_probabilities": phase_probabilities,
            "tool_probabilities": tool_probabilities,
            "cbd_track": cbd_payload,
        }
        if self._has_cvs_head:
            cvs_probs = torch.sigmoid(self.encoder.forward_cvs(feats)).squeeze(0).tolist()
            frame_signals["cvs_scores"] = {
                "cvs_1": round(float(cvs_probs[0]), 3),
                "cvs_2": round(float(cvs_probs[1]), 3),
                "cvs_3": round(float(cvs_probs[2]), 3),
            }
        self._last_cvs_scores = frame_signals.get("cvs_scores")
        rules_state = self.rules.evaluate(
            pred_phase["id"],
            detected_tools,
            frame_signals=frame_signals,
        )
        active_phase_id = rules_state["active_phase_id"]
        active_phase = next(
            (p for p in self.rules.pack.get("phases", CHOLEC80_PHASES) if p["id"] == active_phase_id),
            pred_phase,
        )

        if rules_state["phase_changed"] or active_phase_id != self._active_phase_id_for_timer:
            self._active_phase_id_for_timer = active_phase_id
            self._active_phase_entry_frame = frame_idx
        phase_elapsed_seconds = round(max(0.0, float(frame_idx - self._active_phase_entry_frame)), 2)

        case_id = self.current_case_id or "live_feed"
        if rules_state["phase_changed"]:
            self.events.log(
                case_id,
                frame_idx,
                active_phase_id,
                "phase_transition",
                actor="model" if not rules_state["manual_override_active"] else "surgeon",
                details={"confidence": pred_conf, "tools": detected_tools},
            )
        if rules_state["newly_triggered_alert"]:
            self.events.log(
                case_id,
                frame_idx,
                active_phase_id,
                "safety_alert_triggered",
                actor="rules_engine",
                details={"alert": "clipper_safety_alert", "tools": detected_tools},
            )
        if rules_state.get("newly_auto_verified_cvs"):
            self.events.log(
                case_id,
                frame_idx,
                active_phase_id,
                "automated_cvs_verified",
                actor="automated_cvs",
                details={"criteria_ids": rules_state["newly_auto_verified_cvs"]},
            )

        frame_jpeg = annotate_and_encode_jpeg(
            frame_bgr,
            f"{active_phase['id']} {active_phase['name']}",
            cbd_state,
            rules_state["clipper_alert_active"],
        )
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        self.current_frame_idx = frame_idx
        self.latest_state = {
            "running": self.running,
            "case_id": case_id,
            "frame_idx": frame_idx,
            "total_frames": total_frames,
            "predicted_phase": pred_phase,
            "active_phase": active_phase,
            "current_phase": active_phase,
            "phase_auto_evaluated": not rules_state["manual_override_active"],
            "phase_confidence": pred_conf,
            "phase_elapsed_seconds": phase_elapsed_seconds,
            "phase_probabilities": phase_probabilities,
            "detected_tools": detected_tools,
            "tool_probabilities": tool_probabilities,
            "cbd_track": cbd_payload,
            "cbd_tracking": cbd_payload,
            "automated_cvs": rules_state["automated_cvs"],
            "rules": rules_state,
            "latency_ms": latency_ms,
            "frame_jpeg": frame_jpeg,
            "phases_catalog": self.rules.pack.get("phases", CHOLEC80_PHASES),
            "pack_name": self.rules.pack.get("name", "Laparoscopic Cholecystectomy"),
        }
        return self.latest_state

    async def _run_case_loop(self, case: SurgicalCase) -> None:
        total_frames = len(case.phase_labels)
        last_sec = -1
        try:
            for _, sec_idx, fps, frame in iter_video_frames_continuous(case.video_path):
                if self._stop_event.is_set():
                    break
                if sec_idx != last_sec:
                    last_sec = sec_idx
                    self.process_frame(frame, sec_idx, total_frames=total_frames)
                    await self.broadcast_state()

                active_phase = self.latest_state["active_phase"]
                clipper_alert = bool(self.latest_state["rules"]["clipper_alert_active"])
                self.latest_mjpeg_bytes = encode_mjpeg_frame(
                    frame,
                    f"{active_phase['id']} {active_phase['name']}",
                    self._last_cbd_state,
                    clipper_alert,
                )
                self._frame_seq += 1
                self._frame_event.set()
                if self.playback_speed > 0:
                    await asyncio.sleep(1.0 / (fps * self.playback_speed))
                else:
                    await asyncio.sleep(0)
        except Exception as exc:
            logger.exception("Error in live pipeline loop: %s", exc)
        finally:
            self.running = False
            self.latest_state["running"] = False
            self.events.log(
                case.case_id,
                self.current_frame_idx,
                self.latest_state["active_phase"]["id"],
                "case_completed",
                actor="system",
            )
            await self.broadcast_state()

    async def mjpeg_generator(self):
        """Yield continuous MJPEG frames at maximum native FPS as soon as each frame arrives."""
        last_sent_seq = -1
        while True:
            if self.latest_mjpeg_bytes and self._frame_seq != last_sent_seq:
                last_sent_seq = self._frame_seq
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n"
                    + self.latest_mjpeg_bytes
                    + b"\r\n"
                )
            else:
                self._frame_event.clear()
                try:
                    await asyncio.wait_for(self._frame_event.wait(), timeout=0.5)
                except asyncio.TimeoutError:
                    pass

    async def broadcast_state(self) -> None:
        if not self.clients:
            return
        dead: List[WebSocket] = []
        for ws in list(self.clients):
            try:
                await ws.send_json(self.latest_state)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.clients.discard(ws)

    def refresh_rules_in_state(self) -> Dict[str, Any]:
        pred_id = self.latest_state["predicted_phase"]["id"]
        tools = self.latest_state["detected_tools"]
        frame_signals = (
            {
                "frame_visual_cues": self._last_visual_cues,
                "phase_probabilities": self.latest_state.get("phase_probabilities", {}),
                "tool_probabilities": self.latest_state.get("tool_probabilities", {}),
                "cbd_track": self.latest_state.get("cbd_tracking", {}),
                **({"cvs_scores": self._last_cvs_scores} if self._last_cvs_scores else {}),
            }
            if self._last_visual_cues
            else None
        )
        rules_state = self.rules.evaluate(pred_id, tools, frame_signals=frame_signals, advance_frame=False)
        self.latest_state["rules"] = rules_state
        self.latest_state["automated_cvs"] = rules_state["automated_cvs"]
        active_id = rules_state["active_phase_id"]
        active_phase = next(
            (p for p in self.rules.pack.get("phases", CHOLEC80_PHASES) if p["id"] == active_id),
            self.latest_state["predicted_phase"],
        )
        self.latest_state["active_phase"] = active_phase
        self.latest_state["current_phase"] = active_phase
        if active_id != self._active_phase_id_for_timer:
            self._active_phase_id_for_timer = active_id
            self._active_phase_entry_frame = self.current_frame_idx
        self.latest_state["phase_elapsed_seconds"] = round(
            max(0.0, float(self.current_frame_idx - self._active_phase_entry_frame)),
            2,
        )
        return self.latest_state
