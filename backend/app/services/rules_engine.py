"""Configurable JSON procedure-pack rules engine for phase-triggered safety gates."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.config import DEFAULT_PROCEDURE_PACK, PROCEDURE_PACKS_DIR


class SafetyRulesEngine:
    """Evaluates phase + tool + frame signals against a hospital-editable procedure pack."""

    CVS_AUTO_THRESHOLD = 0.65
    CVS_EMA_ALPHA = 0.55

    def __init__(self, pack_id: str = DEFAULT_PROCEDURE_PACK, packs_dir: Path = PROCEDURE_PACKS_DIR) -> None:
        self.packs_dir = packs_dir
        self.pack_id = pack_id
        self.pack = self._load_pack(pack_id)
        self.reset_case_state()

    def _load_pack(self, pack_id: str) -> Dict[str, Any]:
        path = self.packs_dir / f"{pack_id}.json"
        if not path.exists():
            raise FileNotFoundError(f"Procedure pack not found: {path}")
        return json.loads(path.read_text(encoding="utf-8"))

    def list_packs(self) -> List[Dict[str, str]]:
        packs = []
        for p in sorted(self.packs_dir.glob("*.json")):
            data = json.loads(p.read_text(encoding="utf-8"))
            packs.append({"pack_id": data["pack_id"], "name": data["name"], "version": data.get("version", "1.0")})
        return packs

    def update_pack(self, pack_id: str, new_data: Dict[str, Any]) -> Dict[str, Any]:
        path = self.packs_dir / f"{pack_id}.json"
        path.write_text(json.dumps(new_data, indent=2), encoding="utf-8")
        if pack_id == self.pack_id:
            self.pack = new_data
            self.reset_case_state()
        return new_data

    def select_pack(self, pack_id: str) -> Dict[str, Any]:
        self.pack_id = pack_id
        self.pack = self._load_pack(pack_id)
        self.reset_case_state()
        return self.pack

    def reset_case_state(self) -> None:
        self.cvs_status: Dict[str, bool] = {
            c["id"]: False for c in self.pack.get("cvs_criteria", [])
        }
        self.cvs_source: Dict[str, str] = {
            c["id"]: "pending" for c in self.pack.get("cvs_criteria", [])
        }
        self.closure_counts: Dict[str, bool] = {
            c["id"]: False for c in self.pack.get("closure_count_items", [])
        }
        self.manual_phase_override: Optional[str] = None
        self.alert_dismissed: bool = False
        self.alert_overridden: bool = False
        self.alert_override_reason: Optional[str] = None
        self.checklist_overridden: bool = False
        self.checklist_override_reason: Optional[str] = None
        self.clipper_alert_active: bool = False
        self.last_phase_id: Optional[str] = None
        self._auto_cvs_ema: Dict[str, float] = {}
        self._dissection_frames: int = 0
        self._last_automated_cvs: Dict[str, Any] = self._build_automated_cvs_payload({})

    @property
    def cvs_confirmed(self) -> bool:
        return bool(self.cvs_status) and all(self.cvs_status.values())

    @property
    def closure_counts_confirmed(self) -> bool:
        return bool(self.closure_counts) and all(self.closure_counts.values())

    def set_cvs_criterion(self, criterion_id: str, confirmed: bool) -> None:
        if criterion_id in self.cvs_status:
            self.cvs_status[criterion_id] = confirmed
            self.cvs_source[criterion_id] = "manual"
        if self.cvs_confirmed:
            self.clipper_alert_active = False

    def confirm_all_cvs(self) -> None:
        for k in self.cvs_status:
            self.cvs_status[k] = True
            self.cvs_source[k] = "manual"
        self.clipper_alert_active = False

    def set_closure_count(self, item_id: str, confirmed: bool) -> None:
        if item_id in self.closure_counts:
            self.closure_counts[item_id] = confirmed

    def confirm_all_counts(self) -> None:
        for k in self.closure_counts:
            self.closure_counts[k] = True

    def dismiss_or_override_alert(self, action: str, reason: Optional[str] = None) -> None:
        if action == "dismiss":
            self.alert_dismissed = True
            self.clipper_alert_active = False
        elif action == "override":
            self.alert_overridden = True
            self.alert_override_reason = reason or "Surgeon clinical override"
            self.clipper_alert_active = False

    def set_manual_phase_override(self, phase_id: Optional[str]) -> None:
        self.manual_phase_override = phase_id

    def _build_automated_cvs_payload(self, scores: Dict[str, float]) -> Dict[str, Any]:
        criteria_meta = self.pack.get("cvs_criteria", [])
        criteria_out: Dict[str, Dict[str, Any]] = {}
        flat_out: Dict[str, Any] = {}
        conf_values: List[float] = []

        for c in criteria_meta:
            cid = c["id"]
            conf = round(float(max(0.0, min(1.0, scores.get(cid, 0.0)))), 3)
            met = conf >= self.CVS_AUTO_THRESHOLD
            entry = {
                "id": cid,
                "label": c.get("label", cid),
                "short": c.get("short", cid),
                "met": met,
                "confidence": conf,
            }
            criteria_out[cid] = entry
            flat_out[cid] = {"met": met, "confidence": conf}
            conf_values.append(conf)

        all_met = bool(criteria_out) and all(v["met"] for v in criteria_out.values())
        overall_conf = round(sum(conf_values) / max(1, len(conf_values)), 3)
        return {
            "criteria": criteria_out,
            **flat_out,
            "all_met": all_met,
            "overall_confidence": overall_conf,
            "threshold": self.CVS_AUTO_THRESHOLD,
        }

    def evaluate_automated_cvs(
        self,
        active_phase_id: str,
        detected_tools: List[str],
        frame_signals: Optional[Dict[str, Any]] = None,
        advance_frame: bool = True,
    ) -> Dict[str, Any]:
        """Automatically evaluate the 3 CVS criteria from frame and model signals."""
        signals = frame_signals or {}
        visual_cues = signals.get("frame_visual_cues") or {}
        phase_probs = signals.get("phase_probabilities") or {}
        tool_probs = signals.get("tool_probabilities") or {}
        cbd_track = signals.get("cbd_track") or {}
        explicit_scores = signals.get("cvs_scores") or {}

        if advance_frame and active_phase_id in ("P2", "P3"):
            self._dissection_frames += 1

        # Prior from phase progression (P1 has no CVS dissection yet)
        p2_p3_prob = float(phase_probs.get("P2", 0.0)) + float(phase_probs.get("P3", 0.0))
        if active_phase_id == "P1":
            phase_gate = 0.12
        elif active_phase_id == "P2":
            phase_gate = max(0.45, min(1.0, 0.45 + 0.55 * p2_p3_prob))
        elif active_phase_id == "P3":
            phase_gate = max(0.55, min(1.0, 0.55 + 0.45 * p2_p3_prob))
        else:
            phase_gate = 0.50

        # Tool signals
        grasper_p = max(float(tool_probs.get("Grasper", 0.0)), 1.0 if "Grasper" in detected_tools else 0.0)
        dissect_p = max(
            float(tool_probs.get("Hook", 0.0)),
            float(tool_probs.get("Bipolar", 0.0)),
            1.0 if ("Hook" in detected_tools or "Bipolar" in detected_tools) else 0.0,
        )
        progress_boost = min(0.20, self._dissection_frames * 0.025)

        # CBD tracking signal
        cbd_status = str(cbd_track.get("status", "uninitialized"))
        cbd_conf = float(cbd_track.get("confidence", 0.0))
        cbd_support = cbd_conf if cbd_status == "tracking" else 0.20 * cbd_conf

        # Visual cues computed from frame_bgr
        c1_visual = float(visual_cues.get("triangle_clearance", 0.0))
        c2_visual = float(visual_cues.get("cystic_plate_separation", 0.0))
        c3_visual = float(visual_cues.get("two_structures_score", 0.0))

        # Raw scores per criterion
        raw_c1 = (
            float(explicit_scores["cvs_1"])
            if "cvs_1" in explicit_scores
            else phase_gate * (0.48 * c1_visual + 0.27 * dissect_p + 0.15 * cbd_support + progress_boost)
        )
        raw_c2 = (
            float(explicit_scores["cvs_2"])
            if "cvs_2" in explicit_scores
            else phase_gate * (0.45 * c2_visual + 0.25 * grasper_p + 0.20 * dissect_p + progress_boost)
        )
        raw_c3 = (
            float(explicit_scores["cvs_3"])
            if "cvs_3" in explicit_scores
            else phase_gate * (0.58 * c3_visual + 0.25 * cbd_support + 0.10 * grasper_p + min(0.12, progress_boost))
        )
        if cbd_status == "uncertain" and "cvs_3" not in explicit_scores:
            raw_c3 *= 0.88

        raw_map = {"cvs_1": raw_c1, "cvs_2": raw_c2, "cvs_3": raw_c3}
        smoothed_scores: Dict[str, float] = {}
        for c in self.pack.get("cvs_criteria", []):
            cid = c["id"]
            raw_val = float(max(0.0, min(1.0, explicit_scores.get(cid, raw_map.get(cid, 0.0)))))
            if not signals:
                # Without frame/model signals, keep automated scores near zero
                smoothed_scores[cid] = 0.0
                self._auto_cvs_ema.pop(cid, None)
            else:
                prev = self._auto_cvs_ema.get(cid, raw_val)
                ema_val = self.CVS_EMA_ALPHA * raw_val + (1.0 - self.CVS_EMA_ALPHA) * prev
                self._auto_cvs_ema[cid] = ema_val
                smoothed_scores[cid] = ema_val

        self._last_automated_cvs = self._build_automated_cvs_payload(smoothed_scores)
        return self._last_automated_cvs

    def get_unverified_checklist_items(self, checklist_type: str = "auto") -> List[Dict[str, Any]]:
        """Return currently unverified checklist items (manual false and/or auto unmet)."""
        unverified: List[Dict[str, Any]] = []
        active_phase = self.manual_phase_override or self.last_phase_id or "P1"
        auto_criteria = self._last_automated_cvs.get("criteria", {})

        include_cvs = checklist_type == "cvs" or (
            checklist_type == "auto" and (active_phase in ("P2", "P3") or not self.cvs_confirmed)
        )
        include_closure = checklist_type == "closure" or (
            checklist_type == "auto" and active_phase == "P7" and not self.closure_counts_confirmed
        )

        if include_cvs:
            for c in self.pack.get("cvs_criteria", []):
                cid = c["id"]
                manual_ok = bool(self.cvs_status.get(cid, False))
                auto_entry = auto_criteria.get(cid, {})
                auto_ok = bool(auto_entry.get("met", False))
                if not manual_ok:
                    unverified.append(
                        {
                            "id": cid,
                            "checklist": "cvs",
                            "label": c.get("label", cid),
                            "manual_confirmed": manual_ok,
                            "automated_met": auto_ok,
                            "automated_confidence": auto_entry.get("confidence", 0.0),
                        }
                    )

        if include_closure:
            for item in self.pack.get("closure_count_items", []):
                iid = item["id"]
                manual_ok = bool(self.closure_counts.get(iid, False))
                if not manual_ok:
                    unverified.append(
                        {
                            "id": iid,
                            "checklist": "closure_count",
                            "label": item.get("label", iid),
                            "manual_confirmed": manual_ok,
                            "automated_met": False,
                            "automated_confidence": 0.0,
                        }
                    )
        return unverified

    def override_checklist(
        self,
        checklist_type: str = "auto",
        reason: Optional[str] = None,
        bypassed_items: Optional[List[Any]] = None,
    ) -> Dict[str, Any]:
        """Record a surgeon checklist override and return the bypassed items summary."""
        unverified = self.get_unverified_checklist_items(checklist_type=checklist_type)
        if bypassed_items:
            # Normalize caller-supplied IDs or dicts while preserving metadata when known
            by_id = {item["id"]: item for item in unverified}
            resolved: List[Dict[str, Any]] = []
            for entry in bypassed_items:
                if isinstance(entry, dict) and "id" in entry:
                    cid = entry["id"]
                    resolved.append({**by_id.get(cid, {}), **entry})
                else:
                    cid = str(entry)
                    resolved.append(by_id.get(cid, {"id": cid, "label": cid, "manual_confirmed": False}))
        else:
            resolved = unverified

        self.checklist_overridden = True
        self.checklist_override_reason = reason or "Surgeon clinical checklist override"
        if checklist_type in ("cvs", "auto"):
            self.dismiss_or_override_alert("override", reason=self.checklist_override_reason)

        return {
            "checklist_type": checklist_type,
            "reason": self.checklist_override_reason,
            "bypassed_items": resolved,
        }

    def evaluate(
        self,
        predicted_phase_id: str,
        detected_tools: List[str],
        frame_signals: Optional[Dict[str, Any]] = None,
        advance_frame: bool = True,
    ) -> Dict[str, Any]:
        """Evaluate active safety gates, automated CVS, & alerts for the current surgical state."""
        active_phase_id = self.manual_phase_override or predicted_phase_id
        phase_changed = active_phase_id != self.last_phase_id
        self.last_phase_id = active_phase_id

        automated_cvs = self.evaluate_automated_cvs(
            active_phase_id,
            detected_tools,
            frame_signals=frame_signals,
            advance_frame=advance_frame,
        )

        newly_auto_verified_cvs: List[str] = []
        if frame_signals is not None:
            for cid, entry in automated_cvs.get("criteria", {}).items():
                if self.cvs_source.get(cid) != "manual" and entry.get("met") and not self.cvs_status.get(cid, False):
                    self.cvs_status[cid] = True
                    self.cvs_source[cid] = "auto"
                    newly_auto_verified_cvs.append(cid)

        show_cvs_checklist = (active_phase_id == "P2") or (
            active_phase_id == "P3" and not self.cvs_confirmed
        )
        show_closure_reminder = active_phase_id == "P7" and not self.closure_counts_confirmed

        # Clipper safety alert: triggered if Clipper seen (or P3 entered) while CVS unconfirmed
        clipper_present = "Clipper" in detected_tools
        clipper_risk = clipper_present or active_phase_id == "P3"
        newly_triggered_alert = False

        if clipper_risk and not self.cvs_confirmed and not self.alert_dismissed and not self.alert_overridden:
            if not self.clipper_alert_active:
                newly_triggered_alert = True
            self.clipper_alert_active = True
        elif self.cvs_confirmed:
            self.clipper_alert_active = False

        return {
            "active_phase_id": active_phase_id,
            "predicted_phase_id": predicted_phase_id,
            "manual_override_active": self.manual_phase_override is not None,
            "phase_changed": phase_changed,
            "cvs_confirmed": self.cvs_confirmed,
            "cvs_status": dict(self.cvs_status),
            "cvs_source": dict(self.cvs_source),
            "cvs_criteria": self.pack.get("cvs_criteria", []),
            "automated_cvs": automated_cvs,
            "newly_auto_verified_cvs": newly_auto_verified_cvs,
            "show_cvs_checklist": show_cvs_checklist,
            "clipper_alert_active": self.clipper_alert_active,
            "newly_triggered_alert": newly_triggered_alert,
            "alert_dismissed": self.alert_dismissed,
            "alert_overridden": self.alert_overridden,
            "alert_override_reason": self.alert_override_reason,
            "checklist_overridden": self.checklist_overridden,
            "checklist_override_reason": self.checklist_override_reason,
            "show_closure_reminder": show_closure_reminder,
            "closure_counts": dict(self.closure_counts),
            "closure_count_items": self.pack.get("closure_count_items", []),
            "closure_counts_confirmed": self.closure_counts_confirmed,
            "advisory_notice": self.pack.get("advisory_notice", ""),
        }

