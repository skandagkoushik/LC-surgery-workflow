"""Configurable JSON procedure-pack rules engine for phase-triggered safety gates."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.config import DEFAULT_PROCEDURE_PACK, PROCEDURE_PACKS_DIR


class SafetyRulesEngine:
    """Evaluates phase + tool state against a hospital-editable JSON procedure pack."""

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
        self.closure_counts: Dict[str, bool] = {
            c["id"]: False for c in self.pack.get("closure_count_items", [])
        }
        self.manual_phase_override: Optional[str] = None
        self.alert_dismissed: bool = False
        self.alert_overridden: bool = False
        self.alert_override_reason: Optional[str] = None
        self.clipper_alert_active: bool = False
        self.last_phase_id: Optional[str] = None

    @property
    def cvs_confirmed(self) -> bool:
        return bool(self.cvs_status) and all(self.cvs_status.values())

    @property
    def closure_counts_confirmed(self) -> bool:
        return bool(self.closure_counts) and all(self.closure_counts.values())

    def set_cvs_criterion(self, criterion_id: str, confirmed: bool) -> None:
        if criterion_id in self.cvs_status:
            self.cvs_status[criterion_id] = confirmed
        if self.cvs_confirmed:
            self.clipper_alert_active = False

    def confirm_all_cvs(self) -> None:
        for k in self.cvs_status:
            self.cvs_status[k] = True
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

    def evaluate(self, predicted_phase_id: str, detected_tools: List[str]) -> Dict[str, Any]:
        """Evaluate active safety gates & alerts for the current surgical state."""
        active_phase_id = self.manual_phase_override or predicted_phase_id
        phase_changed = active_phase_id != self.last_phase_id
        self.last_phase_id = active_phase_id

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
            "cvs_criteria": self.pack.get("cvs_criteria", []),
            "show_cvs_checklist": show_cvs_checklist,
            "clipper_alert_active": self.clipper_alert_active,
            "newly_triggered_alert": newly_triggered_alert,
            "alert_dismissed": self.alert_dismissed,
            "alert_overridden": self.alert_overridden,
            "alert_override_reason": self.alert_override_reason,
            "show_closure_reminder": show_closure_reminder,
            "closure_counts": dict(self.closure_counts),
            "closure_count_items": self.pack.get("closure_count_items", []),
            "closure_counts_confirmed": self.closure_counts_confirmed,
            "advisory_notice": self.pack.get("advisory_notice", ""),
        }
