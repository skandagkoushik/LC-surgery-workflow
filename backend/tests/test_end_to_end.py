"""End-to-end pytest suite for Alpha Surgical Safety Assistant."""

from __future__ import annotations

import torch
import asyncio
import sys
from pathlib import Path

import httpx

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.datasets.cholec80_loader import discover_cases
from app.main import app
from app.models.cbd_tracker import CBDOriginTracker
from app.models.tecno_tcn import PhaseAntiFlickerSmoother, TeCNOCausalTCN
from app.services.event_store import EventStore
from app.services.rules_engine import SafetyRulesEngine


def test_datasets_discovered() -> None:
    cases = discover_cases()
    assert len(cases) >= 15
    ids = {c.case_id for c in cases}
    assert "endoscapes_vid153" in ids
    assert "endoscapes_vid131" in ids


def test_tecno_strict_causality() -> None:
    model = TeCNOCausalTCN(in_dim=32, num_classes=7, num_stages=2, num_layers=3, f_maps=16)
    model.eval()
    x1 = torch.randn(1, 32, 10)
    x2 = x1.clone()
    x2[:, :, 6:] += 50.0  # Perturb future frames t >= 6
    with torch.no_grad():
        y1 = model(x1)[-1]
        y2 = model(x2)[-1]
    assert torch.allclose(y1[:, :, :6], y2[:, :, :6], atol=1e-5)


def test_rules_engine_cvs_and_clipper_gate() -> None:
    rules = SafetyRulesEngine()
    # In P2 dissection, CVS checklist must show
    s_p2 = rules.evaluate("P2", ["Grasper", "Hook"])
    assert s_p2["show_cvs_checklist"] is True
    assert s_p2["clipper_alert_active"] is False

    # Clipper appears before CVS confirmed -> critical alert triggers
    s_alert = rules.evaluate("P2", ["Grasper", "Clipper"])
    assert s_alert["clipper_alert_active"] is True
    assert s_alert["newly_triggered_alert"] is True

    # Confirming all 3 CVS criteria clears alert
    rules.confirm_all_cvs()
    s_safe = rules.evaluate("P3", ["Grasper", "Clipper"])
    assert s_safe["cvs_confirmed"] is True
    assert s_safe["clipper_alert_active"] is False

    # In P7 retraction, closure count reminder appears until confirmed
    s_p7 = rules.evaluate("P7", ["Grasper"])
    assert s_p7["show_closure_reminder"] is True
    rules.confirm_all_counts()
    s_p7_done = rules.evaluate("P7", ["Grasper"])
    assert s_p7_done["show_closure_reminder"] is False


def test_event_store_sqlite_and_jsonl(tmp_path: Path) -> None:
    db = tmp_path / "events.db"
    jsonl = tmp_path / "events.jsonl"
    store = EventStore(db_path=db, jsonl_path=jsonl)
    rec = store.log("video06", 10, "P2", "cvs_confirmation", actor="surgeon", details={"ok": True})
    assert rec["id"] == 1
    rows = store.list_events(case_id="video06")
    assert len(rows) == 1
    assert rows[0]["event_type"] == "cvs_confirmation"
    assert jsonl.exists()


def test_cbd_tracker_anchor_smoothing_and_uncertainty() -> None:
    import cv2
    import numpy as np

    tracker = CBDOriginTracker()
    rng = np.random.default_rng(7)
    base = rng.integers(50, 180, size=(224, 224, 3), dtype=np.uint8)
    # Draw distinct tubular anatomical textures in the CBD ROI
    cv2.line(base, (108, 110), (112, 185), (210, 225, 220), 6)
    cv2.line(base, (95, 130), (125, 165), (90, 130, 190), 3)

    # Uninitialized in P1
    s_p1 = tracker.update(base, active_phase_idx=0)
    assert s_p1.status == "uninitialized"
    assert s_p1.bbox is None

    # Initialized in P2
    s_init = tracker.update(base, active_phase_idx=1)
    assert s_init.initialized is True
    assert s_init.status == "tracking"
    assert s_init.bbox is not None and len(s_init.bbox) == 4
    assert 0.0 <= s_init.confidence <= 1.0

    # Minor camera pan across 3 frames -> stays tracking smoothly
    for dx in (2, 4, 5):
        M = np.float32([[1, 0, dx], [0, 1, 1]])
        shifted = cv2.warpAffine(base, M, (224, 224))
        s_track = tracker.update(shifted, active_phase_idx=1)
        assert s_track.status == "tracking"
        assert s_track.bbox is not None and len(s_track.bbox) == 4
        assert s_track.confidence >= 0.55

    # Severe occlusion (dark frame) -> explicitly "uncertain" with warning, never guesses bbox
    occluded = np.zeros_like(base)
    s_occ = tracker.update(occluded, active_phase_idx=1)
    assert s_occ.status == "uncertain"
    assert s_occ.bbox is None
    assert s_occ.warning is not None


def test_phase_anti_flicker_smoothing_and_elapsed() -> None:
    smoother = PhaseAntiFlickerSmoother(window_size=5, min_votes=3, hysteresis_margin=0.08, ema_alpha=0.8)
    p1 = torch.tensor([0.85, 0.15, 0.0, 0.0, 0.0, 0.0, 0.0])
    p2_weak = torch.tensor([0.46, 0.54, 0.0, 0.0, 0.0, 0.0, 0.0])
    p2_strong = torch.tensor([0.05, 0.90, 0.05, 0.0, 0.0, 0.0, 0.0])

    idx0, _, _, el0 = smoother.update(p1, frame_idx=0)
    idx1, _, _, el1 = smoother.update(p1, frame_idx=1)
    # Single-frame flicker to P2 should be suppressed
    idx2, _, _, el2 = smoother.update(p2_weak, frame_idx=2)
    assert idx0 == 0 and idx1 == 0 and idx2 == 0
    assert el2 == 2.0

    # Sustained P2 frames transition cleanly and reset elapsed seconds
    smoother.update(p2_strong, frame_idx=3)
    smoother.update(p2_strong, frame_idx=4)
    idx5, conf5, _, el5 = smoother.update(p2_strong, frame_idx=5)
    assert idx5 == 1
    assert conf5 > 0.7
    assert el5 <= 1.0


def test_automated_cvs_and_override_audit_log(tmp_path: Path) -> None:
    rules = SafetyRulesEngine()
    eval_state = rules.evaluate(
        "P2",
        ["Grasper", "Hook"],
        frame_signals={
            "frame_visual_cues": {
                "triangle_clearance": 0.92,
                "cystic_plate_separation": 0.88,
                "two_structures_score": 0.40,
            },
            "phase_probabilities": {"P2": 0.9, "P3": 0.05},
            "tool_probabilities": {"Grasper": 0.95, "Hook": 0.90},
            "cbd_track": {"status": "tracking", "confidence": 0.91},
        },
    )
    auto = eval_state["automated_cvs"]
    assert auto["cvs_1"]["met"] is True
    assert auto["cvs_1"]["confidence"] >= 0.65
    assert auto["cvs_3"]["met"] is False
    # Automated CVS checklist auto-checks verified criteria while keeping unmet ones unverified
    assert eval_state["cvs_status"]["cvs_1"] is True
    assert eval_state["cvs_source"]["cvs_1"] == "auto"
    assert eval_state["cvs_status"]["cvs_3"] is False

    store = EventStore(db_path=tmp_path / "events.db", jsonl_path=tmp_path / "events.jsonl")
    unverified = rules.get_unverified_checklist_items("cvs")
    assert len(unverified) == 1
    assert unverified[0]["id"] == "cvs_3"

    rec = store.log_checklist_override(
        case_id="case_test",
        frame_idx=42,
        current_phase={"id": "P3", "index": 2, "name": "Clipping and cutting"},
        bypassed_items=unverified,
        actor="surgeon",
        reason="Urgent clinical judgement",
    )
    assert rec["event_type"] == "CHECKLIST_OVERRIDDEN"
    assert "timestamp_iso" in rec and len(rec["timestamp_hms"]) == 8
    assert len(store.in_memory_log) == 1
    assert len(store.override_log) == 1
    assert store.json_path.exists()
    assert store.csv_path.exists()


def test_fastapi_endpoints(tmp_path: Path) -> None:
    from app.main import pipeline as app_pipeline

    orig_events = app_pipeline.events
    app_pipeline.events = EventStore(
        db_path=tmp_path / "events.db",
        jsonl_path=tmp_path / "events.jsonl",
    )

    async def _run() -> None:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            r_health = await client.get("/api/health")
            assert r_health.status_code == 200

            r_state = await client.get("/api/state")
            assert r_state.status_code == 200
            st = r_state.json()
            for key in (
                "current_phase",
                "phase_confidence",
                "phase_elapsed_seconds",
                "cbd_tracking",
                "automated_cvs",
            ):
                assert key in st

            r_cases = await client.get("/api/cases")
            assert len(r_cases.json()["cases"]) >= 6

            r_packs = await client.get("/api/packs")
            assert r_packs.json()["active_pack_id"] == "laparoscopic_cholecystectomy"

            r_override = await client.post(
                "/api/action/checklist_override",
                json={"checklist_type": "cvs", "reason": "Test override"},
            )
            assert r_override.status_code == 200
            assert r_override.json()["event_type"] == "CHECKLIST_OVERRIDDEN"
            assert len(r_override.json()["override"]["bypassed_items"]) == 3

            r_audit = await client.get("/api/audit/overrides")
            assert r_audit.status_code == 200
            assert len(r_audit.json()["overrides"]) >= 1

            r_cvs = await client.post("/api/action/cvs", json={"confirm_all": True})
            assert r_cvs.status_code == 200
            assert r_cvs.json()["rules"]["cvs_confirmed"] is True

            r_events = await client.get("/api/events")
            assert r_events.status_code == 200
            assert len(r_events.json()["events"]) >= 1

    try:
        asyncio.run(_run())
    finally:
        app_pipeline.events = orig_events
        app_pipeline.reset_temporal_state()


if __name__ == "__main__":
    test_datasets_discovered()
    test_tecno_strict_causality()
    test_rules_engine_cvs_and_clipper_gate()
    test_event_store_sqlite_and_jsonl(Path(".pytest_tmp"))
    test_cbd_tracker_anchor_smoothing_and_uncertainty()
    test_phase_anti_flicker_smoothing_and_elapsed()
    test_automated_cvs_and_override_audit_log(Path(".pytest_tmp"))
    test_fastapi_endpoints(Path(".pytest_tmp"))
    print("ALL 8 END-TO-END TESTS PASSED!")
