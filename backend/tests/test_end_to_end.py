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
from app.models.tecno_tcn import TeCNOCausalTCN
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


def test_fastapi_endpoints() -> None:
    async def _run() -> None:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            r_health = await client.get("/api/health")
            assert r_health.status_code == 200

            r_cases = await client.get("/api/cases")
            assert len(r_cases.json()["cases"]) >= 6

            r_packs = await client.get("/api/packs")
            assert r_packs.json()["active_pack_id"] == "laparoscopic_cholecystectomy"

            r_cvs = await client.post("/api/action/cvs", json={"confirm_all": True})
            assert r_cvs.status_code == 200
            assert r_cvs.json()["rules"]["cvs_confirmed"] is True

            r_events = await client.get("/api/events")
            assert r_events.status_code == 200
            assert len(r_events.json()["events"]) >= 1

    asyncio.run(_run())


if __name__ == "__main__":
    test_datasets_discovered()
    test_tecno_strict_causality()
    test_rules_engine_cvs_and_clipper_gate()
    test_event_store_sqlite_and_jsonl(Path(".pytest_tmp"))
    test_fastapi_endpoints()
    print("ALL 5 END-TO-END TESTS PASSED!")
