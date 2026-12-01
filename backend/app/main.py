"""FastAPI + WebSocket backend for Alpha Phase-Aware Surgical Safety Assistant."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, File, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from app.config import DATA_DIR, EVAL_METRICS_PATH, ROOT_DIR
from app.datasets.cholec80_loader import discover_cases
from app.services.pipeline import SurgicalSafetyPipeline

app = FastAPI(
    title="Alpha — Phase-Aware Surgical Safety Assistant",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

pipeline = SurgicalSafetyPipeline()
STATIC_INDEX = Path(__file__).resolve().parent / "static" / "index.html"
FRONTEND_DIST = ROOT_DIR / "frontend" / "dist"
if (FRONTEND_DIST / "assets").exists():
    app.mount("/assets", StaticFiles(directory=str(FRONTEND_DIST / "assets")), name="assets")


class StreamStartRequest(BaseModel):
    case_id: str
    speed: float = 1.0


class CameraStartRequest(BaseModel):
    device_index: int = 0
    stream_url: Optional[str] = None


class CVSActionRequest(BaseModel):
    criterion_id: Optional[str] = None
    confirmed: bool = True
    confirm_all: bool = False
    actor: str = "surgeon"


class AlertActionRequest(BaseModel):
    action: str  # "dismiss" | "override"
    reason: Optional[str] = None
    actor: str = "surgeon"


class ClosureCountRequest(BaseModel):
    item_id: Optional[str] = None
    confirmed: bool = True
    confirm_all: bool = False
    actor: str = "circulating_nurse"


class PhaseOverrideRequest(BaseModel):
    phase_id: Optional[str] = None  # None clears manual override
    actor: str = "surgeon"


class ChecklistOverrideRequest(BaseModel):
    checklist_type: str = "auto"  # "cvs" | "closure" | "auto"
    reason: Optional[str] = None
    bypassed_items: Optional[List[Any]] = None
    actor: str = "surgeon"


async def _handle_checklist_override(
    checklist_type: str = "auto",
    reason: Optional[str] = None,
    bypassed_items: Optional[List[Any]] = None,
    actor: str = "surgeon",
) -> Dict[str, Any]:
    override_summary = pipeline.rules.override_checklist(
        checklist_type=checklist_type,
        reason=reason,
        bypassed_items=bypassed_items,
    )
    state = pipeline.refresh_rules_in_state()
    current_phase = state.get("current_phase") or state["active_phase"]
    audit_record = pipeline.events.log_checklist_override(
        case_id=pipeline.current_case_id or "manual",
        frame_idx=pipeline.current_frame_idx,
        current_phase=current_phase,
        bypassed_items=override_summary["bypassed_items"],
        actor=actor,
        reason=override_summary["reason"],
        checklist_type=override_summary["checklist_type"],
    )
    await pipeline.broadcast_state()
    return {"state": state, "audit_record": audit_record, "override": override_summary}


@app.get("/api/health")
def health() -> Dict[str, Any]:
    return {
        "status": "ok",
        "running": pipeline.running,
        "case_id": pipeline.current_case_id,
        "pack_id": pipeline.rules.pack_id,
    }


@app.get("/api/cases")
def list_cases() -> Dict[str, Any]:
    cases = discover_cases()
    return {
        "cases": [
            {
                "case_id": c.case_id,
                "dataset": c.dataset,
                "split": c.split,
                "num_frames": len(c.phase_labels),
                "has_cvs": bool(c.cvs_frames),
            }
            for c in cases
        ]
    }


@app.post("/api/stream/start")
async def start_stream(req: StreamStartRequest) -> Dict[str, Any]:
    try:
        return await pipeline.start_case(req.case_id, speed=req.speed)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/api/stream/start_camera")
async def start_camera(req: CameraStartRequest) -> Dict[str, Any]:
    source: int | str = req.stream_url if req.stream_url else req.device_index
    return await pipeline.start_live_camera(source)


@app.post("/api/stream/upload")
async def upload_video(file: UploadFile = File(...)) -> Dict[str, Any]:
    upload_dir = DATA_DIR / "uploaded" / "videos"
    upload_dir.mkdir(parents=True, exist_ok=True)
    safe_name = Path(file.filename or "uploaded_case.mp4").name
    dest = upload_dir / safe_name
    dest.write_bytes(await file.read())
    case_id = dest.stem
    return {"status": "uploaded", "case_id": case_id}


@app.post("/api/stream/stop")
async def stop_stream() -> Dict[str, str]:
    await pipeline.stop()
    return {"status": "stopped"}


@app.get("/api/stream/mjpeg")
async def stream_mjpeg() -> StreamingResponse:
    return StreamingResponse(
        pipeline.mjpeg_generator(),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


@app.get("/api/state")
def get_state() -> Dict[str, Any]:
    return pipeline.latest_state


@app.post("/api/action/cvs")
async def action_cvs(req: CVSActionRequest) -> Dict[str, Any]:
    if req.confirm_all:
        pipeline.rules.confirm_all_cvs()
    elif req.criterion_id:
        pipeline.rules.set_cvs_criterion(req.criterion_id, req.confirmed)
    else:
        raise HTTPException(status_code=400, detail="Provide criterion_id or confirm_all=true")

    state = pipeline.refresh_rules_in_state()
    pipeline.events.log(
        pipeline.current_case_id or "manual",
        pipeline.current_frame_idx,
        state["active_phase"]["id"],
        "cvs_confirmation",
        actor=req.actor,
        details={"criterion_id": req.criterion_id, "confirm_all": req.confirm_all, "cvs_confirmed": state["rules"]["cvs_confirmed"]},
    )
    await pipeline.broadcast_state()
    return state


@app.post("/api/action/alert")
async def action_alert(req: AlertActionRequest) -> Dict[str, Any]:
    if req.action not in ("dismiss", "override"):
        raise HTTPException(status_code=400, detail="action must be 'dismiss' or 'override'")
    if req.action == "override":
        result = await _handle_checklist_override(
            checklist_type="cvs",
            reason=req.reason,
            actor=req.actor,
        )
        return result["state"]

    pipeline.rules.dismiss_or_override_alert(req.action, reason=req.reason)
    state = pipeline.refresh_rules_in_state()
    pipeline.events.log(
        pipeline.current_case_id or "manual",
        pipeline.current_frame_idx,
        state["active_phase"]["id"],
        f"alert_{req.action}",
        actor=req.actor,
        details={"reason": req.reason},
    )
    await pipeline.broadcast_state()
    return state


@app.post("/api/action/checklist_override")
async def action_checklist_override(req: ChecklistOverrideRequest) -> Dict[str, Any]:
    result = await _handle_checklist_override(
        checklist_type=req.checklist_type,
        reason=req.reason,
        bypassed_items=req.bypassed_items,
        actor=req.actor,
    )
    return {
        "event_type": "CHECKLIST_OVERRIDDEN",
        "audit_record": result["audit_record"],
        "override": result["override"],
        "state": result["state"],
        "rules": result["state"]["rules"],
    }


@app.post("/api/action/closure_count")
async def action_closure_count(req: ClosureCountRequest) -> Dict[str, Any]:
    if req.confirm_all:
        pipeline.rules.confirm_all_counts()
    elif req.item_id:
        pipeline.rules.set_closure_count(req.item_id, req.confirmed)
    else:
        raise HTTPException(status_code=400, detail="Provide item_id or confirm_all=true")

    state = pipeline.refresh_rules_in_state()
    pipeline.events.log(
        pipeline.current_case_id or "manual",
        pipeline.current_frame_idx,
        state["active_phase"]["id"],
        "closure_count_update",
        actor=req.actor,
        details={"item_id": req.item_id, "confirm_all": req.confirm_all, "all_confirmed": state["rules"]["closure_counts_confirmed"]},
    )
    await pipeline.broadcast_state()
    return state


@app.post("/api/action/phase_override")
async def action_phase_override(req: PhaseOverrideRequest) -> Dict[str, Any]:
    pipeline.rules.set_manual_phase_override(req.phase_id)
    state = pipeline.refresh_rules_in_state()
    pipeline.events.log(
        pipeline.current_case_id or "manual",
        pipeline.current_frame_idx,
        state["active_phase"]["id"],
        "manual_phase_override",
        actor=req.actor,
        details={"override_phase_id": req.phase_id},
    )
    await pipeline.broadcast_state()
    return state


@app.get("/api/events")
def list_events(case_id: Optional[str] = None, limit: int = 100) -> Dict[str, Any]:
    return {"events": pipeline.events.list_events(case_id=case_id, limit=limit)}


@app.get("/api/audit/overrides")
def list_checklist_overrides(case_id: Optional[str] = None, limit: int = 100) -> Dict[str, Any]:
    return {"overrides": pipeline.events.list_override_events(case_id=case_id, limit=limit)}


@app.get("/api/packs")
def list_packs() -> Dict[str, Any]:
    return {
        "active_pack_id": pipeline.rules.pack_id,
        "active_pack": pipeline.rules.pack,
        "packs": pipeline.rules.list_packs(),
    }


@app.post("/api/packs/{pack_id}/select")
async def select_pack(pack_id: str) -> Dict[str, Any]:
    try:
        pack = pipeline.rules.select_pack(pack_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    state = pipeline.refresh_rules_in_state()
    await pipeline.broadcast_state()
    return {"active_pack_id": pack_id, "pack": pack, "state": state}


@app.put("/api/packs/{pack_id}")
async def update_pack(pack_id: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    updated = pipeline.rules.update_pack(pack_id, payload)
    pipeline.refresh_rules_in_state()
    await pipeline.broadcast_state()
    return {"status": "updated", "pack": updated}


@app.get("/api/evaluation")
def get_evaluation() -> Dict[str, Any]:
    if not EVAL_METRICS_PATH.exists():
        return {"available": False}
    data = json.loads(EVAL_METRICS_PATH.read_text(encoding="utf-8"))
    data["available"] = True
    return data


@app.websocket("/ws/live")
async def websocket_live(ws: WebSocket) -> None:
    await ws.accept()
    pipeline.clients.add(ws)
    try:
        await ws.send_json(pipeline.latest_state)
        while True:
            raw_msg = await ws.receive_text()
            try:
                msg = json.loads(raw_msg)
            except json.JSONDecodeError:
                continue
            if not isinstance(msg, dict):
                continue

            ev_name = msg.get("event") or msg.get("event_type") or msg.get("type")
            if ev_name == "CHECKLIST_OVERRIDDEN":
                result = await _handle_checklist_override(
                    checklist_type=str(msg.get("checklist_type", "auto")),
                    reason=msg.get("reason"),
                    bypassed_items=msg.get("bypassed_items"),
                    actor=str(msg.get("actor", "surgeon")),
                )
                await ws.send_json(
                    {
                        "event": "CHECKLIST_OVERRIDDEN_ACK",
                        "audit_record": result["audit_record"],
                        "override": result["override"],
                    }
                )
    except WebSocketDisconnect:
        pipeline.clients.discard(ws)
    except Exception:
        pipeline.clients.discard(ws)


@app.get("/")
def serve_root() -> Any:
    dist_index = FRONTEND_DIST / "index.html"
    if dist_index.exists():
        return FileResponse(dist_index)
    if STATIC_INDEX.exists():
        return FileResponse(STATIC_INDEX)
    return HTMLResponse("<h1>Alpha Surgical Safety Backend Running</h1><p>Start the React.js frontend on port 5173.</p>")
