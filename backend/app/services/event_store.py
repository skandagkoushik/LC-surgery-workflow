"""SQLite, in-memory, JSONL, JSON, and CSV timestamped event store for OR safety audit logs."""

from __future__ import annotations

import csv
import json
import sqlite3
from contextlib import closing
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.config import EVENT_DB_PATH, EVENT_JSONL_PATH


class EventStore:
    """Multi-sink (in-memory + SQLite + JSONL + JSON + CSV) append-only audit log."""

    CSV_HEADERS = [
        "id",
        "timestamp_iso",
        "timestamp_hms",
        "case_id",
        "frame_idx",
        "phase_id",
        "event_type",
        "actor",
        "bypassed_items",
        "reason",
        "details",
    ]

    def __init__(
        self,
        db_path: Path = EVENT_DB_PATH,
        jsonl_path: Path = EVENT_JSONL_PATH,
        json_path: Optional[Path] = None,
        csv_path: Optional[Path] = None,
    ) -> None:
        self.db_path = db_path
        self.jsonl_path = jsonl_path
        self.json_path = json_path or self.jsonl_path.with_name("audit_log.json")
        self.csv_path = csv_path or self.jsonl_path.with_name("audit_log.csv")
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.in_memory_log: List[Dict[str, Any]] = []
        self.override_log: List[Dict[str, Any]] = []
        self._init_db()
        self._load_existing_memory()

    def _init_db(self) -> None:
        with closing(sqlite3.connect(self.db_path)) as conn:
            with conn:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS events (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        timestamp TEXT NOT NULL,
                        case_id TEXT NOT NULL,
                        frame_idx INTEGER NOT NULL,
                        phase_id TEXT NOT NULL,
                        event_type TEXT NOT NULL,
                        actor TEXT NOT NULL,
                        details TEXT NOT NULL
                    )
                    """
                )

    def _load_existing_memory(self) -> None:
        if self.json_path.exists():
            try:
                loaded = json.loads(self.json_path.read_text(encoding="utf-8"))
                if isinstance(loaded, list):
                    self.in_memory_log = loaded
                    self.override_log = [
                        r for r in loaded if r.get("event_type") == "CHECKLIST_OVERRIDDEN"
                    ]
                    return
            except Exception:
                pass
        rows = self.list_events(limit=500)
        self.in_memory_log = list(reversed(rows))
        self.override_log = [r for r in self.in_memory_log if r.get("event_type") == "CHECKLIST_OVERRIDDEN"]

    def _append_csv_row(self, record: Dict[str, Any]) -> None:
        write_header = not self.csv_path.exists() or self.csv_path.stat().st_size == 0
        details = record.get("details") or {}
        bypassed = details.get("bypassed_items", [])
        if isinstance(bypassed, list):
            bypassed_str = "; ".join(
                str(item.get("id", item) if isinstance(item, dict) else item) for item in bypassed
            )
        else:
            bypassed_str = str(bypassed)

        with self.csv_path.open("a", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=self.CSV_HEADERS)
            if write_header:
                writer.writeheader()
            writer.writerow(
                {
                    "id": record.get("id"),
                    "timestamp_iso": record.get("timestamp_iso", record.get("timestamp", "")),
                    "timestamp_hms": record.get("timestamp_hms", ""),
                    "case_id": record.get("case_id", ""),
                    "frame_idx": record.get("frame_idx", 0),
                    "phase_id": record.get("phase_id", ""),
                    "event_type": record.get("event_type", ""),
                    "actor": record.get("actor", ""),
                    "bypassed_items": bypassed_str,
                    "reason": details.get("reason", ""),
                    "details": json.dumps(details),
                }
            )

    def _write_json_audit(self) -> None:
        self.json_path.write_text(json.dumps(self.in_memory_log, indent=2), encoding="utf-8")

    def log(
        self,
        case_id: str,
        frame_idx: int,
        phase_id: str,
        event_type: str,
        actor: str = "system",
        details: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        now = datetime.now().astimezone()
        ts_iso = now.isoformat()
        ts_hms = now.strftime("%H:%M:%S")
        payload = dict(details or {})
        record: Dict[str, Any] = {
            "timestamp": ts_iso,
            "timestamp_iso": ts_iso,
            "timestamp_hms": ts_hms,
            "case_id": case_id,
            "frame_idx": frame_idx,
            "phase_id": phase_id,
            "event_type": event_type,
            "actor": actor,
            "details": payload,
        }
        with closing(sqlite3.connect(self.db_path)) as conn:
            with conn:
                cur = conn.execute(
                    """
                    INSERT INTO events (timestamp, case_id, frame_idx, phase_id, event_type, actor, details)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (ts_iso, case_id, frame_idx, phase_id, event_type, actor, json.dumps(payload)),
                )
                record["id"] = cur.lastrowid

        with self.jsonl_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record) + "\n")

        self.in_memory_log.append(record)
        if event_type == "CHECKLIST_OVERRIDDEN":
            self.override_log.append(record)
        self._write_json_audit()
        self._append_csv_row(record)

        return record

    def log_checklist_override(
        self,
        case_id: str,
        frame_idx: int,
        current_phase: Dict[str, Any] | str,
        bypassed_items: List[Any],
        actor: str = "surgeon",
        reason: Optional[str] = None,
        checklist_type: str = "cvs",
    ) -> Dict[str, Any]:
        """Log a CHECKLIST_OVERRIDDEN audit event with ISO & HH:MM:SS timestamps."""
        phase_id = current_phase.get("id", "P1") if isinstance(current_phase, dict) else str(current_phase)
        phase_name = current_phase.get("name", phase_id) if isinstance(current_phase, dict) else phase_id
        details = {
            "current_phase": current_phase,
            "phase_id": phase_id,
            "phase_name": phase_name,
            "checklist_type": checklist_type,
            "bypassed_items": bypassed_items,
            "bypassed_item_ids": [
                item.get("id", item) if isinstance(item, dict) else str(item) for item in bypassed_items
            ],
            "reason": reason or "Surgeon clinical checklist override",
        }
        return self.log(
            case_id=case_id,
            frame_idx=frame_idx,
            phase_id=phase_id,
            event_type="CHECKLIST_OVERRIDDEN",
            actor=actor,
            details=details,
        )

    def list_override_events(self, case_id: Optional[str] = None, limit: int = 100) -> List[Dict[str, Any]]:
        items = self.override_log
        if case_id:
            items = [r for r in items if r.get("case_id") == case_id]
        return list(reversed(items[-limit:]))

    def list_events(self, case_id: Optional[str] = None, limit: int = 100) -> List[Dict[str, Any]]:
        query = "SELECT id, timestamp, case_id, frame_idx, phase_id, event_type, actor, details FROM events"
        params: List[Any] = []
        if case_id:
            query += " WHERE case_id = ?"
            params.append(case_id)
        query += " ORDER BY id DESC LIMIT ?"
        params.append(limit)

        with closing(sqlite3.connect(self.db_path)) as conn:
            rows = conn.execute(query, params).fetchall()

        out: List[Dict[str, Any]] = []
        for r in rows:
            ts_iso = r[1]
            try:
                ts_hms = datetime.fromisoformat(ts_iso).strftime("%H:%M:%S")
            except Exception:
                ts_hms = ""
            out.append(
                {
                    "id": r[0],
                    "timestamp": ts_iso,
                    "timestamp_iso": ts_iso,
                    "timestamp_hms": ts_hms,
                    "case_id": r[2],
                    "frame_idx": r[3],
                    "phase_id": r[4],
                    "event_type": r[5],
                    "actor": r[6],
                    "details": json.loads(r[7]),
                }
            )
        return out

    def clear(self) -> None:
        with closing(sqlite3.connect(self.db_path)) as conn:
            with conn:
                conn.execute("DELETE FROM events")
        for path in (self.jsonl_path, self.json_path, self.csv_path):
            if path.exists():
                path.unlink()
        self.in_memory_log.clear()
        self.override_log.clear()

