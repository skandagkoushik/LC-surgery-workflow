"""SQLite and JSONL timestamped event store for OR safety audit logs."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.config import EVENT_DB_PATH, EVENT_JSONL_PATH


class EventStore:
    """Dual SQLite + JSONL append-only audit log for surgical safety events."""

    def __init__(
        self,
        db_path: Path = EVENT_DB_PATH,
        jsonl_path: Path = EVENT_JSONL_PATH,
    ) -> None:
        self.db_path = db_path
        self.jsonl_path = jsonl_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _init_db(self) -> None:
        with sqlite3.connect(self.db_path) as conn:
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
            conn.commit()

    def log(
        self,
        case_id: str,
        frame_idx: int,
        phase_id: str,
        event_type: str,
        actor: str = "system",
        details: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        ts = datetime.now(timezone.utc).isoformat()
        payload = details or {}
        record = {
            "timestamp": ts,
            "case_id": case_id,
            "frame_idx": frame_idx,
            "phase_id": phase_id,
            "event_type": event_type,
            "actor": actor,
            "details": payload,
        }
        with sqlite3.connect(self.db_path) as conn:
            cur = conn.execute(
                """
                INSERT INTO events (timestamp, case_id, frame_idx, phase_id, event_type, actor, details)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (ts, case_id, frame_idx, phase_id, event_type, actor, json.dumps(payload)),
            )
            record["id"] = cur.lastrowid
            conn.commit()

        with self.jsonl_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record) + "\n")

        return record

    def list_events(self, case_id: Optional[str] = None, limit: int = 100) -> List[Dict[str, Any]]:
        query = "SELECT id, timestamp, case_id, frame_idx, phase_id, event_type, actor, details FROM events"
        params: List[Any] = []
        if case_id:
            query += " WHERE case_id = ?"
            params.append(case_id)
        query += " ORDER BY id DESC LIMIT ?"
        params.append(limit)

        with sqlite3.connect(self.db_path) as conn:
            rows = conn.execute(query, params).fetchall()

        return [
            {
                "id": r[0],
                "timestamp": r[1],
                "case_id": r[2],
                "frame_idx": r[3],
                "phase_id": r[4],
                "event_type": r[5],
                "actor": r[6],
                "details": json.loads(r[7]),
            }
            for r in rows
        ]

    def clear(self) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("DELETE FROM events")
            conn.commit()
        if self.jsonl_path.exists():
            self.jsonl_path.unlink()
