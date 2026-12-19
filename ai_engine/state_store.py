import json
import math
import os
import re
import sqlite3
import threading
from datetime import datetime
from pathlib import Path
from typing import Any

DB_PATH = Path(os.getenv("DISPATCHER_DB", Path(__file__).resolve().parent / "dispatcher.db"))
_lock = threading.Lock()


def _connect() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    with _lock, _connect() as conn:
        conn.execute("CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS calls (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                seq INTEGER NOT NULL,
                call_id TEXT UNIQUE NOT NULL,
                time TEXT NOT NULL,
                source TEXT NOT NULL,
                node_id TEXT NOT NULL,
                transcript TEXT NOT NULL,
                extracted_json TEXT NOT NULL,
                vitals_json TEXT,
                vitals_status TEXT NOT NULL,
                dispatch_json TEXT NOT NULL,
                assigned_amb TEXT,
                assigned_hosp TEXT,
                acuity_rank INTEGER NOT NULL,
                priority_score REAL NOT NULL,
                spo2_sort REAL NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS hospital_status (
                hospital_id TEXT PRIMARY KEY,
                saturated INTEGER NOT NULL DEFAULT 0
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS telemetry_feed (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                call_id TEXT NOT NULL,
                amb_id TEXT NOT NULL,
                time TEXT NOT NULL,
                vitals_json TEXT NOT NULL,
                new_acuity TEXT NOT NULL,
                replan_json TEXT NOT NULL
            )
            """
        )
        conn.execute("INSERT OR IGNORE INTO meta (key, value) VALUES ('seq', '1')")
        conn.commit()


def _acuity_rank(data: dict[str, Any]) -> int:
    acuity = (data.get("triage") or {}).get("recommended_acuity", "")
    match = re.search(r"P([1-4])", str(acuity), re.IGNORECASE)
    return int(match.group(1)) if match else 9


def _priority_score(data: dict[str, Any]) -> float:
    triage = data.get("triage") or {}
    for key in ("meu_score", "expected_utility", "priority_score", "risk_score", "urgency_score"):
        val = triage.get(key)
        if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val):
            return float(val)
    return -1e9


def _spo2_value(vitals: dict[str, Any] | None) -> float:
    if not vitals:
        return 99.0
    val = vitals.get("spo2")
    if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val):
        return float(val)
    return 99.0


def _pick_ids(dispatch_data: dict[str, Any], fallback_amb: str = "", fallback_hosp: str = "") -> tuple[str, str]:
    d = dispatch_data.get("dispatch") or {}
    amb = (
        d.get("assigned_ambulance_id")
        or d.get("ambulance_id")
        or (d.get("selected_ambulance") or {}).get("ambulance_id")
        or fallback_amb
        or ""
    )
    hosp = (
        d.get("assigned_hospital_id")
        or d.get("hospital_id")
        or (d.get("selected_hospital") or {}).get("hospital_id")
        or fallback_hosp
        or ""
    )
    return str(amb), str(hosp)


def _row_to_call(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "id": row["id"],
        "seq": row["seq"],
        "call_id": row["call_id"],
        "time": row["time"],
        "source": row["source"],
        "node_id": row["node_id"],
        "transcript": row["transcript"],
        "extracted": json.loads(row["extracted_json"]),
        "vitals": json.loads(row["vitals_json"]) if row["vitals_json"] else None,
        "vitals_status": row["vitals_status"],
        "data": json.loads(row["dispatch_json"]),
        "assignedAmb": row["assigned_amb"] or "",
        "assignedHosp": row["assigned_hosp"] or "",
    }


def allocate_call_id(requested_id: str | None = None) -> tuple[int, str]:
    with _lock, _connect() as conn:
        row = conn.execute("SELECT value FROM meta WHERE key = 'seq'").fetchone()
        seq = int(row["value"]) if row else 1
        call_id = requested_id.strip() if requested_id else f"CALL_{seq:03d}"
        conn.execute("UPDATE meta SET value = ? WHERE key = 'seq'", (str(seq + 1),))
        conn.commit()
        return seq, call_id


def save_call(
    *,
    call_id: str | None,
    node_id: str,
    transcript: str,
    source: str,
    extracted: dict[str, Any],
    dispatch_data: dict[str, Any],
) -> dict[str, Any]:
    seq, resolved_id = allocate_call_id(call_id)
    now_str = datetime.now().strftime("%H:%M:%S")
    amb, hosp = _pick_ids(dispatch_data)
    rank = _acuity_rank(dispatch_data)
    score = _priority_score(dispatch_data)

    with _lock, _connect() as conn:
        conn.execute(
            """
            INSERT INTO calls (
                seq, call_id, time, source, node_id, transcript,
                extracted_json, vitals_json, vitals_status, dispatch_json,
                assigned_amb, assigned_hosp, acuity_rank, priority_score, spo2_sort
            ) VALUES (?, ?, ?, ?, ?, ?, ?, NULL, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(call_id) DO UPDATE SET
                transcript = excluded.transcript,
                extracted_json = excluded.extracted_json,
                dispatch_json = excluded.dispatch_json,
                assigned_amb = excluded.assigned_amb,
                assigned_hosp = excluded.assigned_hosp,
                acuity_rank = excluded.acuity_rank,
                priority_score = excluded.priority_score
            """,
            (
                seq,
                resolved_id,
                now_str,
                source,
                node_id,
                transcript,
                json.dumps(extracted, ensure_ascii=False),
                "En attente ambulancier",
                json.dumps(dispatch_data, ensure_ascii=False),
                amb,
                hosp,
                rank,
                score,
                99.0,
            ),
        )
        conn.commit()
        row = conn.execute("SELECT * FROM calls WHERE call_id = ?", (resolved_id,)).fetchone()
        return _row_to_call(row)


def update_call_vitals(
    *,
    call_id: str,
    amb_id: str,
    vitals: dict[str, Any],
    extracted: dict[str, Any],
    dispatch_data: dict[str, Any],
    replan: dict[str, Any],
) -> dict[str, Any] | None:
    amb, hosp = _pick_ids(dispatch_data, fallback_amb=amb_id)
    rank = _acuity_rank(dispatch_data)
    score = _priority_score(dispatch_data)
    spo2_sort = _spo2_value(vitals)
    new_acuity = (dispatch_data.get("triage") or {}).get("recommended_acuity", "-")
    now_str = datetime.now().strftime("%H:%M:%S")

    with _lock, _connect() as conn:
        existing = conn.execute("SELECT assigned_hosp FROM calls WHERE call_id = ?", (call_id,)).fetchone()
        if not existing:
            return None

        hosp = hosp or (existing["assigned_hosp"] or "")
        conn.execute(
            """
            UPDATE calls SET
                extracted_json = ?,
                vitals_json = ?,
                vitals_status = 'Mesurées (ambulancier)',
                dispatch_json = ?,
                assigned_amb = ?,
                assigned_hosp = ?,
                acuity_rank = ?,
                priority_score = ?,
                spo2_sort = ?
            WHERE call_id = ?
            """,
            (
                json.dumps(extracted, ensure_ascii=False),
                json.dumps(vitals, ensure_ascii=False),
                json.dumps(dispatch_data, ensure_ascii=False),
                amb,
                hosp,
                rank,
                score,
                spo2_sort,
                call_id,
            ),
        )
        conn.execute(
            """
            INSERT INTO telemetry_feed (call_id, amb_id, time, vitals_json, new_acuity, replan_json)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                call_id,
                amb,
                now_str,
                json.dumps(vitals, ensure_ascii=False),
                str(new_acuity),
                json.dumps(replan, ensure_ascii=False),
            ),
        )
        conn.commit()
        row = conn.execute("SELECT * FROM calls WHERE call_id = ?", (call_id,)).fetchone()
        return _row_to_call(row)


def set_hospital_status(hospital_id: str, saturated: bool) -> None:
    with _lock, _connect() as conn:
        conn.execute(
            """
            INSERT INTO hospital_status (hospital_id, saturated) VALUES (?, ?)
            ON CONFLICT(hospital_id) DO UPDATE SET saturated = excluded.saturated
            """,
            (hospital_id, int(saturated)),
        )
        conn.commit()


def clear_calls() -> None:
    with _lock, _connect() as conn:
        conn.execute("DELETE FROM calls")
        conn.execute("DELETE FROM telemetry_feed")
        conn.execute("UPDATE meta SET value = '1' WHERE key = 'seq'")
        conn.commit()


def get_call_transcript(call_id: str) -> str | None:
    with _lock, _connect() as conn:
        row = conn.execute("SELECT transcript FROM calls WHERE call_id = ?", (call_id,)).fetchone()
        return row["transcript"] if row else None


def get_full_state() -> dict[str, Any]:
    with _lock, _connect() as conn:
        call_rows = conn.execute(
            """
            SELECT * FROM calls
            ORDER BY acuity_rank ASC, priority_score DESC, spo2_sort ASC, seq ASC
            """
        ).fetchall()
        hosp_rows = conn.execute("SELECT hospital_id, saturated FROM hospital_status").fetchall()
        tel_rows = conn.execute("SELECT * FROM telemetry_feed ORDER BY id DESC LIMIT 30").fetchall()
        seq_row = conn.execute("SELECT value FROM meta WHERE key = 'seq'").fetchone()

    return {
        "calls": [_row_to_call(r) for r in call_rows],
        "seq": int(seq_row["value"]) if seq_row else 1,
        "hospitalStatus": {r["hospital_id"]: {"saturated": bool(r["saturated"])} for r in hosp_rows},
        "telFeed": [
            {
                "call_id": r["call_id"],
                "amb_id": r["amb_id"],
                "time": r["time"],
                "vitals": json.loads(r["vitals_json"]),
                "new_acuity": r["new_acuity"],
                "replan": json.loads(r["replan_json"]),
            }
            for r in tel_rows
        ],
    }


init_db()