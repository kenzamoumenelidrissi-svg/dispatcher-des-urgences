import asyncio
import os
import tempfile
from pathlib import Path
from typing import Any

from fastapi import APIRouter, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from pydantic import BaseModel

from . import state_store
from .nlp_service import extractor, transcriber

router = APIRouter()


class ConnectionManager:
    def __init__(self) -> None:
        self.active: list[WebSocket] = []

    async def connect(self, ws: WebSocket) -> None:
        await ws.accept()
        self.active.append(ws)

    def disconnect(self, ws: WebSocket) -> None:
        if ws in self.active:
            self.active.remove(ws)

    async def broadcast_state(self) -> None:
        payload = {"type": "state_sync", "state": state_store.get_full_state()}
        for ws in list(self.active):
            try:
                await ws.send_json(payload)
            except Exception:
                self.disconnect(ws)


ws_manager = ConnectionManager()


class NlpRequest(BaseModel):
    transcript: str = ""
    vitals: dict[str, Any] | None = None


class CreateCallRequest(BaseModel):
    call_id: str | None = None
    node_id: str
    transcript: str
    source: str = "Audio"
    extracted: dict[str, Any] | None = None
    dispatch_data: dict[str, Any]


class UpdateVitalsRequest(BaseModel):
    amb_id: str
    vitals: dict[str, Any]
    extracted: dict[str, Any] | None = None
    dispatch_data: dict[str, Any]
    replan: dict[str, Any] = {}


class HospitalStatusRequest(BaseModel):
    saturated: bool


@router.get("/api/v1/state")
def get_state() -> dict[str, Any]:
    return state_store.get_full_state()


@router.post("/api/v1/nlp/extract")
def nlp_extract(body: NlpRequest) -> dict[str, Any]:
    return extractor.extract(body.transcript, body.vitals)


@router.post("/api/v1/audio/transcribe")
async def transcribe_audio(
    file: UploadFile = File(...),
    language: str = Form("auto"),
) -> dict[str, Any]:
    suffix = Path(file.filename or "call.wav").suffix or ".wav"
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Fichier audio vide.")

    tmp_path = ""
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(raw)
            tmp_path = tmp.name

        transcript, detected_lang = await asyncio.to_thread(
            transcriber.transcribe_file, tmp_path, language
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Erreur transcription : {exc}") from exc
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.unlink(tmp_path)

    extracted = extractor.extract(transcript)
    return {
        "transcript": transcript,
        "language_detected": detected_lang,
        **extracted,
    }


@router.post("/api/v1/calls")
async def create_call(body: CreateCallRequest) -> dict[str, Any]:
    extracted = body.extracted or extractor.extract(body.transcript)
    created = state_store.save_call(
        call_id=body.call_id,
        node_id=body.node_id,
        transcript=body.transcript,
        source=body.source,
        extracted=extracted,
        dispatch_data=body.dispatch_data,
    )
    await ws_manager.broadcast_state()
    return {"call": created, "state": state_store.get_full_state()}


@router.put("/api/v1/calls/{call_id}/vitals")
async def save_vitals(call_id: str, body: UpdateVitalsRequest) -> dict[str, Any]:
    transcript = state_store.get_call_transcript(call_id)
    if transcript is None:
        raise HTTPException(status_code=404, detail=f"Appel introuvable : {call_id}")

    extracted = extractor.extract(transcript, body.vitals)
    updated = state_store.update_call_vitals(
        call_id=call_id,
        amb_id=body.amb_id,
        vitals=body.vitals,
        extracted=extracted,
        dispatch_data=body.dispatch_data,
        replan=body.replan,
    )
    await ws_manager.broadcast_state()
    return {"call": updated, "state": state_store.get_full_state()}


@router.put("/api/v1/hospitals/{hospital_id}/status")
async def update_hospital_status(hospital_id: str, body: HospitalStatusRequest) -> dict[str, Any]:
    state_store.set_hospital_status(hospital_id, body.saturated)
    await ws_manager.broadcast_state()
    return {"hospital_id": hospital_id, "saturated": body.saturated}


@router.post("/api/v1/calls/clear")
async def clear_all() -> dict[str, Any]:
    state_store.clear_calls()
    await ws_manager.broadcast_state()
    return {"ok": True}


@router.websocket("/ws/dispatch")
async def dispatch_socket(ws: WebSocket) -> None:
    await ws_manager.connect(ws)
    try:
        await ws.send_json({"type": "state_sync", "state": state_store.get_full_state()})
        while True:
            msg = await ws.receive_text()
            if msg == "ping":
                await ws.send_text("pong")
    except WebSocketDisconnect:
        ws_manager.disconnect(ws)
    except Exception:
        ws_manager.disconnect(ws)