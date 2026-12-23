"""
LabRakshak AI - Phase 2 + Phase 3 FastAPI Vision, Multi-Modal Fusion & Voice Server
Runs on HP Victus (Windows, RTX 4050, Python 3.11+) on port 8000.
"""

from __future__ import annotations

import asyncio
import datetime
import os
import signal
import threading
from contextlib import asynccontextmanager
from typing import Any, Dict, Optional

import httpx
import uvicorn
from fastapi import FastAPI, HTTPException, WebSocket
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response, StreamingResponse
from pydantic import BaseModel, Field

try:
    from . import config
    from .fusion_engine import FusionEngine
    from .live_voice import handle_kannada_live_ws
    from .vision_engine import VisionEngine
    from .voice_brain import VoiceBrain
    from .voice_kn import router as voice_kn_router
except ImportError:
    import config  # type: ignore
    from fusion_engine import FusionEngine  # type: ignore
    from live_voice import handle_kannada_live_ws  # type: ignore
    from vision_engine import VisionEngine  # type: ignore
    from voice_brain import VoiceBrain  # type: ignore
    from voice_kn import router as voice_kn_router  # type: ignore


engine: Optional[VisionEngine] = None
fusion_engine: Optional[FusionEngine] = None
voice_brain: Optional[VoiceBrain] = None


def _now_iso() -> str:
    return datetime.datetime.now().strftime("%Y-%m-%dT%H:%M:%S")


def _offline_pi_payload(error_msg: str) -> Dict[str, Any]:
    return {
        "online": False,
        "pi_base_url": config.PI_BASE_URL,
        "error": error_msg,
        "pir": False,
        "gas_raw": None,
        "gas_baseline": None,
        "gas_alert": False,
        "temp_c": None,
        "humidity": None,
        "thermal_alert": False,
        "dht_ok": False,
        "button_pressed": False,
        "led1": False,
        "led2": False,
        "relay": False,
        "buzzer": False,
        "silenced": False,
        "alert_level": 0,
        "last_event_kn": "ಪೈ ಸಂಪರ್ಕ ಕಡಿತಗೊಂಡಿದೆ",
        "last_event_en": "Raspberry Pi offline / unreachable",
        "timestamp": _now_iso(),
    }


@asynccontextmanager
async def lifespan(app: FastAPI):
    global engine, fusion_engine, voice_brain
    engine = VisionEngine(initial_source=config.VIDEO_SOURCE)
    engine.start()

    fusion_engine = FusionEngine(vision_engine=engine)
    fusion_engine.start()

    voice_brain = VoiceBrain()

    # Hook SIGINT/SIGTERM so Ctrl+C immediately closes MJPEG streams and exits cleanly
    shutdown_count = {"n": 0}
    prev_sigint = signal.getsignal(signal.SIGINT)
    prev_sigterm = signal.getsignal(signal.SIGTERM)

    def _force_exit_watchdog() -> None:
        threading.Event().wait(1.5)
        os._exit(0)

    def _on_shutdown_signal(signum, frame) -> None:
        shutdown_count["n"] += 1
        if engine is not None:
            engine.request_stop()
        if fusion_engine is not None:
            fusion_engine._stop_event.set()

        if shutdown_count["n"] >= 2:
            os._exit(0)

        threading.Thread(
            target=_force_exit_watchdog, name="shutdown-watchdog", daemon=True
        ).start()

        prev = prev_sigint if signum == signal.SIGINT else prev_sigterm
        if callable(prev):
            prev(signum, frame)

    signal.signal(signal.SIGINT, _on_shutdown_signal)
    signal.signal(signal.SIGTERM, _on_shutdown_signal)

    try:
        yield
    finally:
        signal.signal(signal.SIGINT, prev_sigint)
        signal.signal(signal.SIGTERM, prev_sigterm)
        if fusion_engine is not None:
            fusion_engine.stop()
        if engine is not None:
            engine.stop()


app = FastAPI(
    title="LabRakshak AI - Vision & Multi-Modal Fusion Backend",
    version="3.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(voice_kn_router)


# ---------------------------------------------------------------------------
# Request Schemas
# ---------------------------------------------------------------------------
class SetSourceRequest(BaseModel):
    source: str = Field(
        ...,
        min_length=1,
        description='Video source: "0", "http://<phone-ip>:8080/video", or "demo_backup.mp4"',
    )


class PiControlRequest(BaseModel):
    device: str = Field(
        ...,
        min_length=1,
        description="silence | all_off | relay | buzzer | led1 | led2 | alert_level | calibrate_gas",
    )
    value: Optional[Any] = Field(
        default=None,
        description="Boolean or int value depending on device (optional for calibrate_gas / all_off / silence)",
    )


class VoiceQueryRequest(BaseModel):
    query: str = Field(..., min_length=1, description="Operator question in Kannada or English")


class SetModesRequest(BaseModel):
    bag_mode: Optional[bool] = None
    suspicious_mode: Optional[bool] = None
    after_hours_mode: Optional[bool] = None
    reset: Optional[bool] = False


class SafetyPolicyRequest(BaseModel):
    auto_cutoff_enabled: bool


# ---------------------------------------------------------------------------
# Dependency Helpers
# ---------------------------------------------------------------------------
def _require_engine() -> VisionEngine:
    if engine is None:
        raise HTTPException(status_code=503, detail="Vision engine not initialized")
    return engine


def _require_fusion() -> FusionEngine:
    if fusion_engine is None:
        raise HTTPException(status_code=503, detail="Fusion engine not initialized")
    return fusion_engine


def _require_voice() -> VoiceBrain:
    if voice_brain is None:
        raise HTTPException(status_code=503, detail="Voice brain not initialized")
    return voice_brain


# ---------------------------------------------------------------------------
# Phase 2 Endpoints (Preserved)
# ---------------------------------------------------------------------------
@app.get("/api/health")
async def api_health() -> Dict[str, Any]:
    return _require_engine().get_health()


@app.get("/video_feed")
async def video_feed() -> StreamingResponse:
    ve = _require_engine()
    return StreamingResponse(
        ve.frame_generator(),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


@app.get("/api/ai_state")
async def api_ai_state() -> Dict[str, Any]:
    return _require_engine().get_state()


@app.post("/api/set_source")
async def api_set_source(payload: SetSourceRequest) -> Dict[str, Any]:
    ve = _require_engine()
    updated = ve.set_source(payload.source)
    return {
        "ok": True,
        "video_source": updated,
        "timestamp": _now_iso(),
    }


@app.get("/api/pi_status")
async def api_pi_status() -> Dict[str, Any]:
    url = f"{config.PI_BASE_URL}/api/status"
    try:
        async with httpx.AsyncClient(timeout=config.PI_TIMEOUT_SEC) as client:
            resp = await client.get(url)
            resp.raise_for_status()
            data = resp.json()
            if isinstance(data, dict):
                data["online"] = True
                data["pi_base_url"] = config.PI_BASE_URL
                return data
            return _offline_pi_payload("Unexpected non-JSON response from Pi")
    except Exception as exc:
        return _offline_pi_payload(str(exc))


# ---------------------------------------------------------------------------
# Phase 3 Endpoints (Multi-Modal Fusion, Pi Control Proxy, Kannada Voice Q&A)
# ---------------------------------------------------------------------------
@app.get("/api/fused_state")
async def api_fused_state() -> Dict[str, Any]:
    return _require_fusion().get_fused_state()


@app.post("/api/pi_control")
@app.post("/api/control")
async def api_pi_control(payload: PiControlRequest) -> Dict[str, Any]:
    device = payload.device.strip().lower()
    allowed = {
        "silence",
        "all_off",
        "relay",
        "buzzer",
        "led1",
        "led2",
        "alert_level",
        "calibrate_gas",
    }
    if device not in allowed:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported device '{device}'. Allowed: {sorted(allowed)}",
        )

    fe = _require_fusion()

    try:
        async with httpx.AsyncClient(timeout=config.PI_TIMEOUT_SEC) as client:
            if device == "calibrate_gas":
                url = f"{config.PI_BASE_URL}/api/calibrate_gas"
                resp = await client.post(url)
            else:
                url = f"{config.PI_BASE_URL}/api/control"
                body: Dict[str, Any] = {"device": device}
                if payload.value is not None:
                    body["value"] = payload.value
                elif device == "silence":
                    body["value"] = True
                resp = await client.post(url, json=body)

            resp.raise_for_status()
            pi_resp = resp.json()

        # Log manual override in fusion event ring buffer
        current_level = fe.get_fused_state().get("alert_level", 0)
        if device == "silence":
            fe.record_event(
                current_level,
                "ಡ್ಯಾಶ್‌ಬೋರ್ಡ್‌ನಿಂದ ಅಲಾರಾಂ ನಿಲ್ಲಿಸಲಾಗಿದೆ",
                "Alarm silenced from dashboard",
            )
        elif device == "calibrate_gas":
            fe.record_event(
                current_level,
                "ಅನಿಲ ಸೆನ್ಸಾರ್ ಕ್ಯಾಲಿಬ್ರೇಟ್ ಮಾಡಲಾಗಿದೆ",
                "Gas baseline calibrated from dashboard",
            )
        elif device == "all_off":
            fe.record_event(
                0,
                "ಎಲ್ಲಾ ಸಾಧನಗಳನ್ನು ಆಫ್ ಮಾಡಲಾಗಿದೆ",
                "All outputs turned OFF from dashboard",
            )
        else:
            fe.record_event(
                current_level,
                f"ಹಸ್ತಚಾಲಿತ ನಿಯಂತ್ರಣ: {device}",
                f"Manual control: {device}={payload.value}",
            )

        return {
            "ok": True,
            "device": device,
            "pi_response": pi_resp,
            "timestamp": _now_iso(),
        }
    except httpx.HTTPStatusError as exc:
        return {
            "ok": False,
            "device": device,
            "error": f"Pi returned HTTP {exc.response.status_code}: {exc.response.text}",
            "timestamp": _now_iso(),
        }
    except Exception as exc:
        return {
            "ok": False,
            "device": device,
            "error": f"Pi unreachable: {exc}",
            "timestamp": _now_iso(),
        }


@app.post("/api/set_modes")
async def api_set_modes(payload: SetModesRequest) -> Dict[str, Any]:
    ve = _require_engine()
    fe = _require_fusion()

    if payload.reset:
        modes = ve.reset_modes()
        fe.dispatch_pi_control("silence", True)
        fe.record_event(
            0,
            "ಎಲ್ಲಾ ವಿಶೇಷ ಮೋಡ್‌ಗಳನ್ನು ನಿಲ್ಲಿಸಲಾಗಿದೆ",
            "All detection modes reset to normal",
        )
    else:
        modes = ve.set_modes(
            bag_mode=payload.bag_mode,
            suspicious_mode=payload.suspicious_mode,
            after_hours_mode=payload.after_hours_mode,
        )
        active = [k for k, v in modes.items() if v]
        fe.record_event(
            fe.get_fused_state().get("alert_level", 0),
            "ಮೋಡ್ ನವೀಕರಿಸಲಾಗಿದೆ: " + (", ".join(active) if active else "ಸಾಮಾನ್ಯ"),
            "Modes updated: " + (", ".join(active) if active else "normal"),
        )

    return {
        "ok": True,
        **modes,
        "timestamp": _now_iso(),
    }


@app.get("/api/tts_audio/{audio_id}")
async def api_tts_audio(audio_id: str) -> Response:
    vb = _require_voice()
    audio_bytes = vb.get_audio_bytes(audio_id)
    if audio_bytes is None:
        raise HTTPException(status_code=404, detail="Audio clip not found or expired")
    return Response(content=audio_bytes, media_type="audio/mpeg")


@app.post("/api/voice_query")
async def api_voice_query(payload: VoiceQueryRequest) -> Dict[str, Any]:
    ve = _require_engine()
    fe = _require_fusion()
    vb = _require_voice()
    fused = fe.get_fused_state()
    result = await asyncio.to_thread(vb.answer_query, payload.query, fused, ve, fe)
    return result


@app.post("/api/safety_policy")
async def api_safety_policy(payload: SafetyPolicyRequest) -> Dict[str, Any]:
    fe = _require_fusion()
    updated = fe.set_safety_policy(payload.auto_cutoff_enabled)
    return {
        "ok": True,
        **updated,
        "timestamp": _now_iso(),
    }


@app.get("/api/incidents")
async def api_get_incidents(limit: int = 200) -> Dict[str, Any]:
    fe = _require_fusion()
    items = fe.incident_store.list_incidents(limit=max(1, min(limit, 200)))
    return {
        "ok": True,
        "count": len(items),
        "incidents": items,
    }


@app.get("/api/incidents/export")
async def api_export_incidents() -> Response:
    fe = _require_fusion()
    csv_bytes = fe.incident_store.export_csv_bytes()
    return Response(
        content=csv_bytes,
        media_type="text/csv; charset=utf-8",
        headers={
            "Content-Disposition": 'attachment; filename="labrakshak_incidents.csv"'
        },
    )


@app.get("/api/incidents/snapshot/{filename}")
async def api_incident_snapshot(filename: str) -> FileResponse:
    fe = _require_fusion()
    path = fe.incident_store.get_snapshot_path(filename)
    if path is None:
        raise HTTPException(status_code=404, detail="Snapshot not found")
    return FileResponse(path=str(path), media_type="image/jpeg")


@app.delete("/api/incidents")
async def api_clear_incidents() -> Dict[str, Any]:
    fe = _require_fusion()
    cleared = fe.incident_store.clear_incidents()
    return {"ok": True, "cleared": cleared}


@app.websocket("/ws/kannada_live")
async def ws_kannada_live(websocket: WebSocket) -> None:
    ve = _require_engine()
    fe = _require_fusion()
    await handle_kannada_live_ws(websocket, ve, fe)


if __name__ == "__main__":
    uvicorn.run(
        app,
        host=config.SERVER_HOST,
        port=config.SERVER_PORT,
        reload=False,
        timeout_graceful_shutdown=1,
    )
