"""
LabRakshak AI - Real-Time Conversational Kannada Voice Assistant (Gemini Live API)
Bridges browser WebSocket (16 kHz PCM mic in / 24 kHz PCM audio out + live Kannada
input/output transcriptions) with Gemini Live function calling for lab telemetry,
Classroom/Lab detection modes, and Raspberry Pi hardware control.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any, Dict, List, Optional, Tuple

import httpx
from fastapi import WebSocket, WebSocketDisconnect

try:
    from google import genai
    from google.genai import types
except ImportError:
    genai = None  # type: ignore
    types = None  # type: ignore

try:
    from . import config
    from .fusion_engine import FusionEngine
    from .vision_engine import VisionEngine
except ImportError:
    import config  # type: ignore
    from fusion_engine import FusionEngine  # type: ignore
    from vision_engine import VisionEngine  # type: ignore


LIVE_SYSTEM_INSTRUCTION = (
    "You are LabRakshak AI (ಲ್ಯಾಬ್‌ರಕ್ಷಕ್ AI), a real-time classroom and lab safety assistant. "
    "RESPOND IN KANNADA. YOU MUST RESPOND UNMISTAKABLY IN KANNADA. "
    "Answer all spoken Kannada questions naturally, clearly, and concisely. "
    "Use your tools whenever the user asks about live lab/class status, student count, "
    "gas, PIR, falls, bags, or wants to toggle modes or control hardware."
)


def _build_live_tools() -> List[Any]:
    """Declare the 3 live function-calling tools for Gemini Live."""
    assert types is not None
    return [
        types.Tool(
            function_declarations=[
                types.FunctionDeclaration(
                    name="get_lab_status",
                    description=(
                        "Get live fused classroom and laboratory status including student/person count, "
                        "fall_detected, abandoned_bag, suspicious_detected, active modes, gas_raw, "
                        "gas_baseline, gas_alert, temperature/humidity, PIR motion, relay, buzzer, and alert_level."
                    ),
                    parameters=types.Schema(
                        type=types.Type.OBJECT,
                        properties={},
                    ),
                ),
                types.FunctionDeclaration(
                    name="set_detection_modes",
                    description=(
                        "Enable or disable LabRakshak AI detection modes: bag_mode (bags/books), "
                        "suspicious_mode (running/lingering/suspicious activity), or after_hours_mode (5PM+ lock)."
                    ),
                    parameters=types.Schema(
                        type=types.Type.OBJECT,
                        properties={
                            "bag_mode": types.Schema(
                                type=types.Type.BOOLEAN,
                                nullable=True,
                                description="Set True to enable bag/book detection mode, False to disable, or omit to leave unchanged.",
                            ),
                            "suspicious_mode": types.Schema(
                                type=types.Type.BOOLEAN,
                                nullable=True,
                                description="Set True to enable suspicious activity detection mode, False to disable, or omit to leave unchanged.",
                            ),
                            "after_hours_mode": types.Schema(
                                type=types.Type.BOOLEAN,
                                nullable=True,
                                description="Set True to enable after-hours (5PM+ classroom/lab lock) mode, False to disable, or omit to leave unchanged.",
                            ),
                        },
                    ),
                ),
                types.FunctionDeclaration(
                    name="control_pi",
                    description=(
                        "Control Raspberry Pi edge safety hardware: 'silence' (mute buzzer), "
                        "'all_off' (turn off all outputs and reset modes), 'relay' (exhaust fan ON/OFF), "
                        "'buzzer' (siren ON/OFF), or 'calibrate_gas' (reset gas baseline)."
                    ),
                    parameters=types.Schema(
                        type=types.Type.OBJECT,
                        properties={
                            "device": types.Schema(
                                type=types.Type.STRING,
                                description="Hardware action: 'silence', 'all_off', 'relay', 'buzzer', or 'calibrate_gas'.",
                            ),
                            "value": types.Schema(
                                type=types.Type.BOOLEAN,
                                description="Boolean target state (True for ON / silence, False for OFF).",
                            ),
                        },
                        required=["device", "value"],
                    ),
                ),
            ]
        )
    ]


async def _execute_live_tool(
    name: str,
    args: Dict[str, Any],
    vision_engine: VisionEngine,
    fusion_engine: FusionEngine,
) -> Tuple[Dict[str, Any], List[str]]:
    """
    Execute one of the 3 registered Live tools and return:
      (tool_response_dict, list_of_ui_chip_labels)
    """
    chips: List[str] = []

    if name == "get_lab_status":
        fused = fusion_engine.get_fused_state()
        chips.append("Status Checked")
        summary = {
            "person_count": fused.get("person_count", 0),
            "fall_detected": fused.get("fall_detected", False),
            "abandoned_bag": fused.get("abandoned_bag", False),
            "suspicious_detected": fused.get("suspicious_detected", False),
            "bag_mode": fused.get("bag_mode", False),
            "suspicious_mode": fused.get("suspicious_mode", False),
            "after_hours_mode": fused.get("after_hours_mode", False),
            "detected_objects": [
                o.get("label") for o in (fused.get("detected_objects") or [])
            ],
            "gas_raw": fused.get("gas_raw"),
            "gas_baseline": fused.get("gas_baseline"),
            "gas_alert": fused.get("gas_alert", False),
            "temp_c": fused.get("temp_c"),
            "humidity": fused.get("humidity"),
            "thermal_alert": fused.get("thermal_alert", False),
            "pir": fused.get("pir", False),
            "relay": fused.get("relay", False),
            "buzzer": fused.get("buzzer", False),
            "silenced": fused.get("silenced", False),
            "alert_level": fused.get("alert_level", 0),
            "pi_online": fused.get("pi_online", False),
            "status_kn": fused.get("status_kn", ""),
            "status_en": fused.get("status_en", ""),
        }
        return summary, chips

    if name == "set_detection_modes":
        bag_arg = args.get("bag_mode")
        susp_arg = args.get("suspicious_mode")
        after_arg = args.get("after_hours_mode")

        updated = vision_engine.set_modes(
            bag_mode=bag_arg if isinstance(bag_arg, bool) else None,
            suspicious_mode=susp_arg if isinstance(susp_arg, bool) else None,
            after_hours_mode=after_arg if isinstance(after_arg, bool) else None,
        )

        if isinstance(bag_arg, bool):
            chips.append("Bag Mode ON" if bag_arg else "Bag Mode OFF")
        if isinstance(susp_arg, bool):
            chips.append("Suspicious Mode ON" if susp_arg else "Suspicious Mode OFF")
        if isinstance(after_arg, bool):
            chips.append("5PM+ Lock ON" if after_arg else "5PM+ Lock OFF")
        if not chips:
            chips.append("Modes Updated")

        fusion_engine.record_event(
            fusion_engine.get_fused_state().get("alert_level", 0),
            "ಲೈವ್ ಧ್ವನಿ: " + ", ".join(chips),
            "Live Voice: " + ", ".join(chips),
        )
        return {"ok": True, **updated}, chips

    if name == "control_pi":
        device = str(args.get("device", "")).strip().lower()
        value = bool(args.get("value", True))

        allowed = {"silence", "all_off", "relay", "buzzer", "led1", "led2", "calibrate_gas"}
        if device not in allowed:
            return {"ok": False, "error": f"Unsupported device '{device}'"}, []

        if device == "all_off":
            vision_engine.reset_modes()

        pi_ok = False
        error_detail = None
        try:
            async with httpx.AsyncClient(timeout=config.PI_TIMEOUT_SEC) as client:
                if device == "calibrate_gas":
                    resp = await client.post(f"{config.PI_BASE_URL}/api/calibrate_gas")
                else:
                    resp = await client.post(
                        f"{config.PI_BASE_URL}/api/control",
                        json={"device": device, "value": value},
                    )
                resp.raise_for_status()
                pi_ok = True
        except Exception as exc:
            error_detail = str(exc)

        if device == "silence":
            chips.append("Buzzer Silenced" if value else "Silence Cleared")
        elif device == "all_off":
            chips.append("All Outputs OFF")
        elif device == "relay":
            chips.append("Relay ON" if value else "Relay OFF")
        elif device == "buzzer":
            chips.append("Buzzer ON" if value else "Buzzer OFF")
        elif device == "calibrate_gas":
            chips.append("Gas Calibrated")
        else:
            chips.append(f"{device.upper()} {'ON' if value else 'OFF'}")

        fusion_engine.record_event(
            fusion_engine.get_fused_state().get("alert_level", 0),
            f"ಲೈವ್ ಧ್ವನಿ ನಿಯಂತ್ರಣ: {chips[0]}",
            f"Live Voice Pi Control: {chips[0]} (pi_ok={pi_ok})",
        )
        return {
            "ok": pi_ok,
            "device": device,
            "value": value,
            "pi_reachable": pi_ok,
            "error": error_detail,
        }, chips

    return {"ok": False, "error": f"Unknown tool '{name}'"}, []


async def handle_kannada_live_ws(
    websocket: WebSocket,
    vision_engine: VisionEngine,
    fusion_engine: FusionEngine,
) -> None:
    """
    FastAPI WebSocket endpoint handler for WS /ws/kannada_live.
    Protocol:
      - Client -> Server:
          * Binary frames: raw 16 kHz, 16-bit signed little-endian mono PCM chunks
          * JSON text frames: {"type": "audio_end"} | {"type": "text", "text": "..."} | {"type": "ping"}
      - Server -> Client:
          * Binary frames: raw 24 kHz, 16-bit signed little-endian mono PCM chunks
          * JSON text frames:
              {"type": "ready", "model": ...}
              {"type": "input_transcription", "text": ..., "finished": ...}
              {"type": "output_transcription", "text": ..., "finished": ...}
              {"type": "tool_action", "tool": ..., "chips": [...]}
              {"type": "interrupted"}
              {"type": "turn_complete"}
              {"type": "fallback", "reason": ...}
    """
    await websocket.accept()

    if genai is None or types is None:
        await websocket.send_json(
            {"type": "fallback", "reason": "google-genai package is not installed"}
        )
        await websocket.close(code=1011)
        return

    api_key = config.GEMINI_API_KEY
    if not api_key:
        await websocket.send_json(
            {
                "type": "fallback",
                "reason": "GEMINI_API_KEY missing — switched to offline Kannada mode",
            }
        )
        await websocket.close(code=1008)
        return

    client = genai.Client(api_key=api_key)
    live_config = types.LiveConnectConfig(
        response_modalities=[types.Modality.AUDIO],
        system_instruction=LIVE_SYSTEM_INSTRUCTION,
        tools=_build_live_tools(),
        input_audio_transcription=types.AudioTranscriptionConfig(),
        output_audio_transcription=types.AudioTranscriptionConfig(),
    )

    stop_flag = asyncio.Event()

    try:
        async with client.aio.live.connect(
            model=config.GEMINI_LIVE_MODEL,
            config=live_config,
        ) as session:
            await websocket.send_json(
                {
                    "type": "ready",
                    "model": config.GEMINI_LIVE_MODEL,
                }
            )
            print(
                f"[LabRakshak Live] Session connected (model={config.GEMINI_LIVE_MODEL})."
            )

            async def _client_to_gemini() -> None:
                try:
                    while not stop_flag.is_set() and not vision_engine._stop_event.is_set():
                        msg = await websocket.receive()
                        msg_type = msg.get("type")
                        if msg_type == "websocket.disconnect":
                            break

                        raw_bytes = msg.get("bytes")
                        if raw_bytes:
                            await session.send_realtime_input(
                                audio=types.Blob(
                                    data=raw_bytes,
                                    mime_type="audio/pcm;rate=16000",
                                )
                            )
                            continue

                        raw_text = msg.get("text")
                        if raw_text:
                            try:
                                payload = json.loads(raw_text)
                            except json.JSONDecodeError:
                                continue

                            ptype = payload.get("type")
                            if ptype == "audio_end":
                                await session.send_realtime_input(audio_stream_end=True)
                            elif ptype == "text":
                                user_txt = str(payload.get("text", "")).strip()
                                if user_txt:
                                    await session.send_realtime_input(text=user_txt)
                            elif ptype == "ping":
                                await websocket.send_json({"type": "pong"})
                except WebSocketDisconnect:
                    pass
                except Exception as exc:
                    if not stop_flag.is_set():
                        print(f"[LabRakshak Live] Client->Gemini stream ended: {exc}")
                finally:
                    stop_flag.set()

            async def _gemini_to_client() -> None:
                try:
                    while not stop_flag.is_set() and not vision_engine._stop_event.is_set():
                        async for response in session.receive():
                            if stop_flag.is_set() or vision_engine._stop_event.is_set():
                                break

                            # 1. Handle server content (audio chunks + live transcriptions)
                            sc = response.server_content
                            if sc is not None:
                                if sc.interrupted:
                                    await websocket.send_json({"type": "interrupted"})

                                in_tr = getattr(sc, "input_transcription", None)
                                if in_tr is not None and getattr(in_tr, "text", None):
                                    await websocket.send_json(
                                        {
                                            "type": "input_transcription",
                                            "text": in_tr.text,
                                            "finished": bool(
                                                getattr(in_tr, "finished", False)
                                            ),
                                        }
                                    )

                                out_tr = getattr(sc, "output_transcription", None)
                                if out_tr is not None and getattr(out_tr, "text", None):
                                    await websocket.send_json(
                                        {
                                            "type": "output_transcription",
                                            "text": out_tr.text,
                                            "finished": bool(
                                                getattr(out_tr, "finished", False)
                                            ),
                                        }
                                    )

                                if sc.model_turn and sc.model_turn.parts:
                                    for part in sc.model_turn.parts:
                                        inline = getattr(part, "inline_data", None)
                                        if inline is not None and getattr(
                                            inline, "data", None
                                        ):
                                            await websocket.send_bytes(inline.data)

                                if sc.turn_complete:
                                    await websocket.send_json({"type": "turn_complete"})

                            # 2. Handle live function calling
                            tc = response.tool_call
                            if tc is not None and tc.function_calls:
                                fn_responses: List[Any] = []
                                for fc in tc.function_calls:
                                    fn_name = fc.name or ""
                                    fn_args = dict(fc.args) if fc.args else {}
                                    result_dict, chips = await _execute_live_tool(
                                        fn_name,
                                        fn_args,
                                        vision_engine,
                                        fusion_engine,
                                    )
                                    if chips:
                                        await websocket.send_json(
                                            {
                                                "type": "tool_action",
                                                "tool": fn_name,
                                                "chips": chips,
                                            }
                                        )
                                    fn_responses.append(
                                        types.FunctionResponse(
                                            id=fc.id,
                                            name=fn_name,
                                            response=result_dict,
                                        )
                                    )

                                if fn_responses:
                                    await session.send_tool_response(
                                        function_responses=fn_responses
                                    )
                except WebSocketDisconnect:
                    pass
                except Exception as exc:
                    if not stop_flag.is_set():
                        print(f"[LabRakshak Live] Gemini->Client stream error: {exc}")
                        try:
                            await websocket.send_json(
                                {"type": "fallback", "reason": str(exc)}
                            )
                        except Exception:
                            pass
                finally:
                    stop_flag.set()

            sender_task = asyncio.create_task(_client_to_gemini())
            receiver_task = asyncio.create_task(_gemini_to_client())
            done, pending = await asyncio.wait(
                [sender_task, receiver_task],
                return_when=asyncio.FIRST_COMPLETED,
            )
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)

    except WebSocketDisconnect:
        pass
    except Exception as exc:
        print(f"[LabRakshak Live] Session failed ({exc}); signaling fallback.")
        try:
            await websocket.send_json(
                {
                    "type": "fallback",
                    "reason": f"Gemini Live unavailable ({exc})",
                }
            )
            await websocket.close(code=1011)
        except Exception:
            pass
    finally:
        print("[LabRakshak Live] Session closed.")
