"""
LabRakshak AI - Interactive Two-Layer Kannada Voice Assistant
Layer A: Actionable Command Router (hardware & detection modes execute immediately)
Layer B: Conversational & Live-Status Intelligence (Gemini if configured + rich natural
         local Kannada fallback — ZERO code, ZERO raw English telemetry dumps)
Plus strict sanitize_kannada_speech() to guarantee clean spoken Kannada.
"""

from __future__ import annotations

import json
import re
import time
from typing import Any, Dict, Optional

try:
    from google import genai
except ImportError:
    genai = None  # type: ignore

try:
    from . import config
except ImportError:
    import config  # type: ignore


# ---------------------------------------------------------------------------
# Strict No-Code Kannada Speech Sanitizer
# ---------------------------------------------------------------------------
_RE_CODE_BLOCK = re.compile(r"```[\s\S]*?```")
_RE_INLINE_CODE = re.compile(r"`[^`]*`")
_RE_HTML_TAG = re.compile(r"<[^>]+>")
_RE_URL = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_RE_JSON_BRACES = re.compile(r"[\{\}\[\]]")
_RE_KEY_VALUE = re.compile(r"\b[a-zA-Z_][a-zA-Z0-9_\s]{0,18}\s*=\s*[^\s,;]+")
_RE_SNAKE_OR_CAMEL = re.compile(
    r"\b(?:[a-z]+_[a-z0-9_]+|[a-z]+[A-Z][a-zA-Z0-9]*)\b"
)
_RE_MARKDOWN_SYMBOLS = re.compile(r"[*_#~>|\\^]+")
_RE_MULTI_SPACE = re.compile(r"\s+")


def sanitize_kannada_speech(text: str) -> str:
    """
    Strip code blocks, backticks, JSON braces, key=value telemetry, snake/camel
    identifiers, URLs, HTML tags, and markdown punctuation so only clean, natural
    spoken Kannada reaches the chat UI and Edge-TTS.
    """
    if not text:
        return ""
    cleaned = str(text)
    cleaned = _RE_CODE_BLOCK.sub(" ", cleaned)
    cleaned = _RE_INLINE_CODE.sub(" ", cleaned)
    cleaned = _RE_HTML_TAG.sub(" ", cleaned)
    cleaned = _RE_URL.sub(" ", cleaned)
    cleaned = _RE_KEY_VALUE.sub(" ", cleaned)
    cleaned = _RE_SNAKE_OR_CAMEL.sub(" ", cleaned)
    cleaned = _RE_JSON_BRACES.sub(" ", cleaned)
    cleaned = _RE_MARKDOWN_SYMBOLS.sub(" ", cleaned)
    cleaned = cleaned.replace("=", " ")
    cleaned = _RE_MULTI_SPACE.sub(" ", cleaned).strip()
    # Remove dangling punctuation left after stripping
    cleaned = re.sub(r"\(\s*\)", "", cleaned)
    cleaned = _RE_MULTI_SPACE.sub(" ", cleaned).strip()
    return cleaned


CONTEXT_TTL_SEC = 120.0


class VoiceBrain:
    """Two-layer interactive Kannada assistant with short-term context, hardware control & Q&A."""

    def __init__(self) -> None:
        self._client: Optional[Any] = None
        self._last_command_context: Dict[str, Any] = {
            "last_target": None,
            "ts": 0.0,
        }
        if config.GEMINI_API_KEY and genai is not None:
            try:
                self._client = genai.Client(api_key=config.GEMINI_API_KEY)
                print(
                    f"[LabRakshak Voice] Gemini enabled (model={config.GEMINI_MODEL})."
                )
            except Exception as exc:
                print(
                    f"[LabRakshak Voice] Gemini init failed ({exc}); using local Kannada assistant."
                )
                self._client = None
        else:
            print(
                "[LabRakshak Voice] GEMINI_API_KEY not set; using local interactive Kannada assistant."
            )

    def get_audio_bytes(self, _audio_id: str) -> Optional[bytes]:
        """Retained for backward compatibility with /api/tts_audio/{audio_id}."""
        return None

    def _remember_target(self, target: Optional[str]) -> None:
        self._last_command_context["last_target"] = target
        self._last_command_context["ts"] = time.monotonic()

    def _get_recent_target(self) -> Optional[str]:
        target = self._last_command_context.get("last_target")
        ts = float(self._last_command_context.get("ts") or 0.0)
        if target and (time.monotonic() - ts) <= CONTEXT_TTL_SEC:
            return str(target)
        return None

    def _execute_target_state(
        self,
        target: str,
        turn_on: bool,
        vision_engine: Optional[Any],
        fusion_engine: Optional[Any],
    ) -> Dict[str, Any]:
        """Execute ON/OFF on a specific remembered or resolved target and return Kannada reply."""
        self._remember_target(target)
        level = (
            fusion_engine.get_fused_state().get("alert_level", 0)
            if fusion_engine is not None
            else 0
        )

        if target == "suspicious_mode":
            if vision_engine is not None:
                vision_engine.set_modes(suspicious_mode=turn_on)
            if fusion_engine is not None:
                fusion_engine.record_event(
                    1 if turn_on else 0,
                    "ಅನುಮಾನಾಸ್ಪದ ಚಟುವಟಿಕೆ ಮೋಡ್ ಆನ್ ಮಾಡಲಾಗಿದೆ"
                    if turn_on
                    else "ಅನುಮಾನಾಸ್ಪದ ಚಟುವಟಿಕೆ ಮೋಡ್ ಆಫ್ ಮಾಡಲಾಗಿದೆ",
                    f"Suspicious activity mode {'ON' if turn_on else 'OFF'}",
                )
            return {
                "reply_kn": (
                    "ಅನುಮಾನಾಸ್ಪದ ಚಟುವಟಿಕೆ ಮೋಡ್ ಆನ್ ಮಾಡಲಾಗಿದೆ. ನಾನು ಈಗ ಸೂಕ್ಷ್ಮವಾಗಿ ಗಮನಿಸುತ್ತಿದ್ದೇನೆ."
                    if turn_on
                    else "ಅನುಮಾನಾಸ್ಪದ ಚಟುವಟಿಕೆ ಮೋಡ್ ಆಫ್ ಮಾಡಲಾಗಿದೆ."
                ),
                "action": "suspicious_mode_on" if turn_on else "suspicious_mode_off",
                "source": "command",
            }

        if target == "relay":
            if fusion_engine is not None:
                fusion_engine.dispatch_pi_control("relay", turn_on)
                fusion_engine.record_event(
                    level,
                    "ಧ್ವನಿ ಆದೇಶ: ರಿಲೇ ಫ್ಯಾನ್ ಆನ್ ಮಾಡಲಾಗಿದೆ"
                    if turn_on
                    else "ಧ್ವನಿ ಆದೇಶ: ರಿಲೇ ಫ್ಯಾನ್ ಆಫ್ ಮಾಡಲಾಗಿದೆ",
                    f"Voice command: relay {'ON' if turn_on else 'OFF'}",
                )
            return {
                "reply_kn": (
                    "ಸರಿ, ಎಕ್ಸಾಸ್ಟ್ ಫ್ಯಾನ್ ಮತ್ತು ರಿಲೇ ಆನ್ ಮಾಡಲಾಗಿದೆ."
                    if turn_on
                    else "ಸರಿ, ಎಕ್ಸಾಸ್ಟ್ ಫ್ಯಾನ್ ಮತ್ತು ರಿಲೇ ಆಫ್ ಮಾಡಲಾಗಿದೆ."
                ),
                "action": "relay_on" if turn_on else "relay_off",
                "source": "command",
            }

        if target == "buzzer":
            if fusion_engine is not None:
                if turn_on:
                    fusion_engine.dispatch_pi_control("buzzer", True)
                else:
                    fusion_engine.dispatch_pi_control("silence", True)
                fusion_engine.record_event(
                    level,
                    "ಧ್ವನಿ ಆದೇಶ: ಬಜರ್ ಆನ್ ಮಾಡಲಾಗಿದೆ"
                    if turn_on
                    else "ಧ್ವನಿ ಆದೇಶ: ಬಜರ್ ನಿಲ್ಲಿಸಲಾಗಿದೆ",
                    f"Voice command: buzzer {'ON' if turn_on else 'OFF'}",
                )
            return {
                "reply_kn": (
                    "ಸರಿ, ಎಚ್ಚರಿಕೆ ಬಜರ್ ಆನ್ ಮಾಡಲಾಗಿದೆ."
                    if turn_on
                    else "ಸರಿ, ಅಲಾರ್ಮ್ ಮತ್ತು ಬಜರ್ ನಿಲ್ಲಿಸಲಾಗಿದೆ."
                ),
                "action": "buzzer_on" if turn_on else "buzzer_off",
                "source": "command",
            }

        if target == "led2":
            if fusion_engine is not None:
                fusion_engine.dispatch_pi_control("led2", turn_on)
                fusion_engine.record_event(
                    level,
                    "ಧ್ವನಿ ಆದೇಶ: ಎಚ್ಚರಿಕೆ ದೀಪ ಆನ್ ಮಾಡಲಾಗಿದೆ"
                    if turn_on
                    else "ಧ್ವನಿ ಆದೇಶ: ಎಚ್ಚರಿಕೆ ದೀಪ ಆಫ್ ಮಾಡಲಾಗಿದೆ",
                    f"Voice command: led2 {'ON' if turn_on else 'OFF'}",
                )
            return {
                "reply_kn": (
                    "ಸರಿ, ಎಚ್ಚರಿಕೆ ದೀಪ ಆನ್ ಮಾಡಲಾಗಿದೆ."
                    if turn_on
                    else "ಸರಿ, ಎಚ್ಚರಿಕೆ ದೀಪ ಆಫ್ ಮಾಡಲಾಗಿದೆ."
                ),
                "action": "led2_on" if turn_on else "led2_off",
                "source": "command",
            }

        if target == "bag_mode":
            if vision_engine is not None:
                vision_engine.set_modes(bag_mode=turn_on)
            if fusion_engine is not None:
                fusion_engine.record_event(
                    1 if turn_on else 0,
                    "ಬ್ಯಾಗ್ ಪತ್ತೆ ಮೋಡ್ ಆನ್ ಮಾಡಲಾಗಿದೆ"
                    if turn_on
                    else "ಬ್ಯಾಗ್ ಪತ್ತೆ ಮೋಡ್ ಆಫ್ ಮಾಡಲಾಗಿದೆ",
                    f"Bag detection mode {'ON' if turn_on else 'OFF'}",
                )
            return {
                "reply_kn": (
                    "ಬ್ಯಾಗ್ ಮತ್ತು ವಸ್ತುಗಳ ಪತ್ತೆ ಮೋಡ್ ಆನ್ ಮಾಡಲಾಗಿದೆ."
                    if turn_on
                    else "ಬ್ಯಾಗ್ ಮತ್ತು ವಸ್ತುಗಳ ಪತ್ತೆ ಮೋಡ್ ಆಫ್ ಮಾಡಲಾಗಿದೆ."
                ),
                "action": "bag_mode_on" if turn_on else "bag_mode_off",
                "source": "command",
            }

        if target == "after_hours_mode":
            if vision_engine is not None:
                vision_engine.set_modes(after_hours_mode=turn_on)
            if fusion_engine is not None:
                fusion_engine.record_event(
                    1 if turn_on else 0,
                    "ಐದು ಗಂಟೆ ನಂತರದ ಭದ್ರತಾ ಮೋಡ್ ಆನ್ ಮಾಡಲಾಗಿದೆ"
                    if turn_on
                    else "ಐದು ಗಂಟೆ ನಂತರದ ಭದ್ರತಾ ಮೋಡ್ ಆಫ್ ಮಾಡಲಾಗಿದೆ",
                    f"After-hours lock mode {'ON' if turn_on else 'OFF'}",
                )
            return {
                "reply_kn": (
                    "ಸರಿ, ಐದು ಗಂಟೆ ನಂತರದ ಭದ್ರತಾ ಮೋಡ್ ಆನ್ ಮಾಡಲಾಗಿದೆ."
                    if turn_on
                    else "ಸರಿ, ಐದು ಗಂಟೆ ನಂತರದ ಭದ್ರತಾ ಮೋಡ್ ಆಫ್ ಮಾಡಲಾಗಿದೆ."
                ),
                "action": "after_hours_on" if turn_on else "after_hours_off",
                "source": "command",
            }

        return {
            "reply_kn": "ಸರಿ, ಅಲಾರ್ಮ್ ಮತ್ತು ಎಲ್ಲಾ ಎಚ್ಚರಿಕೆಗಳನ್ನು ನಿಲ್ಲಿಸಲಾಗಿದೆ.",
            "action": "all_off",
            "source": "command",
        }

    # ------------------------------------------------------------------
    # LAYER A: Actionable Command Router (executes BEFORE LLM)
    # ------------------------------------------------------------------
    def _parse_and_execute_command(
        self,
        query: str,
        fused_state: Dict[str, Any],
        vision_engine: Optional[Any],
        fusion_engine: Optional[Any],
    ) -> Optional[Dict[str, Any]]:
        raw = (query or "").strip()
        q = raw.lower()
        if not q:
            return None

        # 1. Exit / Terminate
        if (
            any(k in q for k in ("ಮುಗಿಸು", "ಮುಗಿಸಿ", "ಅಂತ್ಯ", "ಧನ್ಯವಾದ", "ಬೈ", "ಬಾಯ್"))
            or re.search(r"\b(exit|bye|goodbye)\b", q)
        ):
            return {
                "reply_kn": "ಈ ಸೈಟ್ ಬಳಸಿದ್ದಕ್ಕಾಗಿ ಧನ್ಯವಾದಗಳು. ಸುರಕ್ಷಿತವಾಗಿರಿ, ಮತ್ತೆ ಭೇಟಿಯಾಗೋಣ!",
                "action": "exit",
                "source": "command",
            }

        # 2. Relay ON / OFF (explicit device named)
        if any(k in q for k in ("ರಿಲೇ", "ಫ್ಯಾನ್", "relay", "fan")):
            is_advisory = any(k in q for k in ("ಬಹುದೇ", "ಬಹುದಾ", "?")) or bool(
                re.search(r"\b(can i|should|safe)\b", q)
            )
            is_off = any(k in q for k in ("ಆಫ್", "ನಿಲ್ಲಿಸು", "ನಿಲ್ಲಿಸಿ", "ಮುಚ್ಚು")) or bool(
                re.search(r"\b(off|stop|disable|deactivate)\b", q)
            )
            is_on = (
                any(k in q for k in ("ಆನ್", "ಚಾಲನೆ", "ಶುರು", "ಹಾಕು", "ಹಾಕಿ"))
                or bool(re.search(r"\b(on|start|enable|activate)\b", q))
            ) and not is_off

            if not is_advisory and (is_off or is_on):
                return self._execute_target_state(
                    "relay", bool(is_on), vision_engine, fusion_engine
                )

        # 3. Buzzer / Siren ON / OFF
        if any(k in q for k in ("ಬಜರ್", "ಸೈರನ್", "buzzer", "siren")):
            is_off = any(k in q for k in ("ಆಫ್", "ನಿಲ್ಲಿಸು", "ನಿಲ್ಲಿಸಿ", "ಸೈಲೆನ್ಸ್", "ಮೌನ")) or bool(
                re.search(r"\b(off|stop|mute|silence|disable|quiet)\b", q)
            )
            return self._execute_target_state(
                "buzzer", not is_off, vision_engine, fusion_engine
            )

        # 4. LED2 ON / OFF
        if any(k in q for k in ("ಎಲ್‌ಇಡಿ", "ಎಲ್ಇಡಿ", "ಲೈಟ್", "led2", "led")):
            is_advisory = any(k in q for k in ("ಬಹುದೇ", "ಬಹುದಾ", "?")) or bool(
                re.search(r"\b(can i|should|safe)\b", q)
            )
            is_off = any(k in q for k in ("ಆಫ್", "ನಿಲ್ಲಿಸು", "ನಿಲ್ಲಿಸಿ", "ಆರಿಸು")) or bool(
                re.search(r"\boff\b", q)
            )
            is_on = (
                any(k in q for k in ("ಆನ್", "ಹಾಕು", "ಹಾಕಿ", "ಚಾಲನೆ"))
                or bool(re.search(r"\bon\b", q))
            ) and not is_off
            if not is_advisory and (is_on or is_off):
                return self._execute_target_state(
                    "led2", bool(is_on), vision_engine, fusion_engine
                )

        # 5. Suspicious Activity Mode OFF / ON (expanded English & Kanglish synonyms)
        has_susp_word = any(
            k in q for k in ("ಅನುಮಾನಾಸ್ಪದ", "ಸಂಶಯಾಸ್ಪದ", "ಮೋಡ್", "suspicious")
        )
        has_off_word = any(k in q for k in ("ಆಫ್", "ನಿಲ್ಲಿಸು", "ನಿಲ್ಲಿಸಿ")) or bool(
            re.search(r"\b(off|disable|deactivate|stop|cancel)\b", q)
        )
        has_on_word = any(k in q for k in ("ಆನ್", "ಶುರು")) or bool(
            re.search(r"\b(on|enable|activate|start)\b", q)
        )

        if has_susp_word and has_off_word:
            return self._execute_target_state(
                "suspicious_mode", False, vision_engine, fusion_engine
            )

        if has_susp_word and (has_on_word or "ಅನುಮಾನಾಸ್ಪದ" in q or "ಸಂಶಯಾಸ್ಪದ" in q):
            return self._execute_target_state(
                "suspicious_mode", True, vision_engine, fusion_engine
            )

        # 6. Bag / Object Mode ON / OFF
        if any(k in q for k in ("ಬ್ಯಾಗನ್ನು", "ಬ್ಯಾಗ್")) or re.search(
            r"\b(bag|backpack)\b", q
        ):
            return self._execute_target_state(
                "bag_mode", not has_off_word, vision_engine, fusion_engine
            )

        # 7. After-hours 5PM+ Lock Mode
        if any(
            k in q
            for k in (
                "5 ಗಂಟೆ ನಂತರ",
                "೫ ಗಂಟೆ ನಂತರ",
                "after hours",
                "after-hours",
                "classroom lock",
                "5 pm",
                "5pm",
            )
        ):
            return self._execute_target_state(
                "after_hours_mode", not has_off_word, vision_engine, fusion_engine
            )

        # 8. Contextual Pronoun / Short Follow-up Resolver ("turn it off", "turn it on", "ಅದನ್ನು ಆಫ್ ಮಾಡಿ")
        is_generic_off = (
            any(
                k in q
                for k in (
                    "ಅದನ್ನು ಆಫ್",
                    "ಅದನ್ನು ನಿಲ್ಲಿಸು",
                    "ಅದನ್ನು ನಿಲ್ಲಿಸಿ",
                    "ಆಫ್ ಮಾಡಿ",
                    "ನಿಲ್ಲಿಸಿ",
                    "ನಿಲ್ಲಿಸು",
                )
            )
            or bool(
                re.search(
                    r"\b(turn it off|switch it off|off it|stop it|shut it off|turn off|switch off)\b",
                    q,
                )
            )
        )
        is_explicit_alert_silence = (
            any(
                k in q
                for k in (
                    "ಅಲರ್ಟ್ ಆಫ್",
                    "ಅಲಾರ್ಮ್ ಆಫ್",
                    "ಅಲಾರಾಂ ಆಫ್",
                    "ಎಚ್ಚರಿಕೆ ಆಫ್",
                    "ಸೈಲೆನ್ಸ್",
                    "ಮುಚ್ಚು",
                    "ಸಾಮಾನ್ಯ",
                )
            )
            or bool(
                re.search(
                    r"\b(silence|alert off|all off|alarm off|cancel alert|quiet|reset|mute)\b",
                    q,
                )
            )
        )

        if is_generic_off and not is_explicit_alert_silence:
            recent = self._get_recent_target()
            if recent:
                return self._execute_target_state(
                    recent, False, vision_engine, fusion_engine
                )
            # No recent target: turn off currently active mode (Suspicious Mode first)
            if fused_state.get("suspicious_mode"):
                return self._execute_target_state(
                    "suspicious_mode", False, vision_engine, fusion_engine
                )
            if fused_state.get("bag_mode"):
                return self._execute_target_state(
                    "bag_mode", False, vision_engine, fusion_engine
                )
            if fused_state.get("after_hours_mode"):
                return self._execute_target_state(
                    "after_hours_mode", False, vision_engine, fusion_engine
                )

        is_generic_on = any(k in q for k in ("ಅದನ್ನು ಆನ್", "ಆನ್ ಮಾಡಿ")) or bool(
            re.search(r"\b(turn it on|switch it on|on it)\b", q)
        )
        if is_generic_on:
            recent = self._get_recent_target()
            if recent:
                return self._execute_target_state(
                    recent, True, vision_engine, fusion_engine
                )

        # 9. Explicit Silence / Alert Off / All Off
        if is_explicit_alert_silence or is_generic_off:
            self._remember_target(None)
            if vision_engine is not None:
                vision_engine.reset_modes()
            if fusion_engine is not None:
                fusion_engine.dispatch_pi_control("all_off", True)
                fusion_engine.dispatch_pi_control("silence", True)
                fusion_engine.record_event(
                    0,
                    "ಧ್ವನಿ ಆದೇಶ: ಅಲಾರ್ಮ್ ಮತ್ತು ಎಲ್ಲಾ ಎಚ್ಚರಿಕೆಗಳನ್ನು ನಿಲ್ಲಿಸಲಾಗಿದೆ",
                    "Voice command: all alerts and outputs silenced",
                )
            return {
                "reply_kn": "ಸರಿ, ಅಲಾರ್ಮ್ ಮತ್ತು ಎಲ್ಲಾ ಎಚ್ಚರಿಕೆಗಳನ್ನು ನಿಲ್ಲಿಸಲಾಗಿದೆ.",
                "action": "all_off",
                "source": "command",
            }

        return None

    # ------------------------------------------------------------------
    # LAYER B: Conversational & Live-Status Intelligence (Natural Kannada)
    # ------------------------------------------------------------------
    @staticmethod
    def _build_sensor_context_text(fused_state: Dict[str, Any]) -> str:
        """Build a clean natural-language context summary for the LLM (no raw code)."""
        persons = int(fused_state.get("person_count") or 0)
        temp_c = fused_state.get("temp_c")
        humidity = fused_state.get("humidity")
        gas_alert = bool(fused_state.get("gas_alert", False))
        thermal_alert = bool(fused_state.get("thermal_alert", False))
        pir = bool(fused_state.get("pir", False))
        fall = bool(fused_state.get("fall_detected", False))
        relay = bool(fused_state.get("relay", False))
        buzzer = bool(fused_state.get("buzzer", False))
        susp_mode = bool(fused_state.get("suspicious_mode", False))
        pi_online = bool(fused_state.get("pi_online", False))

        temp_str = f"{temp_c} C" if temp_c is not None else "unavailable"
        hum_str = f"{humidity}%" if humidity is not None else "unavailable"

        return (
            f"Students/people visible: {persons}. "
            f"Motion sensor: {'detected' if pir else 'clear'}. "
            f"Fall detected: {'yes' if fall else 'no'}. "
            f"Gas air quality: {'ALERT gas leak detected' if gas_alert else 'safe and clear'}. "
            f"Temperature: {temp_str} ({'high temperature alert' if thermal_alert else 'normal'}). "
            f"Humidity: {hum_str}. "
            f"Exhaust fan relay: {'ON' if relay else 'OFF'}. "
            f"Alarm buzzer: {'ON' if buzzer else 'OFF'}. "
            f"Suspicious activity mode: {'ON' if susp_mode else 'OFF'}. "
            f"Hardware sensor board: {'online' if pi_online else 'offline'}."
        )

    def _ask_gemini(
        self, query: str, fused_state: Dict[str, Any]
    ) -> Optional[str]:
        if self._client is None:
            return None

        context_str = self._build_sensor_context_text(fused_state)
        prompt = (
            "You are LabRakshak AI (ಲ್ಯಾಬ್ ರಕ್ಷಕ್ ಎಐ), a warm, polite, intelligent Kannada "
            "laboratory and classroom safety assistant.\n"
            "STRICT RULES:\n"
            "1. Reply ONLY in natural, polite, everyday spoken Kannada (1 to 2 short sentences max).\n"
            "2. NEVER output code, JSON, variable names, markdown (*, #, _, `), English words/translations, "
            "or raw technical syntax like key=value.\n"
            "3. Answer all 'can I / should we / is it safe' advisory and recommendation questions "
            "(fan/cooling, windows, entering lab, experiments, switches/lights) using the live telemetry below.\n\n"
            f"Live Lab Context: {context_str}\n"
            f"User message: {query}\n\n"
            "Kannada reply:"
        )

        try:
            response = self._client.models.generate_content(
                model=config.GEMINI_MODEL,
                contents=prompt,
            )
            raw_text = (getattr(response, "text", None) or "").strip()
            clean_kn = sanitize_kannada_speech(raw_text)
            if clean_kn:
                return clean_kn
        except Exception as exc:
            print(f"[LabRakshak Voice] Gemini call failed ({exc}); using local Kannada fallback.")
        return None

    @staticmethod
    def _advisory_recommendation(query: str, fused_state: Dict[str, Any]) -> Optional[str]:
        """
        Layer B1: Telemetry-Aware Advisory / Recommendation Handler.
        Handles practical 'can I / should we / is it safe' questions in natural Kannada.
        """
        q = (query or "").strip().lower()
        if not q:
            return None

        temp_c = fused_state.get("temp_c")
        humidity = fused_state.get("humidity")
        gas_alert = bool(fused_state.get("gas_alert", False))
        thermal_alert = bool(fused_state.get("thermal_alert", False))
        alert_level = int(fused_state.get("alert_level") or 0)

        temp_str = f"{round(float(temp_c), 1)}" if temp_c is not None else None
        hum_str = f"{round(float(humidity), 1)}" if humidity is not None else None

        # 1. Fan / Cooling / AC advice
        if (
            any(k in q for k in ("ಫ್ಯಾನ್", "ಪಂಖ", "ಗಾಳಿ", "ಬಿಸಿ", "ತಂಪು"))
            or re.search(r"\b(fan|ac|cooler|cooling)\b", q)
        ):
            if gas_alert:
                return (
                    "ಗ್ಯಾಸ್ ಸೋರಿಕೆ ಎಚ್ಚರಿಕೆ ಇರುವುದರಿಂದ ಸಾಮಾನ್ಯ ಫ್ಯಾನ್ ಆನ್ ಮಾಡಬೇಡಿ, "
                    "ತಕ್ಷಣ ಕಿಟಕಿ ತೆರೆಯಿರಿ ಮತ್ತು ಲ್ಯಾಬ್ ಖಾಲಿ ಮಾಡಿ."
                )
            if temp_c is not None and float(temp_c) >= 30.0:
                return f"ಪ್ರಸ್ತುತ ತಾಪಮಾನ {temp_str} ಡಿಗ್ರಿ ಇರುವುದರಿಂದ ಫ್ಯಾನ್ ಅಥವಾ ಕೂಲಿಂಗ್ ಆನ್ ಮಾಡುವುದು ಉತ್ತಮ."
            if temp_c is not None and float(temp_c) >= 26.0:
                return f"ತಾಪಮಾನ {temp_str} ಡಿಗ್ರಿ ಇದೆ. ನಿಮಗೆ ಬಿಸಿ ಅನಿಸಿದರೆ ಫ್ಯಾನ್ ಆನ್ ಮಾಡಬಹುದು."
            if temp_str is not None and hum_str is not None:
                return (
                    f"ಪ್ರಸ್ತುತ ತಾಪಮಾನ {temp_str} ಡಿಗ್ರಿ ಸೆಲ್ಸಿಯಸ್ ಮತ್ತು ತೇವಾಂಶ ಶೇಕಡಾ {hum_str} ಆಗಿದ್ದು ತಂಪಾಗಿದೆ. "
                    "ಸದ್ಯಕ್ಕೆ ಫ್ಯಾನ್ ಅಗತ್ಯವಿಲ್ಲ, ಆದರೆ ಬೇಕಿದ್ದರೆ ಕಡಿಮೆ ವೇಗದಲ್ಲಿ ಬಳಸಬಹುದು."
                )
            return "ಸದ್ಯಕ್ಕೆ ವಾತಾವರಣ ತಂಪಾಗಿದೆ. ಫ್ಯಾನ್ ಅಗತ್ಯವಿಲ್ಲ, ಆದರೆ ಬೇಕಿದ್ದರೆ ಕಡಿಮೆ ವೇಗದಲ್ಲಿ ಬಳಸಬಹುದು."

        # 2. Window / Ventilation advice
        if (
            any(k in q for k in ("ಕಿಟಕಿ", "ವೆಂಟಿಲೇಷನ್", "ಬಾಗಿಲು"))
            or re.search(r"\b(window|door|ventilation)\b", q)
        ):
            if gas_alert:
                return "ಹೌದು, ತಕ್ಷಣ ಕಿಟಕಿ ಮತ್ತು ಬಾಗಿಲುಗಳನ್ನು ತೆರೆದು ಗಾಳಿಯಾಡಲು ಬಿಡಿ."
            if temp_str is not None:
                return f"ಅನಿಲ ಮಟ್ಟ ಸುರಕ್ಷಿತವಾಗಿದೆ ಮತ್ತು ತಾಪಮಾನ {temp_str} ಡಿಗ್ರಿ ಇದೆ. ಸಾಮಾನ್ಯ ಗಾಳಿಯಾಡಲು ಕಿಟಕಿ ತೆರೆಯಬಹುದು."
            return "ಅನಿಲ ಮಟ್ಟ ಸುರಕ್ಷಿತವಾಗಿದೆ. ಸಾಮಾನ್ಯ ಗಾಳಿಯಾಡಲು ಕಿಟಕಿ ತೆರೆಯಬಹುದು."

        # 3. Lights / Relay / Power advice
        if (
            any(k in q for k in ("ಲೈಟ್", "ದೀಪ", "ಪವರ್", "ಸ್ವಿಚ್"))
            or re.search(r"\b(light|lights|switch|power)\b", q)
        ):
            if gas_alert:
                return "ಗ್ಯಾಸ್ ಎಚ್ಚರಿಕೆ ಇರುವುದರಿಂದ ಯಾವುದೇ ಎಲೆಕ್ಟ್ರಿಕಲ್ ಸ್ವಿಚ್ ಆನ್ ಮಾಡಬೇಡಿ."
            return "ಎಲ್ಲಾ ಸುರಕ್ಷತಾ ಮಾನದಂಡಗಳು ಸಾಮಾನ್ಯವಾಗಿವೆ. ಅಗತ್ಯವಿದ್ದರೆ ಲೈಟ್ ಅಥವಾ ಉಪಕರಣಗಳನ್ನು ಬಳಸಬಹುದು."

        # 4. Is it safe to enter / stay / run experiments / use lab equipment?
        asks_sensor_reading = any(k in q for k in ("ತಾಪಮಾನ", "ಅನಿಲ ಸ್ಥಿತಿ", "ಗ್ಯಾಸ್ ಮಟ್ಟ"))
        if not asks_sensor_reading and (
            any(
                k in q
                for k in (
                    "ಒಳಗೆ ಬರಬಹುದೇ",
                    "ಪ್ರಯೋಗ ಮಾಡ",
                    "ಸುರಕ್ಷಿತವೇ",
                    "ಸುರಕ್ಷಿತ",
                    "ಕೆಲಸ ಮಾಡಬಹುದೇ",
                    "ಕೆಲಸ ಮಾಡುವುದು",
                    "ಬಳಸಬಹುದೇ",
                    "ಲ್ಯಾಬ್ ಒಳಗೆ",
                )
            )
            or re.search(r"\b(safe|enter|experiment|lab)\b", q)
        ):
            if gas_alert or alert_level >= 2:
                return "ಸದ್ಯಕ್ಕೆ ಪ್ರಯೋಗಾಲಯ ಸುರಕ್ಷಿತವಾಗಿಲ್ಲ. ದಯವಿಟ್ಟು ತಕ್ಷಣ ಹೊರಬಂದು ಪರಿಸ್ಥಿತಿ ಪರಿಶೀಲಿಸಿ."
            if thermal_alert:
                return "ತಾಪಮಾನ ಹೆಚ್ಚಾಗಿರುವುದರಿಂದ ಎಚ್ಚರಿಕೆಯಿಂದಿರಿ ಮತ್ತು ಮೊದಲು ತಂಪಾಗುವವರೆಗೆ ಕಾಯಿರಿ."
            if temp_str is not None:
                return (
                    f"ಹೌದು, ಸದ್ಯಕ್ಕೆ ತಾಪಮಾನ {temp_str} ಡಿಗ್ರಿ ಮತ್ತು ಅನಿಲ ಮಟ್ಟ ಸುರಕ್ಷಿತವಾಗಿರುವುದರಿಂದ "
                    "ನೀವು ಪ್ರಯೋಗಾಲಯದಲ್ಲಿ ಕೆಲಸ ಮಾಡಬಹುದು."
                )
            return "ಹೌದು, ಸದ್ಯಕ್ಕೆ ಅನಿಲ ಮಟ್ಟ ಮತ್ತು ಪರಿಸರ ಸುರಕ್ಷಿತವಾಗಿರುವುದರಿಂದ ನೀವು ಪ್ರಯೋಗಾಲಯದಲ್ಲಿ ಕೆಲಸ ಮಾಡಬಹುದು."

        return None

    @staticmethod
    def _local_kannada_reply(query: str, fused_state: Dict[str, Any]) -> str:
        """Smart, varied local conversational Kannada fallback (never dumps raw telemetry)."""
        q = (query or "").strip().lower()

        # Layer B1: Telemetry-Aware Advisory / Recommendation Handler (runs before generic fallback)
        advisory = VoiceBrain._advisory_recommendation(q, fused_state)
        if advisory:
            return advisory

        persons = int(fused_state.get("person_count") or 0)
        fall = bool(fused_state.get("fall_detected", False))
        gas_alert = bool(fused_state.get("gas_alert", False))
        thermal_alert = bool(fused_state.get("thermal_alert", False))
        temp_c = fused_state.get("temp_c")
        humidity = fused_state.get("humidity")
        pir = bool(fused_state.get("pir", False))
        relay = bool(fused_state.get("relay", False))
        buzzer = bool(fused_state.get("buzzer", False))
        pi_online = bool(fused_state.get("pi_online", False))

        # 1. Greetings
        if (
            any(k in q for k in ("ಹಲೋ", "ನಮಸ್ಕಾರ", "ಹಾಯ್", "ನಮಸ್ತೇ", "ಶುಭೋದಯ"))
            or re.search(r"\b(hello|hi|hey|namaskara|namaste)\b", q)
        ):
            return (
                "ನಮಸ್ಕಾರ! ನಾನು ಲ್ಯಾಬ್ ರಕ್ಷಕ್ ಎಐ ಸಹಾಯಕ. "
                "ಪ್ರಯೋಗಾಲಯದ ಸ್ಥಿತಿ ತಿಳಿಯಬೇಕೇ ಅಥವಾ ಯಾವುದೇ ನಿಯಂತ್ರಣ ಮಾಡಬೇಕೇ?"
            )

        # 2. Help / What can you do
        if (
            any(k in q for k in ("ಏನು ಮಾಡಬಹುದು", "ಸಹಾಯ", "ನಿನ್ನ ಕೆಲಸ", "ಏನೆಲ್ಲಾ"))
            or re.search(r"\b(help|what can you do|commands)\b", q)
        ):
            return (
                "ನಾನು ಪ್ರಯೋಗಾಲಯದ ತಾಪಮಾನ, ಅನಿಲ ಮಟ್ಟ ಮತ್ತು ಚಲನೆಯನ್ನು ಪರಿಶೀಲಿಸಬಲ್ಲೆ. "
                "ಹಾಗೆಯೇ ಅನುಮಾನಾಸ್ಪದ ಮೋಡ್ ಆನ್ ಅಥವಾ ಆಫ್ ಮಾಡಬಹುದು ಮತ್ತು ಅಲಾರ್ಮ್ ನಿಲ್ಲಿಸಬಹುದು."
            )

        # 3. Combined Temperature & Gas or individual Temperature / Gas questions
        asks_temp = any(
            k in q for k in ("ತಾಪಮಾನ", "ಬಿಸಿ", "ತೇವಾಂಶ", "ಆರ್ದ್ರತೆ", "ಉಷ್ಣಾಂಶ")
        ) or bool(re.search(r"\b(temp|temperature|heat|humidity)\b", q))
        asks_gas = any(
            k in q for k in ("ಅನಿಲ", "ಗ್ಯಾಸ್", "ಹೊಗೆ", "ವಾಸನೆ", "ಗಾಳಿ")
        ) or bool(re.search(r"\b(gas|smoke|leak|air)\b", q))

        if asks_temp or asks_gas:
            parts = []
            if asks_temp:
                if temp_c is not None and humidity is not None:
                    if thermal_alert:
                        parts.append(
                            f"ಎಚ್ಚರಿಕೆ! ಪ್ರಸ್ತುತ ತಾಪಮಾನ {temp_c} ಡಿಗ್ರಿ ಸೆಲ್ಸಿಯಸ್ ಆಗಿದ್ದು ಹೆಚ್ಚಾಗಿದೆ, "
                            f"ತೇವಾಂಶ ಶೇಕಡಾ {humidity} ಇದೆ."
                        )
                    else:
                        parts.append(
                            f"ಪ್ರಸ್ತುತ ತಾಪಮಾನ {temp_c} ಡಿಗ್ರಿ ಸೆಲ್ಸಿಯಸ್ ಮತ್ತು ತೇವಾಂಶ ಶೇಕಡಾ {humidity} ಆಗಿದ್ದು ಸಾಮಾನ್ಯವಾಗಿದೆ."
                        )
                elif temp_c is not None:
                    parts.append(f"ಪ್ರಸ್ತುತ ತಾಪಮಾನ {temp_c} ಡಿಗ್ರಿ ಸೆಲ್ಸಿಯಸ್ ಇದೆ.")
                else:
                    parts.append("ತಾಪಮಾನ ಸೆನ್ಸಾರ್ ಮಾಹಿತಿ ಈಗ ಲಭ್ಯವಿಲ್ಲ, ಆದರೆ ಯಾವುದೇ ಉಷ್ಣ ಎಚ್ಚರಿಕೆ ಇಲ್ಲ.")

            if asks_gas:
                if not pi_online:
                    parts.append("ಅನಿಲ ಸೆನ್ಸಾರ್ ಬೋರ್ಡ್ ಪ್ರಸ್ತುತ ಸಂಪರ್ಕದಲ್ಲಿಲ್ಲ.")
                elif gas_alert:
                    fan_note = "ಎಕ್ಸಾಸ್ಟ್ ಫ್ಯಾನ್ ಈಗಾಗಲೇ ಚಾಲನೆಯಲ್ಲಿದೆ." if relay else "ದಯವಿಟ್ಟು ತಕ್ಷಣ ಪರಿಶೀಲಿಸಿ."
                    parts.append(f"ಎಚ್ಚರಿಕೆ! ಅನಿಲ ಸೋರಿಕೆ ಪತ್ತೆಯಾಗಿದೆ. {fan_note}")
                else:
                    parts.append("ಅನಿಲ ಮಟ್ಟ ಸಂಪೂರ್ಣ ಸುರಕ್ಷಿತವಾಗಿದೆ, ಯಾವುದೇ ಸೋರಿಕೆ ಇಲ್ಲ.")
            return " ".join(parts)

        # 4. Motion / People / Safety / Status check
        if (
            any(
                k in q
                for k in (
                    "ಯಾರಿದ್ದಾರೆ",
                    "ಎಷ್ಟು ಜನ",
                    "ವಿದ್ಯಾರ್ಥಿ",
                    "ಚಲನೆ",
                    "ಎಲ್ಲವೂ ಸರಿಯಿದೆಯೇ",
                    "ಸುರಕ್ಷಿತ",
                    "ಸ್ಥಿತಿ",
                    "ಹೇಗಿದೆ",
                    "ಬಿದ್ದ",
                )
            )
            or re.search(r"\b(status|safe|people|person|student|motion|pir|fall|report)\b", q)
        ):
            if gas_alert:
                return "ಎಚ್ಚರಿಕೆ! ಪ್ರಯೋಗಾಲಯದಲ್ಲಿ ಅನಿಲ ಸೋರಿಕೆ ಪತ್ತೆಯಾಗಿದೆ. ದಯವಿಟ್ಟು ತಕ್ಷಣ ಸುರಕ್ಷತಾ ಕ್ರಮ ಕೈಗೊಳ್ಳಿ."
            if fall:
                return "ಎಚ್ಚರಿಕೆ! ಪ್ರಯೋಗಾಲಯದಲ್ಲಿ ಯಾರೋ ಬಿದ್ದಿರುವುದು ಕಂಡುಬಂದಿದೆ. ತಕ್ಷಣ ಸಹಾಯ ಮಾಡಿ."
            if thermal_alert:
                return "ಎಚ್ಚರಿಕೆ! ಪ್ರಯೋಗಾಲಯದಲ್ಲಿ ತಾಪಮಾನ ಹೆಚ್ಚಾಗಿದೆ. ದಯವಿಟ್ಟು ಪರಿಶೀಲಿಸಿ."

            if persons > 0:
                motion_note = "ಚಲನೆ ಕೂಡ ದಾಖಲಾಗಿದೆ." if pir else ""
                return (
                    f"ಪ್ರಯೋಗಾಲಯ ಸುರಕ್ಷಿತವಾಗಿದೆ. ಪ್ರಸ್ತುತ {persons} ಮಂದಿ ಒಳಗಿದ್ದಾರೆ. "
                    f"ಅನಿಲ ಮತ್ತು ತಾಪಮಾನ ಸಾಮಾನ್ಯವಾಗಿದೆ. {motion_note}"
                ).strip()
            if pir:
                return "ಪ್ರಯೋಗಾಲಯದಲ್ಲಿ ಸ್ವಲ್ಪ ಚಲನೆ ಕಂಡುಬಂದಿದೆ, ಆದರೆ ಯಾವುದೇ ಅಪಾಯವಿಲ್ಲ."
            return "ಪ್ರಯೋಗಾಲಯ ಸಂಪೂರ್ಣ ಸುರಕ್ಷಿತವಾಗಿದೆ. ಒಳಗೆ ಯಾರೂ ಇಲ್ಲ ಮತ್ತು ಎಲ್ಲಾ ಸೆನ್ಸಾರ್‌ಗಳು ಸಾಮಾನ್ಯವಾಗಿವೆ."

        # 5. Polite interactive clarification for unrecognized input (NEVER dump canned telemetry)
        return (
            "ಕ್ಷಮಿಸಿ, ನಿಮ್ಮ ಮಾತು ಸ್ಪಷ್ಟವಾಗಿ ಅರ್ಥವಾಗಲಿಲ್ಲ. "
            "ತಾಪಮಾನ ಅಥವಾ ಅನಿಲ ಸ್ಥಿತಿ ಕೇಳಬಹುದು, ಅನುಮಾನಾಸ್ಪದ ಮೋಡ್ ಆನ್ ಮಾಡಬಹುದು, "
            "ಅಥವಾ ಅಲಾರ್ಮ್ ನಿಲ್ಲಿಸಲು ಹೇಳಬಹುದು."
        )

    def answer_query(
        self,
        query: str,
        fused_state: Dict[str, Any],
        vision_engine: Optional[Any] = None,
        fusion_engine: Optional[Any] = None,
    ) -> Dict[str, Any]:
        alert_level = int(fused_state.get("alert_level", 0))

        # Layer A: Actionable Command Router first
        cmd_res = self._parse_and_execute_command(
            query, fused_state, vision_engine, fusion_engine
        )
        if cmd_res is not None:
            reply_kn = sanitize_kannada_speech(cmd_res["reply_kn"])
            return {
                "reply_kn": reply_kn,
                "reply_en": "",
                "alert_level": alert_level,
                "source": "command",
                "action": cmd_res["action"],
                "audio_url": None,
            }

        # Layer B: Conversational & Live-Status Intelligence
        gemini_kn = self._ask_gemini(query, fused_state)
        if gemini_kn:
            return {
                "reply_kn": sanitize_kannada_speech(gemini_kn),
                "reply_en": "",
                "alert_level": alert_level,
                "source": "gemini",
                "action": None,
                "audio_url": None,
            }

        local_kn = sanitize_kannada_speech(self._local_kannada_reply(query, fused_state))
        return {
            "reply_kn": local_kn,
            "reply_en": "",
            "alert_level": alert_level,
            "source": "assistant",
            "action": None,
            "audio_url": None,
        }
