"""
LabRakshak AI - Phase 3+ Multi-Modal Sensor Fusion Engine
Combines YOLOv8-Pose + Object Vision (fall, bag/book, suspicious/after-hours)
with Raspberry Pi IoT (PIR, MCP3008 CH0 Gas, DHT11, SW1) to drive physical
alert levels (0..3) and buzzer/LEDs on the Pi with Kannada-first events.
"""

from __future__ import annotations

import collections
import datetime
import threading
import time
from typing import Any, Deque, Dict, List, Optional, Tuple

import requests

try:
    from . import config
    from .incident_store import IncidentStore
    from .vision_engine import VisionEngine
except ImportError:
    import config  # type: ignore
    from incident_store import IncidentStore  # type: ignore
    from vision_engine import VisionEngine  # type: ignore


AUTO_CUTOFF_SECONDS = 5.0
AUTO_CUTOFF_SPOKEN_KN = (
    "ಎಚ್ಚರಿಕೆ! ಅನಿಲ ಸೋರಿಕೆ 5 ಸೆಕೆಂಡ್‌ಗಿಂತ ಹೆಚ್ಚು ಮುಂದುವರಿದಿದೆ. "
    "ಸುರಕ್ಷತೆಗಾಗಿ ರಿಲೇ ಮೂಲಕ ವಿದ್ಯುತ್ ಕಡಿತಗೊಳಿಸಲಾಗಿದೆ."
)
PIR_INCIDENT_COOLDOWN_SEC = 20.0


STATUS_MESSAGES_KN = {
    "safe": "ಪ್ರಯೋಗಾಲಯ ಸುರಕ್ಷಿತವಾಗಿದೆ",
    "activity": "ಪ್ರಯೋಗಾಲಯದಲ್ಲಿ ಚಟುವಟಿಕೆ ಕಂಡುಬಂದಿದೆ",
    "warning_gas": "ಎಚ್ಚರಿಕೆ! ಅನಿಲ ಸೋರಿಕೆ ಶಂಕೆ ಇದೆ",
    "warning_fall": "ಎಚ್ಚರಿಕೆ! ವ್ಯಕ್ತಿ ಬಿದ್ದಿರುವುದು ಪತ್ತೆಯಾಗಿದೆ",
    "warning_bag": "ಎಚ್ಚರಿಕೆ! ಅನಾಥ ಬ್ಯಾಗ್ ಅಥವಾ ವಸ್ತು ಪತ್ತೆಯಾಗಿದೆ",
    "warning_suspicious": "ಎಚ್ಚರಿಕೆ! ಸಂಶಯಾಸ್ಪದ ಚಟುವಟಿಕೆ ಪತ್ತೆಯಾಗಿದೆ",
    "critical": "ಗಂಭೀರ ಅಪಾಯ! ತಕ್ಷಣ ಸಹಾಯ ಮಾಡಿ. ಫ್ಯಾನ್ ಚಾಲನೆಯಲ್ಲಿದೆ",
}

STATUS_MESSAGES_EN = {
    "safe": "Laboratory is safe",
    "activity": "Activity detected in the laboratory",
    "warning_gas": "Warning! Suspected gas leak detected",
    "warning_fall": "Warning! Person fall/collapse detected",
    "warning_bag": "Warning! Unattended bag or object detected",
    "warning_suspicious": "Warning! Suspicious activity detected",
    "critical": "Critical danger! Immediate help needed. Exhaust fan is running",
}


def _now_iso() -> str:
    return datetime.datetime.now().strftime("%Y-%m-%dT%H:%M:%S")


def _default_offline_pi_state() -> Dict[str, Any]:
    return {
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


class FusionEngine:
    """Polls Pi telemetry every 0.5s, fuses with VisionEngine, and dispatches alert levels."""

    def __init__(
        self,
        vision_engine: VisionEngine,
        incident_store: Optional[IncidentStore] = None,
    ) -> None:
        self._vision = vision_engine
        self.incident_store = incident_store or IncidentStore()
        self._stop_event = threading.Event()
        self._lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None
        self._http = requests.Session()

        self._pi_online: bool = False
        self._pi_state: Dict[str, Any] = _default_offline_pi_state()

        self._alert_level: int = 0
        self._status_kn: str = STATUS_MESSAGES_KN["safe"]
        self._status_en: str = STATUS_MESSAGES_EN["safe"]
        self._last_timestamp: str = _now_iso()

        # Smart Auto-Cutoff Safety Policy state
        self._auto_cutoff_enabled: bool = False
        self._auto_cutoff_triggered: bool = False
        self._gas_alert_start_mono: Optional[float] = None
        self._cutoff_fired_for_episode: bool = False

        # Edge-trigger tracking for persistent incident timeline
        self._prev_incident_flags: Dict[str, bool] = {
            "gas_alert": False,
            "thermal_alert": False,
            "suspicious_detected": False,
            "pir": False,
        }
        self._last_pir_incident_mono: float = 0.0

        # Cooldown / hysteresis tracking for Pi alert_level dispatches
        self._last_dispatched_level: Optional[int] = None
        self._last_dispatch_mono: float = 0.0
        self._last_reason_key: str = "safe"

        # Ring buffer of last 30 fused events
        self._events: Deque[Dict[str, Any]] = collections.deque(
            maxlen=config.EVENT_HISTORY_MAX
        )
        self._append_event_locked(
            0,
            STATUS_MESSAGES_KN["safe"],
            "Fusion engine initialized - Laboratory is safe",
        )

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------
    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._fusion_loop, name="fusion-engine", daemon=True
        )
        self._thread.start()
        print(
            f"[LabRakshak Fusion] Started (poll={config.FUSION_POLL_INTERVAL_SEC}s, "
            f"cooldown={config.FUSION_COOLDOWN_SEC}s, pi={config.PI_BASE_URL})"
        )

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=3.0)
        try:
            self._http.close()
        except Exception:
            pass

    # ------------------------------------------------------------------
    # Fusion & Event Helpers
    # ------------------------------------------------------------------
    @staticmethod
    def compute_alert_state(
        vision_state: Dict[str, Any], pi_state: Dict[str, Any], pi_online: bool
    ) -> Tuple[int, str, str, str]:
        """
        Compute multi-modal alert level (0..3) and localized status messages.
        Returns (level, reason_key, status_kn, status_en).
        """
        stream_ok = bool(vision_state.get("stream_ok", False))
        suspicious_armed = bool(vision_state.get("suspicious_mode", False)) or bool(
            vision_state.get("after_hours_mode", False)
        )
        person_count = int(vision_state.get("person_count") or 0) if stream_ok else 0
        fall_detected = bool(vision_state.get("fall_detected", False)) if stream_ok else False
        abandoned_bag = bool(vision_state.get("abandoned_bag", False)) if stream_ok else False
        suspicious_detected = (
            bool(vision_state.get("suspicious_detected", False))
            if (stream_ok and suspicious_armed)
            else False
        )

        pir = bool(pi_state.get("pir", False)) if pi_online else False
        gas_alert = bool(pi_state.get("gas_alert", False)) if pi_online else False

        person_present = (person_count > 0) or pir

        # Level 3: Critical
        if (fall_detected and gas_alert) or (gas_alert and person_present):
            return (
                3,
                "critical",
                STATUS_MESSAGES_KN["critical"],
                STATUS_MESSAGES_EN["critical"],
            )

        # Level 2: Warning (single hazard or bag/suspicious mode trigger)
        if gas_alert:
            return (
                2,
                "warning_gas",
                STATUS_MESSAGES_KN["warning_gas"],
                STATUS_MESSAGES_EN["warning_gas"],
            )
        if fall_detected:
            return (
                2,
                "warning_fall",
                STATUS_MESSAGES_KN["warning_fall"],
                STATUS_MESSAGES_EN["warning_fall"],
            )
        if suspicious_detected:
            return (
                2,
                "warning_suspicious",
                STATUS_MESSAGES_KN["warning_suspicious"],
                STATUS_MESSAGES_EN["warning_suspicious"],
            )
        if abandoned_bag:
            return (
                2,
                "warning_bag",
                STATUS_MESSAGES_KN["warning_bag"],
                STATUS_MESSAGES_EN["warning_bag"],
            )

        # Level 1: Activity
        if person_present:
            return (
                1,
                "activity",
                STATUS_MESSAGES_KN["activity"],
                STATUS_MESSAGES_EN["activity"],
            )

        # Level 0: Safe
        return (
            0,
            "safe",
            STATUS_MESSAGES_KN["safe"],
            STATUS_MESSAGES_EN["safe"],
        )

    def _append_event_locked(self, level: int, message_kn: str, message_en: str) -> None:
        self._events.append(
            {
                "timestamp": _now_iso(),
                "level": int(level),
                "message_kn": message_kn,
                "message_en": message_en,
            }
        )

    def record_event(self, level: int, message_kn: str, message_en: str) -> None:
        with self._lock:
            self._append_event_locked(level, message_kn, message_en)

    def _poll_pi_status(self) -> Tuple[bool, Dict[str, Any]]:
        url = f"{config.PI_BASE_URL}/api/status"
        try:
            resp = self._http.get(url, timeout=config.PI_TIMEOUT_SEC)
            resp.raise_for_status()
            data = resp.json()
            if isinstance(data, dict):
                return True, data
            return False, _default_offline_pi_state()
        except Exception:
            return False, _default_offline_pi_state()

    def dispatch_pi_control(self, device: str, value: Any = None) -> bool:
        """Send a control command directly to the Raspberry Pi bridge."""
        url = f"{config.PI_BASE_URL}/api/control"
        body: Dict[str, Any] = {"device": device}
        if value is not None:
            body["value"] = value
        try:
            resp = self._http.post(url, json=body, timeout=config.PI_TIMEOUT_SEC)
            resp.raise_for_status()
            return True
        except Exception as exc:
            print(f"[LabRakshak Fusion] Failed to send {device}={value} to Pi: {exc}")
            return False

    def _dispatch_alert_level_to_pi(self, level: int, trigger_buzzer: bool = False) -> bool:
        ok = self.dispatch_pi_control("alert_level", int(level))
        if ok and trigger_buzzer:
            self.dispatch_pi_control("buzzer", True)
        return ok

    def set_safety_policy(self, auto_cutoff_enabled: bool) -> Dict[str, Any]:
        with self._lock:
            self._auto_cutoff_enabled = bool(auto_cutoff_enabled)
            if not self._auto_cutoff_enabled:
                self._auto_cutoff_triggered = False
            self._append_event_locked(
                self._alert_level,
                "ಸ್ವಯಂ ಸುರಕ್ಷತಾ ಕಟ್‌ಆಫ್ ಆನ್ ಮಾಡಲಾಗಿದೆ"
                if self._auto_cutoff_enabled
                else "ಸ್ವಯಂ ಸುರಕ್ಷತಾ ಕಟ್‌ಆಫ್ ಆಫ್ ಮಾಡಲಾಗಿದೆ",
                f"Auto-cutoff safety policy {'enabled' if self._auto_cutoff_enabled else 'disabled'}",
            )
            return {
                "auto_cutoff_enabled": self._auto_cutoff_enabled,
                "auto_cutoff_triggered": self._auto_cutoff_triggered,
            }

    def evaluate_safety_policy_and_incidents(
        self,
        vision_state: Dict[str, Any],
        pi_state: Dict[str, Any],
        pi_online: bool,
        now_mono: Optional[float] = None,
    ) -> bool:
        """
        Evaluate Auto-Cutoff (gas_alert continuous > 5s) and log rising-edge incidents
        to the persistent IncidentStore. Returns True if auto-cutoff fired on this tick.
        """
        t_now = time.monotonic() if now_mono is None else float(now_mono)
        stream_ok = bool(vision_state.get("stream_ok", False))
        suspicious_armed = bool(vision_state.get("suspicious_mode", False)) or bool(
            vision_state.get("after_hours_mode", False)
        )

        gas_alert = bool(pi_state.get("gas_alert", False)) if pi_online else False
        thermal_alert = bool(pi_state.get("thermal_alert", False)) if pi_online else False
        pir = bool(pi_state.get("pir", False)) if pi_online else False
        suspicious_detected = (
            bool(vision_state.get("suspicious_detected", False))
            if (stream_ok and suspicious_armed)
            else False
        )

        temp_c = pi_state.get("temp_c")
        humidity = pi_state.get("humidity")
        gas_raw = pi_state.get("gas_raw")
        person_count = int(vision_state.get("person_count") or 0) if stream_ok else 0

        def _snap_bytes() -> Optional[bytes]:
            if not stream_ok or self._vision is None:
                return None
            getter = getattr(self._vision, "get_latest_jpeg", None)
            return getter() if callable(getter) else None

        cutoff_fired_now = False
        incidents_to_log: List[Tuple[str, str, str]] = []

        with self._lock:
            # 1. Edge-triggered incident detection
            if gas_alert and not self._prev_incident_flags["gas_alert"]:
                incidents_to_log.append(
                    (
                        "gas_alert",
                        "ಅನಿಲ ಸೋರಿಕೆ ಎಚ್ಚರಿಕೆ",
                        "ಎಚ್ಚರಿಕೆ! ಅನಿಲ ಸೋರಿಕೆ ಪತ್ತೆಯಾಗಿದೆ. ದಯವಿಟ್ಟು ತಕ್ಷಣ ಪರಿಶೀಲಿಸಿ.",
                    )
                )
            if thermal_alert and not self._prev_incident_flags["thermal_alert"]:
                incidents_to_log.append(
                    (
                        "thermal_alert",
                        "ಹೆಚ್ಚಿನ ತಾಪಮಾನ ಎಚ್ಚರಿಕೆ",
                        "ಎಚ್ಚರಿಕೆ! ಹೆಚ್ಚಿನ ತಾಪಮಾನ ಪತ್ತೆಯಾಗಿದೆ.",
                    )
                )
            if suspicious_detected and not self._prev_incident_flags["suspicious_detected"]:
                incidents_to_log.append(
                    (
                        "suspicious_detected",
                        "ಅನುಮಾನಾಸ್ಪದ ಚಟುವಟಿಕೆ",
                        "ಎಚ್ಚರಿಕೆ! ಅನುಮಾನಾಸ್ಪದ ಚಟುವಟಿಕೆ ಪತ್ತೆಯಾಗಿದೆ.",
                    )
                )
            if (
                pir
                and not self._prev_incident_flags["pir"]
                and (stream_ok or suspicious_armed)
                and (t_now - self._last_pir_incident_mono) >= PIR_INCIDENT_COOLDOWN_SEC
            ):
                self._last_pir_incident_mono = t_now
                incidents_to_log.append(
                    ("pir", "ಚಲನೆ ಪತ್ತೆಯಾಗಿದೆ", "ಚಲನೆ ಪತ್ತೆಯಾಗಿದೆ.")
                )

            self._prev_incident_flags["gas_alert"] = gas_alert
            self._prev_incident_flags["thermal_alert"] = thermal_alert
            self._prev_incident_flags["suspicious_detected"] = suspicious_detected
            self._prev_incident_flags["pir"] = pir

            # 2. Smart Auto-Cutoff Safety Policy (gas_alert continuous > 5.0s)
            if gas_alert:
                if self._gas_alert_start_mono is None:
                    self._gas_alert_start_mono = t_now
                elif (
                    self._auto_cutoff_enabled
                    and not self._cutoff_fired_for_episode
                    and (t_now - self._gas_alert_start_mono) > AUTO_CUTOFF_SECONDS
                ):
                    self._cutoff_fired_for_episode = True
                    self._auto_cutoff_triggered = True
                    cutoff_fired_now = True
                    self._append_event_locked(
                        3,
                        AUTO_CUTOFF_SPOKEN_KN,
                        "Auto-cutoff triggered: gas alert > 5s, relay activated",
                    )
                    incidents_to_log.append(
                        (
                            "auto_cutoff_triggered",
                            "ಸ್ವಯಂ ಸುರಕ್ಷತಾ ಕಟ್‌ಆಫ್",
                            AUTO_CUTOFF_SPOKEN_KN,
                        )
                    )
            else:
                self._gas_alert_start_mono = None
                self._cutoff_fired_for_episode = False
                self._auto_cutoff_triggered = False

        if cutoff_fired_now:
            self.dispatch_pi_control("relay", True)

        if incidents_to_log:
            snap = _snap_bytes()
            for ev_type, title_kn, spoken_kn in incidents_to_log:
                self.incident_store.add_incident(
                    event_type=ev_type,
                    title_kn=title_kn,
                    spoken_kn=spoken_kn,
                    temp_c=temp_c,
                    humidity=humidity,
                    gas_raw=gas_raw,
                    person_count=person_count,
                    snapshot_jpeg=snap,
                )

        return cutoff_fired_now

    # ------------------------------------------------------------------
    # Background Daemon Loop (0.5s)
    # ------------------------------------------------------------------
    def _fusion_loop(self) -> None:
        prev_pi_online = False

        while not self._stop_event.is_set():
            pi_online, pi_state = self._poll_pi_status()
            vision_state = self._vision.get_state()

            self.evaluate_safety_policy_and_incidents(vision_state, pi_state, pi_online)

            computed_level, reason_key, status_kn, status_en = self.compute_alert_state(
                vision_state, pi_state, pi_online
            )

            now_mono = time.monotonic()
            should_dispatch_pi = False
            trigger_warning_buzzer = False
            level_to_send = computed_level
            pi_silenced = bool(pi_state.get("silenced", False))

            with self._lock:
                self._pi_online = pi_online
                self._pi_state = pi_state
                self._last_timestamp = _now_iso()

                level_changed = (self._last_dispatched_level is None) or (
                    computed_level != self._last_dispatched_level
                )
                cooldown_elapsed = (
                    self._last_dispatched_level is None
                    or (now_mono - self._last_dispatch_mono) >= config.FUSION_COOLDOWN_SEC
                )

                if level_changed and cooldown_elapsed:
                    self._alert_level = computed_level
                    self._status_kn = status_kn
                    self._status_en = status_en
                    self._last_reason_key = reason_key
                    self._last_dispatched_level = computed_level
                    self._last_dispatch_mono = now_mono
                    self._append_event_locked(computed_level, status_kn, status_en)
                    if pi_online:
                        should_dispatch_pi = True
                        if (
                            computed_level == 2
                            and reason_key in ("warning_bag", "warning_suspicious")
                            and not pi_silenced
                        ):
                            trigger_warning_buzzer = True
                elif not level_changed and reason_key != self._last_reason_key:
                    self._status_kn = status_kn
                    self._status_en = status_en
                    self._last_reason_key = reason_key
                    self._append_event_locked(computed_level, status_kn, status_en)
                    if (
                        pi_online
                        and computed_level == 2
                        and reason_key in ("warning_bag", "warning_suspicious")
                        and not pi_silenced
                    ):
                        should_dispatch_pi = True
                        trigger_warning_buzzer = True
                elif pi_online and not prev_pi_online:
                    should_dispatch_pi = True
                    level_to_send = self._alert_level
                    self._append_event_locked(
                        self._alert_level,
                        "ರಾಸ್ಪ್ಬೆರಿ ಪೈ ಸಂಪರ್ಕಗೊಂಡಿದೆ",
                        "Raspberry Pi reconnected",
                    )

            if should_dispatch_pi:
                self._dispatch_alert_level_to_pi(
                    level_to_send, trigger_buzzer=trigger_warning_buzzer
                )

            prev_pi_online = pi_online
            self._stop_event.wait(config.FUSION_POLL_INTERVAL_SEC)

    # ------------------------------------------------------------------
    # Public State Snapshot
    # ------------------------------------------------------------------
    def get_fused_state(self) -> Dict[str, Any]:
        vision = self._vision.get_state()
        with self._lock:
            pi = dict(self._pi_state)
            pi_online = self._pi_online
            alert_level = self._alert_level
            status_kn = self._status_kn
            status_en = self._status_en
            auto_cutoff_enabled = self._auto_cutoff_enabled
            auto_cutoff_triggered = self._auto_cutoff_triggered
            recent_events: List[Dict[str, Any]] = list(reversed(self._events))
            ts = self._last_timestamp

        return {
            "alert_level": alert_level,
            "status_kn": status_kn,
            "status_en": status_en,
            "pi_online": pi_online,
            "auto_cutoff_enabled": auto_cutoff_enabled,
            "auto_cutoff_triggered": auto_cutoff_triggered,
            "person_count": vision.get("person_count", 0),
            "fall_detected": vision.get("fall_detected", False),
            "bag_mode": vision.get("bag_mode", False),
            "suspicious_mode": vision.get("suspicious_mode", False),
            "after_hours_mode": vision.get("after_hours_mode", False),
            "abandoned_bag": vision.get("abandoned_bag", False),
            "suspicious_detected": vision.get("suspicious_detected", False),
            "detected_objects": vision.get("detected_objects", []),
            "stream_ok": vision.get("stream_ok", False),
            "fps": vision.get("fps", 0.0),
            "vram_used_mb": vision.get("vram_used_mb", 0.0),
            "device_name": vision.get("device_name", "CPU"),
            "video_source": vision.get("video_source", config.VIDEO_SOURCE),
            "pir": pi.get("pir", False),
            "gas_raw": pi.get("gas_raw"),
            "gas_baseline": pi.get("gas_baseline"),
            "gas_alert": pi.get("gas_alert", False),
            "temp_c": pi.get("temp_c"),
            "humidity": pi.get("humidity"),
            "thermal_alert": pi.get("thermal_alert", False),
            "dht_ok": pi.get("dht_ok", False),
            "button_pressed": pi.get("button_pressed", False),
            "led1": pi.get("led1", False),
            "led2": pi.get("led2", False),
            "relay": pi.get("relay", False),
            "buzzer": pi.get("buzzer", False),
            "silenced": pi.get("silenced", False),
            "vision": vision,
            "pi": pi,
            "recent_events": recent_events,
            "timestamp": ts,
        }
