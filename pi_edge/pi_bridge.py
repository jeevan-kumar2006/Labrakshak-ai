# -*- coding: utf-8 -*-
"""
LabRakshak AI - Raspberry Pi Edge Hardware Bridge
Target: Raspberry Pi 3B+ | Python 3.5.3 | Flask < 1.2
Board:  ALS/IoT/SENSOR/IFC-02 Sensor Interface Board
"""

from __future__ import print_function

import atexit
import datetime
import signal
import sys
import threading
import time

import RPi.GPIO as GPIO
import spidev
from flask import Flask, jsonify, make_response, request

try:
    import Adafruit_DHT
except ImportError:
    Adafruit_DHT = None


# ---------------------------------------------------------------------------
# Confirmed Hardware Pinout (BCM) & Gas Sensor Constants
# ---------------------------------------------------------------------------
LED1_PIN = 22      # Output - Normal / Monitoring
LED2_PIN = 27      # Output - Hazard / Alert
RELAY_PIN = 20     # Output - Exhaust / Emergency Cutoff
BUZZER_PIN = 16    # Output - On-site Siren

PIR_PIN = 18       # Input  - Motion Sensor
BUTTON_PIN = 26    # Input  - SW1 Manual SOS / Silence Reset (PUD_UP, active LOW)

SPI_BUS = 0
SPI_DEVICE = 0
SPI_MAX_SPEED_HZ = 1350000
GAS_CHANNEL = 0    # MCP3008 CH0

GAS_BASELINE = 86  # Confirmed clean-air baseline
GAS_DELTA = 25     # Trigger when abs(gas_raw - gas_baseline) >= GAS_DELTA

DHT_ENABLED = True
DHT_PIN = 4                # BCM pin for DHT11 data line
DHT_INTERVAL_SEC = 2.5     # Minimum seconds between DHT11 reads
TEMP_ALERT_C = 38.0        # High temperature alert threshold (Celsius)
HUMIDITY_ALERT_HIGH = 85.0 # High humidity threshold (%)

POLL_INTERVAL_SEC = 0.25

ALERT_LABELS = {
    0: (u"\u0cb8\u0cc1\u0cb0\u0c95\u0ccd\u0cb7\u0cbf\u0ca4", "Safe"),
    1: (u"\u0c9a\u0c9f\u0cc1\u0cb5\u0c9f\u0cbf\u0c95\u0cc6", "Activity"),
    2: (u"\u0c8e\u0c9a\u0ccd\u0c9a\u0cb0\u0cbf\u0c95\u0cc6", "Warning"),
    3: (u"\u0c97\u0c82\u0cad\u0cc0\u0cb0 \u0c85\u0caa\u0cbe\u0caf", "Critical"),
}

SILENCED_EVENT_KN = (
    u"\u0cb8\u0cbf\u0cac\u0ccd\u0cac\u0c82\u0ca6\u0cbf\u0caf\u0cbf\u0c82\u0ca6 "
    u"\u0c85\u0cb2\u0cbe\u0cb0\u0cbe\u0c82 "
    u"\u0ca8\u0cbf\u0cb2\u0ccd\u0cb2\u0cbf\u0cb8\u0cb2\u0cbe\u0c97\u0cbf\u0ca6\u0cc6"
)  # ಸಿಬ್ಬಂದಿಯಿಂದ ಅಲಾರಾಂ ನಿಲ್ಲಿಸಲಾಗಿದೆ

THERMAL_ALERT_KN = (
    u"\u0c8e\u0c9a\u0ccd\u0c9a\u0cb0\u0cbf\u0c95\u0cc6! "
    u"\u0ca4\u0cbe\u0caa\u0cae\u0cbe\u0ca8 "
    u"\u0cb9\u0cc6\u0c9a\u0ccd\u0c9a\u0cbe\u0c97\u0cbf\u0ca6\u0cc6"
)  # ಎಚ್ಚರಿಕೆ! ತಾಪಮಾನ ಹೆಚ್ಚಾಗಿದೆ


# ---------------------------------------------------------------------------
# Global State & Synchronization
# ---------------------------------------------------------------------------
START_TIME = time.time()

state_lock = threading.Lock()
spi_lock = threading.Lock()
cleanup_lock = threading.Lock()
stop_event = threading.Event()

spi = None
_cleaned_up = False


def _now_iso():
    return datetime.datetime.now().strftime("%Y-%m-%dT%H:%M:%S")


state = {
    "pir": False,
    "gas_raw": GAS_BASELINE,
    "gas_baseline": GAS_BASELINE,
    "gas_alert": False,
    "button_pressed": False,
    "led1": True,
    "led2": False,
    "relay": False,
    "buzzer": False,
    "silenced": False,
    "alert_level": 0,
    "last_event_kn": ALERT_LABELS[0][0],
    "last_event_en": "System initialized - Safe",
    "temp_c": None,
    "humidity": None,
    "thermal_alert": False,
    "dht_ok": False,
    "timestamp": _now_iso(),
}


# ---------------------------------------------------------------------------
# Hardware Helpers
# ---------------------------------------------------------------------------
def setup_hardware():
    global spi

    GPIO.setwarnings(False)
    GPIO.setmode(GPIO.BCM)

    GPIO.setup(LED1_PIN, GPIO.OUT, initial=GPIO.HIGH)
    GPIO.setup(LED2_PIN, GPIO.OUT, initial=GPIO.LOW)
    GPIO.setup(RELAY_PIN, GPIO.OUT, initial=GPIO.LOW)
    GPIO.setup(BUZZER_PIN, GPIO.OUT, initial=GPIO.LOW)

    GPIO.setup(PIR_PIN, GPIO.IN)
    GPIO.setup(BUTTON_PIN, GPIO.IN, pull_up_down=GPIO.PUD_UP)

    spi = spidev.SpiDev()
    spi.open(SPI_BUS, SPI_DEVICE)
    spi.max_speed_hz = SPI_MAX_SPEED_HZ


def read_mcp3008(channel):
    """Read 10-bit ADC value (0..1023) from MCP3008 channel (0..7)."""
    if channel < 0 or channel > 7:
        raise ValueError("MCP3008 channel must be 0..7, got {0}".format(channel))
    with spi_lock:
        if spi is None:
            return 0
        adc = spi.xfer2([1, (8 + channel) << 4, 0])
    return ((adc[1] & 3) << 8) + adc[2]


def _set_pin(pin, state_key, is_on):
    """Must be called while holding state_lock."""
    val = bool(is_on)
    GPIO.output(pin, GPIO.HIGH if val else GPIO.LOW)
    state[state_key] = val


def _apply_alert_level_locked(level, event_kn=None, event_en=None):
    """Apply alert_level (0..3) to outputs. Caller must hold state_lock."""
    level = int(level)
    if level not in ALERT_LABELS:
        raise ValueError("Invalid alert_level: {0}".format(level))

    state["alert_level"] = level
    label_kn, label_en = ALERT_LABELS[level]

    if level == 0:
        state["silenced"] = False
        _set_pin(LED1_PIN, "led1", True)
        _set_pin(LED2_PIN, "led2", False)
        _set_pin(RELAY_PIN, "relay", False)
        _set_pin(BUZZER_PIN, "buzzer", False)
    elif level == 1:
        _set_pin(LED1_PIN, "led1", True)
        _set_pin(LED2_PIN, "led2", False)
        _set_pin(RELAY_PIN, "relay", False)
        _set_pin(BUZZER_PIN, "buzzer", False)
    elif level == 2:
        _set_pin(LED1_PIN, "led1", False)
        _set_pin(LED2_PIN, "led2", True)
        _set_pin(RELAY_PIN, "relay", False)
        _set_pin(BUZZER_PIN, "buzzer", False)
    elif level == 3:
        _set_pin(LED1_PIN, "led1", False)
        _set_pin(LED2_PIN, "led2", True)
        _set_pin(RELAY_PIN, "relay", True)
        _set_pin(BUZZER_PIN, "buzzer", not state["silenced"])

    state["last_event_kn"] = event_kn if event_kn is not None else label_kn
    state["last_event_en"] = event_en if event_en is not None else "Alert level {0}: {1}".format(level, label_en)
    state["timestamp"] = _now_iso()


def cleanup_hardware():
    global _cleaned_up, spi
    with cleanup_lock:
        if _cleaned_up:
            return
        _cleaned_up = True
        stop_event.set()
        try:
            GPIO.output(LED1_PIN, GPIO.LOW)
            GPIO.output(LED2_PIN, GPIO.LOW)
            GPIO.output(RELAY_PIN, GPIO.LOW)
            GPIO.output(BUZZER_PIN, GPIO.LOW)
        except Exception:
            pass
        try:
            GPIO.cleanup()
        except Exception:
            pass
        with spi_lock:
            if spi is not None:
                try:
                    spi.close()
                except Exception:
                    pass
                spi = None
        print("[LabRakshak] Hardware cleaned up (GPIO.cleanup + spi.close).")


# ---------------------------------------------------------------------------
# Background Sensor Polling Thread (0.25s)
# ---------------------------------------------------------------------------
def sensor_poll_loop():
    prev_button = False
    prev_gas_alert = False
    prev_pir = False
    prev_thermal_alert = False
    last_dht_read = 0.0

    while not stop_event.is_set():
        try:
            pir_val = bool(GPIO.input(PIR_PIN) == GPIO.HIGH)
            btn_pressed = bool(GPIO.input(BUTTON_PIN) == GPIO.LOW)
            gas_raw = read_mcp3008(GAS_CHANNEL)

            dht_sampled = False
            dht_hum = None
            dht_temp = None
            now_ts = time.time()
            if DHT_ENABLED and Adafruit_DHT is not None and (now_ts - last_dht_read >= DHT_INTERVAL_SEC):
                last_dht_read = now_ts
                dht_sampled = True
                try:
                    dht_hum, dht_temp = Adafruit_DHT.read(Adafruit_DHT.DHT11, DHT_PIN)
                except Exception as dht_exc:
                    print("[LabRakshak] DHT11 read error: {0}".format(dht_exc))
                    dht_hum, dht_temp = None, None

            with state_lock:
                baseline = state["gas_baseline"]
                gas_alert = abs(gas_raw - baseline) >= GAS_DELTA

                state["pir"] = pir_val
                state["button_pressed"] = btn_pressed
                state["gas_raw"] = gas_raw
                state["gas_alert"] = gas_alert

                if dht_sampled and dht_hum is not None and dht_temp is not None:
                    state["temp_c"] = round(float(dht_temp), 1)
                    state["humidity"] = round(float(dht_hum), 1)
                    state["dht_ok"] = True

                temp_c = state["temp_c"]
                thermal_alert = bool(temp_c is not None and temp_c >= TEMP_ALERT_C)
                state["thermal_alert"] = thermal_alert

                # Thermal alert rising edge
                if thermal_alert and not prev_thermal_alert:
                    state["last_event_kn"] = THERMAL_ALERT_KN
                    state["last_event_en"] = "Warning! High temperature detected"
                    state["timestamp"] = _now_iso()
                    print("[LabRakshak] THERMAL ALERT triggered: temp_c={0}".format(temp_c))

                # SW1 physical silence button (active LOW, edge-triggered)
                if btn_pressed and not prev_button:
                    state["silenced"] = True
                    _set_pin(BUZZER_PIN, "buzzer", False)
                    state["last_event_kn"] = SILENCED_EVENT_KN
                    state["last_event_en"] = "Alarm silenced by staff (SW1)"
                    state["timestamp"] = _now_iso()
                    print("[LabRakshak] SW1 pressed -> buzzer silenced.")

                # Autonomous edge gas hazard escalation on rising edge
                if gas_alert and not prev_gas_alert:
                    _apply_alert_level_locked(
                        3,
                        event_kn=u"\u0c97\u0c82\u0cad\u0cc0\u0cb0 \u0c85\u0caa\u0cbe\u0caf - \u0c85\u0ca8\u0cbf\u0cb2 \u0cb8\u0ccb\u0cb0\u0cbf\u0c95\u0cc6",
                        event_en="Critical gas anomaly detected (CH0={0}, baseline={1})".format(
                            gas_raw, baseline
                        ),
                    )
                    print(
                        "[LabRakshak] GAS ALERT triggered: raw={0}, baseline={1}".format(
                            gas_raw, baseline
                        )
                    )
                elif not gas_alert and prev_gas_alert:
                    state["last_event_kn"] = u"\u0c85\u0ca8\u0cbf\u0cb2 \u0cae\u0c9f\u0ccd\u0c9f \u0cb8\u0cbe\u0cae\u0cbe\u0ca8\u0ccd\u0caf\u0c95\u0ccd\u0c95\u0cc6 \u0cae\u0cb0\u0cb3\u0cbf\u0ca6\u0cc6"
                    state["last_event_en"] = "Gas reading returned to normal (CH0={0})".format(gas_raw)
                    state["timestamp"] = _now_iso()

                # Motion detected while in Safe state
                if pir_val and not prev_pir and state["alert_level"] == 0:
                    state["last_event_kn"] = ALERT_LABELS[1][0]
                    state["last_event_en"] = "Motion detected by PIR sensor"
                    state["timestamp"] = _now_iso()

            prev_button = btn_pressed
            prev_gas_alert = gas_alert
            prev_pir = pir_val
            prev_thermal_alert = thermal_alert
        except Exception as exc:
            print("[LabRakshak] Polling error: {0}".format(exc))

        stop_event.wait(POLL_INTERVAL_SEC)


# ---------------------------------------------------------------------------
# Flask Application & CORS (Flask < 1.2 Compatible)
# ---------------------------------------------------------------------------
app = Flask(__name__)
app.config["JSON_AS_ASCII"] = False


def _add_cors_headers(response):
    response.headers["Access-Control-Allow-Origin"] = "*"
    response.headers["Access-Control-Allow-Headers"] = "Content-Type, Authorization"
    response.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
    return response


@app.after_request
def after_request_cors(response):
    return _add_cors_headers(response)


def _status_snapshot():
    with state_lock:
        return dict(state)


@app.route("/api/health", methods=["GET", "OPTIONS"])
def api_health():
    if request.method == "OPTIONS":
        return make_response("", 204)
    with state_lock:
        baseline = state["gas_baseline"]
    return jsonify({
        "ok": True,
        "gas_baseline": baseline,
        "uptime_sec": round(time.time() - START_TIME, 2),
    })


@app.route("/api/status", methods=["GET", "OPTIONS"])
def api_status():
    if request.method == "OPTIONS":
        return make_response("", 204)
    return jsonify(_status_snapshot())


@app.route("/api/calibrate_gas", methods=["POST", "OPTIONS"])
def api_calibrate_gas():
    global GAS_BASELINE
    if request.method == "OPTIONS":
        return make_response("", 204)

    live_reading = read_mcp3008(GAS_CHANNEL)
    with state_lock:
        GAS_BASELINE = live_reading
        state["gas_baseline"] = live_reading
        state["gas_raw"] = live_reading
        state["gas_alert"] = False
        state["last_event_kn"] = u"\u0c85\u0ca8\u0cbf\u0cb2 \u0cb8\u0cc6\u0ca8\u0ccd\u0cb8\u0cbe\u0cb0\u0ccd \u0c95\u0ccd\u0caf\u0cbe\u0cb2\u0cbf\u0cac\u0ccd\u0cb0\u0cc7\u0c9f\u0ccd \u0cae\u0cbe\u0ca1\u0cb2\u0cbe\u0c97\u0cbf\u0ca6\u0cc6"
        state["last_event_en"] = "Gas baseline calibrated to CH0={0}".format(live_reading)
        state["timestamp"] = _now_iso()
        snap = dict(state)

    return jsonify({
        "ok": True,
        "gas_baseline": snap["gas_baseline"],
        "gas_raw": snap["gas_raw"],
        "gas_alert": snap["gas_alert"],
        "timestamp": snap["timestamp"],
    })


@app.route("/api/control", methods=["POST", "OPTIONS"])
def api_control():
    if request.method == "OPTIONS":
        return make_response("", 204)

    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"ok": False, "error": "Invalid JSON body"}), 400

    device = payload.get("device")
    value = payload.get("value")

    if not device:
        return jsonify({"ok": False, "error": "Missing 'device' field"}), 400

    with state_lock:
        if device == "led1":
            _set_pin(LED1_PIN, "led1", bool(value))
            state["last_event_en"] = "LED1 set to {0}".format("ON" if state["led1"] else "OFF")
            state["timestamp"] = _now_iso()

        elif device == "led2":
            _set_pin(LED2_PIN, "led2", bool(value))
            state["last_event_en"] = "LED2 set to {0}".format("ON" if state["led2"] else "OFF")
            state["timestamp"] = _now_iso()

        elif device == "relay":
            _set_pin(RELAY_PIN, "relay", bool(value))
            state["last_event_en"] = "Relay set to {0}".format("ON" if state["relay"] else "OFF")
            state["timestamp"] = _now_iso()

        elif device == "buzzer":
            is_on = bool(value)
            if is_on:
                state["silenced"] = False
            _set_pin(BUZZER_PIN, "buzzer", is_on)
            state["last_event_en"] = "Buzzer set to {0}".format("ON" if state["buzzer"] else "OFF")
            state["timestamp"] = _now_iso()

        elif device == "silence":
            is_silenced = True if value is None else bool(value)
            state["silenced"] = is_silenced
            if is_silenced:
                _set_pin(BUZZER_PIN, "buzzer", False)
                state["last_event_kn"] = SILENCED_EVENT_KN
                state["last_event_en"] = "Alarm silenced via API"
            else:
                if state["alert_level"] == 3:
                    _set_pin(BUZZER_PIN, "buzzer", True)
                state["last_event_en"] = "Alarm silence cleared via API"
            state["timestamp"] = _now_iso()

        elif device == "all_off":
            state["silenced"] = False
            state["alert_level"] = 0
            _set_pin(LED1_PIN, "led1", False)
            _set_pin(LED2_PIN, "led2", False)
            _set_pin(RELAY_PIN, "relay", False)
            _set_pin(BUZZER_PIN, "buzzer", False)
            state["last_event_kn"] = ALERT_LABELS[0][0]
            state["last_event_en"] = "All outputs turned OFF"
            state["timestamp"] = _now_iso()

        elif device == "alert_level":
            try:
                level = int(value)
                if level not in ALERT_LABELS:
                    raise ValueError("out of range")
            except (TypeError, ValueError):
                return jsonify({
                    "ok": False,
                    "error": "alert_level value must be 0, 1, 2, or 3",
                }), 400
            _apply_alert_level_locked(level)

        else:
            return jsonify({
                "ok": False,
                "error": "Unknown device '{0}'".format(device),
            }), 400

        snap = dict(state)

    return jsonify({"ok": True, "status": snap})


# ---------------------------------------------------------------------------
# Entrypoint & Signal Handling
# ---------------------------------------------------------------------------
def _handle_signal(signum, frame):
    print("\n[LabRakshak] Received signal {0}, shutting down...".format(signum))
    cleanup_hardware()
    sys.exit(0)


def main():
    atexit.register(cleanup_hardware)
    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    setup_hardware()

    poll_thread = threading.Thread(target=sensor_poll_loop, name="sensor-poller")
    poll_thread.daemon = True
    poll_thread.start()

    print("[LabRakshak] Pi Edge Bridge starting on 0.0.0.0:5000 (GAS_BASELINE={0}, GAS_DELTA={1})".format(
        GAS_BASELINE, GAS_DELTA
    ))

    try:
        app.run(host="0.0.0.0", port=5000, threaded=True, use_reloader=False)
    finally:
        cleanup_hardware()


if __name__ == "__main__":
    main()
