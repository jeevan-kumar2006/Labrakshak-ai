"""
LabRakshak AI - 3-Thread Decoupled Vision Engine (Zero-Lag Streaming + Optional RTX 4050 CUDA)
Architecture:
  - Thread A (_capture_loop): Latest-frame-only capture (drops stale frames, CAP_PROP_BUFFERSIZE=1,
    exponential reconnect backoff, immediately clears vision alerts when stream_ok == False).
  - Thread B (_ai_loop): Throttled YOLOv8-Pose (+ optional YOLOv8n when bag_mode=True) at ~6-8 FPS
    on imgsz=416 (auto CUDA on RTX 4050, graceful CPU fallback). Never blocks the live stream!
  - Thread C (_encode_loop): Smooth ~25-30 FPS MJPEG encoder at 640x480, JPEG quality 70, overlaying
    latest cached detections & HUD onto the newest raw frame.
"""

from __future__ import annotations

import datetime
import math
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from ultralytics import YOLO

try:
    from . import config
except ImportError:
    import config  # type: ignore


# COCO 17-keypoint skeleton pairs for drawing
SKELETON_EDGES: List[Tuple[int, int]] = [
    (0, 1), (0, 2), (1, 3), (2, 4),          # Head
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10), # Arms
    (5, 11), (6, 12), (11, 12),              # Torso
    (11, 13), (13, 15), (12, 14), (14, 16),  # Legs
]

LEFT_SHOULDER = 5
RIGHT_SHOULDER = 6
LEFT_HIP = 11
RIGHT_HIP = 12
KP_CONF_MIN = 0.30

TARGET_CLASS_LABELS: Dict[int, str] = {
    24: "backpack",
    26: "handbag",
    28: "suitcase",
    73: "book",
}

AI_TARGET_INTERVAL_SEC = 0.14   # ~7 FPS AI inference cadence (never blocks video)
AI_IMGSZ = 416                  # Fast inference resolution
STREAM_TARGET_WIDTH = 640
STREAM_TARGET_HEIGHT = 480
STREAM_JPEG_QUALITY = 70
RECONNECT_BASE_SEC = 0.5
RECONNECT_MAX_SEC = 5.0


def _now_iso() -> str:
    return datetime.datetime.now().strftime("%Y-%m-%dT%H:%M:%S")


class VisionEngine:
    """3-thread decoupled vision pipeline (Capture -> Throttled AI -> Smooth MJPEG Encoder)."""

    def __init__(self, initial_source: Optional[str] = None) -> None:
        self._source_str: str = str(
            initial_source if initial_source is not None else config.VIDEO_SOURCE
        ).strip()
        self._source_changed = threading.Event()
        self._stop_event = threading.Event()
        self._state_lock = threading.Lock()
        self._frame_cond = threading.Condition()

        # Single-slot latest-frame-only buffer written by Thread A (Capture)
        self._raw_frame_cond = threading.Condition()
        self._latest_frame: Optional[np.ndarray] = None
        self._raw_frame_id: int = 0
        self._raw_frame_source: str = self._source_str
        self._stream_live: bool = False

        # Latest cached AI detections written by Thread B (AI), read by Thread C (Encoder)
        self._det_lock = threading.Lock()
        self._latest_detections: Dict[str, Any] = {
            "persons": [],
            "objects": [],
            "person_count": 0,
            "fall_detected": False,
            "abandoned_bag": False,
            "suspicious_detected": False,
            "ai_fps": 0.0,
        }

        # Device selection: auto-detect CUDA (RTX 4050) with graceful CPU fallback
        self.cuda_available: bool = torch.cuda.is_available()
        if self.cuda_available:
            self.device: Any = "cuda"
            self.use_half: bool = True
            self.device_name: str = torch.cuda.get_device_name(0)
        else:
            self.device = "cpu"
            self.use_half = False
            self.device_name = "CPU"

        print(
            f"[LabRakshak Vision] Loading {config.MODEL_NAME} + {config.OBJECT_MODEL_NAME} "
            f"on {self.device_name} (device={self.device}, imgsz={AI_IMGSZ})..."
        )
        self.model = YOLO(config.MODEL_NAME)
        self.obj_model = YOLO(config.OBJECT_MODEL_NAME)
        if self.cuda_available:
            self.model.to("cuda:0")
            self.obj_model.to("cuda:0")

        # Mode flags
        self._bag_mode: bool = False
        self._suspicious_mode: bool = False
        self._after_hours_mode: bool = False

        # Temporal trackers (always reset when stream drops)
        self._fall_start_time: Optional[float] = None
        self._bag_unattended_start: Optional[float] = None
        self._bag_mode_flag_until: float = 0.0
        self._linger_start_time: Optional[float] = None
        self._rapid_move_until: float = 0.0
        self._prev_centroid: Optional[Tuple[float, float, float]] = None
        self._prev_gray_small: Optional[np.ndarray] = None
        self._cached_objects: List[Dict[str, Any]] = []
        self._bag_frame_counter: int = 0

        # Latest encoded MJPEG frame and sequence counter
        self._latest_jpeg: Optional[bytes] = self._encode_placeholder(
            f"Initializing stream: {self._source_str}"
        )
        self._frame_seq: int = 0

        # Shared telemetry state
        self._state: Dict[str, Any] = {
            "person_count": 0,
            "fall_detected": False,
            "bag_mode": False,
            "suspicious_mode": False,
            "after_hours_mode": False,
            "abandoned_bag": False,
            "suspicious_detected": False,
            "detected_objects": [],
            "fps": 0.0,
            "vram_used_mb": self._get_vram_mb(),
            "device_name": self.device_name,
            "stream_ok": False,
            "video_source": self._source_str,
            "timestamp": _now_iso(),
        }

        self._capture_thread: Optional[threading.Thread] = None
        self._ai_thread: Optional[threading.Thread] = None
        self._encode_thread: Optional[threading.Thread] = None

    @property
    def bag_mode(self) -> bool:
        return self._bag_mode

    # ------------------------------------------------------------------
    # Lifecycle & Mode Control
    # ------------------------------------------------------------------
    def start(self) -> None:
        self._stop_event.clear()
        if self._capture_thread is None or not self._capture_thread.is_alive():
            self._capture_thread = threading.Thread(
                target=self._capture_loop, name="vision-capture", daemon=True
            )
            self._capture_thread.start()
        if self._ai_thread is None or not self._ai_thread.is_alive():
            self._ai_thread = threading.Thread(
                target=self._ai_loop, name="vision-ai", daemon=True
            )
            self._ai_thread.start()
        if self._encode_thread is None or not self._encode_thread.is_alive():
            self._encode_thread = threading.Thread(
                target=self._encode_loop, name="vision-encoder", daemon=True
            )
            self._encode_thread.start()

    def request_stop(self) -> None:
        """Non-blocking stop signal so streaming generators exit immediately on Ctrl+C."""
        self._stop_event.set()
        self._source_changed.set()
        with self._raw_frame_cond:
            self._raw_frame_cond.notify_all()
        with self._frame_cond:
            self._frame_cond.notify_all()

    def stop(self) -> None:
        self.request_stop()
        for t in (self._encode_thread, self._ai_thread, self._capture_thread):
            if t is not None and t.is_alive():
                t.join(timeout=1.5)
        with self._raw_frame_cond:
            self._raw_frame_cond.notify_all()
        with self._frame_cond:
            self._frame_cond.notify_all()

    def _clear_vision_detections(self, mark_offline: bool = True) -> None:
        """Immediately clear all stale detections & alerts when camera stream is offline."""
        self._fall_start_time = None
        self._bag_unattended_start = None
        self._bag_mode_flag_until = 0.0
        self._linger_start_time = None
        self._rapid_move_until = 0.0
        self._prev_centroid = None
        self._prev_gray_small = None
        self._cached_objects = []
        self._bag_frame_counter = 0

        with self._det_lock:
            self._latest_detections = {
                "persons": [],
                "objects": [],
                "person_count": 0,
                "fall_detected": False,
                "abandoned_bag": False,
                "suspicious_detected": False,
                "ai_fps": 0.0,
            }

        with self._state_lock:
            if mark_offline:
                self._state["stream_ok"] = False
                self._state["fps"] = 0.0
            self._state["person_count"] = 0
            self._state["fall_detected"] = False
            self._state["abandoned_bag"] = False
            self._state["suspicious_detected"] = False
            self._state["detected_objects"] = []
            self._state["timestamp"] = _now_iso()

    def set_modes(
        self,
        bag_mode: Optional[bool] = None,
        suspicious_mode: Optional[bool] = None,
        after_hours_mode: Optional[bool] = None,
    ) -> Dict[str, bool]:
        with self._state_lock:
            if bag_mode is not None:
                self._bag_mode = bool(bag_mode)
                if not self._bag_mode:
                    self._bag_unattended_start = None
                    self._bag_mode_flag_until = 0.0
                    self._cached_objects = []
                    self._state["abandoned_bag"] = False
                    self._state["detected_objects"] = []
            if suspicious_mode is not None:
                self._suspicious_mode = bool(suspicious_mode)
                if not self._suspicious_mode:
                    self._linger_start_time = None
                    self._rapid_move_until = 0.0
                    if not self._after_hours_mode:
                        self._state["suspicious_detected"] = False
            if after_hours_mode is not None:
                self._after_hours_mode = bool(after_hours_mode)
                if not self._after_hours_mode and not self._suspicious_mode:
                    self._state["suspicious_detected"] = False

            self._state["bag_mode"] = self._bag_mode
            self._state["suspicious_mode"] = self._suspicious_mode
            self._state["after_hours_mode"] = self._after_hours_mode
            self._state["timestamp"] = _now_iso()

            return {
                "bag_mode": self._bag_mode,
                "suspicious_mode": self._suspicious_mode,
                "after_hours_mode": self._after_hours_mode,
            }

    def reset_modes(self) -> Dict[str, bool]:
        return self.set_modes(
            bag_mode=False, suspicious_mode=False, after_hours_mode=False
        )

    def set_source(self, new_source: str) -> str:
        """Hot-swap the active video source without restarting FastAPI."""
        cleaned = str(new_source).strip()
        with self._raw_frame_cond:
            self._latest_frame = None
            self._stream_live = False
        with self._state_lock:
            self._source_str = cleaned
            self._state["video_source"] = cleaned
        self._clear_vision_detections(mark_offline=True)
        self._publish_frame(self._encode_placeholder(f"Switching source to: {cleaned}"))
        self._source_changed.set()
        print(f"[LabRakshak Vision] Hot-swapping video source -> {cleaned}")
        return cleaned

    def get_state(self) -> Dict[str, Any]:
        with self._state_lock:
            snap = dict(self._state)
            snap["detected_objects"] = list(self._state["detected_objects"])
            # Double-guard: never emit stale detections when stream is offline
            if not snap.get("stream_ok", False):
                snap["person_count"] = 0
                snap["fall_detected"] = False
                snap["abandoned_bag"] = False
                snap["suspicious_detected"] = False
                snap["detected_objects"] = []
            return snap

    def get_health(self) -> Dict[str, Any]:
        with self._state_lock:
            return {
                "ok": True,
                "cuda_available": self.cuda_available,
                "device_name": self.device_name,
                "fp16": self.use_half,
                "model_name": config.MODEL_NAME,
                "object_model_name": config.OBJECT_MODEL_NAME,
                "video_source": self._state["video_source"],
                "stream_ok": self._state["stream_ok"],
            }

    def get_latest_jpeg(self) -> Optional[bytes]:
        """Return latest live JPEG snapshot bytes if camera stream is active, else None."""
        with self._raw_frame_cond:
            if not self._stream_live:
                return None
        with self._frame_cond:
            return self._latest_jpeg

    def frame_generator(self):
        """Yield multipart MJPEG chunks to FastAPI StreamingResponse."""
        last_seq = -1
        while not self._stop_event.is_set():
            with self._frame_cond:
                if self._frame_seq == last_seq and not self._stop_event.is_set():
                    self._frame_cond.wait(timeout=0.4)
                if self._stop_event.is_set():
                    break
                jpeg = self._latest_jpeg
                last_seq = self._frame_seq

            if jpeg:
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n"
                )

    # ------------------------------------------------------------------
    # Internal Helpers
    # ------------------------------------------------------------------
    def _get_vram_mb(self) -> float:
        if not self.cuda_available:
            return 0.0
        try:
            return round(torch.cuda.memory_allocated(0) / (1024.0 * 1024.0), 1)
        except Exception:
            return 0.0

    def _publish_frame(self, jpeg_bytes: Optional[bytes]) -> None:
        if not jpeg_bytes:
            return
        with self._frame_cond:
            self._latest_jpeg = jpeg_bytes
            self._frame_seq += 1
            self._frame_cond.notify_all()

    def _encode_jpeg(self, frame: np.ndarray) -> Optional[bytes]:
        ok, buf = cv2.imencode(
            ".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), STREAM_JPEG_QUALITY]
        )
        return buf.tobytes() if ok else None

    def _encode_placeholder(self, message: str) -> Optional[bytes]:
        canvas = np.zeros((STREAM_TARGET_HEIGHT, STREAM_TARGET_WIDTH, 3), dtype=np.uint8)
        canvas[:] = (18, 21, 28)
        cv2.putText(
            canvas,
            "LabRakshak AI - Camera Standby",
            (24, 52),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.78,
            (80, 210, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            message[:58],
            (24, 240),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            (225, 232, 242),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            f"Device: {self._abbreviate_gpu_name(self.device_name)} | {_now_iso()}",
            (24, 448),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (145, 155, 172),
            1,
            cv2.LINE_AA,
        )
        return self._encode_jpeg(canvas)

    def _open_capture(self, source_str: str) -> cv2.VideoCapture:
        parsed = config.parse_video_source(source_str)
        if isinstance(parsed, int):
            cap = cv2.VideoCapture(parsed, cv2.CAP_DSHOW)
            if not cap.isOpened():
                cap = cv2.VideoCapture(parsed)
        else:
            cap = cv2.VideoCapture(parsed)

        try:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:
            pass
        return cap

    @staticmethod
    def _abbreviate_gpu_name(name: str) -> str:
        short = name.replace("NVIDIA GeForce ", "").replace("NVIDIA ", "")
        short = short.replace(" Laptop GPU", "").replace(" GPU", "").strip()
        return short or name

    @staticmethod
    def _has_valid_person_keypoints(
        kp_xy: Optional[np.ndarray], kp_conf: Optional[np.ndarray]
    ) -> bool:
        if kp_xy is None or len(kp_xy) == 0:
            return False
        valid_count = 0
        for idx in range(len(kp_xy)):
            px, py = float(kp_xy[idx][0]), float(kp_xy[idx][1])
            if px <= 0.0 and py <= 0.0:
                continue
            if kp_conf is None or float(kp_conf[idx]) >= config.PERSON_KP_CONF_MIN:
                valid_count += 1
                if valid_count >= config.PERSON_MIN_KEYPOINTS:
                    return True
        return False

    @staticmethod
    def _is_person_horizontal(
        box_xyxy: np.ndarray,
        kp_xy: Optional[np.ndarray],
        kp_conf: Optional[np.ndarray],
    ) -> bool:
        if kp_xy is None or len(kp_xy) < 13:
            return False

        min_conf = config.FALL_KP_CONF_MIN

        def _avg_point(idx_a: int, idx_b: int) -> Optional[Tuple[float, float]]:
            pts = []
            for idx in (idx_a, idx_b):
                conf_ok = True if kp_conf is None else float(kp_conf[idx]) >= min_conf
                px, py = float(kp_xy[idx][0]), float(kp_xy[idx][1])
                if conf_ok and (px > 0.0 or py > 0.0):
                    pts.append((px, py))
            if not pts:
                return None
            return (
                sum(p[0] for p in pts) / len(pts),
                sum(p[1] for p in pts) / len(pts),
            )

        shoulder = _avg_point(LEFT_SHOULDER, RIGHT_SHOULDER)
        hip = _avg_point(LEFT_HIP, RIGHT_HIP)
        if shoulder is None or hip is None:
            return False

        x1, y1, x2, y2 = box_xyxy
        w = max(float(x2 - x1), 1.0)
        h = max(float(y2 - y1), 1.0)
        if (w / h) > config.FALL_ASPECT_RATIO:
            return True

        dx = abs(hip[0] - shoulder[0])
        dy = abs(hip[1] - shoulder[1])
        torso_len = math.hypot(dx, dy)
        if torso_len > 15.0 and (dy / torso_len) < config.FALL_TORSO_VERTICAL_RATIO:
            return True

        return False

    def _detect_frame_motion(self, frame: np.ndarray) -> bool:
        small = cv2.resize(frame, (160, 90))
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (5, 5), 0)
        if self._prev_gray_small is None:
            self._prev_gray_small = gray
            return False
        diff = cv2.absdiff(self._prev_gray_small, gray)
        self._prev_gray_small = gray
        return float(np.mean(diff)) >= 3.2

    def _run_object_detection(self, frame: np.ndarray) -> List[Dict[str, Any]]:
        detected: List[Dict[str, Any]] = []
        try:
            results = self.obj_model.predict(
                frame,
                device=self.device,
                imgsz=AI_IMGSZ,
                conf=config.OBJ_CONF_THRESHOLD,
                classes=list(config.TARGET_OBJECT_CLASSES),
                verbose=False,
            )
            if results and results[0].boxes is not None and len(results[0].boxes) > 0:
                boxes = results[0].boxes
                xyxy_all = boxes.xyxy.detach().cpu().numpy()
                conf_all = boxes.conf.detach().cpu().numpy()
                cls_all = boxes.cls.detach().cpu().numpy()
                for i in range(len(xyxy_all)):
                    cid = int(cls_all[i])
                    if cid not in TARGET_CLASS_LABELS:
                        continue
                    x1, y1, x2, y2 = [int(v) for v in xyxy_all[i]]
                    detected.append(
                        {
                            "class_id": cid,
                            "label": TARGET_CLASS_LABELS[cid],
                            "conf": round(float(conf_all[i]), 2),
                            "bbox": [x1, y1, x2, y2],
                        }
                    )
        except Exception as exc:
            print(f"[LabRakshak Vision] Object detection error: {exc}")
        return detected

    @staticmethod
    def _draw_skeleton(
        frame: np.ndarray,
        kp_xy: np.ndarray,
        kp_conf: Optional[np.ndarray],
        color: Tuple[int, int, int],
    ) -> None:
        num_kp = len(kp_xy)
        for idx_a, idx_b in SKELETON_EDGES:
            if idx_a >= num_kp or idx_b >= num_kp:
                continue
            if kp_conf is not None and (
                float(kp_conf[idx_a]) < KP_CONF_MIN or float(kp_conf[idx_b]) < KP_CONF_MIN
            ):
                continue
            xa, ya = int(kp_xy[idx_a][0]), int(kp_xy[idx_a][1])
            xb, yb = int(kp_xy[idx_b][0]), int(kp_xy[idx_b][1])
            if (xa == 0 and ya == 0) or (xb == 0 and yb == 0):
                continue
            cv2.line(frame, (xa, ya), (xb, yb), color, 2, cv2.LINE_AA)

        for idx in range(num_kp):
            if kp_conf is not None and float(kp_conf[idx]) < KP_CONF_MIN:
                continue
            x, y = int(kp_xy[idx][0]), int(kp_xy[idx][1])
            if x == 0 and y == 0:
                continue
            cv2.circle(frame, (x, y), 3, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(frame, (x, y), 4, color, 1, cv2.LINE_AA)

    @staticmethod
    def _draw_objects(
        frame: np.ndarray, objects: List[Dict[str, Any]], bag_mode: bool
    ) -> None:
        color = (0, 185, 255) if bag_mode else (210, 180, 60)
        for obj in objects:
            x1, y1, x2, y2 = obj["bbox"]
            label = f"{obj['label'].upper()} {obj['conf']:.2f}"
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(
                frame,
                label,
                (x1, max(20, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                color,
                2,
                cv2.LINE_AA,
            )

    def _draw_hud(
        self,
        frame: np.ndarray,
        person_count: int,
        fps: float,
        fall_detected: bool,
        abandoned_bag: bool,
        suspicious_detected: bool,
        suspicious_mode: bool,
    ) -> None:
        h, w = frame.shape[:2]

        if suspicious_mode:
            zx1, zy1 = int(w * 0.25), int(h * 0.20)
            zx2, zy2 = int(w * 0.75), int(h * 0.80)
            zone_color = (0, 140, 255) if suspicious_detected else (120, 165, 210)
            cv2.rectangle(frame, (zx1, zy1), (zx2, zy2), zone_color, 1)

        bar_h = 30
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, bar_h), (14, 17, 23), -1)
        cv2.addWeighted(overlay, 0.70, frame, 0.30, 0, frame)

        gpu_short = self._abbreviate_gpu_name(self.device_name)
        hud_text = f"LabRakshak AI | Count: {person_count} | {fps:.0f} FPS | {gpu_short}"
        font = cv2.FONT_HERSHEY_SIMPLEX
        cv2.putText(
            frame,
            hud_text,
            (10, 20),
            font,
            0.46,
            (235, 245, 255),
            1,
            cv2.LINE_AA,
        )

        banner_text = None
        banner_bgr = (0, 20, 220)
        if fall_detected:
            banner_text = "ALERT: FALL DETECTED"
            banner_bgr = (0, 20, 220)
        elif suspicious_detected:
            banner_text = "WARNING: SUSPICIOUS ACTIVITY"
            banner_bgr = (0, 110, 235)
        elif abandoned_bag:
            banner_text = "WARNING: UNATTENDED BAG"
            banner_bgr = (0, 145, 230)

        if banner_text:
            banner_overlay = frame.copy()
            cv2.rectangle(banner_overlay, (0, h - 42), (w, h), banner_bgr, -1)
            cv2.addWeighted(banner_overlay, 0.82, frame, 0.18, 0, frame)
            (warn_w, warn_h), _ = cv2.getTextSize(banner_text, font, 0.62, 2)
            cv2.putText(
                frame,
                banner_text,
                (max(10, (w - warn_w) // 2), h - (42 - warn_h) // 2),
                font,
                0.62,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

    # ------------------------------------------------------------------
    # THREAD A: Non-Blocking Capture (Latest-Frame-Only + Backoff Reconnect)
    # ------------------------------------------------------------------
    def _capture_loop(self) -> None:
        cap: Optional[cv2.VideoCapture] = None
        backoff = RECONNECT_BASE_SEC

        while not self._stop_event.is_set():
            if self._source_changed.is_set():
                self._source_changed.clear()
                backoff = RECONNECT_BASE_SEC
                if cap is not None:
                    cap.release()
                    cap = None
                with self._raw_frame_cond:
                    self._latest_frame = None
                    self._stream_live = False
                self._clear_vision_detections(mark_offline=True)

            with self._state_lock:
                current_source = self._source_str

            is_file = config.is_local_video_file(current_source)

            if cap is None or not cap.isOpened():
                cap = self._open_capture(current_source)
                if not cap.isOpened():
                    cap.release()
                    cap = None
                    with self._raw_frame_cond:
                        self._latest_frame = None
                        self._stream_live = False
                    self._clear_vision_detections(mark_offline=True)
                    self._publish_frame(
                        self._encode_placeholder(
                            f"Reconnecting ({backoff:.1f}s) -> {current_source}"
                        )
                    )
                    self._source_changed.wait(timeout=backoff)
                    backoff = min(backoff * 1.8, RECONNECT_MAX_SEC)
                    continue

                backoff = RECONNECT_BASE_SEC
                print(f"[LabRakshak Vision] Connected to video source: {current_source}")

            ret, frame = cap.read()
            if not ret or frame is None:
                if is_file:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    ret, frame = cap.read()
                if not ret or frame is None:
                    print(
                        f"[LabRakshak Vision] Stream dropped ({current_source}); "
                        f"reconnecting in {backoff:.1f}s..."
                    )
                    cap.release()
                    cap = None
                    with self._raw_frame_cond:
                        self._latest_frame = None
                        self._stream_live = False
                    self._clear_vision_detections(mark_offline=True)
                    self._publish_frame(
                        self._encode_placeholder(
                            f"Stream dropped - reconnecting ({backoff:.1f}s)..."
                        )
                    )
                    self._source_changed.wait(timeout=backoff)
                    backoff = min(backoff * 1.8, RECONNECT_MAX_SEC)
                    continue

            # Resize once at capture into balanced 640x480 so AI & Encoder share zero-lag frames
            if (
                frame.shape[1] != STREAM_TARGET_WIDTH
                or frame.shape[0] != STREAM_TARGET_HEIGHT
            ):
                frame = cv2.resize(
                    frame,
                    (STREAM_TARGET_WIDTH, STREAM_TARGET_HEIGHT),
                    interpolation=cv2.INTER_LINEAR,
                )

            with self._raw_frame_cond:
                self._latest_frame = frame
                self._raw_frame_source = current_source
                self._stream_live = True
                self._raw_frame_id += 1
                self._raw_frame_cond.notify_all()

            if is_file:
                self._stop_event.wait(0.030)

        if cap is not None:
            cap.release()

    # ------------------------------------------------------------------
    # THREAD B: Throttled AI / YOLO Inference (~6-8 FPS, Never Blocks Stream)
    # ------------------------------------------------------------------
    def _ai_loop(self) -> None:
        last_processed_id = -1
        last_ai_ts = time.perf_counter()

        while not self._stop_event.is_set():
            loop_start = time.perf_counter()

            with self._raw_frame_cond:
                if (
                    not self._stream_live
                    or self._latest_frame is None
                    or self._raw_frame_id == last_processed_id
                ):
                    self._raw_frame_cond.wait(timeout=0.20)
                if (
                    self._stop_event.is_set()
                    or not self._stream_live
                    or self._latest_frame is None
                    or self._raw_frame_id == last_processed_id
                ):
                    continue
                frame = self._latest_frame.copy()
                current_source = self._raw_frame_source
                last_processed_id = self._raw_frame_id

            with self._state_lock:
                bag_mode = self._bag_mode
                suspicious_mode = self._suspicious_mode
                after_hours_mode = self._after_hours_mode

            frame_h, frame_w = frame.shape[:2]
            frame_motion = self._detect_frame_motion(frame) if bag_mode else False

            try:
                results = self.model.predict(
                    frame,
                    device=self.device,
                    imgsz=AI_IMGSZ,
                    conf=config.CONF_THRESHOLD,
                    verbose=False,
                )
            except Exception as exc:
                print(f"[LabRakshak Vision] Pose inference error: {exc}")
                self._stop_event.wait(0.1)
                continue

            # Optional bag/book detector: ONLY when bag_mode is True, once every 10 AI ticks
            if bag_mode:
                if (
                    self._bag_frame_counter % max(1, config.OBJ_DETECT_EVERY_N_FRAMES)
                ) == 0:
                    self._cached_objects = self._run_object_detection(frame)
                self._bag_frame_counter += 1
                detected_objects = list(self._cached_objects)
            else:
                self._bag_frame_counter = 0
                self._cached_objects = []
                detected_objects = []

            persons_draw: List[Dict[str, Any]] = []
            person_count = 0
            raw_fall_frame = False
            primary_centroid: Optional[Tuple[float, float]] = None
            largest_area = 0.0

            if results:
                res = results[0]
                boxes = res.boxes
                keypoints = res.keypoints

                if boxes is not None and len(boxes) > 0:
                    xyxy_all = boxes.xyxy.detach().cpu().numpy()
                    conf_all = boxes.conf.detach().cpu().numpy()
                    kp_xy_all = (
                        keypoints.xy.detach().cpu().numpy()
                        if (keypoints is not None and keypoints.xy is not None)
                        else None
                    )
                    kp_conf_all = (
                        keypoints.conf.detach().cpu().numpy()
                        if (keypoints is not None and keypoints.conf is not None)
                        else None
                    )

                    for i in range(len(xyxy_all)):
                        score = float(conf_all[i])
                        if score < config.CONF_THRESHOLD:
                            continue

                        kp_xy = (
                            kp_xy_all[i]
                            if kp_xy_all is not None and i < len(kp_xy_all)
                            else None
                        )
                        kp_conf = (
                            kp_conf_all[i]
                            if kp_conf_all is not None and i < len(kp_conf_all)
                            else None
                        )

                        if not self._has_valid_person_keypoints(kp_xy, kp_conf):
                            continue

                        person_count += 1
                        box = xyxy_all[i]
                        x1, y1, x2, y2 = int(box[0]), int(box[1]), int(box[2]), int(box[3])
                        area = max(0.0, float((x2 - x1) * (y2 - y1)))
                        if area >= largest_area:
                            largest_area = area
                            primary_centroid = ((x1 + x2) / 2.0, (y1 + y2) / 2.0)

                        is_horizontal = self._is_person_horizontal(box, kp_xy, kp_conf)
                        if is_horizontal:
                            raw_fall_frame = True

                        persons_draw.append(
                            {
                                "bbox": (x1, y1, x2, y2),
                                "score": score,
                                "is_horizontal": is_horizontal,
                                "kp_xy": kp_xy,
                                "kp_conf": kp_conf,
                            }
                        )

            now_mono = time.monotonic()

            # Fall 1.0s debounce
            if raw_fall_frame:
                if self._fall_start_time is None:
                    self._fall_start_time = now_mono
                fall_detected = (now_mono - self._fall_start_time) >= config.FALL_DEBOUNCE_SEC
            else:
                self._fall_start_time = None
                fall_detected = False

            # Bag / Object Mode Logic
            abandoned_bag = False
            if bag_mode and len(detected_objects) > 0:
                if person_count == 0:
                    if self._bag_unattended_start is None:
                        self._bag_unattended_start = now_mono
                    if (now_mono - self._bag_unattended_start) >= config.ABANDONED_BAG_SEC:
                        abandoned_bag = True
                else:
                    self._bag_unattended_start = None
                if frame_motion:
                    self._bag_mode_flag_until = now_mono + 3.0
                if now_mono < self._bag_mode_flag_until:
                    abandoned_bag = True
            else:
                self._bag_unattended_start = None
                if not bag_mode:
                    self._bag_mode_flag_until = 0.0

            # Suspicious Activity & After-Hours Logic (strictly gated on live stream)
            suspicious_detected = False
            if after_hours_mode and person_count > 0:
                suspicious_detected = True

            if suspicious_mode:
                if primary_centroid is not None:
                    cx, cy = primary_centroid
                    if self._prev_centroid is not None:
                        px, py, pts = self._prev_centroid
                        dt_c = max(now_mono - pts, 1e-3)
                        speed = math.hypot(cx - px, cy - py) / dt_c
                        if (speed / max(float(frame_w), 1.0)) >= config.SUSPICIOUS_SPEED_RATIO:
                            self._rapid_move_until = now_mono + 2.5
                    self._prev_centroid = (cx, cy, now_mono)

                    in_center = (
                        (0.25 * frame_w) <= cx <= (0.75 * frame_w)
                        and (0.20 * frame_h) <= cy <= (0.80 * frame_h)
                    )
                    if in_center:
                        if self._linger_start_time is None:
                            self._linger_start_time = now_mono
                        if (now_mono - self._linger_start_time) >= config.SUSPICIOUS_LINGER_SEC:
                            suspicious_detected = True
                    else:
                        self._linger_start_time = None
                else:
                    self._prev_centroid = None
                    self._linger_start_time = None

                if now_mono < self._rapid_move_until:
                    suspicious_detected = True
            else:
                self._prev_centroid = None
                self._linger_start_time = None
                self._rapid_move_until = 0.0

            # If stream dropped during inference, discard stale results immediately
            with self._raw_frame_cond:
                still_live = self._stream_live
            if not still_live:
                self._clear_vision_detections(mark_offline=True)
                continue

            now_perf = time.perf_counter()
            ai_fps = 1.0 / max(now_perf - last_ai_ts, 1e-6)
            last_ai_ts = now_perf

            with self._det_lock:
                self._latest_detections = {
                    "persons": persons_draw,
                    "objects": detected_objects,
                    "person_count": person_count,
                    "fall_detected": fall_detected,
                    "abandoned_bag": abandoned_bag,
                    "suspicious_detected": suspicious_detected,
                    "ai_fps": round(ai_fps, 1),
                }

            vram_mb = self._get_vram_mb()
            with self._state_lock:
                self._state["person_count"] = person_count
                self._state["fall_detected"] = fall_detected
                self._state["bag_mode"] = self._bag_mode
                self._state["suspicious_mode"] = self._suspicious_mode
                self._state["after_hours_mode"] = self._after_hours_mode
                self._state["abandoned_bag"] = abandoned_bag
                self._state["suspicious_detected"] = suspicious_detected
                self._state["detected_objects"] = detected_objects
                self._state["vram_used_mb"] = vram_mb
                self._state["device_name"] = self.device_name
                self._state["stream_ok"] = True
                self._state["video_source"] = current_source
                self._state["timestamp"] = _now_iso()

            # Throttle AI cadence (~7 FPS) so GPU/CPU stays cool and encoder stays silky smooth
            elapsed = time.perf_counter() - loop_start
            sleep_for = AI_TARGET_INTERVAL_SEC - elapsed
            if sleep_for > 0.005:
                self._stop_event.wait(sleep_for)

    # ------------------------------------------------------------------
    # THREAD C: Silky Smooth MJPEG Stream Encoder (~25-30 FPS)
    # ------------------------------------------------------------------
    def _encode_loop(self) -> None:
        last_encoded_id = -1
        ema_fps = 0.0
        last_ts = time.perf_counter()

        while not self._stop_event.is_set():
            with self._raw_frame_cond:
                if (
                    not self._stream_live
                    or self._latest_frame is None
                    or self._raw_frame_id == last_encoded_id
                ):
                    self._raw_frame_cond.wait(timeout=0.15)
                if (
                    self._stop_event.is_set()
                    or not self._stream_live
                    or self._latest_frame is None
                    or self._raw_frame_id == last_encoded_id
                ):
                    continue
                annotated = self._latest_frame.copy()
                last_encoded_id = self._raw_frame_id

            with self._det_lock:
                det = dict(self._latest_detections)
            with self._state_lock:
                bag_mode = self._bag_mode
                suspicious_mode = self._suspicious_mode

            for p in det["persons"]:
                x1, y1, x2, y2 = p["bbox"]
                color = (0, 40, 255) if p["is_horizontal"] else (0, 220, 110)
                cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
                lbl = (
                    f"FALL {p['score']:.2f}"
                    if p["is_horizontal"]
                    else f"PERSON {p['score']:.2f}"
                )
                cv2.putText(
                    annotated,
                    lbl,
                    (x1, max(20, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.50,
                    color,
                    2,
                    cv2.LINE_AA,
                )
                if p["kp_xy"] is not None:
                    self._draw_skeleton(annotated, p["kp_xy"], p["kp_conf"], color)

            if det["objects"]:
                self._draw_objects(annotated, det["objects"], bag_mode)

            now_perf = time.perf_counter()
            inst_fps = 1.0 / max(now_perf - last_ts, 1e-6)
            last_ts = now_perf
            ema_fps = inst_fps if ema_fps == 0.0 else (0.85 * ema_fps + 0.15 * inst_fps)

            self._draw_hud(
                annotated,
                det["person_count"],
                ema_fps,
                det["fall_detected"],
                det["abandoned_bag"],
                det["suspicious_detected"],
                suspicious_mode,
            )

            self._publish_frame(self._encode_jpeg(annotated))

            with self._state_lock:
                self._state["fps"] = round(ema_fps, 1)
                self._state["stream_ok"] = True
                self._state["timestamp"] = _now_iso()
