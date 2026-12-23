"""
LabRakshak AI - Kannada Voice-to-Incident Black Box (Persistent Auto Timeline)
Stores up to 200 latest safety incidents in data/incidents.json with IST timestamps,
optional JPEG thumbnails in data/snapshots/, and UTF-8 BOM CSV export for Excel.
"""

from __future__ import annotations

import csv
import datetime
import io
import json
import threading
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional


IST_TZ = datetime.timezone(datetime.timedelta(hours=5, minutes=30))
MAX_INCIDENTS = 200


def _now_ist_str() -> str:
    return datetime.datetime.now(IST_TZ).strftime("%Y-%m-%d %H:%M:%S IST")


class IncidentStore:
    """Thread-safe persistent JSON incident log + JPEG snapshot store."""

    def __init__(self, data_dir: Optional[Path] = None) -> None:
        base_dir = data_dir or (Path(__file__).resolve().parent.parent / "data")
        self.data_dir = Path(base_dir)
        self.snapshots_dir = self.data_dir / "snapshots"
        self.log_path = self.data_dir / "incidents.json"

        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.snapshots_dir.mkdir(parents=True, exist_ok=True)

        self._lock = threading.Lock()
        self._incidents: List[Dict[str, Any]] = self._load_from_disk()

    def _load_from_disk(self) -> List[Dict[str, Any]]:
        if not self.log_path.exists():
            return []
        try:
            raw = self.log_path.read_text(encoding="utf-8")
            parsed = json.loads(raw)
            if isinstance(parsed, list):
                return parsed[:MAX_INCIDENTS]
        except Exception as exc:
            print(f"[LabRakshak Incidents] Failed loading {self.log_path}: {exc}")
        return []

    def _save_to_disk_locked(self) -> None:
        tmp_path = self.log_path.with_suffix(".tmp.json")
        try:
            tmp_path.write_text(
                json.dumps(self._incidents, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            tmp_path.replace(self.log_path)
        except Exception as exc:
            print(f"[LabRakshak Incidents] Failed saving {self.log_path}: {exc}")

    def add_incident(
        self,
        event_type: str,
        title_kn: str,
        spoken_kn: str,
        temp_c: Any = None,
        humidity: Any = None,
        gas_raw: Any = None,
        person_count: int = 0,
        snapshot_jpeg: Optional[bytes] = None,
    ) -> Dict[str, Any]:
        inc_id = uuid.uuid4().hex[:10]
        snapshot_url: Optional[str] = None
        snapshot_file: Optional[str] = None

        if snapshot_jpeg:
            fname = f"{inc_id}.jpg"
            try:
                (self.snapshots_dir / fname).write_bytes(snapshot_jpeg)
                snapshot_file = fname
                snapshot_url = f"/api/incidents/snapshot/{fname}"
            except Exception as exc:
                print(f"[LabRakshak Incidents] Failed writing snapshot: {exc}")

        entry: Dict[str, Any] = {
            "id": inc_id,
            "timestamp": _now_ist_str(),
            "event_type": str(event_type),
            "title_kn": str(title_kn),
            "spoken_kn": str(spoken_kn),
            "temp_c": temp_c,
            "humidity": humidity,
            "gas_raw": gas_raw,
            "person_count": int(person_count or 0),
            "snapshot_url": snapshot_url,
            "snapshot_file": snapshot_file,
        }

        with self._lock:
            self._incidents.insert(0, entry)
            if len(self._incidents) > MAX_INCIDENTS:
                dropped = self._incidents[MAX_INCIDENTS:]
                self._incidents = self._incidents[:MAX_INCIDENTS]
                for old in dropped:
                    old_file = old.get("snapshot_file")
                    if old_file:
                        try:
                            (self.snapshots_dir / old_file).unlink(missing_ok=True)
                        except OSError:
                            pass
            self._save_to_disk_locked()

        return dict(entry)

    def list_incidents(self, limit: int = MAX_INCIDENTS) -> List[Dict[str, Any]]:
        with self._lock:
            return [dict(item) for item in self._incidents[:limit]]

    def clear_incidents(self) -> int:
        with self._lock:
            count = len(self._incidents)
            for item in self._incidents:
                fname = item.get("snapshot_file")
                if fname:
                    try:
                        (self.snapshots_dir / fname).unlink(missing_ok=True)
                    except OSError:
                        pass
            self._incidents = []
            self._save_to_disk_locked()
            return count

    def get_snapshot_path(self, filename: str) -> Optional[Path]:
        # Prevent path traversal
        safe_name = Path(filename).name
        if not safe_name.endswith(".jpg"):
            return None
        target = self.snapshots_dir / safe_name
        return target if target.exists() else None

    def export_csv_bytes(self) -> bytes:
        """Return UTF-8 with BOM CSV bytes so Kannada text opens cleanly in Microsoft Excel."""
        rows = self.list_incidents(MAX_INCIDENTS)
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(
            [
                "ಐಡಿ (ID)",
                "ಸಮಯ (IST)",
                "ಘಟನೆಯ ವಿಧ",
                "ಶೀರ್ಷಿಕೆ",
                "ಕನ್ನಡ ಎಚ್ಚರಿಕೆ ಸಂದೇಶ",
                "ತಾಪಮಾನ (°C)",
                "ತೇವಾಂಶ (%)",
                "ಅನಿಲ ಮಟ್ಟ",
                "ವಿದ್ಯಾರ್ಥಿಗಳು",
                "ಚಿತ್ರ",
            ]
        )
        for r in rows:
            writer.writerow(
                [
                    r.get("id", ""),
                    r.get("timestamp", ""),
                    r.get("event_type", ""),
                    r.get("title_kn", ""),
                    r.get("spoken_kn", ""),
                    "" if r.get("temp_c") is None else r.get("temp_c"),
                    "" if r.get("humidity") is None else r.get("humidity"),
                    "" if r.get("gas_raw") is None else r.get("gas_raw"),
                    r.get("person_count", 0),
                    r.get("snapshot_url") or "",
                ]
            )
        return ("\ufeff" + buf.getvalue()).encode("utf-8")
