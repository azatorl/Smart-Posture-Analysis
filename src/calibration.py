"""3-second personal upright-sitting calibration and dynamic weight/occupancy thresholding."""

from dataclasses import dataclass
import json
from pathlib import Path
from typing import List, Optional


@dataclass(frozen=True)
class CalibrationProfile:
    ref_neck_deg: float
    ref_torso_deg: float
    ref_shoulder_tilt_deg: float = 0.0
    ref_seat_pressure: Optional[float] = None
    sample_count: int = 0
    schema_version: int = 2

    def to_dict(self) -> dict:
        return {
            "schema_version": self.schema_version,
            "ref_neck_deg": round(self.ref_neck_deg, 2),
            "ref_torso_deg": round(self.ref_torso_deg, 2),
            "ref_shoulder_tilt_deg": round(self.ref_shoulder_tilt_deg, 2),
            "ref_seat_pressure": (
                round(self.ref_seat_pressure, 2)
                if self.ref_seat_pressure is not None
                else None
            ),
            "sample_count": self.sample_count,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "CalibrationProfile":
        raw_seat = data.get("ref_seat_pressure")
        return cls(
            ref_neck_deg=float(data["ref_neck_deg"]),
            ref_torso_deg=float(data["ref_torso_deg"]),
            ref_shoulder_tilt_deg=float(data.get("ref_shoulder_tilt_deg", 0.0)),
            ref_seat_pressure=float(raw_seat) if raw_seat is not None else None,
            sample_count=int(data.get("sample_count", 0)),
            schema_version=int(data.get("schema_version", 1)),
        )


class PostureCalibrator:
    """Takes the user's upright angles and sitting weight from the first 3 seconds as the reference."""

    def __init__(
        self,
        duration_sec: float = 3.0,
        target_neck_center_deg: float = 3.0,
        target_torso_center_deg: float = 95.0,
        base_min_occupied_total: float = 15.0,
        dynamic_occupancy_fraction: float = 0.25,
    ) -> None:
        self.duration_sec = duration_sec
        self.target_neck_center_deg = target_neck_center_deg
        self.target_torso_center_deg = target_torso_center_deg
        self.base_min_occupied_total = base_min_occupied_total
        self.dynamic_occupancy_fraction = dynamic_occupancy_fraction

        self._active = False
        self._start_time: Optional[float] = None
        self._neck_samples: List[float] = []
        self._torso_samples: List[float] = []
        self._shoulder_samples: List[float] = []
        self._seat_pressure_samples: List[float] = []
        self.profile: Optional[CalibrationProfile] = None

    @property
    def is_running(self) -> bool:
        return self._active

    def start(self, now_sec: float) -> None:
        self._active = True
        self._start_time = now_sec
        self._neck_samples.clear()
        self._torso_samples.clear()
        self._shoulder_samples.clear()
        self._seat_pressure_samples.clear()

    def progress(self, now_sec: float) -> float:
        if not self._active or self._start_time is None:
            return 0.0
        return min(1.0, max(0.0, (now_sec - self._start_time) / self.duration_sec))

    def dynamic_occupied_threshold(self) -> float:
        """Scales the seat occupancy threshold according to the sitting weight seen during calibration."""
        if self.profile is None or self.profile.ref_seat_pressure is None:
            return self.base_min_occupied_total
        return max(5.0, self.profile.ref_seat_pressure * self.dynamic_occupancy_fraction)

    def feed(
        self,
        now_sec: float,
        neck_deg: Optional[float],
        torso_deg: Optional[float],
        shoulder_tilt_deg: Optional[float] = None,
        seat_pressure: Optional[float] = None,
    ) -> Optional[CalibrationProfile]:
        """While calibrating, collects angle and seat pressure samples; finalizes when the time is up."""
        if not self._active or self._start_time is None:
            return None

        if neck_deg is not None:
            self._neck_samples.append(neck_deg)
        if torso_deg is not None:
            self._torso_samples.append(torso_deg)
        if shoulder_tilt_deg is not None:
            self._shoulder_samples.append(shoulder_tilt_deg)
        if seat_pressure is not None and seat_pressure >= 5.0:
            self._seat_pressure_samples.append(seat_pressure)

        if (now_sec - self._start_time) < self.duration_sec:
            return None

        self._active = False
        if not self._neck_samples and not self._torso_samples and not self._seat_pressure_samples:
            return None

        ref_neck = (
            sum(self._neck_samples) / len(self._neck_samples)
            if self._neck_samples
            else self.target_neck_center_deg
        )
        ref_torso = (
            sum(self._torso_samples) / len(self._torso_samples)
            if self._torso_samples
            else self.target_torso_center_deg
        )
        ref_shoulder = (
            sum(self._shoulder_samples) / len(self._shoulder_samples)
            if self._shoulder_samples
            else 0.0
        )
        ref_seat = (
            sum(self._seat_pressure_samples) / len(self._seat_pressure_samples)
            if self._seat_pressure_samples
            else None
        )
        self.profile = CalibrationProfile(
            ref_neck_deg=ref_neck,
            ref_torso_deg=ref_torso,
            ref_shoulder_tilt_deg=ref_shoulder,
            ref_seat_pressure=ref_seat,
            sample_count=max(
                len(self._neck_samples),
                len(self._torso_samples),
                len(self._seat_pressure_samples),
            ),
        )
        return self.profile

    def normalize(
        self,
        neck_deg: Optional[float],
        torso_deg: Optional[float],
        shoulder_tilt_deg: Optional[float],
    ) -> tuple[Optional[float], Optional[float], Optional[float]]:
        """Aligns raw angles to the user's calibrated reference center."""
        if self.profile is None:
            return neck_deg, torso_deg, shoulder_tilt_deg

        n_norm = (
            neck_deg - (self.profile.ref_neck_deg - self.target_neck_center_deg)
            if neck_deg is not None
            else None
        )
        t_norm = (
            torso_deg - (self.profile.ref_torso_deg - self.target_torso_center_deg)
            if torso_deg is not None
            else None
        )
        s_norm = (
            max(0.0, shoulder_tilt_deg - self.profile.ref_shoulder_tilt_deg)
            if shoulder_tilt_deg is not None
            else None
        )
        return n_norm, t_norm, s_norm

    def save(self, path: Path) -> None:
        if self.profile is None:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.profile.to_dict(), indent=2), encoding="utf-8")

    def load(self, path: Path) -> Optional[CalibrationProfile]:
        if not path.exists():
            return None
        data = json.loads(path.read_text(encoding="utf-8"))
        loaded = CalibrationProfile.from_dict(data)
        if loaded.schema_version < 2:
            return None
        self.profile = loaded
        return self.profile
