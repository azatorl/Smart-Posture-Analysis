"""Sistem sabitleri, ergonomik esik degerleri (ISO 11226 / RULA) ve donanim ayarlari."""

from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
DATA_DIR = PROJECT_ROOT / "data"


# MediaPipe BlazePose 33 anahtar nokta indeksleri
class PoseLandmarkIndex:
    NOSE = 0
    LEFT_EYE = 2
    RIGHT_EYE = 5
    LEFT_EAR = 7
    RIGHT_EAR = 8
    LEFT_SHOULDER = 11
    RIGHT_SHOULDER = 12
    LEFT_HIP = 23
    RIGHT_HIP = 24
    LEFT_KNEE = 25
    RIGHT_KNEE = 26


@dataclass(frozen=True)
class ErgonomicThresholds:
    """ISO 11226 ve RULA standartlarina dayali bosluksuz ve antropometrik esikler."""

    # Boyun egim acisi (derece; pozitif = ileri/asagi bas durusu)
    neck_ideal_max_deg: float = 14.0
    neck_risky_max_deg: float = 24.0
    neck_backward_min_deg: float = -14.0

    # Govde / sirt acisi (derece; dik oturus ~ 85-110, one egilme < 78, kaykilma > 118)
    torso_hunch_bad_deg: float = 78.0
    torso_ideal_min_deg: float = 85.0
    torso_ideal_max_deg: float = 110.0
    torso_slouch_bad_deg: float = 118.0

    # Omuz simetri egimi (yalniz on/capraz kamerada gecerli)
    shoulder_tilt_warn_deg: float = 8.0
    shoulder_tilt_bad_deg: float = 13.0

    # Kilo bagimsiz basinc oransal esikleri
    asymmetry_bad_threshold: float = 0.30
    asymmetry_warn_threshold: float = 0.20
    seat_occupied_min_total: float = 15.0      # Kalibrasyon oncesi varsayilan taban esik
    dynamic_occupancy_fraction: float = 0.25   # Kalibre agirligin %25'i dinamik doluluk esigi
    back_to_seat_min_ratio: float = 0.08       # Sirt destegi oransal alt esigi (sirt / toplam minder)
    front_heavy_ratio_threshold: float = 0.62

    # Kalibrasyon standart hizalama merkezleri
    calibrated_neck_center_deg: float = 3.0
    calibrated_torso_center_deg: float = 95.0


@dataclass(frozen=True)
class PipelineConfig:
    """Kamera, filtreleme, kalibrasyon ve seri haberlesme ayarlari."""

    camera_index: int = 0
    frame_width: int = 1280
    frame_height: int = 720
    target_fps: int = 30
    mirror_frame: bool = False  # Yan profilde False, on kamerada opsiyonel True
    use_clahe: bool = False

    min_visibility: float = 0.60
    min_shoulder_dx_for_tilt: float = 0.08       # Govde boyu yokken yedek normalize genislik esigi
    nominal_shoulder_to_torso_ratio: float = 0.75 # Tam on (0 deg) nominal omuz/govde orani
    diagonal_view_min_deg: float = 20.0
    side_view_min_deg: float = 65.0
    min_body_visibility_clear_pct: float = 75.0
    camera_mode: str = "auto"  # "auto" | "front" | "diagonal_45" | "side_90"

    ema_alpha: float = 0.20
    violation_duration_sec: float = 10.0
    grace_period_sec: float = 0.50
    calibration_duration_sec: float = 3.0

    serial_baudrate: int = 115200
    serial_timeout_sec: float = 0.05
    sensor_stale_timeout_sec: float = 1.5
