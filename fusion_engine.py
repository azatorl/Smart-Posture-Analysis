"""Basınç (8×FSR) + kamera açıları füzyon motoru.

Qt'ye bağımlı değildir; Durus_Analizi/src modüllerini kullanır:
  - sensor_fusion.PressureReading / compute_pressure_features / PressureSignalProcessor
  - classifier.HybridPostureClassifier (kural matrisi + models/posture_rf.joblib)
  - calibration.PostureCalibrator (3 sn kişisel dik oturuş kalibrasyonu)
  - alerts.AlertManager (kötü duruş süre sayacı)
"""
from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.alerts import AlertManager                                   # noqa: E402
from src.calibration import PostureCalibrator                          # noqa: E402
from src.classifier import ClassificationDecision, HybridPostureClassifier                     # noqa: E402
from src.config import DATA_DIR, MODELS_DIR, ErgonomicThresholds       # noqa: E402
from src.filtering import EMAFilter                                    # noqa: E402
from src.sensor_fusion import (                                        # noqa: E402
    PressureReading, PressureSignalProcessor, compute_pressure_features,
)

CLASS_ORDER = ("OK", "TEXT_NECK", "HUNCH", "ASYMMETRIC", "SLOUCH")
LABEL_TR = {
    "OK": "İdeal Oturuş (Balanced)",
    "TEXT_NECK": "Boyun Öne Eğikliği (Text Neck)",
    "HUNCH": "Kamburluk (Hunch / Forward Lean)",
    "ASYMMETRIC": "Asimetrik Oturuş (Lean Left / Right)",
    "SLOUCH": "Kaykılma (Slouched / Reclined)",
    "EMPTY": "Koltuk boş / kullanıcı yok",
}
CAL_FILE = DATA_DIR / "calibration_profile.json"
MODEL_FILE = MODELS_DIR / "posture_rf.joblib"


def map_to_fusion(norm: Dict[str, float], raw: Dict[str, float]) -> Tuple[Dict[str, float], bool]:
    """8 FSR (0–1) → sensor_fusion'ın 6 kanalı (0–100).

    S1=rl, S2=rr, S3=fl, S4=fr; back_upper=(B1+B2)/2;
    back_lower: B4 takılı değilse (ham mV == 0) yalnızca B3, takılıysa (B3+B4)/2.
    """
    b4_fitted = float(raw.get("B4", 0.0)) > 0.0
    lower = (norm["B3"] + norm["B4"]) / 2.0 if b4_fitted else norm["B3"]
    ch = {
        "fl": norm["S3"] * 100.0, "fr": norm["S4"] * 100.0,
        "rl": norm["S1"] * 100.0, "rr": norm["S2"] * 100.0,
        "back_upper": (norm["B1"] + norm["B2"]) / 2.0 * 100.0,
        "back_lower": lower * 100.0,
    }
    return ch, b4_fitted


@dataclass
class FusionResult:
    key: str = "EMPTY"
    label_tr: str = LABEL_TR["EMPTY"]
    confidence: float = 0.0            # 0..1
    severity: int = 0                  # 0 ideal/boş, 1 hafif risk, 2 kötü duruş
    source: str = "-"
    reason: str = ""
    probs: Dict[str, float] = field(default_factory=lambda: {k: 0.0 for k in CLASS_ORDER})
    mode: str = "idle"                 # fusion | pressure | camera | idle
    neck: Optional[float] = None
    torso: Optional[float] = None
    shoulder: Optional[float] = None
    cam_view: str = "-"
    heavy_side: str = "empty"
    asymmetry: float = 0.0
    seat_occupied: bool = False
    bad_elapsed: float = 0.0
    bad_progress: float = 0.0
    alert: bool = False
    score_pct: float = 100.0
    alert_count: int = 0
    calib_progress: float = 0.0
    calibrated: bool = False


class FusionEngine:
    def __init__(self, threshold_sec: float = 10.0) -> None:
        self.th = ErgonomicThresholds()
        self.clf = HybridPostureClassifier(thresholds=self.th)
        self.model_error: Optional[str] = None
        if MODEL_FILE.exists():
            try:
                self.clf.load_model(MODEL_FILE)
            except Exception as exc:  # sklearn sürüm uyumsuzluğu vb.
                self.model_error = f"RF model yüklenemedi: {exc}"
        else:
            self.model_error = f"RF model bulunamadı: {MODEL_FILE}"
        self.calibrator = PostureCalibrator(
            duration_sec=3.0,
            target_neck_center_deg=self.th.calibrated_neck_center_deg,
            target_torso_center_deg=self.th.calibrated_torso_center_deg,
            base_min_occupied_total=self.th.seat_occupied_min_total,
            dynamic_occupancy_fraction=self.th.dynamic_occupancy_fraction,
        )
        self.calibrator.load(CAL_FILE)
        self.proc = PressureSignalProcessor(ema_alpha=0.35)
        self.neck_f, self.torso_f, self.sh_f = EMAFilter(0.2), EMAFilter(0.2), EMAFilter(0.2)
        self.alerts = AlertManager(threshold_sec=threshold_sec, grace_period_sec=0.5, sensor_sink=None)
        self._had_pressure = False

    # ------------------------------------------------------------------ API
    def set_threshold(self, sec: float) -> None:
        self.alerts.tracker.threshold_sec = max(1.0, float(sec))

    def reset_smoothing(self) -> None:
        self.proc.reset_smoothing()

    def start_pose_calibration(self, now: float) -> None:
        self.calibrator.start(now)

    def update(self, now, norm, raw, geom) -> FusionResult:
        """norm/raw: dashboard sözlükleri veya None (basınç yok/bayat); geom: GeometricMetrics veya None."""
        reading, b4 = None, False
        if norm is not None:
            ch, b4 = map_to_fusion(norm, raw)
            reading = self.proc.process(PressureReading(timestamp_sec=now, source="dashboard", **ch))
            self._had_pressure = True
        elif self._had_pressure:
            self.proc.reset_smoothing()
            self._had_pressure = False

        pose_ok = bool(geom is not None and geom.pose_valid)
        raw_n = geom.neck_angle_deg if pose_ok else None
        raw_t = geom.torso_angle_deg if pose_ok else None
        raw_s = geom.shoulder_tilt_deg if pose_ok else None

        if self.calibrator.is_running and (pose_ok or reading is not None):
            prof = self.calibrator.feed(
                now, raw_n, raw_t, raw_s,
                seat_pressure=reading.total_seat_pressure if reading else None)
            if prof is not None:
                try:
                    self.calibrator.save(CAL_FILE)
                except OSError:
                    pass

        n_c, t_c, s_c = self.calibrator.normalize(raw_n, raw_t, raw_s)
        neck, torso = self.neck_f.update(n_c), self.torso_f.update(t_c)
        if geom is not None and geom.camera_view == "side_90" and raw_s is None:
            self.sh_f.reset()
            sh = None
        else:
            sh = self.sh_f.update(s_c)
        have_pose = pose_ok and (neck is not None or torso is not None)

        feats = compute_pressure_features(
            reading, min_occupied_total=self.calibrator.dynamic_occupied_threshold()
        ) if reading is not None else None

        try:
            d = self.clf.predict(neck, torso, sh, feats, have_pose)
        except Exception as exc:  # ML hata verirse yalnızca kural matrisi
            self.model_error = f"ML hatası, kural matrisine düşüldü: {exc}"
            self.clf.ml_pipeline = None
            d = self.clf.predict(neck, torso, sh, feats, have_pose)

        # Kamera yokken proje kural matrisi SLOUCH üretemez (gövde açısı gerekir). Eski dashboard'daki
        # "sırt yükü yüksek + ön koltuk hafif" sezgisini yalnızca basınç modunda yedek kural olarak koru.
        if (not have_pose and feats is not None and feats.seat_occupied and d.severity < 2
                and feats.back_to_seat_ratio >= 0.85 and feats.front_back_ratio <= 0.35):
            d = ClassificationDecision("SLOUCH", 2, 0.75, "pressure_rule",
                                       "Kaykilma tahmini (Basinc: sirt yuku yuksek)", d.feature_vector)

        probs = self._probs(d)
        if d.label == "EMPTY":
            key, conf = "EMPTY", d.confidence
        elif d.label == "RISKY":
            key = max(probs, key=probs.get) if any(probs.values()) else "OK"
            conf = probs.get(key, 0.0) or d.confidence
        else:
            key, conf = d.label, d.confidence
        if key in probs and d.label != "EMPTY":
            probs = self._blend(probs, key, conf)

        status = self.alerts.step(d, now)
        mode = ("fusion" if (reading is not None and have_pose) else
                "pressure" if reading is not None else
                "camera" if have_pose else "idle")
        return FusionResult(
            key=key, label_tr=LABEL_TR.get(key, key), confidence=float(conf), severity=int(d.severity),
            source=d.source, reason=d.reason_tr, probs=probs, mode=mode,
            neck=neck, torso=torso, shoulder=sh,
            cam_view=(geom.camera_view_label if geom is not None else "-"),
            heavy_side=feats.heavy_side if feats else "empty",
            asymmetry=feats.asymmetry_index if feats else 0.0,
            seat_occupied=bool(feats.seat_occupied) if feats else False,
            bad_elapsed=status.elapsed_sec if status.active_violation else 0.0,
            bad_progress=status.progress_ratio if status.active_violation else 0.0,
            alert=bool(status.triggered_alert), score_pct=self.alerts.stats.ergonomic_score_pct,
            alert_count=self.alerts.stats.alert_count,
            calib_progress=self.calibrator.progress(now), calibrated=self.calibrator.profile is not None,
        )

    # -------------------------------------------------------------- helpers
    def _probs(self, d) -> Dict[str, float]:
        probs = {k: 0.0 for k in CLASS_ORDER}
        pipe = self.clf.ml_pipeline
        if pipe is not None and d.label != "EMPTY":
            pr = pipe.predict_proba(np.asarray([d.feature_vector], dtype=float))[0]
            for c, p in zip(pipe.classes_, pr):
                if str(c) in probs:
                    probs[str(c)] = float(p)
        elif d.label in probs:
            probs[d.label] = float(d.confidence)
        return probs

    @staticmethod
    def _blend(probs: Dict[str, float], key: str, conf: float) -> Dict[str, float]:
        """Seçilen sınıfa kararın güvenini verir, kalanı ML olasılıklarıyla orantılı dağıtır."""
        rest = {k: v for k, v in probs.items() if k != key}
        s = sum(rest.values())
        out = {k: ((v / s) if s > 1e-9 else 1.0 / len(rest)) * (1.0 - conf) for k, v in rest.items()}
        out[key] = conf
        return out
