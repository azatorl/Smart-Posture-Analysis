"""Hibrit durus siniflandirici: Boy/Kilo Bagimsiz Kural Tabanli RULA/ISO Matrisi + Scikit-learn ML."""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .config import ErgonomicThresholds
from .sensor_fusion import PressureFeatures


POSTURE_CLASSES = ("OK", "TEXT_NECK", "ASYMMETRIC", "HUNCH", "SLOUCH")

FEATURE_NAMES = (
    "neck_angle_deg",
    "torso_angle_deg",
    "shoulder_tilt_deg",
    "asymmetry_index",
    "back_to_seat_ratio",
    "front_back_ratio",
)


@dataclass(frozen=True)
class ClassificationDecision:
    label: str
    severity: int       # 0 = Ideal/Bos, 1 = Hafif Risk, 2 = Kotu Durus Ihlali
    confidence: float
    source: str         # "rule_matrix" | "hybrid_ml"
    reason_tr: str
    feature_vector: Tuple[float, float, float, float, float, float]


def build_feature_vector(
    neck_deg: Optional[float],
    torso_deg: Optional[float],
    shoulder_tilt_deg: Optional[float],
    pressure: PressureFeatures,
    defaults: ErgonomicThresholds = ErgonomicThresholds(),
) -> Tuple[float, float, float, float, float, float]:
    """Kilo ve boy bagimsiz 6 boyutlu birlesik ozellik vektoru olusturur."""
    n = float(neck_deg) if neck_deg is not None else defaults.calibrated_neck_center_deg
    t = float(torso_deg) if torso_deg is not None else defaults.calibrated_torso_center_deg
    s = float(shoulder_tilt_deg) if shoulder_tilt_deg is not None else 0.0
    return (
        n,
        t,
        s,
        float(pressure.asymmetry_index),
        float(pressure.back_to_seat_ratio),
        float(pressure.front_back_ratio),
    )


def evaluate_rule_matrix(
    neck_deg: Optional[float],
    torso_deg: Optional[float],
    shoulder_tilt_deg: Optional[float],
    pressure: Optional[PressureFeatures],
    pose_valid: bool,
    thresholds: ErgonomicThresholds = ErgonomicThresholds(),
) -> ClassificationDecision:
    """Goruntu + kilo bagimsiz basinc oranlariyla bosluksuz karar matrisini degerlendirir."""
    p = pressure if pressure is not None else PressureFeatures(
        seat_occupied=False,
        total_seat_pressure=0.0,
        asymmetry_index=0.0,
        front_back_ratio=0.5,
        back_to_seat_ratio=0.0,
        back_mean=0.0,
        heavy_side="empty",
    )
    vec = build_feature_vector(neck_deg, torso_deg, shoulder_tilt_deg, p, thresholds)

    if pressure is not None and not p.seat_occupied:
        return ClassificationDecision(
            label="EMPTY",
            severity=0,
            confidence=1.0,
            source="rule_matrix",
            reason_tr="Koltuk bos / Kullanici oturmuyor",
            feature_vector=vec,
        )

    if not pose_valid and pressure is None:
        return ClassificationDecision(
            label="EMPTY",
            severity=0,
            confidence=1.0,
            source="rule_matrix",
            reason_tr="Kullanici kadrajda degil",
            feature_vector=vec,
        )

    # 1. Kesin Kotu Durus Kurallari (Severity = 2)
    if torso_deg is not None and torso_deg < thresholds.torso_hunch_bad_deg:
        sensor_confirms = p.seat_occupied and (
            p.back_to_seat_ratio <= thresholds.back_to_seat_min_ratio
            or p.front_back_ratio >= thresholds.front_heavy_ratio_threshold
        )
        msg = (
            "One Kambur Egilme (Kamera + Basinc Dogruladi)"
            if sensor_confirms
            else "One Kambur Egilme (Kamera)"
        )
        return ClassificationDecision("HUNCH", 2, 0.95 if sensor_confirms else 0.85, "rule_matrix", msg, vec)

    if torso_deg is not None and torso_deg > thresholds.torso_slouch_bad_deg:
        sensor_confirms = p.seat_occupied and p.front_back_ratio >= thresholds.front_heavy_ratio_threshold
        msg = (
            "Koltukta Kaykilma (Kamera + Basinc Dogruladi)"
            if sensor_confirms
            else "Koltukta Kaykilma (Kamera)"
        )
        return ClassificationDecision("SLOUCH", 2, 0.95 if sensor_confirms else 0.85, "rule_matrix", msg, vec)

    if neck_deg is not None and neck_deg > thresholds.neck_risky_max_deg:
        return ClassificationDecision(
            "TEXT_NECK", 2, 0.90, "rule_matrix", "Ileri Bas / Boyun Egimi (Text Neck)", vec
        )

    if p.seat_occupied and p.asymmetry_index > thresholds.asymmetry_bad_threshold:
        side_tr = "Sola" if p.heavy_side == "left" else "Saga"
        return ClassificationDecision(
            "ASYMMETRIC",
            2,
            0.92,
            "rule_matrix",
            f"Asimetrik Oturus - {side_tr} Yuk (Basinc)",
            vec,
        )

    if shoulder_tilt_deg is not None and shoulder_tilt_deg > thresholds.shoulder_tilt_bad_deg:
        return ClassificationDecision(
            "ASYMMETRIC", 2, 0.82, "rule_matrix", "Omuz Asimetrisi (Kamera)", vec
        )

    # Kamera gorunmediginde yalniz bagil sirt/minder basincindan one egilme yakalama (kilo bagimsiz)
    if (
        torso_deg is None
        and p.seat_occupied
        and p.back_to_seat_ratio <= thresholds.back_to_seat_min_ratio
        and p.front_back_ratio >= thresholds.front_heavy_ratio_threshold
    ):
        return ClassificationDecision(
            "HUNCH", 2, 0.78, "rule_matrix", "One Egilme Tahmini (Bagil Basinc Orani)", vec
        )

    # 2. Hafif Riskli Ara Bantlar (Severity = 1, bosluksuz esikler)
    risky_reasons: List[str] = []
    if neck_deg is not None and (
        neck_deg > thresholds.neck_ideal_max_deg or neck_deg < thresholds.neck_backward_min_deg
    ):
        risky_reasons.append("Hafif boyun egimi")
    if torso_deg is not None and (
        torso_deg < thresholds.torso_ideal_min_deg or torso_deg > thresholds.torso_ideal_max_deg
    ):
        risky_reasons.append("Hafif govde egimi")
    if p.seat_occupied and p.asymmetry_index > thresholds.asymmetry_warn_threshold:
        risky_reasons.append("Hafif oturma asimetrisi")
    if shoulder_tilt_deg is not None and shoulder_tilt_deg > thresholds.shoulder_tilt_warn_deg:
        risky_reasons.append("Hafif omuz egimi")

    if risky_reasons:
        return ClassificationDecision(
            "RISKY", 1, 0.75, "rule_matrix", " + ".join(risky_reasons), vec
        )

    return ClassificationDecision(
        "OK", 0, 0.95, "rule_matrix", "Ideal Ergonomik Oturus", vec
    )


def create_ml_models(random_state: int = 42) -> Dict[str, Pipeline]:
    """Standartlastirilmis (StandardScaler) RF, SVM ve MLP siniflandirma boru hatlari."""
    return {
        "random_forest": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", RandomForestClassifier(n_estimators=150, max_depth=10, random_state=random_state)),
        ]),
        "svm": Pipeline([
            ("scaler", StandardScaler()),
            (
                "clf",
                CalibratedClassifierCV(
                    SVC(kernel="rbf", C=2.0, random_state=random_state),
                    ensemble=False,
                ),
            ),
        ]),
        "mlp": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=500, random_state=random_state)),
        ]),
    }


class HybridPostureClassifier:
    """Kural tabanli esikleri opsiyonel Scikit-learn ML modeli ile birlestirir."""

    def __init__(
        self,
        thresholds: ErgonomicThresholds = ErgonomicThresholds(),
        ml_pipeline: Optional[Pipeline] = None,
        ml_min_confidence: float = 0.70,
    ) -> None:
        self.thresholds = thresholds
        self.ml_pipeline = ml_pipeline
        self.ml_min_confidence = ml_min_confidence

    def load_model(self, model_path) -> None:
        self.ml_pipeline = joblib.load(model_path)

    def predict(
        self,
        neck_deg: Optional[float],
        torso_deg: Optional[float],
        shoulder_tilt_deg: Optional[float],
        pressure: Optional[PressureFeatures],
        pose_valid: bool,
    ) -> ClassificationDecision:
        rule_dec = evaluate_rule_matrix(
            neck_deg=neck_deg,
            torso_deg=torso_deg,
            shoulder_tilt_deg=shoulder_tilt_deg,
            pressure=pressure,
            pose_valid=pose_valid,
            thresholds=self.thresholds,
        )

        if rule_dec.label == "EMPTY" or self.ml_pipeline is None:
            return rule_dec

        if rule_dec.severity == 2:
            return rule_dec

        x_arr = np.asarray([rule_dec.feature_vector], dtype=float)
        probs = self.ml_pipeline.predict_proba(x_arr)[0]
        classes = self.ml_pipeline.classes_
        best_idx = int(np.argmax(probs))
        ml_label = str(classes[best_idx])
        ml_conf = float(probs[best_idx])

        if ml_label != "OK" and ml_conf >= self.ml_min_confidence:
            return ClassificationDecision(
                label=ml_label,
                severity=2,
                confidence=ml_conf,
                source="hybrid_ml",
                reason_tr=f"ML Siniflandirici: {ml_label} (%{ml_conf*100:.0f})",
                feature_vector=rule_dec.feature_vector,
            )
        return rule_dec
