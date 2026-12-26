"""IP3 Fonksiyonel Test, Kilo/Boy Bagimsiz Sentetik Veri ML Karsilastirma ve CPU Gecikme Olcum Betigi."""

from pathlib import Path
import sys
import time

import joblib
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.classifier import FEATURE_NAMES, POSTURE_CLASSES, HybridPostureClassifier, create_ml_models
from src.config import MODELS_DIR
from src.geometry import compute_geometric_metrics
from src.pose_detector import PoseDetector
from src.sensor_fusion import MockSensorProvider, compute_pressure_features


def generate_benchmark_dataset(samples_per_class: int = 300, seed: int = 42):
    rng = np.random.default_rng(seed)
    X_list = []
    y_list = []

    # [neck_deg, torso_deg, shoulder_tilt_deg, asymmetry_index, back_to_seat_ratio, front_back_ratio]
    specs = {
        "OK": ([6.0, 97.0, 2.0, 0.06, 0.36, 0.42], [4.0, 5.0, 1.5, 0.04, 0.08, 0.05]),
        "TEXT_NECK": ([32.0, 95.0, 2.5, 0.07, 0.33, 0.43], [6.0, 5.5, 1.8, 0.05, 0.08, 0.05]),
        "ASYMMETRIC": ([9.0, 94.0, 11.0, 0.42, 0.25, 0.46], [5.0, 6.0, 4.5, 0.09, 0.07, 0.06]),
        "HUNCH": ([24.0, 71.0, 3.0, 0.09, 0.02, 0.72], [5.5, 6.5, 2.0, 0.05, 0.02, 0.07]),
        "SLOUCH": ([14.0, 125.0, 3.5, 0.10, 0.14, 0.70], [5.0, 7.0, 2.0, 0.05, 0.05, 0.07]),
    }

    for label in POSTURE_CLASSES:
        means, stds = specs[label]
        block = rng.normal(loc=means, scale=stds, size=(samples_per_class, len(FEATURE_NAMES)))
        block[:, 0] = np.clip(block[:, 0], -20.0, 65.0)
        block[:, 1] = np.clip(block[:, 1], 45.0, 150.0)
        block[:, 2] = np.clip(block[:, 2], 0.0, 35.0)
        block[:, 3] = np.clip(block[:, 3], 0.0, 1.0)
        block[:, 4] = np.clip(block[:, 4], 0.0, 1.0)
        block[:, 5] = np.clip(block[:, 5], 0.1, 0.95)
        X_list.append(block)
        y_list.extend([label] * samples_per_class)

    return np.vstack(X_list), np.asarray(y_list)


def run_ml_comparison() -> Path:
    X, y = generate_benchmark_dataset(samples_per_class=300, seed=42)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=42
    )

    models = create_ml_models(random_state=42)
    print(f"=== IP3 Kilo/Boy Bagimsiz Sentetik ML Karsilastirmasi (Test N={len(y_test)}) ===")

    rf_model = None
    for name, pipe in models.items():
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        acc = accuracy_score(y_test, preds)
        prec = precision_score(y_test, preds, average="macro")
        rec = recall_score(y_test, preds, average="macro")
        f1 = f1_score(y_test, preds, average="macro")
        print(f"- {name:14s} | Acc: {acc:.4f} | Prec: {prec:.4f} | Rec: {rec:.4f} | F1: {f1:.4f}")
        if name == "random_forest":
            rf_model = pipe
            print("\nRandom Forest Detayli Sinif Raporu:")
            print(classification_report(y_test, preds, digits=4))
            print("Confusion Matrix (satir=gercek, sutun=tahmin):")
            print(POSTURE_CLASSES)
            print(confusion_matrix(y_test, preds, labels=list(POSTURE_CLASSES)))

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = MODELS_DIR / "posture_rf.joblib"
    joblib.dump(rf_model, out_path)
    print(f"\nKaydedilen model: {out_path}")
    return out_path


def run_latency_benchmark(model_path: Path, n_frames: int = 50) -> None:
    dummy_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    sensor = MockSensorProvider("ideal")
    clf = HybridPostureClassifier()
    clf.load_model(model_path)

    latencies = []
    with PoseDetector() as detector:
        detector.detect(dummy_frame)
        for _ in range(n_frames):
            t0 = time.perf_counter()
            pose_res = detector.detect(dummy_frame)
            geom = compute_geometric_metrics(
                pose_res.image_landmarks, pose_res.world_landmarks, 1280, 720
            )
            reading = sensor.read_latest()
            pf = compute_pressure_features(reading)
            clf.predict(
                geom.neck_angle_deg, geom.torso_angle_deg, geom.shoulder_tilt_deg, pf, geom.pose_valid
            )
            latencies.append((time.perf_counter() - t0) * 1000.0)

    arr = np.asarray(latencies)
    mean_ms = float(np.mean(arr))
    p95_ms = float(np.percentile(arr, 95))
    est_fps = 1000.0 / max(mean_ms, 1e-3)
    print("\n=== Gercek Zamanlilik Kisiti Benchmark (1280x720, CPU) ===")
    print(f"Ortalama Uctan Uca Gecikme: {mean_ms:.2f} ms (Hedef: < 100 ms)")
    print(f"P95 Gecikme               : {p95_ms:.2f} ms")
    print(f"Teorik Islem Kapasitesi   : {est_fps:.1f} FPS (Hedef: 15-30 FPS)")


if __name__ == "__main__":
    saved = run_ml_comparison()
    run_latency_benchmark(saved)
