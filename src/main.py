"""Akilli Durus Analizi ve Ergonomik Uyari Sistemi - Tum Modlar Birlesik Canli Uygulama."""

import argparse
import csv
from pathlib import Path
import time
from typing import Optional

import cv2

from .alerts import AlertManager
from .calibration import PostureCalibrator
from .classifier import FEATURE_NAMES, HybridPostureClassifier
from .config import DATA_DIR, MODELS_DIR, ErgonomicThresholds, PipelineConfig
from .filtering import EMAFilter
from .geometry import compute_geometric_metrics
from .pose_detector import PoseDetector
from .sensor_fusion import (
    MockSensorProvider,
    PressureSignalProcessor,
    SerialSensorClient,
    compute_pressure_features,
    find_serial_port,
)
from .visualizer import render_hud


MOCK_KEYS = {
    ord("1"): "ideal",
    ord("2"): "hunch",
    ord("3"): "slouch",
    ord("4"): "lean_left",
    ord("5"): "lean_right",
    ord("6"): "text_neck",
    ord("7"): "empty",
}

WEIGHT_PRESETS = (1.00, 0.45, 1.80)  # ~75 kg, ~45 kg, ~115 kg
CAMERA_MODES = ("auto", "front", "diagonal_45", "side_90")
WINDOW_NAME = "Akilli Durus Analizi (IKCU)"


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Akilli Durus Analizi Sistemi (Tum Modlar)")
    parser.add_argument("--camera", type=int, default=0, help="Webcam indeksi (varsayilan: 0)")
    parser.add_argument(
        "--camera-mode",
        choices=CAMERA_MODES,
        default="auto",
        help="Kamera yerlesim acisi (varsayilan: auto)",
    )
    parser.add_argument("--mirror", action="store_true", help="Goruntuyu yatay cevir")
    parser.add_argument("--clahe", action="store_true", help="Dusuk isikta CLAHE aktif et")
    parser.add_argument(
        "--serial-port",
        type=str,
        default="auto",
        help="Mekatronik COM portu ('auto'=otomatik tara, yoksa Mock ac; orn. COM3)",
    )
    parser.add_argument("--no-sensor", action="store_true", help="Basinc sensoru olmadan sadece kamera calistir")
    parser.add_argument(
        "--mock-scenario",
        choices=tuple(MockSensorProvider.SCENARIOS.keys()),
        default="ideal",
        help="Donanim yokken kullanilacak mock basinc senaryosu",
    )
    parser.add_argument(
        "--mock-weight-scale",
        type=float,
        default=1.0,
        help="Mock basinc olcegi (orn. 0.45=45kg, 1.80=115kg simule eder)",
    )
    parser.add_argument("--threshold-sec", type=float, default=10.0, help="Uyari sure esigi (sn)")
    parser.add_argument("--model-path", type=Path, default=MODELS_DIR / "posture_rf.joblib", help="Egitilmis ML modeli")
    parser.add_argument("--log-csv", type=Path, default=None, help="Anonim ozellik vektoru CSV kayit yolu (goruntu kaydedilmez)")
    parser.add_argument("--sound", action="store_true", help="Uyarida PC sesli ikaz ver")
    parser.add_argument("--headless", action="store_true", help="Pencere acmadan konsol modunda calis")
    parser.add_argument("--max-frames", type=int, default=0, help="Test amacli N kare sonra cik (0=sinirsiz)")
    return parser


def _init_sensor(
    serial_port_arg: Optional[str],
    no_sensor: bool,
    mock_scenario: str,
    weight_scale: float,
    baudrate: int,
    timeout: float,
):
    if no_sensor:
        return None, "no_sensor"

    chosen_port: Optional[str] = None
    if serial_port_arg and serial_port_arg.lower() == "auto":
        chosen_port = find_serial_port()
    elif serial_port_arg:
        chosen_port = serial_port_arg

    if chosen_port:
        try:
            return (
                SerialSensorClient(port=chosen_port, baudrate=baudrate, timeout=timeout),
                f"serial:{chosen_port}",
            )
        except Exception:
            # Explicit COM port verilmediyse veya donanim mesgulse guvenle Mock'a dus
            if serial_port_arg and serial_port_arg.lower() != "auto":
                raise

    return MockSensorProvider(scenario=mock_scenario, weight_scale=weight_scale), "mock"


def main(argv: Optional[list[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    cfg = PipelineConfig(
        camera_index=args.camera,
        camera_mode=args.camera_mode,
        mirror_frame=args.mirror,
        use_clahe=args.clahe,
        violation_duration_sec=args.threshold_sec,
    )
    thresholds = ErgonomicThresholds()

    active_camera_mode = cfg.camera_mode
    weight_idx = 0
    current_weight_scale = args.mock_weight_scale
    current_mock_scenario = args.mock_scenario

    sensor, sensor_mode = _init_sensor(
        serial_port_arg=args.serial_port,
        no_sensor=args.no_sensor,
        mock_scenario=current_mock_scenario,
        weight_scale=current_weight_scale,
        baudrate=cfg.serial_baudrate,
        timeout=cfg.serial_timeout_sec,
    )

    classifier = HybridPostureClassifier(thresholds=thresholds)
    if args.model_path and args.model_path.exists():
        classifier.load_model(args.model_path)

    calibrator = PostureCalibrator(
        duration_sec=cfg.calibration_duration_sec,
        target_neck_center_deg=thresholds.calibrated_neck_center_deg,
        target_torso_center_deg=thresholds.calibrated_torso_center_deg,
        base_min_occupied_total=thresholds.seat_occupied_min_total,
        dynamic_occupancy_fraction=thresholds.dynamic_occupancy_fraction,
    )
    cal_file = DATA_DIR / "calibration_profile.json"
    calibrator.load(cal_file)

    pressure_proc = PressureSignalProcessor(ema_alpha=0.35)
    tare_file = DATA_DIR / "sensor_tare.json"
    pressure_proc.load_tare(tare_file)

    neck_ema = EMAFilter(cfg.ema_alpha)
    torso_ema = EMAFilter(cfg.ema_alpha)
    shoulder_ema = EMAFilter(cfg.ema_alpha)
    alert_mgr = AlertManager(
        threshold_sec=cfg.violation_duration_sec,
        grace_period_sec=cfg.grace_period_sec,
        sensor_sink=sensor,
        enable_pc_beep=args.sound,
    )

    cap = cv2.VideoCapture(cfg.camera_index)
    if not cap.isOpened():
        if sensor is not None:
            sensor.close()
        raise RuntimeError(f"Kamera acilamadi (index={cfg.camera_index})")

    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, cfg.frame_width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg.frame_height)
    cap.set(cv2.CAP_PROP_FPS, cfg.target_fps)

    csv_file = None
    csv_writer = None
    if args.log_csv:
        args.log_csv.parent.mkdir(parents=True, exist_ok=True)
        write_header = not args.log_csv.exists()
        csv_file = args.log_csv.open("a", newline="", encoding="utf-8")
        csv_writer = csv.writer(csv_file)
        if write_header:
            csv_writer.writerow(["timestamp_s", *FEATURE_NAMES, "label", "severity", "latency_ms"])

    frame_count = 0
    prev_loop_ts = time.monotonic()
    fps_smooth = 0.0

    try:
        with PoseDetector(use_clahe=cfg.use_clahe) as detector:
            while True:
                t_frame_start = time.perf_counter()
                ok, frame = cap.read()
                if not ok or frame is None:
                    break

                if cfg.mirror_frame:
                    frame = cv2.flip(frame, 1)

                now_mono = time.monotonic()
                dt_loop = max(1e-4, now_mono - prev_loop_ts)
                prev_loop_ts = now_mono
                inst_fps = 1.0 / dt_loop
                fps_smooth = inst_fps if fps_smooth == 0.0 else (0.1 * inst_fps + 0.9 * fps_smooth)

                pose_res = detector.detect(frame)
                h, w = frame.shape[:2]

                if pose_res.detected:
                    geom = compute_geometric_metrics(
                        image_landmarks=pose_res.image_landmarks,
                        world_landmarks=pose_res.world_landmarks,
                        frame_width=w,
                        frame_height=h,
                        min_visibility=cfg.min_visibility,
                        min_shoulder_dx_for_tilt=cfg.min_shoulder_dx_for_tilt,
                        camera_mode=active_camera_mode,
                        nominal_shoulder_to_torso_ratio=cfg.nominal_shoulder_to_torso_ratio,
                        diagonal_view_min_deg=cfg.diagonal_view_min_deg,
                        side_view_min_deg=cfg.side_view_min_deg,
                        clear_visibility_pct=cfg.min_body_visibility_clear_pct,
                    )
                else:
                    geom = compute_geometric_metrics([], [], w, h)

                raw_reading = sensor.read_latest() if sensor is not None else None
                if raw_reading is not None and (now_mono - raw_reading.timestamp_sec) > cfg.sensor_stale_timeout_sec:
                    raw_reading = None
                reading = pressure_proc.process(raw_reading)

                if calibrator.is_running and (geom.pose_valid or reading is not None):
                    seat_total = reading.total_seat_pressure if reading is not None else None
                    done_prof = calibrator.feed(
                        now_mono,
                        geom.neck_angle_deg,
                        geom.torso_angle_deg,
                        geom.shoulder_tilt_deg,
                        seat_pressure=seat_total,
                    )
                    if done_prof is not None:
                        calibrator.save(cal_file)

                n_cal, t_cal, s_cal = calibrator.normalize(
                    geom.neck_angle_deg, geom.torso_angle_deg, geom.shoulder_tilt_deg
                )
                n_smooth = neck_ema.update(n_cal)
                t_smooth = torso_ema.update(t_cal)
                if geom.camera_view == "side_90" and geom.shoulder_tilt_deg is None:
                    shoulder_ema.reset()
                    s_smooth = None
                else:
                    s_smooth = shoulder_ema.update(s_cal)

                dyn_occupied_min = calibrator.dynamic_occupied_threshold()
                p_features = (
                    compute_pressure_features(reading, min_occupied_total=dyn_occupied_min)
                    if sensor is not None and reading is not None
                    else None
                )

                sensor_status_txt: Optional[str] = None
                if isinstance(sensor, SerialSensorClient):
                    sensor_status_txt = sensor.status_text + (" [T]" if pressure_proc.has_tare else "")
                elif reading is not None and pressure_proc.has_tare:
                    sensor_status_txt = f"Kaynak: {reading.source} [T]"

                decision = classifier.predict(
                    neck_deg=n_smooth,
                    torso_deg=t_smooth,
                    shoulder_tilt_deg=s_smooth,
                    pressure=p_features,
                    pose_valid=geom.pose_valid,
                )
                duration = alert_mgr.step(decision, now_mono)

                total_latency_ms = (time.perf_counter() - t_frame_start) * 1000.0

                if csv_writer is not None:
                    csv_writer.writerow([
                        f"{now_mono:.3f}",
                        *(f"{v:.4f}" for v in decision.feature_vector),
                        decision.label,
                        decision.severity,
                        f"{total_latency_ms:.2f}",
                    ])

                if not args.headless:
                    hud_frame = render_hud(
                        frame=frame,
                        landmarks=pose_res.image_landmarks,
                        metrics=geom,
                        neck_filtered=n_smooth,
                        torso_filtered=t_smooth,
                        shoulder_filtered=s_smooth,
                        decision=decision,
                        duration=duration,
                        stats=alert_mgr.stats,
                        fps=fps_smooth,
                        latency_ms=total_latency_ms,
                        min_visibility=cfg.min_visibility,
                        calibrated=(calibrator.profile is not None),
                        cal_progress=calibrator.progress(now_mono),
                        reading=reading,
                        pressure_features=p_features,
                        sensor_status=sensor_status_txt,
                    )
                    cv2.imshow(WINDOW_NAME, hud_frame)
                    key = cv2.waitKey(1) & 0xFF
                    try:
                        if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                            break
                    except cv2.error:
                        break
                    if key in (ord("q"), 27):
                        break
                    elif key == ord("c"):
                        calibrator.start(now_mono)
                    elif key == ord("t"):
                        if raw_reading is not None:
                            pressure_proc.set_tare(raw_reading)
                            pressure_proc.save_tare(tare_file)
                        else:
                            pressure_proc.clear_tare()
                            if tare_file.exists():
                                tare_file.unlink()
                    elif key in MOCK_KEYS:
                        current_mock_scenario = MOCK_KEYS[key]
                        if isinstance(sensor, MockSensorProvider):
                            sensor.set_scenario(current_mock_scenario)
                            pressure_proc.reset_smoothing()
                    elif key == ord("w"):
                        weight_idx = (weight_idx + 1) % len(WEIGHT_PRESETS)
                        current_weight_scale = WEIGHT_PRESETS[weight_idx]
                        if isinstance(sensor, MockSensorProvider):
                            sensor.set_weight_scale(current_weight_scale)
                            pressure_proc.reset_smoothing()
                    elif key == ord("v"):
                        nxt = (CAMERA_MODES.index(active_camera_mode) + 1) % len(CAMERA_MODES)
                        active_camera_mode = CAMERA_MODES[nxt]
                    elif key == ord("m"):
                        # Mock <-> Yalniz Kamera <-> Auto Serial canli gecis
                        if sensor is not None:
                            sensor.close()
                        pressure_proc.reset_smoothing()
                        if sensor_mode == "mock":
                            sensor, sensor_mode = None, "no_sensor"
                        elif sensor_mode == "no_sensor":
                            sensor, sensor_mode = _init_sensor(
                                serial_port_arg="auto",
                                no_sensor=False,
                                mock_scenario=current_mock_scenario,
                                weight_scale=current_weight_scale,
                                baudrate=cfg.serial_baudrate,
                                timeout=cfg.serial_timeout_sec,
                            )
                        else:
                            sensor = MockSensorProvider(
                                scenario=current_mock_scenario, weight_scale=current_weight_scale
                            )
                            sensor_mode = "mock"
                        alert_mgr.sensor_sink = sensor

                frame_count += 1
                if args.max_frames > 0 and frame_count >= args.max_frames:
                    break
    finally:
        cap.release()
        if not args.headless:
            cv2.destroyAllWindows()
        if sensor is not None:
            sensor.close()
        if csv_file is not None:
            csv_file.close()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
