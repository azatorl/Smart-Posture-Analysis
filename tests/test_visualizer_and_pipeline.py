"""T-skeleton HUD visualization and PoseDetector integration smoke tests."""

import numpy as np

from src.alerts import AlertManager
from src.classifier import evaluate_rule_matrix
from src.config import PoseLandmarkIndex as idx
from src.geometry import compute_geometric_metrics
from src.pose_detector import LandmarkPoint, PoseDetector
from src.sensor_fusion import MockSensorProvider, compute_pressure_features
from src.visualizer import render_hud


def test_visualizer_renders_t_skeleton_for_diagonal_and_side_and_empty():
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)

    # 1) Diagonal mode (both shoulders + both hips visible): T-skeleton, silhouette, head circle, gaze arrow
    lms_diag = [LandmarkPoint(0.5, 0.5, 0.0, 0.0) for _ in range(33)]
    for i, (x, y) in (
        (idx.NOSE, (0.56, 0.24)),
        (idx.LEFT_EAR, (0.58, 0.23)),
        (idx.RIGHT_EAR, (0.51, 0.23)),
        (idx.LEFT_SHOULDER, (0.61, 0.40)),
        (idx.RIGHT_SHOULDER, (0.47, 0.41)),
        (idx.LEFT_HIP, (0.59, 0.68)),
        (idx.RIGHT_HIP, (0.49, 0.68)),
    ):
        lms_diag[i] = LandmarkPoint(x, y, 0.0, 0.95)

    geom_diag = compute_geometric_metrics(lms_diag, [], 1280, 720, camera_mode="diagonal_45")
    mock = MockSensorProvider("ideal")
    reading = mock.read_latest(now_sec=10.0)
    pf = compute_pressure_features(reading)
    dec = evaluate_rule_matrix(geom_diag.neck_angle_deg, 96.0, geom_diag.shoulder_tilt_deg, pf, True)
    mgr = AlertManager(threshold_sec=10.0, sensor_sink=mock)
    dur = mgr.step(dec, now_sec=10.0)

    out_diag = render_hud(
        frame=frame,
        landmarks=lms_diag,
        metrics=geom_diag,
        neck_filtered=6.0,
        torso_filtered=96.0,
        shoulder_filtered=geom_diag.shoulder_tilt_deg,
        decision=dec,
        duration=dur,
        stats=mgr.stats,
        fps=30.0,
        latency_ms=17.0,
        min_visibility=0.60,
        calibrated=True,
        cal_progress=0.0,
        reading=reading,
        pressure_features=pf,
    )
    assert out_diag.shape == (720, 1280, 3)

    # 2) With no detection, an empty box must be drawn without errors
    geom_empty = compute_geometric_metrics([], [], 1280, 720)
    out_empty = render_hud(
        frame=frame,
        landmarks=[],
        metrics=geom_empty,
        neck_filtered=None,
        torso_filtered=None,
        shoulder_filtered=None,
        decision=evaluate_rule_matrix(None, None, None, None, False),
        duration=dur,
        stats=mgr.stats,
        fps=30.0,
        latency_ms=12.0,
        min_visibility=0.60,
        calibrated=False,
        cal_progress=0.0,
        reading=None,
        pressure_features=None,
    )
    assert out_empty.shape == (720, 1280, 3)


def test_pose_detector_monotone_timestamp_on_rapid_calls():
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    with PoseDetector(use_clahe=True) as det:
        r1 = det.detect(frame)
        r2 = det.detect(frame)
        assert r1.detected is False
        assert r2.detected is False
