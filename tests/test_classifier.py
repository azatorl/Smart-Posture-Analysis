"""Tests for the hybrid decision engine, weight-independent classification, alert management and ML pipeline."""

import numpy as np

from src.alerts import AlertManager
from src.classifier import (
    FEATURE_NAMES,
    POSTURE_CLASSES,
    HybridPostureClassifier,
    create_ml_models,
    evaluate_rule_matrix,
)
from src.sensor_fusion import MockSensorProvider, compute_pressure_features


def test_rule_matrix_covers_all_torso_angles_without_gaps():
    p_ideal = compute_pressure_features(MockSensorProvider("ideal").read_latest(0.0))

    d_82 = evaluate_rule_matrix(5.0, 82.0, None, p_ideal, pose_valid=True)
    d_112 = evaluate_rule_matrix(5.0, 112.0, None, p_ideal, pose_valid=True)
    assert d_82.label == "RISKY" and d_82.severity == 1
    assert d_112.label == "RISKY" and d_112.severity == 1

    # Upright sitting (85-110) must be fully green (OK); 88 deg must not be yellow by mistake
    assert evaluate_rule_matrix(8.0, 88.0, None, p_ideal, pose_valid=True).label == "OK"
    assert evaluate_rule_matrix(8.0, 96.0, None, p_ideal, pose_valid=True).label == "OK"
    assert evaluate_rule_matrix(10.0, 75.0, None, p_ideal, pose_valid=True).label == "HUNCH"
    assert evaluate_rule_matrix(10.0, 120.0, None, p_ideal, pose_valid=True).label == "SLOUCH"


def test_weight_independence_45kg_and_115kg_produce_same_classification():
    for scenario, neck, torso, expected in (
        ("ideal", 6.0, 96.0, "OK"),
        ("text_neck", 32.0, 95.0, "TEXT_NECK"),
        ("hunch", 22.0, None, "HUNCH"),
        ("lean_left", 8.0, 95.0, "ASYMMETRIC"),
        ("slouch", 12.0, 122.0, "SLOUCH"),
    ):
        p_45 = compute_pressure_features(
            MockSensorProvider(scenario, weight_scale=0.45).read_latest(0.0),
            min_occupied_total=10.0,
        )
        p_115 = compute_pressure_features(
            MockSensorProvider(scenario, weight_scale=1.80).read_latest(0.0),
            min_occupied_total=60.0,
        )
        dec_45 = evaluate_rule_matrix(neck, torso, None, p_45, pose_valid=True)
        dec_115 = evaluate_rule_matrix(neck, torso, None, p_115, pose_valid=True)
        assert dec_45.label == expected
        assert dec_115.label == expected


def test_sensor_catches_asymmetric_sitting_even_when_side_camera_sees_normal_neck_torso():
    p_left = compute_pressure_features(MockSensorProvider("lean_left").read_latest(0.0))
    dec = evaluate_rule_matrix(neck_deg=8.0, torso_deg=95.0, shoulder_tilt_deg=None, pressure=p_left, pose_valid=True)
    assert dec.label == "ASYMMETRIC"
    assert dec.severity == 2


def test_empty_chair_never_triggers_alert():
    p_empty = compute_pressure_features(MockSensorProvider("empty").read_latest(0.0))
    dec = evaluate_rule_matrix(neck_deg=35.0, torso_deg=70.0, shoulder_tilt_deg=None, pressure=p_empty, pose_valid=True)
    assert dec.label == "EMPTY"
    assert dec.severity == 0


def test_alert_manager_dispatches_serial_alert_and_clear():
    mock = MockSensorProvider("hunch")
    mgr = AlertManager(threshold_sec=10.0, grace_period_sec=0.5, sensor_sink=mock)
    p_hunch = compute_pressure_features(mock.read_latest(0.0))

    bad_dec = evaluate_rule_matrix(22.0, 72.0, None, p_hunch, pose_valid=True)
    st1 = mgr.step(bad_dec, now_sec=0.0)
    assert not st1.triggered_alert
    assert mock.last_command is None

    st2 = mgr.step(bad_dec, now_sec=10.2)
    assert st2.triggered_alert
    assert mock.last_command is not None and mock.last_command["cmd"] == "ALERT"
    assert mock.last_command["vibrate"] is True

    p_ideal = compute_pressure_features(MockSensorProvider("ideal").read_latest(11.0))
    ok_dec = evaluate_rule_matrix(5.0, 95.0, None, p_ideal, pose_valid=True)
    st3 = mgr.step(ok_dec, now_sec=11.5)
    assert not st3.triggered_alert
    assert mock.last_command["cmd"] == "CLEAR"
    assert mock.last_command["vibrate"] is False


def test_hybrid_ml_pipeline_trains_and_predicts_with_standard_scaler():
    rng = np.random.default_rng(7)
    X = np.vstack([
        rng.normal([5.0, 95.0, 1.0, 0.05, 0.36, 0.42], [1.5, 2.0, 1.0, 0.02, 0.05, 0.03], size=(30, len(FEATURE_NAMES))),
        rng.normal([33.0, 95.0, 2.0, 0.06, 0.33, 0.43], [1.5, 2.0, 1.0, 0.02, 0.05, 0.03], size=(30, len(FEATURE_NAMES))),
        rng.normal([8.0, 70.0, 2.0, 0.08, 0.02, 0.72], [1.5, 2.0, 1.0, 0.02, 0.01, 0.03], size=(30, len(FEATURE_NAMES))),
    ])
    y = np.array(["OK"] * 30 + ["TEXT_NECK"] * 30 + ["HUNCH"] * 30)

    models = create_ml_models(random_state=42)
    rf = models["random_forest"]
    rf.fit(X, y)

    clf = HybridPostureClassifier(ml_pipeline=rf)
    p_ideal = compute_pressure_features(MockSensorProvider("ideal").read_latest(0.0))
    res = clf.predict(neck_deg=6.0, torso_deg=96.0, shoulder_tilt_deg=1.0, pressure=p_ideal, pose_valid=True)
    assert res.label in POSTURE_CLASSES
