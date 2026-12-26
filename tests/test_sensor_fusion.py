"""Tests for pressure sensor JSON parsing, divide-by-zero and weight-independent ratios."""

import pytest

from src.sensor_fusion import (
    MockSensorProvider,
    PressureReading,
    PressureSignalProcessor,
    compute_pressure_features,
    parse_sensor_json,
    parse_sensor_line,
)


def test_asymmetry_index_zero_division_protection_when_empty():
    empty = PressureReading(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, timestamp_sec=1.0)
    feats = compute_pressure_features(empty, min_occupied_total=15.0)
    assert feats.seat_occupied is False
    assert feats.asymmetry_index == 0.0
    assert feats.back_to_seat_ratio == 0.0
    assert feats.heavy_side == "empty"


def test_weight_independence_45kg_vs_115kg_preserves_all_ratios():
    """The same posture ratios must be identical for 45 kg (0.45x) and 115 kg (1.80x) people."""
    r_45 = MockSensorProvider("ideal", weight_scale=0.45).read_latest(1.0)
    r_115 = MockSensorProvider("ideal", weight_scale=1.80).read_latest(1.0)

    f_45 = compute_pressure_features(r_45, min_occupied_total=10.0)
    f_115 = compute_pressure_features(r_115, min_occupied_total=60.0)

    assert f_45.seat_occupied is True and f_115.seat_occupied is True
    assert f_45.back_to_seat_ratio == pytest.approx(f_115.back_to_seat_ratio, abs=1e-5)
    assert f_45.asymmetry_index == pytest.approx(f_115.asymmetry_index, abs=1e-5)
    assert f_45.front_back_ratio == pytest.approx(f_115.front_back_ratio, abs=1e-5)

    # Hunching must be caught by the relative back/seat ratio (< 0.08), not absolute back pressure
    hunch_115 = compute_pressure_features(
        MockSensorProvider("hunch", weight_scale=1.80).read_latest(2.0),
        min_occupied_total=60.0,
    )
    assert hunch_115.back_to_seat_ratio < 0.08


def test_asymmetry_index_detects_left_overload():
    p = MockSensorProvider("lean_left").read_latest(now_sec=1.0)
    feats = compute_pressure_features(p)
    assert feats.seat_occupied is True
    assert feats.heavy_side == "left"
    assert feats.asymmetry_index > 0.30


def test_parse_nested_and_flat_adc_json():
    nested = '{"ts_ms": 100, "seat": {"fl": 30, "fr": 30, "rl": 40, "rr": 40}, "back": {"upper": 20, "lower": 30}, "unit": "pct"}'
    r1 = parse_sensor_json(nested, now_sec=5.0)
    assert r1 is not None
    assert r1.total_seat_pressure == pytest.approx(140.0)
    assert r1.back_mean == pytest.approx(25.0)

    flat_adc = '{"s1": 511.5, "s2": 511.5, "s3": 511.5, "s4": 511.5, "sirt_1": 0}'
    r2 = parse_sensor_json(flat_adc, now_sec=6.0)
    assert r2 is not None
    assert r2.fl == pytest.approx(50.0, abs=0.1)
    assert r2.back_upper == 0.0


def test_malformed_json_returns_none_without_crash():
    assert parse_sensor_json("{bad json") is None
    assert parse_sensor_json("") is None


def test_parse_sensor_line_csv_and_nested_adc_autoscale():
    # 1) 4 sutun CSV (pct 0-100)
    r_csv4 = parse_sensor_line("25.0, 26.0, 40.0, 39.0", now_sec=1.0)
    assert r_csv4 is not None
    assert r_csv4.fl == pytest.approx(25.0)
    assert r_csv4.back_upper == 0.0

    # 2) 6-column CSV (ESP32 12-bit ADC 0..4095 auto scaling)
    r_csv6 = parse_sensor_line("2047.5, 2047.5, 4095, 0, 1023.75, 2047.5", now_sec=2.0)
    assert r_csv6 is not None
    assert r_csv6.fl == pytest.approx(50.0, abs=0.1)
    assert r_csv6.rl == pytest.approx(100.0, abs=0.1)
    assert r_csv6.rr == pytest.approx(0.0, abs=0.1)
    assert r_csv6.back_upper == pytest.approx(25.0, abs=0.1)

    # 3) Auto scaling of nested 12-bit ADC JSON without a unit field
    nested_adc = '{"seat":{"fl":2047.5,"fr":2047.5,"rl":4095,"rr":4095},"back":{"upper":0,"lower":2047.5}}'
    r_nested = parse_sensor_line(nested_adc, now_sec=3.0)
    assert r_nested is not None
    assert r_nested.fl == pytest.approx(50.0, abs=0.1)
    assert r_nested.rl == pytest.approx(100.0, abs=0.1)

    # 4) Invalid CSV lines must not crash
    assert parse_sensor_line("10, 20, 30") is None
    assert parse_sensor_line("10, abc, 30, 40") is None
    assert parse_sensor_line("nan, 10, 20, 30") is None


def test_pressure_signal_processor_tare_and_ema_smoothing(tmp_path):
    proc = PressureSignalProcessor(ema_alpha=0.50)

    # Zero out the 6.0 preload (tare) of the empty cushion
    preload = PressureReading(6.0, 5.0, 8.0, 7.0, 2.0, 3.0, timestamp_sec=1.0, source="serial")
    proc.set_tare(preload)
    assert proc.has_tare is True

    # With only the cushion preload, the reading should drop to ~0
    r_empty_after = proc.process(preload)
    assert r_empty_after is not None
    assert r_empty_after.total_seat_pressure == pytest.approx(0.0)

    # When a real 40.0 load is applied, EMA starts with the first valid sample after subtracting tare
    # (tested with a fresh EMA after clear)
    tare_path = tmp_path / "sensor_tare.json"
    proc.save_tare(tare_path)
    proc2 = PressureSignalProcessor(ema_alpha=0.50)
    assert proc2.load_tare(tare_path) is True

    first_loaded = proc2.process(PressureReading(46.0, 45.0, 48.0, 47.0, 22.0, 23.0, timestamp_sec=2.0))
    assert first_loaded is not None
    assert first_loaded.fl == pytest.approx(40.0)
    assert first_loaded.back_lower == pytest.approx(20.0)

    # On the second reading EMA (0.5 * new + 0.5 * old) must apply
    second_loaded = proc2.process(PressureReading(66.0, 45.0, 48.0, 47.0, 22.0, 23.0, timestamp_sec=2.1))
    assert second_loaded is not None
    assert second_loaded.fl == pytest.approx(50.0)
