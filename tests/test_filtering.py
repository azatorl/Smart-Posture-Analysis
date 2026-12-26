"""Tests for the EMA filter, calibration (weight-dynamic thresholding) and duration counter."""

import pytest

from src.calibration import PostureCalibrator
from src.filtering import EMAFilter, TimeWindowTracker


def test_ema_initializes_at_first_measurement_not_zero():
    ema = EMAFilter(alpha=0.20)
    assert ema.update(95.0) == pytest.approx(95.0)
    assert ema.update(100.0) == pytest.approx(0.20 * 100.0 + 0.80 * 95.0)


def test_ema_handles_none_and_expires_after_stale_limit():
    ema = EMAFilter(alpha=0.20, max_stale_frames=3)
    assert ema.update(30.0) == pytest.approx(30.0)
    assert ema.update(None) == pytest.approx(30.0)
    assert ema.update(float("nan")) == pytest.approx(30.0)
    assert ema.update(None) == pytest.approx(30.0)
    assert ema.update(None) is None


def test_time_window_tracker_triggers_at_10s_and_survives_brief_glitch():
    tracker = TimeWindowTracker(threshold_sec=10.0, grace_period_sec=0.5)
    s0 = tracker.update(True, "HUNCH", now_sec=100.0)
    assert s0.active_violation and not s0.triggered_alert

    tracker.update(True, "HUNCH", now_sec=105.0)
    s_ok_brief = tracker.update(False, "OK", now_sec=105.3)
    assert s_ok_brief.active_violation

    s_resume = tracker.update(True, "HUNCH", now_sec=105.5)
    assert not s_resume.triggered_alert

    s_alert = tracker.update(True, "HUNCH", now_sec=110.0)
    assert s_alert.triggered_alert is True
    assert s_alert.elapsed_sec == pytest.approx(10.0)

    s_clear = tracker.update(False, "OK", now_sec=111.1)
    assert not s_clear.active_violation
    assert not s_clear.triggered_alert


def test_calibration_aligns_personal_baseline_and_scales_occupancy_by_weight():
    # 45 kg light user (seat pressure ~ 44)
    cal_light = PostureCalibrator(duration_sec=3.0, base_min_occupied_total=15.0, dynamic_occupancy_fraction=0.25)
    cal_light.start(now_sec=10.0)
    cal_light.feed(11.0, 12.0, 92.0, 2.0, seat_pressure=44.0)
    prof_light = cal_light.feed(13.1, 13.0, 91.0, 2.0, seat_pressure=44.0)
    assert prof_light is not None
    assert prof_light.ref_seat_pressure == pytest.approx(44.0)
    assert cal_light.dynamic_occupied_threshold() == pytest.approx(11.0)

    # 115 kg heavy user (seat pressure ~ 260) -> dynamic threshold = 65.0
    # A 30-unit bag/jacket left on the seat is detected as EMPTY
    cal_heavy = PostureCalibrator(duration_sec=3.0, base_min_occupied_total=15.0, dynamic_occupancy_fraction=0.25)
    cal_heavy.start(now_sec=10.0)
    cal_heavy.feed(11.0, 6.0, 95.0, 0.0, seat_pressure=260.0)
    prof_heavy = cal_heavy.feed(13.1, 6.0, 95.0, 0.0, seat_pressure=260.0)
    assert prof_heavy is not None
    assert cal_heavy.dynamic_occupied_threshold() == pytest.approx(65.0)
