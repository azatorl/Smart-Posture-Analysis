"""Geometry module tests: camera angle estimate, height/distance independence, direction and view quality."""

import math
import pytest

from src.config import PoseLandmarkIndex as idx
from src.geometry import compute_geometric_metrics
from src.pose_detector import LandmarkPoint


def _blank_landmarks(vis: float = 0.0) -> list[LandmarkPoint]:
    return [LandmarkPoint(0.5, 0.5, 0.0, vis) for _ in range(33)]


def _set_pt(lms, index: int, x: float, y: float, z: float = 0.0, vis: float = 0.95):
    lms[index] = LandmarkPoint(x=x, y=y, z=z, visibility=vis)


def test_side_profile_upright_with_knee_visible():
    lms = _blank_landmarks(0.0)
    _set_pt(lms, idx.NOSE, 0.55, 0.25)
    _set_pt(lms, idx.RIGHT_EAR, 0.50, 0.25)
    _set_pt(lms, idx.RIGHT_SHOULDER, 0.50, 0.45)
    _set_pt(lms, idx.RIGHT_HIP, 0.50, 0.70)
    _set_pt(lms, idx.RIGHT_KNEE, 0.70, 0.70)

    res = compute_geometric_metrics(lms, [], 1000, 1000, camera_mode="side_90")
    assert res.pose_valid is True
    assert res.camera_view == "side_90"
    assert "SIDE VIEW (RIGHT" in res.camera_view_label
    assert res.facing_sign == 1.0
    assert res.torso_reference == "knee"
    assert res.neck_angle_deg == pytest.approx(0.0, abs=1e-4)
    assert res.torso_angle_deg == pytest.approx(90.0, abs=1e-4)
    assert res.shoulder_tilt_deg is None
    assert res.visibility_status == "CLEAR"
    assert res.body_visibility_pct >= 75.0


def test_side_profile_knee_occluded_falls_back_to_horizontal():
    lms = _blank_landmarks(0.0)
    _set_pt(lms, idx.NOSE, 0.23, 0.28)
    _set_pt(lms, idx.LEFT_EAR, 0.28, 0.25)
    _set_pt(lms, idx.LEFT_SHOULDER, 0.40, 0.45)
    _set_pt(lms, idx.LEFT_HIP, 0.50, 0.70)
    _set_pt(lms, idx.LEFT_KNEE, 0.30, 0.70, vis=0.20)

    res = compute_geometric_metrics(lms, [], 1000, 1000, camera_mode="side_90")
    assert res.facing_sign == -1.0
    assert "SIDE VIEW (LEFT" in res.camera_view_label
    assert res.torso_reference == "horizontal_fallback"
    assert res.torso_angle_deg is not None and res.torso_angle_deg < 80.0
    assert res.neck_angle_deg is not None and res.neck_angle_deg > 30.0


def test_side_profile_aspect_ratio_invariance():
    lms = _blank_landmarks(0.0)
    ear_x = 0.50 + 100.0 / 1280.0
    ear_y = 0.40 - 100.0 / 720.0
    _set_pt(lms, idx.NOSE, ear_x + 0.04, ear_y)
    _set_pt(lms, idx.RIGHT_EAR, ear_x, ear_y)
    _set_pt(lms, idx.RIGHT_SHOULDER, 0.50, 0.40)
    _set_pt(lms, idx.RIGHT_HIP, 0.50, 0.70)

    res = compute_geometric_metrics(lms, [], 1280, 720, camera_mode="side_90")
    assert res.neck_angle_deg == pytest.approx(45.0, abs=0.2)


def test_side_profile_backward_head_tilt_is_negative():
    lms = _blank_landmarks(0.0)
    _set_pt(lms, idx.NOSE, 0.55, 0.25)
    _set_pt(lms, idx.RIGHT_EAR, 0.45, 0.25)
    _set_pt(lms, idx.RIGHT_SHOULDER, 0.50, 0.45)
    _set_pt(lms, idx.RIGHT_HIP, 0.50, 0.70)

    res = compute_geometric_metrics(lms, [], 1000, 1000, camera_mode="side_90")
    assert res.neck_angle_deg is not None and res.neck_angle_deg < -10.0


def test_stacked_shoulders_in_side_view_do_not_produce_fake_tilt():
    lms = _blank_landmarks(0.0)
    _set_pt(lms, idx.NOSE, 0.55, 0.25)
    _set_pt(lms, idx.RIGHT_EAR, 0.50, 0.25)
    _set_pt(lms, idx.RIGHT_SHOULDER, 0.500, 0.45, vis=0.95)
    _set_pt(lms, idx.LEFT_SHOULDER, 0.505, 0.47, vis=0.70)
    _set_pt(lms, idx.RIGHT_HIP, 0.500, 0.70)

    res = compute_geometric_metrics(lms, [], 1280, 720, camera_mode="auto")
    assert res.camera_view == "side_90"
    assert res.camera_angle_deg is not None and res.camera_angle_deg >= 75.0
    assert res.shoulder_tilt_deg is None


def test_front_and_diagonal_45_camera_angle_and_direction_estimation():
    def _build_pose(yaw_deg: float):
        rad = math.radians(yaw_deg)
        # 2D projection: shoulder width ~ 0.30 * cos(yaw), torso length = 0.40 -> ratio = 0.75 * cos(yaw)
        sh_half_dx = 0.15 * math.cos(rad)
        img = _blank_landmarks(0.0)
        _set_pt(img, idx.NOSE, 0.50 + 0.04 * math.sin(rad), 0.20)
        _set_pt(img, idx.LEFT_EAR, 0.50 + 0.06 * math.cos(rad), 0.20)
        _set_pt(img, idx.RIGHT_EAR, 0.50 - 0.06 * math.cos(rad), 0.20)
        _set_pt(img, idx.LEFT_SHOULDER, 0.50 + sh_half_dx, 0.35)
        _set_pt(img, idx.RIGHT_SHOULDER, 0.50 - sh_half_dx, 0.35)
        _set_pt(img, idx.LEFT_HIP, 0.50 + 0.10 * math.cos(rad), 0.75)
        _set_pt(img, idx.RIGHT_HIP, 0.50 - 0.10 * math.cos(rad), 0.75)

        world = _blank_landmarks(0.0)
        # Positive yaw -> turned right (L shoulder +Z, R shoulder -Z)
        _set_pt(world, idx.NOSE, 0.05 * math.sin(rad), -0.60, -0.20 * math.cos(rad))
        _set_pt(world, idx.LEFT_EAR, 0.08 * math.cos(rad), -0.58, 0.08 * math.sin(rad))
        _set_pt(world, idx.RIGHT_EAR, -0.08 * math.cos(rad), -0.58, -0.08 * math.sin(rad))
        _set_pt(world, idx.LEFT_SHOULDER, 0.18 * math.cos(rad), -0.40, 0.18 * math.sin(rad))
        _set_pt(world, idx.RIGHT_SHOULDER, -0.18 * math.cos(rad), -0.40, -0.18 * math.sin(rad))
        _set_pt(world, idx.LEFT_HIP, 0.12 * math.cos(rad), 0.0, 0.12 * math.sin(rad))
        _set_pt(world, idx.RIGHT_HIP, -0.12 * math.cos(rad), 0.0, -0.12 * math.sin(rad))
        return img, world

    img0, w0 = _build_pose(5.0)
    r_front = compute_geometric_metrics(img0, w0, 1000, 1000, camera_mode="auto")
    assert r_front.camera_view == "front"
    assert "FRONT VIEW" in r_front.camera_view_label
    assert r_front.camera_angle_deg == pytest.approx(5.0, abs=3.0)

    img45r, w45r = _build_pose(45.0)
    r_diag_r = compute_geometric_metrics(img45r, w45r, 1000, 1000, camera_mode="auto")
    assert r_diag_r.camera_view == "diagonal_45"
    assert "DIAGONAL (RIGHT ~45 deg)" == r_diag_r.camera_view_label

    img45l, w45l = _build_pose(-45.0)
    r_diag_l = compute_geometric_metrics(img45l, w45l, 1000, 1000, camera_mode="auto")
    assert r_diag_l.camera_view == "diagonal_45"
    assert "DIAGONAL (LEFT ~45 deg)" == r_diag_l.camera_view_label


def test_height_and_camera_distance_invariance():
    """Ratios and angles must match between a far/short (0.55x) and a near/tall (1.35x) person."""
    def _scaled_pose(scale: float):
        img = _blank_landmarks(0.0)
        cx, cy = 0.50, 0.50
        # 45 deg diagonal perspective at 1280x720 aspect: pixel_dx / pixel_torso = 0.53
        torso_h_norm = 0.30 * scale
        torso_px = torso_h_norm * 720.0
        sh_half_dx_norm = (0.53 * torso_px * 0.5) / 1280.0
        _set_pt(img, idx.NOSE, cx + 0.03 * scale, cy - 0.18 * scale)
        _set_pt(img, idx.LEFT_EAR, cx + 0.04 * scale, cy - 0.18 * scale)
        _set_pt(img, idx.RIGHT_EAR, cx - 0.04 * scale, cy - 0.18 * scale)
        _set_pt(img, idx.LEFT_SHOULDER, cx + sh_half_dx_norm, cy - 0.10 * scale)
        _set_pt(img, idx.RIGHT_SHOULDER, cx - sh_half_dx_norm, cy - 0.10 * scale)
        _set_pt(img, idx.LEFT_HIP, cx + 0.04 * scale, cy - 0.10 * scale + torso_h_norm)
        _set_pt(img, idx.RIGHT_HIP, cx - 0.04 * scale, cy - 0.10 * scale + torso_h_norm)
        return compute_geometric_metrics(img, [], 1280, 720, camera_mode="auto")

    r_far = _scaled_pose(0.55)
    r_near = _scaled_pose(1.35)

    assert r_far.shoulder_to_torso_ratio is not None and r_near.shoulder_to_torso_ratio is not None
    # With the old pixel-width threshold, 0.55x distance looked like a side camera; with ratios both stay diagonal
    assert r_far.shoulder_to_torso_ratio == pytest.approx(r_near.shoulder_to_torso_ratio, abs=0.01)
    assert r_far.camera_angle_deg == pytest.approx(r_near.camera_angle_deg, abs=0.5)
    assert r_far.camera_view == "diagonal_45" and r_near.camera_view == "diagonal_45"


def test_partial_body_visibility_when_hips_occluded():
    lms = _blank_landmarks(0.0)
    _set_pt(lms, idx.NOSE, 0.55, 0.25, vis=0.95)
    _set_pt(lms, idx.RIGHT_EAR, 0.50, 0.25, vis=0.95)
    _set_pt(lms, idx.RIGHT_SHOULDER, 0.50, 0.45, vis=0.95)
    _set_pt(lms, idx.RIGHT_HIP, 0.50, 0.70, vis=0.10)  # Hidden under the desk

    res = compute_geometric_metrics(lms, [], 1000, 1000, camera_mode="side_90")
    assert res.pose_valid is True
    assert res.visibility_status == "PARTIAL"
    assert res.body_visibility_pct < 75.0


def test_frontal_webcam_head_pitch_triggers_green_yellow_red_cleanly():
    """With a front camera: upright is OK, slight lean YELLOW, ~30 deg head drop RED."""
    from src.classifier import evaluate_rule_matrix

    def _frontal_pose(ear_z_ahead: float, nose_drop_y: float):
        img = _blank_landmarks(0.0)
        _set_pt(img, idx.NOSE, 0.50, 0.22 + nose_drop_y * 0.3)
        _set_pt(img, idx.LEFT_EAR, 0.55, 0.21)
        _set_pt(img, idx.RIGHT_EAR, 0.45, 0.21)
        _set_pt(img, idx.LEFT_SHOULDER, 0.62, 0.38)
        _set_pt(img, idx.RIGHT_SHOULDER, 0.38, 0.38)
        _set_pt(img, idx.LEFT_HIP, 0.58, 0.72)
        _set_pt(img, idx.RIGHT_HIP, 0.42, 0.72)

        w = _blank_landmarks(0.0)
        _set_pt(w, idx.LEFT_SHOULDER, 0.18, -0.40, 0.0)
        _set_pt(w, idx.RIGHT_SHOULDER, -0.18, -0.40, 0.0)
        _set_pt(w, idx.LEFT_HIP, 0.12, 0.0, 0.0)
        _set_pt(w, idx.RIGHT_HIP, -0.12, 0.0, 0.0)
        _set_pt(w, idx.LEFT_EAR, 0.08, -0.58, -ear_z_ahead)
        _set_pt(w, idx.RIGHT_EAR, -0.08, -0.58, -ear_z_ahead)
        _set_pt(w, idx.NOSE, 0.0, -0.58 + nose_drop_y, -ear_z_ahead - 0.12)
        return compute_geometric_metrics(img, w, 1280, 720, camera_mode="auto")

    # 1) Upright sitting (must stay GREEN even with BlazePose's ~22 deg ear-shoulder front offset)
    g_upright = _frontal_pose(ear_z_ahead=0.073, nose_drop_y=0.01)
    assert g_upright.neck_angle_deg is not None and g_upright.neck_angle_deg <= 14.0
    assert evaluate_rule_matrix(g_upright.neck_angle_deg, 92.0, 0.0, None, True).label == "OK"

    # 2) Slight head tilt (~18 deg) -> YELLOW (RISKY)
    g_mild = _frontal_pose(ear_z_ahead=0.073, nose_drop_y=0.040)
    assert 14.0 < g_mild.neck_angle_deg <= 24.0
    assert evaluate_rule_matrix(g_mild.neck_angle_deg, 92.0, 0.0, None, True).label == "RISKY"

    # 3) Clear head tilt (~30 deg, no 90 deg needed) -> RED (TEXT_NECK)
    g_bad = _frontal_pose(ear_z_ahead=0.073, nose_drop_y=0.075)
    assert g_bad.neck_angle_deg > 24.0
    assert evaluate_rule_matrix(g_bad.neck_angle_deg, 92.0, 0.0, None, True).label == "TEXT_NECK"


def test_frontal_2d_nose_drop_triggers_even_when_3d_depth_is_flat():
    """With a front camera, even if 3D depth (z) is noisy/flat, the 2D nose drop must go green->yellow->red."""
    from src.classifier import evaluate_rule_matrix

    def _pose_flat_3d(nose_y_norm: float):
        img = _blank_landmarks(0.0)
        _set_pt(img, idx.NOSE, 0.50, nose_y_norm)
        _set_pt(img, idx.LEFT_EAR, 0.55, 0.21)
        _set_pt(img, idx.RIGHT_EAR, 0.45, 0.21)
        _set_pt(img, idx.LEFT_SHOULDER, 0.62, 0.38)
        _set_pt(img, idx.RIGHT_SHOULDER, 0.38, 0.38)
        _set_pt(img, idx.LEFT_HIP, 0.58, 0.72)
        _set_pt(img, idx.RIGHT_HIP, 0.42, 0.72)

        w = _blank_landmarks(0.0)
        _set_pt(w, idx.LEFT_SHOULDER, 0.18, -0.40, 0.0)
        _set_pt(w, idx.RIGHT_SHOULDER, -0.18, -0.40, 0.0)
        _set_pt(w, idx.LEFT_HIP, 0.12, 0.0, 0.0)
        _set_pt(w, idx.RIGHT_HIP, -0.12, 0.0, 0.0)
        # 3D z depth is left completely constant/flat
        _set_pt(w, idx.LEFT_EAR, 0.08, -0.58, -0.02)
        _set_pt(w, idx.RIGHT_EAR, -0.08, -0.58, -0.02)
        _set_pt(w, idx.NOSE, 0.0, -0.58, -0.15)
        return compute_geometric_metrics(img, w, 1280, 720, camera_mode="auto")

    g_ok = _pose_flat_3d(0.22)
    assert g_ok.neck_angle_deg is not None and g_ok.neck_angle_deg <= 14.0
    assert evaluate_rule_matrix(g_ok.neck_angle_deg, 92.0, 0.0, None, True).label == "OK"

    g_yellow = _pose_flat_3d(0.26)
    assert 14.0 < g_yellow.neck_angle_deg <= 24.0
    assert evaluate_rule_matrix(g_yellow.neck_angle_deg, 92.0, 0.0, None, True).label == "RISKY"

    g_red = _pose_flat_3d(0.29)
    assert g_red.neck_angle_deg > 24.0
    assert evaluate_rule_matrix(g_red.neck_angle_deg, 92.0, 0.0, None, True).label == "TEXT_NECK"
