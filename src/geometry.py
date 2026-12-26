"""Geometric posture angle calculations, camera view estimation and height/distance-independent normalization."""

from dataclasses import dataclass
import math
from typing import Optional, Sequence, Tuple

from .config import PoseLandmarkIndex as idx
from .pose_detector import LandmarkPoint


@dataclass(frozen=True)
class GeometricMetrics:
    pose_valid: bool
    camera_view: str                    # "front" | "diagonal_45" | "side_90" | "unknown"
    camera_angle_deg: Optional[float]   # 0 = full front, 45 = diagonal, 90 = full side view
    camera_view_label: str              # e.g. "FRONT VIEW (~12 deg)" | "DIAGONAL (RIGHT ~45 deg)" | "SIDE VIEW (LEFT ~86 deg)"
    dominant_side: str                  # "left" | "right" | "both" | "unknown"
    facing_sign: float                  # +1.0 (right) | -1.0 (left) | 0.0 (full front)
    neck_angle_deg: Optional[float]
    torso_angle_deg: Optional[float]
    shoulder_tilt_deg: Optional[float]
    torso_reference: str                # "knee" | "horizontal_fallback" | "world_3d" | "unavailable"
    torso_length_px: Optional[float]
    shoulder_to_torso_ratio: Optional[float]
    body_visibility_pct: float
    visibility_status: str              # "CLEAR" | "PARTIAL" | "NOT DETECTED"


def _vec2_angle_deg(v1: Tuple[float, float], v2: Tuple[float, float]) -> Optional[float]:
    n1 = math.hypot(v1[0], v1[1])
    n2 = math.hypot(v2[0], v2[1])
    if n1 < 1e-6 or n2 < 1e-6:
        return None
    dot = v1[0] * v2[0] + v1[1] * v2[1]
    cross = abs(v1[0] * v2[1] - v1[1] * v2[0])
    return math.degrees(math.atan2(cross, dot))


def _to_px(lm: LandmarkPoint, width: int, height: int) -> Tuple[float, float]:
    return (lm.x * float(width), lm.y * float(height))


def _midpoint_px(
    p1: LandmarkPoint, p2: LandmarkPoint, width: int, height: int
) -> Tuple[float, float]:
    return (0.5 * (p1.x + p2.x) * float(width), 0.5 * (p1.y + p2.y) * float(height))


def _choose_dominant_side(landmarks: Sequence[LandmarkPoint]) -> str:
    left_vis = (
        landmarks[idx.LEFT_EAR].visibility
        + landmarks[idx.LEFT_SHOULDER].visibility
        + landmarks[idx.LEFT_HIP].visibility
    )
    right_vis = (
        landmarks[idx.RIGHT_EAR].visibility
        + landmarks[idx.RIGHT_SHOULDER].visibility
        + landmarks[idx.RIGHT_HIP].visibility
    )
    return "left" if left_vis >= right_vis else "right"


def _detect_facing_sign(
    landmarks: Sequence[LandmarkPoint],
    ear_idx: int,
    shoulder_idx: int,
    hip_idx: int,
    knee_idx: int,
    min_visibility: float,
) -> float:
    nose = landmarks[idx.NOSE]
    ear = landmarks[ear_idx]
    if nose.visibility >= min_visibility and ear.visibility >= min_visibility:
        dx = nose.x - ear.x
        if abs(dx) > 0.01:
            return 1.0 if dx > 0.0 else -1.0

    knee = landmarks[knee_idx]
    hip = landmarks[hip_idx]
    if knee.visibility >= min_visibility and hip.visibility >= min_visibility:
        dx = knee.x - hip.x
        if abs(dx) > 0.02:
            return 1.0 if dx > 0.0 else -1.0

    shoulder = landmarks[shoulder_idx]
    dx = ear.x - shoulder.x
    return 1.0 if dx >= 0.0 else -1.0


def _compute_torso_length_px(
    landmarks: Sequence[LandmarkPoint],
    frame_width: int,
    frame_height: int,
    min_visibility: float,
    dominant: str,
) -> Optional[float]:
    ls, rs = landmarks[idx.LEFT_SHOULDER], landmarks[idx.RIGHT_SHOULDER]
    lh, rh = landmarks[idx.LEFT_HIP], landmarks[idx.RIGHT_HIP]

    if min(ls.visibility, rs.visibility, lh.visibility, rh.visibility) >= min_visibility:
        s_mid = _midpoint_px(ls, rs, frame_width, frame_height)
        h_mid = _midpoint_px(lh, rh, frame_width, frame_height)
        length = math.hypot(s_mid[0] - h_mid[0], s_mid[1] - h_mid[1])
        return length if length > 1e-3 else None

    s_pt = ls if dominant == "left" else rs
    h_pt = lh if dominant == "left" else rh
    if s_pt.visibility >= min_visibility and h_pt.visibility >= min_visibility:
        s_px = _to_px(s_pt, frame_width, frame_height)
        h_px = _to_px(h_pt, frame_width, frame_height)
        length = math.hypot(s_px[0] - h_px[0], s_px[1] - h_px[1])
        return length if length > 1e-3 else None
    return None


def _estimate_camera_azimuth(
    image_lms: Sequence[LandmarkPoint],
    world_lms: Sequence[LandmarkPoint],
    frame_width: int,
    frame_height: int,
    torso_length_px: Optional[float],
    min_visibility: float,
    nominal_shoulder_to_torso_ratio: float,
) -> Tuple[float, Optional[float], float]:
    """Computes the camera angle in [0, 90] and the facing direction from the 3D shoulder vector and 2D foreshortening."""
    ls_img, rs_img = image_lms[idx.LEFT_SHOULDER], image_lms[idx.RIGHT_SHOULDER]
    both_shoulders_vis = min(ls_img.visibility, rs_img.visibility) >= min_visibility

    ls_px = _to_px(ls_img, frame_width, frame_height)
    rs_px = _to_px(rs_img, frame_width, frame_height)
    shoulder_dx_px = abs(ls_px[0] - rs_px[0])

    ratio: Optional[float] = None
    theta_2d: Optional[float] = None
    if torso_length_px is not None and torso_length_px > 1e-3:
        if both_shoulders_vis:
            ratio = shoulder_dx_px / torso_length_px
            cos_val = max(0.0, min(1.0, ratio / max(1e-3, nominal_shoulder_to_torso_ratio)))
            theta_2d = math.degrees(math.acos(cos_val))
        else:
            ratio = 0.0
            theta_2d = 88.0

    theta_3d: Optional[float] = None
    dir_sign_3d: Optional[float] = None
    if len(world_lms) >= 27 and both_shoulders_vis:
        ls_w, rs_w = world_lms[idx.LEFT_SHOULDER], world_lms[idx.RIGHT_SHOULDER]
        dx_w = ls_w.x - rs_w.x
        dz_w = ls_w.z - rs_w.z
        if math.hypot(dx_w, dz_w) > 1e-4:
            theta_3d = math.degrees(math.atan2(abs(dz_w), abs(dx_w)))
            # Right-hand rule: (L - R) x (0, -1, 0) -> fwd_x = dz_w
            fwd_x = dz_w
            if abs(fwd_x) > 0.02:
                dir_sign_3d = 1.0 if fwd_x > 0.0 else -1.0

    # Combine the two measurements according to their reliability
    if theta_3d is not None and theta_2d is not None:
        if both_shoulders_vis:
            camera_angle_deg = 0.65 * theta_3d + 0.35 * theta_2d
        else:
            camera_angle_deg = theta_2d
    elif theta_3d is not None:
        camera_angle_deg = theta_3d
    elif theta_2d is not None:
        camera_angle_deg = theta_2d
    else:
        camera_angle_deg = 0.0 if both_shoulders_vis else 88.0

    camera_angle_deg = max(0.0, min(90.0, camera_angle_deg))

    # Facing direction: +1.0 (right), -1.0 (left)
    dominant = _choose_dominant_side(image_lms)
    ear_i = idx.LEFT_EAR if dominant == "left" else idx.RIGHT_EAR
    sh_i = idx.LEFT_SHOULDER if dominant == "left" else idx.RIGHT_SHOULDER
    hip_i = idx.LEFT_HIP if dominant == "left" else idx.RIGHT_HIP
    knee_i = idx.LEFT_KNEE if dominant == "left" else idx.RIGHT_KNEE

    if dir_sign_3d is not None:
        facing_sign = dir_sign_3d
    else:
        facing_sign = _detect_facing_sign(
            image_lms, ear_i, sh_i, hip_i, knee_i, min_visibility
        )

    return camera_angle_deg, ratio, facing_sign


def _format_camera_view(
    camera_angle_deg: float,
    facing_sign: float,
    diagonal_min_deg: float = 20.0,
    side_min_deg: float = 65.0,
) -> Tuple[str, str]:
    dir_txt = "RIGHT" if facing_sign >= 0.0 else "LEFT"
    if camera_angle_deg < diagonal_min_deg:
        return "front", f"FRONT VIEW (~{camera_angle_deg:.0f} deg)"
    if camera_angle_deg < side_min_deg:
        return "diagonal_45", f"DIAGONAL ({dir_txt} ~{camera_angle_deg:.0f} deg)"
    return "side_90", f"SIDE VIEW ({dir_txt} ~{camera_angle_deg:.0f} deg)"


def _compute_body_visibility(
    landmarks: Sequence[LandmarkPoint],
    camera_view: str,
    dominant: str,
    pose_valid: bool,
    neck_available: bool,
    torso_available: bool,
    clear_pct_threshold: float = 75.0,
) -> Tuple[float, str]:
    nose_vis = landmarks[idx.NOSE].visibility
    ear_vis = max(landmarks[idx.LEFT_EAR].visibility, landmarks[idx.RIGHT_EAR].visibility)
    head_vis = 0.5 * (nose_vis + ear_vis)

    if camera_view == "side_90":
        sh_i = idx.LEFT_SHOULDER if dominant == "left" else idx.RIGHT_SHOULDER
        hip_i = idx.LEFT_HIP if dominant == "left" else idx.RIGHT_HIP
        knee_i = idx.LEFT_KNEE if dominant == "left" else idx.RIGHT_KNEE
        shoulder_vis = landmarks[sh_i].visibility
        hip_vis = landmarks[hip_i].visibility
        knee_vis = landmarks[knee_i].visibility
    else:
        shoulder_vis = 0.5 * (
            landmarks[idx.LEFT_SHOULDER].visibility + landmarks[idx.RIGHT_SHOULDER].visibility
        )
        hip_vis = 0.5 * (
            landmarks[idx.LEFT_HIP].visibility + landmarks[idx.RIGHT_HIP].visibility
        )
        knee_vis = 0.5 * (
            landmarks[idx.LEFT_KNEE].visibility + landmarks[idx.RIGHT_KNEE].visibility
        )

    score = 100.0 * (0.25 * head_vis + 0.35 * shoulder_vis + 0.30 * hip_vis + 0.10 * knee_vis)
    score = max(0.0, min(100.0, score))

    if not pose_valid:
        return score, "NOT DETECTED"
    if score >= clear_pct_threshold and neck_available and torso_available:
        return score, "CLEAR"
    return score, "PARTIAL"


def _compute_3d_diagonal_metrics(
    image_lms: Sequence[LandmarkPoint],
    world_lms: Sequence[LandmarkPoint],
    frame_width: int,
    frame_height: int,
    min_visibility: float,
) -> Tuple[Optional[float], Optional[float], Optional[float], str]:
    """Computes 3D neck, 3D torso and 2D shoulder symmetry angles for front and diagonal camera modes."""
    ls_img, rs_img = image_lms[idx.LEFT_SHOULDER], image_lms[idx.RIGHT_SHOULDER]
    lh_img, rh_img = image_lms[idx.LEFT_HIP], image_lms[idx.RIGHT_HIP]
    le_img, re_img = image_lms[idx.LEFT_EAR], image_lms[idx.RIGHT_EAR]

    ls_px = _to_px(ls_img, frame_width, frame_height)
    rs_px = _to_px(rs_img, frame_width, frame_height)
    shoulder_dx = abs(ls_px[0] - rs_px[0])
    shoulder_tilt = (
        math.degrees(math.atan2(abs(ls_px[1] - rs_px[1]), shoulder_dx))
        if min(ls_img.visibility, rs_img.visibility) >= min_visibility and shoulder_dx > 1e-6
        else None
    )

    if len(world_lms) < 27 or min(ls_img.visibility, rs_img.visibility) < min_visibility:
        return None, None, shoulder_tilt, "unavailable"

    ls_w, rs_w = world_lms[idx.LEFT_SHOULDER], world_lms[idx.RIGHT_SHOULDER]
    lr_x = ls_w.x - rs_w.x
    lr_z = ls_w.z - rs_w.z
    lr_norm = math.hypot(lr_x, lr_z)
    if lr_norm < 1e-6:
        return None, None, shoulder_tilt, "unavailable"
    lr_x /= lr_norm
    lr_z /= lr_norm

    fwd_x, fwd_z = lr_z, -lr_x

    nose_w = world_lms[idx.NOSE]
    ear_pts = [
        world_lms[i]
        for i, img in ((idx.LEFT_EAR, le_img), (idx.RIGHT_EAR, re_img))
        if img.visibility >= min_visibility
    ]
    mid_shoulder = (
        0.5 * (ls_w.x + rs_w.x),
        0.5 * (ls_w.y + rs_w.y),
        0.5 * (ls_w.z + rs_w.z),
    )

    neck_angle: Optional[float] = None
    if ear_pts:
        mid_ear = (
            sum(p.x for p in ear_pts) / len(ear_pts),
            sum(p.y for p in ear_pts) / len(ear_pts),
            sum(p.z for p in ear_pts) / len(ear_pts),
        )
        if image_lms[idx.NOSE].visibility >= min_visibility:
            nose_dot = (nose_w.x - mid_ear[0]) * fwd_x + (nose_w.z - mid_ear[2]) * fwd_z
            if nose_dot < -0.02:
                fwd_x, fwd_z = -fwd_x, -fwd_z

        dv = (
            mid_ear[0] - mid_shoulder[0],
            mid_ear[1] - mid_shoulder[1],
            mid_ear[2] - mid_shoulder[2],
        )
        f_comp = dv[0] * fwd_x + dv[2] * fwd_z
        u_comp = -dv[1]
        protract_deg = math.degrees(math.atan2(f_comp, u_comp))
        # With front/diagonal cameras BlazePose 3D gives a natural ~14 deg ear-shoulder offset
        # even when sitting upright; a dead zone compensates for it.
        protract_adj = max(0.0, protract_deg - 14.0) if protract_deg > 0.0 else protract_deg

        # Head tilt forward/down (nose-ear pitch): catches the chin dropping without waiting for 90 deg
        head_pitch_deg: Optional[float] = None
        if image_lms[idx.NOSE].visibility >= min_visibility:
            hv = (
                nose_w.x - mid_ear[0],
                nose_w.y - mid_ear[1],
                nose_w.z - mid_ear[2],
            )
            h_fwd = max(0.03, hv[0] * fwd_x + hv[2] * fwd_z)
            h_down = hv[1]
            head_pitch_deg = math.degrees(math.atan2(h_down, h_fwd))

        # 2D front-camera head drop angle (not affected by monocular 3D z uncertainty)
        pitch_2d_front: Optional[float] = None
        if image_lms[idx.NOSE].visibility >= min_visibility:
            ear_ys = [
                _to_px(img, frame_width, frame_height)[1]
                for img in (le_img, re_img)
                if img.visibility >= min_visibility
            ]
            sh_w_px = math.hypot(ls_px[0] - rs_px[0], ls_px[1] - rs_px[1])
            ref_sh_px = sh_w_px
            if min(lh_img.visibility, rh_img.visibility) >= min_visibility:
                s_mid_px = _midpoint_px(ls_img, rs_img, frame_width, frame_height)
                h_mid_px = _midpoint_px(lh_img, rh_img, frame_width, frame_height)
                torso_px = math.hypot(s_mid_px[0] - h_mid_px[0], s_mid_px[1] - h_mid_px[1])
                ref_sh_px = max(sh_w_px, 0.75 * torso_px)
            if ear_ys and ref_sh_px > 20.0:
                mid_ear_y_px = sum(ear_ys) / len(ear_ys)
                nose_y_px = _to_px(image_lms[idx.NOSE], frame_width, frame_height)[1]
                pitch_2d_front = math.degrees(
                    math.atan2(nose_y_px - mid_ear_y_px, 0.33 * ref_sh_px)
                )

        pitch_cues = [p for p in (head_pitch_deg, pitch_2d_front) if p is not None]
        if not pitch_cues:
            neck_angle = protract_adj
        elif min(pitch_cues) < -14.0 and max(pitch_cues) <= 5.0 and protract_adj <= 5.0:
            neck_angle = min(protract_adj, min(pitch_cues))
        else:
            neck_angle = max(protract_adj, max(pitch_cues))

    torso_angle: Optional[float] = None
    torso_ref = "unavailable"
    if min(lh_img.visibility, rh_img.visibility) >= min_visibility:
        lh_w, rh_w = world_lms[idx.LEFT_HIP], world_lms[idx.RIGHT_HIP]
        mid_hip = (
            0.5 * (lh_w.x + rh_w.x),
            0.5 * (lh_w.y + rh_w.y),
            0.5 * (lh_w.z + rh_w.z),
        )
        t_vec = (
            mid_shoulder[0] - mid_hip[0],
            mid_shoulder[1] - mid_hip[1],
            mid_shoulder[2] - mid_hip[2],
        )
        t_sag = (t_vec[0] * fwd_x + t_vec[2] * fwd_z, -t_vec[1])

        lk_img, rk_img = image_lms[idx.LEFT_KNEE], image_lms[idx.RIGHT_KNEE]
        if min(lk_img.visibility, rk_img.visibility) >= min_visibility:
            lk_w, rk_w = world_lms[idx.LEFT_KNEE], world_lms[idx.RIGHT_KNEE]
            mid_knee = (
                0.5 * (lk_w.x + rk_w.x),
                0.5 * (lk_w.y + rk_w.y),
                0.5 * (lk_w.z + rk_w.z),
            )
            r_vec = (
                mid_knee[0] - mid_hip[0],
                mid_knee[1] - mid_hip[1],
                mid_knee[2] - mid_hip[2],
            )
            r_sag = (r_vec[0] * fwd_x + r_vec[2] * fwd_z, -r_vec[1])
            torso_angle = _vec2_angle_deg(t_sag, r_sag)
            torso_ref = "world_3d"
        else:
            torso_angle = _vec2_angle_deg(t_sag, (1.0, 0.0))
            torso_ref = "horizontal_fallback"

    return neck_angle, torso_angle, shoulder_tilt, torso_ref


def compute_geometric_metrics(
    image_landmarks: Sequence[LandmarkPoint],
    world_landmarks: Sequence[LandmarkPoint],
    frame_width: int,
    frame_height: int,
    min_visibility: float = 0.60,
    min_shoulder_dx_for_tilt: float = 0.08,
    camera_mode: str = "auto",
    nominal_shoulder_to_torso_ratio: float = 0.75,
    diagonal_view_min_deg: float = 20.0,
    side_view_min_deg: float = 65.0,
    clear_visibility_pct: float = 75.0,
) -> GeometricMetrics:
    """Camera angle estimate, height/distance-independent ratios and ergonomic joint angles."""
    if len(image_landmarks) < 27:
        return GeometricMetrics(
            pose_valid=False,
            camera_view="unknown",
            camera_angle_deg=None,
            camera_view_label="WAITING FOR CAMERA",
            dominant_side="unknown",
            facing_sign=0.0,
            neck_angle_deg=None,
            torso_angle_deg=None,
            shoulder_tilt_deg=None,
            torso_reference="unavailable",
            torso_length_px=None,
            shoulder_to_torso_ratio=None,
            body_visibility_pct=0.0,
            visibility_status="NOT DETECTED",
        )

    dominant = _choose_dominant_side(image_landmarks)
    torso_length_px = _compute_torso_length_px(
        image_landmarks, frame_width, frame_height, min_visibility, dominant
    )

    est_angle_deg, sh_torso_ratio, facing_est = _estimate_camera_azimuth(
        image_landmarks,
        world_landmarks,
        frame_width,
        frame_height,
        torso_length_px,
        min_visibility,
        nominal_shoulder_to_torso_ratio,
    )

    # Use the automatically estimated angle unless the user forced a mode
    if camera_mode == "side_90":
        camera_angle_deg = max(side_view_min_deg, est_angle_deg)
    elif camera_mode == "diagonal_45":
        camera_angle_deg = min(side_view_min_deg - 1.0, max(diagonal_view_min_deg, est_angle_deg))
    elif camera_mode == "front":
        camera_angle_deg = min(diagonal_view_min_deg - 1.0, est_angle_deg)
    else:
        camera_angle_deg = est_angle_deg

    camera_view, view_label = _format_camera_view(
        camera_angle_deg, facing_est, diagonal_view_min_deg, side_view_min_deg
    )

    ls = image_landmarks[idx.LEFT_SHOULDER]
    rs = image_landmarks[idx.RIGHT_SHOULDER]
    both_shoulders_vis = min(ls.visibility, rs.visibility) >= min_visibility

    # Height/distance-independent shoulder visibility check (fallback: normalized screen width)
    if sh_torso_ratio is not None:
        frontal_shoulders_clear = both_shoulders_vis and sh_torso_ratio >= 0.28
    else:
        frontal_shoulders_clear = both_shoulders_vis and abs(ls.x - rs.x) >= min_shoulder_dx_for_tilt

    if camera_view in ("front", "diagonal_45") and frontal_shoulders_clear:
        neck_3d, torso_3d, shoulder_tilt, torso_ref_3d = _compute_3d_diagonal_metrics(
            image_landmarks, world_landmarks, frame_width, frame_height, min_visibility
        )
        if neck_3d is not None or torso_3d is not None or shoulder_tilt is not None:
            pose_valid = neck_3d is not None or torso_3d is not None
            vis_pct, vis_status = _compute_body_visibility(
                image_landmarks,
                camera_view,
                "both",
                pose_valid,
                neck_3d is not None,
                torso_3d is not None,
                clear_visibility_pct,
            )
            return GeometricMetrics(
                pose_valid=pose_valid,
                camera_view=camera_view,
                camera_angle_deg=camera_angle_deg,
                camera_view_label=view_label,
                dominant_side="both",
                facing_sign=0.0 if camera_view == "front" else facing_est,
                neck_angle_deg=neck_3d,
                torso_angle_deg=torso_3d,
                shoulder_tilt_deg=shoulder_tilt,
                torso_reference=torso_ref_3d,
                torso_length_px=torso_length_px,
                shoulder_to_torso_ratio=sh_torso_ratio,
                body_visibility_pct=vis_pct,
                visibility_status=vis_status,
            )

    # Side view (90 deg) or 2D sagittal calculation
    if dominant == "left":
        ear_i, shoulder_i, hip_i, knee_i = (
            idx.LEFT_EAR, idx.LEFT_SHOULDER, idx.LEFT_HIP, idx.LEFT_KNEE
        )
    else:
        ear_i, shoulder_i, hip_i, knee_i = (
            idx.RIGHT_EAR, idx.RIGHT_SHOULDER, idx.RIGHT_HIP, idx.RIGHT_KNEE
        )

    ear = image_landmarks[ear_i]
    shoulder = image_landmarks[shoulder_i]
    hip = image_landmarks[hip_i]
    knee = image_landmarks[knee_i]

    facing = _detect_facing_sign(
        image_landmarks, ear_i, shoulder_i, hip_i, knee_i, min_visibility
    )
    _, view_label = _format_camera_view(
        camera_angle_deg, facing, diagonal_view_min_deg, side_view_min_deg
    )

    neck_angle: Optional[float] = None
    if ear.visibility >= min_visibility and shoulder.visibility >= min_visibility:
        e_px = _to_px(ear, frame_width, frame_height)
        s_px = _to_px(shoulder, frame_width, frame_height)
        f_comp = facing * (e_px[0] - s_px[0])
        u_comp = s_px[1] - e_px[1]
        protract_2d = math.degrees(math.atan2(f_comp, u_comp))
        neck_angle = protract_2d

        nose = image_landmarks[idx.NOSE]
        if nose.visibility >= min_visibility:
            n_px = _to_px(nose, frame_width, frame_height)
            hf = max(8.0, facing * (n_px[0] - e_px[0]))
            hd = n_px[1] - e_px[1]
            pitch_2d = math.degrees(math.atan2(hd, hf))
            if pitch_2d > 12.0:
                neck_angle = max(protract_2d, pitch_2d)

    torso_angle: Optional[float] = None
    torso_ref = "unavailable"
    if shoulder.visibility >= min_visibility and hip.visibility >= min_visibility:
        s_px = _to_px(shoulder, frame_width, frame_height)
        h_px = _to_px(hip, frame_width, frame_height)
        t_vec = (s_px[0] - h_px[0], s_px[1] - h_px[1])

        if knee.visibility >= min_visibility:
            k_px = _to_px(knee, frame_width, frame_height)
            r_vec = (k_px[0] - h_px[0], k_px[1] - h_px[1])
            if math.hypot(r_vec[0], r_vec[1]) > 10.0:
                torso_angle = _vec2_angle_deg(t_vec, r_vec)
                torso_ref = "knee"

        if torso_angle is None:
            torso_angle = _vec2_angle_deg(t_vec, (facing * 100.0, 0.0))
            torso_ref = "horizontal_fallback"

    shoulder_tilt = None
    if camera_view != "side_90" and frontal_shoulders_clear:
        ls_px = _to_px(ls, frame_width, frame_height)
        rs_px = _to_px(rs, frame_width, frame_height)
        shoulder_tilt = math.degrees(
            math.atan2(abs(ls_px[1] - rs_px[1]), abs(ls_px[0] - rs_px[0]))
        )

    pose_valid = neck_angle is not None or torso_angle is not None
    vis_pct, vis_status = _compute_body_visibility(
        image_landmarks,
        camera_view,
        dominant,
        pose_valid,
        neck_angle is not None,
        torso_angle is not None,
        clear_visibility_pct,
    )
    return GeometricMetrics(
        pose_valid=pose_valid,
        camera_view=camera_view,
        camera_angle_deg=camera_angle_deg,
        camera_view_label=view_label,
        dominant_side=dominant,
        facing_sign=facing,
        neck_angle_deg=neck_angle,
        torso_angle_deg=torso_angle,
        shoulder_tilt_deg=shoulder_tilt,
        torso_reference=torso_ref,
        torso_length_px=torso_length_px,
        shoulder_to_torso_ratio=sh_torso_ratio,
        body_visibility_pct=vis_pct,
        visibility_status=vis_status,
    )
