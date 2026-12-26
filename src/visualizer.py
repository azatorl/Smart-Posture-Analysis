"""OpenCV T-skeleton, head circle, gaze arrow, body silhouette and telemetry HUD visualizer."""

import math
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .alerts import SessionStats
from .classifier import ClassificationDecision
from .config import PoseLandmarkIndex as idx
from .filtering import DurationStatus
from .geometry import GeometricMetrics
from .pose_detector import LandmarkPoint
from .sensor_fusion import PressureFeatures, PressureReading


CRITICAL_INDICES = (
    idx.NOSE,
    idx.LEFT_EYE,
    idx.RIGHT_EYE,
    idx.LEFT_EAR,
    idx.RIGHT_EAR,
    idx.LEFT_SHOULDER,
    idx.RIGHT_SHOULDER,
    idx.LEFT_HIP,
    idx.RIGHT_HIP,
    idx.LEFT_KNEE,
    idx.RIGHT_KNEE,
)

# OpenCV BGR colors
COLOR_GREEN = (60, 205, 85)
COLOR_YELLOW = (0, 205, 255)
COLOR_RED = (55, 55, 240)
COLOR_CYAN = (235, 210, 40)
COLOR_GRAY = (170, 175, 180)
COLOR_DARK_BG = (24, 26, 30)
COLOR_WHITE = (245, 245, 248)


def _status_color(decision: ClassificationDecision, alert_triggered: bool) -> Tuple[int, int, int]:
    if decision.label == "EMPTY":
        return COLOR_GRAY
    if decision.severity == 0:
        return COLOR_GREEN
    if decision.severity == 1 and not alert_triggered:
        return COLOR_YELLOW
    return COLOR_RED


def _heat_color_pct(pct: float) -> Tuple[int, int, int]:
    v = max(0.0, min(100.0, pct)) / 100.0
    if v < 0.5:
        t = v * 2.0
        return (int(220 * (1.0 - t)), int(200 * t), 40)
    t = (v - 0.5) * 2.0
    return (30, int(200 * (1.0 - t)), min(255, int(235 * t + 40 * (1.0 - t))))


def _to_int_pt(lm: LandmarkPoint, w: int, h: int) -> Tuple[int, int]:
    return (int(round(lm.x * w)), int(round(lm.y * h)))


def _draw_dashed_line(
    frame: np.ndarray,
    pt1: Tuple[int, int],
    pt2: Tuple[int, int],
    color: Tuple[int, int, int],
    thickness: int = 2,
    dash_len: int = 10,
    gap_len: int = 7,
) -> None:
    dx = pt2[0] - pt1[0]
    dy = pt2[1] - pt1[1]
    dist = math.hypot(dx, dy)
    if dist < 1.0:
        return
    ux, uy = dx / dist, dy / dist
    step = dash_len + gap_len
    pos = 0.0
    while pos < dist:
        end_pos = min(dist, pos + dash_len)
        p_start = (int(round(pt1[0] + ux * pos)), int(round(pt1[1] + uy * pos)))
        p_end = (int(round(pt1[0] + ux * end_pos)), int(round(pt1[1] + uy * end_pos)))
        cv2.line(frame, p_start, p_end, color, thickness, cv2.LINE_AA)
        pos += step


def _draw_dashed_rect(
    frame: np.ndarray,
    tl: Tuple[int, int],
    br: Tuple[int, int],
    color: Tuple[int, int, int],
    thickness: int = 2,
    dash_len: int = 12,
    gap_len: int = 8,
) -> None:
    tr = (br[0], tl[1])
    bl = (tl[0], br[1])
    _draw_dashed_line(frame, tl, tr, color, thickness, dash_len, gap_len)
    _draw_dashed_line(frame, tr, br, color, thickness, dash_len, gap_len)
    _draw_dashed_line(frame, br, bl, color, thickness, dash_len, gap_len)
    _draw_dashed_line(frame, bl, tl, color, thickness, dash_len, gap_len)


def _blend_filled_rect(
    frame: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    color: Tuple[int, int, int],
    alpha: float,
) -> None:
    """Alpha-blends only the target rectangle (ROI) without copying the whole frame."""
    h, w = frame.shape[:2]
    rx1 = max(0, min(w, int(x1)))
    ry1 = max(0, min(h, int(y1)))
    rx2 = max(0, min(w, int(x2)))
    ry2 = max(0, min(h, int(y2)))
    if rx2 <= rx1 or ry2 <= ry1:
        return
    roi = frame[ry1:ry2, rx1:rx2]
    overlay = np.empty_like(roi)
    overlay[:] = color
    cv2.addWeighted(overlay, alpha, roi, 1.0 - alpha, 0, roi)


def _visibility_box_color(vis_status: str) -> Tuple[int, int, int]:
    if vis_status == "CLEAR":
        return COLOR_GREEN
    if vis_status == "PARTIAL":
        return COLOR_YELLOW
    return COLOR_RED


def draw_t_skeleton_and_silhouette(
    frame: np.ndarray,
    landmarks: Sequence[LandmarkPoint],
    metrics: GeometricMetrics,
    min_visibility: float = 0.60,
    accent_color: Tuple[int, int, int] = COLOR_GREEN,
) -> None:
    """Draws the translucent torso silhouette, dashed detection box, T-skeleton and head circle."""
    h, w = frame.shape[:2]

    if not landmarks or not metrics.pose_valid:
        # Show a guide box in the middle if no body is detected
        pad_x, pad_y = int(w * 0.25), int(h * 0.14)
        _draw_dashed_rect(frame, (pad_x, pad_y), (w - pad_x, h - pad_y), COLOR_RED, thickness=2)
        cv2.rectangle(frame, (pad_x, max(6, pad_y - 24)), (pad_x + 310, pad_y), COLOR_RED, -1)
        cv2.putText(
            frame,
            "VUCUT ALGILANMADI (%0)",
            (pad_x + 8, max(20, pad_y - 7)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            COLOR_WHITE,
            1,
            cv2.LINE_AA,
        )
        return

    ls, rs = landmarks[idx.LEFT_SHOULDER], landmarks[idx.RIGHT_SHOULDER]
    lh, rh = landmarks[idx.LEFT_HIP], landmarks[idx.RIGHT_HIP]
    le, re = landmarks[idx.LEFT_EAR], landmarks[idx.RIGHT_EAR]
    nose = landmarks[idx.NOSE]

    ls_vis = ls.visibility >= min_visibility
    rs_vis = rs.visibility >= min_visibility
    lh_vis = lh.visibility >= min_visibility
    rh_vis = rh.visibility >= min_visibility
    le_vis = le.visibility >= min_visibility
    re_vis = re.visibility >= min_visibility
    nose_vis = nose.visibility >= min_visibility

    ls_pt = _to_int_pt(ls, w, h) if ls_vis else None
    rs_pt = _to_int_pt(rs, w, h) if rs_vis else None
    lh_pt = _to_int_pt(lh, w, h) if lh_vis else None
    rh_pt = _to_int_pt(rh, w, h) if rh_vis else None

    mid_shoulder: Optional[Tuple[int, int]] = None
    if ls_pt and rs_pt:
        mid_shoulder = ((ls_pt[0] + rs_pt[0]) // 2, (ls_pt[1] + rs_pt[1]) // 2)
    elif ls_pt or rs_pt:
        mid_shoulder = ls_pt or rs_pt

    mid_hip: Optional[Tuple[int, int]] = None
    if lh_pt and rh_pt:
        mid_hip = ((lh_pt[0] + rh_pt[0]) // 2, (lh_pt[1] + rh_pt[1]) // 2)
    elif lh_pt or rh_pt:
        mid_hip = lh_pt or rh_pt

    scale_px = metrics.torso_length_px
    if scale_px is None:
        if mid_shoulder and mid_hip:
            scale_px = max(80.0, math.hypot(mid_shoulder[0] - mid_hip[0], mid_shoulder[1] - mid_hip[1]))
        elif ls_pt and rs_pt:
            scale_px = max(80.0, math.hypot(ls_pt[0] - rs_pt[0], ls_pt[1] - rs_pt[1]) * 1.35)
        else:
            scale_px = 160.0

    # Head center and head circle radius proportional to height/distance
    head_center: Optional[Tuple[int, int]] = None
    if le_vis and re_vis:
        le_pt, re_pt = _to_int_pt(le, w, h), _to_int_pt(re, w, h)
        if nose_vis:
            n_pt = _to_int_pt(nose, w, h)
            head_center = (
                int(round(0.4 * (le_pt[0] + re_pt[0]) + 0.2 * n_pt[0])),
                int(round(0.4 * (le_pt[1] + re_pt[1]) + 0.2 * n_pt[1])),
            )
        else:
            head_center = ((le_pt[0] + re_pt[0]) // 2, (le_pt[1] + re_pt[1]) // 2)
    elif le_vis or re_vis:
        ear_pt = _to_int_pt(le if le_vis else re, w, h)
        if nose_vis:
            n_pt = _to_int_pt(nose, w, h)
            head_center = (
                int(round(0.60 * ear_pt[0] + 0.40 * n_pt[0])),
                int(round(0.60 * ear_pt[1] + 0.40 * n_pt[1])),
            )
        else:
            head_center = ear_pt
    elif nose_vis:
        head_center = _to_int_pt(nose, w, h)

    head_radius = int(max(14, min(68, round(0.22 * scale_px))))

    # 1. Translucent torso silhouette polygon
    poly_pts: Optional[np.ndarray] = None
    if ls_pt and rs_pt and lh_pt and rh_pt and abs(ls_pt[0] - rs_pt[0]) > 14:
        poly_pts = np.array([ls_pt, rs_pt, rh_pt, lh_pt], dtype=np.int32)
    elif mid_shoulder and mid_hip:
        half_w = int(max(14, round(0.14 * scale_px)))
        poly_pts = np.array(
            [
                (mid_shoulder[0] - half_w, mid_shoulder[1]),
                (mid_shoulder[0] + half_w, mid_shoulder[1]),
                (mid_hip[0] + half_w, mid_hip[1]),
                (mid_hip[0] - half_w, mid_hip[1]),
            ],
            dtype=np.int32,
        )

    if poly_pts is not None:
        bx, by, bw, bh = cv2.boundingRect(poly_pts)
        rx1 = max(0, bx)
        ry1 = max(0, by)
        rx2 = min(w, bx + bw)
        ry2 = min(h, by + bh)
        if rx2 > rx1 and ry2 > ry1:
            roi = frame[ry1:ry2, rx1:rx2]
            sil_overlay = roi.copy()
            shifted_pts = poly_pts - np.array([rx1, ry1], dtype=np.int32)
            cv2.fillPoly(sil_overlay, [shifted_pts], accent_color)
            cv2.addWeighted(sil_overlay, 0.22, roi, 0.78, 0, roi)
        cv2.polylines(frame, [poly_pts], True, accent_color, 1, cv2.LINE_AA)

    # 2. Dashed gray vertical reference axis going up from the hip
    if mid_hip is not None:
        ref_top_y = max(12, int(round(mid_hip[1] - 1.35 * scale_px)))
        _draw_dashed_line(frame, mid_hip, (mid_hip[0], ref_top_y), COLOR_GRAY, thickness=2, dash_len=9, gap_len=7)
    elif mid_shoulder is not None:
        ref_top_y = max(12, int(round(mid_shoulder[1] - 0.65 * scale_px)))
        _draw_dashed_line(
            frame,
            (mid_shoulder[0], min(h - 10, mid_shoulder[1] + 40)),
            (mid_shoulder[0], ref_top_y),
            COLOR_GRAY,
            thickness=2,
            dash_len=9,
            gap_len=7,
        )

    # 3. T-shaped skeleton: vertical spine line + horizontal left/right shoulder line
    if mid_hip is not None and mid_shoulder is not None:
        cv2.line(frame, mid_hip, mid_shoulder, accent_color, 4, cv2.LINE_AA)

    if ls_pt and rs_pt and math.hypot(ls_pt[0] - rs_pt[0], ls_pt[1] - rs_pt[1]) > 14.0:
        cv2.line(frame, ls_pt, rs_pt, accent_color, 4, cv2.LINE_AA)
    elif mid_shoulder is not None:
        bar_half = int(max(20, round(0.16 * scale_px)))
        cv2.line(
            frame,
            (mid_shoulder[0] - bar_half, mid_shoulder[1]),
            (mid_shoulder[0] + bar_half, mid_shoulder[1]),
            accent_color,
            4,
            cv2.LINE_AA,
        )

    if lh_pt and rh_pt and math.hypot(lh_pt[0] - rh_pt[0], lh_pt[1] - rh_pt[1]) > 14.0:
        cv2.line(frame, lh_pt, rh_pt, accent_color, 2, cv2.LINE_AA)

    # Visible knee connections (show the sitting angle when present)
    for hip_i, knee_i in ((idx.LEFT_HIP, idx.LEFT_KNEE), (idx.RIGHT_HIP, idx.RIGHT_KNEE)):
        hp, kn = landmarks[hip_i], landmarks[knee_i]
        if hp.visibility >= min_visibility and kn.visibility >= min_visibility:
            cv2.line(frame, _to_int_pt(hp, w, h), _to_int_pt(kn, w, h), accent_color, 2, cv2.LINE_AA)

    # 4. Neck line, round head circle and gaze arrow toward the nose
    if mid_shoulder is not None and head_center is not None:
        cv2.line(frame, mid_shoulder, head_center, accent_color, 3, cv2.LINE_AA)

    if head_center is not None:
        cv2.circle(frame, head_center, head_radius, accent_color, 2, cv2.LINE_AA)
        cv2.circle(frame, head_center, 4, COLOR_WHITE, -1, cv2.LINE_AA)

        if nose_vis:
            n_pt = _to_int_pt(nose, w, h)
            gx = n_pt[0] - head_center[0]
            gy = n_pt[1] - head_center[1]
            g_len = math.hypot(gx, gy)
            min_arrow_offset = max(10.0, head_radius * 0.42)
            # In front view the nose is almost on the head center; to avoid turning tiny pixel jitter
            # into a huge arrow, draw it only for clear sideways/vertical direction, otherwise a fixed reticle.
            if g_len >= min_arrow_offset or (metrics.camera_view == "side_90" and g_len > 6.0):
                arrow_len = max(min(head_radius * 1.45, g_len * 1.25), head_radius * 0.95)
                end_pt = (
                    int(round(head_center[0] + (gx / g_len) * arrow_len)),
                    int(round(head_center[1] + (gy / g_len) * arrow_len)),
                )
                cv2.arrowedLine(frame, head_center, end_pt, COLOR_CYAN, 2, cv2.LINE_AA, tipLength=0.30)
            else:
                cv2.circle(frame, n_pt, 5, COLOR_CYAN, -1, cv2.LINE_AA)
                cv2.circle(frame, n_pt, 9, COLOR_CYAN, 1, cv2.LINE_AA)

    # Key joint points
    for pt in (ls_pt, rs_pt, lh_pt, rh_pt, mid_shoulder, mid_hip):
        if pt is not None:
            cv2.circle(frame, pt, 5, COLOR_WHITE, -1, cv2.LINE_AA)
            cv2.circle(frame, pt, 5, accent_color, 2, cv2.LINE_AA)

    # 5. Dashed detection box around the body ("BODY DETECTED (%...)")
    xs: List[int] = []
    ys: List[int] = []
    for i in CRITICAL_INDICES:
        lm = landmarks[i]
        if lm.visibility >= min_visibility:
            px, py = _to_int_pt(lm, w, h)
            xs.append(px)
            ys.append(py)
    if head_center is not None:
        xs.extend([head_center[0] - head_radius, head_center[0] + head_radius])
        ys.extend([head_center[1] - head_radius, head_center[1] + head_radius])

    if xs and ys:
        pad = 18
        x1 = max(6, min(xs) - pad)
        y1 = max(28, min(ys) - pad)
        x2 = min(w - 6, max(xs) + pad)
        y2 = min(h - 6, max(ys) + pad)
        box_col = _visibility_box_color(metrics.visibility_status)
        _draw_dashed_rect(frame, (x1, y1), (x2, y2), box_col, thickness=2, dash_len=12, gap_len=8)
        tag = f"BODY DETECTED ({metrics.body_visibility_pct:.0f}% {metrics.visibility_status})"
        (tw, _), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.46, 1)
        tag_w = min(w - x1 - 4, tw + 14)
        cv2.rectangle(frame, (x1, max(4, y1 - 24)), (x1 + tag_w, y1), box_col, -1)
        cv2.putText(
            frame,
            tag,
            (x1 + 6, max(18, y1 - 7)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (18, 18, 22),
            1,
            cv2.LINE_AA,
        )


def draw_pressure_heatmap(
    frame: np.ndarray,
    reading: Optional[PressureReading],
    features: Optional[PressureFeatures],
    sensor_status: Optional[str] = None,
) -> None:
    """Draws the 2x2 seat + backrest pressure heat map and weight-independent ratios in the bottom-right corner."""
    h, w = frame.shape[:2]
    panel_w, panel_h = 228, 174
    x0 = max(10, w - panel_w - 14)
    y0 = max(10, h - panel_h - 14)

    _blend_filled_rect(frame, x0, y0, x0 + panel_w, y0 + panel_h, COLOR_DARK_BG, 0.80)
    cv2.rectangle(frame, (x0, y0), (x0 + panel_w, y0 + panel_h), (85, 88, 98), 1)

    cv2.putText(
        frame, "SEAT PRESSURE MAP", (x0 + 10, y0 + 20),
        cv2.FONT_HERSHEY_SIMPLEX, 0.42, COLOR_WHITE, 1, cv2.LINE_AA
    )

    if reading is None:
        msg = sensor_status[:24] if sensor_status else "Sensor: disabled"
        cv2.putText(
            frame, msg, (x0 + 14, y0 + 90),
            cv2.FONT_HERSHEY_SIMPLEX, 0.42, COLOR_GRAY, 1, cv2.LINE_AA
        )
        return

    cells = [
        ("FL", reading.fl, x0 + 12, y0 + 32, 66, 40),
        ("FR", reading.fr, x0 + 84, y0 + 32, 66, 40),
        ("RL", reading.rl, x0 + 12, y0 + 78, 66, 40),
        ("RR", reading.rr, x0 + 84, y0 + 78, 66, 40),
        ("B_U", reading.back_upper, x0 + 156, y0 + 32, 60, 40),
        ("B_L", reading.back_lower, x0 + 156, y0 + 78, 60, 40),
    ]
    for name, val, cx, cy, cw, ch in cells:
        col = _heat_color_pct(val)
        cv2.rectangle(frame, (cx, cy), (cx + cw, cy + ch), col, -1)
        cv2.rectangle(frame, (cx, cy), (cx + cw, cy + ch), (225, 225, 225), 1)
        cv2.putText(
            frame, f"{name}:{val:.0f}", (cx + 4, cy + 24),
            cv2.FONT_HERSHEY_SIMPLEX, 0.36, COLOR_WHITE, 1, cv2.LINE_AA
        )

    ai_val = features.asymmetry_index if features else 0.0
    bs_val = features.back_to_seat_ratio if features else 0.0
    occ_txt = "OCCUPIED" if (features and features.seat_occupied) else "EMPTY"
    cv2.putText(
        frame, f"AI:{ai_val:.2f} | Back/Seat:{bs_val:.2f} | {occ_txt}",
        (x0 + 10, y0 + 140), cv2.FONT_HERSHEY_SIMPLEX, 0.37, COLOR_WHITE, 1, cv2.LINE_AA
    )
    src_txt = sensor_status if sensor_status else f"Source: {reading.source}"
    cv2.putText(
        frame, src_txt[:30],
        (x0 + 10, y0 + 160), cv2.FONT_HERSHEY_SIMPLEX, 0.35, COLOR_GRAY, 1, cv2.LINE_AA
    )


def render_hud(
    frame: np.ndarray,
    landmarks: Sequence[LandmarkPoint],
    metrics: GeometricMetrics,
    neck_filtered: Optional[float],
    torso_filtered: Optional[float],
    shoulder_filtered: Optional[float],
    decision: ClassificationDecision,
    duration: DurationStatus,
    stats: SessionStats,
    fps: float,
    latency_ms: float,
    min_visibility: float,
    calibrated: bool,
    cal_progress: float,
    reading: Optional[PressureReading],
    pressure_features: Optional[PressureFeatures],
    sensor_status: Optional[str] = None,
) -> np.ndarray:
    """Draws the T-skeleton, silhouette and telemetry panels on the main image."""
    out = frame.copy()
    accent = _status_color(decision, duration.triggered_alert)

    draw_t_skeleton_and_silhouette(
        out, landmarks, metrics, min_visibility=min_visibility, accent_color=accent
    )

    # Top-left info panel
    panel_w, panel_h = 420, 232
    _blend_filled_rect(out, 10, 10, 10 + panel_w, 10 + panel_h, COLOR_DARK_BG, 0.80)
    cv2.rectangle(out, (10, 10), (10 + panel_w, 10 + panel_h), accent, 2)

    neck_str = f"{neck_filtered:+.1f} deg" if neck_filtered is not None else "N/A"
    torso_str = f"{torso_filtered:.1f} deg ({metrics.torso_reference})" if torso_filtered is not None else "N/A"
    sh_str = f"{shoulder_filtered:.1f} deg" if shoulder_filtered is not None else "N/A (side view)"
    cal_str = "ON" if calibrated else ("RUNNING..." if cal_progress > 0 else "OFF (c)")
    vis_col = _visibility_box_color(metrics.visibility_status)
    ratio_str = (
        f"{metrics.shoulder_to_torso_ratio:.2f}"
        if metrics.shoulder_to_torso_ratio is not None
        else "N/A"
    )

    lines = [
        (f"STATE: {decision.label} ({decision.source})", accent, 0.56),
        (f"Reason: {decision.reason_tr[:46]}", COLOR_WHITE, 0.41),
        (f"Camera view: {metrics.camera_view_label}", COLOR_CYAN, 0.45),
        (
            f"Visibility: {metrics.visibility_status} ({metrics.body_visibility_pct:.0f}%) | S/T ratio: {ratio_str}",
            vis_col,
            0.42,
        ),
        (f"Neck angle   : {neck_str}", COLOR_WHITE, 0.44),
        (f"Torso angle  : {torso_str}", COLOR_WHITE, 0.44),
        (f"Shoulder tilt: {sh_str} | Calib: {cal_str}", COLOR_GRAY, 0.40),
        (
            f"FPS: {fps:.1f} | Latency: {latency_ms:.1f} ms | Score: {stats.ergonomic_score_pct:.0f}%",
            COLOR_WHITE,
            0.41,
        ),
    ]

    y_pos = 34
    for text, color, scale in lines:
        cv2.putText(out, text, (20, y_pos), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)
        y_pos += 25

    # Violation duration progress bar
    if duration.active_violation:
        bar_x, bar_y, bar_w, bar_h = 14, panel_h + 20, 410, 16
        cv2.rectangle(out, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (48, 50, 56), -1)
        fill_w = int(bar_w * duration.progress_ratio)
        bar_col = COLOR_RED if duration.triggered_alert else COLOR_YELLOW
        cv2.rectangle(out, (bar_x, bar_y), (bar_x + fill_w, bar_y + bar_h), bar_col, -1)
        cv2.putText(
            out,
            f"Bad posture: {duration.elapsed_sec:.1f}s ({'ALERT!' if duration.triggered_alert else 'monitoring'})",
            (bar_x, bar_y + 32),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            bar_col,
            1,
            cv2.LINE_AA,
        )

    # Calibration progress bar
    if cal_progress > 0.0:
        cal_y = panel_h + 62
        cv2.rectangle(out, (14, cal_y), (424, cal_y + 14), (48, 50, 56), -1)
        cv2.rectangle(out, (14, cal_y), (14 + int(410 * cal_progress), cal_y + 14), COLOR_GREEN, -1)
        cv2.putText(
            out,
            f"Sit upright - calibrating {int(cal_progress * 100)}%",
            (14, cal_y + 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            COLOR_GREEN,
            1,
            cv2.LINE_AA,
        )

    draw_pressure_heatmap(out, reading, pressure_features, sensor_status=sensor_status)

    cv2.putText(
        out,
        "Keys: [q] Quit | [c] Calibrate | [t] Tare | [1-7] Scenario | [w] Weight | [m] Sensor | [v] Camera",
        (12, out.shape[0] - 12),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.37,
        COLOR_GRAY,
        1,
        cv2.LINE_AA,
    )
    return out
