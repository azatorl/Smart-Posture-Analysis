#!/usr/bin/env python3
"""Smart Posture Dashboard v2: ESP32 + 8x FSR406 (mV, USB serial) + MediaPipe Pose + RF fusion.

Hardware (with USB facing down):
  Seat:  S1=GPIO32 (rear-left)   S2=GPIO33 (rear-right)   S3=GPIO34 (front-left)  S4=GPIO35 (front-right)
  Back:  B1=GPIO4 (upper-left)   B2=GPIO13 (upper-right)  B3=GPIO14 (lower-left)  B4=GPIO27 (lower-right, optional)
Expected line (115200 baud, mV):
  {"S1":120,"S2":130,"S3":90,"S4":100,"B1":210,"B2":205,"B3":198,"B4":0}

Kept: Capture low / Capture high / Reset, USB port scan, CSV logging, demo scenarios.
New: perspective chair + soft heat field + center of pressure (CoP), camera (QThread), fusion, alert ring.
"""
import sys
import json
import csv
import math
import time
from collections import deque
from datetime import datetime

try:
    import serial
    from serial.tools import list_ports
except ImportError:
    serial = None
    list_ports = None

from PyQt5.QtCore import Qt, QThread, pyqtSignal, QTimer, QRectF, QPointF
from PyQt5.QtGui import (QColor, QPainter, QPen, QFont, QLinearGradient, QRadialGradient, QBrush,
                         QPainterPath, QPixmap)
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton, QComboBox,
    QFrame, QGridLayout, QFileDialog, QMessageBox, QProgressBar, QDoubleSpinBox, QSizePolicy,
    QGraphicsDropShadowEffect
)

from fusion_engine import FusionEngine, FusionResult, CLASS_ORDER, LABEL_TR
from camera_worker import CameraWorker

SENSORS = ("S1", "S2", "S3", "S4", "B1", "B2", "B3", "B4")
SEAT_SENSORS = ("S1", "S2", "S3", "S4")
BACK_SENSORS = ("B1", "B2", "B3", "B4")
GPIO = {"S1": 32, "S2": 33, "S3": 34, "S4": 35, "B1": 4, "B2": 13, "B3": 14, "B4": 27}
ZONE_DESC = {
    "S1": "Seat Rear-L", "S2": "Seat Rear-R", "S3": "Seat Front-L", "S4": "Seat Front-R",
    "B1": "Back Upper-L", "B2": "Back Upper-R", "B3": "Back Lower-L", "B4": "Back Lower-R",
}
# ESP32 analogReadMilliVolts(): ~150 mV idle, ~2500 mV when sat on
DEFAULT_CAL = {s: {"min": 150.0, "max": 2500.0} for s in SENSORS}

OK_C, WARN_C, BAD_C, MUTE_C = "#15803d", "#b45309", "#dc2626", "#5b6778"
SEV_COLOR = {0: OK_C, 1: WARN_C, 2: BAD_C}
SEV_ICON = {0: "✔", 1: "▲", 2: "✖"}

STYLE = """
QWidget { background:#f3f6fa; color:#1f2937; font-family:'Ubuntu','Segoe UI','DejaVu Sans',sans-serif; font-size:14px; }
QFrame#card { background:#ffffff; border:1px solid #dfe5ec; border-radius:14px; }
QLabel { background:transparent; }
QLabel#muted { color:#5b6778; font-size:13px; }
QLabel#cap { color:#475467; font-size:12px; font-weight:700; letter-spacing:1px; }
QLabel#title { font-size:24px; font-weight:700; color:#0f172a; }
QLabel#chip { background:#eef4ff; border:1px solid #c7d7f2; border-radius:11px; padding:4px 12px; color:#1e3a8a; font-weight:600; }
QPushButton { background:#2563eb; border:0; border-radius:8px; padding:9px 16px; font-weight:600; color:#ffffff; }
QPushButton:hover { background:#1d4ed8; }
QPushButton:disabled { background:#e2e8f0; color:#94a3b8; }
QPushButton#secondary { background:#eef2f7; color:#1f2937; border:1px solid #cfd8e3; }
QPushButton#secondary:hover { background:#e2e8f0; }
QComboBox, QDoubleSpinBox { background:#ffffff; border:1px solid #cfd8e3; border-radius:8px; padding:6px 10px; min-width:110px; color:#1f2937; }
QComboBox QAbstractItemView { background:#ffffff; color:#1f2937; selection-background-color:#dbeafe; selection-color:#0f172a; }
QProgressBar { background:#e8edf3; border:0; border-radius:6px; text-align:center; height:16px; color:#1f2937; font-size:12px; font-weight:600; }
QProgressBar::chunk { background:#5eead4; border-radius:6px; }
"""


# ----------------------------------------------------------------- helpers
def normalized(value, cal):
    lo, hi = float(cal.get("min", 150.0)), float(cal.get("max", 2500.0))
    if hi <= lo:
        return 0.0
    return max(0.0, min(1.0, (float(value) - lo) / (hi - lo)))


def lateral_sums(v, b4_fitted):
    """Left/right totals. If B4 is not fitted, its partner B3 is left out too so symmetry is not skewed."""
    left = v["S1"] + v["S3"] + v["B1"] + (v["B3"] if b4_fitted else 0.0)
    right = v["S2"] + v["S4"] + v["B2"] + (v["B4"] if b4_fitted else 0.0)
    return left, right


def classify(v, b4_fitted=True):
    """Heuristic hint from pressure only (old dashboard logic, aware of a missing B4)."""
    seat = [v[s] for s in SEAT_SENSORS]
    back = [v[s] for s in BACK_SENSORS]
    seat_sum, back_sum = sum(seat), sum(back)
    if seat_sum + back_sum < 0.15:
        return "No occupant / low pressure", "Waiting for a measurable seated load"
    left, right = lateral_sums(v, b4_fitted)
    lateral = (left - right) / max(left + right, 0.05)
    if abs(lateral) > 0.24:
        return ("Leaning left" if lateral > 0 else "Leaning right"), f"Lateral imbalance {abs(lateral) * 100:.0f}%"
    front_seat, rear_seat = v["S3"] + v["S4"], v["S1"] + v["S2"]
    if seat_sum > 0.25 and back_sum < 0.12 and front_seat > rear_seat * 1.25:
        return "Forward lean / hunched", "Front seat loaded, minimal backrest contact"
    if back_sum > 0.45 and back_sum > seat_sum * 0.75:
        return "Reclined / slouched", "High backrest pressure relative to seat"
    seat_mean = seat_sum / 4.0
    if seat_mean > 0.08 and (max(seat) - min(seat)) > max(0.28, seat_mean * 1.15):
        return "Uneven seat loading", "Seat pressure concentrated on one zone"
    return "Balanced sitting", "Seat and backrest loads are well distributed"


STOPS = [(0.0, (56, 163, 235)), (0.30, (20, 184, 166)), (0.55, (234, 179, 8)),
         (0.78, (249, 115, 22)), (1.0, (220, 38, 38))]


def heat(v, alpha=255):
    v = max(0.0, min(1.0, v))
    for (a, ca), (b, cb) in zip(STOPS, STOPS[1:]):
        if v <= b:
            t = (v - a) / (b - a)
            return QColor(*(int(ca[i] + (cb[i] - ca[i]) * t) for i in range(3)), alpha)
    return QColor(*STOPS[-1][1], alpha)


def rounded_poly(pts, r):
    path = QPainterPath()
    n = len(pts)
    lerp = lambda a, b, t: QPointF(a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)
    for i in range(n):
        p0, p1, p2 = pts[i - 1], pts[i], pts[(i + 1) % n]
        a = lerp(p1, p0, min(0.5, r / math.dist(p0, p1)))
        b = lerp(p1, p2, min(0.5, r / math.dist(p1, p2)))
        path.moveTo(a) if i == 0 else path.lineTo(a)
        path.quadTo(QPointF(*p1), b)
    path.closeSubpath()
    return path


# ------------------------------------------------------------------ serial reader
class SerialReader(QThread):
    data_received = pyqtSignal(dict)
    status = pyqtSignal(str)

    def __init__(self, port, baud=115200):
        super().__init__()
        self.port, self.baud = port, baud
        self._stop = False
        self.ser = None

    def run(self):
        if serial is None:
            self.status.emit("pyserial is not installed")
            return
        try:
            self.ser = serial.Serial(self.port, self.baud, timeout=0.25)
            self.ser.reset_input_buffer()
            self.status.emit(f"Connected · {self.port} · {self.baud} baud")
            buffer = b""
            while not self._stop:
                chunk = self.ser.read(self.ser.in_waiting or 1)
                if not chunk:
                    continue
                buffer += chunk
                if len(buffer) > 65536:
                    buffer = buffer.rsplit(b"\n", 1)[-1]
                while b"\n" in buffer:
                    line, buffer = buffer.split(b"\n", 1)
                    raw_str = line.decode("utf-8", errors="ignore").strip()
                    if not raw_str:
                        continue
                    try:
                        packet = json.loads(raw_str)
                        if not isinstance(packet, dict):
                            raise ValueError("JSON root must be an object")
                        vals = {}
                        for s in SENSORS:
                            if s == "B4" and "B4" not in packet:
                                vals["B4"] = 0.0
                                continue
                            x = packet.get(s)
                            if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x):
                                raise ValueError(f"missing or invalid numeric sensor {s}")
                            vals[s] = float(x)
                        self.data_received.emit(vals)
                    except (json.JSONDecodeError, ValueError) as e:
                        self.status.emit(f"Ignored invalid line: {e}")
        except Exception as e:
            if not self._stop:
                self.status.emit(f"Serial error: {e}")
        finally:
            if self.ser:
                try:
                    self.ser.close()
                except Exception:
                    pass
            self.status.emit("Disconnected")

    def stop(self):
        self._stop = True
        if self.ser:
            try:
                self.ser.cancel_read()
            except Exception:
                pass
        self.wait(1500)


# ---------------------------------------------------------------- chair widget
from chair_3d import Chair3D, HINT


class ChairWidget(QWidget):
    """White ergonomic office chair seen from the front: headrest, mesh backrest, cushion, armrests, gas lift, star base.
    Heat: radial gradient per sensor (clipped to the back/seat shape). Without data, sensors show a dashed ring and '—'."""
    LW, LH = 360.0, 580.0
    POS = {"B1": (148, 100), "B2": (252, 100), "B3": (148, 190), "B4": (252, 190),
           "S1": (138, 346), "S2": (262, 346), "S3": (116, 404), "S4": (284, 404)}
    BACK = [(96, 34), (304, 34), (314, 262), (86, 262)]
    MESH = [(110, 48), (290, 48), (298, 250), (102, 250)]
    SEAT = [(90, 314), (310, 314), (354, 438), (46, 438)]

    def __init__(self):
        super().__init__()
        self.setMinimumSize(340, 520)
        self.values = {s: 0.0 for s in SENSORS}
        self.raw_mv = {s: 0.0 for s in SENSORS}
        self.b4 = False
        self.live = False
        self.trail = deque(maxlen=26)

    def set_live(self, live):
        self.live = live
        if not live:
            self.trail.clear()
        self.update()

    def set_values(self, norm, raw, b4_fitted):
        self.values, self.raw_mv, self.b4 = dict(norm), dict(raw), b4_fitted
        tot = sum(norm[s] for s in SEAT_SENSORS)
        if tot > 0.15:
            x = ((norm["S2"] + norm["S4"]) - (norm["S1"] + norm["S3"])) / tot
            y = ((norm["S3"] + norm["S4"]) - (norm["S1"] + norm["S2"])) / tot
            self.trail.append((200 + x * 80, 375 + y * 30))
        else:
            self.trail.clear()
        self.update()

    @staticmethod
    def _vgrad(y0, y1, c0, c1):
        g = QLinearGradient(0, y0, 0, y1); g.setColorAt(0, QColor(c0)); g.setColorAt(1, QColor(c1)); return g

    @staticmethod
    def _hgrad(x0, x1, stops):
        g = QLinearGradient(x0, 0, x1, 0)
        for t, c in stops:
            g.setColorAt(t, QColor(c))
        return g

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setRenderHint(QPainter.TextAntialiasing)
        stage = self._vgrad(0, self.height(), "#ffffff", "#e8eef5")
        p.setPen(Qt.NoPen); p.setBrush(stage); p.drawRoundedRect(QRectF(0, 0, self.width(), self.height()), 12, 12)
        s = min(self.width() / self.LW, self.height() / self.LH)
        p.translate((self.width() - self.LW * s) / 2, (self.height() - self.LH * s) / 2)
        p.scale(s, s)
        p.translate(-20, 0)

        # floor shadow
        g = QRadialGradient(200, 530, 175)
        g.setColorAt(0, QColor(30, 41, 59, 80)); g.setColorAt(1, QColor(30, 41, 59, 0))
        p.setPen(Qt.NoPen); p.setBrush(g); p.drawEllipse(QPointF(200, 530), 178, 20)

        # star base (back to front), wheels
        for x, y in ((70, 512), (330, 512), (112, 536), (288, 536), (200, 546)):
            p.setPen(QPen(QColor("#9aa6b5"), 13, Qt.SolidLine, Qt.RoundCap)); p.drawLine(QPointF(200, 490), QPointF(x, y - 8))
            p.setPen(QPen(QColor("#e3e8ef"), 6, Qt.SolidLine, Qt.RoundCap)); p.drawLine(QPointF(200, 488), QPointF(x, y - 10))
            p.setPen(Qt.NoPen); p.setBrush(QColor("#475467")); p.drawEllipse(QPointF(x, y), 10, 10)
            p.setBrush(QColor("#cbd5e1")); p.drawEllipse(QPointF(x - 2.5, y - 2.5), 3.5, 3.5)
        p.setBrush(self._hgrad(190, 210, [(0, "#8e9aab"), (0.45, "#eef1f5"), (1, "#8e9aab")]))
        p.drawRoundedRect(QRectF(190, 440, 20, 52), 5, 5)
        p.setBrush(self._hgrad(180, 220, [(0, "#a3aebd"), (0.5, "#e9edf2"), (1, "#a3aebd")]))
        p.drawEllipse(QPointF(200, 492), 20, 9)
        p.setBrush(QColor("#b4bdc9")); p.drawRoundedRect(QRectF(164, 430, 72, 20), 6, 6)

        # armrests (pad + curved support)
        for side in (-1, 1):
            px = 22 if side < 0 else 352
            cx = px + 13
            post = QPainterPath(); post.moveTo(cx, 404)
            post.cubicTo(cx, 432, 200 + side * 140 - side * 40, 442, 200 + side * 118, 440)
            p.setBrush(Qt.NoBrush)
            p.setPen(QPen(QColor("#b9c3d0"), 10, Qt.SolidLine, Qt.RoundCap)); p.drawPath(post)
            p.setPen(QPen(QColor("#f1f4f8"), 5, Qt.SolidLine, Qt.RoundCap)); p.drawPath(post)
            p.setBrush(self._vgrad(316, 406, "#ffffff", "#dfe5ec")); p.setPen(QPen(QColor("#b9c3d0"), 1.5))
            p.drawRoundedRect(QRectF(px, 316, 26, 90), 10, 10)
            p.setPen(Qt.NoPen); p.setBrush(QColor(255, 255, 255, 200)); p.drawRoundedRect(QRectF(px + 4, 322, 5, 70), 2.5, 2.5)

        # back-to-seat spine bracket
        p.setPen(QPen(QColor("#aab4c1"), 1)); p.setBrush(self._hgrad(184, 216, [(0, "#aab4c1"), (0.5, "#f1f4f8"), (1, "#aab4c1")]))
        p.drawRoundedRect(QRectF(184, 256, 32, 70), 8, 8)

        back_path, mesh_path, seat_path = rounded_poly(self.BACK, 46), rounded_poly(self.MESH, 38), rounded_poly(self.SEAT, 30)

        # seat cushion: thickness + top surface
        p.setPen(Qt.NoPen)
        p.save(); p.translate(0, 14); p.setBrush(QColor("#c3ccd8")); p.drawPath(seat_path); p.restore()
        p.save(); p.translate(0, 7); p.setBrush(QColor("#dbe1ea")); p.drawPath(seat_path); p.restore()
        p.setBrush(self._vgrad(314, 438, "#ffffff", "#eef2f6")); p.setPen(QPen(QColor("#c4cdd9"), 1.5)); p.drawPath(seat_path)
        p.setBrush(Qt.NoBrush); p.setPen(QPen(QColor("#d9e0e9"), 1, Qt.DashLine)); p.drawPath(rounded_poly([(102, 324), (298, 324), (338, 428), (62, 428)], 22))

        # backrest: headrest, frame, mesh
        p.setPen(QPen(QColor("#c4cdd9"), 1.5)); p.setBrush(self._vgrad(4, 34, "#ffffff", "#e9edf3"))
        p.drawRoundedRect(QRectF(146, 4, 108, 34), 15, 15)
        p.setPen(Qt.NoPen)
        p.save(); p.translate(0, 9); p.setBrush(QColor("#c3ccd8")); p.drawPath(back_path); p.restore()
        p.setBrush(self._hgrad(86, 314, [(0, "#e6ebf1"), (0.5, "#ffffff"), (1, "#e6ebf1")])); p.setPen(QPen(QColor("#c4cdd9"), 1.5)); p.drawPath(back_path)
        p.setBrush(QColor("#e7ecf2")); p.setPen(QPen(QColor("#d0d8e2"), 1.5)); p.drawPath(mesh_path)

        # mesh texture + lumbar support + heat fields
        for path, names, is_back in ((mesh_path, BACK_SENSORS, True), (seat_path, SEAT_SENSORS, False)):
            p.save(); p.setClipPath(path)
            if is_back:
                p.setPen(QPen(QColor(148, 163, 184, 70), 0.8))
                for k in range(-220, 320, 10):
                    p.drawLine(QPointF(100 + k, 46), QPointF(100 + k + 210, 256)); p.drawLine(QPointF(300 + k, 46), QPointF(300 + k - 210, 256))
                lum = QPainterPath(); lum.moveTo(96, 208); lum.quadTo(200, 238, 304, 208)
                p.setBrush(Qt.NoBrush)
                p.setPen(QPen(QColor("#cdd5e0"), 13, Qt.SolidLine, Qt.RoundCap)); p.drawPath(lum)
                p.setPen(QPen(QColor("#fbfcfd"), 6, Qt.SolidLine, Qt.RoundCap)); p.drawPath(lum)
            if self.live:
                for sname in names:
                    v = self.values.get(sname, 0.0)
                    if (sname == "B4" and not self.b4) or v < 0.02:
                        continue
                    x, y = self.POS[sname]
                    r = 74 if is_back else 66
                    gr = QRadialGradient(x, y, r)
                    gr.setColorAt(0.0, heat(v, int(120 + 110 * v)))
                    gr.setColorAt(0.6, heat(v, int(60 + 90 * v)))
                    gr.setColorAt(1.0, heat(v, 0))
                    p.setPen(Qt.NoPen); p.setBrush(gr); p.drawEllipse(QPointF(x, y), r, r)
            p.restore()
        p.setBrush(Qt.NoBrush); p.setPen(QPen(QColor(255, 255, 255, 160), 1.2)); p.drawPath(seat_path)

        # center of pressure (CoP)
        pts = list(self.trail)
        for i, (x, y) in enumerate(pts[:-1]):
            p.setPen(Qt.NoPen); p.setBrush(QColor(29, 78, 216, int(20 + 110 * i / max(1, len(pts))))); p.drawEllipse(QPointF(x, y), 3, 3)
        if pts:
            x, y = pts[-1]
            p.setPen(QPen(QColor("#1d4ed8"), 2)); p.setBrush(QColor(255, 255, 255, 120)); p.drawEllipse(QPointF(x, y), 11, 11)
            p.drawLine(QPointF(x - 17, y), QPointF(x + 17, y)); p.drawLine(QPointF(x, y - 17), QPointF(x, y + 17))

        # sensor badges
        for sname, (x, y) in self.POS.items():
            v, mv = self.values.get(sname, 0.0), self.raw_mv.get(sname, 0.0)
            absent = sname == "B4" and not self.b4
            p.setPen(Qt.NoPen); p.setBrush(QColor(15, 23, 42, 35)); p.drawEllipse(QPointF(x, y + 2.5), 22, 22)
            p.setBrush(QColor(255, 255, 255, 240))
            if absent or not self.live:
                p.setPen(QPen(QColor("#94a3b8"), 1.8, Qt.DashLine))
            else:
                p.setPen(QPen(heat(v) if v >= 0.02 else QColor("#b6c2d1"), 3))
            p.drawEllipse(QPointF(x, y), 21, 21)
            f = QFont(self.font()); f.setPointSizeF(9); f.setBold(True); p.setFont(f)
            p.setPen(QColor("#1f2937") if (self.live and not absent) else QColor("#64748b"))
            p.drawText(QRectF(x - 21, y - 17, 42, 17), Qt.AlignCenter, sname)
            f.setBold(False); f.setPointSizeF(8.5); p.setFont(f)
            p.drawText(QRectF(x - 21, y, 42, 16), Qt.AlignCenter, "n/a" if absent else (f"{v * 100:.0f}%" if self.live else "—"))
            f.setPointSizeF(7.5); p.setFont(f); p.setPen(QColor("#475467"))
            lab = "not fitted" if absent else (f"{mv:.0f} mV" if self.live else "— mV")
            if x < 200:
                p.drawText(QRectF(x - 80, y - 7, 54, 14), Qt.AlignRight | Qt.AlignVCenter, lab)
            else:
                p.drawText(QRectF(x + 26, y - 7, 54, 14), Qt.AlignLeft | Qt.AlignVCenter, lab)

        # section labels
        f = QFont(self.font()); f.setPointSizeF(8); f.setBold(True); p.setFont(f); p.setPen(QColor("#475467"))
        p.drawText(QRectF(22, 46, 70, 30), Qt.AlignLeft | Qt.AlignTop, "BACKREST\nB1–B4")
        p.drawText(QRectF(22, 276, 70, 30), Qt.AlignLeft | Qt.AlignTop, "SEAT\nS1–S4")

        # status band: no data / all zero
        note = None
        if not self.live:
            note = "NO SENSOR DATA"
        elif sum(self.values.values()) < 0.02:
            note = "ALL SENSORS 0% · EMPTY"
        if note:
            f = QFont(self.font()); f.setPointSizeF(8.5); f.setBold(True); p.setFont(f)
            wd = p.fontMetrics().horizontalAdvance(note) + 28
            r = QRectF(200 - wd / 2, 270, wd, 28)
            p.setPen(QPen(QColor("#b6c2d1"), 1.2)); p.setBrush(QColor(255, 255, 255, 245)); p.drawRoundedRect(r, 14, 14)
            p.setPen(QColor("#334155")); p.drawText(r, Qt.AlignCenter, note)

        # color scale
        lg = QLinearGradient(110, 0, 290, 0)
        for stop, col in STOPS:
            lg.setColorAt(stop, QColor(*col))
        p.setPen(Qt.NoPen); p.setBrush(lg); p.drawRoundedRect(QRectF(110, 562, 180, 8), 4, 4)
        f = QFont(self.font()); f.setPointSizeF(7.5); p.setFont(f); p.setPen(QColor("#475467"))
        p.drawText(QRectF(40, 558, 66, 16), Qt.AlignRight | Qt.AlignVCenter, "Low 0%")
        p.drawText(QRectF(294, 558, 80, 16), Qt.AlignLeft | Qt.AlignVCenter, "High 100%")
        p.drawText(QRectF(150, 570, 100, 12), Qt.AlignCenter, "Moderate")
        p.end()


class RingGauge(QWidget):
    """Bad-posture countdown ring."""
    def __init__(self):
        super().__init__()
        self.setFixedSize(118, 118)
        self.prog, self.t1, self.t2, self.col = 0.0, "0.0 s", "of 10 s", OK_C

    def set(self, prog, t1, t2, col):
        self.prog, self.t1, self.t2, self.col = prog, t1, t2, col
        self.update()

    def paintEvent(self, _):
        p = QPainter(self); p.setRenderHint(QPainter.Antialiasing)
        r = QRectF(9, 9, self.width() - 18, self.height() - 18)
        p.setPen(QPen(QColor("#e3e9f1"), 9, Qt.SolidLine, Qt.RoundCap)); p.drawArc(r, 0, 360 * 16)
        if self.prog > 0:
            p.setPen(QPen(QColor(self.col), 9, Qt.SolidLine, Qt.RoundCap))
            p.drawArc(r, 90 * 16, -int(360 * 16 * min(1.0, self.prog)))
        f = QFont(self.font()); f.setPointSizeF(15); f.setBold(True); p.setFont(f); p.setPen(QColor("#0f172a"))
        p.drawText(QRectF(0, 34, self.width(), 28), Qt.AlignCenter, self.t1)
        f.setPointSizeF(8.5); f.setBold(False); p.setFont(f); p.setPen(QColor("#5b6778"))
        p.drawText(QRectF(0, 62, self.width(), 18), Qt.AlignCenter, self.t2)
        p.end()


class ClassBars(QWidget):
    """Probability bars for the 5 posture classes."""
    def __init__(self):
        super().__init__()
        self.setFixedHeight(5 * 38 + 4)
        self.probs, self.active, self.col = {k: 0.0 for k in CLASS_ORDER}, "EMPTY", MUTE_C

    def set(self, probs, active, col):
        self.probs, self.active, self.col = probs, active, col
        self.update()

    def paintEvent(self, _):
        p = QPainter(self); p.setRenderHint(QPainter.Antialiasing)
        for i, k in enumerate(CLASS_ORDER):
            y = i * 38
            on = k == self.active
            f = QFont(self.font()); f.setPointSizeF(10); f.setBold(on); p.setFont(f)
            p.setPen(QColor("#0f172a") if on else QColor("#475467"))
            p.drawText(QRectF(0, y, self.width() - 46, 18), Qt.AlignLeft | Qt.AlignVCenter, ("▸ " if on else "") + LABEL_TR[k])
            p.drawText(QRectF(self.width() - 44, y, 44, 18), Qt.AlignRight | Qt.AlignVCenter, f"{self.probs[k] * 100:.0f}%")
            p.setPen(Qt.NoPen); p.setBrush(QColor("#e8edf3")); p.drawRoundedRect(QRectF(0, y + 22, self.width(), 9), 4.5, 4.5)
            p.setBrush(QColor(self.col) if on else QColor("#b6c2d1"))
            p.drawRoundedRect(QRectF(0, y + 22, max(0.0, self.width() * self.probs[k]), 9), 4.5, 4.5)
        p.end()


class LevelBar(QWidget):
    """Pressure bar for the sensor table: fill color matches the heat scale, percentage text beside it."""
    def __init__(self):
        super().__init__()
        self.setFixedHeight(20)
        self.setMinimumWidth(110)
        self.v = None

    def setValue(self, pct):
        self.v = pct; self.update()

    def setNoData(self):
        self.v = None; self.update()

    def paintEvent(self, _):
        p = QPainter(self); p.setRenderHint(QPainter.Antialiasing)
        bw = self.width() - 46
        p.setPen(Qt.NoPen); p.setBrush(QColor("#e8edf3")); p.drawRoundedRect(QRectF(0, 4, bw, 12), 6, 6)
        if self.v:
            p.setBrush(heat(self.v / 100.0)); p.drawRoundedRect(QRectF(0, 4, max(8.0, bw * self.v / 100.0), 12), 6, 6)
        f = QFont(self.font()); f.setPointSizeF(10); f.setBold(True); p.setFont(f)
        p.setPen(QColor("#1f2937") if self.v is not None else QColor("#64748b"))
        p.drawText(QRectF(bw + 6, 0, 40, 20), Qt.AlignRight | Qt.AlignVCenter, "—" if self.v is None else f"{self.v}%")
        p.end()


# ------------------------------------------------------------------- ana pencere
class Dashboard(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("ENG401 — Smart Posture & Multimodal Ergonomics Station")
        self.resize(1480, 900)
        self.setMinimumSize(1120, 740)

        self.cal = {s: dict(DEFAULT_CAL[s]) for s in SENSORS}
        self.values = {s: 0.0 for s in SENSORS}
        self.raw = {s: 0.0 for s in SENSORS}
        self.reader = None
        self.cam = None
        self.csv_file = self.csv_writer = None
        self.demo_kind, self.demo_t = "Off", 0.0
        self.pressure_t = 0.0
        self.last_geom, self.geom_t = None, 0.0
        self.res = FusionResult()
        self.engine = FusionEngine(10.0)
        self._blink, self._n = False, 0
        self._live = None

        self._build()
        self._refresh_ports()
        if self.engine.model_error:
            self.vision_status.setText("Vision: " + self.engine.model_error)

        self.timer = QTimer(self)
        self.timer.timeout.connect(self._tick)
        self.timer.start(100)

    # ---------------------------------------------------------------- UI
    def card(self):
        f = QFrame(); f.setObjectName("card")
        sh = QGraphicsDropShadowEffect(f); sh.setBlurRadius(22); sh.setOffset(0, 3); sh.setColor(QColor(15, 23, 42, 40))
        f.setGraphicsEffect(sh)
        return f

    def vbox(self, card, spacing=8):
        v = QVBoxLayout(card); v.setContentsMargins(16, 14, 16, 14); v.setSpacing(spacing); return v

    def cap(self, text):
        l = QLabel(text); l.setObjectName("cap"); return l

    def _build(self):
        root = QWidget(); self.setCentralWidget(root)
        outer = QVBoxLayout(root); outer.setContentsMargins(22, 16, 22, 16); outer.setSpacing(14)

        header = QHBoxLayout()
        titles = QVBoxLayout(); titles.setSpacing(2)
        t = QLabel("Smart Posture Dashboard"); t.setObjectName("title")
        sub = QLabel("8-channel FSR406 pressure (S1–S4 Seat · B1–B4 Backrest) + MediaPipe Pose + Random Forest fusion")
        sub.setObjectName("muted")
        titles.addWidget(t); titles.addWidget(sub); header.addLayout(titles); header.addStretch()
        self.mode_chip = QLabel("MODE: idle"); self.mode_chip.setObjectName("chip")
        self.status = QLabel("Disconnected"); self.status.setObjectName("chip")
        header.addWidget(self.mode_chip); header.addSpacing(6); header.addWidget(self.status)
        outer.addLayout(header)

        # control bar
        controls = self.card(); c = QHBoxLayout(controls); c.setContentsMargins(16, 10, 16, 10); c.setSpacing(10)
        c.addWidget(QLabel("Serial port")); self.port = QComboBox(); c.addWidget(self.port)
        refresh = QPushButton("Refresh"); refresh.setObjectName("secondary"); refresh.clicked.connect(self._refresh_ports); c.addWidget(refresh)
        self.connect_btn = QPushButton("Connect"); self.connect_btn.clicked.connect(self._toggle_connection)
        c.addWidget(self.connect_btn)
        c.addSpacing(16); c.addWidget(QLabel("Demo")); self.demo = QComboBox()
        self.demo.addItems(["Off", "Balanced", "Lean left", "Lean right", "Forward lean", "Reclined", "Uneven seat"])
        self.demo.currentTextChanged.connect(self._set_demo); c.addWidget(self.demo)
        c.addSpacing(16); c.addWidget(QLabel("Alert after"))
        self.th_spin = QDoubleSpinBox(); self.th_spin.setRange(2, 120); self.th_spin.setValue(10); self.th_spin.setSuffix(" s")
        self.th_spin.setMinimumWidth(90); self.th_spin.valueChanged.connect(self.engine.set_threshold); c.addWidget(self.th_spin)
        c.addStretch()
        self.record_btn = QPushButton("Start CSV log"); self.record_btn.setStyleSheet("background:#0d9488;")
        self.record_btn.clicked.connect(self._toggle_record); c.addWidget(self.record_btn)
        outer.addWidget(controls)

        row = QHBoxLayout(); row.setSpacing(14)

        # left: fusion result
        mid = self.card(); mv = self.vbox(mid, 10)
        mv.addWidget(self.cap("FUSION POSTURE  ·  PRESSURE + CAMERA"))
        self.posture = QLabel("Waiting for data"); self.posture.setWordWrap(True)
        self.posture.setStyleSheet(f"font-size:22px; font-weight:700; color:{MUTE_C};")
        mv.addWidget(self.posture)
        self.explanation = QLabel("Connect the ESP32, choose a demo scenario or start the camera.")
        self.explanation.setObjectName("muted"); self.explanation.setWordWrap(True); mv.addWidget(self.explanation)
        mv.addSpacing(4)
        self.bars = ClassBars(); mv.addWidget(self.bars)
        rr = QHBoxLayout(); rr.setSpacing(14); self.ring = RingGauge(); rr.addWidget(self.ring)
        ang = QGridLayout(); ang.setVerticalSpacing(6)
        self.ang_lbl = {}
        for i, (k, name) in enumerate((("neck", "Neck"), ("torso", "Torso"), ("shoulder", "Shoulder tilt"), ("score", "Session score"))):
            a = QLabel(name); a.setObjectName("muted"); v = QLabel("—"); v.setStyleSheet("font-weight:700; font-size:15px;")
            ang.addWidget(a, i, 0); ang.addWidget(v, i, 1); self.ang_lbl[k] = v
        rr.addLayout(ang, 1); mv.addLayout(rr)
        self.alert_banner = QLabel(""); self.alert_banner.setAlignment(Qt.AlignCenter); self.alert_banner.setWordWrap(True)
        mv.addWidget(self.alert_banner)
        mv.addStretch()
        row.addWidget(mid, 3)

        # center: chair (main visual)
        center = self.card(); cv_ = self.vbox(center, 8)
        top = QHBoxLayout(); top.addWidget(self.cap("CHAIR PRESSURE MAP")); top.addStretch()
        self.live_chip = QLabel(""); top.addWidget(self.live_chip); cv_.addLayout(top)
        self.heat = Chair3D(); cv_.addWidget(self.heat, 1)
        self.chair_info = QLabel(HINT)
        self.chair_info.setStyleSheet("color: #48484a; font-size: 11px;")
        self.chair_info.setWordWrap(True)
        self.heat.part_selected.connect(lambda t: self.chair_info.setText(t or HINT))
        cv_.addWidget(self.chair_info)
        self.totals = QLabel(""); self.totals.setObjectName("muted"); self.totals.setAlignment(Qt.AlignCenter); cv_.addWidget(self.totals)
        row.addWidget(center, 3)

        # right: camera
        right = self.card(); rv = self.vbox(right, 8)
        rv.addWidget(self.cap("VISION & POSE MODEL"))
        cr = QHBoxLayout(); cr.setSpacing(8)
        self.cam_sel = QComboBox(); self.cam_sel.addItems(["Camera 0", "Camera 1", "Camera 2"]); cr.addWidget(self.cam_sel)
        self.cam_mode = QComboBox(); self.cam_mode.addItems(["auto", "front", "diagonal_45", "side_90"])
        self.cam_mode.currentTextChanged.connect(self._cam_mode_changed); cr.addWidget(self.cam_mode)
        self.cam_btn = QPushButton("Start Camera"); self.cam_btn.clicked.connect(self._toggle_camera); cr.addWidget(self.cam_btn)
        rv.addLayout(cr)
        self.vision_label = QLabel(); self.vision_label.setAlignment(Qt.AlignCenter)
        self.vision_label.setMinimumSize(360, 300)
        self.vision_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        self._vision_idle(); rv.addWidget(self.vision_label, 1)
        self.vision_status = QLabel("Vision: camera off — pressure-only mode"); self.vision_status.setObjectName("muted")
        self.vision_status.setWordWrap(True); rv.addWidget(self.vision_status)
        pr = QHBoxLayout(); pr.setSpacing(10)
        self.pose_cal_btn = QPushButton("Calibrate pose (3 s)"); self.pose_cal_btn.setObjectName("secondary")
        self.pose_cal_btn.clicked.connect(self._pose_calibrate); pr.addWidget(self.pose_cal_btn)
        self.pose_cal_lbl = QLabel("Sit upright, then calibrate"); self.pose_cal_lbl.setObjectName("muted"); pr.addWidget(self.pose_cal_lbl, 1)
        rv.addLayout(pr)
        row.addWidget(right, 4)
        outer.addLayout(row, 1)

        # bottom: sensor table + calibration
        bottom = QHBoxLayout(); bottom.setSpacing(14)
        panel = self.card(); grid = QGridLayout(panel); grid.setContentsMargins(16, 12, 16, 12)
        grid.setHorizontalSpacing(14); grid.setVerticalSpacing(5)
        for off in (0, 6):
            for j, h in enumerate(("SENSOR", "ZONE", "GPIO", "RAW (mV)", "PRESSURE")):
                grid.addWidget(self.cap(h), 0, off + j)
            grid.setColumnStretch(off + 4, 1)
        grid.setColumnMinimumWidth(4, 130); grid.setColumnMinimumWidth(10, 130); grid.setColumnMinimumWidth(5, 30)
        self.sensor_rows = {}
        for idx, s in enumerate(SENSORS):
            r, off = (idx % 4) + 1, (0 if idx < 4 else 6)
            name = QLabel(s); name.setStyleSheet("font-weight:700; font-size:14px;")
            zone = QLabel(ZONE_DESC[s]); zone.setObjectName("muted")
            gpio = QLabel(str(GPIO[s])); gpio.setObjectName("muted")
            raw = QLabel("— mV"); raw.setStyleSheet("font-weight:600;")
            bar = LevelBar()
            for j, w in enumerate((name, zone, gpio, raw, bar)):
                grid.addWidget(w, r, off + j)
            self.sensor_rows[s] = (raw, bar)
        bottom.addWidget(panel, 3)

        calc = self.card(); cv = self.vbox(calc, 8)
        cv.addWidget(self.cap("NORMALIZATION CALIBRATION (mV)"))
        calrow = QHBoxLayout(); calrow.setSpacing(8)
        self.cal_btn = QPushButton("Capture low"); self.cal_btn.clicked.connect(lambda: self._capture_cal("min")); calrow.addWidget(self.cal_btn)
        self.cal_hi = QPushButton("Capture high"); self.cal_hi.clicked.connect(lambda: self._capture_cal("max")); calrow.addWidget(self.cal_hi)
        self.cal_reset = QPushButton("Reset"); self.cal_reset.setObjectName("secondary")
        self.cal_reset.clicked.connect(self._reset_cal); calrow.addWidget(self.cal_reset)
        cv.addLayout(calrow)
        self.cal_status = QLabel("1) Empty chair → Capture low.  2) Sit normally → Capture high.  Default 150–2500 mV.")
        self.cal_status.setObjectName("muted"); self.cal_status.setWordWrap(True); cv.addWidget(self.cal_status)
        cv.addWidget(self.cap("LATERAL BALANCE (LEFT vs RIGHT)"))
        self.balance = QProgressBar(); self.balance.setRange(0, 100); self.balance.setValue(50); cv.addWidget(self.balance)
        self.balance_text = QLabel("Left 50%  ·  Right 50%"); self.balance_text.setObjectName("muted"); cv.addWidget(self.balance_text)
        bottom.addWidget(calc, 2)
        outer.addLayout(bottom)

        self._set_live(False)

    def _vision_idle(self):
        self.vision_label.clear()
        self.vision_label.setText("Camera off\n\nPressure-only fusion is active.\nPress “Start Camera” to add MediaPipe Pose.")
        self.vision_label.setStyleSheet("background:#f1f5f9; color:#475467; border:2px dashed #b6c2d1; border-radius:12px; font-size:14px;")

    def _set_live(self, live):
        """Shows clearly on the chair, badges and table whether pressure data is present."""
        if live == self._live:
            return
        self._live = live
        self.heat.set_live(live)
        if live:
            self.live_chip.setText("●  LIVE")
            self.live_chip.setStyleSheet("background:#dcfce7; color:#166534; border:1px solid #86efac; border-radius:11px; padding:3px 12px; font-weight:700;")
        else:
            self.live_chip.setText("○  NO DATA")
            self.live_chip.setStyleSheet("background:#f1f5f9; color:#475467; border:1px solid #cbd5e1; border-radius:11px; padding:3px 12px; font-weight:700;")
            for raw_lbl, bar in self.sensor_rows.values():
                raw_lbl.setText("— mV"); bar.setNoData()
            self.totals.setText("No sensor data · connect ESP32 or choose a Demo scenario")
            self.balance_text.setText("No data")

    # ---------------------------------------------------------------- serial / demo
    def _refresh_ports(self):
        current = self.port.currentText()
        self.port.clear()
        if list_ports:
            for p in list_ports.comports():
                if "USB" in p.device or "ACM" in p.device or "COM" in p.device:
                    self.port.addItem(p.device)
        if current and current != "No USB serial ports found" and self.port.findText(current) < 0:
            self.port.addItem(current)
        if not self.port.count():
            self.port.addItem("No USB serial ports found")

    def _toggle_connection(self):
        if self.reader:
            self.reader.stop(); self.reader = None
            self.connect_btn.setText("Connect"); self.connect_btn.setStyleSheet("background:#2563eb;")
            return
        p = self.port.currentText()
        if not p or p == "No USB serial ports found":
            self.status.setText("Choose an available USB serial port"); return
        if self.demo.currentText() != "Off":
            self.demo.setCurrentText("Off")
        self.reader = SerialReader(p, 115200)
        self.reader.data_received.connect(self._receive)
        self.reader.status.connect(self.status.setText)
        self.reader.finished.connect(self._reader_finished)
        self.connect_btn.setText("Disconnect"); self.connect_btn.setStyleSheet("background:#dc2626;")
        self.reader.start()

    def _reader_finished(self):
        self.reader = None
        self.connect_btn.setText("Connect"); self.connect_btn.setStyleSheet("background:#2563eb;")

    def _set_demo(self, name):
        self.demo_kind = name

    def _demo_packet(self):
        self.demo_t += 0.10
        wave = 0.03 * math.sin(self.demo_t * 2.0)
        base = {"S1": 0.45 + wave, "S2": 0.45 - wave, "S3": 0.40 + wave, "S4": 0.40 - wave,
                "B1": 0.32 + wave, "B2": 0.32 - wave, "B3": 0.35 + wave, "B4": 0.0}
        k = self.demo_kind
        if k == "Lean left":
            for s in ("S1", "S3", "B1", "B3"): base[s] = 0.80 + wave
            for s in ("S2", "S4", "B2"): base[s] = 0.12 - wave
        elif k == "Lean right":
            for s in ("S1", "S3", "B1", "B3"): base[s] = 0.12 - wave
            for s in ("S2", "S4", "B2"): base[s] = 0.80 + wave
        elif k == "Forward lean":
            base.update({"S1": 0.25, "S2": 0.25, "S3": 0.82 + wave, "S4": 0.82 + wave, "B1": 0.03, "B2": 0.03, "B3": 0.03})
        elif k == "Reclined":
            base.update({"S1": 0.55, "S2": 0.55, "S3": 0.22, "S4": 0.22, "B1": 0.82 + wave, "B2": 0.82 + wave, "B3": 0.78})
        elif k == "Uneven seat":
            base.update({"S1": 0.88 + wave, "S2": 0.15, "S3": 0.25, "S4": 0.30})
        vals = {s: max(0.0, min(1.0, base[s])) for s in SENSORS}
        raw = {s: round(self.cal[s]["min"] + vals[s] * (self.cal[s]["max"] - self.cal[s]["min"])) for s in SENSORS}
        raw["B4"] = 0.0                                      # B4 is not fitted in the demo (same as the firmware)
        return vals, raw

    # ---------------------------------------------------------------- camera
    def _toggle_camera(self):
        if self.cam:
            self._stop_camera(); return
        self.cam = CameraWorker(self.cam_sel.currentIndex(), self.cam_mode.currentText())
        self.cam.frame_ready.connect(self._on_frame)
        self.cam.metrics_ready.connect(self._on_metrics)
        self.cam.status.connect(self.vision_status.setText)
        self.cam.finished.connect(self._cam_finished)
        self.cam_btn.setText("Stop Camera"); self.cam_btn.setStyleSheet("background:#dc2626;")
        self.vision_status.setText("Vision: starting camera…")
        self.cam.start()

    def _stop_camera(self):
        if self.cam:
            w, self.cam = self.cam, None
            w.stop()
        self._cam_finished()

    def _cam_finished(self):
        if self.cam and self.cam.isRunning():
            return
        self.cam = None
        self.last_geom = None
        self.cam_btn.setText("Start Camera"); self.cam_btn.setStyleSheet("")
        self._vision_idle()

    def _cam_mode_changed(self, m):
        if self.cam:
            self.cam.camera_mode = m

    def _on_metrics(self, geom):
        self.last_geom, self.geom_t = geom, time.monotonic()

    def _on_frame(self, img):
        pm = QPixmap.fromImage(img)
        r, w, h = self.res, pm.width(), pm.height()
        p = QPainter(pm); p.setRenderHint(QPainter.Antialiasing)
        col = QColor(SEV_COLOR.get(r.severity, MUTE_C) if r.key != "EMPTY" else "#64748b")
        f = QFont(self.font()); f.setPixelSize(max(13, h // 24)); f.setBold(True); p.setFont(f)
        txt = f"{r.label_tr}  {r.confidence * 100:.0f}%"
        tw = p.fontMetrics().horizontalAdvance(txt) + 24
        p.setPen(Qt.NoPen); p.setBrush(QColor(col.red(), col.green(), col.blue(), 215))
        p.drawRoundedRect(QRectF(10, 10, tw, f.pixelSize() + 16), 9, 9)
        p.setPen(QColor("#ffffff")); p.drawText(QRectF(10, 10, tw, f.pixelSize() + 16), Qt.AlignCenter, txt)
        f.setPixelSize(max(11, h // 32)); f.setBold(False); p.setFont(f)
        g = self.last_geom
        if g is not None and g.pose_valid:
            fm = lambda v: "—" if v is None else f"{v:.0f}°"
            info = f"Neck {fm(g.neck_angle_deg)}  ·  Torso {fm(g.torso_angle_deg)}  ·  Tilt {fm(g.shoulder_tilt_deg)}  ·  {g.camera_view_label}"
        else:
            info = "Pose not detected — step into frame (side view works best)"
        p.setPen(Qt.NoPen); p.setBrush(QColor(8, 13, 20, 190)); p.drawRect(QRectF(0, h - (f.pixelSize() + 14), w, f.pixelSize() + 14))
        p.setPen(QColor("#e6edf6")); p.drawText(QRectF(10, h - (f.pixelSize() + 14), w - 20, f.pixelSize() + 14), Qt.AlignVCenter | Qt.AlignLeft, info)
        if r.alert:
            p.setBrush(Qt.NoBrush); p.setPen(QPen(QColor(BAD_C if self._blink else "#7f1d1d"), 10)); p.drawRect(QRectF(5, 5, w - 10, h - 10))
        p.end()
        self.vision_label.setStyleSheet("background:#0e141e; border-radius:12px;")
        self.vision_label.setPixmap(pm.scaled(self.vision_label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))

    def _pose_calibrate(self):
        self.engine.start_pose_calibration(time.monotonic())
        self.pose_cal_lbl.setText("Hold an upright posture…")

    # ---------------------------------------------------------------- loop
    def _tick(self):
        now = time.monotonic()
        self._n += 1
        if self._n % 5 == 0:
            self._blink = not self._blink
        if self.demo_kind != "Off" and not self.reader:
            self.values, self.raw = self._demo_packet()
            self.pressure_t = now
            self._render_pressure()
        fresh = self.pressure_t > 0 and (now - self.pressure_t) < 1.5 and (self.reader is not None or self.demo_kind != "Off")
        geom = self.last_geom if (self.cam and now - self.geom_t < 0.6) else None
        self._set_live(fresh)
        self.res = self.engine.update(now, self.values if fresh else None, self.raw, geom)
        self._render_fusion(fresh)
        if self.csv_writer and (fresh or geom is not None):
            self._write_csv(geom, fresh)

    def _receive(self, packet):
        self.raw = packet
        self.values = {s: normalized(packet[s], self.cal[s]) for s in SENSORS}
        self.pressure_t = time.monotonic()
        self._render_pressure()

    def _b4_fitted(self):
        return float(self.raw.get("B4", 0.0)) > 0.0

    def _render_pressure(self):
        self._set_live(True)
        b4 = self._b4_fitted()
        self.heat.set_values(self.values, self.raw, b4)
        seat = sum(self.values[s] for s in SEAT_SENSORS) * 100.0
        back = sum(self.values[s] for s in BACK_SENSORS) * 100.0
        cop = f"{self.heat.trail[-1][0]:+.2f}/{self.heat.trail[-1][1]:+.2f}" if self.heat.trail else "—"
        self.totals.setText(f"Seat Σ {seat:.0f}%   ·   Back Σ {back:.0f}%   ·   CoP {cop}")
        left, right = lateral_sums(self.values, b4)
        pct = round(100.0 * left / max(left + right, 0.001))
        self.balance.setValue(min(100, max(0, pct)))
        self.balance_text.setText(f"Left {pct}%  ·  Right {100 - pct}%" + ("" if b4 else "   (B4 not fitted: B3 excluded)"))
        for s, (raw_lbl, bar) in self.sensor_rows.items():
            raw_lbl.setText(f"{self.raw[s]:.0f} mV"); bar.setValue(round(self.values[s] * 100))

    def _render_fusion(self, fresh):
        r = self.res
        empty = r.key == "EMPTY"
        col = MUTE_C if empty else SEV_COLOR.get(r.severity, MUTE_C)
        icon = "○" if empty else SEV_ICON.get(r.severity, "")
        self.posture.setText(f"{icon}  {r.label_tr}")
        self.posture.setStyleSheet(f"font-size:22px; font-weight:700; color:{col};")
        cue = classify(self.values, self._b4_fitted())[0] if fresh else "no pressure data"
        side = {"left": "left", "right": "right"}.get(r.heavy_side, "")
        extra = f" ({side} load)" if r.key == "ASYMMETRIC" and side else ""
        self.explanation.setText(
            f"Confidence {r.confidence * 100:.0f}% · source: {r.source}{extra}\n{r.reason}\nPressure cue: {cue}")
        self.bars.set(r.probs, r.key, col)
        fmt = lambda v: "—" if v is None else f"{v:.1f}°"
        self.ang_lbl["neck"].setText(fmt(r.neck)); self.ang_lbl["torso"].setText(fmt(r.torso))
        self.ang_lbl["shoulder"].setText(fmt(r.shoulder))
        self.ang_lbl["score"].setText(f"{r.score_pct:.0f}%  ·  {r.alert_count} alerts")
        th = self.engine.alerts.tracker.threshold_sec
        rc = BAD_C if r.alert else (WARN_C if r.bad_progress > 0 else OK_C)
        self.ring.set(r.bad_progress, f"{r.bad_elapsed:.1f} s", f"of {th:.0f} s", rc)
        base = "border-radius:10px; padding:10px; font-weight:600; "
        if r.alert:
            bg = "#fecaca" if self._blink else "#fee2e2"
            self.alert_banner.setStyleSheet(base + f"background:{bg}; color:#991b1b; border:1px solid #f87171;")
            self.alert_banner.setText(f"⚠  Over {th:.0f} s: {r.label_tr}")
        elif r.bad_progress > 0:
            self.alert_banner.setStyleSheet(base + "background:#fef3c7; color:#92400e; border:1px solid #fcd34d;")
            self.alert_banner.setText(f"▲  Poor posture detected — alert in {max(0.0, th - r.bad_elapsed):.0f} s")
        else:
            self.alert_banner.setStyleSheet(base + "background:#eef2f7; color:#475467; border:1px solid #dfe5ec;")
            self.alert_banner.setText("✔  No posture violation")
        self.mode_chip.setText(f"MODE: {r.mode}" + ("  ·  pose calibrated" if r.calibrated else ""))
        if self.engine.calibrator.is_running:
            self.pose_cal_lbl.setText(f"Calibrating… {r.calib_progress * 100:.0f}%")
        elif r.calibrated and self.pose_cal_lbl.text().startswith(("Hold", "Calibrating")):
            self.pose_cal_lbl.setText("Pose calibration saved")

    # ---------------------------------------------------------------- calibration (kept)
    def _capture_cal(self, key):
        if self.demo_kind != "Off":
            self.cal_status.setText("Switch Demo to Off before calibrating with live sensors."); return
        for s in SENSORS:
            val = self.raw[s]
            self.cal[s][key] = val
            if self.cal[s]["max"] <= self.cal[s]["min"] + 50.0:
                self.cal[s]["max"] = self.cal[s]["min"] + 500.0
        self.cal_status.setText(f"Captured '{key}' mV baseline from live sensors. "
                                f"S1=[{self.cal['S1']['min']:.0f}..{self.cal['S1']['max']:.0f}] mV")
        self.engine.reset_smoothing()
        self._receive(dict(self.raw))

    def _reset_cal(self):
        self.cal = {s: dict(DEFAULT_CAL[s]) for s in SENSORS}
        self.cal_status.setText("Reset calibration to default 150–2500 mV.")
        self.engine.reset_smoothing()
        self._receive(dict(self.raw))

    # ---------------------------------------------------------------- CSV (old columns + new)
    CSV_EXTRA = ["cam_active", "cam_view", "neck_deg", "torso_deg", "shoulder_tilt_deg", "fusion_mode",
                 "fusion_class", "fusion_label_tr", "confidence_pct", "severity", "source",
                 "p_OK", "p_TEXT_NECK", "p_HUNCH", "p_ASYMMETRIC", "p_SLOUCH", "bad_elapsed_s", "alert_active"]

    def _write_csv(self, geom, fresh):
        r = self.res
        label = classify(self.values, self._b4_fitted())[0] if fresh else ""
        f = lambda v: "" if v is None else f"{v:.2f}"
        try:
            self.csv_writer.writerow(
                [datetime.now().astimezone().isoformat(timespec="milliseconds")]
                + [f"{self.raw[s]:.1f}" for s in SENSORS] + [f"{self.values[s]:.4f}" for s in SENSORS] + [label]
                + [int(geom is not None), r.cam_view, f(r.neck), f(r.torso), f(r.shoulder), r.mode, r.key, r.label_tr,
                   f"{r.confidence * 100:.1f}", r.severity, r.source]
                + [f"{r.probs[k] * 100:.1f}" for k in CLASS_ORDER] + [f"{r.bad_elapsed:.1f}", int(r.alert)])
        except Exception as e:
            self.status.setText(f"CSV write error: {e}")
            self._stop_record()

    def _toggle_record(self):
        if self.csv_writer:
            self._stop_record(); return
        path, _ = QFileDialog.getSaveFileName(self, "Save sensor log", f"posture_{datetime.now():%Y%m%d_%H%M%S}.csv", "CSV files (*.csv)")
        if not path:
            return
        try:
            self.csv_file = open(path, "w", newline="", encoding="utf-8")
            self.csv_writer = csv.writer(self.csv_file)
            self.csv_writer.writerow(["timestamp"] + [f"raw_mv_{s}" for s in SENSORS] + [f"norm_{s}" for s in SENSORS]
                                     + ["classification"] + self.CSV_EXTRA)
            self.record_btn.setText("Stop CSV log"); self.record_btn.setStyleSheet("background:#dc2626;")
            self.status.setText(f"Logging to {path}")
        except OSError as e:
            QMessageBox.critical(self, "CSV error", str(e)); self._stop_record()

    def _stop_record(self):
        if self.csv_file:
            try:
                self.csv_file.flush(); self.csv_file.close()
            except Exception:
                pass
        self.csv_file = self.csv_writer = None
        self.record_btn.setText("Start CSV log"); self.record_btn.setStyleSheet("background:#0d9488;")

    def closeEvent(self, event):
        self.timer.stop()
        self._stop_record()
        if self.cam:
            self.cam.stop(); self.cam = None
        if self.reader:
            self.reader.stop(); self.reader = None
        event.accept()


def main():
    app = QApplication(sys.argv)
    app.setStyleSheet(STYLE)
    win = Dashboard()
    win.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
