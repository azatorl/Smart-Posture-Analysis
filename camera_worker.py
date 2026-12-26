"""Camera + MediaPipe Pose worker thread. A missing camera or an error does not crash the app; it only sends a status message."""
from __future__ import annotations

import sys
import time
from pathlib import Path

import cv2
from PyQt5.QtCore import QThread, pyqtSignal
from PyQt5.QtGui import QImage

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# (ear, shoulder, hip, knee): left / right chain
CHAINS = {"left": (7, 11, 23, 25), "right": (8, 12, 24, 26)}
COL = {"left": (255, 200, 60), "right": (60, 160, 255)}   # BGR
MIN_VIS = 0.5


def draw_overlay(frame, lms, geom):
    """Draws the ear-shoulder-hip(-knee) skeleton and the neck/torso angles on a BGR frame."""
    h, w = frame.shape[:2]
    if not lms:
        return
    px = lambda i: (int(lms[i].x * w), int(lms[i].y * h))
    vis = lambda i: lms[i].visibility >= MIN_VIS
    if vis(11) and vis(12):
        cv2.line(frame, px(11), px(12), (235, 235, 235), 2, cv2.LINE_AA)
    for side, chain in CHAINS.items():
        for a, b in zip(chain, chain[1:]):
            if vis(a) and vis(b):
                cv2.line(frame, px(a), px(b), COL[side], 3, cv2.LINE_AA)
        for i in chain:
            if vis(i):
                cv2.circle(frame, px(i), 6, (255, 255, 255), -1, cv2.LINE_AA)
                cv2.circle(frame, px(i), 6, COL[side], 2, cv2.LINE_AA)
    if vis(0):
        cv2.circle(frame, px(0), 5, (120, 255, 180), -1, cv2.LINE_AA)
    # angle labels go to the shoulder / hip of the dominant side
    side = geom.dominant_side if geom.dominant_side in CHAINS else "left"
    _, sh, hip, _ = CHAINS[side]
    for text, idx, val in (("Neck", sh, geom.neck_angle_deg), ("Torso", hip, geom.torso_angle_deg)):
        if val is not None and vis(idx):
            x, y = px(idx)
            cv2.putText(frame, f"{text} {val:.0f}", (x + 10, y - 8), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(frame, f"{text} {val:.0f}", (x + 10, y - 8), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (255, 255, 255), 1, cv2.LINE_AA)


class CameraWorker(QThread):
    frame_ready = pyqtSignal(QImage)
    metrics_ready = pyqtSignal(object)      # GeometricMetrics
    status = pyqtSignal(str)

    def __init__(self, index: int = 0, camera_mode: str = "auto", mirror: bool = False, max_width: int = 640):
        super().__init__()
        self.index = index
        self.camera_mode = camera_mode      # can be changed live from the GUI
        self.mirror = mirror
        self.max_width = max_width
        self._stop = False
        self._detector = None
        self._geo = None
        self._cfg = None

    # ------------------------------------------------------------ pipeline
    def _load(self):
        from src.config import PipelineConfig
        from src.geometry import compute_geometric_metrics
        from src.pose_detector import PoseDetector
        self._cfg = PipelineConfig()
        self._geo = compute_geometric_metrics
        self._detector = PoseDetector(use_clahe=self._cfg.use_clahe)

    def process(self, frame):
        """BGR frame -> (QImage, GeometricMetrics, inference_ms)."""
        if self.mirror:
            frame = cv2.flip(frame, 1)
        h0, w0 = frame.shape[:2]
        if w0 > self.max_width:
            frame = cv2.resize(frame, (self.max_width, int(h0 * self.max_width / w0)), interpolation=cv2.INTER_AREA)
        h, w = frame.shape[:2]
        res = self._detector.detect(frame)
        c = self._cfg
        if res.detected:
            geom = self._geo(
                image_landmarks=res.image_landmarks, world_landmarks=res.world_landmarks,
                frame_width=w, frame_height=h, min_visibility=c.min_visibility,
                min_shoulder_dx_for_tilt=c.min_shoulder_dx_for_tilt, camera_mode=self.camera_mode,
                nominal_shoulder_to_torso_ratio=c.nominal_shoulder_to_torso_ratio,
                diagonal_view_min_deg=c.diagonal_view_min_deg, side_view_min_deg=c.side_view_min_deg,
                clear_visibility_pct=c.min_body_visibility_clear_pct)
            draw_overlay(frame, res.image_landmarks, geom)
        else:
            geom = self._geo([], [], w, h)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        qimg = QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888).copy()
        return qimg, geom, res.inference_ms

    def _open(self):
        backends = [cv2.CAP_V4L2, cv2.CAP_ANY] if sys.platform.startswith("linux") else [cv2.CAP_ANY]
        for be in backends:
            cap = cv2.VideoCapture(self.index, be)
            if cap.isOpened():
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
                for _ in range(15):          # wait until the first frame arrives
                    ok, fr = cap.read()
                    if ok and fr is not None:
                        return cap
                    time.sleep(0.05)
            cap.release()
        return None

    def run(self):
        try:
            self._load()
        except Exception as exc:
            self.status.emit(f"Could not load vision modules: {exc}")
            return
        cap = self._open()
        if cap is None:
            self.status.emit(f"Camera {self.index} could not be opened or is not connected: pressure-only mode")
            self._detector.close()
            return
        self.status.emit(f"Camera {self.index} running")
        fps, last, fails, n = 0.0, time.monotonic(), 0, 0
        try:
            while not self._stop:
                ok, frame = cap.read()
                if not ok or frame is None:
                    fails += 1
                    if fails > 30:
                        self.status.emit("Camera stream lost: pressure-only mode")
                        break
                    time.sleep(0.03)
                    continue
                fails = 0
                qimg, geom, inf_ms = self.process(frame)
                self.frame_ready.emit(qimg)
                self.metrics_ready.emit(geom)
                now = time.monotonic()
                fps = 0.9 * fps + 0.1 / max(1e-3, now - last) if fps else 1.0 / max(1e-3, now - last)
                last = now
                n += 1
                if n % 30 == 0:
                    self.status.emit(f"Camera {self.index} · {fps:.0f} FPS · {inf_ms:.0f} ms inference")
        except Exception as exc:
            self.status.emit(f"Camera error: {exc}")
        finally:
            cap.release()
            try:
                self._detector.close()
            except Exception:
                pass

    def stop(self):
        self._stop = True
        self.wait(3000)
