"""Bağımlılıksız (yalnızca PyQt5 + numpy) gerçek-3B ergonomik ofis koltuğu.

- Model: parça parça poligon ağı (sırtlık, minder, kolçaklar, yükseklik mekanizması, yıldız ayak + tekerlekler).
- Render: perspektif projeksiyon, geri yüz eleme, Lambert gölgeleme, yer gölgesi, derinliğe göre sıralama.
- Isı haritası: minder üstü ve sırtlık ön yüzüne perspektif-doğru oturan doku (QTransform.quadToQuad).
- Etkileşim: sürükle = döndür, tekerlek = yakınlaştır, tıkla = parça seç, çift tıkla = görünümü sıfırla.
"""
import math
from collections import deque

import numpy as np
from PyQt5.QtCore import Qt, QPointF, QRectF, pyqtSignal
from PyQt5.QtGui import (QPainter, QColor, QPen, QPolygonF, QTransform, QImage, QRadialGradient,
                         QLinearGradient, QFont, QPainterPath)
from PyQt5.QtWidgets import QWidget

SEAT_SENSORS = ("S1", "S2", "S3", "S4")
BACK_SENSORS = ("B1", "B2", "B3", "B4")
SENSORS = SEAT_SENSORS + BACK_SENSORS

STOPS = [(0.0, (90, 180, 250)), (0.30, (52, 199, 160)), (0.55, (250, 204, 21)),
         (0.78, (255, 149, 0)), (1.0, (255, 59, 48))]


def heat(v, alpha=255):
    v = max(0.0, min(1.0, v))
    for (a, ca), (b, cb) in zip(STOPS, STOPS[1:]):
        if v <= b:
            t = (v - a) / (b - a)
            return QColor(*(int(ca[i] + (cb[i] - ca[i]) * t) for i in range(3)), alpha)
    return QColor(*STOPS[-1][1], alpha)


PART_INFO = {
    "back": "Sırtlık — file yüzey, bel desteği. Sensörler: B1–B4 (GPIO 4, 13, 14, 27).",
    "seat": "Oturma minderi — Sensörler: S1–S4 (GPIO 32, 33, 34, 35).",
    "arms": "Kolçaklar — sensör yok.",
    "lift": "Yükseklik mekanizması — gaz pistonu, sensör yok.",
    "base": "Yıldız ayak ve tekerlekler — sensör yok.",
}
HINT = "Sürükle: döndür  ·  Tekerlek: yakınlaştır  ·  Parçaya tıkla: bilgi"

# model sabitleri (cm)
SEAT_X, SEAT_Z0, SEAT_Z1, SEAT_Y0, SEAT_Y1 = 24.0, -22.0, 24.0, 44.0, 52.0
BACK_W, BACK_H, BACK_T, BACK_TILT = 22.0, 58.0, 4.0, math.radians(10)
BACK_O = np.array([0.0, 58.0, -23.0])
SEAT_TEX, BACK_TEX = (240, 230), (220, 290)
SENS_SEAT = {"S1": (-12, -6), "S2": (12, -6), "S3": (-14, 13), "S4": (14, 13)}
SENS_BACK = {"B1": (-10, 42), "B2": (10, 42), "B3": (-10, 20), "B4": (10, 20)}


def _rounded_rect(x0, x1, y0, y1, rt, rb, n=7):
    pts = []
    for cx, cy, r, a0 in ((x1 - rt, y1 - rt, rt, 0), (x0 + rt, y1 - rt, rt, 90),
                          (x0 + rb, y0 + rb, rb, 180), (x1 - rb, y0 + rb, rb, 270)):
        for k in range(n + 1):
            a = math.radians(a0 + 90 * k / n)
            pts.append((cx + r * math.cos(a), cy + r * math.sin(a)))
    return pts


class _Model:
    def __init__(self):
        self.V, self.faces, self.groups = [], [], []

    def vert(self, p):
        self.V.append(list(map(float, p)))
        return len(self.V) - 1

    def group(self, name, part, bias=0.0):
        g = dict(name=name, part=part, bias=bias, faces=[], pts=[])
        self.groups.append(g)
        return g

    def face(self, g, pts, col, center, tex=None, tex_corners=None):
        pts = np.asarray(pts, float)
        n = np.zeros(3)
        for i in range(len(pts)):                       # Newell normali
            a, b = pts[i], pts[(i + 1) % len(pts)]
            n += [(a[1] - b[1]) * (a[2] + b[2]), (a[2] - b[2]) * (a[0] + b[0]), (a[0] - b[0]) * (a[1] + b[1])]
        n /= (np.linalg.norm(n) + 1e-12)
        if np.dot(n, pts.mean(0) - center) < 0:
            n = -n
        f = dict(idx=[self.vert(p) for p in pts], n=n, col=col, grp=g, tex=tex,
                 c=pts.mean(0), corners=[self.vert(p) for p in tex_corners] if tex_corners is not None else None)
        g["faces"].append(len(self.faces)); self.faces.append(f); g["pts"].extend(pts.tolist())

    def extrude(self, g, ring, vec, col, tex=None, corners=None):
        ring = np.asarray(ring, float); top = ring + np.asarray(vec, float); n = len(ring)
        center = (ring.mean(0) + top.mean(0)) / 2
        for i in range(n):
            j = (i + 1) % n
            self.face(g, [ring[i], ring[j], top[j], top[i]], col, center)
        self.face(g, ring[::-1], col, center)
        self.face(g, top, col, center, tex, corners)

    def box(self, g, c, size, col):
        x, y, z = c; w, h, d = size
        ring = [(x - w / 2, y - h / 2, z - d / 2), (x + w / 2, y - h / 2, z - d / 2),
                (x + w / 2, y - h / 2, z + d / 2), (x - w / 2, y - h / 2, z + d / 2)]
        self.extrude(g, ring, (0, h, 0), col)

    def cyl(self, g, cx, cz, r, y0, y1, col, n=16):
        ring = [(cx + r * math.cos(2 * math.pi * k / n), y0, cz + r * math.sin(2 * math.pi * k / n)) for k in range(n)]
        self.extrude(g, ring, (0, y1 - y0, 0), col)


def build_model():
    m = _Model()
    WHITE, WHITE2 = (250, 250, 252), (244, 245, 248)
    ALU, ALU2, DARK, LIFT = (204, 210, 219), (170, 178, 190), (52, 58, 70), (150, 159, 172)

    # --- taban: göbek, 5 kol, tekerlekler
    g = m.group("hub", "base"); m.cyl(g, 0, 0, 5.5, 6, 12, ALU2, 18)
    for k in range(5):
        a = math.radians(72 * k)
        d, tt = np.array([math.sin(a), 0, math.cos(a)]), np.array([math.cos(a), 0, -math.sin(a)])
        W = lambda r, y, t: d * r + tt * t + np.array([0, y, 0])
        g = m.group(f"leg{k}", "base")
        near = [W(3, 7, -3.2), W(3, 7, 3.2), W(3, 13, 3.2), W(3, 13, -3.2)]
        far = [W(36, 5, -1.9), W(36, 5, 1.9), W(36, 9.2, 1.9), W(36, 9.2, -1.9)]
        c = np.mean(near + far, axis=0)
        for i in range(4):
            j = (i + 1) % 4
            m.face(g, [near[i], near[j], far[j], far[i]], ALU, c)
        m.face(g, far, ALU, c); m.face(g, near[::-1], ALU, c)
        g = m.group(f"wheel{k}", "base")
        ctr = d * 36 + np.array([0, 3.4, 0])
        ring = [ctr - tt * 1.2 + d * 3.3 * math.cos(2 * math.pi * q / 14) + np.array([0, 3.3 * math.sin(2 * math.pi * q / 14), 0]) for q in range(14)]
        m.extrude(g, ring, tt * 2.4, DARK)
        m.cyl(g, d[0] * 36, d[2] * 36, 1.0, 6.2, 9.0, ALU2, 8)

    # --- yükseklik mekanizması
    g = m.group("lift", "lift"); m.cyl(g, 0, 0, 2.9, 11, 40, LIFT, 18)
    g = m.group("sleeve", "lift"); m.cyl(g, 0, 0, 3.9, 24, 38, DARK, 18)
    g = m.group("plate", "lift"); m.box(g, (0, 41.5, 0), (30, 3, 26), ALU2)
    g = m.group("lever", "lift"); m.box(g, (19, 40.5, 4), (10, 1.6, 2.2), DARK)

    # --- oturma minderi (dokulu üst yüz)
    g = m.group("seat", "seat")
    ring = [(x, SEAT_Y0, z) for x, z in _rounded_rect(-SEAT_X, SEAT_X, SEAT_Z0, SEAT_Z1, 9, 9, 6)]
    cor = [(-SEAT_X, SEAT_Y1, SEAT_Z0), (SEAT_X, SEAT_Y1, SEAT_Z0), (SEAT_X, SEAT_Y1, SEAT_Z1), (-SEAT_X, SEAT_Y1, SEAT_Z1)]
    m.extrude(g, ring, (0, SEAT_Y1 - SEAT_Y0, 0), WHITE, "seat", cor)

    # --- sırtlık: braketler, çerçeve+file (dokulu ön yüz), başlık
    ex, ev = np.array([1.0, 0, 0]), np.array([0, math.cos(BACK_TILT), -math.sin(BACK_TILT)])
    nf = np.array([0, math.sin(BACK_TILT), math.cos(BACK_TILT)])
    P = lambda u, v, off=0.0: BACK_O + ex * u + ev * v + nf * off
    for s in (-1, 1):
        g = m.group(f"bracket{s}", "back", 2.0); m.box(g, (s * 9, 53, -27), (3.2, 16, 4), ALU)
    g = m.group("back", "back", -6.0)
    ring = [P(u, v, -BACK_T) for u, v in _rounded_rect(-BACK_W, BACK_W, 0, BACK_H, 13, 7, 7)]
    cor = [P(-BACK_W, BACK_H), P(BACK_W, BACK_H), P(BACK_W, 0), P(-BACK_W, 0)]
    m.extrude(g, ring, nf * BACK_T, WHITE, "back", cor)
    g = m.group("neck", "back", -6.0)
    ring = [P(u, v, -2.4) for u, v in _rounded_rect(-2.6, 2.6, BACK_H - 2, BACK_H + 8, 1, 1, 2)]
    m.extrude(g, ring, nf * 2.0, ALU)
    g = m.group("head", "back", -6.0)
    ring = [P(u, v, -3.0) for u, v in _rounded_rect(-12, 12, BACK_H + 7, BACK_H + 21, 6, 6, 6)]
    m.extrude(g, ring, nf * 3.4, WHITE2)

    # --- kolçaklar
    for s in (-1, 1):
        g = m.group(f"arm{s}", "arms")
        m.box(g, (s * 27.2, 59, -2), (3.0, 30, 4.6), ALU)
        m.box(g, (s * 26.0, 46, -2), (5.0, 3.0, 4.6), ALU2)
        m.box(g, (s * 27.2, 75.6, 4), (7.2, 3.2, 28), WHITE2)

    # --- sensör ve doku noktaları
    sp = {}
    for k, (x, z) in SENS_SEAT.items():
        sp[k] = (m.vert((x, SEAT_Y1 + 0.3, z)), np.array([0, 1.0, 0]))
    for k, (u, v) in SENS_BACK.items():
        sp[k] = (m.vert(P(u, v, 0.3)), nf)
    shadow = [[m.vert((r * math.cos(2 * math.pi * q / 28), 0, r * math.sin(2 * math.pi * q / 28))) for q in range(28)]
              for r in (48, 41, 34, 27)]
    return m, sp, shadow


class Chair3D(QWidget):
    part_selected = pyqtSignal(str)

    def __init__(self):
        super().__init__()
        self.setMinimumSize(360, 420)
        self.setMouseTracking(True)
        self.model, self.sensor_pts, self.shadow_idx = build_model()
        self.V = np.array(self.model.V)
        self.N = np.array([f["n"] for f in self.model.faces])
        self.C = np.array([f["c"] for f in self.model.faces])
        self.values = {s: 0.0 for s in SENSORS}
        self.b4, self.live = False, False
        self.cop, self.trail = None, deque(maxlen=1)
        self.sel, self.hover = None, None
        self.yaw0, self.pitch0, self.zoom0 = -28.0, 22.0, 1.0
        self.yaw, self.pitch, self.zoom = self.yaw0, self.pitch0, self.zoom0
        self._press = None
        self._hit = []
        self._tex = None
        self._rebuild_tex()

    # ----------------------------------------------------------------- veri
    def set_live(self, live):
        self.live = live
        if not live:
            self.cop = None
        self._rebuild_tex()

    def set_values(self, norm, raw, b4_fitted):
        self.values, self.b4 = dict(norm), b4_fitted
        tot = sum(norm[s] for s in SEAT_SENSORS)
        if tot > 0.15:
            self.cop = (((norm["S2"] + norm["S4"]) - (norm["S1"] + norm["S3"])) / tot,
                        ((norm["S3"] + norm["S4"]) - (norm["S1"] + norm["S2"])) / tot)
        else:
            self.cop = None
        self.trail.clear()
        if self.cop:
            self.trail.append(self.cop)
        self._rebuild_tex()

    def reset_view(self):
        self.yaw, self.pitch, self.zoom = self.yaw0, self.pitch0, self.zoom0
        self.update()

    # ----------------------------------------------------------------- dokular
    def _make_tex(self, kind):
        W, H = SEAT_TEX if kind == "seat" else BACK_TEX
        img = QImage(W, H, QImage.Format_ARGB32_Premultiplied)
        p = QPainter(img); p.setRenderHint(QPainter.Antialiasing)
        if kind == "seat":
            g = QLinearGradient(0, 0, 0, H); g.setColorAt(0, QColor("#ffffff")); g.setColorAt(1, QColor("#e9ebf0"))
            p.fillRect(0, 0, W, H, g)
            p.setPen(QPen(QColor(205, 210, 220), 1.2, Qt.DashLine)); p.setBrush(Qt.NoBrush)
            p.drawRoundedRect(QRectF(14, 14, W - 28, H - 28), 30, 30)
        else:
            p.fillRect(0, 0, W, H, QColor("#f8f9fb"))
            inner = QRectF(14, 16, W - 28, H - 40)
            path = QPainterPath(); path.addRoundedRect(inner, 26, 26)
            p.fillPath(path, QColor("#eceff4")); p.save(); p.setClipPath(path)
            p.setPen(QPen(QColor(205, 211, 221), 0.9))
            for k in range(-H, W + H, 9):
                p.drawLine(QPointF(k, 0), QPointF(k + H, H)); p.drawLine(QPointF(k + H, 0), QPointF(k, H))
            lum = QPainterPath(); lum.moveTo(10, 205); lum.quadTo(W / 2, 232, W - 10, 205)
            p.setBrush(Qt.NoBrush)
            p.setPen(QPen(QColor("#d3d9e3"), 15, Qt.SolidLine, Qt.RoundCap)); p.drawPath(lum)
            p.setPen(QPen(QColor("#fafbfd"), 7, Qt.SolidLine, Qt.RoundCap)); p.drawPath(lum)
            p.restore()
        if self.live:
            names = SEAT_SENSORS if kind == "seat" else BACK_SENSORS
            for s in names:
                v = self.values.get(s, 0.0)
                if (s == "B4" and not self.b4) or v < 0.02:
                    continue
                x, y = self._tex_xy(s)
                r = 66 if kind == "seat" else 70
                gr = QRadialGradient(x, y, r)
                gr.setColorAt(0, heat(v, int(130 + 100 * v))); gr.setColorAt(0.55, heat(v, int(70 + 70 * v))); gr.setColorAt(1, heat(v, 0))
                p.setPen(Qt.NoPen); p.setBrush(gr); p.drawEllipse(QPointF(x, y), r, r)
            if kind == "seat" and self.cop:
                cx = (0.5 + self.cop[0] * 0.2) * W
                cy = ((6 + self.cop[1] * 6 - SEAT_Z0) / (SEAT_Z1 - SEAT_Z0)) * H
                p.setPen(QPen(QColor("#007aff"), 2.4)); p.setBrush(QColor(255, 255, 255, 110))
                p.drawEllipse(QPointF(cx, cy), 11, 11)
                p.drawLine(QPointF(cx - 17, cy), QPointF(cx + 17, cy)); p.drawLine(QPointF(cx, cy - 17), QPointF(cx, cy + 17))
        p.end()
        return img

    @staticmethod
    def _tex_xy(s):
        if s in SENS_SEAT:
            x, z = SENS_SEAT[s]
            return ((x + SEAT_X) / (2 * SEAT_X)) * SEAT_TEX[0], ((z - SEAT_Z0) / (SEAT_Z1 - SEAT_Z0)) * SEAT_TEX[1]
        u, v = SENS_BACK[s]
        return ((u + BACK_W) / (2 * BACK_W)) * BACK_TEX[0], ((BACK_H - v) / BACK_H) * BACK_TEX[1]

    def _rebuild_tex(self):
        self._tex = {"seat": self._make_tex("seat"), "back": self._make_tex("back")}
        self.update()

    # ----------------------------------------------------------------- projeksiyon
    def _view(self):
        a, e = math.radians(self.yaw), math.radians(self.pitch)
        self._ca, self._sa, self._ce, self._se = math.cos(a), math.sin(a), math.cos(e), math.sin(e)
        self._D = 250.0
        self._f = 1.62 * min(self.width(), self.height() * 0.93) * self.zoom * 0.62 * (self._D / 250.0)
        tgt = np.array([0.0, 62.0, 0.0])
        rel = self.V - tgt
        x1 = rel[:, 0] * self._ca + rel[:, 2] * self._sa
        z1 = -rel[:, 0] * self._sa + rel[:, 2] * self._ca
        y1 = rel[:, 1]
        depth = self._D - y1 * self._se - z1 * self._ce
        sx = self.width() / 2 + self._f * x1 / depth
        sy = self.height() * 0.5 - self._f * (y1 * self._ce - z1 * self._se) / depth
        self._rot = (x1, y1, z1)
        return sx, sy, depth

    def _rotn(self, n):
        return np.stack([n[:, 0] * self._ca + n[:, 2] * self._sa, n[:, 1], -n[:, 0] * self._sa + n[:, 2] * self._ca], 1)

    # ----------------------------------------------------------------- çizim
    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing); p.setRenderHint(QPainter.TextAntialiasing)
        bg = QLinearGradient(0, 0, 0, self.height()); bg.setColorAt(0, QColor("#ffffff")); bg.setColorAt(1, QColor("#eef0f5"))
        p.setPen(Qt.NoPen); p.setBrush(bg); p.drawRoundedRect(QRectF(0, 0, self.width(), self.height()), 14, 14)

        sx, sy, depth = self._view()
        pt = lambda i: QPointF(sx[i], sy[i])
        # yer gölgesi
        for k, ring in enumerate(self.shadow_idx):
            p.setBrush(QColor(28, 28, 30, 15 + 4 * k)); p.drawPolygon(QPolygonF([pt(i) for i in ring]))

        tgt_y = 62.0
        cp = np.array([0.0, self._D * self._se, self._D * self._ce])
        x1, y1, z1 = self._rot
        n1 = self._rotn(self.N)
        c_rel = self.C - np.array([0.0, tgt_y, 0.0])
        c1 = np.stack([c_rel[:, 0] * self._ca + c_rel[:, 2] * self._sa, c_rel[:, 1], -c_rel[:, 0] * self._sa + c_rel[:, 2] * self._ca], 1)
        visible = np.einsum("ij,ij->i", n1, cp - c1) > 0
        ncam_y = n1[:, 1] * self._ce - n1[:, 2] * self._se
        ncam_z = n1[:, 1] * self._se + n1[:, 2] * self._ce
        L = np.array([-0.35, 0.55, 0.75]); L /= np.linalg.norm(L)
        light = 0.56 + 0.44 * np.clip(n1[:, 0] * L[0] + ncam_y * L[1] + ncam_z * L[2], 0, 1)

        # grupları uzaktan yakına sırala
        order = []
        for g in self.model.groups:
            c = np.mean(g["pts"], axis=0) - np.array([0.0, tgt_y, 0.0])
            gx = c[0] * self._ca + c[2] * self._sa; gz = -c[0] * self._sa + c[2] * self._ca
            order.append((self._D - c[1] * self._se - gz * self._ce + g["bias"], g))
        order.sort(key=lambda t: -t[0])

        self._hit = []
        for _, g in order:
            for fi in g["faces"]:
                if not visible[fi]:
                    continue
                f = self.model.faces[fi]
                poly = QPolygonF([pt(i) for i in f["idx"]])
                k = light[fi]
                col = QColor(*(min(255, int(c * k)) for c in f["col"]))
                if f["tex"]:
                    self._draw_tex(p, f, poly, sx, sy, k)
                else:
                    p.setBrush(col); p.setPen(QPen(col, 0.8))
                    p.drawPolygon(poly)
                self._hit.append((g["part"], poly))
        # seçim / üzerine gelme vurgusu
        for part, poly in self._hit:
            if part == self.sel or part == self.hover:
                a = 70 if part == self.sel else 35
                p.setBrush(QColor(0, 122, 255, a)); p.setPen(QPen(QColor(0, 122, 255, 90 if part == self.sel else 40), 1.2))
                p.drawPolygon(poly)

        self._draw_badges(p, sx, sy, cp)
        self._draw_note(p)
        p.end()

    def _draw_tex(self, p, f, poly, sx, sy, k):
        W, H = self._tex[f["tex"]].width(), self._tex[f["tex"]].height()
        dst = QPolygonF([QPointF(sx[i], sy[i]) for i in f["corners"]])
        src = QPolygonF([QPointF(0, 0), QPointF(W, 0), QPointF(W, H), QPointF(0, H)])
        tr = QTransform()
        if not QTransform.quadToQuad(src, dst, tr):
            return
        path = QPainterPath(); path.addPolygon(poly); path.closeSubpath()
        p.save()
        p.setClipPath(path)
        p.setTransform(tr, True)
        p.drawImage(0, 0, self._tex[f["tex"]])
        p.restore()
        p.setBrush(QColor(0, 0, 0, int((1 - k) * 90))); p.setPen(QPen(QColor(0, 0, 0, 40), 0.9))
        p.drawPolygon(poly)

    def _draw_badges(self, p, sx, sy, cp):
        r = max(13.0, min(19.0, self.width() / 24.0 * self.zoom))
        for s in SENSORS:
            vi, n = self.sensor_pts[s]
            n1 = np.array([n[0] * self._ca + n[2] * self._sa, n[1], -n[0] * self._sa + n[2] * self._ca])
            pos = np.array([self._rot[0][vi], self._rot[1][vi] + 62.0, self._rot[2][vi]])
            if np.dot(n1, cp - (pos - np.array([0.0, 62.0, 0.0]))) <= 0:
                continue
            x, y = sx[vi], sy[vi]
            absent = s == "B4" and not self.b4
            v = self.values.get(s, 0.0)
            p.setPen(Qt.NoPen); p.setBrush(QColor(28, 28, 30, 34)); p.drawEllipse(QPointF(x, y + 2), r + 1, r + 1)
            p.setBrush(QColor(255, 255, 255, 240))
            if absent or not self.live:
                p.setPen(QPen(QColor("#a1a1a6"), 1.6, Qt.DashLine))
            else:
                p.setPen(QPen(heat(v) if v >= 0.02 else QColor("#c7c7cc"), 3))
            p.drawEllipse(QPointF(x, y), r, r)
            f = QFont(self.font()); f.setPixelSize(int(r * 0.64)); f.setBold(True); p.setFont(f)
            p.setPen(QColor("#1c1c1e") if (self.live and not absent) else QColor("#8e8e93"))
            p.drawText(QRectF(x - r, y - r * 0.82, 2 * r, r * 0.82), Qt.AlignCenter, s)
            f.setBold(False); f.setPixelSize(int(r * 0.56)); p.setFont(f)
            p.drawText(QRectF(x - r, y, 2 * r, r * 0.8), Qt.AlignCenter, "n/a" if absent else (f"{v * 100:.0f}%" if self.live else "—"))

    def _draw_note(self, p):
        note = None
        if not self.live:
            note = "Sensör bekleniyor"
        elif sum(self.values.values()) < 0.02:
            note = "Tüm sensörler %0 — koltuk boş"
        if not note:
            return
        f = QFont(self.font()); f.setPixelSize(14); f.setBold(True); p.setFont(f)
        w = p.fontMetrics().horizontalAdvance(note) + 34
        r = QRectF((self.width() - w) / 2, 14, w, 32)
        p.setPen(QPen(QColor("#d1d1d6"), 1)); p.setBrush(QColor(255, 255, 255, 245)); p.drawRoundedRect(r, 16, 16)
        p.setPen(QColor("#3a3a3c")); p.drawText(r, Qt.AlignCenter, note)

    # ----------------------------------------------------------------- etkileşim
    def _part_at(self, pos):
        for part, poly in reversed(self._hit):
            if poly.containsPoint(QPointF(pos), Qt.OddEvenFill):
                return part
        return None

    def mousePressEvent(self, e):
        if e.button() == Qt.LeftButton:
            self._press = (e.pos(), e.pos())
            self.setCursor(Qt.ClosedHandCursor)

    def mouseMoveEvent(self, e):
        if self._press and (e.buttons() & Qt.LeftButton):
            last = self._press[1]
            self.yaw -= (e.pos().x() - last.x()) * 0.5
            self.pitch = max(4.0, min(64.0, self.pitch + (e.pos().y() - last.y()) * 0.35))
            self._press = (self._press[0], e.pos())
            self.update()
        else:
            h = self._part_at(e.pos())
            if h != self.hover:
                self.hover = h; self.update()
            self.setCursor(Qt.PointingHandCursor if h else Qt.OpenHandCursor)

    def mouseReleaseEvent(self, e):
        if self._press:
            moved = (e.pos() - self._press[0]).manhattanLength()
            self._press = None
            if moved < 5:
                part = self._part_at(e.pos())
                self.sel = None if part == self.sel else part
                self.part_selected.emit(PART_INFO.get(self.sel, "") if self.sel else "")
                self.update()
        self.setCursor(Qt.OpenHandCursor)

    def mouseDoubleClickEvent(self, e):
        self.sel = None
        self.part_selected.emit("")
        self.reset_view()

    def wheelEvent(self, e):
        self.zoom = max(0.6, min(1.8, self.zoom * (1.0 + e.angleDelta().y() / 1500.0)))
        self.update()

    def leaveEvent(self, _):
        if self.hover:
            self.hover = None; self.update()


class PressureScale(QWidget):
    """Basınç renk skalası: Düşük → Orta → Yüksek."""
    def __init__(self):
        super().__init__()
        self.setFixedHeight(40)

    def paintEvent(self, _):
        p = QPainter(self); p.setRenderHint(QPainter.Antialiasing)
        w = self.width(); x0, x1 = 54, w - 64
        lg = QLinearGradient(x0, 0, x1, 0)
        for stop, c in STOPS:
            lg.setColorAt(stop, QColor(*c))
        p.setPen(Qt.NoPen); p.setBrush(lg); p.drawRoundedRect(QRectF(x0, 9, max(10, x1 - x0), 10), 5, 5)
        f = QFont(self.font()); f.setPixelSize(12); p.setFont(f); p.setPen(QColor("#48484a"))
        p.drawText(QRectF(0, 3, x0 - 6, 22), Qt.AlignRight | Qt.AlignVCenter, "%0")
        p.drawText(QRectF(x1 + 6, 3, 58, 22), Qt.AlignLeft | Qt.AlignVCenter, "%100")
        p.drawText(QRectF(x0, 22, 70, 16), Qt.AlignLeft, "Düşük")
        p.drawText(QRectF((x0 + x1) / 2 - 35, 22, 70, 16), Qt.AlignCenter, "Orta")
        p.drawText(QRectF(x1 - 70, 22, 70, 16), Qt.AlignRight, "Yüksek")
        p.end()
