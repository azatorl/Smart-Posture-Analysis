"""Basinc sensoru verisi okuma (Seri Port / Mock), kilo bagimsiz oranlar ve sifira bolme korumasi."""

from dataclasses import dataclass
import json
import math
from pathlib import Path
import time
from typing import Any, Dict, Optional, Sequence

from .filtering import EMAFilter

try:
    import serial
    from serial.tools import list_ports
    SerialException = serial.SerialException
except ImportError:  # pragma: no cover
    serial = None
    list_ports = None

    class SerialException(OSError):
        """pyserial olmadiginda yedek seri hata sinifi."""


def find_serial_port() -> Optional[str]:
    """Bagli bir Arduino/ESP32/USB-UART mekatronik portunu otomatik arar."""
    if list_ports is None:
        return None
    keywords = ("usb", "uart", "ch340", "cp210", "ftdi", "arduino", "esp", "silicon")
    candidates = []
    for port in list_ports.comports():
        desc = f"{port.description or ''} {port.manufacturer or ''} {port.hwid or ''}".lower()
        if any(kw in desc for kw in keywords):
            candidates.append(port.device)
    return candidates[0] if candidates else None


EPSILON = 1e-6


@dataclass(frozen=True)
class PressureReading:
    """Koltuk ve sirtlik basinc sensorlerinin normalize (0-100+) olcumleri."""

    fl: float
    fr: float
    rl: float
    rr: float
    back_upper: float
    back_lower: float
    timestamp_sec: float
    source: str = "mock"

    @property
    def left_seat_total(self) -> float:
        return self.fl + self.rl

    @property
    def right_seat_total(self) -> float:
        return self.fr + self.rr

    @property
    def total_seat_pressure(self) -> float:
        return self.left_seat_total + self.right_seat_total

    @property
    def front_seat_total(self) -> float:
        return self.fl + self.fr

    @property
    def total_back_pressure(self) -> float:
        return self.back_upper + self.back_lower

    @property
    def back_mean(self) -> float:
        return 0.5 * self.total_back_pressure


@dataclass(frozen=True)
class PressureFeatures:
    """Kilo bagimsiz fuzyon ve ML siniflandirici icin turetlen oransal basinc metrikleri."""

    seat_occupied: bool
    total_seat_pressure: float
    asymmetry_index: float
    front_back_ratio: float
    back_to_seat_ratio: float
    back_mean: float
    heavy_side: str  # "balanced" | "left" | "right" | "empty"


def _safe_float(value: Any) -> Optional[float]:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _clamp_pct(value: Any, scale_to_pct: float = 1.0) -> float:
    v = _safe_float(value)
    if v is None:
        return 0.0
    scaled = v * scale_to_pct
    return max(0.0, min(100.0, scaled))


def _resolve_scale(raw_values: Sequence[Any], unit: Optional[str] = None) -> float:
    """unit alani veya maksimum ham ADC buyuklugune gore [0, 100] olcegini belirler."""
    u = (unit or "").strip().lower()
    if u == "adc10":
        return 100.0 / 1023.0
    if u in ("adc", "adc12"):
        return 100.0 / 4095.0
    if u == "pct":
        return 1.0

    nums = [v for v in (_safe_float(x) for x in raw_values) if v is not None]
    max_val = max(nums) if nums else 0.0
    if max_val > 1023.0:
        return 100.0 / 4095.0
    if max_val > 100.0:
        return 100.0 / 1023.0
    return 1.0


def parse_sensor_json(
    raw_line: str,
    now_sec: Optional[float] = None,
    source: str = "serial",
) -> Optional[PressureReading]:
    """Mekatronik UART JSON satirini parse eder. Hem ic-ice hem duz (s1..s4) semayi destekler."""
    text = raw_line.strip()
    if not text:
        return None
    try:
        payload: Dict[str, Any] = json.loads(text)
    except json.JSONDecodeError:
        return None
    if not isinstance(payload, dict):
        return None

    ts = time.monotonic() if now_sec is None else now_sec
    unit = str(payload["unit"]) if "unit" in payload and payload["unit"] is not None else None

    if "seat" in payload and isinstance(payload["seat"], dict):
        seat = payload["seat"]
        back = payload.get("back", {}) if isinstance(payload.get("back"), dict) else {}
        raw_vals = (
            seat.get("fl", 0.0),
            seat.get("fr", 0.0),
            seat.get("rl", 0.0),
            seat.get("rr", 0.0),
            back.get("upper", 0.0),
            back.get("lower", 0.0),
        )
        scale = _resolve_scale(raw_vals, unit=unit)
        return PressureReading(
            fl=_clamp_pct(raw_vals[0], scale),
            fr=_clamp_pct(raw_vals[1], scale),
            rl=_clamp_pct(raw_vals[2], scale),
            rr=_clamp_pct(raw_vals[3], scale),
            back_upper=_clamp_pct(raw_vals[4], scale),
            back_lower=_clamp_pct(raw_vals[5], scale),
            timestamp_sec=ts,
            source=source,
        )

    if any(k in payload for k in ("s1", "s2", "s3", "s4")):
        sirt_1 = payload.get("sirt_1", payload.get("back", 0.0))
        sirt_2 = payload.get("sirt_2", sirt_1)
        raw_vals = (
            payload.get("s1", 0.0),
            payload.get("s2", 0.0),
            payload.get("s3", payload.get("s1", 0.0)),
            payload.get("s4", payload.get("s2", 0.0)),
            sirt_1,
            sirt_2,
        )
        scale = _resolve_scale(raw_vals, unit=unit)
        return PressureReading(
            fl=_clamp_pct(raw_vals[0], scale),
            fr=_clamp_pct(raw_vals[1], scale),
            rl=_clamp_pct(raw_vals[2], scale),
            rr=_clamp_pct(raw_vals[3], scale),
            back_upper=_clamp_pct(raw_vals[4], scale),
            back_lower=_clamp_pct(raw_vals[5], scale),
            timestamp_sec=ts,
            source=source,
        )

    return None


def parse_sensor_line(
    raw_line: str,
    now_sec: Optional[float] = None,
    source: str = "serial",
) -> Optional[PressureReading]:
    """JSON (ic-ice/duz) veya CSV (4 ya da 6 sutun) seri port satirini parse eder."""
    text = raw_line.strip()
    if not text:
        return None
    if text.startswith("{"):
        return parse_sensor_json(text, now_sec=now_sec, source=source)

    parts = [p.strip() for p in text.split(",")]
    if len(parts) not in (4, 6):
        return None

    nums = [_safe_float(p) for p in parts]
    if any(v is None for v in nums):
        return None

    vals = [float(v) for v in nums if v is not None]
    if len(vals) == 4:
        vals.extend([0.0, 0.0])

    scale = _resolve_scale(vals, unit=None)
    ts = time.monotonic() if now_sec is None else now_sec
    return PressureReading(
        fl=_clamp_pct(vals[0], scale),
        fr=_clamp_pct(vals[1], scale),
        rl=_clamp_pct(vals[2], scale),
        rr=_clamp_pct(vals[3], scale),
        back_upper=_clamp_pct(vals[4], scale),
        back_lower=_clamp_pct(vals[5], scale),
        timestamp_sec=ts,
        source=source,
    )


def compute_pressure_features(
    reading: Optional[PressureReading],
    min_occupied_total: float = 15.0,
) -> PressureFeatures:
    """Sifira bolme korumali Asimetri Indeksi, bagil sirt/oturma orani ve dinamik doluluk analizi."""
    if reading is None:
        return PressureFeatures(
            seat_occupied=False,
            total_seat_pressure=0.0,
            asymmetry_index=0.0,
            front_back_ratio=0.5,
            back_to_seat_ratio=0.0,
            back_mean=0.0,
            heavy_side="empty",
        )

    total = reading.total_seat_pressure
    if total < min_occupied_total:
        return PressureFeatures(
            seat_occupied=False,
            total_seat_pressure=total,
            asymmetry_index=0.0,
            front_back_ratio=0.5,
            back_to_seat_ratio=0.0,
            back_mean=reading.back_mean,
            heavy_side="empty",
        )

    left = reading.left_seat_total
    right = reading.right_seat_total
    ai = abs(left - right) / (left + right + EPSILON)
    fbr = reading.front_seat_total / (total + EPSILON)
    back_to_seat = reading.total_back_pressure / (total + EPSILON)

    if ai < 0.12:
        heavy_side = "balanced"
    elif left > right:
        heavy_side = "left"
    else:
        heavy_side = "right"

    return PressureFeatures(
        seat_occupied=True,
        total_seat_pressure=total,
        asymmetry_index=min(1.0, ai),
        front_back_ratio=min(1.0, fbr),
        back_to_seat_ratio=max(0.0, back_to_seat),
        back_mean=reading.back_mean,
        heavy_side=heavy_side,
    )


class PressureSignalProcessor:
    """6 basinc kanali icin bos koltuk darasi (tare) ve kanal bazli EMA yumusatma uygular."""

    CHANNELS = ("fl", "fr", "rl", "rr", "back_upper", "back_lower")

    def __init__(self, ema_alpha: float = 0.35) -> None:
        self.ema_alpha = max(0.01, min(1.0, float(ema_alpha)))
        self._tare_offsets: Dict[str, float] = {k: 0.0 for k in self.CHANNELS}
        self._ema_filters: Dict[str, EMAFilter] = {
            k: EMAFilter(alpha=self.ema_alpha) for k in self.CHANNELS
        }
        self.has_tare = False

    def reset_smoothing(self) -> None:
        for flt in self._ema_filters.values():
            flt.reset()

    def set_tare(self, reading: PressureReading) -> None:
        """Bos koltuktaki minder on-yukunu sifirlama ofseti olarak kaydeder."""
        for ch in self.CHANNELS:
            self._tare_offsets[ch] = max(0.0, float(getattr(reading, ch)))
        self.has_tare = True
        self.reset_smoothing()

    def clear_tare(self) -> None:
        for ch in self.CHANNELS:
            self._tare_offsets[ch] = 0.0
        self.has_tare = False
        self.reset_smoothing()

    def process(self, reading: Optional[PressureReading]) -> Optional[PressureReading]:
        if reading is None:
            return None
        vals: Dict[str, float] = {}
        for ch in self.CHANNELS:
            raw_v = float(getattr(reading, ch))
            tared = max(0.0, min(100.0, raw_v - self._tare_offsets[ch]))
            smoothed = self._ema_filters[ch].update(tared)
            vals[ch] = smoothed if smoothed is not None else tared
        return PressureReading(
            fl=vals["fl"],
            fr=vals["fr"],
            rl=vals["rl"],
            rr=vals["rr"],
            back_upper=vals["back_upper"],
            back_lower=vals["back_lower"],
            timestamp_sec=reading.timestamp_sec,
            source=reading.source,
        )

    def save_tare(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"has_tare": self.has_tare, "offsets": self._tare_offsets}
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def load_tare(self, path: Path) -> bool:
        if not path.exists():
            return False
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return False
        offsets = data.get("offsets") if isinstance(data, dict) else None
        if not isinstance(offsets, dict):
            return False
        for ch in self.CHANNELS:
            self._tare_offsets[ch] = max(0.0, float(offsets.get(ch, 0.0)))
        self.has_tare = bool(data.get("has_tare", any(v > 0.0 for v in self._tare_offsets.values())))
        self.reset_smoothing()
        return self.has_tare


class SerialSensorClient:
    """Mekatronik mikrodenetleyici ile cift yonlu JSON/CSV UART haberlesmesi ve otomatik yeniden baglanti."""

    def __init__(
        self,
        port: str,
        baudrate: int = 115200,
        timeout: float = 0.05,
        reconnect_interval_sec: float = 2.0,
    ) -> None:
        if serial is None:
            raise RuntimeError("pyserial kurulu degil.")
        self.port = port
        self.baudrate = baudrate
        self.timeout = timeout
        self.reconnect_interval_sec = max(0.2, float(reconnect_interval_sec))
        self._conn = serial.Serial(port=port, baudrate=baudrate, timeout=timeout)
        self._last_reading: Optional[PressureReading] = None
        self.connected = True
        self.packet_count = 0
        self.bad_line_count = 0
        self.last_error: Optional[str] = None
        self._last_reconnect_attempt = time.monotonic()

    @property
    def status_text(self) -> str:
        if self.connected:
            return f"Serial:{self.port} ({self.packet_count} pkt)"
        return f"Serial:{self.port} BAGLANTI KOPTU"

    def _try_reconnect(self, now_sec: float) -> None:
        if (now_sec - self._last_reconnect_attempt) < self.reconnect_interval_sec:
            return
        self._last_reconnect_attempt = now_sec
        try:
            self._conn = serial.Serial(port=self.port, baudrate=self.baudrate, timeout=self.timeout)
            self.connected = True
            self.last_error = None
        except (SerialException, OSError) as exc:
            self.connected = False
            self.last_error = str(exc)

    def _mark_disconnected(self, exc: Exception) -> None:
        self.connected = False
        self.last_error = str(exc)
        if self._conn is not None:
            try:
                if self._conn.is_open:
                    self._conn.close()
            except OSError:
                pass
            self._conn = None

    def read_latest(self) -> Optional[PressureReading]:
        now_sec = time.monotonic()
        if not self.connected or self._conn is None:
            self._try_reconnect(now_sec)
            if not self.connected or self._conn is None:
                return self._last_reading

        latest: Optional[PressureReading] = None
        try:
            while self._conn.in_waiting > 0:
                line = self._conn.readline().decode("utf-8", errors="ignore")
                stripped = line.strip()
                if not stripped:
                    continue
                parsed = parse_sensor_line(stripped, now_sec=now_sec, source=f"serial:{self.port}")
                if parsed is not None:
                    latest = parsed
                    self.packet_count += 1
                else:
                    self.bad_line_count += 1
        except (SerialException, OSError) as exc:
            self._mark_disconnected(exc)
            return self._last_reading

        if latest is not None:
            self._last_reading = latest
        return self._last_reading

    def send_command(self, cmd: str, level: int, reason: str, buzzer: bool, vibrate: bool) -> None:
        if not self.connected or self._conn is None:
            return
        packet = json.dumps(
            {
                "cmd": cmd,
                "level": int(level),
                "reason": reason,
                "buzzer": bool(buzzer),
                "vibrate": bool(vibrate),
            }
        )
        try:
            self._conn.write((packet + "\n").encode("utf-8"))
        except (SerialException, OSError) as exc:
            self._mark_disconnected(exc)

    def close(self) -> None:
        self.connected = False
        if self._conn is not None:
            try:
                if self._conn.is_open:
                    self._conn.close()
            except OSError:
                pass
            self._conn = None


class MockSensorProvider:
    """Donanim bagli degilken farkli agirlik ve duruslar icin senaryo ureteci."""

    SCENARIOS = {
        "ideal": (30.0, 30.0, 42.0, 41.0, 22.0, 34.0),
        "hunch": (52.0, 50.0, 18.0, 19.0, 0.0, 2.0),
        "slouch": (46.0, 45.0, 15.0, 16.0, 12.0, 5.0),
        "lean_left": (42.0, 16.0, 55.0, 18.0, 15.0, 20.0),
        "lean_right": (16.0, 42.0, 18.0, 55.0, 15.0, 20.0),
        "text_neck": (31.0, 30.0, 41.0, 41.0, 21.0, 33.0),
        "empty": (0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    }

    def __init__(self, scenario: str = "ideal", weight_scale: float = 1.0) -> None:
        self.set_scenario(scenario)
        self.weight_scale = max(0.1, float(weight_scale))
        self.last_command: Optional[Dict[str, Any]] = None

    def set_scenario(self, scenario: str) -> None:
        if scenario not in self.SCENARIOS:
            raise ValueError(f"Bilinmeyen mock senaryosu: {scenario}")
        self.scenario = scenario

    def set_weight_scale(self, weight_scale: float) -> None:
        self.weight_scale = max(0.1, float(weight_scale))

    def read_latest(self, now_sec: Optional[float] = None) -> PressureReading:
        vals = [v * self.weight_scale for v in self.SCENARIOS[self.scenario]]
        fl, fr, rl, rr, bu, bl = vals
        t = time.monotonic() if now_sec is None else now_sec
        return PressureReading(
            fl=fl,
            fr=fr,
            rl=rl,
            rr=rr,
            back_upper=bu,
            back_lower=bl,
            timestamp_sec=t,
            source=f"mock:{self.scenario} x{self.weight_scale:.2f}",
        )

    def send_command(self, cmd: str, level: int, reason: str, buzzer: bool, vibrate: bool) -> None:
        self.last_command = {
            "cmd": cmd,
            "level": int(level),
            "reason": reason,
            "buzzer": bool(buzzer),
            "vibrate": bool(vibrate),
        }

    def close(self) -> None:
        pass
