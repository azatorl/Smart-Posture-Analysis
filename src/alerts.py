"""Ergonomik uyari yoneticisi, oturum istatistikleri ve mekatronik geri bildirim gonderici."""

from dataclasses import dataclass
from typing import Optional

from .classifier import ClassificationDecision
from .filtering import DurationStatus, TimeWindowTracker


@dataclass
class SessionStats:
    active_sec: float = 0.0
    ok_sec: float = 0.0
    risky_sec: float = 0.0
    bad_sec: float = 0.0
    alert_count: int = 0
    _last_ts: Optional[float] = None

    def update(self, decision: ClassificationDecision, now_sec: float, new_alert_triggered: bool) -> None:
        if self._last_ts is None:
            self._last_ts = now_sec
            return
        dt = max(0.0, min(1.0, now_sec - self._last_ts))
        self._last_ts = now_sec

        if decision.label == "EMPTY":
            return

        self.active_sec += dt
        if decision.severity == 0:
            self.ok_sec += dt
        elif decision.severity == 1:
            self.risky_sec += dt
        else:
            self.bad_sec += dt

        if new_alert_triggered:
            self.alert_count += 1

    @property
    def ergonomic_score_pct(self) -> float:
        if self.active_sec <= 1e-6:
            return 100.0
        # Ideal oturma tam puan, hafif risk yarim puan, kotu durus 0 puan
        weighted = self.ok_sec + 0.5 * self.risky_sec
        return max(0.0, min(100.0, 100.0 * weighted / self.active_sec))


class AlertManager:
    """Ihlal suresini izler ve yalniz durum degisimlerinde donanima komut yollar."""

    def __init__(
        self,
        threshold_sec: float = 10.0,
        grace_period_sec: float = 0.50,
        sensor_sink=None,
        enable_pc_beep: bool = False,
    ) -> None:
        self.tracker = TimeWindowTracker(
            threshold_sec=threshold_sec, grace_period_sec=grace_period_sec
        )
        self.sensor_sink = sensor_sink
        self.enable_pc_beep = enable_pc_beep
        self.stats = SessionStats()
        self._alert_active = False

    def step(self, decision: ClassificationDecision, now_sec: float) -> DurationStatus:
        if decision.label == "EMPTY":
            status = self.tracker.update(is_bad=False, label="OK", now_sec=now_sec)
        else:
            is_bad = decision.severity >= 2
            status = self.tracker.update(is_bad=is_bad, label=decision.label, now_sec=now_sec)

        new_trigger = status.triggered_alert and not self._alert_active

        if status.triggered_alert and not self._alert_active:
            self._alert_active = True
            self._dispatch("ALERT", 2, status.violation_label, buzzer=True, vibrate=True)
            if self.enable_pc_beep:
                self._beep()
        elif not status.triggered_alert and self._alert_active:
            self._alert_active = False
            self._dispatch("CLEAR", 0, "OK", buzzer=False, vibrate=False)

        self.stats.update(decision, now_sec, new_alert_triggered=new_trigger)
        return status

    def _dispatch(self, cmd: str, level: int, reason: str, buzzer: bool, vibrate: bool) -> None:
        if self.sensor_sink is not None and hasattr(self.sensor_sink, "send_command"):
            try:
                self.sensor_sink.send_command(cmd, level, reason, buzzer, vibrate)
            except OSError:
                pass

    @staticmethod
    def _beep() -> None:
        try:
            import winsound
            winsound.Beep(880, 180)
        except Exception:
            pass
