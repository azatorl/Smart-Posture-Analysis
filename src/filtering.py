"""Signal smoothing (EMA) and real-time posture violation duration counter."""

from dataclasses import dataclass
import math
from typing import Optional


class EMAFilter:
    """EMA filter protected against missing frames, staleness and initial conditions."""

    def __init__(self, alpha: float = 0.20, max_stale_frames: int = 10) -> None:
        if not 0.0 < alpha <= 1.0:
            raise ValueError(f"EMA alpha (0, 1] araliginda olmalidir, gelen: {alpha}")
        if max_stale_frames < 0:
            raise ValueError("max_stale_frames negatif olamaz.")
        self.alpha = alpha
        self.max_stale_frames = max_stale_frames
        self._state: Optional[float] = None
        self._missed_frames: int = 0

    @property
    def value(self) -> Optional[float]:
        return self._state

    def reset(self) -> None:
        self._state = None
        self._missed_frames = 0

    def update(self, measurement: Optional[float]) -> Optional[float]:
        """Holds the value for a limited time when the new measurement is None/NaN, then clears the stale state."""
        if measurement is None or not math.isfinite(measurement):
            self._missed_frames += 1
            if self._missed_frames > self.max_stale_frames:
                self._state = None
            return self._state

        self._missed_frames = 0
        if self._state is None:
            self._state = float(measurement)
        else:
            self._state = self.alpha * float(measurement) + (1.0 - self.alpha) * self._state
        return self._state


@dataclass(frozen=True)
class DurationStatus:
    active_violation: bool
    triggered_alert: bool
    elapsed_sec: float
    progress_ratio: float
    violation_label: str


class TimeWindowTracker:
    """FPS-independent duration counter that tolerates short noise (grace period)."""

    def __init__(self, threshold_sec: float = 10.0, grace_period_sec: float = 0.50) -> None:
        if threshold_sec <= 0.0:
            raise ValueError("threshold_sec pozitif olmalidir.")
        if grace_period_sec < 0.0:
            raise ValueError("grace_period_sec negatif olamaz.")
        self.threshold_sec = threshold_sec
        self.grace_period_sec = grace_period_sec
        self._violation_start: Optional[float] = None
        self._last_bad_time: Optional[float] = None
        self._current_label: str = "OK"

    def reset(self) -> None:
        self._violation_start = None
        self._last_bad_time = None
        self._current_label = "OK"

    def update(self, is_bad: bool, label: str, now_sec: float) -> DurationStatus:
        """Updates the violation duration using the given monotonic timestamp."""
        if is_bad:
            if self._violation_start is None:
                self._violation_start = now_sec
            self._last_bad_time = now_sec
            self._current_label = label
            elapsed = max(0.0, now_sec - self._violation_start)
            triggered = elapsed >= self.threshold_sec
            return DurationStatus(
                active_violation=True,
                triggered_alert=triggered,
                elapsed_sec=elapsed,
                progress_ratio=min(1.0, elapsed / self.threshold_sec),
                violation_label=self._current_label,
            )

        # Grace period so that 1-2 noisy frames do not reset the counter immediately
        if self._violation_start is not None and self._last_bad_time is not None:
            since_last_bad = now_sec - self._last_bad_time
            if since_last_bad <= self.grace_period_sec:
                elapsed = max(0.0, now_sec - self._violation_start)
                return DurationStatus(
                    active_violation=True,
                    triggered_alert=elapsed >= self.threshold_sec,
                    elapsed_sec=elapsed,
                    progress_ratio=min(1.0, elapsed / self.threshold_sec),
                    violation_label=self._current_label,
                )

        self.reset()
        return DurationStatus(
            active_violation=False,
            triggered_alert=False,
            elapsed_sec=0.0,
            progress_ratio=0.0,
            violation_label="OK",
        )
