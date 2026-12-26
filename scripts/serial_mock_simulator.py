"""Example helper script that simulates the UART/JSON data stream without the hardware."""

import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.sensor_fusion import MockSensorProvider


def stream_ndjson(cycles: int = 2, interval_sec: float = 0.05) -> None:
    provider = MockSensorProvider("ideal")
    sequence = ["ideal", "text_neck", "hunch", "lean_left", "slouch", "empty"]
    ts_ms = 0
    for _ in range(cycles):
        for sc in sequence:
            provider.set_scenario(sc)
            r = provider.read_latest()
            packet = {
                "ts_ms": ts_ms,
                "seat": {"fl": r.fl, "fr": r.fr, "rl": r.rl, "rr": r.rr},
                "back": {"upper": r.back_upper, "lower": r.back_lower},
                "unit": "pct",
            }
            print(json.dumps(packet), flush=True)
            ts_ms += int(interval_sec * 1000)
            time.sleep(interval_sec)


if __name__ == "__main__":
    stream_ndjson(cycles=1, interval_sec=0.05)
