"""Live pressure-sensor test, port scan and ALERT/CLEAR check."""

import argparse
from pathlib import Path
import sys
import time

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.sensor_fusion import (
    MockSensorProvider,
    PressureSignalProcessor,
    SerialSensorClient,
    compute_pressure_features,
    find_serial_port,
)

try:
    from serial.tools import list_ports
except ImportError:  # pragma: no cover
    list_ports = None


def list_available_ports() -> list[str]:
    if list_ports is None:
        return []
    out = []
    for p in list_ports.comports():
        out.append(f"{p.device} ({p.description or 'unknown'})")
    return out


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Pressure sensor live monitor and test tool")
    parser.add_argument("--port", type=str, default="auto", help="Serial port ('auto' or e.g. COM3)")
    parser.add_argument("--baudrate", type=int, default=115200, help="UART baud rate (default: 115200)")
    parser.add_argument("--mock", action="store_true", help="Test with MockSensorProvider instead of a real board")
    parser.add_argument("--cycles", type=int, default=0, help="Number of read cycles (0 = until Ctrl+C)")
    parser.add_argument(
        "--test-alert",
        action="store_true",
        help="Send a 1 s ALERT to the board or mock, then CLEAR",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    ports = list_available_ports()
    print("=== Available serial ports ===")
    if ports:
        for item in ports:
            print(f" - {item}")
    else:
        print(" - No serial port found.")

    client = None
    mode = "mock"
    if not args.mock:
        chosen = find_serial_port() if args.port.lower() == "auto" else args.port
        if chosen:
            try:
                client = SerialSensorClient(port=chosen, baudrate=args.baudrate)
                mode = f"serial:{chosen}"
                print(f"\n[CONNECTED] {chosen} @ {args.baudrate} bps")
            except Exception as exc:
                if args.port.lower() != "auto":
                    print(f"[ERROR] could not open {chosen}: {exc}")
                    return 1
                print(f"\n[WARNING] could not open {chosen} ({exc}), switching to mock mode.")
        else:
            print("\n[INFO] No sensor port found; testing with MockSensorProvider.")

    if client is None:
        client = MockSensorProvider("ideal")
        mode = "mock"

    proc = PressureSignalProcessor(ema_alpha=0.35)
    t_start = time.monotonic()
    samples = 0
    mock_seq = ("ideal", "hunch", "lean_left", "slouch")

    try:
        if args.test_alert:
            print("\n[ALERT TEST] sending ALERT (vibration + buzzer)...")
            client.send_command("ALERT", 2, "SENSOR_TEST", buzzer=True, vibrate=True)
            time.sleep(0.25 if args.mock else 1.0)
            client.send_command("CLEAR", 0, "OK", buzzer=False, vibrate=False)
            print("[ALERT TEST] CLEAR sent.")

        print(f"\n=== Pressure telemetry ({mode}) ===")
        max_cycles = args.cycles if args.cycles > 0 else (10 if args.mock and args.cycles == 0 else 0)
        idx_cycle = 0
        while max_cycles == 0 or idx_cycle < max_cycles:
            if isinstance(client, MockSensorProvider):
                client.set_scenario(mock_seq[idx_cycle % len(mock_seq)])
            raw = client.read_latest()
            reading = proc.process(raw)
            if reading is not None:
                samples += 1
                feats = compute_pressure_features(reading)
                elapsed = max(1e-3, time.monotonic() - t_start)
                pkt_hz = (
                    client.packet_count / elapsed
                    if isinstance(client, SerialSensorClient)
                    else samples / elapsed
                )
                bad_cnt = client.bad_line_count if isinstance(client, SerialSensorClient) else 0
                print(
                    f"[{idx_cycle + 1:03d}] FL:{reading.fl:5.1f} FR:{reading.fr:5.1f} "
                    f"RL:{reading.rl:5.1f} RR:{reading.rr:5.1f} | "
                    f"BU:{reading.back_upper:5.1f} BL:{reading.back_lower:5.1f} | "
                    f"AI:{feats.asymmetry_index:.2f} Back/Seat:{feats.back_to_seat_ratio:.2f} "
                    f"FBR:{feats.front_back_ratio:.2f} ({'OCCUPIED' if feats.seat_occupied else 'EMPTY'}) | "
                    f"Rate:{pkt_hz:4.1f} Hz | Bad:{bad_cnt}"
                )
            else:
                print(f"[{idx_cycle + 1:03d}] Waiting for data...")
            idx_cycle += 1
            time.sleep(0.10 if args.mock else 0.20)
    except KeyboardInterrupt:
        print("\nStopped by user.")
    finally:
        client.close()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
