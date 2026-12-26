"""Mekatronik basinc sensoru (UART/JSON/CSV) canli test, COM port tarama ve ALERT/CLEAR dogrulama araci."""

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
        out.append(f"{p.device} ({p.description or 'bilinmiyor'})")
    return out


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Basinc Sensoru Canli Izleme ve Test Araci")
    parser.add_argument("--port", type=str, default="auto", help="COM portu ('auto' veya orn. COM3)")
    parser.add_argument("--baudrate", type=int, default=115200, help="UART baud hizi (varsayilan: 115200)")
    parser.add_argument("--mock", action="store_true", help="Gercek kart yerine MockSensorProvider ile test et")
    parser.add_argument("--cycles", type=int, default=0, help="Kac okuma dongusu yapilacagi (0 = Ctrl+C'ye kadar)")
    parser.add_argument(
        "--test-alert",
        action="store_true",
        help="Bagli karta veya mock'a 1 sn ALERT gonderip ardindan CLEAR ile kapat",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    ports = list_available_ports()
    print("=== Mevcut Seri Portlar ===")
    if ports:
        for item in ports:
            print(f" - {item}")
    else:
        print(" - Bagli seri port bulunamadi.")

    client = None
    mode = "mock"
    if not args.mock:
        chosen = find_serial_port() if args.port.lower() == "auto" else args.port
        if chosen:
            try:
                client = SerialSensorClient(port=chosen, baudrate=args.baudrate)
                mode = f"serial:{chosen}"
                print(f"\n[BAGLANDI] {chosen} @ {args.baudrate} bps")
            except Exception as exc:
                if args.port.lower() != "auto":
                    print(f"[HATA] {chosen} acilamadi: {exc}")
                    return 1
                print(f"\n[UYARI] {chosen} acilamadi ({exc}), Mock moduna geciliyor.")
        else:
            print("\n[BILGI] Uygun mekatronik portu bulunamadi; MockSensorProvider ile test ediliyor.")

    if client is None:
        client = MockSensorProvider("ideal")
        mode = "mock"

    proc = PressureSignalProcessor(ema_alpha=0.35)
    t_start = time.monotonic()
    samples = 0
    mock_seq = ("ideal", "hunch", "lean_left", "slouch")

    try:
        if args.test_alert:
            print("\n[UYARI TESTI] ALERT (titreşim + buzzer) gonderiliyor...")
            client.send_command("ALERT", 2, "SENSOR_TEST", buzzer=True, vibrate=True)
            time.sleep(0.25 if args.mock else 1.0)
            client.send_command("CLEAR", 0, "OK", buzzer=False, vibrate=False)
            print("[UYARI TESTI] CLEAR gonderildi.")

        print(f"\n=== Basinc Telemetrisi ({mode}) ===")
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
                    f"AI:{feats.asymmetry_index:.2f} Sirt/Ot:{feats.back_to_seat_ratio:.2f} "
                    f"FBR:{feats.front_back_ratio:.2f} ({'DOLU' if feats.seat_occupied else 'BOS'}) | "
                    f"Hiz:{pkt_hz:4.1f} Hz | Bozuk:{bad_cnt}"
                )
            else:
                print(f"[{idx_cycle + 1:03d}] Veri bekleniyor...")
            idx_cycle += 1
            time.sleep(0.10 if args.mock else 0.20)
    except KeyboardInterrupt:
        print("\nKullanici tarafindan durduruldu.")
    finally:
        client.close()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
