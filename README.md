# Smart Posture Analysis and Ergonomic Alert System

Real-time sitting posture monitoring that combines **pressure sensors on a chair** with **camera-based pose estimation**, and warns the user when poor posture lasts too long.

**ENG401 Interdisciplinary Engineering Design Project · İzmir Kâtip Çelebi University · Team project**

![Dashboard running a demo scenario](media/dashboard_demo.png)

*Dashboard in demo mode (simulated pressure data, camera off).*

## Features

- 8-channel FSR406 pressure input (seat and backrest) from an ESP32 over USB serial
- MediaPipe Pose estimation of neck, torso and shoulder angles
- Fusion of pressure and camera data with a rule matrix and a Random Forest classifier
- Five posture classes: balanced, text neck, forward lean, asymmetric, slouched
- Personal calibration, pressure map, timed alerts and CSV logging
- Camera frames are processed in memory and are not saved

## Run

For live data, flash `firmware/esp32_fsr8/esp32_fsr8.ino` to an ESP32 and connect it over USB (115200 baud).

```bash
pip install -r requirements_dashboard.txt
python scripts/collect_synthetic_and_benchmark.py   # builds the classifier model
python smart_posture_dashboard.py
```

No hardware is needed to try it: choose a scenario from the **Demo** menu.

## Structure

| Path | Contents |
| --- | --- |
| `smart_posture_dashboard.py` | PyQt5 dashboard |
| `fusion_engine.py`, `camera_worker.py`, `chair_3d.py` | Fusion, camera thread, chair view |
| `src/` | Geometry, classifier, calibration, filtering, alerts |
| `firmware/` | ESP32 sketch streaming 8 FSR channels as JSON (10 Hz) |
| `tests/` | Unit and integration tests (`pytest`) |

## Limitations

The classifier was trained on **synthetic data**, so no real-world accuracy is claimed.
