# Smart Posture Analysis and Ergonomic Alert System

Real-time sitting posture monitoring that combines **pressure sensors on a chair** with **camera-based pose estimation**, and warns the user when poor posture lasts too long.

**ENG401 Interdisciplinary Engineering Design Project · İzmir Kâtip Çelebi University · Team project**

![Office simulation: the user leans forward and the dashboard raises a warning](media/simulation.gif)

*Simulation: the office footage is AI-generated and the dashboard runs on demo sensor data. The hunched section is repeated so the 10-second timer can finish. [MP4 version](media/simulation.mp4)*

| Upright | Leaning forward |
| --- | --- |
| ![Upright posture](media/upright.jpg) | ![Hunched posture](media/hunched.jpg) |

*AI-generated illustrations.*

## Dashboard

![Dashboard running a demo scenario](media/dashboard_demo.png)

*Dashboard in demo mode (simulated pressure data, camera off).*

## Features

- 8-channel FSR406 pressure input (seat and backrest) from an ESP32 over USB serial
- MediaPipe Pose estimation of neck, torso and shoulder angles
- Fusion of pressure and camera data with a rule matrix and a Random Forest classifier
- Five posture classes: balanced, text neck, forward lean, asymmetric, slouched
- Personal calibration, pressure map, timed alerts and CSV logging
- Camera frames are processed in memory and are not saved

## How it works

Pressure sensors send data from the ESP32 over USB, MediaPipe extracts body angles from the camera, and a rule matrix with a Random Forest classifies the posture. Bad posture lasting 10 seconds raises an on-screen warning.

**[Read the full explanation](docs/HOW_IT_WORKS.md):** wiring table, vision model, thresholds and alert logic.

## Run

Tested on Ubuntu 24.04 with Python 3.12.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements_dashboard.txt
python scripts/collect_synthetic_and_benchmark.py   # builds the classifier model
python smart_posture_dashboard.py
```

For live data, flash `firmware/esp32_fsr8/esp32_fsr8.ino` to an ESP32, connect it over USB, then pick the port and press **Connect**. Without hardware, choose a scenario from the **Demo** menu.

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
