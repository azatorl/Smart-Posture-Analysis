# How it works

```mermaid
flowchart LR
    FSR[8 x FSR406] --> ESP[ESP32]
    ESP -->|JSON over USB serial| NORM[Normalisation and pressure features]
    CAM[Camera] --> MP[MediaPipe Pose] --> ANG[Neck, torso, shoulder angles]
    NORM --> FUSE[Rule matrix + Random Forest]
    ANG --> FUSE
    FUSE --> TIMER[Duration timer] --> UI[On-screen alert, score, CSV log]
```

Pressure and camera each work alone. With both, they are fused.

## 1. ESP32 to computer

The sketch [`esp32_fsr8.ino`](../firmware/esp32_fsr8/esp32_fsr8.ino) reads eight FSR406 sensors with 12-bit resolution, averages 8 samples of each in millivolts and prints one JSON line about every 100 ms (115200 baud):

```json
{"S1":738,"S2":741,"S3":2051,"S4":2049,"B1":220,"B2":218,"B3":221,"B4":0}
```

| Sensor | Position | GPIO |
| --- | --- | --- |
| S1 / S2 | Seat rear left / right | 32 / 33 |
| S3 / S4 | Seat front left / right | 34 / 35 |
| B1 / B2 | Backrest upper left / right | 4 / 13 |
| B3 / B4 | Backrest lower left / right | 14 / 27 |

B4 is optional and reads 0 when not fitted. GPIO 4, 13, 14 and 27 are on ADC2, so Wi-Fi stays off.

Data flows one way, from the ESP32 to the computer.

## 2. Pressure processing

1. Each reading is scaled to 0–1 between a low and a high value (default 150–2500 mV; use **Capture low** and **Capture high** to calibrate).
2. The eight sensors are combined into six channels: four seat corners, upper back and lower back, then smoothed (EMA, 0.35).
3. Three weight-independent ratios are computed:

| Feature | Meaning |
| --- | --- |
| Asymmetry index | \|left − right\| / (left + right) on the seat |
| Front ratio | Front seat load / total seat load |
| Back-to-seat ratio | Backrest load / total seat load |

## 3. Vision model

- **Model:** MediaPipe PoseLandmarker (lite), a pretrained network that returns 33 body landmarks for one person. It runs on the CPU and is downloaded on first use. It was not trained by this project.
- **Camera view:** the code estimates whether the camera sees the person from the front, diagonally or from the side. Front and diagonal views use the 3D landmarks; the side view uses image coordinates.
- **Angles:** neck, torso and shoulder tilt are calculated from the ear, shoulder, hip and knee landmarks, then smoothed (EMA, 0.2).
- **Calibration:** sit upright and press **Calibrate pose (3 s)**. Your posture becomes the reference (neck 3°, torso 95°).
- **Privacy:** frames are processed in memory and are not saved.

## 4. Decision

First, fixed thresholds (informed by ISO 11226 and RULA) are checked in this order:

| Condition | Result |
| --- | --- |
| Torso angle below 78° | Forward lean (bad) |
| Torso angle above 118° | Slouched (bad) |
| Neck angle above 24° | Text neck (bad) |
| Asymmetry index above 0.30 | Asymmetric (bad) |
| Shoulder tilt above 13° | Asymmetric (bad) |
| No torso angle, back-to-seat ≤ 0.08 and front ratio ≥ 0.62 | Forward lean (bad) |
| No camera pose, back-to-seat ≥ 0.85 and front ratio ≤ 0.35 | Slouched (bad) |

Milder bands count as **risky**: neck above 14° or below −14°, torso outside 85–110°, asymmetry above 0.20, shoulder tilt above 8°.

If no rule reports bad posture, a **Random Forest** (150 trees, depth 10) checks six features: the three angles and the three pressure ratios. It overrides the rules only when it predicts a bad class with at least 70 % confidence. It is trained on **synthetic data**, so no real-world accuracy is claimed.

## 5. When the system warns

- A warning needs **bad** posture lasting 10 seconds (adjustable with **Alert after**).
- Interruptions shorter than 0.5 s do not reset the timer.
- Risky posture does not trigger a warning; it lowers the session score (good = full, risky = half, bad = none).
- The warning is shown on screen. The dashboard does not drive a buzzer or vibration motor.

## 6. Logging

**Start CSV log** records raw and normalised sensor values, angles, the selected class, class probabilities and the alert state.
