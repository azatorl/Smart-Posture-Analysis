"""MediaPipe PoseLandmarker (Tasks API) sarmalayicisi.

KVKK / Mahremiyet kisiti geregi tum goruntu kareleri yalnizca RAM uzerinde islenir;
disk veya aga hicbir goruntu/video kaydi yapilmaz.
"""

from dataclasses import dataclass
from pathlib import Path
import time
from typing import List, Optional, Sequence
import urllib.request

import cv2
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions, vision
import numpy as np

from .config import MODELS_DIR


DEFAULT_MODEL_FILENAME = "pose_landmarker_lite.task"
DEFAULT_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"
)


@dataclass(frozen=True)
class LandmarkPoint:
    x: float
    y: float
    z: float
    visibility: float


@dataclass(frozen=True)
class PoseDetectionResult:
    detected: bool
    image_landmarks: List[LandmarkPoint]
    world_landmarks: List[LandmarkPoint]
    inference_ms: float


def ensure_pose_model(model_path: Optional[Path] = None) -> Path:
    """Model dosyasi yoksa resmi MediaPipe deposundan indirir."""
    target = model_path or (MODELS_DIR / DEFAULT_MODEL_FILENAME)
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(DEFAULT_MODEL_URL, target)
    return target


def _to_landmark_list(raw_landmarks: Sequence) -> List[LandmarkPoint]:
    points: List[LandmarkPoint] = []
    for lm in raw_landmarks:
        vis = lm.visibility if lm.visibility is not None else (
            lm.presence if lm.presence is not None else 0.0
        )
        points.append(
            LandmarkPoint(
                x=float(lm.x or 0.0),
                y=float(lm.y or 0.0),
                z=float(lm.z or 0.0),
                visibility=float(vis),
            )
        )
    return points


class PoseDetector:
    """CPU uzerinde gercek zamanli 33 eklem noktasi cikarici (VIDEO modu)."""

    def __init__(
        self,
        model_path: Optional[Path] = None,
        min_detection_confidence: float = 0.5,
        min_presence_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
        use_clahe: bool = False,
    ) -> None:
        resolved_model = ensure_pose_model(model_path)
        options = vision.PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(resolved_model)),
            running_mode=vision.RunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=min_detection_confidence,
            min_pose_presence_confidence=min_presence_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self._landmarker = vision.PoseLandmarker.create_from_options(options)
        self._use_clahe = use_clahe
        self._clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)) if use_clahe else None
        self._last_ts_ms = -1

    def _preprocess_to_rgb(self, frame_bgr: np.ndarray) -> np.ndarray:
        if self._clahe is not None:
            lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB)
            l_ch, a_ch, b_ch = cv2.split(lab)
            l_eq = self._clahe.apply(l_ch)
            frame_bgr = cv2.cvtColor(cv2.merge((l_eq, a_ch, b_ch)), cv2.COLOR_LAB2BGR)
        return cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

    def detect(self, frame_bgr: np.ndarray) -> PoseDetectionResult:
        """Tek bir BGR kareyi RAM icinde isler ve 2B + 3B world landmarklari dondurur."""
        t0 = time.perf_counter()
        rgb = np.ascontiguousarray(self._preprocess_to_rgb(frame_bgr))
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        now_ms = int(time.monotonic() * 1000)
        ts_ms = max(self._last_ts_ms + 1, now_ms)
        self._last_ts_ms = ts_ms

        raw_result = self._landmarker.detect_for_video(mp_image, ts_ms)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        if not raw_result.pose_landmarks:
            return PoseDetectionResult(
                detected=False,
                image_landmarks=[],
                world_landmarks=[],
                inference_ms=elapsed_ms,
            )

        img_lms = _to_landmark_list(raw_result.pose_landmarks[0])
        world_lms = (
            _to_landmark_list(raw_result.pose_world_landmarks[0])
            if raw_result.pose_world_landmarks
            else []
        )
        return PoseDetectionResult(
            detected=True,
            image_landmarks=img_lms,
            world_landmarks=world_lms,
            inference_ms=elapsed_ms,
        )

    def close(self) -> None:
        self._landmarker.close()

    def __enter__(self) -> "PoseDetector":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
