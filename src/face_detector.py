"""MediaPipe face detection wrapper using MediaPipe Tasks API."""

import os

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from src.config import CROP_PADDING, FACE_DETECTION_CONFIDENCE, FACE_MODEL_PATH, PROJECT_ROOT


class FaceDetector:
    """Detects faces in a frame and returns face region crops."""

    def __init__(self):
        model_path = FACE_MODEL_PATH
        if not os.path.isfile(model_path):
            # Fallback to blaze model
            model_path = os.path.join(PROJECT_ROOT, "models", "blaze_face_short_range.tflite")
        base_options = python.BaseOptions(model_asset_path=model_path)
        options = vision.FaceDetectorOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.IMAGE,
            min_detection_confidence=FACE_DETECTION_CONFIDENCE,
        )
        self._detector = vision.FaceDetector.create_from_options(options)

    def close(self):
        self._detector.close()

    def detect(self, frame: np.ndarray):
        """Detect faces and return list of FaceRegion namedtuples."""
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        results = self._detector.detect(mp_image)

        faces = []
        if results.detections:
            for detection in results.detections:
                face = self._extract_face(frame, detection)
                if face is not None:
                    faces.append(face)
        return faces

    def _extract_face(self, frame, detection):
        h, w, _ = frame.shape
        bbox = detection.bounding_box  # pixel coordinates: origin_x, origin_y, width, height

        cx = bbox.origin_x + bbox.width // 2
        cy = bbox.origin_y + bbox.height // 2
        bw = bbox.width
        bh = bbox.height

        crop_w = int(bw * (1 + 2 * CROP_PADDING))
        crop_h = int(bh * (1 + 2 * CROP_PADDING))
        crop_w = max(crop_w, 10)
        crop_h = max(crop_h, 10)

        x1 = max(0, cx - crop_w // 2)
        y1 = max(0, cy - crop_h // 2)
        x2 = min(w, cx + crop_w // 2)
        y2 = min(h, cy + crop_h // 2)

        face_roi = frame[y1:y2, x1:x2]
        if face_roi.size == 0:
            return None

        return FaceRegion(
            x1=x1, y1=y1, x2=x2, y2=y2,
            crop=face_roi,
        )


class FaceRegion:
    """Bounding box and cropped face region."""
    __slots__ = ("x1", "y1", "x2", "y2", "crop")

    def __init__(self, x1, y1, x2, y2, crop):
        self.x1 = x1
        self.y1 = y1
        self.x2 = x2
        self.y2 = y2
        self.crop = crop
