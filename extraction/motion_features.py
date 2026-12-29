from __future__ import annotations

from typing import Dict, Iterable, List

import cv2
import numpy as np

from datasets.base import Frames


def _indices(connections: Iterable) -> List[int]:
    return sorted({index for edge in connections for index in edge})


class _Tracker:
    def __init__(self, detector: object, mesh: object, regions: List[List[int]]) -> None:
        self.detector, self.mesh, self.regions = detector, mesh, regions
        self.luminance = self.keypoints = None
        self.pixel_count = 0.0

    def step(self, frame: np.ndarray) -> tuple:
        height, width = frame.shape[:2]
        luminance = cv2.cvtColor(frame, cv2.COLOR_RGB2YCrCb)[:, :, 0].astype(np.float32)
        ti = 0.0 if self.luminance is None else float(np.std(luminance - self.luminance))
        self.luminance = luminance
        fmx = fmy = 0.0
        found = self.detector.process(frame)
        if found.detections:
            relative = found.detections[0].location_data.relative_keypoints
            points = np.array([[p.x * width, p.y * height] for p in relative])
            if self.keypoints is not None:
                shift = np.abs(points - self.keypoints)
                fmx, fmy = shift[:, 0].mean(), shift[:, 1].mean()
            self.keypoints = points
        self.pixel_count = self._face_pixels(frame, self.pixel_count)
        return ti, fmx, fmy, self.pixel_count

    def _face_pixels(self, frame: np.ndarray, previous: float) -> float:
        height, width = frame.shape[:2]
        found = self.mesh.process(frame)
        if not found.multi_face_landmarks:
            return previous
        landmarks = found.multi_face_landmarks[0].landmark
        points = np.array([[p.x * width, p.y * height] for p in landmarks]).astype(np.int32)
        mask = np.zeros((height, width), np.uint8)
        oval, *holes = self.regions
        cv2.fillConvexPoly(mask, cv2.convexHull(points[oval]), 1)
        for hole in holes:
            cv2.fillConvexPoly(mask, cv2.convexHull(points[hole]), 0)
        return float(mask.sum())


def motion_features(frames: Frames) -> Dict[str, np.ndarray]:
    import mediapipe as mp

    face_mesh = mp.solutions.face_mesh
    regions = [
        _indices(connections)
        for connections in (
            face_mesh.FACEMESH_FACE_OVAL,
            face_mesh.FACEMESH_LEFT_EYE,
            face_mesh.FACEMESH_RIGHT_EYE,
            face_mesh.FACEMESH_LIPS,
        )
    ]
    with (
        mp.solutions.face_detection.FaceDetection(model_selection=0, min_detection_confidence=0.5) as detector,
        face_mesh.FaceMesh(static_image_mode=False, max_num_faces=1, refine_landmarks=False) as mesh,
    ):
        tracker = _Tracker(detector, mesh, regions)
        values = np.array([tracker.step(frame) for frame, _ in frames], dtype=float)
    counts = values[:, 3]
    return {"TI": values[:, 0], "FMx": values[:, 1], "FMy": values[:, 2], "FSM": np.r_[0, np.abs(np.diff(counts))]}
