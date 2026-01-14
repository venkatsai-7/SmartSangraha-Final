"""
detection.py: Handles YOLOv8-based person detection and bounding box extraction.
"""
import cv2
import numpy as np
from ultralytics import YOLO
import supervision as sv

class Detector:
    def __init__(self, model_path, conf_threshold=0.35):
        self.model = YOLO(model_path)
        self.model.overrides = {"conf": conf_threshold, "iou": 0.45}
        self.conf_threshold = conf_threshold

    def detect(self, frame):
        results = self.model.predict(frame, classes=[0], conf=self.conf_threshold, verbose=False)
        r = results[0]
        detections = sv.Detections.from_ultralytics(r)
        valid_mask = detections.confidence >= self.conf_threshold
        return detections[valid_mask]
