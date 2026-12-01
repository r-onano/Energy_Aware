"""Unified wrapper for Ultralytics YOLOv5u / YOLOv8 / YOLO11 detectors (COCO-pretrained),
mapping COCO classes to the evaluation ontology."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np
import torch

from .kitti_tracking import COCO_TO_ONT

FAMILIES = {
    "v5u": ["yolov5nu", "yolov5su", "yolov5mu", "yolov5lu"],
    "v8": ["yolov8n", "yolov8s", "yolov8m", "yolov8l"],
    "v11": ["yolo11n", "yolo11s", "yolo11m", "yolo11l"],
}
SIZES = ["n", "s", "m", "l"]
KEEP_COCO = sorted(COCO_TO_ONT)


@dataclass
class Detections:
    boxes: np.ndarray  # (D,4) xyxy original image pixels
    conf: np.ndarray
    cls: np.ndarray    # ontology index

    @staticmethod
    def empty() -> "Detections":
        return Detections(np.zeros((0, 4), np.float32), np.zeros(0, np.float32), np.zeros(0, np.int64))


class Detector:
    def __init__(self, name: str, weights_dir: str = "models/weights", half: bool = False,
                 imgsz: int = 640, conf: float = 0.05, iou: float = 0.6, device: str = "cuda:0",
                 engine_path: str | None = None):
        from ultralytics import YOLO
        self.name = name; self.half = half; self.imgsz = imgsz
        self.conf = conf; self.iou = iou; self.device = device
        path = engine_path or f"{weights_dir}/{name}.pt"
        self.model = YOLO(path, task="detect")
        self.is_engine = engine_path is not None
        if self.is_engine:  # static TensorRT engines were built at the KITTI letterbox shape (E07a)
            self.imgsz = [224, 640]; self.half = False

    def __call__(self, img_bgr: np.ndarray) -> Detections:
        r = self.model.predict(img_bgr, imgsz=self.imgsz, conf=self.conf, iou=self.iou, half=self.half,
                               device=self.device, classes=KEEP_COCO, verbose=False, max_det=100)[0]
        b = r.boxes
        if b is None or len(b) == 0:
            return Detections.empty()
        coco = b.cls.cpu().numpy().astype(int)
        ont = np.array([COCO_TO_ONT[c] for c in coco], np.int64)
        return Detections(b.xyxy.cpu().numpy().astype(np.float32), b.conf.cpu().numpy().astype(np.float32), ont)

    def warmup(self, img_bgr: np.ndarray, n: int = 10):
        for _ in range(n):
            self(img_bgr)
        if torch.cuda.is_available():
            torch.cuda.synchronize()


PRECISIONS = ("fp32", "fp16", "trtfp16", "trtint8")


def make_detector(name: str, precision: str, **kw) -> Detector:
    """precision: fp32 | fp16 (PyTorch) | trtfp16 | trtint8 (TensorRT engines from scripts/e07_export_trt.py)."""
    if precision.startswith("trt"):
        return Detector(name, engine_path=f"models/engines/{name}_{precision[3:]}_224x640.engine", **kw)
    return Detector(name, half=(precision == "fp16"), **kw)
