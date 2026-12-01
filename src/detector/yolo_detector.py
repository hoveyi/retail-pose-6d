"""阶段 1：YOLOv8n 目标检测封装"""

from typing import List, Optional, Union
import numpy as np
import torch
from ultralytics import YOLO

from src.interfaces import DetectionResult


class YOLODetector:
    def __init__(
        self,
        weights: str = "yolov8n.pt",
        conf_threshold: float = 0.35,
        imgsz: int = 640,
        device: Union[int, str] = 0,
    ):
        self.conf_threshold = conf_threshold
        self.imgsz = imgsz
        self.device = device if (device == "cpu" or torch.cuda.is_available()) else "cpu"
        self.model = YOLO(weights)

    def detect(
        self,
        frame_bgr: np.ndarray,
        target_classes: Optional[List[int]] = None,
    ) -> List[DetectionResult]:
        results = self.model.predict(
            frame_bgr,
            imgsz=self.imgsz,
            conf=self.conf_threshold,
            classes=target_classes,
            device=self.device,
            verbose=False,
        )
        res = results[0]
        detections: List[DetectionResult] = []
        if res.boxes is None:
            return detections

        names = res.names
        for box in res.boxes:
            x1, y1, x2, y2 = box.xyxy[0].detach().cpu().numpy().tolist()
            cls_id = int(box.cls[0].item())
            conf = float(box.conf[0].item())
            detections.append(
                DetectionResult(
                    bbox_xyxy=(x1, y1, x2, y2),
                    class_id=cls_id,
                    class_name=str(names.get(cls_id, cls_id)),
                    confidence=conf,
                )
            )
        return detections
