"""
全组统一的数据接口契约（Interface Contract）
===========================================
胡世毅（算法）、徐冬晨（数据）、李宇翔（界面）、黎庭安（评测）均基于本文件定义的数据结构协作。
"""

from dataclasses import dataclass, field
from typing import List, Optional, Tuple
import numpy as np


@dataclass
class DetectionResult:
    """阶段 1：2D 目标检测输出（YOLOv8n）"""

    bbox_xyxy: Tuple[float, float, float, float]  # (x1, y1, x2, y2) 像素坐标
    class_id: int
    class_name: str
    confidence: float


@dataclass
class CornerPrediction:
    """阶段 2：8 个边界框角点的 2D 预测输出（BoxDreamer）"""

    corners_2d: np.ndarray        # shape: (8, 2), float32, 像素坐标 (u, v)
    corner_confs: np.ndarray      # shape: (8,), float32, 每个角点的热力图峰值置信度 [0, 1]
    bbox_3d_corners: np.ndarray   # shape: (8, 3), float32, 物体坐标系下的 8 个 3D 角点（米）


@dataclass
class PoseResult:
    """阶段 3：6DoF 位姿解算与时序平滑输出（PnP + Tracker）"""

    R: np.ndarray                 # shape: (3, 3), float32, 旋转矩阵（物体到相机）
    t: np.ndarray                 # shape: (3,), float32, 平移向量 [tx, ty, tz]（米）
    reproj_error_px: float        # 平均重投影误差（像素）
    is_valid: bool                # 是否通过几何合法性与误差校验
    euler_deg: Tuple[float, float, float] = (0.0, 0.0, 0.0)  # (roll, pitch, yaw) 角度
    reject_reason: str = ""       # 若 is_valid=False，说明被拒绝的原因


@dataclass
class AlertEvent:
    """零售业务层告警事件（倾倒、放歪、越界、遮挡异常等）"""

    level: str                    # "INFO" | "WARNING" | "ERROR"
    code: str                     # 如 "TILT_EXCEEDED" / "POSE_INVALID"
    message: str                  # 面向操作员的可读中文提示


@dataclass
class FrameOutput:
    """单帧完整输出：直接供 UI 界面渲染、轨迹回放与评测脚本统计"""

    frame_id: int
    timestamp_sec: float
    detections: List[DetectionResult] = field(default_factory=list)
    poses: List[PoseResult] = field(default_factory=list)
    corners: List[CornerPrediction] = field(default_factory=list)
    alerts: List[AlertEvent] = field(default_factory=list)
    fps: float = 0.0
    infer_ms: float = 0.0
