"""
无人零售业务规则引擎：
基于 6DoF 位姿实时判断商品倾倒、放歪、遮挡异常等状态。
"""

from typing import List
import numpy as np

from src.interfaces import AlertEvent, PoseResult


class RetailMonitor:
    def __init__(self, max_tilt_deg: float = 25.0):
        self.max_tilt_deg = max_tilt_deg

    def check_pose(self, pose: PoseResult, item_name: str = "商品") -> List[AlertEvent]:
        alerts: List[AlertEvent] = []

        if not pose.is_valid:
            alerts.append(
                AlertEvent(
                    level="WARNING",
                    code="POSE_INVALID",
                    message=f"{item_name} 位姿不可靠（{pose.reject_reason}），可能被严重遮挡",
                )
            )
            return alerts

        roll, pitch, _ = pose.euler_deg
        tilt = float(np.hypot(roll, pitch))
        if tilt > self.max_tilt_deg:
            alerts.append(
                AlertEvent(
                    level="ERROR",
                    code="TILT_EXCEEDED",
                    message=f"{item_name} 疑似倾倒/放歪（倾斜角 {tilt:.1f}° > 阈值 {self.max_tilt_deg:.1f}°）",
                )
            )
        else:
            alerts.append(
                AlertEvent(
                    level="INFO",
                    code="NORMAL",
                    message=f"{item_name} 摆放正常（距离 Z={pose.t[2]:.2f}m，倾斜 {tilt:.1f}°）",
                )
            )
        return alerts
