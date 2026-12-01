"""
软件界面并行开发入口（李宇翔）
==============================
无需等待算法模型微调完成，直接基于 src/interfaces.py 中的 FrameOutput
开发 PyQt5 / PySide6 桌面端软件：视频播放、3D 框渲染、轨迹曲线、异常告警日志与报告导出。
"""

import numpy as np
from src.interfaces import AlertEvent, DetectionResult, FrameOutput, PoseResult


def generate_mock_frame_output(frame_id: int) -> FrameOutput:
    """生成模拟的单帧输出，用于 UI 界面独立联调"""
    angle = np.sin(frame_id * 0.1) * 35.0
    is_tilted = abs(angle) > 25.0
    pose = PoseResult(
        R=np.eye(3, dtype=np.float32),
        t=np.array([0.05, -0.02, 0.65], dtype=np.float32),
        reproj_error_px=2.3,
        is_valid=True,
        euler_deg=(float(angle), 2.0, 10.0),
    )
    alert = AlertEvent(
        level="ERROR" if is_tilted else "INFO",
        code="TILT_EXCEEDED" if is_tilted else "NORMAL",
        message=f"商品倾斜 {angle:.1f}°" if is_tilted else "摆放正常",
    )
    return FrameOutput(
        frame_id=frame_id,
        timestamp_sec=frame_id / 30.0,
        detections=[DetectionResult((240, 160, 480, 420), 0, "milk_box", 0.94)],
        poses=[pose],
        alerts=[alert],
        fps=28.5,
        infer_ms=19.2,
    )


if __name__ == "__main__":
    sample = generate_mock_frame_output(15)
    print("Mock FrameOutput 示例：", sample)
