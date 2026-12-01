"""可视化模块：绘制 2D 检测框、3D 立体边界框、三轴坐标系与业务报警 HUD"""

from typing import Tuple
import cv2
import numpy as np

from src.interfaces import FrameOutput
from src.pnp_tracker.pose_solver import project_3d_points

# 3D 立方体 8 个角点的 12 条棱连接关系（底面 0-1-2-3，顶面 4-5-6-7）
BOX_EDGES = [
    (0, 1), (1, 2), (2, 3), (3, 0),
    (4, 5), (5, 6), (6, 7), (7, 4),
    (0, 4), (1, 5), (2, 6), (3, 7),
]


def draw_3d_bbox(
    img: np.ndarray,
    corners_2d: np.ndarray,
    color: Tuple[int, int, int] = (0, 255, 0),
    thickness: int = 2,
) -> np.ndarray:
    pts = corners_2d.astype(int)
    for i, j in BOX_EDGES:
        cv2.line(img, tuple(pts[i]), tuple(pts[j]), color, thickness, cv2.LINE_AA)
    for idx, p in enumerate(pts):
        cv2.circle(img, tuple(p), 3, (0, 255, 255), -1)
    return img


def draw_axes(
    img: np.ndarray, R: np.ndarray, t: np.ndarray, K: np.ndarray, axis_len: float = 0.06
) -> np.ndarray:
    axes_3d = np.array(
        [[0, 0, 0], [axis_len, 0, 0], [0, axis_len, 0], [0, 0, axis_len]],
        dtype=np.float32,
    )
    pts = project_3d_points(axes_3d, R, t, K).astype(int)
    origin = tuple(pts[0])
    cv2.line(img, origin, tuple(pts[1]), (0, 0, 255), 2, cv2.LINE_AA)  # X: 红
    cv2.line(img, origin, tuple(pts[2]), (0, 255, 0), 2, cv2.LINE_AA)  # Y: 绿
    cv2.line(img, origin, tuple(pts[3]), (255, 0, 0), 2, cv2.LINE_AA)  # Z: 蓝
    return img


def render_frame_output(
    frame_bgr: np.ndarray, output: FrameOutput, K: np.ndarray
) -> np.ndarray:
    canvas = frame_bgr.copy()

    # 1. 绘制 2D 检测框
    for det in output.detections:
        x1, y1, x2, y2 = map(int, det.bbox_xyxy)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (255, 200, 0), 2)
        cv2.putText(
            canvas,
            f"{det.class_name} {det.confidence:.2f}",
            (x1, max(20, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 200, 0),
            2,
        )

    # 2. 绘制 3D 边界框与坐标轴
    for corner_pred, pose in zip(output.corners, output.poses):
        if not pose.is_valid:
            continue
        proj_corners = project_3d_points(corner_pred.bbox_3d_corners, pose.R, pose.t, K)
        has_error = any(a.level == "ERROR" for a in output.alerts)
        box_color = (0, 0, 255) if has_error else (0, 255, 0)
        draw_3d_bbox(canvas, proj_corners, color=box_color, thickness=2)
        draw_axes(canvas, pose.R, pose.t, K)

    # 3. 绘制左上角状态栏
    cv2.rectangle(canvas, (10, 10), (520, 82), (0, 0, 0), -1)
    cv2.putText(
        canvas,
        f"Frame #{output.frame_id} | FPS: {output.fps:.1f} | Infer: {output.infer_ms:.1f}ms",
        (20, 36),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (0, 255, 0),
        2,
    )
    status_text = output.alerts[0].code if output.alerts else "READY"
    status_color = (
        (0, 0, 255)
        if any(a.level == "ERROR" for a in output.alerts)
        else (0, 255, 255)
    )
    cv2.putText(
        canvas,
        f"Status: {status_text}",
        (20, 66),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        status_color,
        2,
    )
    return canvas
