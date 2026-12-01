"""
评测指标模块（黎庭安）
======================
提供 ADD-0.1d、Proj2D@5px、平移/旋转误差以及时序抖动方差计算，用于消融实验表格生成。
"""

from typing import List, Tuple
import numpy as np
from src.pnp_tracker.pose_solver import project_3d_points


def compute_add(
    pts_3d: np.ndarray,
    R_pred: np.ndarray,
    t_pred: np.ndarray,
    R_gt: np.ndarray,
    t_gt: np.ndarray,
) -> float:
    """计算平均三维点距离 ADD（单位与 pts_3d/t 一致，通常为米）"""
    pred_pts = (R_pred @ pts_3d.T).T + t_pred.reshape(1, 3)
    gt_pts = (R_gt @ pts_3d.T).T + t_gt.reshape(1, 3)
    return float(np.mean(np.linalg.norm(pred_pts - gt_pts, axis=1)))


def compute_proj2d_error(
    pts_3d: np.ndarray,
    R_pred: np.ndarray,
    t_pred: np.ndarray,
    R_gt: np.ndarray,
    t_gt: np.ndarray,
    K: np.ndarray,
) -> float:
    """计算 2D 重投影像素误差（Proj2D，常用阈值 5px）"""
    p_pred = project_3d_points(pts_3d, R_pred, t_pred, K)
    p_gt = project_3d_points(pts_3d, R_gt, t_gt, K)
    return float(np.mean(np.linalg.norm(p_pred - p_gt, axis=1)))


def compute_pose_errors(
    R_pred: np.ndarray,
    t_pred: np.ndarray,
    R_gt: np.ndarray,
    t_gt: np.ndarray,
) -> Tuple[float, float]:
    """返回 (旋转误差_度, 平移误差_米)"""
    cos_val = np.clip((np.trace(R_pred.T @ R_gt) - 1.0) / 2.0, -1.0, 1.0)
    rot_err_deg = float(np.degrees(np.arccos(cos_val)))
    trans_err_m = float(np.linalg.norm(t_pred.reshape(3) - t_gt.reshape(3)))
    return rot_err_deg, trans_err_m


def compute_trajectory_jitter(translations: List[np.ndarray]) -> float:
    """计算连续帧平移二阶差分标准差，衡量时序平滑去抖效果（越小越稳）"""
    if len(translations) < 3:
        return 0.0
    arr = np.asarray(translations, dtype=np.float64)
    accel = np.diff(arr, n=2, axis=0)
    return float(np.mean(np.linalg.norm(accel, axis=1)))
