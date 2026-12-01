"""
阶段 3：置信度过滤 PnP 解算 + 几何合法性检查 + 时序指数滑动平均平滑
"""

from typing import Optional, Tuple
import cv2
import numpy as np

from src.interfaces import CornerPrediction, PoseResult


def rotation_matrix_to_euler_deg(R: np.ndarray) -> Tuple[float, float, float]:
    """将旋转矩阵转换为欧拉角 (roll, pitch, yaw)，单位：度"""
    sy = float(np.sqrt(R[0, 0] ** 2 + R[1, 0] ** 2))
    singular = sy < 1e-6
    if not singular:
        roll = np.arctan2(R[2, 1], R[2, 2])
        pitch = np.arctan2(-R[2, 0], sy)
        yaw = np.arctan2(R[1, 0], R[0, 0])
    else:
        roll = np.arctan2(-R[1, 2], R[1, 1])
        pitch = np.arctan2(-R[2, 0], sy)
        yaw = 0.0
    return tuple(float(np.degrees(a)) for a in (roll, pitch, yaw))


def project_3d_points(
    points_3d: np.ndarray, R: np.ndarray, t: np.ndarray, K: np.ndarray
) -> np.ndarray:
    """将物体坐标系下的 3D 点投影到 2D 像素平面"""
    rvec, _ = cv2.Rodrigues(R.astype(np.float64))
    proj, _ = cv2.projectPoints(
        points_3d.astype(np.float64),
        rvec,
        t.reshape(3, 1).astype(np.float64),
        K.astype(np.float64),
        None,
    )
    return proj.reshape(-1, 2).astype(np.float32)


class RobustPnPTracker:
    def __init__(
        self,
        camera_matrix: np.ndarray,
        dist_coeffs: Optional[np.ndarray] = None,
        min_corner_conf: float = 0.25,
        max_reproj_error_px: float = 15.0,
        min_depth_m: float = 0.15,
        max_depth_m: float = 3.0,
        ema_alpha: float = 0.35,
    ):
        self.K = camera_matrix.astype(np.float64)
        self.dist = (
            np.zeros(5, dtype=np.float64)
            if dist_coeffs is None
            else np.asarray(dist_coeffs, dtype=np.float64)
        )
        self.min_corner_conf = min_corner_conf
        self.max_reproj_error_px = max_reproj_error_px
        self.min_depth_m = min_depth_m
        self.max_depth_m = max_depth_m
        self.ema_alpha = ema_alpha

        self._prev_R: Optional[np.ndarray] = None
        self._prev_t: Optional[np.ndarray] = None

    def reset(self):
        self._prev_R = None
        self._prev_t = None

    def solve_and_smooth(self, pred: CornerPrediction) -> PoseResult:
        # 1. 按热力图置信度过滤被严重遮挡的角点（PnP 至少需要 4 个点）
        valid_mask = pred.corner_confs >= self.min_corner_conf
        if int(np.sum(valid_mask)) < 4:
            # 退化兜底：取置信度最高的 4 个点
            top4 = np.argsort(pred.corner_confs)[-4:]
            valid_mask = np.zeros_like(valid_mask, dtype=bool)
            valid_mask[top4] = True

        pts_3d = pred.bbox_3d_corners[valid_mask].astype(np.float64)
        pts_2d = pred.corners_2d[valid_mask].astype(np.float64)

        # 2. 多候选 PnP：优先 EPnP（有 >=6 点时用 RANSAC 抗离群点）
        ok, rvec, tvec = cv2.solvePnP(
            pts_3d, pts_2d, self.K, self.dist, flags=cv2.SOLVEPNP_EPNP
        )
        if not ok:
            return PoseResult(
                R=np.eye(3, dtype=np.float32),
                t=np.zeros(3, dtype=np.float32),
                reproj_error_px=999.0,
                is_valid=False,
                reject_reason="PnP求解失败",
            )

        # 用 Levenberg-Marquardt 做非线性微调
        rvec, tvec = cv2.solvePnPRefineLM(pts_3d, pts_2d, self.K, self.dist, rvec, tvec)
        R, _ = cv2.Rodrigues(rvec)
        R = R.astype(np.float32)
        t = tvec.reshape(3).astype(np.float32)

        # 3. 几何合法性检查：深度范围与重投影误差
        proj_2d = project_3d_points(pts_3d, R, t, self.K)
        reproj_err = float(np.mean(np.linalg.norm(proj_2d - pts_2d.astype(np.float32), axis=1)))

        if not (self.min_depth_m <= t[2] <= self.max_depth_m):
            return PoseResult(
                R=R,
                t=t,
                reproj_error_px=reproj_err,
                is_valid=False,
                euler_deg=rotation_matrix_to_euler_deg(R),
                reject_reason=f"深度异常: Z={t[2]:.2f}m 超出 [{self.min_depth_m}, {self.max_depth_m}]m",
            )

        if reproj_err > self.max_reproj_error_px:
            return PoseResult(
                R=R,
                t=t,
                reproj_error_px=reproj_err,
                is_valid=False,
                euler_deg=rotation_matrix_to_euler_deg(R),
                reject_reason=f"重投影误差过大: {reproj_err:.1f}px > {self.max_reproj_error_px}px",
            )

        # 4. 时序平滑（平移线性 EMA + 旋转矩阵 SVD 正交投影 EMA）
        if self._prev_R is not None and self._prev_t is not None:
            a = self.ema_alpha
            t = (1.0 - a) * self._prev_t + a * t
            R_blend = (1.0 - a) * self._prev_R + a * R
            U, _, Vt = np.linalg.svd(R_blend)
            R = (U @ Vt).astype(np.float32)
            if np.linalg.det(R) < 0:
                U[:, -1] *= -1
                R = (U @ Vt).astype(np.float32)

        self._prev_R = R.copy()
        self._prev_t = t.copy()

        return PoseResult(
            R=R,
            t=t,
            reproj_error_px=reproj_err,
            is_valid=True,
            euler_deg=rotation_matrix_to_euler_deg(R),
        )
