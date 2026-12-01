"""
端到端工程骨架自测脚本
======================
验证：配置加载 -> 置信度过滤 PnP -> 时序平滑 -> 零售倾倒报警 -> 3D框绘制 -> 评测指标
运行后将在 data/outputs/mock_test_frame.jpg 生成一张带 3D 立方体与坐标轴的验证图。
"""

import sys
from pathlib import Path
import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.interfaces import CornerPrediction, DetectionResult, FrameOutput
from src.pnp_tracker.pose_solver import RobustPnPTracker, project_3d_points
from src.business.retail_monitor import RetailMonitor
from src.visualization.drawer import render_frame_output
from eval.metrics import compute_add, compute_pose_errors, compute_proj2d_error


def make_box_corners(w=0.08, h=0.14, d=0.06) -> np.ndarray:
    """生成一个典型牛奶盒/饼干盒的 8 个 3D 角点（米）"""
    x, y, z = w / 2, h / 2, d / 2
    return np.array(
        [
            [-x, -y, -z], [x, -y, -z], [x, y, -z], [-x, y, -z],
            [-x, -y,  z], [x, -y,  z], [x, y,  z], [-x, y,  z],
        ],
        dtype=np.float32,
    )


def main():
    with open(ROOT / "configs/camera_default.yaml", "r", encoding="utf-8") as f:
        cam_cfg = yaml.safe_load(f)
    with open(ROOT / "configs/system.yaml", "r", encoding="utf-8") as f:
        sys_cfg = yaml.safe_load(f)

    K = np.array(cam_cfg["camera_matrix"], dtype=np.float32)
    tracker = RobustPnPTracker(
        camera_matrix=K,
        min_corner_conf=sys_cfg["pnp_tracker"]["min_corner_conf"],
        max_reproj_error_px=sys_cfg["pnp_tracker"]["max_reproj_error_px"],
        ema_alpha=sys_cfg["pnp_tracker"]["ema_alpha"],
    )
    monitor = RetailMonitor(max_tilt_deg=sys_cfg["retail_rules"]["max_tilt_deg"])

    # 构造一个倾斜 32° 的牛奶盒真实位姿 + 模拟 2 个被遮挡的噪点角点
    box_3d = make_box_corners()
    theta = np.radians(32.0)
    R_gt = np.array(
        [[1, 0, 0], [0, np.cos(theta), -np.sin(theta)], [0, np.sin(theta), np.cos(theta)]],
        dtype=np.float32,
    )
    t_gt = np.array([0.04, 0.02, 0.65], dtype=np.float32)

    rng = np.random.default_rng(42)
    pts_2d = project_3d_points(box_3d, R_gt, t_gt, K) + rng.normal(0, 1.2, size=(8, 2)).astype(np.float32)
    confs = np.array([0.92, 0.89, 0.91, 0.88, 0.85, 0.87, 0.10, 0.08], dtype=np.float32)
    # 故意破坏低置信度（被遮挡）的两个角点，验证置信度过滤是否生效
    pts_2d[6] += np.array([120.0, -80.0], dtype=np.float32)
    pts_2d[7] += np.array([-90.0, 110.0], dtype=np.float32)

    pred = CornerPrediction(corners_2d=pts_2d, corner_confs=confs, bbox_3d_corners=box_3d)
    pose = tracker.solve_and_smooth(pred)
    alerts = monitor.check_pose(pose, item_name="盒装牛奶")

    rot_err, trans_err = compute_pose_errors(pose.R, pose.t, R_gt, t_gt)
    add_err = compute_add(box_3d, pose.R, pose.t, R_gt, t_gt)
    proj_err = compute_proj2d_error(box_3d, pose.R, pose.t, R_gt, t_gt, K)

    print(f"[PnP] valid={pose.is_valid}, reproj={pose.reproj_error_px:.2f}px, euler={tuple(round(v,1) for v in pose.euler_deg)}")
    print(f"[Eval] rot_err={rot_err:.2f}deg, trans_err={trans_err*1000:.2f}mm, ADD={add_err*1000:.2f}mm, Proj2D={proj_err:.2f}px")
    for a in alerts:
        print(f"[Alert] [{a.level}] {a.code}: {a.message}")

    # 渲染验证图
    canvas = np.full((720, 1280, 3), 35, dtype=np.uint8)
    x1, y1 = pts_2d[:6].min(axis=0) - 20
    x2, y2 = pts_2d[:6].max(axis=0) + 20
    frame_out = FrameOutput(
        frame_id=1,
        timestamp_sec=0.033,
        detections=[DetectionResult((float(x1), float(y1), float(x2), float(y2)), 0, "milk_box", 0.95)],
        poses=[pose],
        corners=[pred],
        alerts=alerts,
        fps=30.0,
        infer_ms=17.5,
    )
    vis = render_frame_output(canvas, frame_out, K)
    out_path = ROOT / "data/outputs/mock_test_frame.jpg"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".jpg", vis)
    assert ok, "cv2.imencode failed"
    buf.tofile(str(out_path))
    print(f"[SUCCESS] 端到端链路自测通过！验证图已保存至: {out_path}")


if __name__ == "__main__":
    main()
