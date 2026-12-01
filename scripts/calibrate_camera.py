"""
棋盘格一键相机内参标定脚本（徐冬晨）
====================================
用法：
  1. 准备一张棋盘格标定板（例如内角点 9x6，单格边长 0.025 米），拍摄 15~25 张不同角度照片放到 data/calib/
  2. 运行：
     E:\Anaconda\envs\boxdreamer\python.exe scripts/calibrate_camera.py --images "data/calib/*.jpg" --cols 9 --rows 6 --square-size 0.025
  3. 自动将标定结果写入 configs/camera_default.yaml
"""

import argparse
import glob
from pathlib import Path
import cv2
import numpy as np
import yaml


def main():
    parser = argparse.ArgumentParser(description="Chessboard Camera Calibration")
    parser.add_argument("--images", type=str, required=True, help="标定图片通配符路径，如 data/calib/*.jpg")
    parser.add_argument("--cols", type=int, default=9, help="棋盘格内部角点列数")
    parser.add_argument("--rows", type=int, default=6, help="棋盘格内部角点行数")
    parser.add_argument("--square-size", type=float, default=0.025, help="单格实际边长（米）")
    parser.add_argument("--out", type=str, default="configs/camera_default.yaml", help="输出内参 YAML 路径")
    args = parser.parse_args()

    img_paths = sorted(glob.glob(args.images))
    if not img_paths:
        print(f"[ERROR] 未找到标定图片: {args.images}")
        return

    objp = np.zeros((args.rows * args.cols, 3), np.float32)
    objp[:, :2] = np.mgrid[0:args.cols, 0:args.rows].T.reshape(-1, 2) * args.square_size

    objpoints, imgpoints = [], []
    img_shape = None

    for p in img_paths:
        img = cv2.imdecode(np.fromfile(p, dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        img_shape = gray.shape[::-1]
        ret, corners = cv2.findChessboardCorners(gray, (args.cols, args.rows), None)
        if ret:
            criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
            corners2 = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
            objpoints.append(objp)
            imgpoints.append(corners2)
            print(f"[OK] 检测到角点: {Path(p).name}")
        else:
            print(f"[SKIP] 未检测到角点: {Path(p).name}")

    if len(objpoints) < 5:
        print("[ERROR] 有效标定图少于 5 张，无法完成标定。")
        return

    rms, K, dist, _, _ = cv2.calibrateCamera(objpoints, imgpoints, img_shape, None, None)
    print(f"\n[SUCCESS] 标定完成！有效图片: {len(objpoints)} 张，RMS 重投影误差: {rms:.4f} px")
    print("相机内参矩阵 K:\n", K)

    out_data = {
        "image_width": int(img_shape[0]),
        "image_height": int(img_shape[1]),
        "camera_matrix": K.tolist(),
        "dist_coeffs": dist.reshape(-1).tolist(),
        "rms_reproj_error_px": float(rms),
        "calibrated": True,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        yaml.safe_dump(out_data, f, allow_unicode=True, sort_keys=False)
    print(f"[SAVED] 内参已写入: {args.out}")


if __name__ == "__main__":
    main()
