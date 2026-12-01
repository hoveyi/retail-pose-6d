# 面向无人零售的无模型单目 6D 商品位姿估计与智能核验系统

基于 **YOLOv8n + BoxDreamer（DINOv2 + BETR）+ 置信度加权 PnP + 时序平滑** 的单目 RGB 实时 6D 位姿估计与零售核验系统。

---

## 1. 目录结构与 4 人分工

```text
retail-pose-6d/
├── configs/                    # 全局配置与相机内参
│   ├── system.yaml             # 路径、推理参数与零售倾倒报警阈值
│   └── camera_default.yaml     # 相机内参（可由 scripts/calibrate_camera.py 生成）
├── src/
│   ├── interfaces.py           # 【核心契约】全组统一的数据结构，修改前需全员同步
│   ├── detector/               # [胡世毅] 阶段1：YOLOv8n 目标检测
│   ├── pose_estimator/         # [胡世毅] 阶段2：BoxDreamer 8角点热力图推理封装
│   ├── pnp_tracker/            # [胡世毅] 阶段3：加权 PnP、重投影异常过滤、时序平滑
│   ├── business/               # [胡世毅/李宇翔] 零售业务层：倾倒/歪斜/越界报警
│   ├── visualization/          # [黎庭安/李宇翔] 3D 框、坐标轴、报警 HUD 绘制
│   └── ui/                     # [李宇翔] PyQt5/PySide6 桌面端交互界面（支持 Mock 并行开发）
├── eval/                       # [黎庭安] 评测脚本：ADD/ADD-S、Proj2D、FPS、抖动方差
├── scripts/
│   ├── calibrate_camera.py     # [徐冬晨] 棋盘格一键相机内参标定
│   └── run_pipeline_mock.py    # 端到端链路自测脚本（无需权重即可验证全流程）
└── data/                       # [徐冬晨] 参考图库、测试视频与输出结果（不提交大文件到 Git）
    ├── references/             # 每个商品 5 张参考图 + 3D 边界框
    ├── videos/                 # 采集的真实测试视频
    └── outputs/                # 导出的演示视频与测试报告
```

---

## 2. 快速开始

### 环境激活（复用已配好的 `boxdreamer` 环境）
```powershell
cd "E:\challenge-cup\retail-pose-6d"
& "E:\Anaconda\envs\boxdreamer\python.exe" scripts/run_pipeline_mock.py
```

### 各成员独立开发入口
* **胡世毅（算法）**：完善 `src/pose_estimator/boxdreamer_wrapper.py` 和 `src/pnp_tracker/pose_solver.py`
* **徐冬晨（数据与标定）**：使用 `scripts/calibrate_camera.py` 标定相机，将商品参考图与视频整理到 `data/`
* **李宇翔（软件界面）**：基于 `src/interfaces.py` 和 `src/ui/app_stub.py` 开发桌面端界面（可用 Mock 数据直接联调）
* **黎庭安（评测与可视化）**：完善 `eval/metrics.py` 与 `src/visualization/drawer.py`，定期输出消融对比图表

---

## 3. Git 协作规范
1. `main` 分支始终保持可运行状态，个人开发在自己分支进行（如 `feat/ui-lyx`、`feat/pnp-hsy`、`feat/eval-lta`）。
2. **禁止提交**大视频（`.mp4`）、模型权重（`.pt/.pth/.safetensor`）和原始数据集到 Git，已在 `.gitignore` 中自动屏蔽。
3. 修改 `src/interfaces.py` 中的字段时，必须提前在群里同步全员。
