"""
阶段 2：BoxDreamer 角点热力图预测封装
直接对接 E:/challenge-cup/BoxDreamer-main，避免重复复制大体积权重。
"""

import os
import sys
from typing import Optional
import numpy as np
import torch

from src.interfaces import CornerPrediction, DetectionResult


class BoxDreamerEstimator:
    def __init__(
        self,
        boxdreamer_repo: str = "E:/challenge-cup/BoxDreamer-main",
        dust3r_path: str = "E:/challenge-cup/BoxDreamer-main/three/dust3r",
        hf_repo: str = "yyh929/BoxDreamer",
        hf_filename: str = "BoxDreamer-vitb.safetensor",
        device: str = "cuda",
    ):
        self.boxdreamer_repo = boxdreamer_repo
        self.dust3r_path = dust3r_path
        self.hf_repo = hf_repo
        self.hf_filename = hf_filename
        self.device = device if torch.cuda.is_available() else "cpu"
        self.model = None

    def load(self):
        """延迟加载 BoxDreamer 权重（显存占用约 670 MB）"""
        for p in (self.boxdreamer_repo, self.dust3r_path):
            if p not in sys.path and os.path.isdir(p):
                sys.path.insert(0, p)

        import omegaconf
        from huggingface_hub import hf_hub_download
        from safetensors.torch import load_file
        from src.models.BoxDreamerModel import BoxDreamer  # type: ignore
        from src.demo.demo import warp_model  # type: ignore

        cfg_path = os.path.join(self.boxdreamer_repo, "src", "demo", "configs", "model.yaml")
        cfg = omegaconf.OmegaConf.load(cfg_path)
        self.model = BoxDreamer(cfg).to(self.device).eval()

        ckpt_path = hf_hub_download(self.hf_repo, self.hf_filename)
        state = load_file(ckpt_path, device=self.device)
        self.model.load_state_dict(warp_model(state))
        return self

    def predict_corners(
        self,
        frame_bgr: np.ndarray,
        detection: DetectionResult,
        ref_bundle: dict,
    ) -> CornerPrediction:
        """
        TODO（胡世毅 - 阶段 3 核心任务）：
        1. 按 detection.bbox_xyxy 裁剪并归一化查询图；
        2. 拼接 ref_bundle 中的 5 张参考图及其 8 通道参考热力图；
        3. 前向推理得到 (8, H, W) 热力图，提取每个通道的峰值坐标 (8, 2) 与峰值置信度 (8,)；
        4. 返回 CornerPrediction。
        """
        raise NotImplementedError(
            "请先构建商品 5 视角参考包 ref_bundle，再对接 BoxDreamer.forward() 推理。"
        )
