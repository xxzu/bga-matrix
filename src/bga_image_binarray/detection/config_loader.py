"""加载两阶段模型配置（config/models.yaml 或环境变量）。"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml
from loguru import logger


def _project_root() -> Path:
    """包所在仓库根目录（安装后为 site-packages 的上级，回退到 cwd）。"""
    p = Path(__file__).resolve()
    # .../bga_image_binarray/detection/config_loader.py -> .../bga_image_binarray -> ...
    for _ in range(3):
        p = p.parent
    if p.name == "src":
        return p.parent
    # 安装后: .../site-packages/bga_image_binarray
    if p.name == "bga_image_binarray":
        return Path.cwd()
    return Path.cwd()


def get_config_path() -> Path:
    """config/models.yaml 路径。"""
    root = os.environ.get("BGA_PROJECT_ROOT")
    if root:
        return Path(root) / "config" / "models.yaml"
    return _project_root() / "config" / "models.yaml"


def load_models_config() -> dict[str, Any]:
    """加载 models 配置；若文件不存在返回默认 dict。"""
    path = get_config_path()
    logger.debug("config path: {}", path)
    if not path.is_file():
        logger.warning("config file not found, using defaults")
        return {
            "stage1_region": {
                "weights": "bga_model_train/auto_detect_bga/weights/best.pt",
                "imgsz": 640,
                "conf_thres": 0.25,
                "iou_thres": 0.45,
                "nms": True,
            },
            "stage2_balls": {
                "weights": "bga_model_train/BGA/weights/bga_detection/bga_rectangle_v2/weights/best.pt",
                "imgsz": 1280,
                "conf_thres": 0.25,
                "iou_thres": 0.45,
                "nms": True,
            },
        }
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    logger.debug("loaded config from {}", path)
    return data


def resolve_weights_path(relative_path: str) -> Path:
    """将配置中的相对权重路径解析为绝对路径。"""
    root = os.environ.get("BGA_PROJECT_ROOT") or str(_project_root())
    resolved = (Path(root) / relative_path).resolve()
    logger.debug("resolve_weights_path: {} -> {}", relative_path, resolved)
    return resolved
