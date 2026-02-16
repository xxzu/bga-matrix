"""焊点矩阵框检测（YOLO imgsz 640）。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
from ultralytics import YOLO

from loguru import logger

from bga_image_binarray.detection.config_loader import load_models_config, resolve_weights_path
from bga_image_binarray.io.image import load_image


def _get_stage1_config() -> dict[str, Any]:
    cfg = load_models_config()
    return cfg.get("stage1_region") or {}


def detect_bga_regions(
    image: np.ndarray | str | Path,
    *,
    conf_thres: float | None = None,
    iou_thres: float | None = None,
    device: str | None = None,
    vis_output_path: str | Path | None = None,
) -> list[tuple[float, float, float, float]]:
    """
    阶段一：检测焊点矩阵框（xyxy），排除重叠框由 NMS 保证。
    image: 图像数组或路径。
    返回: 列表 [(x1,y1,x2,y2), ...]，图像坐标系。
    """
    config = _get_stage1_config()
    weights = config.get("weights")
    if not weights:
        logger.warning("stage1_region: no weights in config")
        return []
    weights_path = resolve_weights_path(weights)
    if not weights_path.is_file():
        logger.warning("stage1_region: weights file not found: {}", weights_path)
        return []

    logger.info("stage1_region: loading model {}", weights_path)
    model = YOLO(str(weights_path))
    imgsz = int(config.get("imgsz", 640))
    conf = conf_thres if conf_thres is not None else float(config.get("conf_thres", 0.25))
    iou = iou_thres if iou_thres is not None else float(config.get("iou_thres", 0.45))
    nms = config.get("nms", True)

    # 统一使用 numpy 图像做推理与可视化（路径或数组都转为 np.ndarray）
    if isinstance(image, (str, Path)):
        np_img = load_image(image)
        if np_img is None:
            logger.warning("stage1_region: load_image returned None for {}", image)
            return []
    else:
        np_img = image

    results = model.predict(
        np_img,
        imgsz=imgsz,
        conf=conf,
        iou=iou,
        nms=nms,
        device=device or "0",
        verbose=False,
    )

    out: list[tuple[float, float, float, float]] = []
    for r in results:
        if r.boxes is None:
            continue
        for box in r.boxes:
            xyxy = box.xyxy[0]
            x1, y1, x2, y2 = float(xyxy[0]), float(xyxy[1]), float(xyxy[2]), float(xyxy[3])
            out.append((x1, y1, x2, y2))
    logger.info("stage1_region: detected {} region(s)", len(out))
    if out:
        logger.debug("stage1_region: boxes xyxy (first 3) {}", out[:3])

    # 可选：保存阶段一的可视化结果（矩形框画在原图上）
    if vis_output_path is not None and out:
        vis = np_img.copy()
        for (x1, y1, x2, y2) in out:
            pt1 = (int(round(x1)), int(round(y1)))
            pt2 = (int(round(x2)), int(round(y2)))
            cv2.rectangle(vis, pt1, pt2, color=(0, 255, 0), thickness=2)
        out_path = Path(vis_output_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_path), vis)
        logger.info("stage1_region: visualization saved to {}", out_path)

    return out
