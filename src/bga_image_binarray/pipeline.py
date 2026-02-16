"""端到端：图像 → 焊点定位 → 聚类 → 0/1 矩阵列表。"""

from __future__ import annotations

from pathlib import Path
from typing import Union

import numpy as np
from loguru import logger

from bga_image_binarray.clustering import assign_rows_cols, points_to_ball_matrix
from bga_image_binarray.detection import detect_balls_in_regions, detect_bga_regions

from bga_image_binarray.io.image import load_image
from bga_image_binarray.io.schemas import BallMatrixResult


def parse_image_to_matrices(
    path_or_image: Union[str, Path, np.ndarray],
    *,
    clustering_method: str = "ransac",
    device: str | None = None,
    stage1_vis_path: str | Path | None = None,
    stage2_vis_path: str | Path | None = None,
    tiles_vis_dir: str | Path | None = None,
) -> list[BallMatrixResult]:
    """
    将图像或 PDF 中的 BGA 焊点解析为 0/1 矩阵列表。

    流程概述：
    1. 使用阶段一 YOLO 模型检测焊点矩阵区域（stage1_region）；
    2. 对每个矩阵区域，使用阶段二 YOLO 焊点检测模型，在原始彩色图上按
       N×N 切块（默认 3×3 = 9 块）+ 重叠规则切块，对每个 tile 做检测，并在区域内部做全局 NMS 去重；
    3. 将得到的焊点坐标送入聚类与矩阵解析模块，输出 0/1 矩阵。

    - 单图多矩阵时返回多个 BallMatrixResult；
    - 无有效矩阵时返回 []。
    """
    logger.info("parse_image_to_matrices: loading input (path_or_image type: {})", type(path_or_image).__name__)
    image = load_image(path_or_image)
    if image is None:
        logger.warning("parse_image_to_matrices: load_image returned None")
        return []

    regions = detect_bga_regions(
        image,
        device=device,
        vis_output_path=stage1_vis_path,
    )
    logger.info("parse_image_to_matrices: stage1 -> {} region(s)", len(regions))
    if not regions:
        return []

    balls_per_region = detect_balls_in_regions(
        image,
        regions,
        device=device,
        vis_output_path=stage2_vis_path,
        tiles_vis_dir=tiles_vis_dir,
    )
    results: list[BallMatrixResult] = []
    for i, points in enumerate(balls_per_region):
        if not points:
            continue
        row_indices, col_indices, n_rows, n_cols = assign_rows_cols(
            points,
            method=clustering_method,
        )
        if n_rows <= 0 or n_cols <= 0:
            logger.debug("parse_image_to_matrices: region {} skipped (n_rows={}, n_cols={})", i, n_rows, n_cols)
            continue
        results.append(points_to_ball_matrix(row_indices, col_indices, n_rows, n_cols))
        logger.debug("parse_image_to_matrices: region {} -> matrix {}x{}", i, n_rows, n_cols)
    logger.info("parse_image_to_matrices: output {} matrix(es)", len(results))
    return results
