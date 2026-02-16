"""焊点坐标检测（YOLO imgsz 1280）及校验逻辑。

实现要点：
- 在阶段一给出的焊点矩阵区域上，直接使用原始彩色图（BGR）进行 YOLO 检测；
- 每个矩阵区域内部采用 N×N 切块（默认 3×3 = 9 块）+ 重叠的策略，对每个 tile 单独做 YOLO 检测；
- 将各 tile 内的检测结果映射回该矩阵区域坐标系，并在 crop 坐标系下做一次全局 NMS 去重；
- 最终得到的点集会做一些基础过滤（例如单点区域过滤），供后续聚类与矩阵解析使用。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
from ultralytics import YOLO

from loguru import logger

from bga_image_binarray.detection.config_loader import load_models_config, resolve_weights_path


def _get_stage2_config() -> dict[str, Any]:
    cfg = load_models_config()
    return cfg.get("stage2_balls") or {}


def _nms_xyxy(dets: np.ndarray, iou_thr: float = 0.5) -> list[int]:
    """
    简单 NMS：输入 dets 为 [N, 6]，格式 [x1, y1, x2, y2, conf, cls]，
    返回保留的索引列表。坐标在同一尺度下（这里是 crop 内坐标）。
    """
    if dets.shape[0] == 0:
        return []

    boxes = dets[:, :4]
    scores = dets[:, 4]

    order = scores.argsort()[::-1]
    keep: list[int] = []

    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break

        xx1 = np.maximum(boxes[i, 0], boxes[order[1:], 0])
        yy1 = np.maximum(boxes[i, 1], boxes[order[1:], 1])
        xx2 = np.minimum(boxes[i, 2], boxes[order[1:], 2])
        yy2 = np.minimum(boxes[i, 3], boxes[order[1:], 3])

        w = np.maximum(0.0, xx2 - xx1)
        h = np.maximum(0.0, yy2 - yy1)
        inter = w * h

        area_i = (boxes[i, 2] - boxes[i, 0]) * (boxes[i, 3] - boxes[i, 1])
        area_others = (boxes[order[1:], 2] - boxes[order[1:], 0]) * (
            boxes[order[1:], 3] - boxes[order[1:], 1]
        )
        union = area_i + area_others - inter
        iou = np.where(union > 0, inter / union, 0.0)

        inds = np.where(iou <= iou_thr)[0]
        order = order[inds + 1]

    return keep


def _crop_image(img: np.ndarray, box: tuple[float, float, float, float]) -> np.ndarray:
    x1, y1, x2, y2 = [int(round(x)) for x in box]
    h, w = img.shape[:2]
    x1, x2 = max(0, x1), min(w, x2)
    y1, y2 = max(0, y1), min(h, y2)
    return img[y1:y2, x1:x2].copy()


def _generate_tiles(
    width: int,
    height: int,
    tile_grid: int,
    overlap_ratio: float,
    offset_x: float = 0.0,
    offset_y: float = 0.0,
) -> list[tuple[int, int, int, int]]:
    """
    生成 N×N 切块的 tile 列表（支持偏移，用于双 pass 检测）。

    Args:
        width: 图像宽度
        height: 图像高度
        tile_grid: N×N 网格数（例如 3 表示 3×3 = 9 块）
        overlap_ratio: 重叠率（0.0 ~ 0.5）
        offset_x: X 方向偏移（相对于 tile 宽度的比例，例如 0.5 表示偏移半个 tile）
        offset_y: Y 方向偏移（相对于 tile 高度的比例）

    Returns:
        tile 列表，每个元素为 (x_start, y_start, x_end, y_end)
    """
    tile_w_base = width / tile_grid
    tile_h_base = height / tile_grid

    ox = int(tile_w_base * overlap_ratio)
    oy = int(tile_h_base * overlap_ratio)

    offset_px_x = int(tile_w_base * offset_x)
    offset_px_y = int(tile_h_base * offset_y)

    tiles: list[tuple[int, int, int, int]] = []
    for row in range(tile_grid):
        for col in range(tile_grid):
            x_start = max(0, int(col * tile_w_base) - (ox if col > 0 else 0) + offset_px_x)
            y_start = max(0, int(row * tile_h_base) - (oy if row > 0 else 0) + offset_px_y)
            x_end = min(width, int((col + 1) * tile_w_base) + (ox if col < tile_grid - 1 else 0) + offset_px_x)
            y_end = min(height, int((row + 1) * tile_h_base) + (oy if row < tile_grid - 1 else 0) + offset_px_y)
            tiles.append((x_start, y_start, x_end, y_end))
    return tiles


def detect_balls_in_regions(
    image: np.ndarray | str | Path,
    regions: list[tuple[float, float, float, float]],
    *,
    conf_thres: float | None = None,
    iou_thres: float | None = None,
    device: str | None = None,
    min_balls_per_region: int = 2,
    vis_output_path: str | Path | None = None,
    tiles_vis_dir: str | Path | None = None,
) -> list[list[tuple[float, float]]]:
    """
    阶段二：对每个焊点矩阵区域做焊点检测，并校验：
    - 焊点均在区域内
    - 排除单焊点区域
    - 重叠焊点由 NMS 控制
    返回: 每个区域对应一组焊点中心坐标（相对于该区域 crop 的局部坐标），
          无效区域对应空列表，顺序与 regions 一致。
    """
    if not regions:
        return []

    config = _get_stage2_config()
    weights = config.get("weights")
    if not weights:
        logger.warning("stage2_balls: no weights in config")
        return [[] for _ in regions]
    weights_path = resolve_weights_path(weights)
    if not weights_path.is_file():
        logger.warning("stage2_balls: weights file not found: {}", weights_path)
        return [[] for _ in regions]

    logger.info("stage2_balls: loading model {}", weights_path)

    if isinstance(image, (str, Path)):
        from bga_image_binarray.io.image import load_image
        image = load_image(image)
    if image is None or not isinstance(image, np.ndarray):
        return [[] for _ in regions]

    vis_img: np.ndarray | None = image.copy() if vis_output_path is not None else None
    model = YOLO(str(weights_path))
    imgsz = int(config.get("imgsz", 1280))
    conf = conf_thres if conf_thres is not None else float(config.get("conf_thres", 0.25))
    iou = iou_thres if iou_thres is not None else float(config.get("iou_thres", 0.45))
    # tile 合并时的全局 NMS IoU 阈值，与 YOLO 推理的 iou_thres 分开
    # - 推理 iou_thres（iou）：YOLO 模型内部 NMS，去掉对同一目标的冗余预测（可以较低，如 0.2）
    # - merge_nms_iou：跨 tile 全局去重，只去掉不同 tile 对同一颗焊点的重复检测（应较高，如 0.5）
    # 焊点密集排列时，不同焊点之间的框 IoU 可能 > 0.2，如果用推理的低阈值做合并会误删焊点
    merge_nms_iou = float(config.get("merge_nms_iou_thres", 0.5))
    nms = config.get("nms", True)

    result_per_region: list[list[tuple[float, float]]] = []
    # 从配置读取缩边比例（默认每边缩小 2%），避免 stage1 框偏大导致边缘标注文字被误检
    shrink_ratio = float(config.get("region_shrink_ratio", 0.02))

    for idx, (x1, y1, x2, y2) in enumerate(regions):
        # 对区域框做内缩，去掉边缘的标注文字区域（行号、列号、尺寸标注等）
        if shrink_ratio > 0:
            rw = x2 - x1
            rh = y2 - y1
            dx = rw * shrink_ratio
            dy = rh * shrink_ratio
            x1 = x1 + dx
            y1 = y1 + dy
            x2 = x2 - dx
            y2 = y2 - dy
            logger.debug(
                "stage2_balls: region {} shrunk by {:.1%} -> ({:.0f},{:.0f},{:.0f},{:.0f})",
                idx, shrink_ratio, x1, y1, x2, y2,
            )

        crop = _crop_image(image, (x1, y1, x2, y2))
        if crop.size == 0:
            logger.debug("stage2_balls: region {} empty crop", idx)
            result_per_region.append([])
            continue

        ch, cw = crop.shape[:2]
        if ch == 0 or cw == 0:
            logger.debug("stage2_balls: region {} zero-size crop", idx)
            result_per_region.append([])
            continue

        # 直接使用原始彩色图（BGR）进行检测
        crop_for_detect = crop

        # 从配置读取切块参数（默认 3×3，重叠率 15%）
        tile_grid = int(config.get("tile_grid", 3))  # N×N 切块，默认 3×3 = 9 块
        overlap_ratio = float(config.get("tile_overlap", 0.15))  # 重叠率，默认 15%

        # 收集所有 tile 上的检测框（已映射到 crop 坐标系），形式 [x1, y1, x2, y2, conf, cls]
        all_dets: list[list[float]] = []

        # 如果需要保存 tile 可视化，为当前 region 创建子目录
        tile_vis_base: Path | None = None
        if tiles_vis_dir is not None:
            tile_vis_base = Path(tiles_vis_dir) / f"region_{idx}"
            tile_vis_base.mkdir(parents=True, exist_ok=True)

        # 生成 N×N 切块列表
        tiles = _generate_tiles(cw, ch, tile_grid, overlap_ratio, offset_x=0.0, offset_y=0.0)
        for tile_idx, (tx1, ty1, tx2, ty2) in enumerate(tiles):
            if tx2 <= tx1 or ty2 <= ty1:
                continue
            tile = crop_for_detect[ty1:ty2, tx1:tx2]
            if tile.size == 0:
                continue

            # 保存 tile 原始图（用于可视化）
            tile_vis = tile.copy() if tile_vis_base is not None else None

            results = model.predict(
                tile,
                imgsz=imgsz,
                conf=conf,
                iou=iou,
                nms=nms,
                device=device or "0",
                verbose=False,
            )
            for r in results:
                if r.boxes is None:
                    continue
                for box in r.boxes:
                    xyxy = box.xyxy[0].cpu().numpy()
                    bx1, by1, bx2, by2 = map(float, xyxy.tolist())
                    # 映射到 crop 内坐标系
                    gx1 = tx1 + bx1
                    gy1 = ty1 + by1
                    gx2 = tx1 + bx2
                    gy2 = ty1 + by2
                    conf_box = float(box.conf.item())
                    cls_box = float(box.cls.item())
                    all_dets.append(
                        [gx1, gy1, gx2, gy2, conf_box, cls_box]
                    )

                    # 在 tile 可视化图上画检测框（tile 内坐标）
                    if tile_vis is not None:
                        pt1 = (int(round(bx1)), int(round(by1)))
                        pt2 = (int(round(bx2)), int(round(by2)))
                        cv2.rectangle(tile_vis, pt1, pt2, color=(0, 255, 0), thickness=2)
                        cx = int(round((bx1 + bx2) / 2.0))
                        cy = int(round((by1 + by2) / 2.0))
                        cv2.circle(tile_vis, (cx, cy), radius=3, color=(0, 0, 255), thickness=-1)

            # 保存当前 tile 的可视化结果
            if tile_vis is not None:
                tile_row = tile_idx // tile_grid
                tile_col = tile_idx % tile_grid
                tile_vis_path = tile_vis_base / f"tile_r{tile_row}_c{tile_col}.jpg"
                cv2.imwrite(str(tile_vis_path), tile_vis)

        if not all_dets:
            logger.debug("stage2_balls: region {} has no detections after tiling", idx)
            result_per_region.append([])
            continue

        # 全局 NMS 去重：使用独立的 merge_nms_iou 阈值（而非推理的 iou_thres）
        dets_np = np.array(all_dets, dtype=np.float32)
        logger.debug(
            "stage2_balls: region {} total detections from tiles: {}",
            idx, dets_np.shape[0],
        )
        keep_inds = _nms_xyxy(dets_np, iou_thr=merge_nms_iou)
        dets_keep = dets_np[keep_inds]
        logger.debug(
            "stage2_balls: region {} after merge NMS (iou_thr={}): {} kept",
            idx, merge_nms_iou, len(keep_inds),
        )

        # 提取中心点，同时记录框宽度用于距离去重
        merged_points: list[tuple[float, float]] = []
        box_widths: list[float] = []
        for x1_box, y1_box, x2_box, y2_box, score_box, cls_box in dets_keep:
            cx = float((x1_box + x2_box) / 2.0)
            cy = float((y1_box + y2_box) / 2.0)
            if 0.0 <= cx <= float(cw) and 0.0 <= cy <= float(ch):
                merged_points.append((cx, cy))
                box_widths.append(float(x2_box - x1_box))

        # 基于中心点距离的二次去重 —— NMS 的补充
        # NMS 基于框 IoU，但轻微位置偏移的重复检测可能因 IoU 不够高而幸存。
        # 使用检测框中位宽度的 dedup_dist_ratio 倍作为合并阈值：
        #   - 重复检测的中心偏移通常 < 半个框宽 → 被合并
        #   - 相邻不同焊点的间距通常 > 1.5 倍框宽 → 被保留
        dedup_dist_ratio = float(config.get("dedup_dist_ratio", 0.8))
        if len(merged_points) > 1 and box_widths:
            median_box_w = float(np.median(box_widths))
            dedup_threshold = median_box_w * dedup_dist_ratio
            pts_arr = np.array(merged_points, dtype=np.float64)
            n_pts = len(pts_arr)
            used = np.zeros(n_pts, dtype=bool)
            deduped: list[tuple[float, float]] = []
            # 计算距离矩阵
            diff = pts_arr[:, None, :] - pts_arr[None, :, :]
            dist_matrix = np.sqrt((diff ** 2).sum(axis=2))
            np.fill_diagonal(dist_matrix, np.inf)
            for i in range(n_pts):
                if used[i]:
                    continue
                close_mask = (dist_matrix[i] < dedup_threshold) & (~used)
                close_mask[i] = True
                group_indices = np.where(close_mask)[0]
                used[group_indices] = True
                avg = pts_arr[group_indices].mean(axis=0)
                deduped.append((float(avg[0]), float(avg[1])))
            logger.debug(
                "stage2_balls: region {} point dedup (threshold={:.1f}, median_box_w={:.1f}): {} -> {}",
                idx, dedup_threshold, median_box_w, len(merged_points), len(deduped),
            )
            merged_points = deduped

        # 排除单焊点区域
        if len(merged_points) < min_balls_per_region:
            logger.debug(
                "stage2_balls: region {} filtered after tiling (balls={} < {})",
                idx,
                len(merged_points),
                min_balls_per_region,
            )
            result_per_region.append([])
            continue

        logger.debug("stage2_balls: region {} -> {} balls (after tiling merge)", idx, len(merged_points))

        # 若需要可视化，将焊点中心画回原图坐标系
        if vis_img is not None:
            for (cx, cy) in merged_points:
                gx = int(round(x1 + cx))
                gy = int(round(y1 + cy))
                cv2.circle(vis_img, (gx, gy), radius=3, color=(0, 0, 255), thickness=-1)

        result_per_region.append(merged_points)

    num_valid = sum(1 for p in result_per_region if p)
    logger.info("stage2_balls: {} region(s) with >= {} balls (total regions {})", num_valid, min_balls_per_region, len(regions))
    # 保存可视化结果
    if vis_img is not None and vis_output_path is not None:
        out_path = Path(vis_output_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_path), vis_img)
        logger.info("stage2_balls: visualization saved to {}", out_path)
    return result_per_region
