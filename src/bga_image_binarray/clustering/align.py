"""RANSAC / K-Means 行列聚类与纠偏。"""

from __future__ import annotations

import numpy as np
from sklearn.cluster import KMeans

# ... (rest of code)

def assign_rows_cols(
    points: list[tuple[float, float]],
    *,
    method: str = "ransac",
) -> tuple[list[int], list[int], int, int]:
    """
    将焊点坐标归入行列索引。
    points: 焊点中心坐标 (x, y) 列表（例如 crop 内坐标）。
    method: "kmeans" 或 "ransac"（当前仅实现 kmeans）。
    返回: (row_indices, col_indices, n_rows, n_cols)，
          row_indices[i] 为第 i 个点的行号 (0..n_rows-1)，col_indices 同理。
    """
    if not points:
        return [], [], 0, 0

    arr = np.asarray(points, dtype=np.float64)
    xs = arr[:, 0]
    ys = arr[:, 1]

    if method == "ransac":
        return _assign_ransac(xs, ys)
    return _assign_kmeans(xs, ys)


def _assign_kmeans(
    xs: np.ndarray,
    ys: np.ndarray,
) -> tuple[list[int], list[int], int, int]:
    """K-Means 对 x 聚类为列、对 y 聚类为行。"""
    n = len(xs)
    if n == 0:
        return [], [], 0, 0
    if n == 1:
        return [0], [0], 1, 1

    # 列数、行数用启发式：点数开方附近
    n_approx = int(np.sqrt(n) + 0.5)
    n_cols = max(1, n_approx)
    n_rows = max(1, (n + n_cols - 1) // n_cols)

    km_col = KMeans(n_clusters=n_cols, random_state=42, n_init=10)
    col_labels = km_col.fit_predict(xs.reshape(-1, 1))
    km_row = KMeans(n_clusters=n_rows, random_state=42, n_init=10)
    row_labels = km_row.fit_predict(ys.reshape(-1, 1))

    # 按中心坐标排序，使行列索引与物理顺序一致（上到下、左到右）
    col_centers = km_col.cluster_centers_.ravel()
    row_centers = km_row.cluster_centers_.ravel()
    col_order = np.argsort(col_centers)
    row_order = np.argsort(row_centers)
    col_map = {old: new for new, old in enumerate(col_order)}
    row_map = {old: new for new, old in enumerate(row_order)}

    row_indices = [int(row_map[r]) for r in row_labels]
    col_indices = [int(col_map[c]) for c in col_labels]
    n_r = len(row_centers)
    n_c = len(col_centers)
    return row_indices, col_indices, n_r, n_c


# ---------------------------------------------------------------------------
# 改进后的 RANSAC 行列分配：正确保留中间空行/空列
# ---------------------------------------------------------------------------

def _group_1d(vals_sorted: np.ndarray, gap_threshold: float) -> list[list[int]]:
    """
    将一维排序值按间隔分组。

    vals_sorted: 已排序的一维坐标数组。
    gap_threshold: 间隔超过此值则开始新组。
    返回: 每组包含在 vals_sorted 中的索引列表 [[idx, ...], ...]。
    """
    groups: list[list[int]] = [[0]]
    for i in range(1, len(vals_sorted)):
        if vals_sorted[i] - vals_sorted[i - 1] > gap_threshold:
            groups.append([])
        groups[-1].append(i)
    return groups


def _estimate_pitch(centers: np.ndarray) -> float:
    """
    从聚类中心数组估算网格间距（pitch）。

    使用相邻中心间距的中位数作为"一个网格间距"。
    """
    if len(centers) <= 1:
        return 1.0
    diffs = np.diff(centers)
    # 过滤掉极小值（不太可能是真实间距）
    valid = diffs[diffs > 1e-6]
    if len(valid) == 0:
        return 1.0
    # 取中位数作为最稳健的 pitch 估计
    return float(np.median(valid))


def _assign_axis(
    coords: np.ndarray,
) -> tuple[np.ndarray, int]:
    """
    对一条轴（x 或 y）的坐标进行行/列分配。
    """
    n = len(coords)
    if n == 0:
        return np.array([], dtype=int), 0
    if n == 1:
        return np.array([0], dtype=int), 1

    order = np.argsort(coords)
    sorted_vals = coords[order]

    # ------ 步骤 1: 确定分组阈值 (KMeans 自适应) ------
    diffs = np.diff(sorted_vals)
    valid_diffs = diffs[diffs > 1e-6]
    
    # 默认回退值
    group_thr = float(np.median(valid_diffs)) * 0.5 if len(valid_diffs) > 0 else 1.0

    if len(valid_diffs) >= 3:
        try:
            # 尝试将差值分为两类（抖动 vs 间距）
            km = KMeans(n_clusters=2, random_state=42, n_init=3)
            km.fit(valid_diffs.reshape(-1, 1))
            centers = np.sort(km.cluster_centers_.flatten())
            
            ratio = centers[1] / max(centers[0], 1e-9)
            abs_diff = centers[1] - centers[0]
            
            if ratio > 5.0 and abs_diff > 2.0:
                # 典型的双峰分布：小中心是抖动，大中心是 pitch
                # 阈值取 小中心 + (差值 * 0.3) 以安全区分
                group_thr = centers[0] + (abs_diff * 0.3)
            else:
                # 单峰分布（或差异不明显）：可能全是间距，也可能全是抖动
                mean_diff = np.mean(valid_diffs)
                if mean_diff > 5.0:
                     # 全是间距 -> 阈值设为 pitch * 0.5
                    group_thr = mean_diff * 0.5
                else:
                    # 全是微小抖动 -> 视为同一组，阈值设大一点
                    group_thr = np.max(valid_diffs) * 1.2
        except Exception:
            pass # Use default

    # ------ 步骤 2: 粗分组 ------
    groups = _group_1d(sorted_vals, group_thr)

    # ------ 步骤 3: 边缘组过滤 ------
    # 若最外层的组（首/末）点数远小于中间组的中位数，且与邻组间距偏大，可能是误检文字。
    # 这里保持 0.4 / 1.3 的原始阈值
    if len(groups) >= 3:
        group_sizes = [len(g) for g in groups]
        median_size = float(np.median(group_sizes))
        temp_centers = [float(np.mean(sorted_vals[g])) for g in groups]
        inter_gaps = [temp_centers[i+1] - temp_centers[i] for i in range(len(temp_centers)-1)]
        median_gap = float(np.median(inter_gaps)) if inter_gaps else 0.0

        # 检查首组
        while len(groups) >= 3:
            first_size = len(groups[0])
            first_gap = temp_centers[1] - temp_centers[0]
            if first_size < median_size * 0.4 and first_gap > median_gap * 1.3:
                groups = groups[1:]
                temp_centers = temp_centers[1:]
                inter_gaps = inter_gaps[1:] if len(inter_gaps) > 1 else []
            else:
                break

        # 检查末组
        while len(groups) >= 3:
            last_size = len(groups[-1])
            last_gap = temp_centers[-1] - temp_centers[-2]
            if last_size < median_size * 0.4 and last_gap > median_gap * 1.3:
                groups = groups[:-1]
                temp_centers = temp_centers[:-1]
                inter_gaps = inter_gaps[:-1] if inter_gaps else []
            else:
                break

    if not groups:
        return np.full(n, -1, dtype=int), 0

    # ------ 步骤 4: 求 pitch 与分配索引 (增量模式) ------
    centers = np.array([float(np.mean(sorted_vals[g])) for g in groups])
    pitch = _estimate_pitch(centers)

    # 使用增量方式分配索引，支持自动合并过近的行/列
    indices = [0]
    for i in range(1, len(centers)):
        gap = centers[i] - centers[i-1]
        step = int(round(gap / pitch))
        indices.append(indices[-1] + step)
    
    group_indices = np.array(indices, dtype=int)
    
    # ------ 步骤 5: 映射回原数组 ------
    # 初始化为 -1 (被过滤点)
    ids = np.full(n, -1, dtype=int)
    for gidx, member_indices in enumerate(groups):
        for mi in member_indices:
            ids[order[mi]] = group_indices[gidx]

    n_total = int(group_indices[-1]) + 1 if len(group_indices) > 0 else 0
    return ids, n_total


def _assign_ransac(
    xs: np.ndarray,
    ys: np.ndarray,
) -> tuple[list[int], list[int], int, int]:
    """
    按 x/y 排序与间隔分列、分行，能正确保留中间空行/空列。
    """
    n = len(xs)
    if n == 0:
        return [], [], 0, 0
    if n == 1:
        return [0], [0], 1, 1

    col_ids, n_cols = _assign_axis(xs)
    row_ids, n_rows = _assign_axis(ys)

    return row_ids.tolist(), col_ids.tolist(), n_rows, n_cols
