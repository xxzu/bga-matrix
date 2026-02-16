"""行列索引 → 0/1 矩阵与输出格式封装。"""

from __future__ import annotations

from bga_image_binarray.io.schemas import BallMatrixResult


def points_to_ball_matrix(
    row_indices: list[int],
    col_indices: list[int],
    n_rows: int,
    n_cols: int,
) -> BallMatrixResult:
    """
    根据每个焊点的行列索引填充 0/1 矩阵（1 表示该格有焊点）。
    返回 BallMatrixResult(rows, cols, ball_matrix)。
    """
    matrix = [[0] * n_cols for _ in range(n_rows)]
    for r, c in zip(row_indices, col_indices):
        if 0 <= r < n_rows and 0 <= c < n_cols:
            matrix[r][c] = 1
    return BallMatrixResult(rows=n_rows, cols=n_cols, ball_matrix=matrix)
