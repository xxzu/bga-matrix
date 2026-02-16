"""输出结构：rows, cols, ball_matrix（单/多矩阵统一为列表）。"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any


@dataclass
class BallMatrixResult:
    """
    单个焊点矩阵结果，与 README JSON 一致。
    统一使用 list[BallMatrixResult] 表示单图结果（单矩阵即长度为 1 的列表）。
    """
    rows: int
    cols: int
    ball_matrix: list[list[int]]

    def to_json_friendly(self) -> dict[str, Any]:
        """用于 JSON 序列化。"""
        return asdict(self)


def normalize_result(
    single: BallMatrixResult | None,
    multiple: list[BallMatrixResult] | None,
) -> list[BallMatrixResult]:
    """
    将“单矩阵”或“多矩阵”统一为 list[BallMatrixResult]。
    若 multiple 非空则返回 multiple；否则若 single 非空则返回 [single]；否则 []。
    """
    if multiple is not None and len(multiple) > 0:
        return multiple
    if single is not None:
        return [single]
    return []
