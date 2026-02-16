"""CLI 入口：解析图像/PDF 为 0/1 矩阵，或启动 FastAPI 服务。"""

import sys
from pathlib import Path

# 从仓库根运行时可找到 src 下的包
if __name__ == "__main__":
    _src = Path(__file__).resolve().parent / "src"
    if _src.is_dir() and str(_src) not in sys.path:
        sys.path.insert(0, str(_src))

if __name__ == "__main__":
    from bga_image_binarray.cli import main
    main()
