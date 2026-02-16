"""图像加载（支持 PDF 转图等）。"""

from __future__ import annotations

from pathlib import Path
from typing import Union

import cv2
import numpy as np
from loguru import logger


def load_image(
    source: Union[str, Path, np.ndarray],
) -> np.ndarray | None:
    """
    加载图像为 BGR numpy 数组。
    - 若为 ndarray，直接返回（复制一份避免被修改）。
    - 若为路径：支持常见图像格式；若为 .pdf 且安装了 pdf 可选依赖则转第一页为图。
    """
    if isinstance(source, np.ndarray):
        logger.debug("load_image: ndarray shape {}", source.shape)
        return source.copy()

    path = Path(source) if isinstance(source, str) else source
    if not path.exists():
        logger.warning("load_image: path not found {}", path)
        return None

    suf = path.suffix.lower()
    if suf == ".pdf":
        try:
            import pdf2image
            pages = pdf2image.convert_from_path(str(path), first_page=1, last_page=1)
            if not pages:
                logger.warning("load_image: PDF produced no pages {}", path)
                return None
            out = cv2.cvtColor(np.asarray(pages[0]), cv2.COLOR_RGB2BGR)
            logger.info("load_image: PDF {} -> shape {}", path, out.shape)
            return out
        except Exception as e:
            logger.warning("load_image: PDF failed {} - {}", path, e)
            return None

    img = cv2.imread(str(path))
    if img is None:
        logger.warning("load_image: cv2.imread failed {}", path)
        return None
    logger.info("load_image: {} -> shape {}", path, img.shape)
    return img
