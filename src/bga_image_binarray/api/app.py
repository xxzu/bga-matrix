"""FastAPI 路由：上传图/PDF → 返回 JSON 矩阵。"""

from __future__ import annotations

import tempfile
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile

from bga_image_binarray import parse_image_to_matrices


def create_app() -> FastAPI:
    app = FastAPI(
        title="BGA Image to Binarray",
        description="Parse BGA solder ball images to 0/1 matrices",
        version="0.1.0",
    )

    @app.post("/parse")
    async def parse(file: UploadFile = File(...)):
        """
        上传一张图像或 PDF，返回焊点 0/1 矩阵列表。
        响应格式: [{ "rows": int, "cols": int, "ball_matrix": [[0|1, ...], ...] }, ...]
        """
        suffix = Path(file.filename or "").suffix.lower()
        allowed = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff", ".tif", ".pdf"}
        if suffix not in allowed:
            raise HTTPException(400, f"Unsupported format. Allowed: {allowed}")

        content = await file.read()
        if not content:
            raise HTTPException(400, "Empty file")

        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(content)
            tmp_path = tmp.name
        try:
            results = parse_image_to_matrices(tmp_path)
            return [r.to_json_friendly() for r in results]
        finally:
            Path(tmp_path).unlink(missing_ok=True)

    @app.get("/health")
    async def health():
        return {"status": "ok"}

    return app


def run_cli() -> None:
    """CLI 启动 FastAPI 服务（uvicorn）。"""
    import uvicorn
    app = create_app()
    uvicorn.run(app, host="0.0.0.0", port=8000)
