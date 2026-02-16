"""CLI 入口（供 project.scripts 使用）。

当前提供两类能力：
1. 单文件解析：输入单张图像/PDF，输出 0/1 矩阵（JSON 或终端打印）；
2. 目录批量可视化：输入图像文件夹，对每张图在右下角用红色文字标注解析结果（用于快速测试）。"""

import argparse
import json
import sys
from pathlib import Path

import cv2


def _summarize_matrices_json(data: list[dict]) -> None:
    """在终端打印 JSON 结果的人类可读形式。"""
    if not data:
        print("[]")
        return
    for idx, m in enumerate(data):
        rows = m.get("rows")
        cols = m.get("cols")
        print(f"# matrix {idx}: rows={rows}, cols={cols}")
        print("ball_matrix = [")
        for row in m.get("ball_matrix", []):
            print(f"  {row},")
        print("]")


def _summarize_matrices_text_lines(data: list[dict]) -> list[str]:
    """
    将矩阵结果转换为多行文本：
    - 第一行写尺寸：例如 M0:10x12
    - 后续多行直接画出 0/1 行列式（每行一个 0/1 串）
    """
    if not data:
        return ["no-matrix"]
    lines: list[str] = []
    for idx, m in enumerate(data):
        rows = m.get("rows")
        cols = m.get("cols")
        header = f"M{idx}:{rows}x{cols}"
        lines.append(header)
        matrix = m.get("ball_matrix") or []
        for r in matrix:
            # 例如 "1010110"
            row_str = "".join(str(int(v)) for v in r)
            lines.append(row_str)
    return lines


def _parse_single_file(path: Path, args) -> None:
    """保持原来的单文件解析行为（JSON 或终端打印）。"""
    from bga_image_binarray.log import set_verbose
    from bga_image_binarray import parse_image_to_matrices

    set_verbose(getattr(args, "verbose", False))
    results = parse_image_to_matrices(
        path,
        clustering_method=args.method,
        stage2_vis_path=args.save_vis,
    )
    data = [r.to_json_friendly() for r in results]

    if args.output:
        # 写入文件：保持标准 JSON 结构，方便程序读取
        text = json.dumps(data, ensure_ascii=False)
        args.output.write_text(text, encoding="utf-8")
        print(f"Wrote {len(data)} matrix(es) to {args.output}")
    else:
        # 直接打印到终端：按你期望的格式逐行输出矩阵
        _summarize_matrices_json(data)


def _parse_directory(dir_path: Path, args) -> None:
    """目录模式：
    - 对目录下每张图像，在右下角用红色文字标注解析得到的矩阵（尺寸 + 0/1 行列式），输出到上一层目录的 _parsed_vis 子目录；
    - 同时保存阶段一/阶段二的检测可视化结果，便于排查问题（所有中间文件都放在图像目录的上一层）：
      - 阶段一矩形框：../_stage1_vis/xxx.jpg
      - 阶段二焊点散点：../_stage2_vis/xxx.jpg
      - N×N 切块检测结果：../_tiles_vis/xxx/region_0/tile_r{row}_c{col}.jpg（每个 tile 的检测框可视化，默认 3×3 = 9 块）
    """
    from bga_image_binarray.log import set_verbose
    from bga_image_binarray import parse_image_to_matrices

    set_verbose(getattr(args, "verbose", False))

    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff", ".tif"}
    img_paths = sorted(
        p for p in dir_path.iterdir() if p.is_file() and p.suffix.lower() in exts
    )
    if not img_paths:
        print(f"[parse-dir] no image files found in {dir_path}")
        return

    # 所有中间文件放在图像目录的上一层，避免污染图像目录
    base_output_dir = dir_path.parent
    out_dir = base_output_dir / "_parsed_vis"
    out_dir.mkdir(parents=True, exist_ok=True)
    stage1_dir = base_output_dir / "_stage1_vis"
    stage2_dir = base_output_dir / "_stage2_vis"
    tiles_vis_base_dir = base_output_dir / "_tiles_vis"
    stage1_dir.mkdir(parents=True, exist_ok=True)
    stage2_dir.mkdir(parents=True, exist_ok=True)
    tiles_vis_base_dir.mkdir(parents=True, exist_ok=True)

    print(f"[parse-dir] found {len(img_paths)} image(s) in {dir_path}")
    for idx, img_path in enumerate(img_paths, start=1):
        print(f"[parse-dir] ({idx}/{len(img_paths)}) parsing {img_path.name} ...")
        stage1_vis = stage1_dir / img_path.name
        stage2_vis = stage2_dir / img_path.name
        # 为当前图片创建 tiles_vis 子目录（以图片名命名，不含扩展名）
        tiles_vis_dir = tiles_vis_base_dir / img_path.stem
        results = parse_image_to_matrices(
            img_path,
            clustering_method=args.method,
            stage1_vis_path=stage1_vis,
            stage2_vis_path=stage2_vis,
            tiles_vis_dir=tiles_vis_dir,
        )
        data = [r.to_json_friendly() for r in results]
        summary_lines = _summarize_matrices_text_lines(data)

        img = cv2.imread(str(img_path))
        if img is None:
            print(f"[parse-dir] warning: failed to read image {img_path}, skipped.")
            continue

        h, w = img.shape[:2]
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.7  # 缩小 0.3（从 1.0 调整为 0.7）
        thickness = 2  # 从 1 增加到 2，让文字更粗更清晰
        margin = 10
        line_spacing = 6  # 从 8 调整为 6，配合较小的字体

        # 计算整体文本块尺寸（按最长一行 & 行数估算）
        text_sizes = [
            cv2.getTextSize(line, font, font_scale, thickness)[0]
            for line in summary_lines
        ]
        if not text_sizes:
            out_path = out_dir / img_path.name
            cv2.imwrite(str(out_path), img)
            continue
        max_text_w = max(ts[0] for ts in text_sizes)
        text_h = text_sizes[0][1]
        total_h = len(summary_lines) * (text_h + line_spacing) - line_spacing

        # 让整个文本块贴右下角
        x0 = max(margin, w - max_text_w - margin)
        y0 = max(total_h + margin, h - margin) - (total_h - text_h)

        # 逐行绘制（从上到下）
        y = y0
        for i, line in enumerate(summary_lines):
            # 在右对齐：根据该行宽度调整 x
            (tw, th), _ = cv2.getTextSize(line, font, font_scale, thickness)
            x = max(margin, w - tw - margin)
            cv2.putText(
                img,
                line,
                (x, y),
                font,
                font_scale,
                (0, 0, 255),
                thickness,
                lineType=cv2.LINE_AA,
            )
            y += text_h + line_spacing

        out_path = out_dir / img_path.name
        cv2.imwrite(str(out_path), img)

    print(f"[parse-dir] done. Visualized images saved to: {out_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="BGA image to 0/1 matrix parser")
    sub = parser.add_subparsers(dest="command", help="command")

    parse_p = sub.add_parser(
        "parse",
        help="Parse image/PDF or a directory of images. "
        "File: output JSON or print; Dir: draw result text on images (bottom-right, red).",
    )
    parse_p.add_argument("path", type=Path, help="Image/PDF path or directory path")
    parse_p.add_argument("-o", "--output", type=Path, default=None, help="Write JSON to file (single file mode)")
    parse_p.add_argument("--method", default="ransac", choices=("kmeans", "ransac"), help="Clustering method")
    parse_p.add_argument(
        "--save-vis",
        type=Path,
        default=None,
        help="Save stage2 (ball detection) visualization image to this path (single file mode)",
    )
    parse_p.add_argument("-v", "--verbose", action="store_true", help="Enable debug logs (loguru)")

    serve_p = sub.add_parser("serve", help="Run FastAPI server")
    serve_p.add_argument("--host", default="0.0.0.0", help="Bind host")
    serve_p.add_argument("--port", type=int, default=8000, help="Bind port")

    args = parser.parse_args()

    if args.command == "serve":
        import uvicorn
        from bga_image_binarray.api.app import create_app

        app = create_app()
        uvicorn.run(app, host=args.host, port=args.port)
        return

    if args.command == "parse":
        path = args.path
        if not path.exists():
            print(f"Error: not found: {path}", file=sys.stderr)
            sys.exit(1)

        if path.is_dir():
            _parse_directory(path, args)
        else:
            _parse_single_file(path, args)
        return

    parser.print_help()
    sys.exit(0)
