"""Stage 2: Remove backgrounds and tightly crop product views using rembg.

Reads images from data/extracted_frames/<product_name>/ and outputs clean,
tightly cropped RGBA PNGs with transparent backgrounds into
data/clean_views/<product_name>/.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Iterable

os.environ.setdefault("U2NET_HOME", str(Path(__file__).resolve().parent.parent / ".u2net"))

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps
from rembg import new_session, remove
from tqdm import tqdm


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


def tight_crop_rgba(
    rgba_img: Image.Image,
    alpha_threshold: int = 10,
    padding_ratio: float = 0.05,
    make_square: bool = False,
    max_size: int = 0,
) -> tuple[Image.Image, bool]:
    """Tightly crop an RGBA image around foreground pixels (alpha > threshold)."""
    rgba = rgba_img.convert("RGBA")
    arr = np.array(rgba)
    alpha = arr[:, :, 3]

    ys, xs = np.where(alpha > alpha_threshold)
    if ys.size == 0 or xs.size == 0:
        return rgba, False

    y_min, y_max = int(ys.min()), int(ys.max()) + 1
    x_min, x_max = int(xs.min()), int(xs.max()) + 1

    bbox_w = x_max - x_min
    bbox_h = y_max - y_min
    pad = int(round(max(bbox_w, bbox_h) * max(0.0, padding_ratio)))

    h, w = alpha.shape
    x0 = max(0, x_min - pad)
    y0 = max(0, y_min - pad)
    x1 = min(w, x_max + pad)
    y1 = min(h, y_max + pad)

    cropped = rgba.crop((x0, y0, x1, y1))

    if make_square:
        cw, ch = cropped.size
        side = max(cw, ch)
        canvas = Image.new("RGBA", (side, side), (0, 0, 0, 0))
        canvas.paste(cropped, ((side - cw) // 2, (side - ch) // 2))
        cropped = canvas

    if max_size > 0 and max(cropped.size) > max_size:
        cropped.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)

    return cropped, True


def iter_product_dirs(in_dir: Path, selected: Iterable[str] | None) -> list[Path]:
    dirs = sorted(p for p in in_dir.iterdir() if p.is_dir())
    if selected:
        selected_set = set(selected)
        dirs = [d for d in dirs if d.name in selected_set]
    return dirs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Stage 2: Remove backgrounds and tightly crop RGBA product views."
    )
    parser.add_argument(
        "--in-dir",
        type=Path,
        default=Path("data/extracted_frames"),
        help="Input directory with extracted frames (default: data/extracted_frames).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("data/clean_views"),
        help="Output directory for clean RGBA PNGs (default: data/clean_views).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="u2net",
        help="rembg model name, e.g. u2net, isnet-general-use, birefnet-general (default: u2net).",
    )
    parser.add_argument(
        "--alpha-threshold",
        type=int,
        default=10,
        help="Alpha threshold (0-255) for tight bounding-box cropping (default: 10).",
    )
    parser.add_argument(
        "--padding",
        type=float,
        default=0.05,
        help="Padding ratio around the tight crop relative to max object side (default: 0.05).",
    )
    parser.add_argument(
        "--alpha-matting",
        action="store_true",
        help="Enable rembg alpha matting for finer edges (slower, helpful for translucent bottles).",
    )
    parser.add_argument(
        "--square",
        action="store_true",
        help="Pad cropped RGBA images onto a transparent square canvas.",
    )
    parser.add_argument(
        "--max-size",
        type=int,
        default=0,
        help="Optional max width/height in pixels after cropping; 0 keeps native resolution (default: 0).",
    )
    parser.add_argument(
        "--device",
        choices=["auto", "cuda", "cpu"],
        default="auto",
        help="Inference device preference (default: auto).",
    )
    parser.add_argument(
        "--gpu-mem-limit-mb",
        type=int,
        default=0,
        help="Optional CUDA arena memory cap in MiB; 0 uses dynamic kSameAsRequested sizing (default: 0).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing output PNGs.",
    )
    parser.add_argument(
        "--products",
        nargs="*",
        default=None,
        help="Optional list of specific product folder names to process.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    if not args.in_dir.exists():
        print(f"ERROR: Input directory not found: {args.in_dir}", file=sys.stderr)
        return 1

    product_dirs = iter_product_dirs(args.in_dir, args.products)
    if not product_dirs:
        print(f"No product subdirectories found in {args.in_dir}.")
        return 0

    if args.device != "cpu" and hasattr(ort, "preload_dlls"):
        try:
            ort.preload_dlls()
        except Exception as exc:
            print(f"Warning: preload_dlls failed ({exc}); falling back if needed.")

    available_providers = ort.get_available_providers()
    preferred_providers: list[object] = []
    if args.device != "cpu" and "CUDAExecutionProvider" in available_providers:
        cuda_opts = {
            "arena_extend_strategy": "kSameAsRequested",
            "cudnn_conv_algo_search": "HEURISTIC",
            "cudnn_conv_use_max_workspace": "0",
            "do_copy_in_default_stream": "1",
        }
        if args.gpu_mem_limit_mb > 0:
            cuda_opts["gpu_mem_limit"] = str(args.gpu_mem_limit_mb * 1024 * 1024)
        preferred_providers.append(("CUDAExecutionProvider", cuda_opts))
    if "CPUExecutionProvider" in available_providers:
        preferred_providers.append("CPUExecutionProvider")

    print(
        f"Initializing rembg session (model='{args.model}', device='{args.device}', "
        f"gpu_mem_limit_mb={args.gpu_mem_limit_mb})..."
    )
    session = new_session(model_name=args.model, providers=preferred_providers or None)
    active_providers = (
        session.inner_session.get_providers()
        if hasattr(session, "inner_session")
        else preferred_providers
    )
    print(f"Active ONNX Runtime providers: {active_providers}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary_rows: list[dict[str, object]] = []

    for prod_dir in product_dirs:
        dst_dir = args.out_dir / prod_dir.name
        dst_dir.mkdir(parents=True, exist_ok=True)

        images = sorted(
            p for p in prod_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS
        )
        processed = 0
        skipped = 0
        empty_masks = 0

        for img_path in tqdm(images, desc=prod_dir.name, unit="img"):
            dst_path = dst_dir / f"{img_path.stem}.png"
            if dst_path.exists() and not args.overwrite:
                skipped += 1
                continue

            with Image.open(img_path) as raw_img:
                rgb_img = ImageOps.exif_transpose(raw_img).convert("RGB")
                cutout = remove(
                    rgb_img,
                    session=session,
                    alpha_matting=args.alpha_matting,
                )
                cropped, has_fg = tight_crop_rgba(
                    cutout,
                    alpha_threshold=args.alpha_threshold,
                    padding_ratio=args.padding,
                    make_square=args.square,
                    max_size=args.max_size,
                )
                if not has_fg:
                    empty_masks += 1
                    continue
                cropped.save(dst_path, format="PNG")
                processed += 1

        summary_rows.append(
            {
                "product": prod_dir.name,
                "processed": processed,
                "skipped": skipped,
                "empty_masks": empty_masks,
                "total_out": len(list(dst_dir.glob("*.png"))),
            }
        )

    print("\n=== Stage 2 Background Removal Summary ===")
    header = f"{'Product':<32} {'Processed':>9} {'Skipped':>8} {'Empty':>7} {'TotalOut':>8}"
    print(header)
    print("-" * len(header))
    for row in summary_rows:
        print(
            f"{row['product']:<32} {row['processed']:>9} {row['skipped']:>8} "
            f"{row['empty_masks']:>7} {row['total_out']:>8}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
