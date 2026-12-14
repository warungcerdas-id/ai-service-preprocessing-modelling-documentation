"""Stage 1: Extract static photos and sharp video keyframes from data/raw/.

Copies/converts static images (including iPhone .HEIC/.HEIF) and extracts
sharp, non-blurry keyframes from panning videos using Laplacian variance
filtering into data/extracted_frames/<product_name>/.

Never modifies, moves, or deletes anything inside data/raw/.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
from PIL import Image, ImageOps
from tqdm import tqdm

try:
    import pillow_heif

    pillow_heif.register_heif_opener()
    HEIF_SUPPORTED = True
except ImportError:
    HEIF_SUPPORTED = False


STANDARD_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
HEIF_IMAGE_EXTS = {".heic", ".heif"}
VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}


def compute_sharpness(bgr_frame: np.ndarray, eval_max_dim: int = 1080) -> float:
    """Compute Laplacian variance sharpness score on a grayscale frame.

    Optionally downscales frames larger than ``eval_max_dim`` before computing
    the variance so scores are comparable across 1080p and 4K videos.
    """
    gray = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape[:2]
    max_side = max(h, w)
    if eval_max_dim > 0 and max_side > eval_max_dim:
        scale = eval_max_dim / float(max_side)
        gray = cv2.resize(
            gray,
            (int(round(w * scale)), int(round(h * scale))),
            interpolation=cv2.INTER_AREA,
        )
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def process_static_image(
    src_path: Path,
    dst_dir: Path,
    heif_format: str = "jpg",
    jpg_quality: int = 95,
    overwrite: bool = False,
) -> tuple[bool, str]:
    """Copy a standard image or convert a HEIC/HEIF image into dst_dir."""
    ext = src_path.suffix.lower()

    if ext in STANDARD_IMAGE_EXTS:
        dst_path = dst_dir / src_path.name
        if dst_path.exists() and not overwrite:
            return False, "skipped"
        shutil.copy2(src_path, dst_path)
        return True, "copied"

    if ext in HEIF_IMAGE_EXTS:
        if not HEIF_SUPPORTED:
            raise RuntimeError(
                f"Cannot read {src_path.name}: install 'pillow-heif' to process HEIC/HEIF images."
            )
        target_ext = ".png" if heif_format.lower() == "png" else ".jpg"
        dst_path = dst_dir / f"{src_path.stem}{target_ext}"
        if dst_path.exists() and not overwrite:
            return False, "skipped"

        with Image.open(src_path) as img:
            img = ImageOps.exif_transpose(img)
            if target_ext == ".jpg":
                img = img.convert("RGB")
                img.save(dst_path, format="JPEG", quality=jpg_quality, subsampling=0)
            else:
                img.save(dst_path, format="PNG")
        return True, "converted"

    return False, "unsupported"


def extract_video_frames(
    video_path: Path,
    dst_dir: Path,
    frame_interval: int = 15,
    sharpness_threshold: float = 50.0,
    max_frames: int = 0,
    jpg_quality: int = 95,
    eval_max_dim: int = 1080,
    overwrite: bool = False,
) -> dict[str, int | float]:
    """Sample frames every `frame_interval` frames and keep sharp keyframes."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 0.0

    sampled = 0
    saved = 0
    skipped_existing = 0
    rejected_blurry = 0
    scores: list[float] = []

    frame_idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            if frame_idx % frame_interval == 0:
                sampled += 1
                score = compute_sharpness(frame, eval_max_dim=eval_max_dim)
                scores.append(score)

                if score >= sharpness_threshold:
                    out_name = f"{video_path.stem}_frame_{frame_idx:05d}.jpg"
                    out_path = dst_dir / out_name
                    if out_path.exists() and not overwrite:
                        skipped_existing += 1
                    else:
                        cv2.imwrite(
                            str(out_path),
                            frame,
                            [int(cv2.IMWRITE_JPEG_QUALITY), jpg_quality],
                        )
                        saved += 1

                    if max_frames > 0 and (saved + skipped_existing) >= max_frames:
                        break
                else:
                    rejected_blurry += 1

            frame_idx += 1
    finally:
        cap.release()

    return {
        "total_frames": total_frames,
        "fps": round(fps, 2),
        "sampled": sampled,
        "saved": saved,
        "skipped_existing": skipped_existing,
        "rejected_blurry": rejected_blurry,
        "min_sharpness": round(min(scores), 1) if scores else 0.0,
        "median_sharpness": round(float(np.median(scores)), 1) if scores else 0.0,
        "max_sharpness": round(max(scores), 1) if scores else 0.0,
    }


def iter_product_dirs(raw_dir: Path, selected: Iterable[str] | None) -> list[Path]:
    dirs = sorted(p for p in raw_dir.iterdir() if p.is_dir())
    if selected:
        selected_set = set(selected)
        dirs = [d for d in dirs if d.name in selected_set]
    return dirs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Stage 1: Copy/convert static images and extract sharp video frames from data/raw/."
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=Path("data/raw"),
        help="Input raw dataset directory (default: data/raw).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("data/extracted_frames"),
        help="Output extracted frames directory (default: data/extracted_frames).",
    )
    parser.add_argument(
        "--frame-interval",
        type=int,
        default=15,
        help="Sample every Nth frame from videos (default: 15).",
    )
    parser.add_argument(
        "--sharpness-threshold",
        type=float,
        default=50.0,
        help="Minimum Laplacian variance to keep a video frame (default: 50.0).",
    )
    parser.add_argument(
        "--max-frames-per-video",
        type=int,
        default=0,
        help="Optional cap on kept frames per video; 0 means unlimited (default: 0).",
    )
    parser.add_argument(
        "--heif-format",
        choices=["jpg", "png"],
        default="jpg",
        help="Output format when converting .HEIC/.HEIF images (default: jpg).",
    )
    parser.add_argument(
        "--jpg-quality",
        type=int,
        default=95,
        help="JPEG save quality 1-100 (default: 95).",
    )
    parser.add_argument(
        "--eval-max-dim",
        type=int,
        default=1080,
        help="Max image dimension used when computing Laplacian variance; 0 uses native resolution (default: 1080).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing files in the output directory.",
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

    if not args.raw_dir.exists():
        print(f"ERROR: Raw directory not found: {args.raw_dir}", file=sys.stderr)
        return 1
    if args.frame_interval < 1:
        print("ERROR: --frame-interval must be >= 1.", file=sys.stderr)
        return 1

    product_dirs = iter_product_dirs(args.raw_dir, args.products)
    if not product_dirs:
        print(f"No product subdirectories found in {args.raw_dir}.")
        return 0

    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary_rows: list[dict[str, object]] = []

    for prod_dir in tqdm(product_dirs, desc="Products", unit="product"):
        dst_dir = args.out_dir / prod_dir.name
        dst_dir.mkdir(parents=True, exist_ok=True)

        files = sorted(p for p in prod_dir.iterdir() if p.is_file())
        image_files = [
            f for f in files if f.suffix.lower() in (STANDARD_IMAGE_EXTS | HEIF_IMAGE_EXTS)
        ]
        video_files = [f for f in files if f.suffix.lower() in VIDEO_EXTS]

        img_written = 0
        img_skipped = 0
        for img_path in image_files:
            written, status = process_static_image(
                img_path,
                dst_dir,
                heif_format=args.heif_format,
                jpg_quality=args.jpg_quality,
                overwrite=args.overwrite,
            )
            if written:
                img_written += 1
            elif status == "skipped":
                img_skipped += 1

        vid_sampled = 0
        vid_saved = 0
        vid_skipped = 0
        vid_blurry = 0
        sharpness_medians: list[float] = []

        for vid_path in video_files:
            stats = extract_video_frames(
                vid_path,
                dst_dir,
                frame_interval=args.frame_interval,
                sharpness_threshold=args.sharpness_threshold,
                max_frames=args.max_frames_per_video,
                jpg_quality=args.jpg_quality,
                eval_max_dim=args.eval_max_dim,
                overwrite=args.overwrite,
            )
            vid_sampled += int(stats["sampled"])
            vid_saved += int(stats["saved"])
            vid_skipped += int(stats["skipped_existing"])
            vid_blurry += int(stats["rejected_blurry"])
            sharpness_medians.append(float(stats["median_sharpness"]))

        total_out = len(
            [
                p
                for p in dst_dir.iterdir()
                if p.is_file() and p.suffix.lower() in STANDARD_IMAGE_EXTS
            ]
        )
        summary_rows.append(
            {
                "product": prod_dir.name,
                "static_images": img_written + img_skipped,
                "videos": len(video_files),
                "frames_sampled": vid_sampled,
                "frames_kept": vid_saved + vid_skipped,
                "frames_blurry": vid_blurry,
                "median_sharpness": (
                    round(float(np.mean(sharpness_medians)), 1)
                    if sharpness_medians
                    else 0.0
                ),
                "total_output": total_out,
            }
        )

    print("\n=== Stage 1 Extraction Summary ===")
    header = (
        f"{'Product':<32} {'Photos':>6} {'Videos':>6} "
        f"{'Sampled':>7} {'Kept':>6} {'Blurry':>6} {'MedSharp':>9} {'TotalOut':>8}"
    )
    print(header)
    print("-" * len(header))
    for row in summary_rows:
        print(
            f"{row['product']:<32} {row['static_images']:>6} {row['videos']:>6} "
            f"{row['frames_sampled']:>7} {row['frames_kept']:>6} {row['frames_blurry']:>6} "
            f"{row['median_sharpness']:>9.1f} {row['total_output']:>8}"
        )

    tot_photos = sum(int(r["static_images"]) for r in summary_rows)
    tot_kept = sum(int(r["frames_kept"]) for r in summary_rows)
    tot_blurry = sum(int(r["frames_blurry"]) for r in summary_rows)
    tot_out = sum(int(r["total_output"]) for r in summary_rows)
    print("-" * len(header))
    print(
        f"{'TOTAL':<32} {tot_photos:>6} {'':>6} {'':>7} "
        f"{tot_kept:>6} {tot_blurry:>6} {'':>9} {tot_out:>8}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
