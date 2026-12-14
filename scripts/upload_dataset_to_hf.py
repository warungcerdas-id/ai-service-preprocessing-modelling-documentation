#!/usr/bin/env python3
"""Helper script to publish the full ~904 MB Warung Cerdas dataset folders to
a free Hugging Face Dataset repository (keeping the GitHub documentation repo
lightweight and fast to clone).

Usage:
    pip install huggingface_hub
    huggingface-cli login
    python scripts/upload_dataset_to_hf.py --repo-id ali1618/warungcerdas-sku-dataset
"""

from __future__ import annotations

import argparse
from pathlib import Path

from huggingface_hub import HfApi


DATASET_SUBFOLDERS = [
    "raw",
    "extracted_frames",
    "clean_views",
    "backgrounds",
    "yolo_dataset",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Upload raw, intermediate, and YOLO datasets to Hugging Face Datasets."
    )
    parser.add_argument(
        "--repo-id",
        required=True,
        help="Target HF Dataset repo ID, e.g. ali1618/warungcerdas-sku-dataset",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path("data"),
        help="Local data root containing raw/, extracted_frames/, clean_views/, backgrounds/, yolo_dataset/.",
    )
    parser.add_argument(
        "--private",
        action="store_true",
        help="Create the HF Dataset repository as private (default: public).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    api = HfApi()
    api.create_repo(
        repo_id=args.repo_id,
        repo_type="dataset",
        private=args.private,
        exist_ok=True,
    )
    print(f"Target dataset repo ready: https://huggingface.co/datasets/{args.repo_id}")

    allow_patterns = [f"{sub}/**" for sub in DATASET_SUBFOLDERS if (args.data_root / sub).exists()]
    if not allow_patterns:
        raise FileNotFoundError(f"None of {DATASET_SUBFOLDERS} found inside {args.data_root}")

    for sub in DATASET_SUBFOLDERS:
        folder = args.data_root / sub
        if folder.exists():
            file_count = sum(1 for p in folder.rglob("*") if p.is_file())
            print(f"[QUEUED] {folder} ({file_count} files)")

    api.upload_large_folder(
        repo_id=args.repo_id,
        repo_type="dataset",
        folder_path=str(args.data_root),
        allow_patterns=allow_patterns,
    )

    print(f"\nDone! Dataset URL: https://huggingface.co/datasets/{args.repo_id}")


if __name__ == "__main__":
    main()
