#!/usr/bin/env python3
"""Helper script to publish the full ~904 MB Warung Cerdas dataset folders to
a free Hugging Face Dataset repository (keeping the GitHub documentation repo
lightweight and fast to clone).

Uploads in resumable batches (default 500 files per commit) and automatically
skips files that already exist on the remote Hugging Face Dataset repo.

Usage:
    pip install huggingface_hub
    hf auth login
    python scripts/upload_dataset_to_hf.py --repo-id ali1618/warungcerdas-sku-dataset
"""

from __future__ import annotations

import argparse
from pathlib import Path

from huggingface_hub import CommitOperationAdd, HfApi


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
        "--batch-size",
        type=int,
        default=500,
        help="Max files per HF commit (default: 500 to avoid server commit timeouts).",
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

    existing_remote = set(api.list_repo_files(repo_id=args.repo_id, repo_type="dataset"))
    if existing_remote:
        print(f"Found {len(existing_remote)} file(s) already uploaded; will skip them.")

    for sub in DATASET_SUBFOLDERS:
        folder = args.data_root / sub
        if not folder.exists():
            print(f"[SKIP] Missing local folder: {folder}")
            continue

        local_files = sorted(p for p in folder.rglob("*") if p.is_file())
        pending = []
        for f in local_files:
            rel_posix = f.relative_to(args.data_root).as_posix()
            if rel_posix not in existing_remote:
                pending.append((f, rel_posix))

        if not pending:
            print(f"[DONE] {sub}/ ({len(local_files)} files already on HF)")
            continue

        total_batches = (len(pending) + args.batch_size - 1) // args.batch_size
        print(
            f"[UPLOAD] {sub}/: {len(pending)} pending / {len(local_files)} total "
            f"({total_batches} commit batch(es))"
        )

        for idx in range(0, len(pending), args.batch_size):
            batch = pending[idx : idx + args.batch_size]
            batch_num = (idx // args.batch_size) + 1
            ops = [
                CommitOperationAdd(
                    path_in_repo=rel_posix,
                    path_or_fileobj=str(local_path),
                )
                for local_path, rel_posix in batch
            ]
            msg = (
                f"Upload {sub}/ (batch {batch_num}/{total_batches}, {len(batch)} files)"
                if total_batches > 1
                else f"Upload {sub}/ ({len(batch)} files)"
            )
            print(f"  -> {msg} ...")
            api.create_commit(
                repo_id=args.repo_id,
                repo_type="dataset",
                operations=ops,
                commit_message=msg,
            )

    print(f"\nAll done! Dataset URL: https://huggingface.co/datasets/{args.repo_id}")


if __name__ == "__main__":
    main()
