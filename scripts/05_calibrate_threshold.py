#!/usr/bin/env python3
"""Stage 5: Empirical confidence-threshold calibration for the exported ONNX detector.

Runs the exported YOLOv11s ONNX model once at a low base threshold (0.25) over:
  1. The 420 strictly unseen-angle & unseen-background validation bundle scenes
     (including 29 background-only hard negatives).
  2. Optionally, all 57 real unedited raw .HEIC smartphone captures in data/raw/
     (each containing exactly 1 physical SKU on real indoor surfaces).

Then sweeps candidate confidence thresholds (default: 0.35 -> 0.73) to measure
the precision/recall trade-off between synthetic multi-item recall and real-world
background false-positive suppression.

Uses the exact same image decoding, EXIF orientation, 640x640 letterboxing,
per-class NMS, and cross-class duplicate suppression (IoU > 0.65) used by the
production inference service (warungcerdas-id/ai-service).
"""

from __future__ import annotations

import argparse
import io
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps

try:
    import pillow_heif

    pillow_heif.register_heif_opener()
except ImportError:
    pass


SKU_CLASSES: list[str] = [
    "aqua_botol_600ml",
    "bear_brand_susu_steril_189ml",
    "indomie_mi_goreng_85g",
    "indomie_rasa_soto_mie_70g",
    "le_minerale_botol_600ml",
    "mie_sedaap_goreng_90g",
    "teh_pucuk_harum_350ml",
    "ultra_milk_uht_cokelat_200ml",
]


def decode_image(image_bytes: bytes, max_output_dim: int = 1280) -> np.ndarray:
    with Image.open(io.BytesIO(image_bytes)) as im:
        im = ImageOps.exif_transpose(im)
        if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
            rgba = im.convert("RGBA")
            bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
            im = Image.alpha_composite(bg, rgba).convert("RGB")
        else:
            im = im.convert("RGB")
        if max_output_dim > 0 and max(im.size) > max_output_dim:
            im.thumbnail((max_output_dim, max_output_dim), Image.Resampling.LANCZOS)
        return np.asarray(im, dtype=np.uint8)


def letterbox_rgb(
    img_rgb: np.ndarray,
    new_shape: int = 640,
    pad_color: tuple[int, int, int] = (114, 114, 114),
) -> tuple[np.ndarray, float, tuple[float, float]]:
    h, w = img_rgb.shape[:2]
    ratio = min(new_shape / float(h), new_shape / float(w))
    new_w = int(round(w * ratio))
    new_h = int(round(h * ratio))
    dw = (new_shape - new_w) / 2.0
    dh = (new_shape - new_h) / 2.0
    interp = cv2.INTER_AREA if ratio < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(img_rgb, (new_w, new_h), interpolation=interp)
    top = int(round(dh - 0.1))
    bottom = int(round(dh + 0.1))
    left = int(round(dw - 0.1))
    right = int(round(dw + 0.1))
    padded = cv2.copyMakeBorder(
        resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=pad_color
    )
    return padded, ratio, (left, top)


def _box_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    area_a = max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1e-6, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / (area_a + area_b - inter)


class StandaloneONNXDetector:
    """Minimal ONNX Runtime YOLOv11 detector matching production post-processing."""

    def __init__(self, model_path: Path, img_size: int = 640) -> None:
        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        available = ort.get_available_providers()
        if "CUDAExecutionProvider" in available and hasattr(ort, "preload_dlls"):
            try:
                ort.preload_dlls()
            except Exception:
                pass
        providers = (
            ["CUDAExecutionProvider", "CPUExecutionProvider"]
            if "CUDAExecutionProvider" in available
            else ["CPUExecutionProvider"]
        )
        try:
            self.session = ort.InferenceSession(
                str(model_path), sess_options=sess_opts, providers=providers
            )
        except Exception:
            self.session = ort.InferenceSession(
                str(model_path),
                sess_options=sess_opts,
                providers=["CPUExecutionProvider"],
            )
        self.active_providers = self.session.get_providers()
        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        self.output_name = self.session.get_outputs()[0].name
        self.img_size = (
            int(inp.shape[2])
            if len(inp.shape) == 4 and isinstance(inp.shape[2], int) and inp.shape[2] > 0
            else img_size
        )

    def predict(
        self,
        image_bytes: bytes,
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        cross_class_iou: float = 0.65,
    ) -> list[dict]:
        img_rgb = decode_image(image_bytes)
        orig_h, orig_w = img_rgb.shape[:2]
        padded, ratio, (pad_x, pad_y) = letterbox_rgb(img_rgb, new_shape=self.img_size)
        tensor = np.ascontiguousarray(
            np.expand_dims(np.transpose(padded.astype(np.float32) / 255.0, (2, 0, 1)), axis=0)
        )
        raw_output = self.session.run([self.output_name], {self.input_name: tensor})[0]
        preds = np.squeeze(raw_output, axis=0)
        nc = len(SKU_CLASSES)
        if preds.shape[0] == 4 + nc:
            preds = preds.T

        boxes_xywh = preds[:, :4]
        class_scores = preds[:, 4:]
        class_ids = np.argmax(class_scores, axis=1)
        confidences = class_scores[np.arange(len(class_ids)), class_ids]

        keep = confidences >= conf_threshold
        if not np.any(keep):
            return []

        boxes_xywh = boxes_xywh[keep]
        class_ids = class_ids[keep]
        confidences = confidences[keep]

        x1 = np.clip((boxes_xywh[:, 0] - boxes_xywh[:, 2] / 2.0 - pad_x) / ratio, 0.0, float(orig_w))
        y1 = np.clip((boxes_xywh[:, 1] - boxes_xywh[:, 3] / 2.0 - pad_y) / ratio, 0.0, float(orig_h))
        x2 = np.clip((boxes_xywh[:, 0] + boxes_xywh[:, 2] / 2.0 - pad_x) / ratio, 0.0, float(orig_w))
        y2 = np.clip((boxes_xywh[:, 1] + boxes_xywh[:, 3] / 2.0 - pad_y) / ratio, 0.0, float(orig_h))

        per_class_kept: list[dict] = []
        for cid in np.unique(class_ids):
            idxs = np.where(class_ids == cid)[0]
            nms_boxes = [
                [float(x1[i]), float(y1[i]), float(x2[i] - x1[i]), float(y2[i] - y1[i])]
                for i in idxs
            ]
            nms_scores = [float(confidences[i]) for i in idxs]
            kept_local = cv2.dnn.NMSBoxes(nms_boxes, nms_scores, conf_threshold, iou_threshold)
            if len(kept_local) == 0:
                continue
            for k in np.asarray(kept_local).reshape(-1):
                orig_i = int(idxs[int(k)])
                per_class_kept.append(
                    {
                        "sku": SKU_CLASSES[int(cid)],
                        "confidence": float(confidences[orig_i]),
                        "bbox": (
                            float(x1[orig_i]),
                            float(y1[orig_i]),
                            float(x2[orig_i]),
                            float(y2[orig_i]),
                        ),
                    }
                )

        per_class_kept.sort(key=lambda d: d["confidence"], reverse=True)
        final_dets: list[dict] = []
        for det in per_class_kept:
            if any(_box_iou(det["bbox"], kept["bbox"]) > cross_class_iou for kept in final_dets):
                continue
            final_dets.append(det)
        return final_dets


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Calibrate ONNX confidence threshold.")
    parser.add_argument(
        "--model", type=Path, default=Path("models/warung_yolo11s_best.onnx")
    )
    parser.add_argument(
        "--val-images", type=Path, default=Path("data/yolo_dataset/images/val")
    )
    parser.add_argument(
        "--val-labels", type=Path, default=Path("data/yolo_dataset/labels/val")
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=Path("data/raw"),
        help="Optional folder of raw .HEIC single-product captures.",
    )
    parser.add_argument("--iou", type=float, default=0.45)
    parser.add_argument(
        "--thresholds",
        type=float,
        nargs="+",
        default=[0.35, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.73],
    )
    parser.add_argument(
        "--save-json",
        type=Path,
        default=None,
        help="Optional path to save structured calibration results JSON.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    det = StandaloneONNXDetector(args.model)
    print(f"Loaded ONNX: {args.model} (providers={det.active_providers})")

    val_imgs = sorted(args.val_images.glob("*.jpg"))
    assert val_imgs, f"No validation images found in {args.val_images}"

    base_conf = min(0.25, min(args.thresholds))
    val_cache = []
    for p in val_imgs:
        lbl_path = args.val_labels / f"{p.stem}.txt"
        gt_lines = [ln.strip() for ln in lbl_path.read_text().splitlines() if ln.strip()]
        gt_counts = Counter(SKU_CLASSES[int(ln.split()[0])] for ln in gt_lines)
        dets = det.predict(p.read_bytes(), conf_threshold=base_conf, iou_threshold=args.iou)
        val_cache.append((p.name, gt_counts, dets))

    raw_files = (
        sorted(p for p in args.raw_dir.rglob("*") if p.is_file() and p.suffix.lower() == ".heic")
        if args.raw_dir.exists()
        else []
    )
    raw_cache = []
    for p in raw_files:
        dets = det.predict(p.read_bytes(), conf_threshold=base_conf, iou_threshold=args.iou)
        raw_cache.append((p.parent.name, p.name, dets))

    print(
        f"\n=== Confidence Threshold Sweep "
        f"({len(val_cache)} Unseen-Angle Val Scenes + {len(raw_cache)} Real Raw HEIC) ==="
    )
    print(
        f"{'Conf':>5} | {'Val ExactSKU':>15} | {'Val MAE':>7} | {'HardNeg FP':>10} | "
        f"{'Raw Exact':>13} | {'Raw ExtraFP':>11}"
    )
    print("-" * 78)

    rows = []
    for th in args.thresholds:
        exact_sku = 0
        mae_list = []
        hn_fp = 0
        hn_tot = 0
        for _, gt_counts, dets in val_cache:
            pred_counts = Counter(d["sku"] for d in dets if d["confidence"] >= th)
            if not gt_counts:
                hn_tot += 1
                if sum(pred_counts.values()) > 0:
                    hn_fp += 1
            if dict(pred_counts) == dict(gt_counts):
                exact_sku += 1
            mae_list.append(abs(sum(pred_counts.values()) - sum(gt_counts.values())))

        raw_ok = 0
        raw_extra_fp = 0
        for gt_sku, _, dets in raw_cache:
            kept = [d for d in dets if d["confidence"] >= th]
            pred_counts = Counter(d["sku"] for d in kept)
            if dict(pred_counts) == {gt_sku: 1}:
                raw_ok += 1
            if sum(pred_counts.values()) > 1 or any(k != gt_sku for k in pred_counts):
                raw_extra_fp += 1

        val_pct = 100.0 * exact_sku / len(val_cache)
        val_mae = float(np.mean(mae_list))
        raw_pct = (100.0 * raw_ok / len(raw_cache)) if raw_cache else 0.0
        print(
            f"{th:5.2f} | {exact_sku:3d}/{len(val_cache)} ({val_pct:5.1f}%) | "
            f"{val_mae:7.4f} | {hn_fp:2d}/{hn_tot:<7d} | "
            f"{raw_ok:2d}/{len(raw_cache)} ({raw_pct:5.1f}%) | {raw_extra_fp:>11d}"
        )
        rows.append(
            {
                "conf_threshold": th,
                "val_exact_sku": exact_sku,
                "val_total": len(val_cache),
                "val_exact_sku_pct": round(val_pct, 2),
                "val_count_mae": round(val_mae, 4),
                "hard_negative_fp": hn_fp,
                "hard_negative_total": hn_tot,
                "raw_heic_exact": raw_ok,
                "raw_heic_total": len(raw_cache),
                "raw_heic_exact_pct": round(raw_pct, 2),
                "raw_heic_extra_fp": raw_extra_fp,
            }
        )

    if args.save_json:
        args.save_json.parent.mkdir(parents=True, exist_ok=True)
        args.save_json.write_text(
            json.dumps(
                {
                    "model": str(args.model),
                    "iou_threshold": args.iou,
                    "cross_class_iou": 0.65,
                    "selected_production_conf": 0.60,
                    "sweep": rows,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        print(f"\nSaved calibration JSON -> {args.save_json}")


if __name__ == "__main__":
    main()
