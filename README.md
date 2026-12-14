# Warung Cerdas — ML Preprocessing, Synthetic Data & Modelling Documentation

End-to-end machine learning pipeline documentation for **Warung Cerdas**, a computer-vision SKU detector and item counter built to accelerate retail inventory logging for Indonesian *warung* stores from a single smartphone photo.

> **Production Inference Service & Live Demo**
> - **Inference Service Repository:** [warungcerdas-id/ai-service](https://github.com/warungcerdas-id/ai-service)
> - **Live Hugging Face Space (Interactive UI + REST API):** https://huggingface.co/spaces/ali1618/warungcerdas-sku-detector
> - **Live HTTPS API Base URL:** `https://ali1618-warungcerdas-sku-detector.hf.space`
> - **API Integration Contract (Bahasa Indonesia):** [`API_CONTRACT.md`](API_CONTRACT.md)

---

## 1. End-to-End Pipeline Architecture

```mermaid
flowchart LR
    A["Stage 0: Raw Captures<br/>57 HEIC + 11 MOV<br/>8 Indonesian SKUs"] --> B["Stage 1: Frame Extraction<br/>01_extract_frames.py<br/>383 sharp frames"]
    B --> C["Stage 2: Background Removal<br/>02_remove_bg_colab.ipynb<br/>BiRefNet-general (L4 GPU)<br/>383 RGBA cutouts"]
    C --> D["Stage 3: 2D Bundle Composer<br/>03_compose_bundles.py<br/>Cutout- & BG-disjoint split<br/>2,800 images / 10,247 boxes"]
    D --> E["Stage 4: Two-Stage Transfer Learning<br/>04_train_warung_yolo11.ipynb<br/>YOLOv11s (T4 GPU)<br/>mAP50: 0.9942 | mAP50-95: 0.9058"]
    E --> F["Stage 5: Threshold Calibration<br/>05_calibrate_threshold.py<br/>ONNX Sweep (conf=0.60)"]
    F --> G["Production Deployment<br/>warungcerdas-id/ai-service<br/>FastAPI + ONNX (~140 ms CPU)"]
```

### Stage-by-Stage Artifact Map

| Stage | Purpose | Script / Notebook | Input | Verified Output |
| :--- | :--- | :--- | :--- | :--- |
| **0. Raw Capture** | Multi-angle smartphone photos & 360° panning videos per SKU | Manual capture (iPhone) | 8 physical retail products | `data/raw/` — 57 `.HEIC` + 11 `.MOV` (`247.96 MB`) |
| **1. Keyframe Extraction** | Copy static photos + extract sharp, non-blurry video frames via Laplacian variance (`interval=15`, `threshold=50.0`) | [`scripts/01_extract_frames.py`](scripts/01_extract_frames.py) | `data/raw/` | `data/extracted_frames/` — 383 `.jpg` frames (`269.89 MB`) |
| **2. Background Removal** | Segment products into 1:1 square RGBA cutouts (`padding=0.1`) using `BiRefNet-general` | [`notebooks/02_remove_bg_colab.ipynb`](notebooks/02_remove_bg_colab.ipynb) *(Colab L4, executed)*<br/>[`scripts/02_remove_bg.py`](scripts/02_remove_bg.py) *(local GPU equivalent)* | `data/extracted_frames/` | `data/clean_views/` — 383 RGBA `.png` cutouts (`188.60 MB`) + [`clean_views_preview.jpg`](artifacts/figures/clean_views_preview.jpg) |
| **3. 2D Synthetic Bundle Generation** | Cutout-disjoint & background-disjoint cut-and-paste compositing (0–8 items/scene, `IoU <= 0.30`, domain randomization, hard-pair mining) | [`scripts/03_compose_bundles.py`](scripts/03_compose_bundles.py) | `data/clean_views/` + 40 generated indoor surfaces (`data/backgrounds/`) | `data/yolo_dataset/` — 2,800 `640×640` images (`2,380` train / `420` val), `10,247` boxes, [`dataset_stats.json`](artifacts/dataset_stats.json), [`sanity_check_grid.jpg`](artifacts/figures/sanity_check_grid.jpg) |
| **4. Two-Stage Transfer Learning** | COCO `yolo11s.pt` → 15-epoch frozen-backbone warmup (`freeze=10`) → 40-epoch full fine-tuning (`freeze=None`) → ONNX export | [`notebooks/04_train_warung_yolo11.ipynb`](notebooks/04_train_warung_yolo11.ipynb) *(Colab T4, executed)* | `data/yolo_dataset/` | [`models/warung_yolo11s_best.pt`](models/warung_yolo11s_best.pt) (`18.29 MB`), [`models/warung_yolo11s_best.onnx`](models/warung_yolo11s_best.onnx) (`36.18 MB`), [`metrics_summary.json`](artifacts/metrics_summary.json) |
| **5. Empirical Threshold Calibration** | Sweep ONNX confidence thresholds across unseen-angle val scenes + real raw `.HEIC` captures | [`scripts/05_calibrate_threshold.py`](scripts/05_calibrate_threshold.py) | `models/warung_yolo11s_best.onnx`, val split, raw `.HEIC` | [`artifacts/calibration_sweep.json`](artifacts/calibration_sweep.json) → production default `conf=0.60`, `iou=0.45` |

> **Full Dataset Hosting (~904 MB):**
> To keep this GitHub repository lightweight and fast to clone, the large binary dataset directories (`data/raw/`, `data/extracted_frames/`, `data/clean_views/`, `data/backgrounds/`, `data/yolo_dataset/` — ~904 MB combined) are excluded via `.gitignore` and archived externally.
> - **External Dataset Archive (Hugging Face Datasets):** https://huggingface.co/datasets/ali1618/warungcerdas-sku-dataset *(published via [`scripts/upload_dataset_to_hf.py`](scripts/upload_dataset_to_hf.py))*

---

## 2. Dataset Provenance & Per-SKU Breakdown

All 8 target Indonesian retail SKUs were captured locally under natural indoor lighting using static smartphone photos (`.HEIC`) and slow panning videos (`.MOV`).

| Class ID | SKU Identifier | Raw `.HEIC` | Raw `.MOV` | Extracted Frames | Clean RGBA Cutouts | Valid Cutouts (Train / Val)* | Synthetic Boxes (Total) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `0` | `aqua_botol_600ml` | 5 | 1 | 40 | 40 | 40 (32 / 8) | 1,300 |
| `1` | `bear_brand_susu_steril_189ml` | 6 | 1 | 34 | 34 | 34 (27 / 7) | 1,200 |
| `2` | `indomie_mi_goreng_85g` | 10 | 2 | 65 | 65 | 65 (52 / 13) | 1,377 |
| `3` | `indomie_rasa_soto_mie_70g` | 10 | 2 | 61 | 61 | 61 (49 / 12) | 1,304 |
| `4` | `le_minerale_botol_600ml` | 5 | 1 | 45 | 45 | 45 (36 / 9) | 1,351 |
| `5` | `mie_sedaap_goreng_90g` | 10 | 2 | 66 | 66 | 66 (53 / 13) | 1,358 |
| `6` | `teh_pucuk_harum_350ml` | 5 | 1 | 39 | 39 | 38 (30 / 8) | 1,196 |
| `7` | `ultra_milk_uht_cokelat_200ml` | 6 | 1 | 33 | 33 | 33 (27 / 6) | 1,161 |
| **Total** | **8 Classes** | **57** | **11** | **383** | **383** | **382 (306 / 76)** | **10,247** |

*\*QA Opacity Filter:* During Stage 3 composition, 1 of 383 cutouts (`teh_pucuk_harum_350ml/IMG_7854_frame_00495.png`) had a near-invisible alpha mask (`mean_alpha = 44.7`, `0.16%` opaque pixels) and was automatically excluded by `scripts/03_compose_bundles.py` (`opaque_ratio >= 0.03`, `mean_fg_alpha >= 160`).

### Stage 2 Visual QA — `BiRefNet-general` Cutouts

Executed on Google Colab (NVIDIA L4, 22.03 GB VRAM) in **372.2 seconds (6.2 min)** across all 383 extracted frames (`MAX_INPUT_DIM = 1536`, `padding = 0.1`).

![Stage 2 BiRefNet-general Clean Views Preview](artifacts/figures/clean_views_preview.jpg)

---

## 3. Synthetic Bundle Composition (v2 — Cutout-Disjoint & Domain-Randomized)

`scripts/03_compose_bundles.py` builds **2,800** `640×640` scenes (`2,380` train / `420` val, `85/15` split) directly from the 382 verified real-camera RGBA cutouts onto **40 generated indoor surface backgrounds** (wood tables, Indonesian ceramic tiles, warung countertops, store wire racks, patterned mats, varied indoor lighting gradients).

### Anti-Leakage Split Guarantees
- **Cutout-Disjoint Split (80% Train / 20% Contiguous Temporal Wedge Val):** Because consecutive video frames are visually similar, validation cutouts (`76` views) are held out as a **contiguous block** from each SKU's panning sequence, ensuring the validation set tests genuinely unseen viewing angles.
- **Background-Disjoint Split:** `32` backgrounds are reserved exclusively for training scenes and `8` unseen backgrounds exclusively for validation scenes.
- **Strict Pairwise Overlap Cap:** Every placed item enforces pairwise bounding-box `IoU <= 0.30` (maximum observed across all 10,247 boxes: **`0.2989`**) so bundled items remain individually countable without destructive occlusion.

### Scene Distribution (`artifacts/dataset_stats.json`)

| Bundle Tier | Items / Scene | Target Share | Actual Count | Purpose |
| :--- | :---: | :---: | :---: | :--- |
| `single` | 1 | 12% | 336 | Large-to-medium close-up recognition |
| `pair_triplet` | 2–3 | 28% | 784 | Same-SKU & mixed-SKU small bundles |
| `medium_bundle` | 4–5 | 35% | 980 | Typical warung counter restock piles |
| `dense_pile` | 6–8 | 18% | 504 | Smaller scales (12%–32% frame width) & crowded layouts |
| `hard_negative` | 0 | 7% | 196 *(167 train / 29 val)* | Empty backgrounds (empty `.txt` labels) to suppress false positives |
| **Total** | **0–8** *(avg 3.66)* | **100%** | **2,800** | **10,247 instance bounding boxes** |

- **Hard-Pair Contrast Mining:** `332` scenes explicitly co-place visually similar instant-noodle packs (`indomie_mi_goreng_85g` + `mie_sedaap_goreng_90g`) together in the same frame so the detector learns fine-grained typography/color boundaries rather than coarse pillow-pouch shape.
- **Domain Randomization:** Random white-balance/color cast, brightness/contrast/saturation jitter, synthetic glossy foil specular glare, random camera defocus/motion blur, edge feathering, perspective/rotation jitter, soft directional drop shadows, and realistic JPEG compression artifacts.

### Stage 3 Visual QA — 4×4 Annotated Bundle Grid

![Stage 3 Synthetic Bundle Sanity Check Grid](artifacts/figures/sanity_check_grid.jpg)

---

## 4. Two-Stage Transfer Learning & Fine-Tuning (`YOLOv11s`)

Training was executed end-to-end on Google Colab (**Tesla T4, 14.56 GB VRAM**, PyTorch + Ultralytics) in [`notebooks/04_train_warung_yolo11.ipynb`](notebooks/04_train_warung_yolo11.ipynb) starting from COCO-pretrained `yolo11s.pt`, replacing the 80-class COCO head with a custom 8-class Indonesian SKU detection head.

### PyTorch Parameter Audit (Logged Directly from Training Callbacks)

| Training Stage | Backbone State | Epochs | Runtime (T4) | Optimizer / LR | Total Params | Trainable Params | Frozen Params |
| :--- | :--- | :---: | :---: | :--- | :---: | :---: | :---: |
| **Stage 3A — Head Warmup** | Frozen (`freeze=10`) | 15 | 0.098 h (~5.9 min) | `AdamW`, `lr0=0.002` | `9,430,888` | `4,979,864` (**52.8%**) | `4,451,024` (**47.2%**, `100/256` tensors) |
| **Stage 3B — Full Fine-Tuning** | Unfrozen (`freeze=None`) | 40 | 0.361 h (~21.7 min) | `AdamW`, `lr0=0.0005`, cosine LR | `9,430,888` | `9,430,872` (**100.0%**) | `16` (**0.0%**, `1/256` fixed DFL bin tensor) |

- **Text-Orientation Preservation:** Horizontal flip (`fliplr=0.0`) was intentionally disabled in both stages so printed Indonesian brand typography ("Indomie", "Mie Sedaap", "Aqua", "Le Minerale") is never mirrored during training.
- **Regularization in Stage 3B:** `mosaic=0.6`, `mixup=0.1`, `copy_paste=0.1`, `scale=0.6`, `degrees=10.0`, `perspective=0.0005`, `erasing=0.25`, `close_mosaic=10`, `patience=15`.

---

## 5. Evaluation Results & Diagnostic Plots

Evaluated via `model.val()` on the **420 strictly unseen-angle & unseen-background validation scenes** (`1,530` ground-truth boxes + `29` empty hard-negative backgrounds). Source: [`artifacts/metrics_summary.json`](artifacts/metrics_summary.json).

### Overall Validation Metrics

| Metric | Value |
| :--- | :---: |
| **mAP@50** | **0.9942** |
| **mAP@50-95** | **0.9058** |
| **Precision** | **0.9811** |
| **Recall** | **0.9557** |
| **Hard-Negative False Positives** | **0 / 29** |

### Per-SKU Validation Breakdown

| SKU | Precision | Recall | mAP@50 | mAP@50-95 |
| :--- | :---: | :---: | :---: | :---: |
| `aqua_botol_600ml` | 0.9876 | 0.8834 | 0.9773 | 0.8749 |
| `bear_brand_susu_steril_189ml` | 0.9337 | 1.0000 | 0.9943 | 0.9199 |
| `indomie_mi_goreng_85g` | 0.9488 | 1.0000 | 0.9979 | 0.9258 |
| `indomie_rasa_soto_mie_70g` | 1.0000 | 0.9992 | 1.0000 | 0.9089 |
| `le_minerale_botol_600ml` | 0.9839 | 0.8710 | 0.9896 | 0.8825 |
| `mie_sedaap_goreng_90g` | 0.9948 | 1.0000 | 1.0000 | 0.9206 |
| `teh_pucuk_harum_350ml` | 1.0000 | 0.9850 | 0.9997 | 0.8979 |
| `ultra_milk_uht_cokelat_200ml` | 1.0000 | 0.9072 | 0.9951 | 0.9163 |

### Training Curves & Diagnostic Plots

| Training & Validation Curves (`results.png`) | Precision-Recall Curve (`BoxPR_curve.png`) |
| :---: | :---: |
| ![Training Curves](artifacts/figures/results.png) | ![Precision-Recall Curve](artifacts/figures/BoxPR_curve.png) |

| F1-Confidence Curve (`BoxF1_curve.png`) | Normalized Confusion Matrix |
| :---: | :---: |
| ![F1-Confidence Curve](artifacts/figures/BoxF1_curve.png) | ![Confusion Matrix](artifacts/figures/confusion_matrix_normalized.png) |

---

## 6. Empirical Confidence Threshold Calibration

While the F1-Confidence curve stays near a flat plateau (`F1 = 0.97` peak at `conf = 0.730`), real smartphone photos contain cluttered indoor backgrounds not seen in synthetic scenes. Running [`scripts/05_calibrate_threshold.py`](scripts/05_calibrate_threshold.py) over the exported ONNX model (`iou = 0.45`, cross-class duplicate suppression `0.65`) quantified the exact trade-off ([`artifacts/calibration_sweep.json`](artifacts/calibration_sweep.json)):

| Conf Threshold | Val Exact Per-SKU (420) | Val Count MAE | Hard-Neg FP (29) | Real Raw `.HEIC` Exact (57) | Real Raw `.HEIC` Extra FP |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `0.35` | 376 / 420 (89.5%) | 0.0071 | 0 / 29 | 36 / 57 (63.2%) | 21 |
| `0.45` | 375 / 420 (89.3%) | 0.0095 | 0 / 29 | 40 / 57 (70.2%) | 17 |
| `0.50` | 375 / 420 (89.3%) | 0.0143 | 0 / 29 | 40 / 57 (70.2%) | 17 |
| `0.55` | 373 / 420 (88.8%) | 0.0214 | 0 / 29 | 42 / 57 (73.7%) | 15 |
| **`0.60` *(Production)*** | **369 / 420 (87.9%)** | **0.0405** | **0 / 29** | **46 / 57 (80.7%)** | **11** |
| `0.65` | 366 / 420 (87.1%) | 0.0548 | 0 / 29 | 48 / 57 (84.2%) | 9 |
| `0.70` | 362 / 420 (86.2%) | 0.0786 | 0 / 29 | 48 / 57 (84.2%) | 9 |
| `0.73` | 360 / 420 (85.7%) | 0.0905 | 0 / 29 | 48 / 57 (84.2%) | 9 |

**Production Decision:** Raising default `conf` from `0.35` → **`0.60`** cut real-photo false positives nearly in half (`21` → `11`) and improved exact real-photo accuracy from `63.2%` → `80.7%`, while keeping multi-item validation exact-SKU accuracy high (`87.9%`, count MAE `0.0405`, `0/29` hard-negative FPs).

---

## 7. Engineering Decisions & Iteration Log

1. **Pivot from 3D Mesh Generation to Pure 2D Multi-Angle Compositing:**
   - Cell 4 of [`notebooks/02_remove_bg_colab.ipynb`](notebooks/02_remove_bg_colab.ipynb) initially explored **Hunyuan3D-2** textured `.glb` generation from curated multi-view cutouts.
   - Visual inspection showed that generative 3D textures smeared fine retail label typography and warped translucent PET bottles (`aqua_botol_600ml`, `le_minerale_botol_600ml`).
   - Because our 383 real video/photo cutouts already span ~33–66 authentic camera angles per SKU, pivoting to pure 2D cut-and-paste bundle compositing delivered 100% authentic packaging text and pixel-accurate instance bounding boxes.
2. **Ghost Cutout Quality Assurance:**
   - Inspecting the initial `sanity_check_grid.jpg` revealed an almost-invisible bounding box caused by 1 bad alpha mask (`teh_pucuk_harum_350ml/IMG_7854_frame_00495.png`). Adding an opacity filter (`opaque_ratio >= 3%`, `mean_fg_alpha >= 160`) eliminated ghost boxes automatically.
3. **Fixing Real-World Overfitting (v1 → v2):**
   - Our first synthetic dataset (v1) scored `mAP50 = 1.0000` on validation but misclassified real unseen `indomie_mi_goreng_85g` photos as `mie_sedaap_goreng_90g` because train/val shared overlapping video cutouts and lacked strong lighting/glare perturbations.
   - Upgrading to v2 (contiguous cutout-disjoint + background-disjoint split, `332` Indomie/Mie Sedaap contrast pairs, synthetic foil glare, stronger photometric/blur randomization, and stronger YOLO Stage 3B augmentation) produced honest unseen-angle validation (`mAP50 = 0.9942`, `mAP50-95 = 0.9058`) and resolved the real-world misclassification.
4. **Zero-Cost Production Deployment:**
   - Exported the fine-tuned PyTorch checkpoint (`18.29 MB`) to static `640×640` ONNX (`36.18 MB`), serving inference in **~140 ms on CPU** via FastAPI + Open CORS (`*`) + HTTPS inside a free Hugging Face Space (synced automatically from [warungcerdas-id/ai-service](https://github.com/warungcerdas-id/ai-service)).

---

## 8. Reproducing the Pipeline Locally & on Colab

### Prerequisites
```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install -r requirements.txt
```

### Step-by-Step Execution
```bash
# Stage 1: Extract sharp keyframes + copy static .HEIC photos from data/raw/
python scripts/01_extract_frames.py --frame-interval 15 --sharpness-threshold 50.0

# Stage 2 (Option A - Recommended): Run Cells 1-3 of notebooks/02_remove_bg_colab.ipynb on Colab GPU
# Stage 2 (Option B - Local GPU):
python scripts/02_remove_bg.py --model birefnet-general --square --padding 0.1

# Stage 3: Generate 2,800 cutout- & background-disjoint synthetic YOLO bundles
python scripts/03_compose_bundles.py

# Stage 4: Zip data/yolo_dataset/ and run notebooks/04_train_warung_yolo11.ipynb on Google Colab GPU

# Stage 5: Calibrate production ONNX confidence threshold
python scripts/05_calibrate_threshold.py --save-json artifacts/calibration_sweep.json
```

---

## 9. Repository Layout

```text
.
├── README.md                                  # End-to-end pipeline & modelling documentation
├── API_CONTRACT.md                            # Live-verified API integration contract (Bahasa Indonesia)
├── requirements.txt                           # Pipeline Python dependencies
├── scripts/
│   ├── 01_extract_frames.py                   # Stage 1: Raw photo copy + Laplacian keyframe extractor
│   ├── 02_remove_bg.py                        # Stage 2: Local GPU BiRefNet-general cutout generator
│   ├── 03_compose_bundles.py                  # Stage 3: v2 cutout-disjoint 2D bundle composer
│   ├── 05_calibrate_threshold.py              # Stage 5: Standalone ONNX confidence threshold sweep
│   └── upload_dataset_to_hf.py                # Optional helper to archive ~904 MB data/ to HF Datasets
├── notebooks/
│   ├── 02_remove_bg_colab.ipynb               # Executed Colab L4 Stage 2 notebook (outputs preserved)
│   └── 04_train_warung_yolo11.ipynb           # Executed Colab T4 Stage 4 training notebook (outputs preserved)
├── artifacts/
│   ├── data.yaml                              # 8-class YOLO dataset manifest
│   ├── dataset_stats.json                     # Exact v2 synthetic dataset statistics
│   ├── metrics_summary.json                   # Exact Stage 4 validation metrics
│   ├── calibration_sweep.json                 # Exact Stage 5 threshold calibration table
│   └── figures/
│       ├── clean_views_preview.jpg
│       ├── sanity_check_grid.jpg
│       ├── results.png
│       ├── BoxPR_curve.png
│       ├── BoxF1_curve.png
│       └── confusion_matrix_normalized.png
└── models/
    ├── warung_yolo11s_best.pt                 # Trained PyTorch checkpoint (18.29 MB)
    └── warung_yolo11s_best.onnx               # Production ONNX export (36.18 MB)
```
