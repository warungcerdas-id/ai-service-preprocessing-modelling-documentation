"""Stage 3 (v2): Domain-Randomized, Cutout-Disjoint 2D Bundle Composer for YOLOv11.

Key upgrades for real-world generalization (closing the synthetic-to-real gap):
1. Cutout-Disjoint Train/Val Split: Holds out a contiguous ~20% temporal wedge
   of video frames + held-out static photos per SKU AND 20% of backgrounds
   strictly for `val` so validation mAP measures unseen-angle generalization
   with zero cutout leakage.
2. Hard-Pair Contrast Mining: Frequently co-places visually confusable twin
   SKUs (e.g., Indomie Mi Goreng vs. Mie Sedaap Goreng, Aqua vs. Le Minerale)
   under identical lighting so YOLO learns fine-grained logo/typography cues.
3. Realistic Photometric & Optical Domain Randomization: Synthetic plastic/foil
   specular glare streaks, wide white-balance/gamma/saturation swings, variable
   cutout edge feathering (prevents BiRefNet rim cheating), subtle aspect-ratio
   jitter, non-SKU table clutter distractors, motion/defocus blur, and JPEG
   compression artifacts.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import re
import shutil
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from tqdm import tqdm


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
VIDEO_FRAME_RE = re.compile(r"_frame_(\d+)$", re.IGNORECASE)

# Controlled distribution across 2,800 images (must sum to 1.0)
BUNDLE_QUOTAS: list[tuple[str, float]] = [
    ("single", 0.12),         # 1 item (20%-65% scale)
    ("pair_triplet", 0.28),   # 2-3 items (same-SKU & mixed)
    ("medium_bundle", 0.35),  # 4-5 items (multi-SKU & repeated-SKU bundles)
    ("dense_pile", 0.18),     # 6-8 items (12%-32% scale, tightly clustered)
    ("hard_negative", 0.07),  # 0 items (background-only false-positive suppression)
]

# Visually confusable SKU pairs for hard-pair contrast mining
CONFUSABLE_TWINS: dict[str, list[str]] = {
    "indomie_mi_goreng_85g": ["mie_sedaap_goreng_90g", "indomie_rasa_soto_mie_70g"],
    "mie_sedaap_goreng_90g": ["indomie_mi_goreng_85g", "indomie_rasa_soto_mie_70g"],
    "indomie_rasa_soto_mie_70g": ["indomie_mi_goreng_85g", "mie_sedaap_goreng_90g"],
    "aqua_botol_600ml": ["le_minerale_botol_600ml"],
    "le_minerale_botol_600ml": ["aqua_botol_600ml"],
}

CLASS_COLORS_RGB = [
    (34, 139, 230),   # Blue
    (250, 82, 82),    # Red
    (64, 192, 87),    # Green
    (253, 126, 20),   # Orange
    (190, 75, 219),   # Violet
    (21, 170, 191),   # Cyan
    (250, 176, 5),    # Amber
    (230, 73, 128),   # Pink
]


@dataclass
class CutoutItem:
    class_id: int
    class_name: str
    filename: str
    is_static: bool
    frame_idx: int | None
    rgba: np.ndarray


@dataclass
class PlacedInstance:
    class_id: int
    class_name: str
    bbox_xyxy: tuple[int, int, int, int]
    mask: np.ndarray
    unoccluded_area: int


# ---------------------------------------------------------------------------
# Procedural Indoor Surface Generators & Background Clutter
# ---------------------------------------------------------------------------


def _smooth_noise(h: int, w: int, grid_h: int, grid_w: int, rng: np.random.Generator) -> np.ndarray:
    base = rng.normal(0.0, 1.0, size=(grid_h, grid_w)).astype(np.float32)
    return cv2.resize(base, (w, h), interpolation=cv2.INTER_CUBIC)


def generate_wood_table(size: int, rng: np.random.Generator) -> np.ndarray:
    palettes = [
        (np.array([182, 138, 94]), np.array([124, 84, 50])),
        (np.array([116, 78, 52]), np.array([68, 42, 26])),
        (np.array([208, 178, 138]), np.array([162, 128, 88])),
        (np.array([154, 102, 64]), np.array([102, 62, 36])),
        (np.array([164, 148, 128]), np.array([118, 104, 88])),
        (np.array([196, 160, 114]), np.array([148, 112, 72])),
    ]
    c_light, c_dark = palettes[int(rng.integers(0, len(palettes)))]
    horizontal = bool(rng.random() < 0.72)

    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    axis = yy if horizontal else xx
    freq = float(rng.uniform(0.06, 0.18)) * (640.0 / float(size))
    warp = _smooth_noise(size, size, 12, 12, rng) * float(rng.uniform(12.0, 32.0))
    grain = 0.5 + 0.5 * np.sin((axis + warp) * freq + _smooth_noise(size, size, 48, 10, rng) * 1.9)
    fine = _smooth_noise(size, size, 160 if horizontal else 24, 24 if horizontal else 160, rng) * 0.13
    t = np.clip(grain * 0.74 + 0.15 + fine, 0.0, 1.0)
    img = c_dark[None, None, :] * (1.0 - t[:, :, None]) + c_light[None, None, :] * t[:, :, None]

    num_planks = int(rng.integers(3, 7))
    plank_step = size // num_planks
    for p in range(1, num_planks):
        pos = p * plank_step + int(rng.integers(-8, 9))
        if 3 < pos < size - 3:
            seam_w = max(2, size // 320)
            factor = float(rng.uniform(0.58, 0.76))
            if horizontal:
                img[pos - seam_w : pos + seam_w, :] *= factor
            else:
                img[:, pos - seam_w : pos + seam_w] *= factor
        shift = float(rng.uniform(-11.0, 11.0))
        lo, hi = (p - 1) * plank_step, min(size, p * plank_step)
        if horizontal:
            img[lo:hi, :] += shift
        else:
            img[:, lo:hi] += shift

    return np.clip(img, 0, 255).astype(np.uint8)


def generate_indonesian_ceramic_tile(size: int, rng: np.random.Generator) -> np.ndarray:
    tile_colors = [
        np.array([232, 226, 212]),
        np.array([218, 222, 226]),
        np.array([204, 190, 172]),
        np.array([186, 134, 108]),
        np.array([178, 196, 204]),
        np.array([154, 158, 162]),
        np.array([224, 214, 196]),
    ]
    base_col = tile_colors[int(rng.integers(0, len(tile_colors)))].astype(np.float32)
    grout_col = np.clip(base_col * float(rng.uniform(0.48, 0.72)), 35, 195)
    tile_px = int(rng.integers(int(size * 0.24), int(size * 0.48)))
    offset_x = int(rng.integers(0, tile_px))
    offset_y = int(rng.integers(0, tile_px))
    grout_w = max(3, int(rng.integers(4, 9)))

    img = np.zeros((size, size, 3), dtype=np.float32)
    for ty in range(-1, size // tile_px + 2):
        for tx in range(-1, size // tile_px + 2):
            y0, y1 = max(0, ty * tile_px + offset_y), min(size, (ty + 1) * tile_px + offset_y)
            x0, x1 = max(0, tx * tile_px + offset_x), min(size, (tx + 1) * tile_px + offset_x)
            if y1 > y0 and x1 > x0:
                img[y0:y1, x0:x1] = base_col + rng.uniform(-7.0, 7.0, size=3)

    n1 = _smooth_noise(size, size, 12, 12, rng)
    n2 = _smooth_noise(size, size, 48, 48, rng)
    swirl = np.exp(-((n1 * 2.0 + n2 * 0.6) ** 2) * 2.5) * float(rng.uniform(-16.0, 12.0))
    img += (n1 * 6.0 + swirl)[:, :, None]

    for y in range(offset_y % tile_px, size, tile_px):
        img[max(0, y - grout_w // 2) : min(size, y + grout_w // 2 + 1), :] = grout_col
    for x in range(offset_x % tile_px, size, tile_px):
        img[:, max(0, x - grout_w // 2) : min(size, x + grout_w // 2 + 1)] = grout_col

    if rng.random() < 0.60:
        angle = float(rng.uniform(-20.0, 20.0))
        M = cv2.getRotationMatrix2D((size / 2.0, size / 2.0), angle, 1.28)
        img = cv2.warpAffine(img, M, (size, size), borderMode=cv2.BORDER_REFLECT_101)
    return np.clip(img, 0, 255).astype(np.uint8)


def generate_stainless_or_laminate_counter(size: int, rng: np.random.Generator) -> np.ndarray:
    style = str(rng.choice(["stainless", "granite_laminate", "matte_hpl"]))
    if style == "stainless":
        base = float(rng.uniform(168, 204))
        tint = np.array([base - 3, base, base + 5], dtype=np.float32)
        img = np.ones((size, size, 3), dtype=np.float32) * tint[None, None, :]
        horiz = bool(rng.random() < 0.75)
        streaks = _smooth_noise(size, size, 240 if horiz else 10, 10 if horiz else 240, rng) * 7.5
        yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
        ang = float(rng.uniform(0, math.pi))
        coord = (xx * math.cos(ang) + yy * math.sin(ang)) / float(size)
        sheen = np.exp(-((coord - float(rng.uniform(0.25, 0.75))) ** 2) * 18.0) * float(rng.uniform(16.0, 32.0))
        img += (streaks + sheen)[:, :, None]
    elif style == "granite_laminate":
        bases = [
            np.array([218, 214, 208]),
            np.array([176, 174, 170]),
            np.array([108, 112, 118]),
            np.array([202, 192, 176]),
        ]
        base = bases[int(rng.integers(0, len(bases)))].astype(np.float32)
        img = np.ones((size, size, 3), dtype=np.float32) * base[None, None, :]
        n1 = _smooth_noise(size, size, 12, 12, rng)
        n2 = _smooth_noise(size, size, 40, 40, rng)
        veins = np.exp(-((n1 * 2.4 + n2 * 0.9) ** 2) * 3.2) * float(rng.uniform(-24.0, -10.0))
        flecks = rng.choice([-18.0, 0.0, 0.0, 0.0, 0.0, 14.0], size=(size // 2, size // 2, 1)).astype(np.float32)
        flecks = cv2.resize(flecks, (size, size), interpolation=cv2.INTER_NEAREST)
        img += (n1 * 8.0 + veins)[:, :, None] + flecks[:, :, None]
    else:
        bases = [
            np.array([230, 228, 222]),
            np.array([196, 214, 206]),
            np.array([198, 210, 224]),
            np.array([124, 126, 130]),
            np.array([216, 198, 176]),
        ]
        base = bases[int(rng.integers(0, len(bases)))].astype(np.float32)
        img = np.ones((size, size, 3), dtype=np.float32) * base[None, None, :]
        img += _smooth_noise(size, size, 18, 18, rng)[:, :, None] * 6.0
        if rng.random() < 0.65:
            seam_y = int(rng.uniform(0.12, 0.88) * size)
            img[seam_y : seam_y + 4, :] *= 0.72
    return np.clip(img, 0, 255).astype(np.uint8)


def generate_store_rack_or_shelf(size: int, rng: np.random.Generator) -> np.ndarray:
    style = str(rng.choice(["wire_rack", "plastic_slat_rack", "gondola_shelf"]))
    if style == "wire_rack":
        under_colors = [np.array([76, 80, 86]), np.array([112, 108, 102]), np.array([148, 142, 134]), np.array([62, 66, 72])]
        wire_colors = [np.array([220, 222, 226]), np.array([186, 190, 196]), np.array([48, 52, 58]), np.array([186, 68, 62])]
        under = under_colors[int(rng.integers(0, len(under_colors)))].astype(np.float32)
        wire = wire_colors[int(rng.integers(0, len(wire_colors)))].astype(np.float32)
        img = np.ones((size, size, 3), dtype=np.float32) * under[None, None, :]
        img += _smooth_noise(size, size, 16, 16, rng)[:, :, None] * 10.0
        step_x = int(rng.integers(size // 18, size // 10))
        step_y = int(rng.integers(size // 12, size // 6))
        thick = max(3, size // 160)
        for y in range(step_y // 2, size, step_y):
            img[min(size - 1, y + thick + 2) : min(size, y + thick + 8), :] *= 0.72
            img[max(0, y - thick) : min(size, y + thick), :] = wire
        for x in range(step_x // 2, size, step_x):
            img[:, min(size - 1, x + thick + 2) : min(size, x + thick + 6)] *= 0.78
            img[:, max(0, x - thick // 2) : min(size, x + thick // 2 + 1)] = wire * 0.94
    elif style == "plastic_slat_rack":
        palettes = [np.array([214, 218, 222]), np.array([78, 126, 184]), np.array([188, 72, 68]), np.array([74, 146, 98])]
        base = palettes[int(rng.integers(0, len(palettes)))].astype(np.float32)
        img = np.ones((size, size, 3), dtype=np.float32) * base[None, None, :]
        slat_step = int(rng.integers(size // 16, size // 9))
        for y in range(0, size, slat_step):
            img[y : min(size, y + max(4, slat_step // 5)), :] *= float(rng.uniform(0.45, 0.62))
        img += _smooth_noise(size, size, 24, 24, rng)[:, :, None] * 5.0
    else:
        bases = [np.array([232, 232, 228]), np.array([208, 212, 216]), np.array([194, 186, 174]), np.array([92, 96, 102])]
        base = bases[int(rng.integers(0, len(bases)))].astype(np.float32)
        img = np.ones((size, size, 3), dtype=np.float32) * base[None, None, :]
        img += _smooth_noise(size, size, 128, 16, rng)[:, :, None] * 4.0
        img[: int(rng.uniform(0.08, 0.24) * size), :] *= float(rng.uniform(0.74, 0.88))
        lip_y = int(rng.uniform(0.80, 0.92) * size)
        img[lip_y : lip_y + 5, :] *= 0.60
        img[lip_y + 5 :, :] *= float(rng.uniform(0.84, 0.94))
    return np.clip(img, 0, 255).astype(np.uint8)


def generate_patterned_mat_or_cloth(size: int, rng: np.random.Generator) -> np.ndarray:
    style = str(rng.choice(["checkered_taplak", "woven_mat", "cardboard_desk"]))
    if style == "checkered_taplak":
        pairs = [
            (np.array([234, 232, 228]), np.array([194, 108, 104])),
            (np.array([232, 234, 236]), np.array([112, 146, 186])),
            (np.array([232, 230, 222]), np.array([124, 162, 128])),
            (np.array([226, 220, 210]), np.array([162, 134, 104])),
        ]
        c1, c2 = pairs[int(rng.integers(0, len(pairs)))]
        cell = int(rng.integers(size // 16, size // 8))
        yy, xx = np.mgrid[0:size, 0:size]
        w2 = (((xx // cell) % 2) + ((yy // cell) % 2)).astype(np.float32) * 0.45
        img = c1[None, None, :] * (1.0 - w2[:, :, None]) + c2[None, None, :] * w2[:, :, None]
        if rng.random() < 0.55:
            M = cv2.getRotationMatrix2D((size / 2.0, size / 2.0), float(rng.uniform(-16.0, 16.0)), 1.25)
            img = cv2.warpAffine(img, M, (size, size), borderMode=cv2.BORDER_REFLECT_101)
    elif style == "woven_mat":
        palettes = [np.array([196, 174, 134]), np.array([186, 182, 174]), np.array([102, 110, 120]), np.array([170, 178, 164])]
        base = palettes[int(rng.integers(0, len(palettes)))].astype(np.float32)
        img = np.ones((size, size, 3), dtype=np.float32) * base[None, None, :]
        yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
        f = float(rng.uniform(0.35, 0.75)) * (640.0 / float(size))
        weave = (np.sin(xx * f) * np.cos(yy * f * 0.3) + np.sin(yy * f) * np.cos(xx * f * 0.3)) * 6.5
        img += weave[:, :, None] + _smooth_noise(size, size, 16, 16, rng)[:, :, None] * 7.0
    else:
        palettes = [np.array([184, 152, 116]), np.array([154, 126, 94]), np.array([84, 88, 94]), np.array([212, 204, 192])]
        base = palettes[int(rng.integers(0, len(palettes)))].astype(np.float32)
        img = np.ones((size, size, 3), dtype=np.float32) * base[None, None, :]
        img += _smooth_noise(size, size, 24, 24, rng)[:, :, None] * 8.0
        img += rng.normal(0.0, 3.5, size=(size, size, 1)).astype(np.float32)
    return np.clip(img, 0, 255).astype(np.uint8)


def add_background_clutter(surface_rgb: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Add realistic non-SKU indoor distractors (table edges, papers, bowls/coasters, shadows)."""
    img = surface_rgb.copy()
    h, w = img.shape[:2]

    # 1) Table / shelf edge transition showing floor/wall behind the table
    if rng.random() < 0.30:
        edge_side = str(rng.choice(["top", "bottom", "left", "right"]))
        depth = int(rng.uniform(0.06, 0.18) * w)
        col = tuple(int(c) for c in rng.integers(35, 160, size=3))
        if edge_side == "top":
            cv2.rectangle(img, (0, 0), (w, depth), col, -1)
            cv2.line(img, (0, depth), (w, depth), (30, 30, 30), 3)
        elif edge_side == "bottom":
            cv2.rectangle(img, (0, h - depth), (w, h), col, -1)
            cv2.line(img, (0, h - depth), (w, h - depth), (30, 30, 30), 3)
        elif edge_side == "left":
            cv2.rectangle(img, (0, 0), (depth, h), col, -1)
            cv2.line(img, (depth, 0), (depth, h), (30, 30, 30), 3)
        else:
            cv2.rectangle(img, (w - depth, 0), (w, h), col, -1)
            cv2.line(img, (w - depth, 0), (w - depth, h), (30, 30, 30), 3)

    # 2) Subtle non-SKU rectangular/circular tabletop objects (receipt/paper/coaster/plate edge)
    if rng.random() < 0.35:
        n_clutter = int(rng.integers(1, 3))
        overlay = img.copy()
        for _ in range(n_clutter):
            col = tuple(int(c) for c in rng.integers(50, 235, size=3))
            if rng.random() < 0.6:
                cx, cy = int(rng.integers(0, w)), int(rng.integers(0, h))
                rw, rh = int(rng.integers(40, 140)), int(rng.integers(30, 120))
                ang = float(rng.uniform(-45, 45))
                box = cv2.boxPoints(((cx, cy), (rw, rh), ang)).astype(np.int32)
                cv2.fillConvexPoly(overlay, box, col)
            else:
                cx, cy = int(rng.integers(0, w)), int(rng.integers(0, h))
                rad = int(rng.integers(25, 75))
                cv2.circle(overlay, (cx, cy), rad, col, -1)
        overlay = cv2.GaussianBlur(overlay, (5, 5), 1.2)
        alpha_c = float(rng.uniform(0.45, 0.85))
        img = cv2.addWeighted(overlay, alpha_c, img, 1.0 - alpha_c, 0)

    return img


def apply_indoor_lighting_to_surface(
    surface_rgb: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, tuple[float, float]]:
    h, w = surface_rgb.shape[:2]
    img = surface_rgb.astype(np.float32)

    angle = float(rng.uniform(0.0, 2.0 * math.pi))
    dx, dy = math.cos(angle), math.sin(angle)

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    nx = (xx / float(w)) * 2.0 - 1.0
    ny = (yy / float(h)) * 2.0 - 1.0

    grad_strength = float(rng.uniform(0.08, 0.25))
    illum = 1.0 - grad_strength * (nx * dx + ny * dy)

    # Occasional soft architectural shadow (window / shelf / person shadow)
    if rng.random() < 0.40:
        sh_ang = float(rng.uniform(0.0, math.pi))
        proj = nx * math.cos(sh_ang) + ny * math.sin(sh_ang)
        cutoff = float(rng.uniform(-0.5, 0.5))
        softness = float(rng.uniform(0.08, 0.30))
        shadow_band = 1.0 / (1.0 + np.exp(-(proj - cutoff) / softness))
        illum *= 1.0 - shadow_band * float(rng.uniform(0.12, 0.30))

    vig = 1.0 - float(rng.uniform(0.04, 0.16)) * (nx * nx + ny * ny) * 0.5

    # Wider realistic indoor white-balance range (cool store LED to warm tungsten room light)
    warmth = float(rng.uniform(-0.11, 0.12))
    brightness = float(rng.uniform(0.76, 1.20))
    ambient_tint = np.array(
        [brightness * (1.0 + warmth), brightness, brightness * (1.0 - warmth * 0.95)],
        dtype=np.float32,
    )

    img = img * (illum * vig)[:, :, None] * ambient_tint[None, None, :]
    return np.clip(img, 0, 255).astype(np.uint8), ambient_tint, (dx, dy)


def ensure_background_bank(
    bg_dir: Path,
    target_count: int = 40,
    bg_size: int = 1024,
    seed: int = 101,
) -> list[Path]:
    bg_dir.mkdir(parents=True, exist_ok=True)
    existing = sorted(p for p in bg_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    if len(existing) >= target_count:
        return existing

    rng = np.random.default_rng(seed)
    generators = [
        ("wood_table", generate_wood_table),
        ("ceramic_tile", generate_indonesian_ceramic_tile),
        ("warung_counter", generate_stainless_or_laminate_counter),
        ("store_rack", generate_store_rack_or_shelf),
        ("patterned_mat", generate_patterned_mat_or_cloth),
    ]
    need = target_count - len(existing)
    for i in range(need):
        cat_name, fn = generators[i % len(generators)]
        lit_surf, _, _ = apply_indoor_lighting_to_surface(fn(bg_size, rng), rng)
        grain = rng.normal(0.0, float(rng.uniform(1.5, 3.5)), size=lit_surf.shape).astype(np.float32)
        lit_surf = np.clip(lit_surf.astype(np.float32) + grain, 0, 255).astype(np.uint8)
        out_path = bg_dir / f"bg_{len(existing) + i + 1:02d}_{cat_name}.jpg"
        Image.fromarray(lit_surf).save(out_path, format="JPEG", quality=94)

    return sorted(p for p in bg_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS)


def split_backgrounds_train_val(
    bg_paths: list[Path],
    val_ratio: float,
    rng: np.random.Generator,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Split background photos into disjoint train and val pools."""
    loaded: list[np.ndarray] = []
    for p in bg_paths:
        try:
            with Image.open(p) as im:
                loaded.append(np.asarray(im.convert("RGB")))
        except Exception:
            continue
    idxs = np.arange(len(loaded))
    rng.shuffle(idxs)
    n_val = max(1, int(round(len(loaded) * val_ratio))) if len(loaded) >= 2 else 0
    val_bgs = [loaded[i] for i in idxs[:n_val]]
    train_bgs = [loaded[i] for i in idxs[n_val:]] or val_bgs
    return train_bgs, val_bgs or train_bgs


def sample_background(
    size: int,
    bg_pool: list[np.ndarray],
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, tuple[float, float]]:
    if bg_pool and rng.random() < 0.85:
        src = bg_pool[int(rng.integers(0, len(bg_pool)))]
        bh, bw = src.shape[:2]
        min_side = min(bh, bw)
        crop_side = int(rng.uniform(0.55, 1.0) * min_side)
        x0 = int(rng.integers(0, max(1, bw - crop_side + 1)))
        y0 = int(rng.integers(0, max(1, bh - crop_side + 1)))
        patch = src[y0 : y0 + crop_side, x0 : x0 + crop_side]
        k = int(rng.integers(0, 4))
        if k:
            patch = np.rot90(patch, k)
        if rng.random() < 0.5:
            patch = np.fliplr(patch)
        base = cv2.resize(patch, (size, size), interpolation=cv2.INTER_AREA)
    else:
        gen_fns = [
            generate_wood_table,
            generate_indonesian_ceramic_tile,
            generate_stainless_or_laminate_counter,
            generate_store_rack_or_shelf,
            generate_patterned_mat_or_cloth,
        ]
        base = gen_fns[int(rng.integers(0, len(gen_fns)))](size, rng)

    if rng.random() < 0.45:
        base = add_background_clutter(base, rng)

    return apply_indoor_lighting_to_surface(base, rng)


# ---------------------------------------------------------------------------
# Cutout Loading & Cutout-Disjoint Train/Val Split (Zero Leakage)
# ---------------------------------------------------------------------------


def load_and_split_cutouts(
    clean_views_dir: Path,
    val_cutout_ratio: float = 0.20,
    max_cache_dim: int = 640,
    alpha_threshold: int = 15,
) -> tuple[list[str], dict[int, list[CutoutItem]], dict[int, list[CutoutItem]]]:
    """Load valid cutouts and partition each SKU into disjoint train vs. val angle pools.

    Holds out a contiguous temporal wedge of panning video frames + held-out static
    photos strictly for `val` so adjacent near-duplicate frames do not leak across splits.
    """
    class_dirs = sorted(p for p in clean_views_dir.iterdir() if p.is_dir())
    if not class_dirs:
        raise FileNotFoundError(f"No product subdirectories found in {clean_views_dir}")

    class_names = [d.name for d in class_dirs]
    train_by_class: dict[int, list[CutoutItem]] = {}
    val_by_class: dict[int, list[CutoutItem]] = {}

    for cid, prod_dir in enumerate(class_dirs):
        items: list[CutoutItem] = []
        for png_path in sorted(prod_dir.glob("*.png")):
            try:
                with Image.open(png_path) as im:
                    rgba = np.asarray(im.convert("RGBA"))
            except Exception:
                continue

            alpha = rgba[:, :, 3]
            fg_mask = alpha > alpha_threshold
            fg_ratio = float(fg_mask.mean())
            if fg_ratio < 0.02 or fg_ratio > 0.97:
                continue

            opaque_ratio = float((alpha > 128).mean())
            mean_fg_alpha = float(alpha[fg_mask].mean()) if fg_mask.any() else 0.0
            if opaque_ratio < 0.03 or mean_fg_alpha < 160.0:
                print(
                    f"  [skip ghost cutout] {prod_dir.name}/{png_path.name} "
                    f"(mean_alpha={mean_fg_alpha:.1f}, opaque={opaque_ratio*100:.2f}%)"
                )
                continue

            ys, xs = np.where(fg_mask)
            if ys.size < 100 or xs.size < 100:
                continue

            h, w = alpha.shape
            y0, y1 = max(0, int(ys.min()) - 2), min(h, int(ys.max()) + 3)
            x0, x1 = max(0, int(xs.min()) - 2), min(w, int(xs.max()) + 3)
            cropped = rgba[y0:y1, x0:x1].copy()

            ch, cw = cropped.shape[:2]
            if max(ch, cw) > max_cache_dim:
                scale = max_cache_dim / float(max(ch, cw))
                cropped = cv2.resize(
                    cropped,
                    (max(16, int(round(cw * scale))), max(16, int(round(ch * scale)))),
                    interpolation=cv2.INTER_AREA,
                )

            m = VIDEO_FRAME_RE.search(png_path.stem)
            items.append(
                CutoutItem(
                    class_id=cid,
                    class_name=prod_dir.name,
                    filename=png_path.name,
                    is_static=(m is None),
                    frame_idx=int(m.group(1)) if m else None,
                    rgba=cropped,
                )
            )

        if len(items) < 2:
            raise RuntimeError(f"Need at least 2 valid cutouts for '{prod_dir.name}'")

        # Split static photos and video frames separately with contiguous temporal holdout
        statics = [it for it in items if it.is_static]
        videos = sorted(
            [it for it in items if not it.is_static],
            key=lambda it: (VIDEO_FRAME_RE.sub("", Path(it.filename).stem), it.frame_idx or 0),
        )

        n_val_static = max(1, int(round(len(statics) * val_cutout_ratio))) if len(statics) >= 3 else 0
        val_statics = statics[-n_val_static:] if n_val_static > 0 else []
        train_statics = statics[:-n_val_static] if n_val_static > 0 else statics

        n_val_vid = max(1, int(round(len(videos) * val_cutout_ratio))) if len(videos) >= 4 else 0
        # Hold out a contiguous block from the latter 20% of the panning sequence
        val_videos = videos[-n_val_vid:] if n_val_vid > 0 else []
        train_videos = videos[:-n_val_vid] if n_val_vid > 0 else videos

        tr_pool = train_statics + train_videos
        va_pool = val_statics + val_videos
        if not va_pool:
            va_pool = [tr_pool.pop()]

        train_by_class[cid] = tr_pool
        val_by_class[cid] = va_pool

    return class_names, train_by_class, val_by_class


# ---------------------------------------------------------------------------
# Aggressive Real-World Cutout Domain Randomization
# ---------------------------------------------------------------------------


def add_specular_foil_glare(rgb: np.ndarray, alpha: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Overlay realistic glossy plastic/foil specular highlight streaks inside the cutout."""
    h, w = rgb.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    nx = (xx / max(1.0, float(w))) * 2.0 - 1.0
    ny = (yy / max(1.0, float(h))) * 2.0 - 1.0

    ang = float(rng.uniform(0.0, math.pi))
    center = float(rng.uniform(-0.65, 0.65))
    width = float(rng.uniform(0.06, 0.24))
    proj = nx * math.cos(ang) + ny * math.sin(ang)
    streak = np.exp(-((proj - center) ** 2) / (2.0 * width * width))

    # Modulate streak softly along perpendicular axis so it looks like a natural curved reflection
    perp = -nx * math.sin(ang) + ny * math.cos(ang)
    p_center = float(rng.uniform(-0.5, 0.5))
    streak *= np.exp(-((perp - p_center) ** 2) / (2.0 * float(rng.uniform(0.35, 0.85)) ** 2))

    intensity = float(rng.uniform(45.0, 125.0))
    mask = (alpha > 25.0).astype(np.float32)
    glare = (streak * mask * intensity)[:, :, None]
    # Slightly warm or cool specular highlight color
    glare_tint = np.array([1.0, float(rng.uniform(0.96, 1.0)), float(rng.uniform(0.92, 1.0))], dtype=np.float32)
    return np.clip(rgb + glare * glare_tint[None, None, :], 0.0, 255.0)


def transform_cutout(
    rgba: np.ndarray,
    target_max_side: int,
    ambient_tint: np.ndarray,
    rng: np.random.Generator,
    allow_sideways: bool = True,
) -> np.ndarray:
    """Resize with aspect jitter, perspective warp, rotation, foil glare, photometric & edge randomization."""
    h, w = rgba.shape[:2]
    scale = target_max_side / float(max(h, w))

    # Mild aspect-ratio jitter (+/-8%) simulating pack plumpness/crumpling & lens foreshortening
    ar_x = float(rng.uniform(0.92, 1.08))
    ar_y = float(rng.uniform(0.92, 1.08))
    nw = max(22, int(round(w * scale * ar_x)))
    nh = max(22, int(round(h * scale * ar_y)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    work = cv2.resize(rgba, (nw, nh), interpolation=interp)

    # Mild perspective warp (camera angle tilt)
    if rng.random() < 0.72:
        margin = max(6, int(max(nw, nh) * 0.14))
        padded = cv2.copyMakeBorder(
            work, margin, margin, margin, margin, cv2.BORDER_CONSTANT, value=(0, 0, 0, 0)
        )
        ph, pw = padded.shape[:2]
        jitter = min(nw, nh) * float(rng.uniform(0.02, 0.075))
        src = np.array(
            [[margin, margin], [margin + nw, margin], [margin + nw, margin + nh], [margin, margin + nh]],
            dtype=np.float32,
        )
        dst = src + rng.uniform(-jitter, jitter, size=(4, 2)).astype(np.float32)
        H_mat = cv2.getPerspectiveTransform(src, dst)
        work = cv2.warpPerspective(
            padded, H_mat, (pw, ph), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0)
        )

    # Rotation: upright tilt (+/-25 deg) + occasional lying-flat (+/-90 deg)
    if allow_sideways and rng.random() < 0.18:
        base_rot = 90.0 if rng.random() < 0.5 else -90.0
        angle = base_rot + float(rng.uniform(-16.0, 16.0))
    else:
        angle = float(rng.uniform(-25.0, 25.0))

    if abs(angle) > 0.5:
        wh, ww = work.shape[:2]
        rad = math.radians(abs(angle))
        bound_w = int(math.ceil(ww * math.cos(rad) + wh * math.sin(rad))) + 4
        bound_h = int(math.ceil(wh * math.cos(rad) + ww * math.sin(rad))) + 4
        M = cv2.getRotationMatrix2D((ww / 2.0, wh / 2.0), angle, 1.0)
        M[0, 2] += (bound_w - ww) / 2.0
        M[1, 2] += (bound_h - wh) / 2.0
        work = cv2.warpAffine(
            work, M, (bound_w, bound_h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0)
        )

    ys, xs = np.where(work[:, :, 3] > 15)
    if ys.size == 0 or xs.size == 0:
        return work
    work = work[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1].copy()

    # Strong photometric domain randomization (white balance, gamma, saturation, contrast, brightness)
    rgb = work[:, :, :3].astype(np.float32)
    alpha = work[:, :, 3].astype(np.float32)

    # 1) Non-linear gamma shift (simulates smartphone auto-exposure / HDR differences)
    gamma = float(rng.uniform(0.75, 1.32))
    rgb = np.power(np.clip(rgb / 255.0, 1e-6, 1.0), gamma) * 255.0

    # 2) HSV saturation + very mild hue shift (preserves brand identity while handling camera sensors)
    hsv = cv2.cvtColor(np.clip(rgb, 0, 255).astype(np.uint8), cv2.COLOR_RGB2HSV).astype(np.float32)
    hsv[:, :, 0] = (hsv[:, :, 0] + float(rng.uniform(-4.0, 4.0))) % 180.0
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * float(rng.uniform(0.72, 1.32)), 0.0, 255.0)
    rgb = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB).astype(np.float32)

    # 3) Contrast, brightness & scene ambient color-temperature matching
    match_tint = 0.45 + 0.55 * ambient_tint
    contrast = float(rng.uniform(0.80, 1.22))
    bright_shift = float(rng.uniform(-18.0, 18.0))
    mean_val = rgb[alpha > 20].mean() if np.any(alpha > 20) else 127.0
    rgb = (rgb - mean_val) * contrast + mean_val
    rgb = rgb * match_tint[None, None, :] + bright_shift

    # 4) Synthetic foil/plastic specular glare streaks (40% of cutouts)
    if rng.random() < 0.40:
        rgb = add_specular_foil_glare(rgb, alpha, rng)

    # 5) Variable edge erosion & feathering so YOLO cannot cheat on BiRefNet cutout borders
    erode_px = int(rng.choice([0, 0, 1, 2]))
    if erode_px > 0:
        k = np.ones((erode_px * 2 + 1, erode_px * 2 + 1), dtype=np.uint8)
        alpha = cv2.erode(alpha, k, iterations=1)
    feather_sigma = float(rng.uniform(0.5, 1.8))
    alpha_blur = cv2.GaussianBlur(alpha, (5, 5), feather_sigma)
    alpha = np.minimum(alpha, alpha_blur)

    out = np.empty_like(work)
    out[:, :, :3] = np.clip(rgb, 0, 255).astype(np.uint8)
    out[:, :, 3] = np.clip(alpha, 0, 255).astype(np.uint8)
    return out


def bbox_iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    inter = max(0, ix1 - ix0) * max(0, iy1 - iy0)
    if inter == 0:
        return 0.0
    area_a = max(1, (ax1 - ax0) * (ay1 - ay0))
    area_b = max(1, (bx1 - bx0) * (by1 - by0))
    return float(inter) / float(area_a + area_b - inter)


def mask_to_bbox(mask: np.ndarray) -> tuple[int, int, int, int] | None:
    ys, xs = np.where(mask)
    if ys.size == 0 or xs.size == 0:
        return None
    return (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)


def composite_with_shadow(
    canvas: np.ndarray,
    cutout_rgba: np.ndarray,
    top_left_x: int,
    top_left_y: int,
    light_dir: tuple[float, float],
    rng: np.random.Generator,
) -> None:
    ch, cw = canvas.shape[:2]
    oh, ow = cutout_rgba.shape[:2]

    src_x0, src_y0 = max(0, -top_left_x), max(0, -top_left_y)
    dst_x0, dst_y0 = max(0, top_left_x), max(0, top_left_y)
    copy_w = min(ow - src_x0, cw - dst_x0)
    copy_h = min(oh - src_y0, ch - dst_y0)
    if copy_w <= 0 or copy_h <= 0:
        return

    alpha_full = np.zeros((ch, cw), dtype=np.float32)
    alpha_patch = cutout_rgba[src_y0 : src_y0 + copy_h, src_x0 : src_x0 + copy_w, 3].astype(np.float32) / 255.0
    alpha_full[dst_y0 : dst_y0 + copy_h, dst_x0 : dst_x0 + copy_w] = alpha_patch

    shadow_dist = float(rng.uniform(4.0, 16.0))
    sdx, sdy = int(round(light_dir[0] * shadow_dist)), int(round(light_dir[1] * shadow_dist))
    shifted = cv2.warpAffine(alpha_full, np.float32([[1, 0, sdx], [0, 1, sdy]]), (cw, ch), borderValue=0.0)
    blur_k = int(rng.choice([13, 19, 25, 33]))
    shadow_mask = cv2.GaussianBlur(shifted, (blur_k, blur_k), 0)
    darken = 1.0 - shadow_mask * float(rng.uniform(0.18, 0.42))
    canvas[:, :, :] = np.clip(canvas.astype(np.float32) * darken[:, :, None], 0, 255).astype(np.uint8)

    fg_rgb = cutout_rgba[src_y0 : src_y0 + copy_h, src_x0 : src_x0 + copy_w, :3].astype(np.float32)
    bg_roi = canvas[dst_y0 : dst_y0 + copy_h, dst_x0 : dst_x0 + copy_w].astype(np.float32)
    a3 = alpha_patch[:, :, None]
    canvas[dst_y0 : dst_y0 + copy_h, dst_x0 : dst_x0 + copy_w] = np.clip(
        fg_rgb * a3 + bg_roi * (1.0 - a3), 0, 255
    ).astype(np.uint8)


def apply_camera_degradation(canvas: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Apply realistic smartphone sensor noise, occasional mild blur, and JPEG artifacts."""
    out = canvas
    if rng.random() < 0.60:
        sigma = float(rng.uniform(1.5, 5.5))
        noise = rng.normal(0.0, sigma, size=out.shape).astype(np.float32)
        out = np.clip(out.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    # Occasional mild defocus or handheld motion blur (20% of scenes)
    p_blur = rng.random()
    if p_blur < 0.12:
        out = cv2.GaussianBlur(out, (3, 3), float(rng.uniform(0.5, 1.1)))
    elif p_blur < 0.20:
        klen = int(rng.choice([3, 5]))
        kernel = np.zeros((klen, klen), dtype=np.float32)
        if rng.random() < 0.5:
            kernel[klen // 2, :] = 1.0 / klen
        else:
            kernel[:, klen // 2] = 1.0 / klen
        out = cv2.filter2D(out, -1, kernel)

    # Occasional WhatsApp/web JPEG recompression pass (25% of scenes)
    if rng.random() < 0.25:
        buf = io.BytesIO()
        Image.fromarray(out).save(buf, format="JPEG", quality=int(rng.integers(58, 82)))
        buf.seek(0)
        out = np.asarray(Image.open(buf).convert("RGB"))

    return out


# ---------------------------------------------------------------------------
# Hard-Pair Contrast SKU Sampling & Placement
# ---------------------------------------------------------------------------


def pick_other_sku(
    primary_cid: int,
    class_names: list[str],
    rng: np.random.Generator,
    twin_prob: float = 0.45,
) -> int:
    """Pick another SKU, biasing toward confusable twins (e.g. Indomie <-> Mie Sedaap)."""
    name_to_id = {n: i for i, n in enumerate(class_names)}
    twins = [
        name_to_id[t]
        for t in CONFUSABLE_TWINS.get(class_names[primary_cid], [])
        if t in name_to_id
    ]
    if twins and rng.random() < twin_prob:
        return int(rng.choice(twins))
    others = [i for i in range(len(class_names)) if i != primary_cid]
    return int(rng.choice(others))


def choose_scene_skus(
    bundle_type: str,
    primary_cid: int,
    class_names: list[str],
    rng: np.random.Generator,
) -> list[int]:
    num_classes = len(class_names)
    other_cids = [c for c in range(num_classes) if c != primary_cid]

    if bundle_type == "hard_negative":
        return []
    if bundle_type == "single":
        return [primary_cid]

    if bundle_type == "pair_triplet":
        sub = str(rng.choice(["same_2", "same_3", "mixed_2", "mixed_2_1", "mixed_3"], p=[0.20, 0.15, 0.25, 0.22, 0.18]))
        if sub == "same_2":
            skus = [primary_cid, primary_cid]
        elif sub == "same_3":
            skus = [primary_cid, primary_cid, primary_cid]
        elif sub == "mixed_2":
            skus = [primary_cid, pick_other_sku(primary_cid, class_names, rng, twin_prob=0.50)]
        elif sub == "mixed_2_1":
            skus = [primary_cid, primary_cid, pick_other_sku(primary_cid, class_names, rng, twin_prob=0.50)]
        else:
            b = pick_other_sku(primary_cid, class_names, rng, twin_prob=0.45)
            rem = [c for c in other_cids if c != b]
            skus = [primary_cid, b, int(rng.choice(rem))]
        rng.shuffle(skus)
        return skus

    if bundle_type == "medium_bundle":
        n_total = int(rng.choice([4, 5]))
        pattern = str(rng.choice(["two_sku_counts", "three_sku_mix", "same_sku_bulk", "all_mixed"], p=[0.42, 0.30, 0.13, 0.15]))
        if pattern == "same_sku_bulk":
            skus = [primary_cid] * n_total
        elif pattern == "two_sku_counts":
            b = pick_other_sku(primary_cid, class_names, rng, twin_prob=0.45)
            na = 3 if n_total == 5 else int(rng.choice([2, 3]))
            skus = [primary_cid] * na + [b] * (n_total - na)
        elif pattern == "three_sku_mix":
            b = pick_other_sku(primary_cid, class_names, rng, twin_prob=0.45)
            c = int(rng.choice([x for x in other_cids if x != b]))
            skus = [primary_cid, primary_cid, b, c]
            if n_total == 5:
                skus.append(int(rng.choice([primary_cid, b, c])))
        else:
            b = pick_other_sku(primary_cid, class_names, rng, twin_prob=0.40)
            rem = [x for x in other_cids if x != b]
            extra = rng.choice(rem, size=min(n_total - 2, len(rem)), replace=False).tolist()
            skus = [primary_cid, b] + [int(x) for x in extra]
        rng.shuffle(skus)
        return skus

    if bundle_type == "dense_pile":
        n_total = int(rng.choice([6, 7, 8]))
        pattern = str(rng.choice(["multi_sku_repeats", "two_sku_bulk", "diverse_basket"], p=[0.50, 0.25, 0.25]))
        if pattern == "two_sku_bulk":
            b = pick_other_sku(primary_cid, class_names, rng, twin_prob=0.50)
            na = n_total // 2 + int(rng.choice([0, 1]))
            skus = [primary_cid] * na + [b] * (n_total - na)
        elif pattern == "multi_sku_repeats":
            b = pick_other_sku(primary_cid, class_names, rng, twin_prob=0.45)
            rem = [x for x in other_cids if x != b]
            n_extra = int(rng.choice([1, 2]))
            chosen_set = [primary_cid, b] + [int(x) for x in rng.choice(rem, size=min(n_extra, len(rem)), replace=False)]
            skus = list(chosen_set)
            while len(skus) < n_total:
                skus.append(int(rng.choice(chosen_set)))
        else:
            others = rng.choice(other_cids, size=min(n_total - 1, len(other_cids)), replace=False).tolist()
            skus = [primary_cid] + [int(x) for x in others]
            while len(skus) < n_total:
                skus.append(int(rng.integers(0, num_classes)))
        rng.shuffle(skus)
        return skus

    raise ValueError(f"Unknown bundle_type: {bundle_type}")


def scale_range_for_bundle(bundle_type: str, n_items: int) -> tuple[float, float]:
    if bundle_type == "single":
        return (0.20, 0.65)
    if bundle_type == "pair_triplet":
        return (0.26, 0.50) if n_items == 2 else (0.22, 0.42)
    if bundle_type == "medium_bundle":
        return (0.19, 0.36) if n_items == 4 else (0.17, 0.33)
    if bundle_type == "dense_pile":
        if n_items <= 6:
            return (0.16, 0.32)
        if n_items == 7:
            return (0.14, 0.29)
        return (0.12, 0.26)
    return (0.20, 0.45)


def compute_grid_anchors(n_items: int, img_size: int, rng: np.random.Generator) -> list[tuple[int, int]]:
    if n_items <= 4:
        rows, cols = 2, 2
    elif n_items <= 6:
        rows, cols = (2, 3) if rng.random() < 0.5 else (3, 2)
    else:
        rows, cols = 3, 3

    pad_frac = float(rng.uniform(0.06, 0.14))
    xs = np.linspace(img_size * pad_frac, img_size * (1.0 - pad_frac), cols + 2)[1:-1]
    ys = np.linspace(img_size * pad_frac, img_size * (1.0 - pad_frac), rows + 2)[1:-1]
    anchors = [(int(x), int(y)) for y in ys for x in xs]
    rng.shuffle(anchors)
    return anchors


def compose_scene(
    bundle_type: str,
    primary_cid: int,
    class_names: list[str],
    cutouts_by_class: dict[int, list[CutoutItem]],
    bg_pool: list[np.ndarray],
    img_size: int,
    max_iou: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, list[PlacedInstance], float]:
    canvas, ambient_tint, light_dir = sample_background(img_size, bg_pool, rng)
    sku_list = choose_scene_skus(bundle_type, primary_cid, class_names, rng)
    n_items = len(sku_list)

    if n_items == 0:
        return apply_camera_degradation(canvas, rng), [], 0.0

    chosen_cutouts: list[CutoutItem] = []
    used_per_class: dict[int, set[int]] = {}
    for cid in sku_list:
        pool = cutouts_by_class[cid]
        used = used_per_class.setdefault(cid, set())
        avail = [i for i in range(len(pool)) if i not in used] or list(range(len(pool)))
        idx = int(rng.choice(avail))
        used.add(idx)
        chosen_cutouts.append(pool[idx])

    s_min, s_max = scale_range_for_bundle(bundle_type, n_items)
    same_sku_only = len(set(sku_list)) == 1 and n_items > 1
    anchor_scale = float(rng.uniform(s_min, s_max))

    if n_items >= 4:
        layout_mode = str(rng.choice(["packed_grid", "cluster_organic", "spread"], p=[0.50, 0.35, 0.15]))
    else:
        layout_mode = str(rng.choice(["cluster_horizontal", "cluster_organic", "spread"], p=[0.45, 0.35, 0.20]))

    placed: list[PlacedInstance] = []
    prepared_rgba: list[tuple[CutoutItem, np.ndarray, tuple[int, int]]] = []

    for retry in range(6):
        scale_shrink = 0.88 ** retry
        placed = []
        prepared_rgba = []
        anchors = compute_grid_anchors(n_items, img_size, rng) if n_items >= 4 else []
        success = True

        for i, item in enumerate(chosen_cutouts):
            if same_sku_only:
                item_frac = anchor_scale * float(rng.uniform(0.90, 1.10)) * scale_shrink
            else:
                item_frac = float(rng.uniform(s_min, s_max)) * scale_shrink

            min_px = max(56, int(round(img_size * 0.11)))
            max_px = int(round(img_size * 0.72))
            target_side = max(min_px, min(max_px, int(round(img_size * item_frac))))

            aug_rgba = transform_cutout(
                item.rgba,
                target_max_side=target_side,
                ambient_tint=ambient_tint,
                rng=rng,
                allow_sideways=(n_items == 1 or not same_sku_only),
            )
            oh, ow = aug_rgba.shape[:2]
            if oh >= img_size - 10 or ow >= img_size - 10:
                fit = (img_size - 16) / float(max(oh, ow))
                aug_rgba = cv2.resize(
                    aug_rgba, (max(24, int(ow * fit)), max(24, int(oh * fit))), interpolation=cv2.INTER_AREA
                )
                oh, ow = aug_rgba.shape[:2]

            # Allow subtle frame-edge clipping on 10% of single/pair items for handheld realism
            allow_edge_crop = (n_items <= 2) and (rng.random() < 0.10)
            margin_x = -int(ow * 0.12) if allow_edge_crop else 6
            margin_y = -int(oh * 0.12) if allow_edge_crop else 6
            max_x = max(margin_x, img_size - ow - margin_x)
            max_y = max(margin_y, img_size - oh - margin_y)

            found_pos = None
            max_attempts = 110 if n_items >= 6 else 85

            for attempt in range(max_attempts):
                if layout_mode == "packed_grid" and i < len(anchors) and attempt < 60:
                    ax, ay = anchors[i]
                    tx = int(np.clip(ax - ow // 2 + int(rng.uniform(-0.28, 0.28) * ow), margin_x, max_x))
                    ty = int(np.clip(ay - oh // 2 + int(rng.uniform(-0.28, 0.28) * oh), margin_y, max_y))
                elif i == 0 or layout_mode == "spread" or attempt >= 60:
                    tx = int(rng.integers(margin_x, max_x + 1))
                    ty = int(rng.integers(margin_y, max_y + 1))
                elif layout_mode == "cluster_horizontal":
                    ref = placed[int(rng.integers(0, len(placed)))]
                    rx0, ry0, rx1, ry1 = ref.bbox_xyxy
                    side = 1 if rng.random() < 0.5 else -1
                    gap = int(round(ow * float(rng.uniform(-0.14, 0.14))))
                    tx = (rx1 + gap) if side == 1 else (rx0 - ow - gap)
                    ty = int(round((ry0 + ry1) / 2.0 - oh / 2.0 + rng.uniform(-0.22, 0.22) * oh))
                    tx = int(np.clip(tx, margin_x, max_x))
                    ty = int(np.clip(ty, margin_y, max_y))
                else:
                    ref = placed[int(rng.integers(0, len(placed)))]
                    rcx = (ref.bbox_xyxy[0] + ref.bbox_xyxy[2]) / 2.0
                    rcy = (ref.bbox_xyxy[1] + ref.bbox_xyxy[3]) / 2.0
                    ref_w, ref_h = ref.bbox_xyxy[2] - ref.bbox_xyxy[0], ref.bbox_xyxy[3] - ref.bbox_xyxy[1]
                    ang = float(rng.uniform(0.0, 2.0 * math.pi))
                    tx = int(np.clip(round(rcx + math.cos(ang) * (ref_w + ow) * float(rng.uniform(0.36, 0.60)) - ow / 2.0), margin_x, max_x))
                    ty = int(np.clip(round(rcy + math.sin(ang) * (ref_h + oh) * float(rng.uniform(0.36, 0.60)) - oh / 2.0), margin_y, max_y))

                # Build clipped full-canvas mask
                sx0, sy0 = max(0, -tx), max(0, -ty)
                dx0, dy0 = max(0, tx), max(0, ty)
                cw_copy = min(ow - sx0, img_size - dx0)
                ch_copy = min(oh - sy0, img_size - dy0)
                if cw_copy <= 8 or ch_copy <= 8:
                    continue

                cand_mask = np.zeros((img_size, img_size), dtype=bool)
                cand_mask[dy0 : dy0 + ch_copy, dx0 : dx0 + cw_copy] = (
                    aug_rgba[sy0 : sy0 + ch_copy, sx0 : sx0 + cw_copy, 3] > 20
                )
                cand_area = int(cand_mask.sum())
                if cand_area < 160:
                    continue
                cand_box = mask_to_bbox(cand_mask)
                if cand_box is None:
                    continue

                if any(bbox_iou(cand_box, p.bbox_xyxy) > max_iou for p in placed):
                    continue

                valid_occ = True
                updated_boxes: list[tuple[int, int, int, int]] = []
                for p in placed:
                    rem_mask = p.mask & (~cand_mask)
                    if int(rem_mask.sum()) < 0.65 * p.unoccluded_area:
                        valid_occ = False
                        break
                    new_box = mask_to_bbox(rem_mask)
                    if new_box is None or bbox_iou(cand_box, new_box) > max_iou:
                        valid_occ = False
                        break
                    updated_boxes.append(new_box)

                if not valid_occ:
                    continue

                for a_i in range(len(updated_boxes)):
                    for b_i in range(a_i + 1, len(updated_boxes)):
                        if bbox_iou(updated_boxes[a_i], updated_boxes[b_i]) > max_iou:
                            valid_occ = False
                            break
                    if not valid_occ:
                        break
                if not valid_occ:
                    continue

                found_pos = (tx, ty, cand_box, cand_mask, cand_area, updated_boxes)
                break

            if found_pos is None:
                success = False
                break

            tx, ty, cand_box, cand_mask, cand_area, updated_boxes = found_pos
            for idx_p, p in enumerate(placed):
                p.mask = p.mask & (~cand_mask)
                p.bbox_xyxy = updated_boxes[idx_p]

            placed.append(
                PlacedInstance(
                    class_id=item.class_id,
                    class_name=item.class_name,
                    bbox_xyxy=cand_box,
                    mask=cand_mask,
                    unoccluded_area=cand_area,
                )
            )
            prepared_rgba.append((item, aug_rgba, (tx, ty)))

        if success:
            break

    for (_, aug_rgba, (tx, ty)) in prepared_rgba:
        composite_with_shadow(canvas, aug_rgba, tx, ty, light_dir, rng)

    final_instances: list[PlacedInstance] = []
    for inst in placed:
        tight_box = mask_to_bbox(inst.mask)
        if tight_box is None or (tight_box[2] - tight_box[0]) < 8 or (tight_box[3] - tight_box[1]) < 8:
            continue
        inst.bbox_xyxy = tight_box
        final_instances.append(inst)

    canvas = apply_camera_degradation(canvas, rng)

    max_pair_iou = 0.0
    for i in range(len(final_instances)):
        for j in range(i + 1, len(final_instances)):
            max_pair_iou = max(max_pair_iou, bbox_iou(final_instances[i].bbox_xyxy, final_instances[j].bbox_xyxy))

    return canvas, final_instances, max_pair_iou


# ---------------------------------------------------------------------------
# YOLO Formatting, Portable YAML & Sanity Check Grid
# ---------------------------------------------------------------------------


def instances_to_yolo_lines(instances: list[PlacedInstance], img_size: int) -> list[str]:
    lines: list[str] = []
    inv = 1.0 / float(img_size)
    for inst in instances:
        x0, y0, x1, y1 = inst.bbox_xyxy
        cx = np.clip(((x0 + x1) / 2.0) * inv, 0.0, 1.0)
        cy = np.clip(((y0 + y1) / 2.0) * inv, 0.0, 1.0)
        bw = np.clip((x1 - x0) * inv, 0.0, 1.0)
        bh = np.clip((y1 - y0) * inv, 0.0, 1.0)
        lines.append(f"{inst.class_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
    return lines


def write_portable_data_yaml(out_dir: Path, class_names: list[str]) -> Path:
    yaml_path = out_dir / "data.yaml"
    lines = [
        "path: .",
        "train: ./images/train",
        "val: ./images/val",
        "",
        f"nc: {len(class_names)}",
        "names:",
    ]
    for idx, name in enumerate(class_names):
        lines.append(f"  {idx}: {name}")
    yaml_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return yaml_path


def shorten_sku_name(name: str) -> str:
    parts = name.split("_")
    return name if len(parts) <= 2 else "_".join(parts[:2] + [parts[-1]])


def draw_annotated_tile(img_rgb: np.ndarray, instances: list[PlacedInstance], bundle_type: str) -> Image.Image:
    h, w = img_rgb.shape[:2]
    header_h = 54
    tile = Image.new("RGB", (w, h + header_h), (24, 24, 28))
    tile.paste(Image.fromarray(img_rgb), (0, header_h))
    draw = ImageDraw.Draw(tile)
    font = ImageFont.load_default()

    if not instances:
        draw.text((8, 8), f"[{bundle_type}] total=0 (hard negative)", fill=(255, 210, 120), font=font)
        draw.text((8, 28), "Empty surface - empty .txt label", fill=(200, 200, 205), font=font)
        return tile

    counts = Counter(inst.class_name for inst in instances)
    summary_parts = [f"{cnt}x {shorten_sku_name(name)}" for name, cnt in sorted(counts.items())]
    draw.text((8, 5), f"[{bundle_type}] total={len(instances)} items", fill=(160, 220, 255), font=font)
    draw.text((8, 21), " | ".join(summary_parts[:3])[:100], fill=(245, 245, 245), font=font)
    if len(summary_parts) > 3:
        draw.text((8, 36), " | ".join(summary_parts[3:])[:100], fill=(220, 220, 225), font=font)

    for inst in instances:
        color = CLASS_COLORS_RGB[inst.class_id % len(CLASS_COLORS_RGB)]
        x0, y0, x1, y1 = inst.bbox_xyxy
        ry0, ry1 = y0 + header_h, y1 + header_h
        draw.rectangle([x0, ry0, x1, ry1], outline=color, width=3)
        tag = f"{inst.class_id}:{shorten_sku_name(inst.class_name)}"
        tb = draw.textbbox((0, 0), tag, font=font)
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
        ty = max(header_h, ry0 - th - 5)
        draw.rectangle([x0, ty, min(w, x0 + tw + 6), ty + th + 4], fill=color)
        draw.text((x0 + 3, ty + 2), tag, fill=(255, 255, 255), font=font)
    return tile


def save_sanity_check_grid(
    samples: list[tuple[np.ndarray, list[PlacedInstance], str]],
    out_path: Path,
    grid_rows: int = 4,
    grid_cols: int = 4,
) -> None:
    if not samples:
        return
    tiles = [draw_annotated_tile(img, insts, btype) for img, insts, btype in samples[: grid_rows * grid_cols]]
    tw, th = tiles[0].size
    pad = 8
    sheet = Image.new("RGB", (grid_cols * tw + (grid_cols + 1) * pad, grid_rows * th + (grid_rows + 1) * pad), (16, 16, 20))
    for idx, tile in enumerate(tiles):
        r, c = divmod(idx, grid_cols)
        sheet.paste(tile, (pad + c * (tw + pad), pad + r * (th + pad)))
    sheet.save(out_path, format="JPEG", quality=92)


def build_schedule(num_images: int, val_ratio: float, num_classes: int, rng: np.random.Generator) -> list[tuple[str, str, int]]:
    raw_counts = [(btype, int(round(num_images * frac))) for btype, frac in BUNDLE_QUOTAS]
    diff = num_images - sum(c for _, c in raw_counts)
    raw_counts[0] = (raw_counts[0][0], raw_counts[0][1] + diff)

    schedule: list[tuple[str, str, int]] = []
    class_cursor = 0
    for btype, count in raw_counts:
        val_n = int(round(count * val_ratio))
        splits = ["train"] * (count - val_n) + ["val"] * val_n
        rng.shuffle(splits)
        for sp in splits:
            schedule.append((sp, btype, class_cursor % num_classes))
            class_cursor += 1

    rng.shuffle(schedule)
    return schedule


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Stage 3 (v2): Domain-randomized, cutout-disjoint YOLOv11 dataset composer."
    )
    parser.add_argument("--clean-views-dir", type=Path, default=Path("data/clean_views"))
    parser.add_argument("--backgrounds-dir", type=Path, default=Path("data/backgrounds"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/yolo_dataset"))
    parser.add_argument("--num-images", type=int, default=2800)
    parser.add_argument("--num-backgrounds", type=int, default=40)
    parser.add_argument("--img-size", type=int, default=640)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--val-cutout-ratio", type=float, default=0.20)
    parser.add_argument("--max-iou", type=float, default=0.30)
    parser.add_argument("--jpg-quality", type=int, default=92)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not args.clean_views_dir.exists():
        print(f"ERROR: Clean views directory not found: {args.clean_views_dir}", file=sys.stderr)
        return 1

    rng = np.random.default_rng(args.seed)

    bg_paths = ensure_background_bank(args.backgrounds_dir, target_count=args.num_backgrounds, bg_size=1024, seed=args.seed + 100)
    train_bgs, val_bgs = split_backgrounds_train_val(bg_paths, val_ratio=0.20, rng=rng)
    print(f"Backgrounds split (disjoint): train={len(train_bgs)}, val={len(val_bgs)}")

    class_names, train_cutouts, val_cutouts = load_and_split_cutouts(
        args.clean_views_dir,
        val_cutout_ratio=args.val_cutout_ratio,
        max_cache_dim=args.img_size,
    )
    print("Cutout-disjoint split per SKU (zero leakage between train & val):")
    for cid, cname in enumerate(class_names):
        print(f"  [{cid}] {cname:<32} train_cutouts={len(train_cutouts[cid]):>2} | val_cutouts={len(val_cutouts[cid]):>2}")

    for sub in ("images/train", "images/val", "labels/train", "labels/val"):
        sub_dir = args.out_dir / sub
        if sub_dir.exists():
            shutil.rmtree(sub_dir)
        sub_dir.mkdir(parents=True, exist_ok=True)

    schedule = build_schedule(args.num_images, args.val_ratio, len(class_names), rng)
    sanity_quotas = {"single": 2, "pair_triplet": 3, "medium_bundle": 5, "dense_pile": 4, "hard_negative": 2}
    sanity_samples: list[tuple[np.ndarray, list[PlacedInstance], str]] = []
    sanity_counts: Counter[str] = Counter()

    split_img_counts: Counter[str] = Counter()
    bundle_counts: Counter[str] = Counter()
    item_count_hist: Counter[int] = Counter()
    sku_instance_counts: Counter[str] = Counter()
    twin_cooccur_count = 0
    total_instances = 0
    global_max_iou = 0.0

    for idx, (split, btype, primary_cid) in enumerate(
        tqdm(schedule, desc="Composing v2 domain-randomized scenes", unit="img")
    ):
        cutout_pool = train_cutouts if split == "train" else val_cutouts
        bg_pool = train_bgs if split == "train" else val_bgs

        canvas, instances, max_iou_obs = compose_scene(
            bundle_type=btype,
            primary_cid=primary_cid,
            class_names=class_names,
            cutouts_by_class=cutout_pool,
            bg_pool=bg_pool,
            img_size=args.img_size,
            max_iou=args.max_iou,
            rng=rng,
        )

        stem = f"{btype}_{idx:05d}"
        img_out = args.out_dir / "images" / split / f"{stem}.jpg"
        lbl_out = args.out_dir / "labels" / split / f"{stem}.txt"

        Image.fromarray(canvas).save(img_out, format="JPEG", quality=args.jpg_quality)
        yolo_lines = instances_to_yolo_lines(instances, args.img_size)
        lbl_out.write_text(("\n".join(yolo_lines) + "\n") if yolo_lines else "", encoding="utf-8")

        split_img_counts[split] += 1
        bundle_counts[btype] += 1
        item_count_hist[len(instances)] += 1
        total_instances += len(instances)
        global_max_iou = max(global_max_iou, max_iou_obs)
        present_skus = {inst.class_name for inst in instances}
        if "indomie_mi_goreng_85g" in present_skus and "mie_sedaap_goreng_90g" in present_skus:
            twin_cooccur_count += 1
        for inst in instances:
            sku_instance_counts[inst.class_name] += 1

        if sanity_counts[btype] < sanity_quotas[btype]:
            sanity_samples.append((canvas.copy(), instances, btype))
            sanity_counts[btype] += 1

    yaml_path = write_portable_data_yaml(args.out_dir, class_names)
    grid_path = args.out_dir / "sanity_check_grid.jpg"
    save_sanity_check_grid(sanity_samples, grid_path, grid_rows=4, grid_cols=4)

    stats = {
        "version": "v2_cutout_disjoint_domain_randomized",
        "total_images": args.num_images,
        "img_size": args.img_size,
        "disjoint_cutout_split": {
            cname: {"train": len(train_cutouts[cid]), "val": len(val_cutouts[cid])}
            for cid, cname in enumerate(class_names)
        },
        "disjoint_backgrounds": {"train": len(train_bgs), "val": len(val_bgs)},
        "indomie_miesedaap_cooccurrence_scenes": twin_cooccur_count,
        "splits": dict(split_img_counts),
        "bundle_types": dict(bundle_counts),
        "items_per_image_histogram": {str(k): item_count_hist[k] for k in sorted(item_count_hist)},
        "total_instances": total_instances,
        "avg_instances_per_image": round(total_instances / max(1, args.num_images), 3),
        "max_observed_pairwise_iou": round(global_max_iou, 4),
        "instances_per_sku": {name: sku_instance_counts[name] for name in class_names},
    }
    stats_path = args.out_dir / "dataset_stats.json"
    stats_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")

    print("\n=== Stage 3 (v2) Domain-Randomized YOLO Dataset Summary ===")
    print(f"Images generated     : {args.num_images} (train={split_img_counts['train']}, val={split_img_counts['val']})")
    print(f"Total instances      : {total_instances} (avg {stats['avg_instances_per_image']:.2f} items/img)")
    print(f"Max pairwise IoU     : {global_max_iou:.4f} (cap={args.max_iou:.2f})")
    print(f"Indomie+Sedaap pairs : {twin_cooccur_count} scenes (hard-pair contrast mining)")
    print("Bundle tiers         :", ", ".join(f"{k}={bundle_counts[k]}" for k, _ in BUNDLE_QUOTAS))
    print("\nInstances per SKU:")
    for cid, name in enumerate(class_names):
        print(f"  [{cid}] {name:<32} {sku_instance_counts[name]:>5} boxes")
    print(f"\nPortable YAML        : {yaml_path}")
    print(f"Sanity check grid    : {grid_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
