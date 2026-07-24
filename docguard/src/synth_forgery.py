"""
synth_forgery.py — Synthetic forgery generation pipeline.

Implements five forgery generators that take genuine document images (from
Phase 1) and produce tampered variants. Each generator returns:
  - tampered_image  (BGR numpy array, same shape as input)
  - tamper_mask     (binary uint8 array, 255 where tampered, 0 elsewhere)
  - tamper_bbox     [x, y, w, h] of the tampered region
  - reason_text     short natural-language explanation

Forgery types:
  1. copy_move       — duplicate a field region elsewhere on the same document
  2. splice          — paste a field from a different document onto this one
  3. font_tamper     — re-render a text field in a different font + JPEG recompress
  4. photo_sub       — swap the ID photo with a different synthetic face
  5. screen_recapture— simulate photographing a screen: moiré, warp, glare, blur

Driver function `generate_all_forgeries()` iterates the genuine manifest,
produces ~5 forged variants per image, and writes data/manifest_forged.csv.

Usage:
  cd docguard/
  python -m src.synth_forgery
"""

import csv
import json
import math
import os
import random
import string
from collections import Counter
from pathlib import Path
from typing import Any, Optional

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
GENUINE_DIR = DATA_DIR / "genuine"
FORGED_DIR = DATA_DIR / "forged"
MASKS_DIR = DATA_DIR / "forged_masks"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
MANIFEST_GENUINE_PATH = DATA_DIR / "manifest_genuine.csv"
MANIFEST_FORGED_PATH = DATA_DIR / "manifest_forged.csv"


# ═══════════════════════════════════════════════════════════════════════════
# 1. COPY-MOVE forgery
# ═══════════════════════════════════════════════════════════════════════════

def copy_move(image: np.ndarray, fields: list[dict]) -> tuple[np.ndarray, np.ndarray, list[int], str]:
    """
    Pick a text field, copy its pixel region, and paste it at a random
    non-overlapping location within the document. This simulates duplicating
    information (e.g., copying a name or number to a different position).

    The pasted region is slightly blended at the edges to make the forgery
    less obvious (but the mask still covers the full pasted area).
    """
    img = image.copy()
    h, w = img.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)

    # Pick a text-type field (skip photo/signature — they're too distinctive)
    text_fields = [f for f in fields if f["field_name"] not in ("photo", "signature")
                   and f["bbox"][2] > 10 and f["bbox"][3] > 10]
    if not text_fields:
        text_fields = [f for f in fields if f["bbox"][2] > 10 and f["bbox"][3] > 10]
    if not text_fields:
        return img, mask, [0, 0, 0, 0], "no suitable field to copy"

    src_field = random.choice(text_fields)
    sx, sy, sw, sh = src_field["bbox"]

    # Clamp source region to image bounds
    sx, sy = max(sx, 0), max(sy, 0)
    sw = min(sw, w - sx)
    sh = min(sh, h - sy)

    patch = img[sy:sy+sh, sx:sx+sw].copy()

    # Find a non-overlapping destination by trying random positions
    for _ in range(50):
        dx = random.randint(10, max(w - sw - 10, 11))
        dy = random.randint(10, max(h - sh - 10, 11))
        # Check no overlap with source
        if abs(dx - sx) > sw or abs(dy - sy) > sh:
            break

    # Paste with slight Gaussian blur on edges to partially hide seams
    blended = cv2.GaussianBlur(patch, (3, 3), 0.8)
    img[dy:dy+sh, dx:dx+sw] = blended
    mask[dy:dy+sh, dx:dx+sw] = 255

    bbox = [dx, dy, sw, sh]
    reason = (f"Copy-move forgery: the '{src_field['field_name']}' field region "
              f"was duplicated and pasted at position ({dx},{dy}).")
    return img, mask, bbox, reason


# ═══════════════════════════════════════════════════════════════════════════
# 2. SPLICE forgery
# ═══════════════════════════════════════════════════════════════════════════

def splice(image_a: np.ndarray, fields_a: list[dict],
           image_b: np.ndarray, fields_b: list[dict]
           ) -> tuple[np.ndarray, np.ndarray, list[int], str]:
    """
    Take a field region from document B and paste it onto the matching field
    location in document A. Simulates replacing a name/DOB/number with data
    from a different person's document.

    We match by field_name; if no common text fields exist, we fall back to
    pasting any field region from B onto A at the same coordinates.
    """
    img = image_a.copy()
    h, w = img.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)

    # Find overlapping text fields between the two documents
    names_a = {f["field_name"] for f in fields_a if f["field_name"] not in ("photo", "signature")}
    candidates_b = [f for f in fields_b if f["field_name"] in names_a
                    and f["bbox"][2] > 10 and f["bbox"][3] > 10]

    if not candidates_b:
        candidates_b = [f for f in fields_b if f["bbox"][2] > 10 and f["bbox"][3] > 10]
    if not candidates_b:
        return img, mask, [0, 0, 0, 0], "no suitable field to splice"

    donor_field = random.choice(candidates_b)
    bx, by, bw, bh = donor_field["bbox"]
    hb, wb = image_b.shape[:2]
    bx, by = max(bx, 0), max(by, 0)
    bw = min(bw, wb - bx)
    bh = min(bh, hb - by)

    donor_patch = image_b[by:by+bh, bx:bx+bw].copy()

    # Target: find same-name field in A, or use donor coordinates (clamped)
    target_field = next((f for f in fields_a if f["field_name"] == donor_field["field_name"]), None)
    if target_field:
        tx, ty, tw, th = target_field["bbox"]
    else:
        tx, ty, tw, th = bx, by, bw, bh

    tx, ty = max(tx, 0), max(ty, 0)
    tw = min(tw, w - tx)
    th = min(th, h - ty)

    # Resize donor patch to fit the target field dimensions
    if tw > 0 and th > 0:
        resized = cv2.resize(donor_patch, (tw, th), interpolation=cv2.INTER_LINEAR)
        img[ty:ty+th, tx:tx+tw] = resized
        mask[ty:ty+th, tx:tx+tw] = 255

    bbox = [tx, ty, tw, th]
    reason = (f"Splice forgery: the '{donor_field['field_name']}' field was replaced "
              f"with content from a different document.")
    return img, mask, bbox, reason


# ═══════════════════════════════════════════════════════════════════════════
# 3. FONT-TAMPER forgery
# ═══════════════════════════════════════════════════════════════════════════

# OpenCV built-in fonts for variation
_FONTS = [
    cv2.FONT_HERSHEY_SIMPLEX,
    cv2.FONT_HERSHEY_DUPLEX,
    cv2.FONT_HERSHEY_COMPLEX,
    cv2.FONT_HERSHEY_TRIPLEX,
    cv2.FONT_HERSHEY_SCRIPT_SIMPLEX,
    cv2.FONT_HERSHEY_SCRIPT_COMPLEX,
]


def font_tamper(image: np.ndarray, fields: list[dict]
                ) -> tuple[np.ndarray, np.ndarray, list[int], str]:
    """
    Pick a text field, erase its content by filling with the local background
    color, and re-render the text with a visually different font. Then apply
    JPEG recompression to the whole image to blur fine seams — mimicking how
    a real forger might try to hide edits.
    """
    img = image.copy()
    h, w = img.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)

    text_fields = [f for f in fields
                   if f["field_name"] not in ("photo", "signature", "mrz_line1", "mrz_line2")
                   and f.get("value") and len(f["value"]) > 0
                   and f["bbox"][2] > 10 and f["bbox"][3] > 10]
    if not text_fields:
        return img, mask, [0, 0, 0, 0], "no text field available for font tamper"

    target = random.choice(text_fields)
    tx, ty, tw, th = target["bbox"]
    tx, ty = max(tx, 0), max(ty, 0)
    tw = min(tw, w - tx)
    th = min(th, h - ty)

    # Estimate local background color from the 2-pixel border around the field
    border_pixels = []
    for bx in range(max(tx-2, 0), min(tx+tw+2, w)):
        for by_off in [max(ty-2, 0), min(ty+th+1, h-1)]:
            border_pixels.append(img[by_off, bx])
    if border_pixels:
        bg_color = tuple(int(c) for c in np.median(border_pixels, axis=0))
    else:
        bg_color = (240, 240, 240)

    # Erase the field region
    cv2.rectangle(img, (tx, ty), (tx+tw, ty+th), bg_color, -1)

    # Re-render with a different font and slightly altered text
    new_font = random.choice(_FONTS)
    original_text = target["value"]

    # Optionally alter 1-2 characters to simulate a value change
    altered_text = list(original_text)
    if len(altered_text) > 2:
        pos = random.randint(0, len(altered_text) - 1)
        if altered_text[pos].isdigit():
            altered_text[pos] = str((int(altered_text[pos]) + random.randint(1, 5)) % 10)
        elif altered_text[pos].isalpha():
            altered_text[pos] = random.choice(string.ascii_uppercase)
    altered_text = "".join(altered_text)

    font_scale = 0.5
    text_y = ty + th - 8
    cv2.putText(img, altered_text, (tx + 4, text_y), new_font,
                font_scale, (30, 30, 30), 1, cv2.LINE_AA)

    mask[ty:ty+th, tx:tx+tw] = 255

    # JPEG recompression to blur seams
    encode_param = [cv2.IMWRITE_JPEG_QUALITY, random.randint(40, 70)]
    _, encoded = cv2.imencode(".jpg", img, encode_param)
    img = cv2.imdecode(encoded, cv2.IMREAD_COLOR)

    bbox = [tx, ty, tw, th]
    reason = (f"Font-tamper forgery: the '{target['field_name']}' field text was erased "
              f"and re-rendered in a different font (original: '{original_text}', "
              f"altered: '{altered_text}'). JPEG recompression applied to hide seams.")
    return img, mask, bbox, reason


# ═══════════════════════════════════════════════════════════════════════════
# 4. PHOTO SUBSTITUTION forgery
# ═══════════════════════════════════════════════════════════════════════════

def _generate_alternate_face(w: int, h: int) -> np.ndarray:
    """
    Create a synthetic "different face" patch. Since our genuine docs use
    a specific skin-tone oval + shoulder silhouette, we generate a visually
    distinct alternative with different proportions and color.
    """
    patch = np.zeros((h, w, 3), dtype=np.uint8)

    # Different background tint
    bg = (random.randint(200, 240), random.randint(200, 240), random.randint(200, 240))
    patch[:] = bg

    cx, cy = w // 2, h // 2

    # Different skin tone
    skin = (random.randint(140, 200), random.randint(160, 210), random.randint(180, 240))

    # Slightly different head proportions
    head_rx = w // 4 + random.randint(-5, 5)
    head_ry = h // 5 + random.randint(-5, 5)
    head_cy = cy - h // 7
    cv2.ellipse(patch, (cx, head_cy), (head_rx, head_ry), 0, 0, 360, skin, -1)

    shoulder_cy = head_cy + head_ry + h // 5
    cv2.ellipse(patch, (cx, shoulder_cy), (w // 3 + random.randint(-5, 5), h // 5),
                0, 180, 360, skin, -1)

    return patch


def photo_substitution(image: np.ndarray, fields: list[dict]
                       ) -> tuple[np.ndarray, np.ndarray, list[int], str]:
    """
    Find the 'photo' field, replace it with a different synthetic face.
    Simulates swapping the ID holder's photograph with someone else's.
    """
    img = image.copy()
    h, w = img.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)

    photo_field = next((f for f in fields if f["field_name"] == "photo"), None)
    if photo_field is None:
        return img, mask, [0, 0, 0, 0], "no photo field found"

    px, py, pw, ph = photo_field["bbox"]
    px, py = max(px, 0), max(py, 0)
    pw = min(pw, w - px)
    ph = min(ph, h - py)

    new_face = _generate_alternate_face(pw, ph)

    # Add a thin border to simulate a pasted photo
    cv2.rectangle(new_face, (0, 0), (pw-1, ph-1), (140, 140, 140), 2)

    img[py:py+ph, px:px+pw] = new_face
    mask[py:py+ph, px:px+pw] = 255

    bbox = [px, py, pw, ph]
    reason = ("Photo substitution forgery: the ID photo was replaced with a "
              "different face, indicating the document holder's identity was swapped.")
    return img, mask, bbox, reason


# ═══════════════════════════════════════════════════════════════════════════
# 5. SCREEN RECAPTURE forgery
# ═══════════════════════════════════════════════════════════════════════════

def _add_moire_pattern(img: np.ndarray, frequency: float = 0.05,
                       amplitude: int = 15) -> np.ndarray:
    """Overlay a sinusoidal moiré pattern to simulate screen pixel grid."""
    h, w = img.shape[:2]
    y_coords = np.arange(h).reshape(-1, 1)
    x_coords = np.arange(w).reshape(1, -1)

    # Two overlapping sine waves at slightly different angles
    pattern = (amplitude * np.sin(2 * math.pi * frequency * y_coords) +
               amplitude * 0.7 * np.sin(2 * math.pi * frequency * 1.3 * x_coords))
    pattern = pattern.astype(np.float32)

    result = img.astype(np.float32)
    for c in range(3):
        result[:, :, c] = np.clip(result[:, :, c] + pattern, 0, 255)
    return result.astype(np.uint8)


def _add_perspective_warp(img: np.ndarray, strength: float = 0.03) -> np.ndarray:
    """Apply a subtle perspective warp simulating an angled camera view."""
    h, w = img.shape[:2]
    margin_x = int(w * strength)
    margin_y = int(h * strength)

    src_pts = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst_pts = np.float32([
        [random.randint(0, margin_x), random.randint(0, margin_y)],
        [w - random.randint(0, margin_x), random.randint(0, margin_y)],
        [w - random.randint(0, margin_x), h - random.randint(0, margin_y)],
        [random.randint(0, margin_x), h - random.randint(0, margin_y)],
    ])

    M = cv2.getPerspectiveTransform(src_pts, dst_pts)
    warped = cv2.warpPerspective(img, M, (w, h), borderMode=cv2.BORDER_REFLECT)
    return warped


def _add_glare(img: np.ndarray) -> np.ndarray:
    """Add a circular glare hotspot simulating screen reflection."""
    h, w = img.shape[:2]
    cx = random.randint(w // 4, 3 * w // 4)
    cy = random.randint(h // 4, 3 * h // 4)
    radius = random.randint(min(w, h) // 6, min(w, h) // 3)

    Y, X = np.ogrid[:h, :w]
    dist = np.sqrt((X - cx) ** 2 + (Y - cy) ** 2).astype(np.float32)

    glare_mask = np.clip(1.0 - dist / radius, 0, 1) ** 2
    glare_intensity = random.randint(40, 90)

    result = img.astype(np.float32)
    for c in range(3):
        result[:, :, c] = np.clip(result[:, :, c] + glare_intensity * glare_mask, 0, 255)
    return result.astype(np.uint8)


def screen_recapture(image: np.ndarray) -> tuple[np.ndarray, np.ndarray, list[int], str]:
    """
    Simulate a "photo of a screen showing the document": adds moiré pattern,
    perspective warp, glare hotspot, and Gaussian blur. The entire image is
    affected, so the mask covers the full frame.
    """
    img = image.copy()
    h, w = img.shape[:2]

    img = _add_moire_pattern(img, frequency=random.uniform(0.03, 0.08),
                             amplitude=random.randint(10, 25))
    img = _add_perspective_warp(img, strength=random.uniform(0.02, 0.05))
    img = _add_glare(img)

    # Gaussian blur to simulate camera defocus
    ksize = random.choice([3, 5])
    img = cv2.GaussianBlur(img, (ksize, ksize), random.uniform(0.5, 1.5))

    # Slight color shift (screens have different white balance)
    img = img.astype(np.float32)
    img[:, :, 0] *= random.uniform(0.95, 1.05)  # blue channel
    img[:, :, 2] *= random.uniform(0.95, 1.05)  # red channel
    img = np.clip(img, 0, 255).astype(np.uint8)

    mask = np.full((h, w), 255, dtype=np.uint8)
    bbox = [0, 0, w, h]
    reason = ("Screen recapture forgery: the document was displayed on a screen "
              "and re-photographed, introducing moiré patterns, perspective "
              "distortion, glare, and blur artifacts.")
    return img, mask, bbox, reason


# ═══════════════════════════════════════════════════════════════════════════
# DRIVER — generate all forgeries from the genuine manifest
# ═══════════════════════════════════════════════════════════════════════════

def _load_genuine_manifest() -> list[dict]:
    """Load the genuine manifest and parse the fields JSON column."""
    rows = []
    with open(MANIFEST_GENUINE_PATH, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            row["fields_parsed"] = json.loads(row["fields"])
            rows.append(row)
    return rows


def _save_image_and_mask(img: np.ndarray, mask: np.ndarray,
                         img_name: str, mask_name: str):
    """Save a forged image and its binary tamper mask."""
    FORGED_DIR.mkdir(parents=True, exist_ok=True)
    MASKS_DIR.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(FORGED_DIR / img_name), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
    cv2.imwrite(str(MASKS_DIR / mask_name), mask)


def generate_all_forgeries(seed: int = 123) -> Path:
    """
    Main driver: iterate the genuine manifest, generate ~5 forged variants
    per image (one of each forgery type), save images + masks, and write
    data/manifest_forged.csv.

    Forgery allocation per genuine image:
      1× copy_move, 1× splice, 1× font_tamper, 1× photo_sub, 1× screen_recapture

    For splice, we pair each image with a random different genuine image.
    """
    random.seed(seed)
    np.random.seed(seed)

    genuine = _load_genuine_manifest()
    if not genuine:
        print("[forgery] No genuine images found. Run Phase 1 first.")
        return MANIFEST_FORGED_PATH

    print(f"[forgery] Loaded {len(genuine)} genuine images.")

    forged_rows: list[dict[str, Any]] = []
    # Track one sample per forgery type for the triptych visualization
    samples: dict[str, dict] = {}

    for i, row in enumerate(genuine):
        img_path = PROJECT_ROOT / row["image_path"]
        img = cv2.imread(str(img_path))
        if img is None:
            print(f"  [skip] Cannot read {img_path}")
            continue

        fields = row["fields_parsed"]
        base_name = Path(row["image_path"]).stem  # e.g. "alb_id_000"

        # ── 1. copy_move ──
        forged_img, mask, bbox, reason = copy_move(img, fields)
        fname = f"{base_name}_copymove.jpg"
        mname = f"{base_name}_copymove_mask.png"
        _save_image_and_mask(forged_img, mask, fname, mname)
        forged_rows.append(_make_row(fname, mname, row, "copy_move", bbox, reason))
        if "copy_move" not in samples:
            samples["copy_move"] = {"orig": img.copy(), "forged": forged_img.copy(),
                                    "mask": mask.copy(), "reason": reason}

        # ── 2. splice (pair with a random different image) ──
        partner_idx = random.choice([j for j in range(len(genuine)) if j != i])
        partner = genuine[partner_idx]
        partner_img = cv2.imread(str(PROJECT_ROOT / partner["image_path"]))
        if partner_img is not None:
            forged_img, mask, bbox, reason = splice(img, fields,
                                                     partner_img, partner["fields_parsed"])
            fname = f"{base_name}_splice.jpg"
            mname = f"{base_name}_splice_mask.png"
            _save_image_and_mask(forged_img, mask, fname, mname)
            forged_rows.append(_make_row(fname, mname, row, "splice", bbox, reason))
            if "splice" not in samples:
                samples["splice"] = {"orig": img.copy(), "forged": forged_img.copy(),
                                     "mask": mask.copy(), "reason": reason}

        # ── 3. font_tamper ──
        forged_img, mask, bbox, reason = font_tamper(img, fields)
        fname = f"{base_name}_fonttamper.jpg"
        mname = f"{base_name}_fonttamper_mask.png"
        _save_image_and_mask(forged_img, mask, fname, mname)
        forged_rows.append(_make_row(fname, mname, row, "font_tamper", bbox, reason))
        if "font_tamper" not in samples:
            samples["font_tamper"] = {"orig": img.copy(), "forged": forged_img.copy(),
                                      "mask": mask.copy(), "reason": reason}

        # ── 4. photo_substitution ──
        forged_img, mask, bbox, reason = photo_substitution(img, fields)
        fname = f"{base_name}_photosub.jpg"
        mname = f"{base_name}_photosub_mask.png"
        _save_image_and_mask(forged_img, mask, fname, mname)
        forged_rows.append(_make_row(fname, mname, row, "photo_substitution", bbox, reason))
        if "photo_substitution" not in samples:
            samples["photo_substitution"] = {"orig": img.copy(), "forged": forged_img.copy(),
                                              "mask": mask.copy(), "reason": reason}

        # ── 5. screen_recapture ──
        forged_img, mask, bbox, reason = screen_recapture(img)
        fname = f"{base_name}_screenrecap.jpg"
        mname = f"{base_name}_screenrecap_mask.png"
        _save_image_and_mask(forged_img, mask, fname, mname)
        forged_rows.append(_make_row(fname, mname, row, "screen_recapture", bbox, reason))
        if "screen_recapture" not in samples:
            samples["screen_recapture"] = {"orig": img.copy(), "forged": forged_img.copy(),
                                            "mask": mask.copy(), "reason": reason}

    # Write manifest
    fieldnames = ["image_path", "doc_type", "country", "forgery_type",
                  "tamper_bbox", "tamper_mask_path", "reason_text", "source_genuine"]
    with open(MANIFEST_FORGED_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(forged_rows)

    print(f"[forgery] Generated {len(forged_rows)} forged images → {FORGED_DIR}")
    print(f"[forgery] Manifest saved → {MANIFEST_FORGED_PATH}")

    return MANIFEST_FORGED_PATH, samples


def _make_row(fname: str, mname: str, genuine_row: dict,
              forgery_type: str, bbox: list[int], reason: str) -> dict:
    """Build one row for the forged manifest CSV."""
    return {
        "image_path": str(Path("data/forged") / fname),
        "doc_type": genuine_row["doc_type"],
        "country": genuine_row["country"],
        "forgery_type": forgery_type,
        "tamper_bbox": json.dumps(bbox),
        "tamper_mask_path": str(Path("data/forged_masks") / mname),
        "reason_text": reason,
        "source_genuine": genuine_row["image_path"],
    }


# ═══════════════════════════════════════════════════════════════════════════
# SELF-CHECK — triptych visualization + stats
# ═══════════════════════════════════════════════════════════════════════════

def save_forgery_triptychs(samples: dict[str, dict]):
    """
    For each forgery type, save a before / after / mask triptych image
    to outputs/forgery_samples/.
    """
    out_dir = OUTPUTS_DIR / "forgery_samples"
    out_dir.mkdir(parents=True, exist_ok=True)

    for ftype, data in samples.items():
        orig_rgb = cv2.cvtColor(data["orig"], cv2.COLOR_BGR2RGB)
        forged_rgb = cv2.cvtColor(data["forged"], cv2.COLOR_BGR2RGB)
        mask_rgb = cv2.cvtColor(data["mask"], cv2.COLOR_GRAY2RGB)

        fig, axes = plt.subplots(1, 3, figsize=(16, 5))
        axes[0].imshow(orig_rgb)
        axes[0].set_title("Original (Genuine)", fontsize=11)
        axes[0].axis("off")

        axes[1].imshow(forged_rgb)
        axes[1].set_title(f"Forged ({ftype})", fontsize=11)
        axes[1].axis("off")

        axes[2].imshow(mask_rgb)
        axes[2].set_title("Tamper Mask", fontsize=11)
        axes[2].axis("off")

        fig.suptitle(f"Forgery type: {ftype}\n{data['reason'][:100]}...",
                     fontsize=9, y=0.02)
        plt.tight_layout(rect=[0, 0.06, 1, 1])

        save_path = out_dir / f"triptych_{ftype}.png"
        fig.savefig(str(save_path), dpi=120, bbox_inches="tight")
        plt.close(fig)
        print(f"  [viz] Saved triptych → {save_path}")


def print_forgery_stats():
    """Print forgery class balance and totals from the forged manifest."""
    if not MANIFEST_FORGED_PATH.exists():
        print("[stats] Forged manifest not found.")
        return

    with open(MANIFEST_FORGED_PATH, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    total = len(rows)
    type_counts = Counter(r["forgery_type"] for r in rows)

    print("\n" + "=" * 60)
    print("DocGuard — Forged Dataset Statistics")
    print("=" * 60)
    print(f"  Total forged images: {total}")
    print(f"\n  Per forgery-type counts:")
    for ft in sorted(type_counts):
        pct = 100 * type_counts[ft] / total
        print(f"    {ft:>22s}: {type_counts[ft]:>4d}  ({pct:.1f}%)")
    print("=" * 60 + "\n")


# ═══════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════

def main():
    print("=" * 60)
    print("Phase 2 — Synthetic forgery generation")
    print("=" * 60 + "\n")

    result = generate_all_forgeries()
    if isinstance(result, tuple):
        manifest_path, samples = result
    else:
        print("[forgery] Generation failed.")
        return

    print_forgery_stats()
    save_forgery_triptychs(samples)

    print("\n[Phase 2] Done.  Check outputs/forgery_samples/ for triptychs.")


if __name__ == "__main__":
    main()
