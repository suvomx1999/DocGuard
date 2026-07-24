"""
download_data.py — Synthetic genuine ID document generator + manifest creation.

Instead of downloading a large external dataset (SIDTD/MIDV-2020 are 1+ GB),
this module generates lightweight synthetic identity documents locally.
Each document is a realistic-looking ID card with:
  - A colored background with rounded borders
  - A synthetic face photo (colored rectangle placeholder)
  - Multiple text fields (name, DOB, ID number, nationality, etc.)
    rendered with actual fonts at varying sizes
  - Field-level bounding box annotations

This gives us ~100 genuine document images across multiple "countries" and
"document types" — enough to demonstrate the full LoRA fine-tuning pipeline
without any network dependency.

Manifest design:
  ONE ROW PER IMAGE with a nested JSON column ("fields") containing all field
  annotations. Each field has: field_name, value, bbox [x, y, w, h].
  This avoids row duplication and keeps the CSV compact.

Usage:
  cd docguard/
  python -m src.download_data          # generates data + manifest + sample viz
"""

import csv
import json
import os
import random
import string
import sys
from pathlib import Path
from typing import Any

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
GENUINE_DIR = DATA_DIR / "genuine"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
MANIFEST_GENUINE_PATH = DATA_DIR / "manifest_genuine.csv"

# ── document "templates" ─────────────────────────────────────────────────
# Each template defines a country, doc type, canvas size, background color
# palette, and a layout of named fields with (x, y, w, h) in pixels.
# The face region is also treated as a field called "photo".

TEMPLATES = [
    {
        "country": "alb", "doc_type": "id",
        "size": (600, 400),
        "bg_colors": [(200, 220, 255), (190, 210, 245)],
        "accent": (40, 60, 140),
        "fields": [
            {"name": "photo",      "bbox": [30, 80, 140, 180], "type": "photo"},
            {"name": "surname",    "bbox": [200, 80, 300, 30],  "type": "text"},
            {"name": "given_name", "bbox": [200, 120, 300, 30], "type": "text"},
            {"name": "dob",        "bbox": [200, 160, 180, 30], "type": "text"},
            {"name": "nationality","bbox": [200, 200, 180, 30], "type": "text"},
            {"name": "id_number",  "bbox": [200, 250, 250, 30], "type": "text"},
            {"name": "expiry",     "bbox": [200, 290, 180, 30], "type": "text"},
            {"name": "signature",  "bbox": [30, 300, 140, 40],  "type": "signature"},
        ],
    },
    {
        "country": "fin", "doc_type": "passport",
        "size": (650, 450),
        "bg_colors": [(240, 235, 220), (235, 228, 210)],
        "accent": (100, 40, 40),
        "fields": [
            {"name": "photo",      "bbox": [35, 100, 150, 190], "type": "photo"},
            {"name": "surname",    "bbox": [220, 100, 320, 30], "type": "text"},
            {"name": "given_name", "bbox": [220, 140, 320, 30], "type": "text"},
            {"name": "dob",        "bbox": [220, 180, 200, 30], "type": "text"},
            {"name": "sex",        "bbox": [440, 180, 80, 30],  "type": "text"},
            {"name": "nationality","bbox": [220, 220, 200, 30], "type": "text"},
            {"name": "passport_no","bbox": [220, 270, 260, 30], "type": "text"},
            {"name": "issue_date", "bbox": [220, 310, 180, 30], "type": "text"},
            {"name": "expiry",     "bbox": [220, 350, 180, 30], "type": "text"},
            {"name": "mrz_line1",  "bbox": [30, 400, 590, 20],  "type": "mrz"},
            {"name": "mrz_line2",  "bbox": [30, 422, 590, 20],  "type": "mrz"},
        ],
    },
    {
        "country": "esp", "doc_type": "id",
        "size": (620, 400),
        "bg_colors": [(255, 245, 230), (250, 240, 220)],
        "accent": (160, 50, 30),
        "fields": [
            {"name": "photo",      "bbox": [25, 90, 145, 175], "type": "photo"},
            {"name": "surname",    "bbox": [200, 90, 310, 28],  "type": "text"},
            {"name": "given_name", "bbox": [200, 128, 310, 28], "type": "text"},
            {"name": "dob",        "bbox": [200, 166, 180, 28], "type": "text"},
            {"name": "nationality","bbox": [200, 204, 180, 28], "type": "text"},
            {"name": "id_number",  "bbox": [200, 250, 260, 28], "type": "text"},
            {"name": "expiry",     "bbox": [200, 288, 180, 28], "type": "text"},
            {"name": "signature",  "bbox": [30, 305, 140, 40],  "type": "signature"},
        ],
    },
    {
        "country": "grc", "doc_type": "id",
        "size": (600, 390),
        "bg_colors": [(220, 235, 250), (210, 225, 240)],
        "accent": (20, 60, 120),
        "fields": [
            {"name": "photo",      "bbox": [28, 85, 140, 175], "type": "photo"},
            {"name": "surname",    "bbox": [195, 85, 300, 28],  "type": "text"},
            {"name": "given_name", "bbox": [195, 123, 300, 28], "type": "text"},
            {"name": "dob",        "bbox": [195, 161, 190, 28], "type": "text"},
            {"name": "sex",        "bbox": [400, 161, 80, 28],  "type": "text"},
            {"name": "id_number",  "bbox": [195, 210, 260, 28], "type": "text"},
            {"name": "expiry",     "bbox": [195, 258, 190, 28], "type": "text"},
        ],
    },
    {
        "country": "rus", "doc_type": "passport",
        "size": (640, 440),
        "bg_colors": [(245, 240, 235), (240, 234, 228)],
        "accent": (120, 30, 30),
        "fields": [
            {"name": "photo",      "bbox": [32, 95, 148, 185], "type": "photo"},
            {"name": "surname",    "bbox": [215, 95, 310, 30],  "type": "text"},
            {"name": "given_name", "bbox": [215, 135, 310, 30], "type": "text"},
            {"name": "dob",        "bbox": [215, 175, 190, 30], "type": "text"},
            {"name": "sex",        "bbox": [420, 175, 80, 30],  "type": "text"},
            {"name": "nationality","bbox": [215, 215, 200, 30], "type": "text"},
            {"name": "passport_no","bbox": [215, 265, 260, 30], "type": "text"},
            {"name": "expiry",     "bbox": [215, 305, 190, 30], "type": "text"},
            {"name": "mrz_line1",  "bbox": [30, 390, 580, 20],  "type": "mrz"},
            {"name": "mrz_line2",  "bbox": [30, 412, 580, 20],  "type": "mrz"},
        ],
    },
]

# How many unique documents to generate per template
DOCS_PER_TEMPLATE = 20   # 5 templates × 20 = 100 genuine images total

# ── random data generators ───────────────────────────────────────────────

_FIRSTNAMES = [
    "Anna", "Bjorn", "Carlos", "Diana", "Erik", "Fatima", "Georg", "Hana",
    "Ivan", "Julia", "Klaus", "Lena", "Marco", "Nina", "Oscar", "Petra",
    "Ravi", "Sofia", "Tomas", "Ursula", "Viktor", "Wendy", "Xander", "Yuki",
]
_LASTNAMES = [
    "Mueller", "Johansson", "Garcia", "Papadopoulos", "Ivanov", "Korhonen",
    "Schmidt", "Novak", "Petrov", "Silva", "Larsson", "Rossi", "Dubois",
    "Tanaka", "Park", "Chen", "Williams", "Brown", "Taylor", "Anderson",
]


def _rand_name() -> str:
    return random.choice(_FIRSTNAMES)

def _rand_surname() -> str:
    return random.choice(_LASTNAMES)

def _rand_date(start_year: int = 1960, end_year: int = 2005) -> str:
    y = random.randint(start_year, end_year)
    m = random.randint(1, 12)
    d = random.randint(1, 28)
    return f"{d:02d}.{m:02d}.{y}"

def _rand_id_number(length: int = 9) -> str:
    return "".join(random.choices(string.ascii_uppercase + string.digits, k=length))

def _rand_mrz_line(length: int = 44) -> str:
    chars = string.ascii_uppercase + string.digits + "<"
    return "".join(random.choices(chars, k=length))

def _rand_sex() -> str:
    return random.choice(["M", "F"])


def _generate_field_value(field_name: str) -> str:
    """Generate a plausible random value for a named document field."""
    dispatch = {
        "surname": _rand_surname,
        "given_name": _rand_name,
        "dob": _rand_date,
        "nationality": lambda: random.choice(["ALBANIAN", "FINNISH", "SPANISH", "GREEK", "RUSSIAN"]),
        "id_number": _rand_id_number,
        "passport_no": lambda: _rand_id_number(8),
        "expiry": lambda: _rand_date(2026, 2035),
        "issue_date": lambda: _rand_date(2020, 2025),
        "sex": _rand_sex,
        "mrz_line1": _rand_mrz_line,
        "mrz_line2": _rand_mrz_line,
    }
    gen = dispatch.get(field_name)
    if gen:
        return gen()
    return ""


# ── rendering ────────────────────────────────────────────────────────────

def _draw_gradient_bg(img: np.ndarray, c1: tuple, c2: tuple):
    """Fill image with a vertical linear gradient between two BGR colors."""
    h, w = img.shape[:2]
    for y in range(h):
        t = y / max(h - 1, 1)
        color = tuple(int(a * (1 - t) + b * t) for a, b in zip(c1, c2))
        img[y, :] = color


def _draw_face_placeholder(img: np.ndarray, bbox: list[int]):
    """Draw a stylised face placeholder (oval + shoulders silhouette)."""
    x, y, w, h = bbox
    cx, cy = x + w // 2, y + h // 2

    # Background fill
    cv2.rectangle(img, (x, y), (x + w, y + h), (220, 210, 200), -1)
    cv2.rectangle(img, (x, y), (x + w, y + h), (160, 150, 140), 2)

    # Head oval
    head_rx, head_ry = w // 4, h // 5
    head_cy = cy - h // 8
    skin = (180, 200, 230)
    cv2.ellipse(img, (cx, head_cy), (head_rx, head_ry), 0, 0, 360, skin, -1)

    # Shoulders arc
    shoulder_cy = head_cy + head_ry + h // 6
    cv2.ellipse(img, (cx, shoulder_cy + h // 8), (w // 3, h // 5), 0, 180, 360, skin, -1)


def _put_text_field(img: np.ndarray, text: str, bbox: list[int],
                    font_scale: float = 0.5, color: tuple = (30, 30, 30)):
    """Render text inside a bounding box using OpenCV's built-in font."""
    x, y, w, h = bbox
    # Thin underline to mimic a form field
    cv2.line(img, (x, y + h - 2), (x + w, y + h - 2), (180, 180, 180), 1)
    text_y = y + h - 8
    cv2.putText(img, text, (x + 4, text_y), cv2.FONT_HERSHEY_SIMPLEX,
                font_scale, color, 1, cv2.LINE_AA)


def _put_mrz_field(img: np.ndarray, text: str, bbox: list[int]):
    """Render an MRZ line in a monospace-style font."""
    x, y, w, h = bbox
    cv2.rectangle(img, (x, y), (x + w, y + h), (240, 240, 240), -1)
    cv2.putText(img, text, (x + 2, y + h - 4), cv2.FONT_HERSHEY_PLAIN,
                0.9, (40, 40, 40), 1, cv2.LINE_AA)


def _draw_signature(img: np.ndarray, bbox: list[int]):
    """Draw a random squiggly line to simulate a signature."""
    x, y, w, h = bbox
    n_points = random.randint(6, 12)
    pts = []
    for i in range(n_points):
        px = x + int(w * i / (n_points - 1))
        py = y + h // 2 + random.randint(-h // 3, h // 3)
        pts.append((px, py))
    for i in range(len(pts) - 1):
        cv2.line(img, pts[i], pts[i + 1], (40, 40, 120), 2, cv2.LINE_AA)


def render_document(template: dict, doc_index: int) -> tuple[np.ndarray, list[dict]]:
    """
    Render one synthetic document image from a template definition.

    Returns:
      img       — BGR numpy array of the rendered document
      fields    — list of {field_name, value, bbox} dicts (the manifest record)
    """
    w, h = template["size"]
    img = np.zeros((h, w, 3), dtype=np.uint8)

    # Gradient background
    bg1 = template["bg_colors"][0]
    bg2 = template["bg_colors"][1]
    _draw_gradient_bg(img, bg1, bg2)

    # Rounded border
    accent = template["accent"]
    cv2.rectangle(img, (5, 5), (w - 5, h - 5), accent, 2)

    # Title header
    title = f"{template['country'].upper()} — {template['doc_type'].upper()}"
    cv2.putText(img, title, (20, 45), cv2.FONT_HERSHEY_DUPLEX,
                0.8, accent, 2, cv2.LINE_AA)
    cv2.line(img, (15, 60), (w - 15, 60), accent, 1)

    field_records = []

    for fdef in template["fields"]:
        bbox = list(fdef["bbox"])
        fname = fdef["name"]
        ftype = fdef["type"]

        if ftype == "photo":
            _draw_face_placeholder(img, bbox)
            field_records.append({"field_name": fname, "value": "", "bbox": bbox})

        elif ftype == "signature":
            _draw_signature(img, bbox)
            field_records.append({"field_name": fname, "value": "[signature]", "bbox": bbox})

        elif ftype == "mrz":
            val = _generate_field_value(fname)
            _put_mrz_field(img, val, bbox)
            field_records.append({"field_name": fname, "value": val, "bbox": bbox})

        else:
            val = _generate_field_value(fname)
            # Draw label above the field
            label_y = bbox[1] - 4
            cv2.putText(img, fname.upper().replace("_", " ") + ":",
                        (bbox[0] + 2, label_y), cv2.FONT_HERSHEY_PLAIN,
                        0.7, (120, 120, 120), 1, cv2.LINE_AA)
            _put_text_field(img, val, bbox)
            field_records.append({"field_name": fname, "value": val, "bbox": bbox})

    # Light noise to add realism
    noise = np.random.randint(0, 8, img.shape, dtype=np.uint8)
    img = cv2.add(img, noise)

    return img, field_records


# ── manifest + driver ────────────────────────────────────────────────────

def generate_genuine_dataset(docs_per_template: int = DOCS_PER_TEMPLATE,
                             seed: int = 42) -> Path:
    """
    Generate synthetic genuine ID documents, save images to data/genuine/,
    and write data/manifest_genuine.csv.

    Returns path to the manifest.
    """
    random.seed(seed)
    np.random.seed(seed)

    GENUINE_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []

    for tmpl in TEMPLATES:
        country = tmpl["country"]
        doc_type = tmpl["doc_type"]

        for idx in range(docs_per_template):
            fname = f"{country}_{doc_type}_{idx:03d}.jpg"
            img, fields = render_document(tmpl, idx)

            img_path = GENUINE_DIR / fname
            cv2.imwrite(str(img_path), img, [cv2.IMWRITE_JPEG_QUALITY, 95])

            rel_path = img_path.relative_to(PROJECT_ROOT)
            rows.append({
                "image_path": str(rel_path),
                "doc_type": doc_type,
                "country": country,
                "fields": json.dumps(fields),
            })

    with open(MANIFEST_GENUINE_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["image_path", "doc_type", "country", "fields"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"[generate] Created {len(rows)} genuine document images in {GENUINE_DIR}")
    print(f"[generate] Manifest saved to {MANIFEST_GENUINE_PATH}")
    return MANIFEST_GENUINE_PATH


# ── self-check / stats + visualization ───────────────────────────────────

COUNTRY_NAMES = {
    "alb": "Albania", "fin": "Finland", "esp": "Spain",
    "grc": "Greece", "rus": "Russia",
}


def print_dataset_stats():
    """Print summary statistics from the genuine manifest."""
    if not MANIFEST_GENUINE_PATH.exists():
        print("[stats] Manifest not found — run generate_genuine_dataset() first.")
        return

    with open(MANIFEST_GENUINE_PATH, "r", encoding="utf-8") as f:
        reader = list(csv.DictReader(f))

    total = len(reader)
    doc_types = sorted(set(r["doc_type"] for r in reader))
    countries = sorted(set(r["country"] for r in reader))

    from collections import Counter
    country_counts = Counter(r["country"] for r in reader)
    doctype_counts = Counter(r["doc_type"] for r in reader)

    print("\n" + "=" * 60)
    print("DocGuard — Genuine (Synthetic) Dataset Statistics")
    print("=" * 60)
    print(f"  Total genuine images:   {total}")
    print(f"  Unique document types:  {len(doc_types)}  →  {doc_types}")
    print(f"  Unique countries:       {len(countries)}  →  {countries}")
    print(f"\n  Per-country counts:")
    for code in sorted(country_counts):
        name = COUNTRY_NAMES.get(code, code)
        print(f"    {code} ({name:>10s}): {country_counts[code]}")
    print(f"\n  Per-doctype counts:")
    for dt in sorted(doctype_counts):
        print(f"    {dt:>10s}: {doctype_counts[dt]}")
    print("=" * 60 + "\n")


def save_annotated_sample(index: int = 0):
    """
    Load a genuine image from the manifest, draw its field bounding boxes,
    and save to outputs/sample_genuine_annotated.png.
    """
    if not MANIFEST_GENUINE_PATH.exists():
        print("[viz] Manifest not found.")
        return

    with open(MANIFEST_GENUINE_PATH, "r", encoding="utf-8") as f:
        reader = list(csv.DictReader(f))

    if index >= len(reader):
        index = 0
    sample = reader[index]

    img_path = PROJECT_ROOT / sample["image_path"]
    if not img_path.exists():
        print(f"[viz] Image not found: {img_path}")
        return

    img = cv2.imread(str(img_path))
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    fields = json.loads(sample["fields"])

    fig, ax = plt.subplots(1, 1, figsize=(10, 7))
    ax.imshow(img_rgb)
    ax.set_title(
        f"{sample['image_path']}\n"
        f"Country: {sample['country']} | DocType: {sample['doc_type']} | Fields: {len(fields)}",
        fontsize=11,
    )

    cmap = matplotlib.colormaps.get_cmap("tab10").resampled(max(len(fields), 1))

    for i, field in enumerate(fields):
        x, y, w, h = field["bbox"]
        color = cmap(i % 10)
        rect = patches.Rectangle((x, y), w, h, linewidth=2,
                                  edgecolor=color, facecolor="none")
        ax.add_patch(rect)
        ax.text(x, max(y - 4, 0), field["field_name"],
                fontsize=7, color="white", weight="bold",
                bbox=dict(facecolor=color, alpha=0.75, pad=1, edgecolor="none"))

    ax.axis("off")
    plt.tight_layout()

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUTPUTS_DIR / "sample_genuine_annotated.png"
    fig.savefig(str(out_path), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[viz] Saved annotated sample → {out_path}")


# ── entry point ──────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("Phase 1 — Generate synthetic genuine ID documents")
    print("=" * 60 + "\n")

    generate_genuine_dataset()
    print_dataset_stats()
    save_annotated_sample()

    print("[Phase 1] Done.  Check outputs/sample_genuine_annotated.png")


if __name__ == "__main__":
    main()
