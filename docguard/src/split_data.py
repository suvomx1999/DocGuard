"""
split_data.py — Merge manifests, train/val/test split, and adversarial eval set.

Phase 3 pipeline:
  1. Merge genuine + forged manifests → data/manifest_full.csv
     with a unified schema and binary `is_tampered` label.
  2. Split by UNIQUE SOURCE DOCUMENT into train / val / test (70/15/15).
     All images derived from the same genuine document stay in the same split
     — no data leakage between splits.
  3. Build an adversarial/noisy eval set from the test split using
     albumentations (blur, rotation, JPEG recompression, low-light).
     Saved as data/manifest_test_adversarial.csv. NEVER used in training.

Usage:
  cd docguard/
  python -m src.split_data
"""

import csv
import json
import os
import random
from collections import Counter
from pathlib import Path
from typing import Any

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"

MANIFEST_GENUINE = DATA_DIR / "manifest_genuine.csv"
MANIFEST_FORGED = DATA_DIR / "manifest_forged.csv"
MANIFEST_FULL = DATA_DIR / "manifest_full.csv"
MANIFEST_TRAIN = DATA_DIR / "manifest_train.csv"
MANIFEST_VAL = DATA_DIR / "manifest_val.csv"
MANIFEST_TEST = DATA_DIR / "manifest_test.csv"
MANIFEST_TEST_ADV = DATA_DIR / "manifest_test_adversarial.csv"
ADV_DIR = DATA_DIR / "adversarial"

# Unified manifest columns
FULL_COLUMNS = [
    "image_path", "doc_type", "country", "is_tampered",
    "forgery_type", "tamper_bbox", "tamper_mask_path", "reason_text",
    "source_genuine", "split",
]


# ═══════════════════════════════════════════════════════════════════════════
# Step 1: Merge genuine + forged
# ═══════════════════════════════════════════════════════════════════════════

def merge_manifests() -> list[dict]:
    """
    Load both manifests and unify into a single list of dicts with a
    consistent schema. Genuine images get is_tampered=0, forged get 1.
    """
    rows = []

    # Genuine images
    with open(MANIFEST_GENUINE, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append({
                "image_path": r["image_path"],
                "doc_type": r["doc_type"],
                "country": r["country"],
                "is_tampered": "0",
                "forgery_type": "none",
                "tamper_bbox": "[]",
                "tamper_mask_path": "",
                "reason_text": "Genuine document — no tampering detected.",
                "source_genuine": r["image_path"],
                "split": "",
            })

    # Forged images
    with open(MANIFEST_FORGED, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append({
                "image_path": r["image_path"],
                "doc_type": r["doc_type"],
                "country": r["country"],
                "is_tampered": "1",
                "forgery_type": r["forgery_type"],
                "tamper_bbox": r["tamper_bbox"],
                "tamper_mask_path": r["tamper_mask_path"],
                "reason_text": r["reason_text"],
                "source_genuine": r["source_genuine"],
                "split": "",
            })

    print(f"[merge] Merged {len(rows)} total images "
          f"({sum(1 for r in rows if r['is_tampered']=='0')} genuine + "
          f"{sum(1 for r in rows if r['is_tampered']=='1')} forged)")
    return rows


# ═══════════════════════════════════════════════════════════════════════════
# Step 2: Split by source document
# ═══════════════════════════════════════════════════════════════════════════

def split_by_source(rows: list[dict], train_frac: float = 0.70,
                    val_frac: float = 0.15, seed: int = 42) -> list[dict]:
    """
    Assign each row to train/val/test based on the unique source genuine
    image. All images sharing the same source_genuine go to the same split.

    This prevents a document's genuine version from being in train while
    its forged variants appear in test — which would be data leakage.
    """
    random.seed(seed)

    # Collect unique source documents
    sources = sorted(set(r["source_genuine"] for r in rows))
    random.shuffle(sources)

    n = len(sources)
    n_train = int(n * train_frac)
    n_val = int(n * val_frac)

    train_sources = set(sources[:n_train])
    val_sources = set(sources[n_train:n_train + n_val])
    test_sources = set(sources[n_train + n_val:])

    for r in rows:
        src = r["source_genuine"]
        if src in train_sources:
            r["split"] = "train"
        elif src in val_sources:
            r["split"] = "val"
        else:
            r["split"] = "test"

    split_counts = Counter(r["split"] for r in rows)
    print(f"[split] Source documents: {len(train_sources)} train / "
          f"{len(val_sources)} val / {len(test_sources)} test")
    print(f"[split] Total images:    {split_counts['train']} train / "
          f"{split_counts['val']} val / {split_counts['test']} test")

    return rows


def save_split_manifests(rows: list[dict]):
    """Write manifest_full.csv and per-split manifests."""
    # Full manifest
    with open(MANIFEST_FULL, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FULL_COLUMNS)
        w.writeheader()
        w.writerows(rows)

    # Per-split manifests
    for split_name, path in [("train", MANIFEST_TRAIN),
                              ("val", MANIFEST_VAL),
                              ("test", MANIFEST_TEST)]:
        split_rows = [r for r in rows if r["split"] == split_name]
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=FULL_COLUMNS)
            w.writeheader()
            w.writerows(split_rows)

    print(f"[split] Saved: manifest_full.csv, manifest_train.csv, "
          f"manifest_val.csv, manifest_test.csv")


# ═══════════════════════════════════════════════════════════════════════════
# Step 3: Adversarial / noisy eval set
# ═══════════════════════════════════════════════════════════════════════════

def _apply_adversarial_augmentation(img: np.ndarray) -> np.ndarray:
    """
    Pure-OpenCV adversarial augmentation pipeline. Randomly applies:
      - Blur (Gaussian or motion-style)
      - Rotation (small angle, simulating scanner misalignment)
      - JPEG recompression (heavy quality loss)
      - Low-light simulation (brightness + contrast reduction)
    Each augmentation is applied independently with ~70-80% probability,
    so each image gets a random combination of degradations.
    """
    result = img.copy()
    h, w = result.shape[:2]

    # 1. Blur (80% chance)
    if random.random() < 0.8:
        if random.random() < 0.5:
            ksize = random.choice([5, 7, 9])
            result = cv2.GaussianBlur(result, (ksize, ksize), random.uniform(1.0, 3.0))
        else:
            # Simulate motion blur with a directional kernel
            ksize = random.choice([5, 7, 9, 11])
            kernel = np.zeros((ksize, ksize), dtype=np.float32)
            kernel[ksize // 2, :] = 1.0 / ksize
            angle = random.uniform(-45, 45)
            M_rot = cv2.getRotationMatrix2D((ksize / 2, ksize / 2), angle, 1.0)
            kernel = cv2.warpAffine(kernel, M_rot, (ksize, ksize))
            kernel = kernel / kernel.sum()
            result = cv2.filter2D(result, -1, kernel)

    # 2. Rotation (70% chance)
    if random.random() < 0.7:
        angle = random.uniform(-8, 8)
        M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
        result = cv2.warpAffine(result, M, (w, h), borderMode=cv2.BORDER_REFLECT)

    # 3. JPEG recompression (80% chance)
    if random.random() < 0.8:
        quality = random.randint(20, 50)
        _, encoded = cv2.imencode(".jpg", result, [cv2.IMWRITE_JPEG_QUALITY, quality])
        result = cv2.imdecode(encoded, cv2.IMREAD_COLOR)

    # 4. Low-light / brightness+contrast reduction (70% chance)
    if random.random() < 0.7:
        alpha = random.uniform(0.55, 0.85)   # contrast multiplier
        beta = random.randint(-60, -15)       # brightness offset
        result = cv2.convertScaleAbs(result, alpha=alpha, beta=beta)

    return result


def build_adversarial_eval_set(rows: list[dict]) -> Path:
    """
    Take the test split, apply adversarial augmentations to each image,
    and save to data/adversarial/. Write manifest_test_adversarial.csv
    with the same schema but pointing to the augmented images.
    """
    ADV_DIR.mkdir(parents=True, exist_ok=True)

    test_rows = [r for r in rows if r["split"] == "test"]
    adv_rows = []

    for r in test_rows:
        img_path = PROJECT_ROOT / r["image_path"]
        img = cv2.imread(str(img_path))
        if img is None:
            continue

        img_bgr = _apply_adversarial_augmentation(img)

        # Save with "adv_" prefix
        orig_name = Path(r["image_path"]).name
        adv_name = f"adv_{orig_name}"
        adv_path = ADV_DIR / adv_name
        cv2.imwrite(str(adv_path), img_bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])

        adv_row = dict(r)
        adv_row["image_path"] = str(Path("data/adversarial") / adv_name)
        adv_rows.append(adv_row)

    with open(MANIFEST_TEST_ADV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FULL_COLUMNS)
        w.writeheader()
        w.writerows(adv_rows)

    print(f"[adversarial] Generated {len(adv_rows)} adversarial test images → {ADV_DIR}")
    print(f"[adversarial] Manifest saved → {MANIFEST_TEST_ADV}")
    return MANIFEST_TEST_ADV


# ═══════════════════════════════════════════════════════════════════════════
# Self-check: stats + visualization
# ═══════════════════════════════════════════════════════════════════════════

def print_split_stats(rows: list[dict]):
    """Print split sizes and class balance per split."""
    print("\n" + "=" * 65)
    print("DocGuard — Split Statistics")
    print("=" * 65)

    for split in ["train", "val", "test"]:
        split_rows = [r for r in rows if r["split"] == split]
        genuine = sum(1 for r in split_rows if r["is_tampered"] == "0")
        forged = sum(1 for r in split_rows if r["is_tampered"] == "1")
        total = len(split_rows)

        forgery_types = Counter(r["forgery_type"] for r in split_rows if r["is_tampered"] == "1")

        print(f"\n  {split.upper():>5s}:  {total:>4d} images  "
              f"({genuine} genuine + {forged} forged)")
        print(f"         Genuine/Forged ratio: "
              f"{genuine}/{forged} = {genuine/max(forged,1):.2f}")
        if forgery_types:
            print(f"         Forgery breakdown: {dict(forgery_types)}")

    # Adversarial set
    if MANIFEST_TEST_ADV.exists():
        with open(MANIFEST_TEST_ADV, "r", encoding="utf-8") as f:
            adv_rows = list(csv.DictReader(f))
        adv_genuine = sum(1 for r in adv_rows if r["is_tampered"] == "0")
        adv_forged = sum(1 for r in adv_rows if r["is_tampered"] == "1")
        print(f"\n  ADV-TEST:  {len(adv_rows):>4d} images  "
              f"({adv_genuine} genuine + {adv_forged} forged)")

    print("\n" + "=" * 65 + "\n")


def save_adversarial_comparison(rows: list[dict], n_samples: int = 3):
    """
    Show n_samples test images side-by-side with their adversarial versions.
    Saves to outputs/adversarial_comparison.png.
    """
    test_rows = [r for r in rows if r["split"] == "test"]
    if len(test_rows) < n_samples:
        n_samples = len(test_rows)

    samples = random.Random(99).sample(test_rows, n_samples)

    fig, axes = plt.subplots(n_samples, 2, figsize=(12, 4 * n_samples))
    if n_samples == 1:
        axes = axes.reshape(1, -1)

    for i, row in enumerate(samples):
        # Clean original
        clean_path = PROJECT_ROOT / row["image_path"]
        clean_img = cv2.imread(str(clean_path))
        if clean_img is None:
            continue
        clean_rgb = cv2.cvtColor(clean_img, cv2.COLOR_BGR2RGB)

        # Adversarial version
        adv_name = f"adv_{Path(row['image_path']).name}"
        adv_path = ADV_DIR / adv_name
        if adv_path.exists():
            adv_img = cv2.imread(str(adv_path))
            adv_rgb = cv2.cvtColor(adv_img, cv2.COLOR_BGR2RGB)
        else:
            adv_rgb = np.zeros_like(clean_rgb)

        tamper_label = "FORGED" if row["is_tampered"] == "1" else "GENUINE"

        axes[i, 0].imshow(clean_rgb)
        axes[i, 0].set_title(f"Clean ({tamper_label})\n{Path(row['image_path']).name}",
                             fontsize=9)
        axes[i, 0].axis("off")

        axes[i, 1].imshow(adv_rgb)
        axes[i, 1].set_title(f"Adversarial\n{adv_name}", fontsize=9)
        axes[i, 1].axis("off")

    plt.suptitle("Test Set: Clean vs Adversarial Augmentation", fontsize=12, y=1.01)
    plt.tight_layout()

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUTPUTS_DIR / "adversarial_comparison.png"
    fig.savefig(str(out_path), dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"[viz] Saved adversarial comparison → {out_path}")


# ═══════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════

def main():
    print("=" * 65)
    print("Phase 3 — Train/val/test split + adversarial eval set")
    print("=" * 65 + "\n")

    # Step 1: merge
    rows = merge_manifests()

    # Step 2: split by source document
    rows = split_by_source(rows)
    save_split_manifests(rows)

    # Step 3: adversarial eval set
    build_adversarial_eval_set(rows)

    # Self-check
    print_split_stats(rows)
    save_adversarial_comparison(rows)

    print("[Phase 3] Done.  Check outputs/adversarial_comparison.png")


if __name__ == "__main__":
    main()
