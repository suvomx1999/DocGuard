# DocGuard

**LoRA-Fine-Tuned Vision-Language Model for Identity Document Forgery Detection**

## Overview

DocGuard is a research project that fine-tunes an open-weight Vision-Language
Model (VLM) — specifically Qwen2-VL-2B-Instruct — using LoRA (Low-Rank
Adaptation) to detect, localize, and explain forgeries/tampering in identity
documents (passports, IDs, driver's licenses, etc.).

Given a document image, the model produces a structured JSON response containing:

- **Tamper detection**: binary classification (tampered / genuine)
- **Forgery type**: what kind of manipulation was applied (copy-move, splice,
  font tamper, photo substitution, screen recapture)
- **Localization**: bounding box coordinates of the tampered region
- **Reasoning**: a natural-language explanation of why the document appears
  tampered

## Project Structure

```
docguard/
├── src/
│   ├── download_data.py      # SIDTD dataset acquisition & manifest creation
│   ├── synth_forgery.py       # Synthetic forgery generation pipeline
│   └── eval_harness.py        # Evaluation metrics & qualitative reporting
├── notebooks/
│   └── docguard_train.ipynb   # Colab training notebook (LoRA fine-tuning)
├── data/                      # Dataset images & manifests (gitignored)
├── outputs/                   # Generated samples, metrics, plots (gitignored)
├── requirements.txt
└── README.md
```

## Dataset

- **Genuine documents**: sourced from the SIDTD dataset (HuggingFace: `Julien/SIDTD`),
  a compact benchmark purpose-built for document tampering detection
- **Forged documents**: synthetically generated using five tampering strategies
  (copy-move, splice, font tamper, photo substitution, screen recapture)

## Status

🚧 Under active development — see individual phase completion notes below.
