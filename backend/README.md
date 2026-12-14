# Backend — Fabric Surface Defect Pattern Recognition

FastAPI + GLCM/LBP texture features + SVM demo backend. The classifier is multi-class:
`normal` plus one class per defect subfolder (the current dataset has three classes:
`normal`, `hole_defect`, `stain_defect`).

## Setup

Python 3.14 is pinned in `.python-version`; `uv` provisions it.

```sh
cd backend
uv sync
```

## Dataset

No dataset is bundled. Use an ImageFolder-style layout with one subfolder per class
inside `defective`:

```text
backend/datasets/
├── normal/
│   ├── 001.jpg
│   └── ...
└── defective/
    ├── Hole Defect/
    │   ├── 001.jpg
    │   └── ...
    └── Stain Defect/
```

Supported extensions: `.jpg`, `.jpeg`, `.png`, `.bmp`. Images are scanned
recursively. `normal/` is the `normal` class; each immediate subdirectory of
`defective/` becomes its own class, slugified (`Hole Defect` → `hole_defect`).
Folders kept for later but not trained (e.g. `Missing Yarn Defect`) live in
`datasets/_disabled/`, outside the scanned paths.
Flat images directly under `defective/` stay in a generic `defective` class. The
raw relative folder path is kept as a **sublabel** for analysis: it appears in
`inspect_dataset.py`, the `sublabel` column of `artifacts/features.csv`, and
`dataset.sublabel_counts` in `artifacts/training_results.json`. Before features are
extracted, each training image is center-cropped to the same 60% square the frontend
sends at inference, so both see identical framing. At least 4 images
per class are required for the stratified 75/25 split. By default training uses at
most **20 images per class**, sampled deterministically with seed 42; override with
`--max-per-class N` (`0` uses every image).

Dataset location can be overridden with `PATTERN_RECOGNITION_DATASET_DIR`.

## Offline pipeline

```sh
uv run python scripts/inspect_dataset.py          # counts, dimensions, unreadable files
uv run python scripts/extract_features.py         # -> artifacts/features.csv (analysis)
uv run python scripts/train.py                    # 20 images/class by default
```

All scripts accept `--dataset`; `train.py` also accepts `--artifact` and `--results`.

- Preprocess: decode with OpenCV, convert to grayscale, apply CLAHE
  (`clipLimit=2.0`, tile 8×8) to reduce lighting mismatch, resize to **256×256**.
- GLCM: `graycomatrix` levels=256, distances=[1,3], angles=[0, π/4, π/2, 3π/4],
  symmetric, normed; contrast, dissimilarity, homogeneity, energy, correlation
  averaged over angles but kept per distance → **5 properties × 2 distances = 10 features**.
- LBP: `local_binary_pattern`, P=8, R=1 and R=2, method=`uniform`; normalized
  10-bin histogram per radius → **10 bins × 2 radii = 20 features**.
- Combined vector: **30 features**.

Training uses `StandardScaler + SVC(C=10, class_weight="balanced")`. `C=10` is
deliberate: the default `C=1` underfits this dataset (train accuracy below 0.5).
Classification is **two-stage** on the combined features:

1. A binary `normal` vs `defect` SVM. A defect is only reported when its margin is
   below `-DECISION_MARGIN` (`0.4` in `core/config.py`); weaker calls fall back to
   `normal`. This suppresses false defect labels on unfamiliar input, at the cost of
   missing some real defects.
2. A defect-type SVM (`hole_defect`, `stain_defect`, etc.) runs only for frames
   that pass stage 1. Datasets with a single defect type skip stage 2.

The GLCM/LBP-only variants are still evaluated for analysis. Metrics are
macro-averaged across all classes, with a confusion matrix using the class order
stored in `labels`:

- `artifacts/pattern_recognition_pipeline.joblib` — dict with `pipeline` (binary
  normal/defect scaler + SVM), `defect_pipeline` (defect-type scaler + SVM),
  `feature_config`, `classes`, `defect_classes`, `trained_at`, `metrics`,
  `two_stage_metrics`, `dataset`.
- `artifacts/training_results.json` — accuracy, precision, recall, F1, and confusion
  matrix for each GLCM/LBP variant plus `two_stage`, and per-class/per-sublabel counts.
- `artifacts/features.csv` — `label`, `sublabel`, and the 15 feature columns.

Paths can be overridden with `PATTERN_RECOGNITION_ARTIFACT_PATH`,
`PATTERN_RECOGNITION_RESULTS_PATH`, and `PATTERN_RECOGNITION_FEATURES_PATH`.
Inference refuses to use an artifact whose
`feature_config` differs from the running code, so retrain after changing feature
settings.

## Run

```sh
uv run uvicorn pattern_recognition.main:app --reload --port 8000
# or: uv run python -m pattern_recognition.main
```

Without a trained artifact the API still starts: `GET /api/health` reports
`model_loaded: false`, and live frames receive a non-fatal `model_not_loaded`
response. Train first, then restart the server (the artifact is cached in memory).
CORS menerima origin `http://localhost` atau `http://127.0.0.1` pada port berapa pun
(Vite memakai :5174 bila :5173 sedang dipakai).

### API contract

`GET /api/health`

```json
{"status":"ok","model_loaded":false,"classes":[],"detail":"artifact not found: ..."}
```

`WS /api/ws/live` — client sends raw binary JPEG/PNG bytes (no base64/JSON wrapper).
Server replies once per frame:

```json
{
  "type": "prediction",
  "label": "hole_defect",
  "smoothed_label": "hole_defect",
  "timestamp": "2026-12-03T10:00:00+00:00",
  "processing_ms": 12.34,
  "model_available": true,
  "error": null
}
```

- `label` is a class key such as `normal`, `hole_defect`, or `stain_defect`; the
  frontend humanizes underscores for display.
- No model: `label`/`smoothed_label` are `null`, `model_available` is `false`,
  `error` is `"model_not_loaded"`.
- Malformed frame: `{"type":"error","error":"invalid_frame: ...","timestamp":"..."}`.
- `smoothed_label` is a majority vote over the last 5 raw labels **per connection**;
  ties go to the most recent label. It only stabilizes the live display.
- SVM output is a class label only. The backend does not send decision scores or
  calibrated confidence, because SVM scores are not calibrated probabilities.

## Tests

```sh
uv run pytest
```

Tests generate small synthetic images in temporary directories; they never write to
`backend/datasets` or the real `backend/artifacts`.
