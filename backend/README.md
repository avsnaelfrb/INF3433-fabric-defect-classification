# Backend — Fabric Surface Defect Pattern Recognition

FastAPI + GLCM/LBP texture features + SVM demo backend. The classifier is multi-class:
`normal` plus one class per defect subfolder (the current dataset has five classes:
`normal`, `hole_defect`, `missing_yarn_defect`, `needle_mark_defect`, `stain_defect`).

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
    ├── Missing Yarn Defect/
    ├── Needle Mark Defect/
    └── Stain Defect/
```

Supported extensions: `.jpg`, `.jpeg`, `.png`, `.bmp`. Images are scanned
recursively. `normal/` is the `normal` class; each immediate subdirectory of
`defective/` becomes its own class, slugified (`Hole Defect` → `hole_defect`).
Flat images directly under `defective/` stay in a generic `defective` class. The
raw relative folder path is kept as a **sublabel** for analysis: it appears in
`inspect_dataset.py`, the `sublabel` column of `artifacts/features.csv`, and
`dataset.sublabel_counts` in `artifacts/training_results.json`. At least 4 images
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

- Preprocess: decode with OpenCV, convert to grayscale, resize to **256×256**.
- GLCM: `graycomatrix` levels=256, distances=[1,3], angles=[0, π/4, π/2, 3π/4],
  symmetric, normed; mean contrast, dissimilarity, homogeneity, energy, correlation
  → **5 features**.
- LBP: `local_binary_pattern`, P=8, R=1, method=`uniform`; normalized 10-bin
  histogram → **10 features**.
- Combined vector: **15 features**.

Training evaluates `StandardScaler + SVC()` (scikit-learn defaults, no tuning) on
GLCM-only, LBP-only, and combined features. Metrics are macro-averaged across all
classes, with a confusion matrix using the class order stored in `labels`:

- `artifacts/pattern_recognition_pipeline.joblib` — dict with `pipeline` (scaler +
  SVM), `feature_config`, `classes`, `trained_at`, `metrics`, `dataset`.
- `artifacts/training_results.json` — accuracy, precision, recall, F1, and confusion
  matrix for each variant, plus per-class and per-sublabel sample counts.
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
CORS allows `http://localhost:5173` and `http://127.0.0.1:5173`.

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
  calibrated confidence, because `SVC` defaults are not calibrated probabilities.

## Tests

```sh
uv run pytest
```

Tests generate small synthetic images in temporary directories; they never write to
`backend/datasets` or the real `backend/artifacts`.
