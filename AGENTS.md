# AGENTS.md

## Read first

`PROJECT.md` is the authoritative spec (in Indonesian) for this fabric-defect pattern-recognition project. Read it before implementing. The intended architecture in §9, agent roles in §13, scope guardrails in §15, and unresolved decisions in §17 all apply.

## Current state

MVP is implemented, and `backend/datasets/` now contains real images (`normal/` flat, `defective/` split into nested defect subfolders):

- `backend/src/pattern_recognition/` — FastAPI health + WebSocket, GLCM/LBP features, SVM training, joblib artifact, pytest tests.
- `frontend/src/App.vue` — working webcam UI with 60% centered ROI, binary JPEG streaming, prediction display.
- `backend/datasets/` and `backend/artifacts/` are gitignored. If no artifact has been trained yet, the API runs with `model_loaded: false`.
- Still absent (intentionally): lint/format/CI, `research/`, backend `services/` layer.

## Commands

Backend (Python, `uv` only — never pip or `requirements.txt`):

```sh
cd backend
uv sync
uv add <package>                                  # runtime dependency
uv run uvicorn pattern_recognition.main:app --reload --port 8000
uv run pytest                                     # 14 tests, no external services
uv run python scripts/inspect_dataset.py
uv run python scripts/extract_features.py         # -> artifacts/features.csv
uv run python scripts/train.py                    # 20 images/class by default; 0 = all
```

- `.python-version` and `requires-python` pin Python **3.14**; let `uv` provision it. `uv.lock` is committed.
- Dataset layout: recursive scan of `backend/datasets/{normal,defective}/**/*.jpg|png`; at least 4 images per class for the stratified split.
- Classes are discovered from the dataset: `normal` plus every immediate subfolder of `defective/`, slugified (`Hole Defect` → `hole_defect`). Currently three classes: `normal`, `hole_defect`, `stain_defect`. The raw folder path is kept as an analysis-only `sublabel` in inspect output, `features.csv`, and `training_results.json`. Unused defect folders are kept in `backend/datasets/_disabled/` (outside every scanned path), not deleted.
- Class balance is still unresolved; report macro metrics and the confusion matrix, not accuracy alone.
- `train.py` defaults to 20 images per class (deterministic sample, seed 42); `--max-per-class 0` uses all images.
- Path overrides: `PATTERN_RECOGNITION_DATASET_DIR`, `PATTERN_RECOGNITION_ARTIFACT_PATH`, `PATTERN_RECOGNITION_RESULTS_PATH`, `PATTERN_RECOGNITION_FEATURES_PATH`.
- The artifact is cached in memory; restart uvicorn after training. Feature configs must match between training and inference.

Frontend (Deno is the requested tooling; `deno.lock` is committed, there is no `package-lock.json`):

```sh
cd frontend
deno install
deno task dev                # Vite dev server on :5173, backend expected on :8000
deno task build              # vue-tsc -b && vite build (verified)
deno task preview
```

- Use `deno task`, not `npm run`; there is no `deno.json` — Deno reads `package.json` scripts.
- No frontend lint/test task; add one only when the code warrants it.
- Backend base URL: `VITE_API_BASE_URL` (default `http://localhost:8000`).

## Non-negotiable constraints

- SVM from scikit-learn is the classifier, used in two stages: a binary `normal`/`defect` gate, then a defect-type multiclass SVM (`normal` + one class per defect subfolder; currently three labels). No CNN/YOLO/deep learning, extra classifiers, databases, auth, cloud deploy, multi-camera, or tracking unless the user explicitly approves.
- Inference must reuse the exact training preprocessing/feature extraction config; save scaler + classifier as one joblib pipeline (e.g. `backend/artifacts/pattern_recognition_pipeline.joblib`), never the classifier alone. The artifact holds both the binary gate and the defect-type pipeline.
- SVM decision scores are **not** calibrated probabilities. Do not report or label them as confidence.
- Live flow: `GET /api/health` and WebSocket `/api/ws/live` (binary JPEG/PNG frames in, JSON predictions out). Do not switch to REST-per-frame or base64/JSON frame wrappers.
- Backend handles temporal smoothing (majority vote over the last 5 raw labels per connection); the frontend displays `label` and `smoothed_label`. CORS accepts `http://localhost` / `http://127.0.0.1` on any port (Vite falls back to :5174 when :5173 is taken).
- Dataset composition and class balance are still **unresolved** (PROJECT.md §17). Investigate or ask; do not invent them.
- Implemented defaults that require retraining if changed: 256×256 grayscale with CLAHE (`clip_limit=2.0`, tile 8×8), GLCM distances `[1,3]`/4 angles with per-distance values, LBP P=8/R=[1,2]/10 bins per radius (30 features), and a centered 60% ROI. Training center-crops each image to that ROI because the frontend sends the same crop at inference. Feature config (including `roi_ratio` and CLAHE settings) is embedded in the artifact and checked at load time.
- The two-stage gate uses `DECISION_MARGIN` (`core/config.py`, currently 0.4): a defect is reported only when the binary SVM margin is below `-DECISION_MARGIN`. Lower = more sensitive, higher = fewer false alarms. Do not expose this as a confidence score.
- Browser webcam requires a secure context (localhost or HTTPS).

## Code layout

Backend (`backend/src/pattern_recognition/`): `main.py` (FastAPI app), `api/routes.py` (health), `api/ws.py` (live socket), `core/config.py` (paths/env/feature constants), `recognition/` (`preprocessing.py`, `feature_extraction.py`, `training.py`, `inference.py`), `schemas/api.py`. Offline CLIs in `backend/scripts/`. There is deliberately no `services/` layer.

Frontend: `src/App.vue` (UI + camera + WS loop), `src/config.ts` (API/WS URLs), `src/style.css`. No router, store, or test framework.

Do not create extra abstraction layers before they are needed.
