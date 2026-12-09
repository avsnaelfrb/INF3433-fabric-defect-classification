# Deteksi Cacat Permukaan Kain

Prototipe pengenalan pola cacat permukaan kain berbasis fitur tekstur **GLCM + LBP** dan classifier **SVM dua tahap**. Aplikasi web menampilkan kamera langsung dengan ROI tetap dan mengirim frame ke backend untuk inference. Tahap pertama memilah `normal` vs cacat (dengan ambang margin agar kain normal tidak mudah dilabeli cacat), tahap kedua mengenali jenis cacat. Dataset saat ini memakai tiga label: `normal`,
`hole_defect`, dan `stain_defect`.

Spesifikasi lengkap dan batas penelitian ada di [`PROJECT.md`](./PROJECT.md). Panduan teknis: [`backend/README.md`](./backend/README.md), [`frontend/README.md`](./frontend/README.md).

## Struktur

- `backend/` — FastAPI, OpenCV, scikit-image, scikit-learn; training offline dan inference live.
- `frontend/` — Vue 3 + Vite + TypeScript, dijalankan dengan Deno.
- `backend/datasets/` — dataset citra (tidak disertakan).
- `backend/artifacts/` — hasil training (tidak disertakan).

## Menjalankan

### 1. Backend

```sh
cd backend
uv sync
```

Letakkan dataset dengan struktur berikut (minimal 4 citra per kelas). Folder
`defective/` boleh dibagi lagi per jenis cacat:

```text
backend/datasets/
├── normal/
└── defective/
    ├── Hole Defect/
    └── Stain Defect/
```

Scanner membaca folder secara rekursif. `normal/` menjadi kelas `normal`, dan setiap
subfolder langsung di bawah `defective/` menjadi kelas tersendiri (slug: `hole_defect`,
`stain_defect`). Kelas yang tidak dipakai cukup dipindah ke `backend/datasets/_disabled/`
(di luar jalur scan) agar bisa dikembalikan nanti. Nama folder asli tetap
disimpan sebagai `sublabel` untuk analisis di inspect, `features.csv`, dan
`training_results.json`. Model memakai dua tahap: gate `normal` vs cacat, lalu jenis cacat.

Lalu periksa dataset, latih model, dan jalankan API:

```sh
uv run python scripts/inspect_dataset.py
uv run python scripts/train.py      # default: maksimal 20 gambar per kelas
uv run uvicorn pattern_recognition.main:app --reload --port 8000
```

Gunakan `--max-per-class N` untuk mengubah batas (misalnya `--max-per-class 0` untuk semua gambar).

Tanpa dataset/artifact, backend tetap berjalan tetapi `model_loaded` bernilai `false`.

### 2. Frontend

```sh
cd frontend
deno install
deno task dev
```

Buka `http://localhost:5173`, tekan **Mulai Kamera**, lalu izinkan akses kamera. Backend default ada di `http://localhost:8000` (ubah dengan `VITE_API_BASE_URL`).

## API

- `GET /api/health` — status backend dan ketersediaan model.
- `WS /api/ws/live` — terima frame biner JPEG/PNG, balas JSON berisi `label` (kelas seperti `normal` atau `hole_defect`), `smoothed_label`, `timestamp`, `processing_ms`, `model_available`, dan `error`.

Tidak ada skor confidence: SVM standar tidak menghasilkan probabilitas terkalibrasi.

## Verifikasi

```sh
cd backend && uv run pytest
cd frontend && deno task build
```

## Keterbatasan

- Dataset nyata belum disertakan; akurasi bergantung pada dataset dan domain gap terhadap citra webcam.
- Sistem ini prototipe akademik, bukan perangkat inspeksi industri.
- Tanpa CNN/YOLO, database, autentikasi, atau deployment cloud (lihat guardrails `PROJECT.md` §15).
