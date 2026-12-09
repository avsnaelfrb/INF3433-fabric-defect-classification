# PROJECT.md
# Sistem Pengenalan Pola Cacat Permukaan Kain Berbasis Ekstraksi Fitur Tekstur

## 1. Ringkasan Proyek

Proyek ini merupakan prototipe **sistem pengenalan pola citra untuk inspeksi kualitas permukaan kain**. Studi kasus yang digunakan adalah kebutuhan inspeksi kain pada proses produksi industri tekstil, ketika permukaan kain perlu diamati untuk menemukan indikasi cacat atau ketidakteraturan pola.

Fokus utama proyek bukan membangun model Machine Learning berskala besar, melainkan mempelajari dan menerapkan tahapan pengenalan pola citra, terutama:

1. Akuisisi citra.
2. Preprocessing.
3. Ekstraksi fitur visual, khususnya fitur tekstur.
4. Analisis dan perbandingan fitur.
5. Klasifikasi pola menggunakan classifier sederhana.
6. Evaluasi hasil pengenalan pola.

Aplikasi web dan kamera live berfungsi sebagai media demonstrasi. Kontribusi utama penelitian tetap berada pada proses ekstraksi fitur dan analisis kemampuan fitur tersebut dalam membedakan kondisi kain.

## 2. Latar Belakang dan Studi Kasus

Dalam industri tekstil, pemeriksaan kualitas permukaan kain diperlukan untuk mengidentifikasi ketidakteraturan seperti lubang, noda, benang putus, atau pola tenunan yang tidak konsisten. Pemeriksaan manual dapat memerlukan perhatian operator secara terus-menerus.

Proyek ini mengambil permasalahan tersebut sebagai kerangka studi kasus: **bagaimana karakteristik visual permukaan kain dapat direpresentasikan dan dikenali melalui pengolahan citra dan ekstraksi fitur tekstur?**

Sistem yang dibuat merupakan prototipe akademik untuk demonstrasi dan eksperimen. Sistem tidak diklaim sebagai perangkat inspeksi industri yang siap digunakan pada lini produksi nyata.

## 3. Tujuan

- Menerapkan tahapan pengenalan pola pada citra permukaan kain.
- Mempelajari karakteristik visual yang dapat membedakan kain normal dan kain dengan cacat yang menjadi kelas penelitian.
- Mengimplementasikan preprocessing citra menggunakan OpenCV.
- Mengekstraksi dan menganalisis fitur tekstur menggunakan metode yang terukur.
- Menguji kemampuan fitur dalam membedakan kelas dengan classifier sederhana.
- Menyediakan demonstrasi pengenalan pola melalui kamera secara langsung tanpa proses capture manual atau upload satu per satu.
- Mengevaluasi hasil sistem berdasarkan metrik klasifikasi dan pengamatan terhadap kondisi pengambilan citra.

## 4. Prinsip dan Batas Fokus Penelitian

### Fokus utama: Pattern Recognition

Penelitian harus berpusat pada pertanyaan:

> Bagaimana karakteristik visual permukaan kain dapat direpresentasikan melalui metode ekstraksi fitur tekstur, dan seberapa baik representasi tersebut digunakan untuk membedakan pola kain yang diteliti?

Area eksperimen utama:
- Pengaruh preprocessing terhadap fitur.
- Karakteristik fitur tekstur yang dihasilkan.
- Perbandingan metode ekstraksi fitur.
- Perbandingan fitur tunggal dan kombinasi fitur.
- Kemampuan fitur dalam memisahkan kelas.
- Evaluasi hasil klasifikasi sebagai pengujian pengenalan pola.

### Peran Machine Learning

Machine Learning digunakan sebagai komponen pendukung untuk menguji apakah fitur yang diekstraksi mampu membedakan kelas. Gunakan satu classifier utama, dengan SVM sebagai pilihan awal.

Training model dilakukan secukupnya untuk kebutuhan eksperimen. Jangan mengubah proyek menjadi kompetisi mencari model dengan akurasi tertinggi.

### Bukan fokus proyek

Hal-hal berikut berada di luar scope awal:
- Mengembangkan arsitektur CNN atau YOLO.
- Training deep learning dari awal.
- Hyperparameter tuning secara ekstensif.
- Mengumpulkan dataset dalam skala besar tanpa kebutuhan eksperimen yang jelas.
- Membangun sistem inspeksi pabrik sungguhan.
- Integrasi banyak CCTV atau kamera IP.
- Conveyor, tracking objek, dan video analytics kompleks.
- Otomasi mesin produksi atau mekanisme penolakan produk.
- Segmentasi cacat tingkat piksel sebagai kewajiban MVP.

## 5. Objek, Kelas, dan Dataset

### Objek

Citra permukaan kain/tekstil dengan karakteristik tekstur yang dapat diamati.

### Kelas

Kelas diturunkan dari struktur dataset:
- `normal`: permukaan kain tanpa cacat yang termasuk dalam definisi penelitian.
- Setiap subfolder langsung di bawah `defective/` menjadi kelas cacat tersendiri. Dataset saat ini memiliki dua kelas cacat: `hole_defect` dan `stain_defect` (dari folder `Hole Defect` dan `Stain Defect`). Folder `missing_yarn_defect` dan `needle_mark_defect` sengaja dipindah ke `backend/datasets/_disabled/` karena kain demonstrasinya tidak tersedia; mengaktifkannya kembali cukup dengan memindahkan foldernya ke `defective/` lalu melatih ulang.

Nama folder dipetakan ke slug stabil (huruf kecil, spasi menjadi `_`). Nama folder asli disimpan sebagai `sublabel` untuk analisis di `inspect_dataset.py`, `features.csv`, dan `training_results.json`. Jangan menggabungkan kelas menjadi biner atau menambah kelas baru tanpa keputusan pemilik proyek.

### Pemilihan dataset

Agent harus membantu memeriksa dataset sebelum implementasi:
- Sumber dan lisensi dataset.
- Jumlah citra per kelas.
- Definisi label.
- Jenis cacat yang tercakup.
- Resolusi dan karakteristik citra.
- Kondisi pencahayaan dan latar belakang.
- Potensi duplikasi atau kebocoran data.
- Kesesuaian tekstur dataset dengan sampel kain yang akan digunakan saat demo.

Jangan memilih dataset hanya berdasarkan jumlah gambar. Kesesuaian karakteristik citra dengan kondisi demonstrasi lebih penting.

Dataset boleh berasal dari sumber publik seperti Mendeley Data atau Hugging Face jika lisensi dan struktur labelnya sesuai. Jangan mengunduh dataset secara otomatis tanpa memeriksa sumber, lisensi, dan relevansinya terlebih dahulu.

### Sampel demonstrasi

Sampel kain fisik akan dipegang di depan kamera. Kain tidak bergerak di atas conveyor. Operator dapat mengganti atau menggeser sampel di depan kamera selama aplikasi berjalan.

Kondisi demo sebaiknya dibuat relatif konsisten:
- Jarak kamera terhadap kain.
- Sudut pengambilan citra.
- Pencahayaan.
- Area kain yang masuk ke ROI.
- Resolusi kamera.

Perlu dilakukan uji domain gap antara citra dataset dan citra webcam. Jika karakteristik keduanya terlalu berbeda, hasil training pada dataset belum tentu dapat digunakan langsung pada sampel fisik.

## 6. Metode Pengenalan Pola

### 6.1 Image Acquisition

Sistem menerima citra dari dua sumber:
1. Dataset untuk eksperimen dan training.
2. Webcam untuk demonstrasi live inference.

### 6.2 Preprocessing

Gunakan OpenCV dan NumPy untuk operasi yang memang diperlukan, misalnya:
- Resize atau normalisasi ukuran.
- Crop Region of Interest (ROI).
- Konversi ke grayscale untuk fitur tekstur yang memerlukan intensitas.
- Denoising jika citra mengandung noise.
- Penyesuaian kontras jika dibutuhkan.

Jangan menerapkan semua preprocessing secara otomatis. Setiap operasi harus memiliki alasan dan diuji dampaknya terhadap fitur.

### 6.3 Feature Extraction

Metode yang dipertimbangkan:

**GLCM (Gray-Level Co-occurrence Matrix)**
- Contrast.
- Dissimilarity.
- Homogeneity.
- Energy.
- Correlation.

**LBP (Local Binary Pattern)**
- Menggambarkan pola intensitas lokal.
- Histogram LBP dapat digunakan sebagai vektor fitur tekstur.

HOG boleh dipertimbangkan sebagai eksperimen tambahan jika relevan dengan pola yang diteliti, tetapi bukan kewajiban MVP.

Eksperimen fitur yang disarankan:
1. GLCM saja.
2. LBP saja.
3. Kombinasi GLCM + LBP.

Jangan menambahkan banyak metode ekstraksi fitur sebelum hasil metode dasar dianalisis.

### 6.4 Feature Analysis

Analisis fitur merupakan bagian penting penelitian. Sediakan cara untuk:
- Melihat distribusi fitur per kelas.
- Membandingkan nilai fitur antarkelas.
- Melihat korelasi atau redundansi fitur jika relevan.
- Membandingkan kemampuan fitur tunggal dan kombinasi.
- Memvisualisasikan hasil reduksi dimensi seperti PCA hanya jika membantu interpretasi.

PCA, jika digunakan, merupakan alat analisis/transformasi fitur dan bukan tujuan utama proyek.

### 6.5 Classification

Gunakan SVM dari scikit-learn sebagai classifier utama untuk MVP.

Ketentuan:
- Pisahkan data training dan testing secara benar.
- Lakukan stratified split jika sesuai.
- Pastikan preprocessing dan ekstraksi fitur konsisten.
- Fit scaler hanya pada data training melalui pipeline untuk menghindari data leakage.
- Simpan pipeline preprocessing fitur dan classifier sebagai satu artefak jika memungkinkan.
- Jangan melakukan tuning berlebihan.

KNN boleh digunakan sebagai pembanding sederhana apabila ada alasan penelitian yang jelas. Jangan menambahkan banyak algoritma hanya untuk memperbanyak tabel perbandingan.

### 6.6 Evaluation

Laporkan sekurang-kurangnya:
- Confusion matrix.
- Accuracy.
- Precision.
- Recall.
- F1-score.

Untuk data yang tidak seimbang, jangan mengandalkan accuracy saja. Laporkan metrik macro-averaged dan confusion matrix dengan urutan label yang eksplisit. Jelaskan kesalahan antar-kelas (misalnya kain normal diprediksi sebagai jenis cacat tertentu) sesuai konteks inspeksi kain.

Pisahkan evaluasi dataset dari uji demonstrasi webcam. Hasil demo webcam bukan pengganti evaluasi testing yang terkontrol.

## 7. Arsitektur Demonstrasi Live Camera

### Perilaku yang diharapkan

- Pengguna membuka halaman monitoring.
- Pengguna memberikan izin kamera browser.
- Video webcam tampil secara langsung.
- Sistem menganalisis frame secara otomatis dan berulang.
- Tidak ada tombol capture yang wajib ditekan.
- Tidak ada kewajiban upload gambar satu per satu.
- Hasil klasifikasi diperbarui secara berkala.
- UI menampilkan status kelas dan informasi prediksi.
- Pengguna dapat menghentikan kamera.

### Rancangan alur

1. Frontend mengakses webcam menggunakan `navigator.mediaDevices.getUserMedia()`.
2. Video ditampilkan di elemen video pada browser.
3. Frontend mengambil frame secara berkala menggunakan Canvas.
4. Frame dikirim ke backend untuk inference.
5. Backend menjalankan preprocessing dan ekstraksi fitur yang sama dengan pipeline training.
6. Backend menjalankan classifier yang telah dimuat.
7. Backend mengirim hasil prediksi ke frontend.
8. Frontend memperbarui status dan visualisasi.

Gunakan WebSocket atau mekanisme komunikasi streaming yang sesuai untuk mengirim frame dan menerima hasil. Jangan membuat request REST baru untuk setiap frame tanpa pembatasan.

Untuk MVP, target awal sekitar 3–5 frame per detik sudah cukup. Nilai ini dapat dikonfigurasi dan disesuaikan berdasarkan performa perangkat.

### ROI (Region of Interest)

Sediakan area analisis tetap di tengah tampilan kamera atau area yang dapat dikonfigurasi. Sistem hanya mengekstrak fitur dari ROI agar latar belakang dan tangan operator tidak terlalu memengaruhi hasil.

Untuk MVP, satu ROI cukup. Jangan membuat object tracking atau deteksi posisi kain otomatis.

### Stabilitas prediksi

Prediksi dapat berubah-ubah antar-frame. Gunakan temporal smoothing sederhana, misalnya majority vote dari beberapa prediksi terakhir atau agregasi skor prediksi.

Smoothing hanya menstabilkan tampilan live, bukan menggantikan evaluasi model.

### Penanganan kamera

- Tampilkan pesan jika izin kamera ditolak.
- Tampilkan pesan jika kamera tidak tersedia.
- Sediakan tombol Start Camera dan Stop Camera.
- Hentikan semua MediaStream tracks ketika kamera dihentikan atau halaman dilepas.
- Kamera browser memerlukan secure context, yaitu HTTPS atau localhost.

## 8. Teknologi dan Stack

### Frontend
- Deno sebagai runtime/tooling yang diminta untuk proyek frontend.
- Vite.
- Vue 3.
- TypeScript.
- Browser MediaDevices API dan Canvas API untuk akuisisi frame.
- WebSocket client untuk komunikasi live dengan backend.

### Backend
- Python.
- `uv` untuk dependency dan environment management.
- FastAPI.
- OpenCV (`opencv-python` atau varian yang sesuai lingkungan).
- NumPy.
- scikit-image untuk implementasi/ekstraksi fitur jika diperlukan.
- scikit-learn untuk SVM dan evaluasi.
- joblib untuk serialisasi artefak model.

Gunakan `pyproject.toml` dan commit `uv.lock`. Jangan mengelola dependency Python dengan pip secara terpisah dari uv.

### Artefak model

Simpan artefak hasil training pada lokasi yang jelas, misalnya:

`backend/artifacts/pattern_recognition_pipeline.joblib`

Artefak sebaiknya memuat atau merujuk secara konsisten pada:
- Konfigurasi ekstraksi fitur.
- Scaler atau transformasi fitur yang dipelajari.
- Classifier.

Jangan menyimpan hanya classifier jika inference membutuhkan scaler atau transformasi lain yang dipelajari saat training.

## 9. Rancangan Struktur Proyek

Struktur berikut merupakan titik awal. Agent boleh menyesuaikan detailnya, tetapi pertahankan pemisahan tanggung jawab.

```text
project-root/
├── PROJECT.md
├── README.md
├── frontend/
│   ├── deno.json
│   ├── package.json
│   ├── vite.config.ts
│   └── src/
│       ├── components/
│       ├── views/
│       ├── composables/
│       ├── services/
│       └── types/
├── backend/
│   ├── pyproject.toml
│   ├── uv.lock
│   ├── artifacts/
│   ├── datasets/
│   ├── scripts/
│   │   ├── inspect_dataset.py
│   │   ├── extract_features.py
│   │   └── train.py
│   └── src/
│       └── pattern_recognition/
│           ├── main.py
│           ├── api/
│           ├── core/
│           ├── schemas/
│           ├── services/
│           └── recognition/
│               ├── preprocessing.py
│               ├── feature_extraction.py
│               ├── classifier.py
│               └── inference.py
└── research/
    ├── experiments/
    ├── results/
    └── notes/
```

Jangan membuat abstraksi atau lapisan tambahan sebelum ada kebutuhan nyata.

## 10. Rancangan API dan Komunikasi

Endpoint minimum:
- `GET /api/health`: memeriksa status backend dan ketersediaan model.
- WebSocket `/api/ws/live`: menerima frame secara berkala dan mengirim hasil inference.

Pesan hasil inference minimal memuat:
- `label`: label prediksi.
- `score` atau `confidence`: hanya jika nilai tersebut memang tersedia dan interpretasinya benar.
- `timestamp`: waktu hasil dibuat.
- `processing_ms`: waktu pemrosesan backend, jika diukur.

Jangan menyebut nilai decision function SVM sebagai probabilitas/confidence kecuali model dikonfigurasi untuk menghasilkan probabilitas dan nilai tersebut memang dikalibrasi. Jika tidak, tampilkan label prediksi atau skor keputusan dengan nama yang tepat.

Tetapkan format pesan frame dan hasil secara eksplisit sebelum frontend dan backend dikembangkan bersamaan.

## 11. Tampilan Aplikasi

Halaman utama cukup menyediakan:
- Live camera preview.
- Indikator kamera aktif/tidak aktif.
- ROI yang terlihat pada preview.
- Label hasil pengenalan pola.
- Kelas prediksi: normal atau jenis cacat yang terdeteksi.
- Skor prediksi jika valid.
- Waktu atau durasi pemrosesan.
- Riwayat singkat hasil prediksi, jika tidak memperbesar scope.

Halaman eksperimen atau hasil penelitian dapat menampilkan:
- Perbandingan metode ekstraksi fitur.
- Confusion matrix.
- Accuracy, precision, recall, dan F1-score.
- Visualisasi distribusi fitur.

Dashboard tidak perlu dibuat seperti sistem enterprise penuh.

## 12. Tahapan Pengerjaan

Kerjakan secara bertahap dan jangan melompat ke implementasi UI penuh sebelum pipeline pengenalan pola terbukti berjalan.

### Tahap 1 — Validasi masalah dan dataset
- Tetapkan definisi operasional kelas `normal` dan setiap jenis cacat yang tersedia.
- Periksa dataset, label, lisensi, dan distribusi kelas.
- Periksa kesesuaian citra dataset dengan kain fisik untuk demo.
- Identifikasi risiko domain gap.
- Buat catatan keputusan dataset.

**Output:** definisi masalah, kelas, dan dataset yang tervalidasi.

### Tahap 2 — Eksperimen pengenalan pola offline
- Implementasikan preprocessing minimum.
- Implementasikan GLCM.
- Implementasikan LBP.
- Ekstrak fitur dataset.
- Analisis distribusi fitur.
- Bandingkan GLCM, LBP, dan kombinasi keduanya.

**Output:** tabel/visualisasi hasil ekstraksi dan analisis fitur.

### Tahap 3 — Baseline classifier dan evaluasi
- Latih SVM dengan pipeline yang konsisten.
- Evaluasi menggunakan data testing.
- Buat confusion matrix dan metrik evaluasi.
- Simpan pipeline hasil eksperimen.
- Uji pemuatan artefak dan prediksi pada citra baru.

**Output:** baseline pengenalan pola yang dapat direproduksi.

### Tahap 4 — Live inference lokal
- Baca webcam.
- Tampilkan frame.
- Terapkan ROI.
- Jalankan preprocessing, ekstraksi fitur, dan classifier pada frame/patch.
- Ukur kecepatan inference.
- Uji kestabilan prediksi.

**Output:** prototipe live inference yang berjalan lokal.

### Tahap 5 — Integrasi web
- Buat endpoint health dan WebSocket.
- Integrasikan pengiriman frame dari Vue.
- Tampilkan hasil inference secara live.
- Tangani error kamera dan koneksi.
- Uji aliran data frontend-backend.

**Output:** aplikasi web demonstrasi.

### Tahap 6 — Validasi demonstrasi dan dokumentasi
- Uji dengan beberapa sampel kain.
- Uji variasi pencahayaan dan jarak secara terbatas.
- Catat kondisi ketika prediksi gagal.
- Dokumentasikan keterbatasan sistem.
- Siapkan hasil eksperimen dan materi demonstrasi.

**Output:** prototipe dan laporan eksperimen yang dapat dipresentasikan.

## 13. Pembagian Tugas Agentic Coding

Jika menggunakan Agent Orchestra, koordinasikan pekerjaan melalui pembagian berikut.

### Orchestrator / Lead Agent
- Menjaga scope sesuai dokumen ini.
- Memastikan definisi kelas dan API contract konsisten.
- Membagi tugas berdasarkan dependensi.
- Memeriksa integrasi dan hasil pengujian.
- Mencegah penambahan teknologi atau fitur tanpa alasan.

### Research / ML Agent
- Memeriksa dataset dan label.
- Mengimplementasikan preprocessing dan ekstraksi fitur.
- Melakukan analisis fitur.
- Melatih dan mengevaluasi baseline SVM.
- Menyediakan artefak inference dan dokumentasi konfigurasi.

### Backend Agent
- Menyiapkan proyek Python dengan uv dan FastAPI.
- Mengintegrasikan OpenCV dan pipeline inference.
- Mengimplementasikan health check dan WebSocket.
- Memastikan preprocessing inference sama dengan training.
- Menyediakan validasi input dan penanganan error.

### Frontend Agent
- Menyiapkan Vue 3 + Vite + TypeScript.
- Mengimplementasikan akses webcam.
- Menampilkan preview dan ROI.
- Mengirim frame secara berkala melalui WebSocket.
- Menampilkan hasil dan status koneksi/kamera.

Agent tidak boleh mengubah definisi penelitian, label kelas, atau format API secara sepihak. Perubahan harus dikoordinasikan oleh Orchestrator.

## 14. Definition of Done

MVP dianggap selesai jika:

- [ ] Definisi kelas dan sumber dataset terdokumentasi.
- [ ] Pipeline preprocessing dan ekstraksi fitur dapat dijalankan.
- [ ] GLCM dan LBP telah diuji secara terpisah.
- [ ] Hasil fitur dianalisis, bukan hanya langsung dimasukkan ke classifier.
- [ ] SVM baseline dapat dilatih dan dievaluasi.
- [ ] Metrik dan confusion matrix tersedia.
- [ ] Artefak pipeline dapat dimuat kembali untuk inference.
- [ ] Webcam dapat diaktifkan dari browser.
- [ ] Frame dianalisis otomatis tanpa capture/upload manual.
- [ ] ROI digunakan untuk membatasi area analisis.
- [ ] Hasil klasifikasi tampil dan diperbarui di dashboard.
- [ ] Kamera dan koneksi dapat dihentikan dengan benar.
- [ ] Keterbatasan domain gap dan kondisi demo didokumentasikan.
- [ ] Instruksi instalasi dan menjalankan proyek tersedia di README.

## 15. Guardrails untuk Mencegah Scope Creep

Agent wajib mengikuti aturan berikut:

1. Jangan menambahkan YOLO, CNN, atau deep learning tanpa persetujuan eksplisit.
2. Jangan menambahkan classifier baru hanya untuk memperbanyak variasi algoritma.
3. Jangan memperbesar dataset jika tidak ada alasan eksperimen yang jelas.
4. Jangan membangun pipeline training otomatis atau distributed training.
5. Jangan menambahkan database, authentication, user management, atau deployment cloud pada MVP.
6. Jangan membuat sistem CCTV multi-kamera atau conveyor.
7. Jangan membuat deteksi dan tracking objek jika ROI tetap sudah mencukupi.
8. Jangan mengirim frame dengan frekuensi yang membebani laptop.
9. Jangan mengklaim sistem siap untuk inspeksi industri nyata.
10. Setiap fitur baru harus menjawab kebutuhan penelitian atau kebutuhan demonstrasi yang sudah ditetapkan.

Jika ada kebutuhan yang belum jelas, agent harus mengajukan pertanyaan atau mencatat asumsi terlebih dahulu, bukan langsung memperluas arsitektur.

## 16. Catatan Teknis dan Risiko

- **Domain gap:** citra dataset mungkin berbeda dari citra webcam dalam pencahayaan, sudut, skala, dan jenis kain.
- **ROI dan patch:** ukuran ROI/patch memengaruhi pola cacat yang dapat dikenali. Cacat kecil mungkin hilang jika patch terlalu besar atau resolusi terlalu rendah.
- **Pencahayaan:** perubahan intensitas cahaya dapat memengaruhi fitur tekstur dan warna.
- **Gerakan tangan:** walaupun kain tidak bergerak seperti conveyor, tangan operator dapat menyebabkan perubahan posisi, bayangan, atau occlusion.
- **Konsistensi pipeline:** ekstraksi fitur inference wajib identik dengan konfigurasi training.
- **Kecepatan:** GLCM/LBP pada setiap frame dapat memerlukan komputasi. Ukur waktu pemrosesan dan atur frekuensi frame.
- **Validitas prediksi:** hasil SVM tidak otomatis merupakan probabilitas. Label dan skor harus ditampilkan secara tepat.

## 17. Keputusan Awal yang Belum Boleh Diasumsikan

Sebelum implementasi penuh, Orchestrator harus memastikan hal-hal berikut:
- Dataset final dan lisensinya.
- Definisi operasional kain normal dan setiap jenis cacat.
- Jenis cacat yang benar-benar tersedia pada dataset dan sampel fisik.
- Apakah satu frame penuh atau patch ROI yang menjadi unit klasifikasi.
- Ukuran ROI/patch.
- Konfigurasi GLCM dan LBP.
- Format pesan WebSocket.
- Frekuensi pengiriman frame yang realistis.

Jangan mengarang keputusan tersebut. Validasi melalui dataset, uji citra, dan diskusi dengan pemilik proyek.

---

**Prinsip utama proyek:** bangun sistem demonstrasi yang sederhana, tetapi lakukan eksperimen pengenalan pola yang dapat dijelaskan dan dipertanggungjawabkan. Keberhasilan proyek tidak diukur dari banyaknya model atau kompleksitas arsitektur, melainkan dari kejelasan masalah, ketepatan ekstraksi fitur, kualitas analisis pola, dan validitas evaluasinya.
