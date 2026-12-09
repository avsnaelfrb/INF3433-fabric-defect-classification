# Sistem Pengenalan Pola Cacat Permukaan Kain Berbasis Fitur Tekstur GLCM dan LBP

Dokumen ini merangkum latar belakang, batasan, landasan konsep, dan tahapan implementasi
proyek. Spesifikasi penelitian lengkap ada di [`PROJECT.md`](./PROJECT.md); panduan teknis
ada di [`backend/README.md`](./backend/README.md) dan [`frontend/README.md`](./frontend/README.md).

---

## 1. Latar Belakang, Konteks Masalah, dan Urgensi

Industri tekstil perlu memeriksa kualitas permukaan kain sebelum produk dikirim ke tahap
berikutnya. Cacat yang umum dijumpai antara lain lubang pada tenunan dan noda pada
permukaan kain. Pemeriksaan manual menuntut operator mengamati kain secara terus-menerus
dengan konsistensi yang sulit dijaga, sehingga hasil inspeksi mudah berbeda antar operator
dan antar waktu.

Persoalan tersebut dapat dipandang sebagai **masalah pengenalan pola**: permukaan kain
memiliki karakteristik visual berupa tekstur (pola ulangan serat, kerapatan tenunan,
kekasaran permukaan). Cacat mengubah karakteristik tersebut secara lokal, sehingga
pertanyaannya menjadi:

> Bagaimana karakteristik visual permukaan kain dapat direpresentasikan melalui ekstraksi
> fitur tekstur, dan seberapa baik representasi tersebut membedakan kain normal dari kain
> cacat?

Prototipe ini menjawab pertanyaan itu dengan rangkaian pengenalan pola klasik: citra kain
diambil dari kamera, diubah menjadi representasi tekstur yang terukur (GLCM dan LBP), lalu
diklasifikasikan dengan Support Vector Machine (SVM). Hasil klasifikasi ditampilkan secara
langsung pada antarmuka web.

**Urgensi.** Inspeksi manual bersifat subjektif dan melelahkan, sedangkan pendekatan
berbasis citra menawarkan pengamatan yang konsisten dan dapat diulang. Namun metode
pembelajaran mendalam (CNN/YOLO) membutuhkan data berlabel dalam jumlah besar dan sumber
daya komputasi yang tidak selalu tersedia. Pendekatan ekstraksi fitur + classifier
sederhana menawarkan alternatif yang lebih ringan, dapat dijelaskan (setiap fitur punya
makna tekstur), dan cukup untuk mempelajari tahapan pengenalan pola secara utuh. Nilai
akademik proyek ini terletak pada pemahaman keterkaitan antara preprocessing, kualitas
fitur, dan kemampuan pemisahan kelas — bukan pada pengejaran akurasi tertinggi.

---

## 2. Batasan Masalah

Ruang lingkup dibatasi agar proyek tetap fokus pada pengenalan pola berbasis fitur tekstur:

**Ruang lingkup**

- **Objek**: citra permukaan kain/tekstil, diambil dari dataset dan dari kamera web.
- **Kelas** (3 label): `normal`, `hole_defect` (lubang), dan `stain_defect` (noda).
  Kelas `missing_yarn_defect` dan `needle_mark_defect` tidak digunakan karena kain
  demonstrasinya tidak tersedia; citranya tetap disimpan di luar jalur pemrosesan
  (`backend/datasets/_disabled/`) dan dapat diaktifkan kembali dengan melatih ulang.
- **Fitur**: hanya tekstur, yaitu GLCM (5 properti × 2 jarak = 10 fitur) dan LBP
  (10 bin × 2 radius = 20 fitur), total **30 fitur**. Fitur warna, bentuk, atau
  representasi hasil pembelajaran mendalam tidak digunakan.
- **Classifier**: satu keluarga model, yaitu SVM dari scikit-learn, dengan
  `StandardScaler` di depannya.
- **Preprocessing tetap**: citra grayscale, ROI tengah 60% sisi terpendek, CLAHE
  (`clip_limit=2.0`, tile 8×8), resize 256×256.
- **Akuisisi**: satu kamera, kain diam atau digeser manual di depan kamera (tanpa conveyor
  dan tanpa pelacakan objek).

**Di luar ruang lingkup**

- CNN, YOLO, atau deep learning (termasuk transfer learning).
- Segmentasi cacat tingkat piksel dan penentuan lokasi/ukuran cacat.
- Database, autentikasi, cloud deployment, multi-kamera, dan rekaman video analitik.
- Konveyor, aktuator, dan mekanisme penolakan produk otomatis.
- Hyperparameter tuning ekstensif atau kompetisi mengejar akurasi.
- Klaim sebagai sistem inspeksi industri siap produksi.

**Asumsi dan ketergantungan data**

- Dataset yang dipakai adalah citra publik dengan label per jenis cacat; komposisinya
  tidak seimbang (normal 802, hole 582, stain 544 citra).
- Kondisi pencahayaan dataset berbeda dari kondisi ruangan saat demo. Perbedaan ini
  (*domain gap*) diakui sebagai keterbatasan, bukan diabaikan.

---

## 3. Konsep Fundamental Pengenalan Pola

### 3.1 Siklus pengenalan pola

Pengenalan pola adalah proses mengubah data mentah menjadi keputusan kelas melalui
tahapan yang berurutan. Proyek ini mengikuti siklus berikut:

```
Akuisisi citra → Preprocessing → Ekstraksi fitur → Klasifikasi → Evaluasi
   (dataset /        (ROI,           (GLCM, LBP)       (SVM dua      (akurasi,
    WebSocket)      grayscale,                          tahap)        F1, confusion
                    CLAHE, resize)                                   matrix)
```

Dua sifat penting dari siklus ini:

1. **Representasi menentukan batas performa.** Classifier tidak dapat memisahkan kelas
   yang fiturnya tumpang tindih. Karena itu proyek menempatkan penekanan pada ekstraksi
   fitur dan analisisnya.
2. **Konsistensi antar tahap.** Preprocessing saat training dan saat inference harus
   identik. Perbedaan kecil (crop, pencahayaan, skala) membuat distribusi fitur bergeser
   dan menurunkan performa. Karena itu konfigurasi preprocessing dan fitur disimpan di
   dalam artefak model dan diperiksa saat model dimuat.

### 3.2 Preprocessing

- **Grayscale**: tekstur diukur dari variasi intensitas, bukan warna, sehingga citra
  diubah ke satu kanal. Ini juga mengurangi pengaruh warna pencahayaan.
- **ROI (Region of Interest)**: hanya area tengah 60% sisi terpendek yang dianalisis.
  Tujuannya menyamakan framing antara citra dataset dan frame kamera, serta membuang
  tepi gambar yang sering berisi latar belakang.
- **CLAHE (Contrast Limited Adaptive Histogram Equalization)**: pemerataan histogram
  adaptif per blok dengan pembatas kontras. Fungsinya menstabilkan kontras lokal antar
  kondisi pencahayaan tanpa memperkuat noise secara berlebihan.
- **Resize 256×256**: menyeragamkan ukuran masukan sehingga jarak piksel pada GLCM
  memiliki makna fisik yang konsisten.

### 3.3 GLCM (Gray-Level Co-occurrence Matrix)

GLCM adalah matriks yang menghitung seberapa sering pasangan nilai intensitas `(i, j)`
muncul pada dua piksel yang berjarak `d` dan berarah `θ`. Untuk citra 8-bit, matriks
berukuran 256×256. Dari matriks yang telah dinormalisasi dan disimetrikan, dihitung lima
properti:

| Properti | Makna tekstur |
|---|---|
| Contrast | Besar variasi intensitas antar piksel bertetangga; tinggi pada tekstur kasar/berkontras. |
| Dissimilarity | Mirip contrast, tetapi memakai selisih absolut sehingga lebih linear terhadap perbedaan tingkat keabuan. |
| Homogeneity | Kedekatan distribusi pasangan ke diagonal; tinggi pada permukaan halus dan seragam. |
| Energy | Ukuran keseragaman/ke-teraturan pola (akar dari angular second moment). |
| Correlation | Keterkaitan linear antar piksel bertetangga; mengukur keperiodikan pola. |

Nilai dihitung untuk empat arah (`0`, `45°`, `90°`, `135°`) lalu **dirata-ratakan antar
arah** agar hasil tidak bergantung orientasi kain. Berbeda dari versi awal proyek, nilai
**tidak dirata-ratakan antar jarak**: jarak `d=1` dan `d=3` disimpan terpisah sehingga
informasi skala tekstur tidak hilang.

### 3.4 LBP (Local Binary Pattern)

LBP membandingkan intensitas setiap piksel dengan `P` piksel tetangga pada radius `R`.
Tetangga yang lebih terang diberi nilai 1, yang lebih gelap 0, lalu bit tersebut dibaca
sebagai bilangan biner — menghasilkan kode pola lokal. Varian `uniform` hanya
mempertahankan pola dengan paling banyak dua transisi bit; pola lain digabung ke satu bin,
sehingga kode untuk `P=8` berjumlah 10. Fitur akhirnya adalah histogram kode yang
dinormalisasi, yang menggambarkan distribusi mikro-pola permukaan (tepi, sudut, titik
seragam).

Dua radius dipakai karena keduanya menangkap skala berbeda: `R=1` untuk detail tenunan
halus, `R=2` untuk tekstur yang lebih kasar — relevan ketika kain berada agak jauh dari
kamera. Setiap radius menghasilkan histogram 10 bin tersendiri.

### 3.5 SVM (Support Vector Machine)

SVM mencari hyperplane (bidang pemisah) yang memaksimalkan *margin*, yaitu jarak ke
sampel terdekat dari masing-masing kelas (*support vector*). Untuk data yang tidak
terpisah linear, digunakan kernel RBF:

```
K(x, x') = exp(-γ ‖x − x'‖²)
```

Parameter `C` mengatur kompromi antara margin lebar dan toleransi kesalahan pada data
latih. Nilai kecil membuat model terlalu longgar (underfit); proyek memakai `C=10` karena
nilai bawaan `C=1` menghasilkan akurasi latih di bawah 0.5 pada dataset ini. Opsi
`class_weight="balanced"` memberi bobot lebih besar pada kelas minoritas agar model tidak
condong ke kelas terbanyak.

Karena fitur GLCM dan LBP memiliki skala berbeda, `StandardScaler` (mean 0, deviasi 1)
dipasang sebagai langkah pertama dalam pipeline yang sama dengan SVM. Artefak yang
disimpan adalah pipeline utuh, bukan classifier saja, supaya transformasi saat training
dan inference dijamin sama.

**Klasifikasi dua tahap dan ambang margin.** SVM biner `normal` vs `defect` dilatih lebih
dulu sebagai *gate*. SVM menyediakan `decision_function`, yaitu jarak bertanda ke
hyperplane (bukan probabilitas). Sebuah frame hanya dilabeli cacat jika skor normal berada
di bawah `-DECISION_MARGIN` (0,4); skor yang lebih lemah dikembalikan ke `normal`. Setelah
lolos gate, SVM kedua (dilatih khusus pada citra cacat) menentukan jenis cacatnya. Desain
ini menurunkan alarm palsu pada kain normal dengan mengorbankan sebagian cacat yang
sinyalnya lemah. Karena skor SVM tidak terkalibrasi, nilainya **tidak** ditampilkan
sebagai "confidence".

### 3.6 Metrik evaluasi

Metrik dihitung pada data uji yang tidak dipakai saat training:

- **Akurasi**: proporsi prediksi benar. Mudah dibaca, tetapi menyesatkan pada data tidak
  seimbang karena kelas mayoritas mendominasi.
- **Precision** (per kelas): dari semua yang diprediksi kelas X, berapa yang benar.
- **Recall** (per kelas): dari semua yang sebenarnya kelas X, berapa yang ditemukan.
- **F1-score**: rata-rata harmonik precision dan recall, menyeimbangkan keduanya.
- **Macro average**: precision/recall/F1 dihitung per kelas lalu dirata-ratakan tanpa
  mempertimbangkan jumlah sampel. Metrik ini dipakai sebagai ukuran utama karena setiap
  kelas dianggap sama penting, termasuk kelas minoritas.
- **Confusion matrix**: tabel jumlah prediksi per kelas aktual vs prediksi. Dari sini
  terlihat jenis kesalahan yang terjadi (misalnya hole tertukar dengan stain), bukan
  sekadar berapa banyak.

Selain metrik agregat, proyek melaporkan **recall kelas `normal` dan recall kelas cacat
secara terpisah**. Alasannya praktis: pada demo kamera, kesalahan melabeli kain normal
sebagai cacat lebih mengganggu daripada kesalahan sebaliknya, sehingga kedua angka ini
harus terlihat.

---

## 4. Tahap Penerapan/Implementasi

### 4.1 Dataset

- **Sumber**: dataset citra permukaan kain publik. *(Lengkapi nama sumber, tautan, dan
  lisensi resmi di sini saat dokumen dikumpulkan.)*
- **Struktur**: satu folder per kelas. `normal/` untuk kain tanpa cacat, dan
  `defective/<Nama Cacat>/` untuk tiap jenis cacat. Pemindai membaca folder secara
  rekursif; nama subfolder diubah menjadi label stabil (`Hole Defect` → `hole_defect`),
  sedangkan nama folder asli disimpan sebagai `sublabel` untuk analisis.
- **Jumlah citra**: 1.928 citra — `normal` 802, `hole_defect` 582, `stain_defect` 544.
  Komposisinya tidak seimbang.
- **Resolusi**: bervariasi (dominan 1024×768, 576×768, 432×768). Semua dinormalkan pada
  tahap preprocessing.
- **Pemeriksaan awal**: `scripts/inspect_dataset.py` melaporkan jumlah citra per kelas,
  sebaran sublabel, dimensi, dan file yang tidak terbaca.

### 4.2 Pembagian data

- Pembagian **stratified 75% latih / 25% uji** dengan `random_state=42`, sehingga proporsi
  kelas terjaga di kedua bagian: 1.446 citra latih dan 482 citra uji.
- Split dilakukan sekali dan dipakai untuk semua perbandingan varian fitur agar hasil
  dapat dibandingkan secara adil.
- Tersedia opsi `--max-per-class` untuk eksperimen dengan subset seimbang (misalnya 20
  citra per kelas). Eksperimen menunjukkan pengurangan data selalu menurunkan performa,
  sehingga hasil utama dilaporkan pada seluruh data.

### 4.3 Preprocessing

Implementasi: `backend/src/pattern_recognition/recognition/preprocessing.py`.

1. Frame biner (JPEG/PNG) di-decode dengan OpenCV; frame rusak ditolak dengan pesan
   `invalid_frame`.
2. **Center crop** ROI 60% dari sisi terpendek, sama dengan crop yang dilakukan frontend
   sebelum mengirim frame.
3. Konversi ke **grayscale**.
4. **CLAHE** dengan `clip_limit=2.0` dan tile 8×8.
5. **Resize** ke 256×256 (interpolasi `INTER_AREA`).

Jalur training memakai fungsi yang sama (`preprocess_file`) agar tidak ada perbedaan
perlakuan. Konfigurasi ROI dan CLAHE disimpan dalam artefak dan diperiksa saat model
dimuat; jika berbeda, model ditolak dan API melaporkan `model_loaded: false` alih-alih
menghasilkan prediksi yang salah.

### 4.4 Ekstraksi fitur

Implementasi: `backend/src/pattern_recognition/recognition/feature_extraction.py`.
Total **30 fitur** per citra:

| Kelompok | Konfigurasi | Fitur | Jumlah |
|---|---|---|---:|
| GLCM | level 256, jarak `d ∈ {1,3}`, 4 arah, simetris & ternormalisasi; rata-rata antar arah, terpisah per jarak | contrast, dissimilarity, homogeneity, energy, correlation | 10 |
| LBP | `P=8`, `R ∈ {1,2}`, metode `uniform`; histogram 10 bin dinormalisasi per radius | distribusi kode LBP | 20 |

Alasan dua skala: analisis awal pada data menunjukkan variasi tekstur tidak tertangkap
oleh satu skala saja. GLCM yang dirata-ratakan antar jarak kehilangan informasi skala, dan
LBP `R=1` saja kurang peka terhadap tekstur yang lebih kasar. Hasil eksperimen (bagian
4.6) mengonfirmasi bahwa kombinasi kedua skala lebih baik daripada masing-masing varian.

Fitur disimpan ke `artifacts/features.csv` (`label`, `sublabel`, lalu 30 kolom fitur) agar
bisa dianalisis terpisah dari proses training.

### 4.5 Training model

Implementasi: `backend/src/pattern_recognition/recognition/training.py` dan
`scripts/train.py`.

1. Semua citra diproses dengan `preprocess_file`, lalu fitur diekstraksi menjadi matriks
   `X` (n × 30) dan vektor label `y`.
2. Untuk analisis, tiga varian dilatih dan dievaluasi dengan konfigurasi SVM yang sama:
   GLCM saja (10 fitur), LBP saja (20 fitur), dan gabungan (30 fitur).
3. Pipeline tiap varian: `StandardScaler → SVC(C=10, class_weight="balanced")`.
4. **Model dua tahap** dibangun dari fitur gabungan:
   - Tahap 1: SVM biner `normal` vs `defect`.
   - Tahap 2: SVM jenis cacat (`hole_defect`, `stain_defect`), dilatih hanya pada citra
     cacat. Jika hanya ada satu jenis cacat, tahap ini dilewati.
5. Artefak `artifacts/pattern_recognition_pipeline.joblib` menyimpan pipeline biner,
   pipeline jenis cacat, konfigurasi fitur, daftar kelas, dan metrik. Metrik lengkap
   (termasuk confusion matrix dan `two_stage`) ditulis ke
   `artifacts/training_results.json`.
6. Model terlatih dimuat sekali oleh API (cache di memori) dan dipakai untuk setiap frame
   WebSocket; server perlu di-restart setelah training ulang.

**Alur live.** Frontend mengambil ROI tengah 60%, mengirim JPEG biner melalui WebSocket
`/api/ws/live` setiap ±250 ms, lalu menampilkan label mentah dan label hasil *majority
vote* 5 frame terakhir (per koneksi) untuk menekan kedipan prediksi.

### 4.6 Hasil dan analisis

Evaluasi pada 482 citra uji (200 normal, 146 hole, 136 stain):

| Model | Akurasi | Macro F1 |
|---|---:|---:|
| GLCM saja (10 fitur) | 0,523 | 0,519 |
| LBP saja (20 fitur) | 0,548 | 0,536 |
| Gabungan, klasifikasi langsung 3 kelas (30 fitur) | **0,614** | **0,599** |
| Gabungan, dua tahap + margin 0,4 | **0,635** | **0,599** |

Confusion matrix model dua tahap (baris = aktual, kolom = prediksi):

| Aktual \ Prediksi | normal | hole_defect | stain_defect |
|---|---:|---:|---:|
| normal | **174** | 11 | 15 |
| hole_defect | 39 | **75** | 32 |
| stain_defect | 38 | 41 | **57** |

Temuan utama:

1. **Kombinasi fitur lebih baik daripada masing-masing.** Gabungan 30 fitur mencapai F1
   0,599, sedangkan GLCM saja 0,519 dan LBP saja 0,536. Artinya kedua metode menangkap
   aspek tekstur yang berbeda dan saling melengkapi.
2. **Penambahan skala fitur meningkatkan performa.** Dengan 15 fitur (GLCM rata-rata antar
   jarak, LBP satu radius), model dua tahap memperoleh akurasi 0,571 dan F1 0,540.
   Setelah GLCM dipisah per jarak dan LBP ditambah radius kedua, akurasi naik ke 0,635 dan
   recall normal dari 0,771 ke 0,870.
3. **Gate dua tahap menekan alarm palsu.** Classifier langsung memberi recall normal
   174/200 = 0,870 dengan margin 0,4; tanpa gate, sebagian kain normal dilabeli cacat.
   Konsekuensinya, recall cacat turun menjadi 0,468 — sebagian cacat bertekstur halus
   dianggap normal.
4. **Sisa kesalahan terbesar adalah hole vs stain** (32 dan 41 citra saling tertukar).
   Keduanya sama-sama mengubah tekstur lokal, dan pada citra grayscale noda sering tampak
   seperti perubahan kekasaran saja. Ini batas representasi fitur tekstur abu-abu, bukan
   kesalahan implementasi.

**Batas performa yang harus dinyatakan jujur.** Seluruh angka di atas adalah metrik pada
data uji dari dataset. Pada demo kamera, citra berasal dari distribusi yang berbeda
(pencahayaan ruangan, jarak, sensor). Uji coba menunjukkan model masih condong melabeli
frame kamera sebagai `normal`. Penyebab utamanya adalah *domain gap*, bukan bug: skor gate
pada data dataset sendiri menunjukkan 87% normal dipertahankan dan 73% cacat tertangkap,
sedangkan frame kamera berada di luar distribusi tersebut. Karena itu kesimpulan yang
sahih adalah "fitur tekstur ini mampu memisahkan kelas pada dataset", bukan "sistem siap
digunakan pada kain apa pun tanpa kalibrasi".

### 4.7 Verifikasi perangkat lunak

- `uv run pytest`: 15 pengujian unit, tanpa layanan eksternal. Mencakup dimensi dan
  determinisme fitur, crop ROI, penolakan frame rusak, gate margin, training dua tahap,
  kasus satu jenis cacat, dan penolakan dataset yang terlalu kecil.
- `deno task build`: build frontend (TypeScript + Vite) berhasil.
- `scripts/inspect_dataset.py`: verifikasi jumlah, dimensi, dan keterbacaan citra sebelum
  training.

---

## 5. Referensi

1. Haralick, R. M., Shanmugam, K., & Dinstein, I. (1973). Textural Features for Image
   Classification. *IEEE Transactions on Systems, Man, and Cybernetics*, SMC-3(6),
   610–621.
2. Ojala, T., Pietikäinen, M., & Mäenpää, T. (2002). Multiresolution Gray-Scale and
   Rotation Invariant Texture Classification with Local Binary Patterns. *IEEE
   Transactions on Pattern Analysis and Machine Intelligence*, 24(7), 971–987.
3. Cortes, C., & Vapnik, V. (1995). Support-Vector Networks. *Machine Learning*, 20(3),
   273–297.
4. Zuiderveld, K. (1994). Contrast Limited Adaptive Histogram Equalization. In
   *Graphics Gems IV* (pp. 474–485). Academic Press.
