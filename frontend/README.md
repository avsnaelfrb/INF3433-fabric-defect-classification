# Frontend — Monitoring Cacat Kain

Vue 3 + Vite + TypeScript, dijalankan dengan Deno.

## Menjalankan

Prasyarat: Deno terpasang, dan backend FastAPI berjalan di `http://localhost:8000`.

```sh
cd frontend
deno install
deno task dev
```

Buka `http://localhost:5173` (localhost dianggap secure context oleh browser).

Build produksi:

```sh
deno task build
deno task preview
```

## Konfigurasi backend

Default base URL backend adalah `http://localhost:8000`. Untuk mengganti:

```sh
VITE_API_BASE_URL=http://192.168.1.10:8000 deno task dev
```

Atau buat `frontend/.env.local`:

```sh
VITE_API_BASE_URL=http://192.168.1.10:8000
```

WebSocket `/api/ws/live` diturunkan otomatis dari base URL (`http` → `ws`, `https` → `wss`). Restart dev server setelah mengubah env.

## Alur aplikasi

- **Mulai Kamera** memanggil `navigator.mediaDevices.getUserMedia()` (ideal 640x480), menampilkan preview (mirror), lalu membuka WebSocket dan memeriksa `GET /api/health`.
- ROI persegi di tengah berukuran 60% sisi terpendek frame. Crop ROI dikirim sebagai JPEG kualitas 0.8 setiap 250 ms (±4 fps) sebagai frame biner WebSocket.
- Setiap balasan `prediction` ditampilkan sebagai overlay di dalam preview kamera: label smoothed, label mentah, `processing_ms`, dan waktu pembaruan. Label berupa kelas multi-kelas (`normal`, `hole_defect`, `stain_defect`) dan diubah ke teks ramah (`Hole Defect`) di UI. Backend memakai gate `normal` vs cacat, jadi kain normal cenderung tetap berlabel `normal`. Tidak ada skor confidence karena SVM tidak menghasilkan probabilitas terkalibrasi.
- Jika model belum tersedia, UI menampilkan peringatan untuk menjalankan training di backend. Jika WebSocket terputus saat kamera aktif, koneksi dicoba ulang setiap 2 detik.
- **Hentikan Kamera** atau meninggalkan halaman menutup MediaStream tracks, timer frame/retry, dan WebSocket.

## Catatan

- Kamera browser memerlukan secure context: `localhost` atau HTTPS.
- Agar akurasi lebih stabil, isi kotak ROI dengan kain pada perbesaran yang kira-kira sama dengan dataset (serat kain terlihat jelas) dan hindari bayangan atau kilau berlebih.
