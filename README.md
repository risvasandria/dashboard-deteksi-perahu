# Dashboard Deteksi & Tracking Perahu (YOLO11n + ByteTrack / BoT-SORT)

## Jalankan lokal
```bash
pip install -r requirements.txt
streamlit run app.py
```
Buka halaman **🔍 Deteksi & Tracking**: unggah gambar/video, atur confidence, pilih ByteTrack atau BoT-SORT.

## Struktur
- `models/best.pt` – bobot YOLO11n hasil training (ganti dengan model baru bila perlu, nama tetap `best.pt`)
- `models/bytetrack.yaml`, `models/botsort.yaml` – konfigurasi tracker penelitian
- `data/` – data hasil penelitian (halaman Ringkasan, Perbandingan, dst.)
