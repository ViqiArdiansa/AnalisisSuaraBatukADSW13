SUARA ANALISIS BATUK - PEMROSESAN OTOMATIS DARI LINK KAGGLE

Cara menjalankan:
1. Simpan app.py dan requirements.txt dalam repository GitHub.
2. Deploy repository di Streamlit Community Cloud.
3. Pada dashboard, tempel link dataset Kaggle.
4. Pilih jumlah audio (default 500) lalu klik Ambil Dataset & Proses.

Fitur:
- Download dataset melalui KaggleHub.
- Cari metadata CSV yang memiliki kolom status.
- Cocokkan audio dengan metadata berdasarkan audio_name/file_name/uuid.
- Ekstraksi enam fitur: duration_s, rms_mean, zcr_mean, centroid_mean,
  flatness_mean, n_bursts.
- Distribusi data, Kruskal-Wallis, post-hoc Mann-Whitney, PCA,
  evaluasi Random Forest, dan eksplorasi audio.

Catatan:
- Dataset harus dapat diakses oleh KaggleHub. Bila Kaggle meminta autentikasi,
  atur kredensial melalui Streamlit Secrets sesuai panduan KaggleHub.
- Default 500 audio untuk mengurangi risiko timeout/RAM. Pilihan "Semua audio"
  dapat sangat berat untuk Streamlit Cloud.
- Aplikasi memerlukan kolom metadata status dan kolom pengenal audio yang cocok
  dengan nama file (audio_name, file_name, atau uuid).
- WEBM memerlukan decoder FFmpeg/audioread yang tersedia di runtime.
- Dashboard ini untuk eksplorasi akademik, bukan alat diagnosis medis.

PERBAIKAN ERROR AUDIO:
- packages.txt menambahkan FFmpeg untuk decoding WEBM.
- App mencoba membaca audio langsung, lalu fallback ke FFmpeg.
- Jika semua audio gagal, dashboard menampilkan contoh error per file agar penyebabnya terlihat.
Pastikan packages.txt ikut di-push ke repository GitHub bersama app.py dan requirements.txt.
