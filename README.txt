SUARA ANALISIS BATUK - VERSI INPUT LINK KAGGLE

Perubahan:
- Dashboard menyediakan kolom untuk mengetik/menempelkan URL halaman dataset Kaggle.
- Tidak memakai st.file_uploader().
- Tombol Ambil Dataset mengunduh dataset menggunakan KaggleHub.
- URL default: https://www.kaggle.com/datasets/orvile/coughvid-v3

Menjalankan:
1. pip install -r requirements.txt
2. streamlit run app.py

Deploy:
1. Upload app.py, requirements.txt, dan folder streamlit_assets ke GitHub.
2. Hubungkan repository ke Streamlit Community Cloud.
3. Tempel URL Kaggle di sidebar, lalu klik Ambil Dataset.

Catatan:
- Dataset harus publik dan dapat diakses server. Jika Kaggle meminta autentikasi,
  atur kredensial melalui Streamlit Secrets. Jangan menaruh token di kode publik.
- Dataset CoughVID v3 dapat berukuran besar dan memerlukan waktu serta ruang penyimpanan.
- Download dataset mentah tidak otomatis menghasilkan features.csv, stat_results.csv,
  posthoc.csv, model_cv.csv, odds_ratio.csv, atau pca.csv. File hasil analisis tersebut
  tetap perlu dihasilkan melalui pipeline analisis dan disimpan di streamlit_assets.
- Dashboard bukan alat diagnosis medis.
