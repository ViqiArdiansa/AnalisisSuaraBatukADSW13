from pathlib import Path
import re, warnings, subprocess, tempfile
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
from scipy.stats import kruskal, mannwhitneyu
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.decomposition import PCA
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import make_scorer, f1_score
warnings.filterwarnings("ignore")

APP_DIR = Path(__file__).parent
CACHE_DIR = APP_DIR / "data_cache"
CACHE_DIR.mkdir(exist_ok=True)
FEATURES = ["duration_s", "rms_mean", "zcr_mean", "centroid_mean", "flatness_mean", "n_bursts"]
DEFAULT_URL = "https://www.kaggle.com/datasets/orvile/coughvid-v3"
AUDIO_EXT = {".wav", ".webm", ".ogg", ".mp3", ".flac", ".m4a"}

st.set_page_config(page_title="Suara Analisis Batuk", page_icon="🎙️", layout="wide")
st.title("🎙️ Suara Analisis Batuk")
st.caption("Eksplorasi karakteristik akustik batuk dari dataset COUGHVID. Bukan alat diagnosis medis.")

def kaggle_handle(url):
    m = re.search(r"kaggle\.com/datasets/([^/?#]+/[^/?#]+)", str(url).strip())
    if m:
        return m.group(1)
    m = re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", str(url).strip())
    return str(url).strip() if m else None

def norm_status(x):
    s = str(x).strip().lower().replace("_", "-")
    if s in ("covid", "covid19", "covid-19"):
        return "COVID-19"
    if s == "healthy": return "Healthy"
    if s == "symptomatic": return "Symptomatic"
    return np.nan

def find_metadata(root):
    candidates = list(Path(root).rglob("*.csv"))
    for p in candidates:
        try:
            cols = {c.lower().strip() for c in pd.read_csv(p, nrows=3).columns}
            if "status" in cols:
                return p
        except Exception:
            continue
    return None

def locate_audio_files(root):
    return [p for p in Path(root).rglob("*") if p.is_file() and p.suffix.lower() in AUDIO_EXT]

def metadata_audio_key(row):
    for col in ["audio_name", "file_name", "filename", "uuid"]:
        if col in row.index and pd.notna(row[col]):
            value = Path(str(row[col])).stem
            if value:
                return value
    return None

def extract_one_audio(path):
    import librosa
    import soundfile as sf

    path = Path(path)
    # Baca langsung jika format didukung; jika tidak, decode menggunakan FFmpeg.
    try:
        y, sr = sf.read(str(path), dtype="float32", always_2d=False)
        if getattr(y, "ndim", 1) > 1:
            y = np.mean(y, axis=1)
        if sr != 22050:
            y = librosa.resample(y, orig_sr=sr, target_sr=22050)
            sr = 22050
        y = y[: int(sr * 30)]
    except Exception:
        with tempfile.TemporaryDirectory() as tmp:
            wav_path = Path(tmp) / "decoded.wav"
            command = [
                "ffmpeg", "-nostdin", "-y", "-i", str(path),
                "-t", "30", "-ac", "1", "-ar", "22050",
                "-vn", str(wav_path)
            ]
            result = subprocess.run(command, capture_output=True, text=True, timeout=90)
            if result.returncode != 0 or not wav_path.exists():
                detail = (result.stderr or result.stdout or "FFmpeg gagal membaca audio")[-1200:]
                raise RuntimeError(f"Gagal decode {path.suffix}: {detail}")
            y, sr = sf.read(str(wav_path), dtype="float32")
    if len(y) == 0:
        raise ValueError("audio kosong setelah decoding")
    duration = len(y) / sr
    rms = librosa.feature.rms(y=y)[0]
    zcr = librosa.feature.zero_crossing_rate(y)[0]
    centroid = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
    flatness = librosa.feature.spectral_flatness(y=y)[0]
    # Hitung burst sederhana dari envelope RMS yang melewati ambang relatif.
    env = librosa.feature.rms(y=y, frame_length=2048, hop_length=512)[0]
    threshold = max(float(np.percentile(env, 75)), float(np.mean(env) * 1.5))
    active = env > threshold
    bursts = int(np.sum(active & ~np.r_[False, active[:-1]]))
    return {
        "duration_s": float(duration),
        "rms_mean": float(np.mean(rms)),
        "zcr_mean": float(np.mean(zcr)),
        "centroid_mean": float(np.mean(centroid)),
        "flatness_mean": float(np.mean(flatness)),
        "n_bursts": bursts
    }

@st.cache_data(show_spinner=False)
def download_dataset(handle):
    import kagglehub
    return kagglehub.dataset_download(handle)

def build_features(root, limit):
    meta_path = find_metadata(root)
    if meta_path is None:
        raise RuntimeError("CSV metadata dengan kolom status tidak ditemukan di dataset.")
    meta = pd.read_csv(meta_path)
    meta.columns = [str(c).strip() for c in meta.columns]
    status_col = next((c for c in meta.columns if c.lower() == "status"), None)
    meta["status_clean"] = meta[status_col].map(norm_status)
    meta = meta[meta["status_clean"].notna()].copy()

    audio_files = locate_audio_files(root)
    if not audio_files:
        raise RuntimeError("File audio tidak ditemukan. Ekstensi yang dicari: WAV, WEBM, OGG, MP3, FLAC, M4A.")
    by_stem = {}
    for p in audio_files:
        by_stem.setdefault(p.stem, p)

    # Cocokkan metadata dengan audio berdasarkan UUID/nama file.
    matched = []
    for _, row in meta.iterrows():
        key = metadata_audio_key(row)
        if key and key in by_stem:
            matched.append((row, by_stem[key]))
    if not matched:
        # Fallback hanya bila urutan metadata dan audio tidak dapat dipasangkan:
        # jangan memasangkan secara acak karena dapat salah memberi label.
        raise RuntimeError("Tidak berhasil mencocokkan metadata dengan audio berdasarkan uuid/file_name/audio_name.")

    if limit > 0:
        matched = matched[:limit]
    rows, errors = [], []
    progress = st.progress(0, text="Mengekstrak fitur audio...")
    for i, (meta_row, audio_path) in enumerate(matched):
        try:
            feats = extract_one_audio(audio_path)
            item = {
                "audio_path": str(audio_path),
                "audio_name": audio_path.name,
                "status": meta_row["status_clean"],
            }
            if "age" in meta_row.index: item["age"] = meta_row["age"]
            if "gender" in meta_row.index: item["gender"] = meta_row["gender"]
            item.update(feats)
            rows.append(item)
        except Exception as e:
            errors.append(f"{audio_path.name}: {e}")
        progress.progress((i + 1) / len(matched), text=f"Memproses audio {i+1}/{len(matched)}")
    progress.empty()
    result = pd.DataFrame(rows)
    if result.empty:
        preview = "\\n".join(errors[:8]) if errors else "Tidak ada rincian error dari decoder."
        raise RuntimeError(
            "Tidak ada audio yang berhasil diekstrak. Contoh error per file:\\n" + preview
        )
    return result, len(matched), errors, str(meta_path)

def compute_stats(df):
    records = []
    for feature in FEATURES:
        groups = [g[feature].dropna().values for _, g in df.groupby("status") if len(g[feature].dropna())]
        names = [name for name, g in df.groupby("status") if len(g[feature].dropna())]
        if len(groups) >= 2:
            h, p = kruskal(*groups)
            records.append({"fitur": feature, "H": h, "p_value": p, "jumlah_grup": len(groups)})
    stats = pd.DataFrame(records)
    post = []
    for feature in FEATURES:
        for a, b in [("Healthy","Symptomatic"),("Healthy","COVID-19"),("Symptomatic","COVID-19")]:
            x = df.loc[df.status == a, feature].dropna()
            y = df.loc[df.status == b, feature].dropna()
            if len(x) and len(y):
                u, p = mannwhitneyu(x, y, alternative="two-sided")
                post.append({"fitur":feature, "kelompok_1":a, "kelompok_2":b, "U":u, "p_value":p})
    return stats, pd.DataFrame(post)

with st.sidebar:
    st.header("Sumber Dataset")
    url = st.text_input("Ketik / tempel link dataset Kaggle", value=DEFAULT_URL)
    max_audio = st.select_slider("Jumlah audio yang diproses", options=[100, 250, 500, 1000, 2000, 0], value=500,
                                 format_func=lambda x: "Semua audio cocok" if x == 0 else f"{x:,} audio")
    st.caption("Disarankan mulai dari 500 audio agar proses tidak terlalu berat.")
    if st.button("Ambil Dataset & Proses", type="primary", use_container_width=True):
        handle = kaggle_handle(url)
        if not handle:
            st.error("Link Kaggle tidak valid. Contoh: https://www.kaggle.com/datasets/orvile/coughvid-v3")
        else:
            try:
                with st.spinner("Mengunduh dataset dari Kaggle..."):
                    root = download_dataset(handle)
                st.session_state["dataset_root"] = str(root)
                st.session_state["dataset_handle"] = handle
                with st.spinner("Mengekstrak fitur dan menjalankan analisis..."):
                    features, attempted, errors, meta_path = build_features(root, int(max_audio))
                    st.session_state["features"] = features
                    st.session_state["attempted"] = attempted
                    st.session_state["errors"] = errors
                    st.session_state["metadata_path"] = meta_path
                st.success(f"Berhasil memproses {len(features)} audio dari {attempted} audio yang dicoba.")
            except Exception as e:
                st.error(f"Proses gagal: {e}")
                st.info("Jika error menyebut ffmpeg, pastikan packages.txt berisi ffmpeg. Jika error menyebut format/decoder, kirimkan rincian error file yang sekarang ditampilkan. Autentikasi Kaggle hanya diperlukan bila unduhan dataset gagal.")
    if st.session_state.get("features") is not None:
        st.success("Dataset sudah diproses.")
        if st.button("Reset hasil proses", use_container_width=True):
            for k in ["features","attempted","errors","metadata_path","dataset_root","dataset_handle"]:
                st.session_state.pop(k, None)
            st.rerun()

page = st.sidebar.radio("Navigasi", ["Ringkasan","Dataset Kaggle","Data & distribusi","Analisis statistik","PCA","Evaluasi model","Eksplorasi audio"])
df = st.session_state.get("features")

if df is None:
    st.info("Masukkan link Kaggle di sidebar, pilih jumlah audio, lalu klik **Ambil Dataset & Proses**. Default pemrosesan adalah 500 audio.")
    st.stop()

st.caption(f"Dataset: {st.session_state.get('dataset_handle','-')} | Audio berhasil diproses: {len(df):,}")
if page == "Ringkasan":
    st.subheader("Ringkasan")
    c1,c2,c3 = st.columns(3)
    c1.metric("Audio berhasil diproses", f"{len(df):,}")
    c2.metric("Jumlah status", df["status"].nunique())
    c3.metric("Jumlah fitur akustik", len(FEATURES))
    st.plotly_chart(px.histogram(df, x="status", color="status", title="Distribusi status kesehatan"), use_container_width=True)
    st.dataframe(df[["audio_name","status"] + FEATURES].head(10), use_container_width=True)
elif page == "Dataset Kaggle":
    st.subheader("Dataset dan kualitas ekstraksi")
    st.write(f"Metadata ditemukan: `{st.session_state.get('metadata_path')}`")
    st.write(f"Audio dicoba: {st.session_state.get('attempted',0)} | Berhasil: {len(df)} | Gagal: {len(st.session_state.get('errors',[]))}")
    st.dataframe(df, use_container_width=True)
    if st.session_state.get("errors"):
        with st.expander("Detail audio yang gagal diproses"):
            st.write(st.session_state["errors"][:100])
    st.download_button("Unduh features.csv", df.to_csv(index=False).encode("utf-8"), "features.csv", "text/csv")
elif page == "Data & distribusi":
    st.subheader("Data dan distribusi")
    st.write("Jumlah observasi:", len(df))
    st.dataframe(df.groupby("status")[FEATURES].agg(["count","mean","median","std"]).round(4), use_container_width=True)
    st.plotly_chart(px.histogram(df, x="status", color="status", title="Jumlah audio per status"), use_container_width=True)
    feature = st.selectbox("Pilih fitur untuk melihat distribusi", FEATURES)
    st.plotly_chart(px.box(df, x="status", y=feature, color="status", points="outliers"), use_container_width=True)
    st.plotly_chart(px.histogram(df, x=feature, color="status", barmode="overlay", opacity=.65), use_container_width=True)
elif page == "Analisis statistik":
    st.subheader("Analisis statistik antarstatus")
    stats, post = compute_stats(df)
    st.markdown("**Uji Kruskal–Wallis**")
    st.dataframe(stats, use_container_width=True)
    st.markdown("**Uji lanjut Mann–Whitney U (perbandingan berpasangan)**")
    st.dataframe(post, use_container_width=True)
    st.caption("p-value post-hoc ditampilkan apa adanya; untuk inferensi formal, lakukan koreksi multipel seperti Holm atau Benjamini–Hochberg.")
elif page == "PCA":
    st.subheader("Principal Component Analysis")
    valid = df[FEATURES].replace([np.inf,-np.inf], np.nan).dropna()
    if len(valid) < 3:
        st.warning("Minimal tiga observasi lengkap diperlukan untuk PCA.")
    else:
        scaled = StandardScaler().fit_transform(valid)
        model = PCA(n_components=2)
        coords = model.fit_transform(scaled)
        plot_df = pd.DataFrame(coords, columns=["PC1","PC2"], index=valid.index).join(df[["status"]])
        st.write(f"Variansi PC1: {model.explained_variance_ratio_[0]:.2%} | PC2: {model.explained_variance_ratio_[1]:.2%} | Total: {model.explained_variance_ratio_.sum():.2%}")
        st.plotly_chart(px.scatter(plot_df, x="PC1", y="PC2", color="status", title="PCA berdasarkan fitur akustik"), use_container_width=True)
        loadings = pd.DataFrame(model.components_.T, index=FEATURES, columns=["PC1","PC2"])
        st.dataframe(loadings, use_container_width=True)
        st.download_button("Unduh koordinat PCA", plot_df.to_csv(index=False).encode(), "pca.csv", "text/csv")
elif page == "Evaluasi model":
    st.subheader("Evaluasi model klasifikasi status")
    model_df = df[FEATURES + ["status"]].replace([np.inf,-np.inf], np.nan).dropna()
    counts = model_df.status.value_counts()
    if len(counts) < 2 or counts.min() < 2:
        st.warning("Setiap kelas membutuhkan minimal dua observasi untuk evaluasi silang.")
    else:
        X = model_df[FEATURES]
        y = LabelEncoder().fit_transform(model_df["status"])
        n_splits = min(5, int(counts.min()))
        clf = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                            RandomForestClassifier(n_estimators=250, class_weight="balanced", random_state=42))
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
        scores = cross_validate(clf, X, y, cv=cv, scoring={"accuracy":"accuracy","f1_macro":"f1_macro"}, error_score="raise")
        result = pd.DataFrame({"Metrik":["Accuracy","Macro F1"],"Rata-rata":[scores["test_accuracy"].mean(),scores["test_f1_macro"].mean()],
                               "SD":[scores["test_accuracy"].std(),scores["test_f1_macro"].std()]})
        st.dataframe(result.round(4), use_container_width=True)
        st.caption(f"Random Forest, {n_splits}-fold Stratified CV. Hasil ini bersifat eksploratif dan dipengaruhi ukuran sampel serta ketidakseimbangan kelas.")
elif page == "Eksplorasi audio":
    st.subheader("Eksplorasi audio")
    options = df[["audio_name","audio_path","status"]].drop_duplicates()
    selected = st.selectbox("Pilih rekaman", options.index, format_func=lambda i: f"{options.loc[i,'audio_name']} — {options.loc[i,'status']}")
    rec = options.loc[selected]
    audio_path = Path(rec["audio_path"])
    if audio_path.exists():
        st.audio(str(audio_path))
        st.write(f"Status metadata: **{rec['status']}**")
        st.dataframe(df.loc[df.audio_path == rec["audio_path"], FEATURES].head(1), use_container_width=True)
    else:
        st.warning("File audio tidak tersedia pada sesi ini. Silakan proses ulang dataset.")
