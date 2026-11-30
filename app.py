from pathlib import Path
import re
import pandas as pd
import streamlit as st
import plotly.express as px

APP_DIR = Path(__file__).parent
ASSET_DIR = APP_DIR / "streamlit_assets"
AUDIO_DIR = ASSET_DIR / "demo_audio"
DEFAULT_KAGGLE_URL = "https://www.kaggle.com/datasets/orvile/coughvid-v3"

st.set_page_config(page_title="Suara Analisis Batuk", page_icon="🎙️", layout="wide")
st.title("🎙️ Suara Analisis Batuk")
st.caption("Dashboard eksplorasi karakteristik akustik batuk berdasarkan dataset COUGHVID v3.")

def extract_kaggle_handle(url):
    value = str(url).strip().rstrip("/")
    match = re.search(r"(?:https?://(?:www\.)?kaggle\.com/datasets/)?([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)", value)
    return match.group(1) if match else None

@st.cache_data(show_spinner=False)
def load_local_csv(filename):
    path = ASSET_DIR / filename
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except Exception as exc:
        st.warning(f"Gagal membaca {filename}: {exc}")
        return pd.DataFrame()

def clean_status(value):
    low = str(value).strip().lower()
    if low in {"covid", "covid19", "covid-19"}:
        return "COVID-19"
    if low == "healthy":
        return "Healthy"
    if low == "symptomatic":
        return "Symptomatic"
    return str(value).strip()

def find_metadata_csv(root):
    for candidate in Path(root).rglob("*.csv"):
        try:
            sample = pd.read_csv(candidate, nrows=5)
            if "status" in {str(c).strip().lower() for c in sample.columns}:
                return candidate
        except Exception:
            pass
    return None

if "dataset_dir" not in st.session_state:
    st.session_state.dataset_dir = None
if "dataset_handle" not in st.session_state:
    st.session_state.dataset_handle = None
if "metadata_path" not in st.session_state:
    st.session_state.metadata_path = None

with st.sidebar:
    st.header("Sumber Dataset")
    kaggle_url = st.text_input(
        "Tempel link dataset Kaggle",
        value=DEFAULT_KAGGLE_URL,
        placeholder="https://www.kaggle.com/datasets/owner/nama-dataset",
        help="Masukkan URL halaman dataset Kaggle, bukan link file satu per satu."
    )
    if st.button("Ambil Dataset", type="primary", use_container_width=True):
        handle = extract_kaggle_handle(kaggle_url)
        if not handle:
            st.error("Format link tidak dikenali. Contoh: https://www.kaggle.com/datasets/orvile/coughvid-v3")
        else:
            try:
                import kagglehub
                with st.spinner(f"Mengunduh dataset {handle} dari Kaggle..."):
                    downloaded_path = kagglehub.dataset_download(handle)
                    metadata = find_metadata_csv(downloaded_path)
                st.session_state.dataset_dir = str(downloaded_path)
                st.session_state.dataset_handle = handle
                st.session_state.metadata_path = str(metadata) if metadata else None
                st.success("Dataset berhasil diambil.")
            except Exception as exc:
                st.error(
                    "Dataset gagal diunduh. Pastikan dataset publik dan dapat diakses server. "
                    "Jika Kaggle meminta autentikasi, atur kredensial melalui Streamlit Secrets. "
                    f"Detail: {exc}"
                )

    if st.session_state.dataset_dir:
        st.success(f"Dataset aktif: {st.session_state.dataset_handle}")
        if st.button("Hapus sesi dataset", use_container_width=True):
            st.session_state.dataset_dir = None
            st.session_state.dataset_handle = None
            st.session_state.metadata_path = None
            st.rerun()

    st.divider()
    page = st.radio(
        "Navigasi",
        ["Ringkasan", "Dataset Kaggle", "Data & distribusi", "Analisis statistik",
         "PCA", "Evaluasi model", "Eksplorasi audio"]
    )
    st.caption("Dashboard untuk eksplorasi akademik, bukan alat diagnosis.")

# File berikut merupakan hasil analisis yang sudah dihitung sebelumnya.
features = load_local_csv("features.csv")
stats = load_local_csv("stat_results.csv")
posthoc = load_local_csv("posthoc.csv")
cv = load_local_csv("model_cv.csv")
odds = load_local_csv("odds_ratio.csv")
pca = load_local_csv("pca.csv")
demo = load_local_csv("demo_index.csv")

for frame in (features, pca, demo):
    if not frame.empty and "status" in frame.columns:
        frame["status_tampil"] = frame["status"].map(clean_status)

dataset_dir = st.session_state.dataset_dir
metadata_path = st.session_state.metadata_path

if page == "Ringkasan":
    st.subheader("Ringkasan eksekutif")
    if dataset_dir:
        st.success(f"Dataset Kaggle aktif: {st.session_state.dataset_handle}")
    else:
        st.info("Tempel link Kaggle di sidebar, lalu tekan **Ambil Dataset**.")
    if features.empty:
        st.warning(
            "Hasil ekstraksi fitur belum tersedia. Pengambilan dataset mentah tidak otomatis "
            "menghasilkan fitur akustik, uji statistik, PCA, atau evaluasi model."
        )
    else:
        a, b, c = st.columns(3)
        a.metric("Jumlah rekaman fitur", f"{len(features):,}")
        excluded = {"audio_path", "status", "status_tampil", "age", "gender", "file_name", "audio_name", "cough_detected"}
        b.metric("Jumlah fitur", str(len([x for x in features.columns if x not in excluded])))
        c.metric("Sampel audio demo", f"{len(demo):,}" if not demo.empty else "0")
        if "status_tampil" in features.columns:
            counts = features["status_tampil"].value_counts().rename_axis("Status").reset_index(name="Jumlah")
            st.plotly_chart(px.bar(counts, x="Status", y="Jumlah", color="Status"), use_container_width=True)
        if not stats.empty:
            st.markdown("### Hasil analisis statistik")
            st.dataframe(stats, use_container_width=True, hide_index=True)
    st.warning("Hasil dashboard bersifat eksploratif dan bukan diagnosis atau skrining medis.")

elif page == "Dataset Kaggle":
    st.subheader("Dataset mentah dari Kaggle")
    if not dataset_dir:
        st.info("Belum ada dataset. Masukkan link Kaggle di sidebar dan tekan **Ambil Dataset**.")
    else:
        root = Path(dataset_dir)
        all_files = [p for p in root.rglob("*") if p.is_file()]
        audio_files = [p for p in all_files if p.suffix.lower() in {".wav", ".webm", ".mp3", ".ogg", ".flac"}]
        csv_files = [p for p in all_files if p.suffix.lower() == ".csv"]
        a, b, c = st.columns(3)
        a.metric("Total file", f"{len(all_files):,}")
        b.metric("File CSV", f"{len(csv_files):,}")
        c.metric("File audio", f"{len(audio_files):,}")
        if metadata_path and Path(metadata_path).exists():
            metadata = pd.read_csv(metadata_path)
            st.markdown(f"### Preview metadata: `{Path(metadata_path).name}`")
            st.write("Dimensi metadata:", metadata.shape)
            st.dataframe(metadata.head(50), use_container_width=True, hide_index=True)
            if "status" in metadata.columns:
                counts = metadata["status"].astype(str).map(clean_status).value_counts().rename_axis("Status").reset_index(name="Jumlah")
                st.plotly_chart(px.bar(counts, x="Status", y="Jumlah", color="Status"), use_container_width=True)
        else:
            st.warning("CSV metadata dengan kolom status tidak ditemukan otomatis.")
        with st.expander("Contoh daftar file dataset"):
            st.dataframe(pd.DataFrame({"File": [str(p.relative_to(root)) for p in all_files[:100]]}),
                         use_container_width=True, hide_index=True)
        st.caption("Dataset mentah berhasil diambil; proses ekstraksi fitur dan analisis tetap merupakan tahap terpisah.")

elif page == "Data & distribusi":
    st.subheader("Data dan distribusi")
    if features.empty:
        st.info("features.csv belum tersedia.")
    else:
        st.write("Dimensi data:", features.shape)
        st.dataframe(features.head(100), use_container_width=True)
        if "status_tampil" in features.columns:
            counts = features["status_tampil"].value_counts().reset_index()
            counts.columns = ["Status", "Jumlah"]
            st.plotly_chart(px.pie(counts, names="Status", values="Jumlah"), use_container_width=True)
        numeric = features.select_dtypes(include="number")
        if not numeric.empty:
            selected = st.selectbox("Pilih fitur numerik", numeric.columns)
            if "status_tampil" in features.columns:
                fig = px.box(features, x="status_tampil", y=selected, color="status_tampil", points="all")
            else:
                fig = px.histogram(features, x=selected)
            st.plotly_chart(fig, use_container_width=True)

elif page == "Analisis statistik":
    st.subheader("Analisis statistik")
    t1, t2 = st.tabs(["Kruskal-Wallis", "Post-hoc"])
    with t1:
        if stats.empty:
            st.info("stat_results.csv belum tersedia.")
        else:
            st.dataframe(stats, use_container_width=True, hide_index=True)
    with t2:
        if posthoc.empty:
            st.info("posthoc.csv belum tersedia.")
        else:
            st.dataframe(posthoc, use_container_width=True, hide_index=True)

elif page == "PCA":
    st.subheader("Pemetaan PCA")
    if pca.empty or not {"PC1", "PC2"}.issubset(pca.columns):
        st.info("pca.csv belum tersedia atau belum memiliki kolom PC1 dan PC2.")
    else:
        color = "status_tampil" if "status_tampil" in pca.columns else None
        hover = [x for x in pca.columns if x not in {"PC1", "PC2"}]
        st.plotly_chart(px.scatter(pca, x="PC1", y="PC2", color=color, hover_data=hover),
                        use_container_width=True)
        st.caption("PCA merupakan visualisasi reduksi dimensi, bukan bukti pemisahan kelas.")

elif page == "Evaluasi model":
    st.subheader("Evaluasi model machine learning")
    if cv.empty:
        st.info("model_cv.csv belum tersedia.")
    else:
        st.dataframe(cv, use_container_width=True, hide_index=True)
        options = [x for x in ["AUC", "ROC_AUC", "bal_acc", "F1", "F1_macro"] if x in cv.columns]
        if not options:
            options = list(cv.select_dtypes(include="number").columns)
        if options:
            metric = st.selectbox("Metrik visualisasi", options)
            if "set_prediktor" in cv.columns:
                st.plotly_chart(px.bar(cv, x="set_prediktor", y=metric,
                                       color="model" if "model" in cv.columns else None,
                                       barmode="group"), use_container_width=True)
    st.markdown("### Odds ratio")
    if odds.empty:
        st.info("odds_ratio.csv belum tersedia.")
    else:
        st.dataframe(odds, use_container_width=True, hide_index=True)

elif page == "Eksplorasi audio":
    st.subheader("Cuplikan audio")
    if not demo.empty:
        if "status_tampil" in demo.columns:
            selected_status = st.selectbox("Pilih status", ["Healthy", "Symptomatic", "COVID-19"])
            subset = demo[demo["status_tampil"] == selected_status]
        elif "status" in demo.columns:
            selected_status = st.selectbox("Pilih status", sorted(demo["status"].dropna().unique()))
            subset = demo[demo["status"] == selected_status]
        else:
            subset = demo
        for _, row in subset.iterrows():
            filename = str(row.get("file", ""))
            audio_path = AUDIO_DIR / filename
            with st.container(border=True):
                st.markdown(f"**{filename}**")
                if audio_path.exists():
                    st.audio(str(audio_path), format="audio/wav")
                else:
                    st.error(f"File demo tidak ditemukan: {audio_path}")
                if pd.notna(row.get("duration_s", None)):
                    st.caption(f"Durasi: {float(row['duration_s']):.2f} detik")
    elif dataset_dir:
        root = Path(dataset_dir)
        audio_files = [p for p in root.rglob("*") if p.suffix.lower() in {".wav", ".webm", ".mp3", ".ogg", ".flac"}]
        if audio_files:
            options = {str(p.relative_to(root)): p for p in audio_files[:500]}
            choice = st.selectbox("Pilih file audio", list(options))
            st.audio(str(options[choice]))
        else:
            st.info("Tidak ditemukan file audio yang didukung.")
    else:
        st.info("Ambil dataset Kaggle atau siapkan demo_index.csv dan folder demo_audio.")

st.divider()
st.caption(
    "COUGHVID merupakan dataset crowdsourced dan label kesehatan dapat bersifat self-reported. "
    "Dashboard ini ditujukan untuk pembelajaran dan eksplorasi data, bukan diagnosis medis."
)
