from pathlib import Path
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

APP_DIR = Path(__file__).parent
ASSET_DIR = APP_DIR / "streamlit_assets"
AUDIO_DIR = ASSET_DIR / "demo_audio"

st.set_page_config(
    page_title="Suara Analisis Batuk",
    page_icon="🎙️",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.title("🎙️ Suara Analisis Batuk")
st.caption(
    "Dashboard eksplorasi karakteristik akustik batuk berdasarkan "
    "status kesehatan pada dataset COUGHVID v3."
)

@st.cache_data
def load_csv(filename):
    path = ASSET_DIR / filename
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except Exception as exc:
        st.warning(f"Gagal membaca {filename}: {exc}")
        return pd.DataFrame()

features = load_csv("features.csv")
stats = load_csv("stat_results.csv")
posthoc = load_csv("posthoc.csv")
cv = load_csv("model_cv.csv")
odds = load_csv("odds_ratio.csv")
pca = load_csv("pca.csv")
demo = load_csv("demo_index.csv")

# Standardisasi ringan label status untuk tampilan.
def clean_status(value):
    value = str(value).strip()
    low = value.lower()
    if low in {"covid", "covid19", "covid-19"}:
        return "COVID-19"
    if low == "healthy":
        return "Healthy"
    if low == "symptomatic":
        return "Symptomatic"
    return value

for frame in (features, pca, demo):
    if not frame.empty and "status" in frame.columns:
        frame["status_tampil"] = frame["status"].map(clean_status)

with st.sidebar:
    st.header("Navigasi")
    page = st.radio(
        "Pilih halaman",
        ["Ringkasan", "Data & distribusi", "Analisis statistik",
         "PCA", "Evaluasi model", "Eksplorasi audio"]
    )
    st.divider()
    st.caption("Sumber data: COUGHVID v3")
    st.caption("Dashboard untuk eksplorasi akademik, bukan alat diagnosis.")

if page == "Ringkasan":
    st.subheader("Ringkasan eksekutif")
    if features.empty:
        st.error("File streamlit_assets/features.csv belum ditemukan atau kosong.")
        st.info("Letakkan seluruh file CSV hasil analisis di folder streamlit_assets.")
    else:
        c1, c2, c3 = st.columns(3)
        c1.metric("Jumlah rekaman fitur", f"{len(features):,}")
        c2.metric("Jumlah fitur", str(len([
            c for c in features.columns
            if c not in {"audio_path", "status", "status_tampil", "age", "gender",
                         "file_name", "audio_name", "cough_detected"}
        ])))
        c3.metric("Sampel audio", f"{len(demo):,}" if not demo.empty else "0")

        if "status_tampil" in features.columns:
            counts = features["status_tampil"].value_counts().rename_axis("Status").reset_index(name="Jumlah")
            fig = px.bar(counts, x="Status", y="Jumlah", color="Status",
                         title="Distribusi rekaman berdasarkan status")
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.warning(
                "Kolom status tidak ditemukan di features.csv. "
                "Untuk grafik distribusi status, ekspor features.csv dari feat_status "
                "agar kolom status ikut tersedia."
            )

        st.markdown("### Hasil analisis statistik")
        if not stats.empty:
            st.dataframe(stats, use_container_width=True, hide_index=True)
            sig_col = "signifikan" if "signifikan" in stats.columns else None
            if sig_col:
                n_sig = int(stats[sig_col].astype(str).str.lower().isin(["true", "1", "yes"]).sum())
                st.metric("Fitur signifikan", f"{n_sig} dari {len(stats)}")
        else:
            st.info("stat_results.csv belum tersedia.")

        st.warning(
            "Interpretasi hasil bersifat eksploratif. Signifikansi statistik dan "
            "performa model tidak otomatis menunjukkan kegunaan klinis."
        )

elif page == "Data & distribusi":
    st.subheader("Data dan distribusi")
    if features.empty:
        st.error("features.csv belum ditemukan.")
    else:
        st.write("Dimensi data:", features.shape)
        st.dataframe(features.head(100), use_container_width=True)
        if "status_tampil" in features.columns:
            counts = features["status_tampil"].value_counts().reset_index()
            counts.columns = ["Status", "Jumlah"]
            st.plotly_chart(px.pie(counts, names="Status", values="Jumlah",
                                   title="Proporsi status kesehatan"), use_container_width=True)
        numeric = features.select_dtypes(include="number")
        if not numeric.empty:
            selected = st.selectbox("Pilih fitur numerik", numeric.columns)
            if "status_tampil" in features.columns:
                fig = px.box(features, x="status_tampil", y=selected, color="status_tampil",
                             points="all", title=f"Distribusi {selected} menurut status")
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.plotly_chart(px.histogram(features, x=selected, title=f"Distribusi {selected}"),
                                use_container_width=True)

elif page == "Analisis statistik":
    st.subheader("Analisis statistik")
    tab1, tab2 = st.tabs(["Kruskal-Wallis", "Post-hoc"])
    with tab1:
        if stats.empty:
            st.info("stat_results.csv belum tersedia.")
        else:
            st.dataframe(stats, use_container_width=True, hide_index=True)
            pcol = next((c for c in ["p_fdr", "p_value", "p-value"] if c in stats.columns), None)
            if pcol:
                st.caption(f"Kolom p-value yang ditampilkan: {pcol}")
    with tab2:
        if posthoc.empty:
            st.info("posthoc.csv belum tersedia.")
        else:
            st.dataframe(posthoc, use_container_width=True, hide_index=True)

elif page == "PCA":
    st.subheader("Pemetaan PCA")
    if pca.empty or not {"PC1", "PC2"}.issubset(pca.columns):
        st.info("pca.csv belum tersedia atau belum memiliki kolom PC1 dan PC2.")
    else:
        color_col = "status_tampil" if "status_tampil" in pca.columns else None
        fig = px.scatter(pca, x="PC1", y="PC2", color=color_col,
                         hover_data=[c for c in pca.columns if c not in {"PC1", "PC2"}],
                         title="Sebaran observasi pada dua komponen utama")
        st.plotly_chart(fig, use_container_width=True)
        st.caption("PCA merupakan visualisasi reduksi dimensi, bukan bukti pemisahan kelas.")

elif page == "Evaluasi model":
    st.subheader("Evaluasi model machine learning")
    if cv.empty:
        st.info("model_cv.csv belum tersedia.")
    else:
        st.dataframe(cv, use_container_width=True, hide_index=True)
        metric = st.selectbox("Metrik visualisasi", [
            c for c in ["AUC", "ROC_AUC", "bal_acc", "F1", "F1_macro"]
            if c in cv.columns
        ] or list(cv.select_dtypes(include="number").columns))
        if metric and "set_prediktor" in cv.columns:
            fig = px.bar(cv, x="set_prediktor", y=metric, color="model" if "model" in cv.columns else None,
                         barmode="group", title=f"Perbandingan {metric}")
            st.plotly_chart(fig, use_container_width=True)

    st.markdown("### Odds ratio")
    if odds.empty:
        st.info("odds_ratio.csv belum tersedia.")
    else:
        st.dataframe(odds, use_container_width=True, hide_index=True)

elif page == "Eksplorasi audio":
    st.subheader("Cuplikan audio berdasarkan status")
    if demo.empty:
        st.info("demo_index.csv belum tersedia.")
    else:
        if "status_tampil" not in demo.columns:
            demo["status_tampil"] = demo["status"].map(clean_status)
        statuses = ["Healthy", "Symptomatic", "COVID-19"]
        selected_status = st.selectbox("Pilih status", statuses)
        subset = demo[demo["status_tampil"] == selected_status]
        if subset.empty:
            st.warning(f"Belum ada sampel audio untuk {selected_status}.")
        else:
            for _, row in subset.iterrows():
                filename = str(row.get("file", ""))
                audio_path = AUDIO_DIR / filename
                with st.container(border=True):
                    st.markdown(f"**{filename}**")
                    if audio_path.exists():
                        st.audio(str(audio_path), format="audio/wav")
                    else:
                        st.error(f"File tidak ditemukan: {audio_path}")
                    if pd.notna(row.get("duration_s", None)):
                        st.caption(f"Durasi fitur: {float(row['duration_s']):.2f} detik")

st.divider()
st.caption(
    "Catatan: data COUGHVID bersifat crowdsourced dan label kesehatan dapat bersifat "
    "self-reported. Dashboard ini ditujukan untuk pembelajaran dan eksplorasi data, "
    "bukan diagnosis atau skrining medis."
)
