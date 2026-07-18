import streamlit as st
import pandas as pd

from modules.preprocessing import preprocess_data
from modules.visualization import (
    show_dataset,
    show_statistics,
    show_correlation,
    show_histogram
)
from modules.model import decision_tree_model
from modules.prediction import show_prediction_form

st.set_page_config(
    page_title="Prediksi Suhu menggunakan Decision Tree Classification",
    layout="wide"
)

st.title("📊 Prediksi Suhu menggunakan Decision Tree Classification")

uploaded_file = st.file_uploader(
    "Upload Dataset CSV",
    type=["csv"]
)

if uploaded_file is not None:

    df = pd.read_csv(uploaded_file, sep=None, engine="python")

    st.success("Dataset berhasil diupload!")

    show_dataset(df)

    show_statistics(df)

    show_histogram(df)

    show_correlation(df)

    st.write(df.head())
    st.write(df.dtypes)

    st.divider()

    st.subheader("Target")

    df_processed, encoders = preprocess_data(df)

    target = st.selectbox(
        "Pilih Kolom Target",
        df_processed.columns
    )

    if st.button("Train Decision Tree"):

        model, feature_columns = decision_tree_model(df_processed, target)

        # Simpan hasil training di session_state supaya tidak hilang
        # saat halaman rerun (misalnya saat user mengisi form prediksi)
        st.session_state["model"] = model
        st.session_state["feature_columns"] = feature_columns
        st.session_state["encoders"] = encoders
        st.session_state["target"] = target
        st.session_state["raw_df"] = df

    # Tampilkan form prediksi HANYA jika model sudah pernah dilatih
    if "model" in st.session_state:

        st.divider()

        show_prediction_form(
            st.session_state["model"],
            st.session_state["feature_columns"],
            st.session_state["encoders"],
            st.session_state["target"],
            st.session_state["raw_df"]
        )