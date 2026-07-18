import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns

def show_dataset(df):

    st.subheader("Dataset")

    st.dataframe(df)

def show_statistics(df):

    st.subheader("Statistik")

    st.write(df.describe())

def show_histogram(df):

    st.subheader("Histogram")

    numeric = df.select_dtypes(include="number")

    if numeric.empty:
        st.warning("Dataset tidak memiliki kolom numerik.")
        return

    column = st.selectbox(
        "Pilih Kolom Histogram",
        numeric.columns.tolist()
    )

    fig, ax = plt.subplots()

    ax.hist(numeric[column], bins=20)

    ax.set_xlabel(column)
    ax.set_ylabel("Frekuensi")

    st.pyplot(fig)

def show_correlation(df):

    numeric = df.select_dtypes(include="number")

    st.subheader("Heatmap Korelasi")

    fig,ax = plt.subplots(figsize=(8,6))

    sns.heatmap(
        numeric.corr(),
        annot=True,
        cmap="Blues",
        ax=ax
    )

    st.pyplot(fig)