import pandas as pd
import streamlit as st


def show_prediction_form(model, feature_columns, encoders, target, raw_df):
    """
    Menampilkan form input agar user bisa memasukkan nilai fitur baru
    dan mendapatkan hasil prediksi kategori suhu.

    Parameter:
        model           : model DecisionTreeClassifier yang sudah dilatih
        feature_columns : daftar nama kolom fitur (urutan harus sama
                          seperti saat training)
        encoders        : dict {nama_kolom: LabelEncoder} hasil dari
                          preprocess_data(), dipakai untuk meng-encode
                          input kategorikal & men-decode hasil prediksi
        target          : nama kolom target (misal "target")
        raw_df          : DataFrame asli sebelum di-preprocess, dipakai
                          untuk menentukan nilai default & pilihan
                          kategori pada form input
    """

    st.subheader("🔮 Prediksi Suhu Baru")
    st.write(
        "Masukkan nilai untuk setiap fitur di bawah ini, "
        "lalu klik **Prediksi Suhu** untuk melihat hasilnya."
    )

    input_data = {}
    cols = st.columns(2)

    for i, col in enumerate(feature_columns):
        widget_col = cols[i % 2]

        if col in encoders:
            # Kolom kategorikal -> tampilkan pilihan label asli
            options = list(encoders[col].classes_)

            selected_label = widget_col.selectbox(
                col,
                options,
                key=f"pred_input_{col}"
            )

            # Encode balik ke angka sesuai encoder saat training
            input_data[col] = encoders[col].transform([selected_label])[0]

        else:
            # Kolom numerik -> tampilkan number_input
            if col in raw_df.columns:
                default_value = float(raw_df[col].mean())
                min_value = float(raw_df[col].min())
                max_value = float(raw_df[col].max())
            else:
                default_value = 0.0
                min_value = None
                max_value = None

            input_data[col] = widget_col.number_input(
                col,
                value=default_value,
                key=f"pred_input_{col}"
            )

    if st.button("Prediksi Suhu"):
        # Susun input sesuai urutan kolom saat training
        input_df = pd.DataFrame([input_data])[feature_columns]

        prediction = model.predict(input_df)[0]

        # Jika target tadinya kategorikal (di-LabelEncode), ubah
        # kembali angka hasil prediksi menjadi label aslinya
        if target in encoders:
            label = encoders[target].inverse_transform([prediction])[0]
        else:
            label = prediction

        st.success(f"Hasil Prediksi Kategori Suhu: **{label}**")