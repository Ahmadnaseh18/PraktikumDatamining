import pandas as pd
from sklearn.preprocessing import LabelEncoder, MinMaxScaler


def kategori_suhu(x):
    if x < 20:
        return "Dingin"
    elif x <= 30:
        return "Normal"
    else:
        return "Panas"


def preprocess_data(df, normalize=False):
    """
    Membersihkan dan meng-encode dataset.

    Return:
        df       : DataFrame yang sudah bersih & ter-encode
        encoders : dict {nama_kolom: LabelEncoder} untuk setiap kolom
                   kategorikal yang di-encode (termasuk kolom "target"
                   jika ada). Encoder ini WAJIB disimpan agar nanti
                   bisa dipakai untuk:
                   1. Meng-encode input baru dari user dengan cara
                      yang sama persis seperti data training
                   2. Mengubah kembali hasil prediksi (angka) menjadi
                      label aslinya (misal 0 -> "Dingin")
    """
    # Salin dataframe agar tidak mengubah data asli
    df = df.copy()

    # Bersihkan nama kolom
    df.columns = df.columns.str.strip()
    df.columns = df.columns.str.replace("\ufeff", "", regex=False)

    # Hapus missing value
    df = df.dropna()

    # Jika ada kolom suhu, buat target klasifikasi
    if "air_temp_9am" in df.columns:
        df["target"] = df["air_temp_9am"].apply(kategori_suhu)

        # Hapus kolom asal supaya tidak terjadi data leakage
        df = df.drop(columns=["air_temp_9am"])

    # Encoding kolom kategorikal, sekaligus simpan encoder-nya
    encoders = {}

    for col in df.select_dtypes(include="object").columns:
        encoder = LabelEncoder()
        df[col] = encoder.fit_transform(df[col])
        encoders[col] = encoder

    # Normalisasi (opsional)
    if normalize:
        scaler = MinMaxScaler()

        numeric = df.select_dtypes(include="number").columns

        df[numeric] = scaler.fit_transform(df[numeric])

    return df, encoders