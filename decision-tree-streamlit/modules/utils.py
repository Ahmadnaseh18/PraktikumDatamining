import pandas as pd


def load_csv(file):
    """
    Utility untuk membaca file CSV menjadi DataFrame.

    Catatan: saat ini app.py membaca CSV langsung lewat
    pd.read_csv(uploaded_file, sep=None, engine="python") agar bisa
    mendeteksi delimiter otomatis (koma, titik koma, dsb).
    Jika ingin memakai fungsi ini di app.py, sesuaikan juga agar
    mendukung deteksi delimiter otomatis, contoh:

        return pd.read_csv(file, sep=None, engine="python")
    """
    return pd.read_csv(file, sep=None, engine="python")