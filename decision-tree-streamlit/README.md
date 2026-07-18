# Prediksi Suhu menggunakan Decision Tree Classification

Aplikasi web berbasis Streamlit untuk memprediksi kategori suhu udara
(Dingin / Normal / Panas) menggunakan algoritma Decision Tree.

## Fitur

- Upload dataset CSV (mendukung delimiter otomatis)
- Eksplorasi data: tabel dataset, statistik deskriptif, histogram, dan
  heatmap korelasi
- Preprocessing otomatis: pembersihan nama kolom, penanganan missing
  value, pembuatan kolom target dari `air_temp_9am`, dan encoding
  kolom kategorikal
- Training model Decision Tree dengan evaluasi: accuracy, confusion
  matrix, dan classification report

## Struktur Proyek

```
.
├── app.py                  # Entry point aplikasi Streamlit
├── requirements.txt        # Daftar dependency
└── modules/
    ├── __init__.py
    ├── preprocessing.py    # Fungsi pembersihan & encoding data
    ├── model.py             # Fungsi training & evaluasi model
    ├── visualization.py    # Fungsi visualisasi (histogram, heatmap, dll)
    └── utils.py             # Fungsi bantuan (load CSV)
```

## Cara Menjalankan

1. Buat dan aktifkan virtual environment (opsional tapi disarankan):
   ```bash
   python -m venv .venv
   .venv\Scripts\activate      # Windows
   source .venv/bin/activate   # macOS/Linux
   ```

2. Install dependency:
   ```bash
   pip install -r requirements.txt
   ```

3. Jalankan aplikasi:
   ```bash
   streamlit run app.py
   ```

4. Upload dataset CSV yang memiliki kolom `air_temp_9am` untuk hasil
   terbaik, lalu pilih kolom target dan klik **Train Decision Tree**.

## Catatan Penting

Kolom `target` dibuat otomatis dari `air_temp_9am`, dan kolom asal
tersebut **dihapus** setelah itu untuk mencegah data leakage saat
training model.