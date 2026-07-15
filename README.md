# 🛡️ ToxiScan – Klasifikasi Komentar Toxic YouTube

> **Skripsi S1 Informatika | Universitas AMIKOM Yogyakarta | 2026**

Aplikasi web berbasis **Streamlit** untuk mendeteksi dan mengklasifikasikan komentar toxic berbahasa Indonesia pada platform YouTube menggunakan **Multinomial Naive Bayes**, **TF-IDF**, dan **pipeline NLP**.

---

## 📌 Identitas Penelitian

| Atribut | Detail |
|---|---|
| **Judul** | Klasifikasi Komentar Toxic Berbahasa Indonesia pada Platform YouTube Menggunakan Algoritma Naive Bayes dan Pendekatan Natural Language Processing |
| **Peneliti** | Rival Maliyanto |
| **NIM** | 23.11.5559 |
| **Program Studi** | S1 Informatika |
| **Fakultas** | Fakultas Ilmu Komputer |
| **Universitas** | Universitas AMIKOM Yogyakarta |
| **Tahun** | 2026 |

---

## 🎯 Fitur Aplikasi

| Menu | Fitur |
|---|---|
| 🏠 **Dashboard** | Statistik dataset, performa model, pipeline NLP, monitoring sesi |
| 🔍 **Deteksi Komentar** | Input komentar → prediksi Toxic/Non-Toxic + Confidence Score + Progress Bar |
| 🧩 **Analisis Kata Toxic** | Visualisasi kontribusi tiap kata, bobot TF-IDF, preprocessing step-by-step |
| 📊 **Analisis Dataset** | Pie chart, bar chart, distribusi panjang teks, preview dataset |
| 📈 **Evaluasi Model** | Accuracy, Precision, Recall, F1-Score, Confusion Matrix heatmap |
| ☁️ **Word Cloud** | Word Cloud komentar Toxic & Non-Toxic dari dataset nyata |
| ℹ️ **Tentang Penelitian** | Info peneliti, metode, dataset, referensi, teknologi |

**Fitur Tambahan:**
- 📡 **Dashboard Monitoring Sesi** – tracking jumlah analisis, toxic, non-toxic selama sesi
- 🗂️ **Riwayat Analisis** – simpan hasil analisis selama sesi berjalan
- ⬇️ **Download CSV** – ekspor riwayat analisis ke file CSV

---

## 📊 Dataset

| Atribut | Detail |
|---|---|
| File | `DSPreprocessing_Youtube_fix.csv` |
| Total | 65.343 komentar YouTube berbahasa Indonesia |
| Non-Toxic (Label 0) | 59.451 komentar (90,97%) |
| Toxic (Label 1) | 5.892 komentar (9,03%) |
| Kolom Input Model | `SymbolsRemoval` |

---

## 🤖 Metode & Algoritma

```
Dataset (SymbolsRemoval)
    ↓
Pipeline NLP Lanjutan:
    ├─ Normalisasi (slang → baku)
    ├─ Stopword Removal (NLTK Indonesia)
    └─ Stemming (PySastrawi ECS)
    ↓
TF-IDF Vectorizer
    (max_features=15.000, ngram_range=(1,2), sublinear_tf=True)
    ↓
Multinomial Naive Bayes (alpha=0.1)
    ↓
Prediksi: Toxic (1) / Non-Toxic (0)
```

**Hasil Evaluasi:**
| Metrik | Nilai |
|---|---|
| Accuracy | 92.17% |
| Precision | 90.84% |
| Recall | 92.17% |
| F1-Score | 91.06% |

---

## 📁 Struktur Project

```
toxic-detector/
├── app.py                            # Entry point Streamlit
├── pages/
│   ├── 1_dashboard.py                # Dashboard utama
│   ├── 2_detection.py                # Deteksi Komentar
│   ├── 3_toxic_analysis.py           # Analisis Kata Toxic
│   ├── 4_dataset_analysis.py         # Analisis Dataset
│   ├── 5_evaluation.py               # Evaluasi Model
│   ├── 6_wordcloud.py                # Word Cloud
│   └── 7_about.py                    # Tentang Penelitian
├── utils/
│   ├── __init__.py
│   ├── preprocessing.py              # Pipeline NLP
│   └── predict.py                    # Fungsi prediksi & analisis kata
├── models/
│   ├── train_model.py                # Script training (jalankan sekali)
│   ├── model.pkl                     # Model Multinomial Naive Bayes
│   ├── tfidf.pkl                     # TF-IDF Vectorizer
│   ├── metrics.pkl                   # Metrik evaluasi
│   ├── norm_dict.pkl                 # Kamus normalisasi
│   └── stopwords.pkl                 # Daftar stopwords Indonesia
├── dataset/
│   └── DSPreprocessing_Youtube_fix.csv
├── assets/
├── requirements.txt
├── README.md
└── .streamlit/
    └── config.toml                   # Tema dark mode
```

---

## 🚀 Panduan Menjalankan Lokal

### 1. Clone / Download Project

```bash
git clone https://github.com/USERNAME/toxiscan.git
cd toxiscan
```

### 2. Buat Virtual Environment (Rekomendasi)

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Download NLTK Data

```python
python -c "import nltk; nltk.download('stopwords')"
```

### 5. Siapkan Dataset

Letakkan file dataset di:
```
dataset/DSPreprocessing_Youtube_fix.csv
```

### 6. Jalankan Training Model *(jika model.pkl belum ada)*

```bash
python models/train_model.py
```

Proses ini membutuhkan waktu **5-10 menit** untuk memproses 65.343 data.
Setelah selesai, file berikut akan terbentuk di folder `models/`:
- `model.pkl`
- `tfidf.pkl`
- `metrics.pkl`
- `norm_dict.pkl`
- `stopwords.pkl`

### 7. Jalankan Aplikasi

```bash
streamlit run app.py
```

Aplikasi akan terbuka di browser: **http://localhost:8501**

---

## ☁️ Panduan Deployment ke Streamlit Community Cloud

### Persiapan Repository GitHub

1. **Buat repository baru di GitHub** (contoh: `toxiscan`)

2. **Push seluruh project** ke repository:
   ```bash
   git init
   git add .
   git commit -m "Initial commit - ToxiScan toxic comment classifier"
   git branch -M main
   git remote add origin https://github.com/USERNAME/toxiscan.git
   git push -u origin main
   ```

3. **Pastikan file berikut ada di repository:**
   - `app.py`
   - `requirements.txt`
   - `pages/` (semua halaman)
   - `utils/` (preprocessing.py, predict.py)
   - `models/*.pkl` (semua file model)
   - `dataset/DSPreprocessing_Youtube_fix.csv`
   - `.streamlit/config.toml`

> ⚠️ **Catatan ukuran file:** GitHub memiliki limit 100MB per file.
> Jika file `model.pkl` atau dataset melebihi batas, gunakan Git LFS:
> ```bash
> git lfs install
> git lfs track "*.pkl"
> git lfs track "*.csv"
> git add .gitattributes
> ```

### Deploy ke Streamlit Community Cloud

1. Buka [share.streamlit.io](https://share.streamlit.io)

2. Login dengan akun GitHub

3. Klik **"New app"**

4. Isi konfigurasi:
   - **Repository:** `USERNAME/toxiscan`
   - **Branch:** `main`
   - **Main file path:** `app.py`

5. Klik **"Deploy!"**

6. Tunggu proses build selesai (biasanya 3-5 menit)

7. Aplikasi Anda akan live di:
   `https://USERNAME-toxiscan-app-XXXXX.streamlit.app`

### Konfigurasi NLTK untuk Cloud

Buat file `setup.py` atau pastikan NLTK download dijalankan otomatis.
File `utils/preprocessing.py` sudah mengandung:
```python
nltk.download('stopwords', quiet=True)
```
Ini akan berjalan otomatis saat pertama kali deploy.

---

## 🛠️ Teknologi

| Komponen | Library/Tool | Versi |
|---|---|---|
| Web Framework | Streamlit | ≥ 1.35.0 |
| Machine Learning | Scikit-learn | ≥ 1.4.0 |
| NLP – Stemming | PySastrawi | ≥ 1.2.0 |
| NLP – Stopwords | NLTK | ≥ 3.8.1 |
| Data Processing | Pandas, NumPy | ≥ 2.2.0 |
| Visualisasi | Plotly, Matplotlib | ≥ 5.20.0 |
| Word Cloud | WordCloud | ≥ 1.9.3 |
| Serialisasi | Pickle (stdlib) | – |

---

## 📜 Lisensi

Proyek ini dibuat untuk keperluan **penelitian skripsi akademik**.
© 2026 Rival Maliyanto – S1 Informatika, Universitas AMIKOM Yogyakarta.
