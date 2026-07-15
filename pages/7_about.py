"""
pages/7_about.py  –  Tentang Penelitian
"""

import streamlit as st
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from utils.predict import get_metrics

st.set_page_config(
    page_title="Tentang Penelitian – ToxiScan",
    page_icon="ℹ️", layout="wide"
)

st.markdown("""
<style>
#MainMenu{visibility:hidden;} footer{visibility:hidden;} header{visibility:hidden;}
.info-card {
    background:#1E293B; border:1px solid #334155;
    border-radius:12px; padding:20px; margin:8px 0;
}
.kv-row { display:flex; margin:8px 0; }
.kv-key { color:#94A3B8; min-width:220px; font-size:13px; }
.kv-val { color:#F1F5F9; font-size:13px; font-weight:500; }
.highlight { color:#E63946; font-weight:700; }
</style>
""", unsafe_allow_html=True)

metrics = get_metrics()

# ── Header ──────────────────────────────────────────────────────
st.markdown("""
<div style='padding:10px 0 24px;'>
    <h1 style='color:#F1F5F9; margin:0;'>ℹ️ Tentang Penelitian</h1>
    <p style='color:#94A3B8; margin:4px 0 0;'>
        Informasi lengkap mengenai penelitian skripsi ini
    </p>
</div>
""", unsafe_allow_html=True)

# ── Identitas Penelitian & Peneliti ──────────────────────────────
col_left, col_right = st.columns([1.6, 1])

with col_left:
    st.markdown("""
    <div class='info-card'>
        <h4 style='color:#F1F5F9; margin:0 0 16px;'>📄 Identitas Penelitian</h4>
        <div class='kv-row'>
            <span class='kv-key'>📌 Judul</span>
            <span class='kv-val'>Klasifikasi Komentar Toxic Berbahasa Indonesia pada Platform YouTube
            Menggunakan Algoritma Naive Bayes dan Pendekatan Natural Language Processing</span>
        </div>
        <div class='kv-row'>
            <span class='kv-key'>📚 Jenis Karya</span>
            <span class='kv-val'>Skripsi (S1)</span>
        </div>
        <div class='kv-row'>
            <span class='kv-key'>🎓 Program Studi</span>
            <span class='kv-val'>S1 Informatika</span>
        </div>
        <div class='kv-row'>
            <span class='kv-key'>🏛️ Fakultas</span>
            <span class='kv-val'>Fakultas Ilmu Komputer</span>
        </div>
        <div class='kv-row'>
            <span class='kv-key'>🏫 Universitas</span>
            <span class='kv-val highlight'>Universitas AMIKOM Yogyakarta</span>
        </div>
        <div class='kv-row'>
            <span class='kv-key'>📍 Kota</span>
            <span class='kv-val'>Yogyakarta</span>
        </div>
        <div class='kv-row'>
            <span class='kv-key'>📅 Tahun</span>
            <span class='kv-val'>2026</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

with col_right:
    st.markdown("""
    <div class='info-card' style='text-align:center; padding:30px 20px;'>
        <div style='font-size:64px; margin-bottom:12px;'>👤</div>
        <h2 style='color:#E63946; margin:0 0 4px;'>Rival Maliyanto</h2>
        <div style='color:#F59E0B; font-size:16px; font-weight:700;
                    margin-bottom:16px;'>NIM: 23.11.5559</div>
        <hr style='border-color:#334155; margin:12px 0;'>
        <div style='color:#94A3B8; font-size:13px; line-height:1.8;'>
            S1 Informatika<br>
            Fakultas Ilmu Komputer<br>
            Universitas AMIKOM Yogyakarta<br>
            <span style='color:#F1F5F9;'>2026</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

st.markdown("---")

# ── Tujuan Penelitian ────────────────────────────────────────────
st.markdown("#### 🎯 Tujuan Penelitian")
tujuan_list = [
    ("1", "Membangun model klasifikasi komentar toxic berbahasa Indonesia menggunakan "
          "algoritma Naive Bayes dengan pendekatan Natural Language Processing pada "
          "platform YouTube."),
    ("2", "Menganalisis pengaruh tahapan preprocessing teks terhadap performa model "
          "klasifikasi komentar toxic berbahasa Indonesia."),
    ("3", "Mengevaluasi performa model klasifikasi berdasarkan metrik akurasi, presisi, "
          "recall, dan F1-Score menggunakan confusion matrix."),
]
for num, teks in tujuan_list:
    st.markdown(f"""
    <div class='info-card' style='padding:14px 20px; border-left:3px solid #E63946;'>
        <span style='color:#E63946; font-weight:700; font-size:15px;'>{num}.</span>
        <span style='color:#CBD5E1; font-size:14px;'> {teks}</span>
    </div>
    """, unsafe_allow_html=True)

st.markdown("---")

# ── Metode & Dataset ─────────────────────────────────────────────
col_m, col_d = st.columns(2)

with col_m:
    st.markdown("""
    <div class='info-card'>
        <h4 style='color:#F1F5F9; margin:0 0 14px;'>⚙️ Metode Penelitian</h4>
        <div class='kv-row'>
            <span class='kv-key'>🤖 Algoritma</span>
            <span class='kv-val highlight'>Multinomial Naive Bayes</span>
        </div>
        <div class='kv-row'>
            <span class='kv-key'>🔢 Ekstraksi Fitur</span>
            <span class='kv-val highlight'>TF-IDF (15.000 fitur, bigram)</span>
        </div>
        <div class='kv-row'>
            <span class='kv-key'>🌐 Pendekatan</span>
            <span class='kv-val'>Natural Language Processing (NLP)</span>
        </div>
        <div class='kv-row'>
            <span class='kv-key'>✂️ Split Data</span>
            <span class='kv-val'>80% Training / 20% Testing</span>
        </div>
        <div class='kv-row'>
            <span class='kv-key'>🌿 Stemmer</span>
            <span class='kv-val'>PySastrawi (Enhanced Confix Stripping)</span>
        </div>
        <div class='kv-row'>
            <span class='kv-key'>📝 Stopwords</span>
            <span class='kv-val'>NLTK Bahasa Indonesia (+ custom)</span>
        </div>
        <hr style='border-color:#334155; margin:12px 0;'>
        <b style='color:#F1F5F9; font-size:13px;'>Pipeline Preprocessing (6 Tahap):</b>
        <ol style='color:#94A3B8; font-size:13px; margin:8px 0 0; line-height:1.9;'>
            <li>Cleansing – hapus URL, mention, hashtag, HTML, angka, simbol</li>
            <li>Case Folding – konversi ke huruf kecil</li>
            <li>Normalisasi – kata gaul/slang → bentuk baku</li>
            <li>Tokenizing – pecah teks menjadi token kata</li>
            <li>Stopword Removal – hapus kata tidak bermakna</li>
            <li>Stemming – kata berimbuhan → kata dasar</li>
        </ol>
    </div>
    """, unsafe_allow_html=True)

with col_d:
    st.markdown("""
    <div class='info-card'>
        <h4 style='color:#F1F5F9; margin:0 0 14px;'>📦 Dataset</h4>
        <div class='kv-row'>
            <span class='kv-key'>📂 Nama File</span>
            <span class='kv-val' style='font-size:12px;'>DSPreprocessing_Youtube_fix.csv</span>
        </div>
        <div class='kv-row'>
            <span class='kv-key'>📺 Sumber</span>
            <span class='kv-val'>Komentar YouTube Berbahasa Indonesia</span>
        </div>
        <div class='kv-row'>
            <span class='kv-key'>📊 Total Data</span>
            <span class='kv-val highlight'>65.343 komentar</span>
        </div>
        <div class='kv-row'>
            <span class='kv-key'>🟢 Non-Toxic (Label 0)</span>
            <span class='kv-val'>59.451 komentar (90,97%)</span>
        </div>
        <div class='kv-row'>
            <span class='kv-key'>🔴 Toxic (Label 1)</span>
            <span class='kv-val'>5.892 komentar (9,03%)</span>
        </div>
        <hr style='border-color:#334155; margin:12px 0;'>
        <b style='color:#F1F5F9; font-size:13px;'>Kolom Dataset:</b>
        <ul style='color:#94A3B8; font-size:13px; margin:8px 0 0; line-height:1.9;'>
            <li><b style='color:#F1F5F9;'>Text</b> – Teks komentar YouTube asli</li>
            <li><b style='color:#F1F5F9;'>Label</b> – 0=Non-Toxic, 1=Toxic</li>
            <li><b style='color:#F1F5F9;'>CaseFold</b> – Setelah case folding</li>
            <li><b style='color:#F1F5F9;'>RegRemoval</b> – Setelah regex removal</li>
            <li><b style='color:#F1F5F9;'>SymbolsRemoval</b> – Setelah hapus simbol</li>
        </ul>
        <hr style='border-color:#334155; margin:12px 0;'>
        <b style='color:#F1F5F9; font-size:13px;'>Kolom Input Model:</b>
        <p style='color:#94A3B8; font-size:13px; margin:6px 0 0;'>
            Kolom <span style='color:#E63946;'>SymbolsRemoval</span> digunakan sebagai
            input pipeline karena sudah melalui preprocessing awal (cleansing, case
            folding, symbols removal). Pipeline lanjutan (normalisasi, stopword removal,
            stemming) dijalankan saat training dan inference.
        </p>
    </div>
    """, unsafe_allow_html=True)

st.markdown("---")

# ── Hasil Evaluasi ───────────────────────────────────────────────
st.markdown("#### 🏆 Hasil Evaluasi Model")
e1, e2, e3, e4 = st.columns(4)
e1.metric("🎯 Accuracy",  f"{metrics['accuracy']  * 100:.2f}%")
e2.metric("🔬 Precision", f"{metrics['precision'] * 100:.2f}%")
e3.metric("📡 Recall",    f"{metrics['recall']    * 100:.2f}%")
e4.metric("⚖️ F1-Score",  f"{metrics['f1_score']  * 100:.2f}%")

st.markdown("""
<div class='info-card' style='margin-top:8px;'>
    <p style='color:#94A3B8; font-size:13px; margin:0;'>
        Model dievaluasi pada <b style='color:#F1F5F9;'>13.062 data testing (20%)</b>
        menggunakan confusion matrix dan metrik Accuracy, Precision, Recall, serta
        F1-Score. Nilai F1-Score diprioritaskan karena distribusi kelas tidak seimbang
        (imbalanced dataset: 91% Non-Toxic vs 9% Toxic).
    </p>
</div>
""", unsafe_allow_html=True)

st.markdown("---")

# ── Teknologi ────────────────────────────────────────────────────
st.markdown("#### 🛠️ Teknologi yang Digunakan")
tech_data = [
    ("🐍", "Python",       "Bahasa pemrograman utama",              "#3B82F6"),
    ("🌊", "Streamlit",    "Framework web aplikasi interaktif",     "#E63946"),
    ("🤖", "Scikit-learn", "Algoritma ML & metrik evaluasi",        "#8B5CF6"),
    ("🔢", "TF-IDF",       "Ekstraksi fitur teks (15K fitur)",      "#F59E0B"),
    ("🌿", "PySastrawi",   "Stemming bahasa Indonesia (ECS)",       "#22C55E"),
    ("📝", "NLTK",         "Stopwords & NLP toolkit",               "#06B6D4"),
    ("📊", "Plotly",       "Visualisasi interaktif",                "#EC4899"),
    ("☁️", "WordCloud",    "Visualisasi frekuensi kata",            "#A855F7"),
]
t_cols = st.columns(4)
for i, (icon, name, desc, color) in enumerate(tech_data):
    t_cols[i % 4].markdown(f"""
    <div class='info-card' style='text-align:center; padding:16px; height:110px;
                                   border-top:3px solid {color};'>
        <div style='font-size:26px;'>{icon}</div>
        <div style='color:{color}; font-weight:700; font-size:13px;'>{name}</div>
        <div style='color:#64748B; font-size:11px; margin-top:4px;'>{desc}</div>
    </div>
    """, unsafe_allow_html=True)

st.markdown("---")

# ── Referensi Penelitian (dari Daftar Pustaka BAB II) ────────────
st.markdown("#### 📚 Referensi Penelitian Terdahulu")
refs = [
    ("[1]", "Kurniawan et al.", "2023",
     "Perbandingan Algoritma Naive Bayes Dan SVM Dalam Sentimen Analisis Marketplace Pada Twitter",
     "Jurnal Teknik Informatika dan Sistem Informasi, vol. 10, no. 1"),
    ("[2]", "Azis & Hardjianto", "2024",
     "Penerapan Text Mining Dan Analisis Sentimen Pada Komentar YouTube 'Dirty Vote' Menggunakan Algoritma Klasifikasi",
     "Prosiding SENAFTI, vol. 3, no. 2"),
    ("[3]", "Styawati et al.", "2021",
     "Comparison of Support Vector Machine and Naive Bayes on Twitter Data Sentiment Analysis",
     "Jurnal Informatika: Jurnal Pengembangan IT, vol. 6, no. 1"),
    ("[4]", "Misrun et al.", "2023",
     "Analisis Sentimen Komentar Youtube Terhadap Anies Baswedan Menggunakan Metode Naive Bayes Classifier",
     "Journal of CoSciTech, vol. 4, no. 1"),
    ("[5]", "Darmawan & Amini", "2022",
     "Perbandingan Hasil Sentimen Analysis Menggunakan Algoritma Naive Bayes Dan K-Nearest Neighbor Pada Twitter",
     "Prosiding SENAFTI, vol. 1, no. 1"),
    ("[6]", "Hariyanti et al.", "2024",
     "Analisis Sentimen Terhadap Putusan Mahkamah Konstitusi Tentang Batasan Umur Capres Dan Cawapres Menggunakan Metode Naive Bayes",
     "Multidisciplinary Indonesian Center Journal, vol. 1, no. 1"),
]
for ref_num, authors, year, title, journal in refs:
    st.markdown(f"""
    <div class='info-card' style='padding:12px 16px;'>
        <span style='color:#E63946; font-weight:700;'>{ref_num}</span>
        <span style='color:#F1F5F9; font-size:13px;'> {authors} ({year}). <i>{title}</i>.</span>
        <br><span style='color:#64748B; font-size:12px;'>{journal}.</span>
    </div>
    """, unsafe_allow_html=True)

st.markdown("---")
st.markdown("""
<div style='text-align:center; color:#475569; padding:12px; font-size:12px;'>
    © 2026 Rival Maliyanto · 23.11.5559 · S1 Informatika ·
    Universitas AMIKOM Yogyakarta | 🛡️ ToxiScan
</div>
""", unsafe_allow_html=True)
