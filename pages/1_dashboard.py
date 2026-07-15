"""
pages/1_dashboard.py  –  Dashboard utama
"""

import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import pickle, os

st.set_page_config(page_title="Dashboard – ToxiScan", page_icon="🏠", layout="wide")

# ── CSS ──────────────────────────────────────────────────────────
st.markdown("""
<style>
#MainMenu{visibility:hidden;} footer{visibility:hidden;} header{visibility:hidden;}
.card {
    background:#1E293B; border:1px solid #334155; border-radius:12px;
    padding:20px; margin:8px 0;
}
.metric-big {
    font-size:36px; font-weight:700; color:#E63946;
}
.metric-label {
    font-size:13px; color:#94A3B8; margin-top:4px;
}
</style>
""", unsafe_allow_html=True)

# ── Load metrics ─────────────────────────────────────────────────
@st.cache_data
def load_metrics():
    path = os.path.join(os.path.dirname(__file__), '..', 'models', 'metrics.pkl')
    with open(path, 'rb') as f:
        return pickle.load(f)

metrics = load_metrics()

# Sesi state
if 'history'      not in st.session_state: st.session_state['history']       = []
if 'sesi_toxic'   not in st.session_state: st.session_state['sesi_toxic']    = 0
if 'sesi_nontoxic'not in st.session_state: st.session_state['sesi_nontoxic'] = 0
if 'sesi_total'   not in st.session_state: st.session_state['sesi_total']    = 0

# ── Header ───────────────────────────────────────────────────────
st.markdown("""
<div style='padding:10px 0 24px;'>
    <h1 style='color:#F1F5F9; margin:0;'>🏠 Dashboard</h1>
    <p style='color:#94A3B8; margin:4px 0 0;'>
        Ringkasan sistem klasifikasi komentar toxic berbahasa Indonesia
    </p>
</div>
""", unsafe_allow_html=True)

# ── Row 1: Dataset Stats ──────────────────────────────────────────
st.markdown("#### 📦 Statistik Dataset")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Total Dataset",   f"{metrics['total_data']:,}")
c2.metric("Non-Toxic (Label 0)", f"{metrics['total_non_toxic']:,}")
c3.metric("Toxic (Label 1)",     f"{metrics['total_toxic']:,}")
c4.metric("Fitur TF-IDF",    f"{metrics['tfidf_features']:,}")

st.markdown("---")

# ── Row 2: Model Performance ──────────────────────────────────────
st.markdown("#### 🤖 Performa Model – Multinomial Naive Bayes")
m1, m2, m3, m4 = st.columns(4)
m1.metric("🎯 Accuracy",  f"{metrics['accuracy']*100:.2f}%")
m2.metric("🔬 Precision", f"{metrics['precision']*100:.2f}%")
m3.metric("📡 Recall",    f"{metrics['recall']*100:.2f}%")
m4.metric("⚖️ F1-Score",  f"{metrics['f1_score']*100:.2f}%")

st.markdown("---")

# ── Row 3: Charts ─────────────────────────────────────────────────
left, right = st.columns([1, 1])

with left:
    st.markdown("#### 🍩 Distribusi Dataset")
    fig_pie = go.Figure(go.Pie(
        labels=['Non-Toxic', 'Toxic'],
        values=[metrics['total_non_toxic'], metrics['total_toxic']],
        hole=0.55,
        marker=dict(colors=['#22C55E', '#E63946']),
        textinfo='label+percent',
        hovertemplate='%{label}: %{value:,}<extra></extra>',
    ))
    fig_pie.update_layout(
        paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
        font=dict(color='#F1F5F9'), height=320,
        showlegend=True,
        annotations=[dict(text=f"{metrics['total_data']:,}<br>Total", x=0.5, y=0.5,
                          font=dict(size=14, color='#F1F5F9'), showarrow=False)],
        margin=dict(t=20, b=20, l=10, r=10),
    )
    st.plotly_chart(fig_pie, use_container_width=True)

with right:
    st.markdown("#### 📊 Metrik Evaluasi Model")
    metrik_names  = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
    metrik_values = [
        metrics['accuracy'] * 100,
        metrics['precision'] * 100,
        metrics['recall'] * 100,
        metrics['f1_score'] * 100,
    ]
    fig_bar = go.Figure(go.Bar(
        x=metrik_names, y=metrik_values,
        marker=dict(
            color=['#3B82F6', '#8B5CF6', '#F59E0B', '#E63946'],
            line=dict(width=0),
        ),
        text=[f"{v:.2f}%" for v in metrik_values],
        textposition='outside',
        hovertemplate='%{x}: %{y:.2f}%<extra></extra>',
    ))
    fig_bar.update_layout(
        paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
        font=dict(color='#F1F5F9'), height=320,
        yaxis=dict(range=[0, 105], gridcolor='#334155', ticksuffix='%'),
        xaxis=dict(gridcolor='#334155'),
        margin=dict(t=30, b=10, l=10, r=10),
    )
    st.plotly_chart(fig_bar, use_container_width=True)

st.markdown("---")

# ── Row 4: Pipeline NLP ───────────────────────────────────────────
st.markdown("#### 🔄 Alur Pipeline NLP (BAB III Metode Penelitian)")
steps = [
    ("1", "Akuisisi Data",   "65.343 komentar YouTube berbahasa Indonesia",       "🗄️"),
    ("2", "Cleansing",       "Hapus URL, mention, hashtag, HTML, angka, simbol",  "🧹"),
    ("3", "Case Folding",    "Ubah seluruh huruf ke huruf kecil (lowercase)",     "🔡"),
    ("4", "Normalisasi",     "Ubah kata gaul/slang ke bentuk baku bahasa Indonesia","✏️"),
    ("5", "Stopword Removal","Hapus kata tidak bermakna (dan, di, ke, yang, ...)",  "✂️"),
    ("6", "Stemming",        "Ubah kata berimbuhan ke kata dasar (Sastrawi ECS)", "🌱"),
    ("7", "TF-IDF",          "Ekstraksi fitur 15.000 fitur, bigram, sublinear",   "🔢"),
    ("8", "Naive Bayes",     "Klasifikasi Toxic / Non-Toxic (probabilistik)",     "🤖"),
]
cols_pipe = st.columns(len(steps))
colors    = ['#3B82F6','#6366F1','#8B5CF6','#A855F7','#EC4899','#F43F5E','#F59E0B','#E63946']
for col, step, color in zip(cols_pipe, steps, colors):
    num, title, desc, icon = step
    col.markdown(f"""
    <div style='background:#1E293B; border:1px solid {color};
                border-radius:10px; padding:12px 8px; text-align:center; height:140px;'>
        <div style='font-size:22px;'>{icon}</div>
        <div style='color:{color}; font-weight:700; font-size:11px;'>TAHAP {num}</div>
        <div style='color:#F1F5F9; font-size:12px; font-weight:600; margin:4px 0;'>{title}</div>
        <div style='color:#94A3B8; font-size:10px; line-height:1.3;'>{desc}</div>
    </div>
    """, unsafe_allow_html=True)

st.markdown("---")

# ── Row 5: Monitoring Sesi ────────────────────────────────────────
st.markdown("#### 📡 Dashboard Monitoring Sesi")
s1, s2, s3, s4 = st.columns(4)
total  = st.session_state['sesi_total']
toxic  = st.session_state['sesi_toxic']
nontox = st.session_state['sesi_nontoxic']
pct    = (toxic / max(total, 1)) * 100

s1.metric("🔢 Total Dianalisis", total)
s2.metric("🔴 Toxic Terdeteksi", toxic)
s3.metric("🟢 Non-Toxic",        nontox)
s4.metric("📊 Rasio Toxic",      f"{pct:.1f}%")

if total > 0:
    fig_sesi = go.Figure(go.Pie(
        labels=['Non-Toxic', 'Toxic'],
        values=[nontox, toxic],
        hole=0.5,
        marker=dict(colors=['#22C55E', '#E63946']),
        textinfo='label+value+percent',
    ))
    fig_sesi.update_layout(
        paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
        font=dict(color='#F1F5F9'), height=260,
        title=dict(text='Distribusi Hasil Analisis Sesi Ini',
                   font=dict(color='#94A3B8', size=13)),
        margin=dict(t=40, b=10),
    )
    st.plotly_chart(fig_sesi, use_container_width=True)
else:
    st.info("Belum ada komentar yang dianalisis pada sesi ini. "
            "Pergi ke **🔍 Deteksi Komentar** untuk memulai.")

st.markdown("---")

# ── Tentang Penelitian singkat ────────────────────────────────────
st.markdown("#### ℹ️ Tentang Penelitian")
st.markdown("""
<div style='background:#1E293B; border:1px solid #334155; border-radius:12px; padding:20px;'>
<table style='width:100%; color:#F1F5F9; border-collapse:collapse;'>
<tr><td style='color:#94A3B8; padding:6px 16px 6px 0; width:200px;'>📌 Judul</td>
    <td>Klasifikasi Komentar Toxic Berbahasa Indonesia pada Platform YouTube
        Menggunakan Algoritma Naive Bayes dan Pendekatan Natural Language Processing</td></tr>
<tr><td style='color:#94A3B8; padding:6px 16px;'>👤 Peneliti</td>
    <td>Rival Maliyanto – 23.11.5559</td></tr>
<tr><td style='color:#94A3B8; padding:6px 16px;'>🏛️ Institusi</td>
    <td>S1 Informatika, Fakultas Ilmu Komputer, Universitas AMIKOM Yogyakarta</td></tr>
<tr><td style='color:#94A3B8; padding:6px 16px;'>🗓️ Tahun</td>
    <td>2026</td></tr>
<tr><td style='color:#94A3B8; padding:6px 16px;'>🤖 Algoritma</td>
    <td>Multinomial Naive Bayes + TF-IDF (max_features=15.000, bigram)</td></tr>
<tr><td style='color:#94A3B8; padding:6px 16px;'>📦 Dataset</td>
    <td>65.343 komentar YouTube berbahasa Indonesia (59.451 Non-Toxic + 5.892 Toxic)</td></tr>
<tr><td style='color:#94A3B8; padding:6px 16px;'>🔄 Preprocessing</td>
    <td>Cleansing → Case Folding → Normalisasi → Tokenizing → Stopword Removal → Stemming</td></tr>
<tr><td style='color:#94A3B8; padding:6px 16px;'>🎯 Split Data</td>
    <td>80% Training (52.246) : 20% Testing (13.062)</td></tr>
</table>
</div>
""", unsafe_allow_html=True)
