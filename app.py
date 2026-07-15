"""
app.py  –  Entry point aplikasi Streamlit
Klasifikasi Komentar Toxic Berbahasa Indonesia pada YouTube
Algoritma  : Multinomial Naive Bayes + TF-IDF + NLP

Peneliti   : Rival Maliyanto – 23.11.5559
Institusi  : S1 Informatika, Universitas AMIKOM Yogyakarta
Tahun      : 2026
"""

import streamlit as st

# ── Konfigurasi halaman ───────────────────────────────────────────
st.set_page_config(
    page_title="ToxiScan | Klasifikasi Komentar Toxic YouTube",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Inisialisasi session state global ────────────────────────────
defaults = {
    'history'      : [],
    'sesi_toxic'   : 0,
    'sesi_nontoxic': 0,
    'sesi_total'   : 0,
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v

# ── CSS Global ────────────────────────────────────────────────────
st.markdown("""
<style>
/* Sembunyikan elemen bawaan Streamlit */
#MainMenu  { visibility: hidden; }
footer     { visibility: hidden; }
header     { visibility: hidden; }

/* Sidebar */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0F172A 0%, #1E293B 100%);
    border-right: 1px solid #334155;
}

/* Metric card */
div[data-testid="metric-container"] {
    background: #1E293B;
    border: 1px solid #334155;
    border-radius: 12px;
    padding: 16px;
}

/* Scrollbar tipis */
::-webkit-scrollbar { width: 5px; height: 5px; }
::-webkit-scrollbar-track  { background: #1E293B; }
::-webkit-scrollbar-thumb  { background: #475569; border-radius: 3px; }
</style>
""", unsafe_allow_html=True)

# ── Sidebar – Monitoring sesi ─────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style='text-align:center; padding:16px 0 20px;'>
        <div style='font-size:52px;'>🛡️</div>
        <h2 style='color:#E63946; margin:4px 0 0; font-size:22px; font-weight:800;'>
            ToxiScan
        </h2>
        <p style='color:#64748B; font-size:11px; margin:2px 0 0; letter-spacing:0.5px;'>
            Deteksi Komentar Toxic YouTube
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")

    st.markdown("""
    <p style='color:#475569; font-size:10px; text-transform:uppercase;
              letter-spacing:1.5px; margin-bottom:6px;'>MENU NAVIGASI</p>
    """, unsafe_allow_html=True)

    menus = [
        ("🏠", "Dashboard",           "Ringkasan sistem & statistik"),
        ("🔍", "Deteksi Komentar",    "Klasifikasikan komentar baru"),
        ("🧩", "Analisis Kata Toxic", "Lihat kontribusi tiap kata"),
        ("📊", "Analisis Dataset",    "Eksplorasi 65.343 komentar"),
        ("📈", "Evaluasi Model",      "Accuracy, F1, Confusion Matrix"),
        ("☁️", "Word Cloud",          "Visualisasi kata dominan"),
        ("ℹ️", "Tentang Penelitian",  "Info peneliti & metode"),
    ]
    for icon, name, desc in menus:
        st.markdown(f"""
        <div style='padding:6px 8px; border-radius:6px; margin:2px 0;'>
            <span style='color:#F1F5F9; font-size:13px;'>{icon} <b>{name}</b></span>
            <br><span style='color:#475569; font-size:11px;'>{desc}</span>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")

    # Dashboard Monitoring Sesi
    st.markdown("""
    <p style='color:#475569; font-size:10px; text-transform:uppercase;
              letter-spacing:1.5px; margin-bottom:8px;'>📡 MONITORING SESI</p>
    """, unsafe_allow_html=True)

    total  = st.session_state['sesi_total']
    toxic  = st.session_state['sesi_toxic']
    nontox = st.session_state['sesi_nontoxic']
    pct    = (toxic / max(total, 1)) * 100

    mc1, mc2 = st.columns(2)
    mc1.metric("Total",    total)
    mc2.metric("🔴 Toxic", toxic)
    mc3, mc4 = st.columns(2)
    mc3.metric("🟢 Non-Toxic", nontox)
    mc4.metric("Toxic %",  f"{pct:.0f}%")

    st.markdown("---")
    st.markdown("""
    <div style='color:#475569; font-size:11px; text-align:center;
                line-height:1.7;'>
        <b style='color:#94A3B8;'>Rival Maliyanto</b><br>
        NIM 23.11.5559<br>
        S1 Informatika<br>
        AMIKOM Yogyakarta · 2026
    </div>
    """, unsafe_allow_html=True)

# ── Landing page ──────────────────────────────────────────────────
st.markdown("""
<div style='text-align:center; padding:50px 20px 30px;'>
    <div style='font-size:80px; margin-bottom:8px;'>🛡️</div>
    <h1 style='color:#E63946; margin:0 0 8px; font-size:40px; font-weight:800;'>
        ToxiScan
    </h1>
    <p style='color:#94A3B8; font-size:17px; max-width:620px; margin:0 auto 6px;'>
        Sistem Klasifikasi Komentar Toxic Berbahasa Indonesia<br>
        pada Platform YouTube
    </p>
    <p style='color:#64748B; font-size:14px;'>
        Menggunakan &nbsp;
        <span style='background:#1E293B; border:1px solid #3B82F6; color:#3B82F6;
                     padding:2px 10px; border-radius:20px; font-size:13px;'>
            Multinomial Naive Bayes
        </span>&nbsp;
        <span style='background:#1E293B; border:1px solid #8B5CF6; color:#8B5CF6;
                     padding:2px 10px; border-radius:20px; font-size:13px;'>
            TF-IDF
        </span>&nbsp;
        <span style='background:#1E293B; border:1px solid #22C55E; color:#22C55E;
                     padding:2px 10px; border-radius:20px; font-size:13px;'>
            NLP Pipeline
        </span>
    </p>
</div>
""", unsafe_allow_html=True)

# Quick stats
q1, q2, q3, q4 = st.columns(4)
q1.metric("🎯 Akurasi Model",   "92.17%")
q2.metric("📦 Total Dataset",   "65.343")
q3.metric("🔴 Komentar Toxic",  "5.892")
q4.metric("🔄 Tahap Pipeline",  "6 Tahap NLP")

st.markdown("""
<div style='text-align:center; margin-top:24px; color:#475569; font-size:13px;'>
    ← Pilih menu di <b style='color:#94A3B8;'>sidebar kiri</b> untuk memulai
</div>
""", unsafe_allow_html=True)
