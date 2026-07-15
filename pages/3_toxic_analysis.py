"""
pages/3_toxic_analysis.py  –  Analisis Kata Toxic
"""

import streamlit as st
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from utils.predict import predict, analyze_toxic_words
import plotly.graph_objects as go

st.set_page_config(page_title="Analisis Kata Toxic – ToxiScan",
                   page_icon="🧩", layout="wide")

st.markdown("""
<style>
#MainMenu{visibility:hidden;} footer{visibility:hidden;} header{visibility:hidden;}
.word-chip-toxic {
    display:inline-block; background:rgba(230,57,70,0.15); border:1px solid #E63946;
    border-radius:20px; padding:4px 14px; margin:4px; color:#E63946;
    font-size:14px; font-weight:600;
}
.word-chip-neutral {
    display:inline-block; background:rgba(59,130,246,0.15); border:1px solid #3B82F6;
    border-radius:20px; padding:4px 14px; margin:4px; color:#3B82F6;
    font-size:14px;
}
.step-card {
    background:#1E293B; border-left:3px solid #3B82F6; border-radius:8px;
    padding:10px 14px; margin:6px 0; font-size:13px; color:#CBD5E1;
}
</style>
""", unsafe_allow_html=True)

# ── Header ──────────────────────────────────────────────────────
st.markdown("""
<div style='padding:10px 0 24px;'>
    <h1 style='color:#F1F5F9; margin:0;'>🧩 Analisis Kata Toxic</h1>
    <p style='color:#94A3B8; margin:4px 0 0;'>
        Identifikasi kata-kata yang berkontribusi terhadap klasifikasi komentar
    </p>
</div>
""", unsafe_allow_html=True)

# ── Input ────────────────────────────────────────────────────────
comment = st.text_area(
    "Masukkan komentar untuk dianalisis kata per kata:",
    placeholder="Contoh: dasar goblok, mending diam aja lu...",
    height=100,
    key="ta_comment",
)

ex_cols = st.columns(4)
examples = [
    ("🔴 Contoh 1", "dasar goblok banget sih, omongannya ga pernah bener tolol!"),
    ("🔴 Contoh 2", "anjing lo brengsek, ngapain hidup kalo cuma bisa maki orang"),
    ("🟢 Contoh 3", "video ini sangat informatif dan bermanfaat, makasih ya kak"),
    ("🟡 Contoh 4", "bodoh banget sih presenter ini, ngga bisa jelasin dengan baik"),
]
for col, (lbl, ex) in zip(ex_cols, examples):
    if col.button(lbl, use_container_width=True):
        st.session_state['ta_comment'] = ex
        st.rerun()

btn = st.button("🧩 ANALISIS KATA", type="primary", use_container_width=True)

if btn:
    if not comment.strip():
        st.warning("⚠️ Masukkan komentar terlebih dahulu.")
    else:
        with st.spinner("🔄 Menganalisis kata..."):
            pred   = predict(comment)
            analysis = analyze_toxic_words(comment)

        st.markdown("---")

        # ── Hasil prediksi ringkas ──────────────────────────────
        is_toxic = pred['label'] == 1
        badge_color = '#E63946' if is_toxic else '#22C55E'
        badge_icon  = '☠️ TOXIC' if is_toxic else '✅ NON-TOXIC'
        st.markdown(f"""
        <div style='background:#1E293B; border:2px solid {badge_color};
                    border-radius:10px; padding:14px 20px; margin-bottom:16px;
                    display:flex; align-items:center; gap:20px;'>
            <span style='font-size:28px;'>{'☠️' if is_toxic else '✅'}</span>
            <div>
                <span style='color:{badge_color}; font-size:20px; font-weight:700;'>{badge_icon}</span><br>
                <span style='color:#94A3B8; font-size:13px;'>
                    Confidence: <b style='color:#F1F5F9;'>{pred['confidence']*100:.1f}%</b> |
                    P(Toxic): <b style='color:#E63946;'>{pred['proba_toxic']*100:.1f}%</b> |
                    P(Non-Toxic): <b style='color:#22C55E;'>{pred['proba_nontoxic']*100:.1f}%</b>
                </span>
            </div>
        </div>
        """, unsafe_allow_html=True)

        left_col, right_col = st.columns([1, 1])

        with left_col:
            # ── Kata Toxic Terdeteksi ───────────────────────────
            st.markdown("#### 🚨 Kata Toxic Terdeteksi")
            toxic_words = analysis['toxic_words']
            if not toxic_words:
                st.success("✅ Tidak ditemukan kata yang terindikasi toxic dalam komentar ini.")
            else:
                chips = "".join(
                    f"<span class='word-chip-toxic'>✓ {w['word']}</span>"
                    for w in toxic_words
                )
                st.markdown(chips, unsafe_allow_html=True)

                st.markdown("**Detail Kata Toxic:**")
                for w in toxic_words:
                    inf_color = {
                        'Tinggi': '#E63946', 'Sedang': '#F59E0B', 'Rendah': '#3B82F6'
                    }.get(w['influence'], '#64748B')
                    cat_icon  = {
                        'Penghinaan': '🗣️', 'Kata Kasar': '🤬',
                        'Ancaman': '⚠️', 'Ujaran Kebencian': '💢',
                        'Konten Negatif': '🔴',
                    }.get(w['category'], '🔴')
                    st.markdown(f"""
                    <div style='background:#1E293B; border:1px solid #334155;
                                border-radius:8px; padding:10px 14px; margin:6px 0;
                                display:flex; justify-content:space-between; align-items:center;'>
                        <div>
                            <span style='color:#E63946; font-weight:700; font-size:15px;'>
                                {w['word']}
                            </span><br>
                            <span style='color:#64748B; font-size:12px;'>
                                {cat_icon} {w['category']}
                            </span>
                        </div>
                        <div style='text-align:right;'>
                            <span style='color:{inf_color}; font-weight:600; font-size:13px;'>
                                {w['influence']}
                            </span><br>
                            <span style='color:#64748B; font-size:11px;'>
                                TF-IDF: {w['weight']:.4f}
                            </span>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)

        with right_col:
            # ── Top Kata Berbobot (TF-IDF) ─────────────────────
            st.markdown("#### 📊 Bobot TF-IDF Token (Top 15)")
            all_tokens = analysis['all_tokens'][:15]
            if all_tokens:
                words   = [t['word']   for t in all_tokens]
                weights = [t['weight'] for t in all_tokens]
                colors_bar = []
                for w in words:
                    if any(w == tw['word'] for tw in toxic_words):
                        colors_bar.append('#E63946')
                    else:
                        colors_bar.append('#3B82F6')
                fig = go.Figure(go.Bar(
                    y=words[::-1], x=weights[::-1], orientation='h',
                    marker=dict(color=colors_bar[::-1]),
                    text=[f"{wt:.4f}" for wt in weights[::-1]],
                    textposition='outside',
                    hovertemplate='%{y}: %{x:.4f}<extra></extra>',
                ))
                fig.update_layout(
                    paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                    font=dict(color='#F1F5F9'), height=380,
                    xaxis=dict(gridcolor='#334155'),
                    yaxis=dict(gridcolor='#334155'),
                    margin=dict(t=10, b=10, l=10, r=40),
                )
                st.plotly_chart(fig, use_container_width=True)
                st.caption("🔴 Merah = Terindikasi Toxic | 🔵 Biru = Netral")
            else:
                st.info("Tidak ada token yang ditemukan dalam vokabulari model.")

        # ── Tahapan Preprocessing ───────────────────────────────
        st.markdown("---")
        st.markdown("#### 🔄 Tahapan Preprocessing (Step by Step)")
        steps = analysis['steps']
        pipeline_labels = [
            ("Teks Asli",                'original',         '#6366F1'),
            ("1. Cleansing",             'cleansing',        '#8B5CF6'),
            ("2. Case Folding",          'case_folding',     '#A855F7'),
            ("3. Normalisasi",           'normalisasi',      '#EC4899'),
            ("4. Tokenizing",            'tokenizing',       '#F59E0B'),
            ("5. Stopword Removal",      'stopword_removal', '#F97316'),
            ("6. Stemming (Final)",      'stemming',         '#E63946'),
        ]
        for label, key, color in pipeline_labels:
            val = steps.get(key, '')
            if isinstance(val, list):
                display = ' | '.join(val) if val else '(kosong)'
            else:
                display = val if val else '(kosong)'
            st.markdown(f"""
            <div class='step-card' style='border-left-color:{color};'>
                <span style='color:{color}; font-size:11px; font-weight:700;
                             text-transform:uppercase;'>{label}</span><br>
                <span>{display[:200]}</span>
            </div>
            """, unsafe_allow_html=True)

        # ── Legenda Kategori ────────────────────────────────────
        st.markdown("---")
        st.markdown("#### 📖 Legenda Kategori & Pengaruh")
        lc1, lc2 = st.columns(2)
        with lc1:
            st.markdown("""
            **Kategori Kata:**
            | Icon | Kategori | Keterangan |
            |---|---|---|
            | 🗣️ | Penghinaan | Merendahkan kemampuan/kecerdasan |
            | 🤬 | Kata Kasar | Umpatan dan kata tidak sopan |
            | ⚠️ | Ancaman | Kata yang mengandung ancaman fisik |
            | 💢 | Ujaran Kebencian | SARA, fitnah, atau provokasi |
            | 🔴 | Konten Negatif | Berbobot tinggi, konteks negatif |
            """)
        with lc2:
            st.markdown("""
            **Tingkat Pengaruh (berdasarkan bobot TF-IDF):**
            | Level | Threshold | Makna |
            |---|---|---|
            | 🔴 Tinggi | ≥ 0.15 | Kontribusi sangat besar terhadap prediksi |
            | 🟡 Sedang | 0.07 – 0.15 | Kontribusi moderat |
            | 🔵 Rendah | < 0.07 | Kontribusi kecil |
            """)
