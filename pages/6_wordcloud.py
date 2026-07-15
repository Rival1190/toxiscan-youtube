"""
pages/6_wordcloud.py  –  Word Cloud
"""

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from wordcloud import WordCloud, STOPWORDS
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from utils.preprocessing import STOP_WORDS

st.set_page_config(page_title="Word Cloud – ToxiScan",
                   page_icon="☁️", layout="wide")

st.markdown("""
<style>
#MainMenu{visibility:hidden;} footer{visibility:hidden;} header{visibility:hidden;}
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_dataset():
    path = os.path.join(os.path.dirname(__file__), '..', 'dataset',
                        'DSPreprocessing_Youtube_fix.csv')
    return pd.read_csv(path)

@st.cache_data
def make_wordcloud(text: str, colormap: str, bg: str) -> plt.Figure:
    wc = WordCloud(
        width=900, height=480,
        background_color=bg,
        colormap=colormap,
        max_words=150,
        stopwords=STOP_WORDS,
        collocations=False,
        min_font_size=8,
        prefer_horizontal=0.85,
    ).generate(text)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    fig.patch.set_facecolor('#0F172A')
    ax.set_facecolor('#0F172A')
    ax.imshow(wc, interpolation='bilinear')
    ax.axis('off')
    plt.tight_layout(pad=0)
    return fig

# ── Header ──────────────────────────────────────────────────────
st.markdown("""
<div style='padding:10px 0 24px;'>
    <h1 style='color:#F1F5F9; margin:0;'>☁️ Word Cloud</h1>
    <p style='color:#94A3B8; margin:4px 0 0;'>
        Visualisasi kata yang paling sering muncul pada komentar Toxic dan Non-Toxic
    </p>
</div>
""", unsafe_allow_html=True)

with st.spinner("⏳ Memuat dataset..."):
    df = load_dataset()

toxic_df    = df[df['Label'] == 1]['SymbolsRemoval'].dropna()
nontoxic_df = df[df['Label'] == 0]['SymbolsRemoval'].dropna()

toxic_text    = ' '.join(toxic_df.tolist())
nontoxic_text = ' '.join(nontoxic_df.astype(str).sample(
    min(10000, len(nontoxic_df)), random_state=42).tolist())

# ── Kontrol ──────────────────────────────────────────────────────
st.markdown("#### ⚙️ Pengaturan Tampilan")
ctrl1, ctrl2, ctrl3 = st.columns(3)
toxic_cmap    = ctrl1.selectbox("Colormap Toxic",
    ['Reds', 'hot', 'YlOrRd', 'RdPu', 'autumn'], index=0)
nontoxic_cmap = ctrl2.selectbox("Colormap Non-Toxic",
    ['Greens', 'cool', 'Blues', 'YlGn', 'GnBu'], index=0)
bg_color      = ctrl3.selectbox("Background",
    ['#0F172A', '#000000', '#1E293B', 'white'], index=0)

btn_gen = st.button("☁️ Generate Word Cloud", type="primary", use_container_width=True)

st.markdown("---")

if btn_gen or True:   # auto-generate on load
    wc_left, wc_right = st.columns(2)

    with wc_left:
        st.markdown("""
        <div style='text-align:center; margin-bottom:8px;'>
            <span style='background:#E63946; color:white; padding:4px 16px;
                         border-radius:20px; font-size:13px; font-weight:700;'>
                ☠️ WORD CLOUD – KOMENTAR TOXIC
            </span>
            <p style='color:#94A3B8; font-size:12px; margin-top:6px;'>
                {0:,} komentar Toxic (Label 1)
            </p>
        </div>
        """.format(len(toxic_df)), unsafe_allow_html=True)

        with st.spinner("Membuat Word Cloud Toxic..."):
            fig_t = make_wordcloud(toxic_text, toxic_cmap, bg_color)
        st.pyplot(fig_t, use_container_width=True)
        plt.close(fig_t)

        st.markdown("""
        <div style='background:#1E293B; border:1px solid #E63946; border-radius:8px;
                    padding:10px 16px; font-size:12px; color:#94A3B8; margin-top:8px;'>
            <b style='color:#E63946;'>Tentang Word Cloud Toxic:</b><br>
            Menampilkan kata-kata yang paling sering muncul pada 5.892 komentar Toxic.
            Ukuran kata mencerminkan frekuensi kemunculannya. Kata yang lebih besar
            berarti lebih sering ditemukan dalam komentar toxic.
        </div>
        """, unsafe_allow_html=True)

    with wc_right:
        st.markdown("""
        <div style='text-align:center; margin-bottom:8px;'>
            <span style='background:#22C55E; color:white; padding:4px 16px;
                         border-radius:20px; font-size:13px; font-weight:700;'>
                ✅ WORD CLOUD – KOMENTAR NON-TOXIC
            </span>
            <p style='color:#94A3B8; font-size:12px; margin-top:6px;'>
                Sampel 10.000 dari {0:,} komentar Non-Toxic (Label 0)
            </p>
        </div>
        """.format(len(nontoxic_df)), unsafe_allow_html=True)

        with st.spinner("Membuat Word Cloud Non-Toxic..."):
            fig_nt = make_wordcloud(nontoxic_text, nontoxic_cmap, bg_color)
        st.pyplot(fig_nt, use_container_width=True)
        plt.close(fig_nt)

        st.markdown("""
        <div style='background:#1E293B; border:1px solid #22C55E; border-radius:8px;
                    padding:10px 16px; font-size:12px; color:#94A3B8; margin-top:8px;'>
            <b style='color:#22C55E;'>Tentang Word Cloud Non-Toxic:</b><br>
            Menampilkan kata-kata yang paling sering muncul pada komentar Non-Toxic
            (sampel 10.000 dari 59.451 komentar). Umumnya berisi kata positif,
            pujian, dan komentar konstruktif.
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")

    # ── Top 20 Kata per Kelas ────────────────────────────────────
    st.markdown("#### 📊 Top 20 Kata Terbanyak per Kelas")

    from collections import Counter
    import plotly.graph_objects as go

    def top_words(text, n=20):
        tokens = [w.lower() for w in text.split()
                  if w.lower() not in STOP_WORDS and len(w) > 2]
        return Counter(tokens).most_common(n)

    tw_left, tw_right = st.columns(2)

    with tw_left:
        st.markdown("**☠️ Toxic – Top 20 Kata**")
        top_t = top_words(toxic_text)
        if top_t:
            words_t, counts_t = zip(*top_t)
            fig_t20 = go.Figure(go.Bar(
                y=list(words_t)[::-1], x=list(counts_t)[::-1],
                orientation='h', marker_color='#E63946',
                text=list(counts_t)[::-1], textposition='outside',
                hovertemplate='%{y}: %{x:,}<extra></extra>',
            ))
            fig_t20.update_layout(
                paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                font=dict(color='#F1F5F9'), height=500,
                xaxis=dict(gridcolor='#334155'),
                margin=dict(t=10, b=10, l=10, r=40),
            )
            st.plotly_chart(fig_t20, use_container_width=True)

    with tw_right:
        st.markdown("**✅ Non-Toxic – Top 20 Kata**")
        top_nt = top_words(nontoxic_text)
        if top_nt:
            words_nt, counts_nt = zip(*top_nt)
            fig_nt20 = go.Figure(go.Bar(
                y=list(words_nt)[::-1], x=list(counts_nt)[::-1],
                orientation='h', marker_color='#22C55E',
                text=list(counts_nt)[::-1], textposition='outside',
                hovertemplate='%{y}: %{x:,}<extra></extra>',
            ))
            fig_nt20.update_layout(
                paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                font=dict(color='#F1F5F9'), height=500,
                xaxis=dict(gridcolor='#334155'),
                margin=dict(t=10, b=10, l=10, r=40),
            )
            st.plotly_chart(fig_nt20, use_container_width=True)
