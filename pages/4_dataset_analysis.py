"""
pages/4_dataset_analysis.py  –  Analisis Dataset
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

st.set_page_config(page_title="Analisis Dataset – ToxiScan",
                   page_icon="📊", layout="wide")

st.markdown("""
<style>
#MainMenu{visibility:hidden;} footer{visibility:hidden;} header{visibility:hidden;}
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_dataset():
    path = os.path.join(os.path.dirname(__file__), '..', 'dataset',
                        'DSPreprocessing_Youtube_fix.csv')
    df = pd.read_csv(path)
    df['label_text'] = df['Label'].map({0: 'Non-Toxic', 1: 'Toxic'})
    df['text_len']   = df['Text'].fillna('').apply(len)
    df['sym_len']    = df['SymbolsRemoval'].fillna('').apply(len)
    df['word_count'] = df['SymbolsRemoval'].fillna('').apply(lambda x: len(x.split()))
    return df

with st.spinner("⏳ Memuat dataset..."):
    df = load_dataset()

# ── Header ──────────────────────────────────────────────────────
st.markdown("""
<div style='padding:10px 0 24px;'>
    <h1 style='color:#F1F5F9; margin:0;'>📊 Analisis Dataset</h1>
    <p style='color:#94A3B8; margin:4px 0 0;'>
        Eksplorasi dan visualisasi dataset komentar YouTube (65.343 komentar)
    </p>
</div>
""", unsafe_allow_html=True)

# ── Statistik Utama ──────────────────────────────────────────────
st.markdown("#### 📦 Statistik Dataset")
s1, s2, s3, s4, s5 = st.columns(5)
s1.metric("Total Komentar",  f"{len(df):,}")
s2.metric("Non-Toxic (0)",   f"{(df['Label']==0).sum():,}")
s3.metric("Toxic (1)",       f"{(df['Label']==1).sum():,}")
s4.metric("Jumlah Kolom",    f"{df.shape[1]}")
s5.metric("Null Values",     f"{df.isnull().sum().sum():,}")

st.markdown("---")

# ── Chart Row 1 ──────────────────────────────────────────────────
c1, c2 = st.columns(2)

with c1:
    st.markdown("#### 🍩 Distribusi Label")
    label_counts = df['Label'].value_counts().reset_index()
    label_counts.columns = ['Label', 'Jumlah']
    label_counts['Label_Text'] = label_counts['Label'].map({0: 'Non-Toxic', 1: 'Toxic'})

    fig_pie = go.Figure(go.Pie(
        labels=label_counts['Label_Text'],
        values=label_counts['Jumlah'],
        hole=0.5,
        marker=dict(colors=['#22C55E', '#E63946']),
        textinfo='label+percent+value',
        hovertemplate='%{label}<br>%{value:,} komentar (%{percent})<extra></extra>',
    ))
    fig_pie.update_layout(
        paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
        font=dict(color='#F1F5F9'), height=340,
        annotations=[dict(text=f"{len(df):,}<br>Total", x=0.5, y=0.5,
                          font=dict(size=13, color='#F1F5F9'), showarrow=False)],
        margin=dict(t=10, b=10),
    )
    st.plotly_chart(fig_pie, use_container_width=True)

with c2:
    st.markdown("#### 📊 Jumlah Komentar per Kelas")
    fig_bar = go.Figure(go.Bar(
        x=['Non-Toxic (Label 0)', 'Toxic (Label 1)'],
        y=[(df['Label']==0).sum(), (df['Label']==1).sum()],
        marker=dict(color=['#22C55E', '#E63946']),
        text=[f"{(df['Label']==0).sum():,}", f"{(df['Label']==1).sum():,}"],
        textposition='outside',
        hovertemplate='%{x}<br>%{y:,} komentar<extra></extra>',
    ))
    fig_bar.update_layout(
        paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
        font=dict(color='#F1F5F9'), height=340,
        yaxis=dict(gridcolor='#334155'),
        xaxis=dict(gridcolor='#334155'),
        margin=dict(t=30, b=10),
    )
    st.plotly_chart(fig_bar, use_container_width=True)

st.markdown("---")

# ── Chart Row 2 ──────────────────────────────────────────────────
c3, c4 = st.columns(2)

with c3:
    st.markdown("#### 📏 Distribusi Panjang Teks (Karakter)")
    fig_hist = go.Figure()
    for label, color, name in [(0,'#22C55E','Non-Toxic'), (1,'#E63946','Toxic')]:
        subset = df[df['Label']==label]['text_len']
        subset_clipped = subset.clip(0, 500)
        fig_hist.add_trace(go.Histogram(
            x=subset_clipped, name=name, marker_color=color,
            opacity=0.75, nbinsx=50,
            hovertemplate=f'{name}<br>Panjang: %{{x}}<br>Jumlah: %{{y}}<extra></extra>',
        ))
    fig_hist.update_layout(
        paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
        font=dict(color='#F1F5F9'), height=300,
        barmode='overlay',
        xaxis=dict(title='Panjang Teks (karakter, max 500)', gridcolor='#334155'),
        yaxis=dict(title='Frekuensi', gridcolor='#334155'),
        legend=dict(bgcolor='rgba(0,0,0,0)'),
        margin=dict(t=10, b=10),
    )
    st.plotly_chart(fig_hist, use_container_width=True)

with c4:
    st.markdown("#### 📝 Distribusi Jumlah Kata per Komentar")
    fig_box = go.Figure()
    for label, color, name in [(0,'#22C55E','Non-Toxic'), (1,'#E63946','Toxic')]:
        subset = df[df['Label']==label]['word_count'].clip(0, 100)
        fig_box.add_trace(go.Box(
            y=subset, name=name, marker_color=color,
            line=dict(color=color), boxmean=True,
            hovertemplate=f'{name}<br>Jumlah kata: %{{y}}<extra></extra>',
        ))
    fig_box.update_layout(
        paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
        font=dict(color='#F1F5F9'), height=300,
        yaxis=dict(title='Jumlah Kata (max 100)', gridcolor='#334155'),
        legend=dict(bgcolor='rgba(0,0,0,0)'),
        margin=dict(t=10, b=10),
    )
    st.plotly_chart(fig_box, use_container_width=True)

st.markdown("---")

# ── Statistik Deskriptif ─────────────────────────────────────────
st.markdown("#### 📋 Statistik Deskriptif Panjang Teks")
stat_cols = ['text_len', 'sym_len', 'word_count']
stat_labels = {
    'text_len': 'Panjang Teks Asli (karakter)',
    'sym_len': 'Panjang SymbolsRemoval (karakter)',
    'word_count': 'Jumlah Kata (SymbolsRemoval)',
}
tabs = st.tabs(["📊 Semua Data", "🔴 Toxic", "🟢 Non-Toxic"])
subsets = [df, df[df['Label']==1], df[df['Label']==0]]
for tab, subset in zip(tabs, subsets):
    with tab:
        desc = subset[stat_cols].describe().round(2)
        desc.index.name = 'Statistik'
        desc = desc.rename(columns=stat_labels)
        st.dataframe(desc, use_container_width=True)

st.markdown("---")

# ── Tabel Preview Dataset ────────────────────────────────────────
st.markdown("#### 🗄️ Preview Dataset (50 sampel acak)")
filter_label = st.selectbox(
    "Filter Label:",
    options=['Semua', 'Non-Toxic (0)', 'Toxic (1)'],
    index=0,
)
if filter_label == 'Non-Toxic (0)':
    preview = df[df['Label']==0].sample(50, random_state=42)
elif filter_label == 'Toxic (1)':
    preview = df[df['Label']==1].sample(min(50, (df['Label']==1).sum()), random_state=42)
else:
    preview = df.sample(50, random_state=42)

display_cols = ['Text', 'Label', 'label_text', 'SymbolsRemoval']
st.dataframe(
    preview[display_cols].rename(columns={
        'Text': 'Teks Asli', 'label_text': 'Kelas', 'SymbolsRemoval': 'Setelah Preprocessing Awal'
    }).reset_index(drop=True),
    use_container_width=True, height=350,
)

st.caption(f"Menampilkan {len(preview)} dari {len(df):,} total komentar. "
           "Kolom SymbolsRemoval adalah teks setelah tahap Cleansing, Case Folding, dan Symbols Removal.")
