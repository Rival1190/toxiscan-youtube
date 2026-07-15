"""
pages/5_evaluation.py  –  Evaluasi Model
"""

import streamlit as st
import plotly.graph_objects as go
import plotly.figure_factory as ff
import numpy as np
import pickle, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

st.set_page_config(page_title="Evaluasi Model – ToxiScan",
                   page_icon="📈", layout="wide")

st.markdown("""
<style>
#MainMenu{visibility:hidden;} footer{visibility:hidden;} header{visibility:hidden;}
.metric-card {
    background:#1E293B; border:1px solid #334155; border-radius:12px;
    padding:20px; text-align:center; margin:6px 0;
}
.metric-val { font-size:38px; font-weight:700; }
.metric-lbl { color:#94A3B8; font-size:13px; margin-top:4px; }
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_metrics():
    path = os.path.join(os.path.dirname(__file__), '..', 'models', 'metrics.pkl')
    with open(path, 'rb') as f:
        return pickle.load(f)

metrics = load_metrics()

# ── Header ──────────────────────────────────────────────────────
st.markdown("""
<div style='padding:10px 0 24px;'>
    <h1 style='color:#F1F5F9; margin:0;'>📈 Evaluasi Model</h1>
    <p style='color:#94A3B8; margin:4px 0 0;'>
        Performa Multinomial Naive Bayes pada dataset testing (20% = 13.062 komentar)
    </p>
</div>
""", unsafe_allow_html=True)

# ── Metric Cards ─────────────────────────────────────────────────
st.markdown("#### 🎯 Metrik Evaluasi Model")
mc1, mc2, mc3, mc4 = st.columns(4)
metric_data = [
    (mc1, metrics['accuracy']  * 100, "🎯 Accuracy",  "#3B82F6",
     "Proporsi prediksi benar dari seluruh data uji"),
    (mc2, metrics['precision'] * 100, "🔬 Precision", "#8B5CF6",
     "Proporsi prediksi Toxic yang benar-benar Toxic"),
    (mc3, metrics['recall']    * 100, "📡 Recall",    "#F59E0B",
     "Proporsi data Toxic yang berhasil terdeteksi"),
    (mc4, metrics['f1_score']  * 100, "⚖️ F1-Score",  "#E63946",
     "Rata-rata harmonik Precision dan Recall"),
]
for col, val, label, color, desc in metric_data:
    col.markdown(f"""
    <div class='metric-card' style='border-top:3px solid {color};'>
        <div class='metric-val' style='color:{color};'>{val:.2f}%</div>
        <div class='metric-lbl'>{label}</div>
        <div style='font-size:11px; color:#64748B; margin-top:8px;'>{desc}</div>
    </div>
    """, unsafe_allow_html=True)

st.markdown("---")

# ── Gauge Charts ─────────────────────────────────────────────────
st.markdown("#### 📊 Visualisasi Metrik (Gauge)")
g1, g2, g3, g4 = st.columns(4)
gauge_data = [
    (g1, metrics['accuracy']  * 100, "Accuracy",  "#3B82F6"),
    (g2, metrics['precision'] * 100, "Precision", "#8B5CF6"),
    (g3, metrics['recall']    * 100, "Recall",    "#F59E0B"),
    (g4, metrics['f1_score']  * 100, "F1-Score",  "#E63946"),
]
for col, val, label, color in gauge_data:
    fig = go.Figure(go.Indicator(
        mode='gauge+number',
        value=val,
        number=dict(suffix='%', font=dict(size=22, color=color)),
        title=dict(text=label, font=dict(size=14, color='#94A3B8')),
        gauge=dict(
            axis=dict(range=[0, 100], tickwidth=1, tickcolor='#475569'),
            bar=dict(color=color),
            bgcolor='#1E293B',
            borderwidth=0,
            steps=[
                dict(range=[0, 60],  color='#0F172A'),
                dict(range=[60, 80], color='#1E293B'),
                dict(range=[80, 100],color='#263548'),
            ],
            threshold=dict(
                line=dict(color='#F1F5F9', width=2),
                thickness=0.75, value=val,
            ),
        ),
    ))
    fig.update_layout(
        paper_bgcolor='rgba(0,0,0,0)', height=200,
        font=dict(color='#F1F5F9'),
        margin=dict(t=30, b=10, l=10, r=10),
    )
    col.plotly_chart(fig, use_container_width=True)

st.markdown("---")

# ── Confusion Matrix ──────────────────────────────────────────────
st.markdown("#### 🔢 Confusion Matrix")
cm = metrics['confusion_matrix']
z  = np.array(cm)
cm_left, cm_right = st.columns([1, 1])

with cm_left:
    annotations = [
        [f"TN<br>{z[0][0]:,}", f"FP<br>{z[0][1]:,}"],
        [f"FN<br>{z[1][0]:,}", f"TP<br>{z[1][1]:,}"],
    ]
    text_flat = [[f"TN\n{z[0][0]:,}", f"FP\n{z[0][1]:,}"],
                 [f"FN\n{z[1][0]:,}", f"TP\n{z[1][1]:,}"]]

    fig_cm = go.Figure(go.Heatmap(
        z=z,
        x=['Prediksi Non-Toxic', 'Prediksi Toxic'],
        y=['Aktual Non-Toxic', 'Aktual Toxic'],
        colorscale=[
            [0,   '#1E293B'],
            [0.5, '#3B4F6B'],
            [1,   '#E63946'],
        ],
        showscale=True,
        hovertemplate='Aktual: %{y}<br>Prediksi: %{x}<br>Jumlah: %{z:,}<extra></extra>',
        text=[[f"TN\n{z[0][0]:,}", f"FP\n{z[0][1]:,}"],
              [f"FN\n{z[1][0]:,}", f"TP\n{z[1][1]:,}"]],
        texttemplate="%{text}",
        textfont=dict(size=16, color='#F1F5F9'),
    ))
    fig_cm.update_layout(
        paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
        font=dict(color='#F1F5F9'), height=340,
        xaxis=dict(side='top'),
        margin=dict(t=50, b=30, l=10, r=10),
    )
    st.plotly_chart(fig_cm, use_container_width=True)

with cm_right:
    st.markdown("**📖 Interpretasi Confusion Matrix**")
    tn, fp, fn, tp = z[0][0], z[0][1], z[1][0], z[1][1]
    total_test = int(tn + fp + fn + tp)

    interp_data = [
        ("✅ True Positive (TP)",  f"{tp:,}",
         "Komentar Toxic yang diprediksi benar sebagai Toxic", "#22C55E"),
        ("✅ True Negative (TN)",  f"{tn:,}",
         "Komentar Non-Toxic yang diprediksi benar sebagai Non-Toxic", "#22C55E"),
        ("⚠️ False Positive (FP)", f"{fp:,}",
         "Komentar Non-Toxic yang salah diprediksi sebagai Toxic (Type I Error)", "#F59E0B"),
        ("❌ False Negative (FN)", f"{fn:,}",
         "Komentar Toxic yang salah diprediksi sebagai Non-Toxic (Type II Error)", "#E63946"),
    ]
    for label, val, desc, color in interp_data:
        st.markdown(f"""
        <div style='background:#1E293B; border-left:3px solid {color};
                    border-radius:8px; padding:10px 14px; margin:8px 0;'>
            <div style='display:flex; justify-content:space-between;'>
                <span style='color:{color}; font-weight:600; font-size:13px;'>{label}</span>
                <span style='color:#F1F5F9; font-weight:700;'>{val}</span>
            </div>
            <div style='color:#94A3B8; font-size:12px; margin-top:4px;'>{desc}</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown(f"""
    <div style='background:#0F172A; border:1px solid #334155; border-radius:8px;
                padding:12px 16px; margin-top:12px; font-size:13px; color:#94A3B8;'>
        <b style='color:#F1F5F9;'>Total Data Testing:</b> {total_test:,} komentar<br>
        <b style='color:#F1F5F9;'>Data Training:</b> {metrics['train_size']:,} komentar<br>
        <b style='color:#F1F5F9;'>Split Ratio:</b> 80% training : 20% testing
    </div>
    """, unsafe_allow_html=True)

st.markdown("---")

# ── Classification Report ────────────────────────────────────────
st.markdown("#### 📊 Classification Report per Kelas")

# Hitung per kelas
tn, fp, fn, tp = z[0][0], z[0][1], z[1][0], z[1][1]

prec_ntox = tn / (tn + fn)   if (tn + fn) > 0 else 0
rec_ntox  = tn / (tn + fp)   if (tn + fp) > 0 else 0
f1_ntox   = 2 * prec_ntox * rec_ntox / (prec_ntox + rec_ntox + 1e-9)

prec_tox  = tp / (tp + fp)   if (tp + fp) > 0 else 0
rec_tox   = tp / (tp + fn)   if (tp + fn) > 0 else 0
f1_tox    = 2 * prec_tox * rec_tox / (prec_tox + rec_tox + 1e-9)

report_data = {
    'Kelas'    : ['Non-Toxic (0)', 'Toxic (1)', 'Rata-rata (weighted)'],
    'Precision': [f"{prec_ntox*100:.2f}%", f"{prec_tox*100:.2f}%",
                  f"{metrics['precision']*100:.2f}%"],
    'Recall'   : [f"{rec_ntox*100:.2f}%", f"{rec_tox*100:.2f}%",
                  f"{metrics['recall']*100:.2f}%"],
    'F1-Score' : [f"{f1_ntox*100:.2f}%", f"{f1_tox*100:.2f}%",
                  f"{metrics['f1_score']*100:.2f}%"],
    'Support'  : [f"{tn+fp:,}", f"{tp+fn:,}", f"{total_test:,}"],
}
import pandas as pd
df_report = pd.DataFrame(report_data)
st.dataframe(df_report, use_container_width=True, hide_index=True)

st.markdown("---")

# ── Penjelasan Metrik ─────────────────────────────────────────────
st.markdown("#### 📚 Penjelasan Metrik Evaluasi")
exp_cols = st.columns(2)
with exp_cols[0]:
    st.markdown("""
    **🎯 Accuracy (Akurasi)**
    > Proporsi prediksi yang benar dari seluruh data uji.
    > ```
    > Accuracy = (TP + TN) / (TP + FP + FN + TN)
    > ```

    **🔬 Precision (Presisi)**
    > Proporsi prediksi Toxic yang benar-benar Toxic.
    > Menjawab: "Dari semua yang diprediksi Toxic, berapa yang benar?"
    > ```
    > Precision = TP / (TP + FP)
    > ```
    """)
with exp_cols[1]:
    st.markdown("""
    **📡 Recall (Sensitivitas)**
    > Proporsi komentar Toxic yang berhasil terdeteksi.
    > Menjawab: "Dari semua yang Toxic, berapa yang terdeteksi?"
    > ```
    > Recall = TP / (TP + FN)
    > ```

    **⚖️ F1-Score**
    > Rata-rata harmonik Precision dan Recall.
    > Berguna saat distribusi kelas tidak seimbang (seperti dataset ini).
    > ```
    > F1-Score = 2 × (Precision × Recall) / (Precision + Recall)
    > ```
    """)
