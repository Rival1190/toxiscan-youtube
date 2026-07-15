"""
pages/2_detection.py  –  Deteksi Komentar
"""

import streamlit as st
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from utils.predict import predict
from datetime import datetime
import pandas as pd

st.set_page_config(page_title="Deteksi Komentar – ToxiScan", page_icon="🔍", layout="wide")

st.markdown("""
<style>
#MainMenu{visibility:hidden;} footer{visibility:hidden;} header{visibility:hidden;}
.result-toxic {
    background:linear-gradient(135deg,#450a0a,#7f1d1d);
    border:2px solid #E63946; border-radius:16px; padding:24px; text-align:center;
}
.result-clean {
    background:linear-gradient(135deg,#052e16,#14532d);
    border:2px solid #22C55E; border-radius:16px; padding:24px; text-align:center;
}
.step-box {
    background:#1E293B; border:1px solid #334155; border-radius:10px;
    padding:12px 16px; margin:6px 0; font-size:13px;
}
</style>
""", unsafe_allow_html=True)

# Init session state
for k, v in [('history', []), ('sesi_toxic', 0),
             ('sesi_nontoxic', 0), ('sesi_total', 0)]:
    if k not in st.session_state:
        st.session_state[k] = v

# ── Header ──────────────────────────────────────────────────────
st.markdown("""
<div style='padding:10px 0 24px;'>
    <h1 style='color:#F1F5F9; margin:0;'>🔍 Deteksi Komentar</h1>
    <p style='color:#94A3B8; margin:4px 0 0;'>
        Masukkan komentar YouTube untuk diklasifikasikan sebagai Toxic atau Non-Toxic
    </p>
</div>
""", unsafe_allow_html=True)

# ── Input ────────────────────────────────────────────────────────
col_input, col_info = st.columns([2, 1])

with col_input:
    st.markdown("#### ✍️ Input Komentar")
    comment = st.text_area(
        label="Komentar YouTube",
        placeholder="Contoh: dasar goblo*k lu, mending ngga usah ngomong...",
        height=130,
        label_visibility="collapsed",
        key="comment_input",
    )
    char_count = len(comment)
    st.caption(f"{char_count} karakter")

    # Contoh komentar
    with st.expander("💡 Coba Contoh Komentar"):
        ex1, ex2, ex3 = st.columns(3)
        if ex1.button("🔴 Contoh Toxic 1"):
            st.session_state['comment_input'] = "dasar goblok lu, ngomong aja ga jelas. tolol banget sih!"
            st.rerun()
        if ex2.button("🔴 Contoh Toxic 2"):
            st.session_state['comment_input'] = "anjing brengsek, mending lo diem aja daripada ngomong sampah"
            st.rerun()
        if ex3.button("🟢 Contoh Non-Toxic"):
            st.session_state['comment_input'] = "videonya bagus banget, penjelasannya mudah dipahami. terima kasih kak!"
            st.rerun()

    btn_analyze = st.button("🔍 ANALISIS KOMENTAR", type="primary", use_container_width=True)

with col_info:
    st.markdown("#### 📋 Panduan Penggunaan")
    st.markdown("""
    <div style='background:#1E293B; border:1px solid #334155; border-radius:10px; padding:16px; font-size:13px; color:#CBD5E1;'>
    <b style='color:#F1F5F9;'>Langkah Penggunaan:</b><br><br>
    1️⃣ Ketik atau tempel komentar pada kolom di sebelah kiri<br><br>
    2️⃣ Klik tombol <b>ANALISIS KOMENTAR</b><br><br>
    3️⃣ Lihat hasil prediksi: <span style='color:#E63946;'>Toxic</span>
       atau <span style='color:#22C55E;'>Non-Toxic</span><br><br>
    4️⃣ Periksa <b>Confidence Score</b> dan detail analisis<br><br>
    5️⃣ Hasil tersimpan otomatis di <b>Riwayat Analisis</b>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("#### 📡 Sesi Ini")
    a1, a2 = st.columns(2)
    a1.metric("Total", st.session_state['sesi_total'])
    a2.metric("Toxic", st.session_state['sesi_toxic'])
    a3, a4 = st.columns(2)
    a3.metric("Non-Toxic", st.session_state['sesi_nontoxic'])
    pct = st.session_state['sesi_toxic'] / max(st.session_state['sesi_total'], 1) * 100
    a4.metric("Toxic %", f"{pct:.0f}%")

# ── Analisis ─────────────────────────────────────────────────────
if btn_analyze:
    if not comment.strip():
        st.warning("⚠️ Masukkan komentar terlebih dahulu.")
    else:
        with st.spinner("🔄 Memproses komentar..."):
            result = predict(comment)

        st.markdown("---")
        st.markdown("### 📊 Hasil Analisis")

        res_col, detail_col = st.columns([1, 1])

        with res_col:
            is_toxic = result['label'] == 1
            label_text  = result['label_text']
            confidence  = result['confidence'] * 100
            proba_toxic = result['proba_toxic'] * 100
            proba_ntox  = result['proba_nontoxic'] * 100

            if is_toxic:
                st.markdown(f"""
                <div class='result-toxic'>
                    <div style='font-size:56px;'>☠️</div>
                    <h2 style='color:#E63946; margin:8px 0;'>TOXIC</h2>
                    <p style='color:#FCA5A5; font-size:15px;'>
                        Komentar ini terdeteksi mengandung konten toxic
                    </p>
                    <div style='margin-top:12px; padding:10px;
                                background:rgba(230,57,70,0.15); border-radius:8px;'>
                        <span style='color:#F1F5F9; font-size:22px; font-weight:700;'>
                            Confidence: {confidence:.1f}%
                        </span>
                    </div>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class='result-clean'>
                    <div style='font-size:56px;'>✅</div>
                    <h2 style='color:#22C55E; margin:8px 0;'>NON-TOXIC</h2>
                    <p style='color:#86EFAC; font-size:15px;'>
                        Komentar ini tidak terdeteksi mengandung konten toxic
                    </p>
                    <div style='margin-top:12px; padding:10px;
                                background:rgba(34,197,94,0.15); border-radius:8px;'>
                        <span style='color:#F1F5F9; font-size:22px; font-weight:700;'>
                            Confidence: {confidence:.1f}%
                        </span>
                    </div>
                </div>
                """, unsafe_allow_html=True)

        with detail_col:
            st.markdown("**🎯 Probabilitas Prediksi**")

            # Progress bar Toxic
            st.markdown(f"<span style='color:#E63946; font-size:13px;'>☠️ Toxic</span>",
                        unsafe_allow_html=True)
            st.progress(result['proba_toxic'],
                        text=f"{proba_toxic:.2f}%")

            # Progress bar Non-Toxic
            st.markdown(f"<span style='color:#22C55E; font-size:13px;'>✅ Non-Toxic</span>",
                        unsafe_allow_html=True)
            st.progress(result['proba_nontoxic'],
                        text=f"{proba_ntox:.2f}%")

            st.markdown("---")
            st.markdown("**📝 Detail Prediksi**")
            st.markdown(f"""
            | Atribut | Nilai |
            |---|---|
            | Label | `{result['label']}` – {label_text} |
            | Confidence | `{confidence:.2f}%` |
            | P(Toxic) | `{proba_toxic:.2f}%` |
            | P(Non-Toxic) | `{proba_ntox:.2f}%` |
            """)

        # ── Teks setelah preprocessing ──────────────────────────
        st.markdown("---")
        st.markdown("**🔄 Teks Setelah Preprocessing NLP**")
        st.markdown(f"""
        <div class='step-box'>
            <span style='color:#64748B; font-size:11px;'>TEKS ASLI</span><br>
            <span style='color:#CBD5E1;'>{comment}</span>
        </div>
        <div class='step-box'>
            <span style='color:#64748B; font-size:11px;'>SETELAH PIPELINE NLP (input ke model)</span><br>
            <span style='color:#22C55E;'>{result['processed'] if result['processed'].strip() else '(kosong setelah preprocessing)'}</span>
        </div>
        """, unsafe_allow_html=True)

        # ── Update session state ─────────────────────────────────
        st.session_state['sesi_total'] += 1
        if result['label'] == 1:
            st.session_state['sesi_toxic'] += 1
        else:
            st.session_state['sesi_nontoxic'] += 1

        st.session_state['history'].insert(0, {
            'waktu'     : datetime.now().strftime('%H:%M:%S'),
            'komentar'  : comment[:80] + ('...' if len(comment) > 80 else ''),
            'label'     : label_text,
            'confidence': f"{confidence:.1f}%",
            'processed' : result['processed'],
        })

# ── Riwayat Analisis ─────────────────────────────────────────────
st.markdown("---")
st.markdown("### 🗂️ Riwayat Analisis Sesi Ini")

history = st.session_state['history']
if not history:
    st.info("Belum ada riwayat analisis. Silakan analisis komentar di atas.")
else:
    df_hist = pd.DataFrame(history)
    df_hist.index = range(1, len(df_hist) + 1)

    def color_label(val):
        color = '#E63946' if val == 'Toxic' else '#22C55E'
        return f'color: {color}; font-weight: bold;'

    st.dataframe(
        df_hist[['waktu', 'komentar', 'label', 'confidence']].rename(columns={
            'waktu': 'Waktu', 'komentar': 'Komentar',
            'label': 'Label', 'confidence': 'Confidence'
        }),
        use_container_width=True, height=250,
    )

    # Download hasil
    csv = df_hist.to_csv(index=False).encode('utf-8')
    st.download_button(
        label="⬇️ Download Hasil Analisis (CSV)",
        data=csv,
        file_name=f"toxiscan_hasil_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
        mime='text/csv',
        use_container_width=True,
    )

    if st.button("🗑️ Hapus Riwayat", use_container_width=True):
        st.session_state['history']       = []
        st.session_state['sesi_total']    = 0
        st.session_state['sesi_toxic']    = 0
        st.session_state['sesi_nontoxic'] = 0
        st.rerun()
