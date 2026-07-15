"""
utils/predict.py
Fungsi prediksi komentar dan analisis kontribusi kata (TF-IDF weight).

Peneliti : Rival Maliyanto – 23.11.5559 – S1 Informatika AMIKOM Yogyakarta
"""

import os, pickle
import numpy as np
from utils.preprocessing import full_pipeline, pipeline_steps, NORM_DICT

_MODELS_DIR = os.path.join(os.path.dirname(__file__), '..', 'models')

def _load(name):
    with open(os.path.join(_MODELS_DIR, name), 'rb') as f:
        return pickle.load(f)

# ── Singleton – load sekali saat import ──────────────────────────
_model   = None
_tfidf   = None
_metrics = None

def get_model():
    global _model
    if _model is None:
        _model = _load('model.pkl')
    return _model

def get_tfidf():
    global _tfidf
    if _tfidf is None:
        _tfidf = _load('tfidf.pkl')
    return _tfidf

def get_metrics():
    global _metrics
    if _metrics is None:
        _metrics = _load('metrics.pkl')
    return _metrics

# ── Prediksi utama ────────────────────────────────────────────────

def predict(text: str) -> dict:
    """
    Klasifikasikan satu teks komentar.

    Returns
    -------
    dict dengan kunci:
        label         : int  – 0 (Non-Toxic) | 1 (Toxic)
        label_text    : str  – 'Non-Toxic' | 'Toxic'
        confidence    : float – probabilitas kelas prediksi (0-1)
        proba_toxic   : float – P(Toxic)
        proba_nontoxic: float – P(Non-Toxic)
        processed     : str  – teks setelah full pipeline
    """
    model = get_model()
    tfidf = get_tfidf()

    processed = full_pipeline(text)
    vec       = tfidf.transform([processed])
    label     = int(model.predict(vec)[0])
    proba     = model.predict_proba(vec)[0]   # [P(0=Non-Toxic), P(1=Toxic)]
    confidence = float(proba[label])

    return {
        'label'         : label,
        'label_text'    : 'Toxic' if label == 1 else 'Non-Toxic',
        'confidence'    : confidence,
        'proba_toxic'   : float(proba[1]),
        'proba_nontoxic': float(proba[0]),
        'processed'     : processed,
    }


# ── Kamus kata benih toxic (domain knowledge) ─────────────────────

TOXIC_SEED = {
    # Penghinaan kecerdasan/kemampuan
    'goblok','goblo','bodoh','tolol','idiot','bego','dungu','pandir',
    'tolol','payah','jelek','buruk','burik',
    # Kata kasar / umpatan
    'anjing','anjay','anjir','anjer','anying','babi','bangsat','kampret',
    'bajingan','brengsek','keparat','sialan','bajingan','busuk',
    'sampah','tai','tahi','laknat','terkutuk','asu','asw',
    # Ancaman fisik
    'mati','bunuh','gebuk','pukul','tonjok','tampar','hajar','siksa',
    # Ujaran kebencian / hoaks
    'kafir','sesat','fitnah','bohong','dusta','tipu','caci','maki','hina',
    # Pasca-stemming Sastrawi (sebagian mungkin berubah bentuk)
    'goblo','dung','brengs','bajing',
}

def _influence_level(w: float) -> str:
    if w >= 0.15: return 'Tinggi'
    if w >= 0.07: return 'Sedang'
    return 'Rendah'

def _category(word: str) -> str:
    penghinaan     = {'goblok','goblo','bodoh','tolol','idiot','bego','dungu',
                      'pandir','payah','jelek','buruk','burik','dungu','dodol'}
    kata_kasar     = {'anjing','anjay','anjir','anjer','anying','babi','bangsat',
                      'kampret','bajingan','brengsek','keparat','sialan','busuk',
                      'sampah','tai','tahi','laknat','terkutuk','asu','asw','brengs'}
    ancaman        = {'mati','bunuh','gebuk','pukul','tonjok','tampar','hajar','siksa'}
    ujaran_benci   = {'kafir','sesat','fitnah','bohong','dusta','tipu',
                      'caci','maki','hina'}
    if word in penghinaan:   return 'Penghinaan'
    if word in kata_kasar:   return 'Kata Kasar'
    if word in ancaman:      return 'Ancaman'
    if word in ujaran_benci: return 'Ujaran Kebencian'
    return 'Konten Negatif'


def analyze_toxic_words(text: str) -> dict:
    """
    Identifikasi kata-kata yang paling berpengaruh pada prediksi.

    Returns
    -------
    dict:
        toxic_words : list[dict]  – kata yang terindikasi toxic
        all_tokens  : list[dict]  – semua token dengan bobot TF-IDF (top-30)
        steps       : dict        – hasil setiap tahap preprocessing
    """
    tfidf  = get_tfidf()
    steps  = pipeline_steps(text)
    tokens = steps['stemming']
    processed = steps['final']

    if not processed.strip():
        return {'toxic_words': [], 'all_tokens': [], 'steps': steps}

    vec        = tfidf.transform([processed])
    feat_names = tfidf.get_feature_names_out()
    feat_idx   = {name: i for i, name in enumerate(feat_names)}

    # Bobot TF-IDF setiap token
    word_weights = {}
    for tok in tokens:
        if tok in feat_idx:
            w = float(vec[0, feat_idx[tok]])
            if w > 0:
                word_weights[tok] = w

    # Pilah kata toxic
    toxic_found = []
    for word, weight in sorted(word_weights.items(), key=lambda x: -x[1]):
        if word in TOXIC_SEED or weight >= 0.12:
            toxic_found.append({
                'word'     : word,
                'weight'   : round(weight, 4),
                'influence': _influence_level(weight),
                'category' : _category(word) if word in TOXIC_SEED else 'Konten Negatif',
                'is_seed'  : word in TOXIC_SEED,
            })

    # Semua token berbobot (untuk chart)
    all_tokens = [
        {'word': w, 'weight': round(wt, 4)}
        for w, wt in sorted(word_weights.items(), key=lambda x: -x[1])
    ][:30]

    return {
        'toxic_words': toxic_found,
        'all_tokens' : all_tokens,
        'steps'      : steps,
    }
