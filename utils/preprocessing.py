"""
utils/preprocessing.py
Pipeline NLP: Cleansing → Case Folding → Normalisasi →
               Tokenizing → Stopword Removal → Stemming

Peneliti : Rival Maliyanto – 23.11.5559 – S1 Informatika AMIKOM Yogyakarta
"""

import re, os, pickle
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
import nltk
nltk.download('stopwords', quiet=True)

# ── Paths ────────────────────────────────────────────────────────
_MODELS_DIR = os.path.join(os.path.dirname(__file__), '..', 'models')

def _load_pkl(name):
    with open(os.path.join(_MODELS_DIR, name), 'rb') as f:
        return pickle.load(f)

# ── Singleton artefak ─────────────────────────────────────────────
NORM_DICT  = _load_pkl('norm_dict.pkl')
STOP_WORDS = _load_pkl('stopwords.pkl')

_factory = StemmerFactory()
_stemmer = _factory.create_stemmer()

# ── Tahapan pipeline ──────────────────────────────────────────────

def cleansing(text: str) -> str:
    """Hapus URL, mention, hashtag, HTML tag, angka, simbol, spasi ganda."""
    if not isinstance(text, str):
        return ""
    text = re.sub(r'http\S+|www\S+', ' ', text)
    text = re.sub(r'@\w+', ' ', text)
    text = re.sub(r'#\w+', ' ', text)
    text = re.sub(r'<[^>]+>', ' ', text)
    text = re.sub(r'\d+', ' ', text)
    text = re.sub(r'[^\w\s]', ' ', text)
    text = re.sub(r'_', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def case_folding(text: str) -> str:
    """Ubah seluruh huruf menjadi huruf kecil."""
    return text.lower()

def normalisasi(text: str) -> str:
    """Ganti kata gaul/singkatan ke bentuk baku menggunakan NORM_DICT."""
    return ' '.join(NORM_DICT.get(t, t) for t in text.split())

def tokenizing(text: str) -> list:
    """Pecah teks menjadi list token kata."""
    return text.split()

def stopword_removal(tokens: list) -> list:
    """Hapus stopword Indonesia dan token terlalu pendek."""
    return [t for t in tokens if t not in STOP_WORDS and len(t) > 1]

def stemming(tokens: list) -> list:
    """Kembalikan kata berimbuhan ke bentuk dasar (Sastrawi ECS)."""
    return [_stemmer.stem(t) for t in tokens]

def full_pipeline(text: str) -> str:
    """
    Pipeline lengkap sesuai BAB III:
    Cleansing → Case Folding → Normalisasi → Tokenizing
    → Stopword Removal → Stemming
    Mengembalikan string siap input ke TF-IDF.
    """
    text = cleansing(text)
    text = case_folding(text)
    text = normalisasi(text)
    tokens = tokenizing(text)
    tokens = stopword_removal(tokens)
    tokens = stemming(tokens)
    return ' '.join(tokens)

def pipeline_steps(text: str) -> dict:
    """
    Jalankan setiap tahap satu per satu dan kembalikan hasilnya
    sebagai dict untuk keperluan visualisasi step-by-step.
    """
    s1 = cleansing(text)
    s2 = case_folding(s1)
    s3 = normalisasi(s2)
    s4 = tokenizing(s3)
    s5 = stopword_removal(s4)
    s6 = stemming(s5)
    return {
        'original'        : text,
        'cleansing'       : s1,
        'case_folding'    : s2,
        'normalisasi'     : s3,
        'tokenizing'      : s4,
        'stopword_removal': s5,
        'stemming'        : s6,
        'final'           : ' '.join(s6),
    }
