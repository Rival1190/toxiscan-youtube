"""
train_model.py
Script pelatihan model Klasifikasi Komentar Toxic
Algoritma   : Multinomial Naive Bayes
Fitur       : TF-IDF (max_features=15000, ngram_range=(1,2), sublinear_tf=True)
Dataset     : DSPreprocessing_Youtube_fix.csv (65.343 komentar YouTube)
Peneliti    : Rival Maliyanto – 23.11.5559 – S1 Informatika AMIKOM Yogyakarta
"""

import os, sys, re, pickle, json
import pandas as pd
import numpy as np
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, precision_score,
                             recall_score, f1_score, confusion_matrix,
                             classification_report)
import nltk
nltk.download('stopwords', quiet=True)
nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)

# ──────────────────────────────────────────────
# 1. KAMUS NORMALISASI (kata gaul → baku)
# ──────────────────────────────────────────────
NORM_DICT = {
    "gak":"tidak","gk":"tidak","ga":"tidak","nggak":"tidak","ngga":"tidak",
    "gakk":"tidak","tak":"tidak","tdk":"tidak","g":"tidak",
    "yg":"yang","yng":"yang","dg":"dengan","dgn":"dengan","dlm":"dalam",
    "utk":"untuk","tuk":"untuk","buat":"untuk","krn":"karena","karna":"karena",
    "krna":"karena","blm":"belum","sdh":"sudah","udah":"sudah","udh":"sudah",
    "lg":"lagi","lgi":"lagi","sm":"sama","jg":"juga","juga":"juga",
    "tp":"tapi","tpi":"tapi","ttg":"tentang","bgt":"banget","bngt":"banget",
    "banget":"banget","skrg":"sekarang","sekarang":"sekarang","org":"orang",
    "orng":"orang","klo":"kalau","kalo":"kalau","klau":"kalau","klu":"kalau",
    "dr":"dari","drpd":"daripada","ke":"ke","pd":"pada","spy":"supaya",
    "biar":"supaya","aja":"saja","doang":"saja","dah":"sudah","deh":"saja",
    "dong":"dong","sih":"sih","nih":"ini","tuh":"itu","gue":"saya",
    "gw":"saya","gua":"saya","aku":"saya","lo":"kamu","lu":"kamu","elo":"kamu",
    "loe":"kamu","ente":"kamu","kamu":"kamu","u":"kamu","emg":"memang",
    "emang":"memang","memang":"memang","msh":"masih","masi":"masih",
    "bkn":"bukan","bukan":"bukan","bkn":"bukan","hrs":"harus","hrus":"harus",
    "kyk":"kayak","kayak":"seperti","sprti":"seperti","seperti":"seperti",
    "gmn":"gimana","gimana":"bagaimana","bgmn":"bagaimana","knp":"kenapa",
    "knpa":"kenapa","kenapa":"mengapa","napa":"mengapa","ngapain":"mengapa",
    "lbh":"lebih","lebih":"lebih","banyak":"banyak","bnyk":"banyak",
    "kerjaan":"pekerjaan","kerja":"bekerja","jd":"jadi","jdi":"jadi",
    "mk":"maka","mkanya":"makanya","makanya":"makanya","spt":"seperti",
    "sy":"saya","km":"kamu","kt":"kita","mrk":"mereka","dia":"dia",
    "dy":"dia","ny":"nya","nya":"nya","kita":"kita","kami":"kami",
    "hal":"hal","bisa":"bisa","bs":"bisa","bsa":"bisa","mau":"mau",
    "mo":"mau","ngga":"tidak","gada":"tidak ada","gaada":"tidak ada",
    "wkwk":"haha","wkwkwk":"haha","haha":"haha","hehe":"hehe","hihi":"haha",
    "lol":"haha","xD":"haha","xd":"haha","hahaha":"haha",
    "anjay":"anjing","anjer":"anjing","anjir":"anjing","anying":"anjing",
    "bego":"bodoh","gblk":"goblok","gbk":"goblok","tolol":"bodoh",
    "idiot":"bodoh","stnpd":"bodoh","bodo":"bodoh","dodol":"bodoh",
    "kampret":"bangsat","asu":"anjing","bajingan":"penjahat",
    "brengsek":"penjahat","kurang ajar":"tidak sopan",
}

# ──────────────────────────────────────────────
# 2. FUNGSI PREPROCESSING
# ──────────────────────────────────────────────
factory = StemmerFactory()
stemmer = factory.create_stemmer()
id_stopwords = set(stopwords.words('indonesian'))
# Tambahkan stopword custom (tidak hapus kata negatif penting)
EXTRA_STOP = {
    'ya','yaa','yaaa','iya','iyaa','wah','ah','oh','eh','ih','uh',
    'hm','hmm','em','nya','sih','deh','dong','nih','tuh','nah',
    'yuk','yok','lah','kah','pun','pula','kok','toh','lho','lha',
    'woy','woi','hei','hai','oi','hoii','halo','hallo',
    'hahaha','hihi','hehe','wkwk','wkwkwk','xd','lol',
    'br','gt','yg','dg','dgn','dr','pd','kr','sy','km','kt',
}
id_stopwords.update(EXTRA_STOP)

def clean_text(text: str) -> str:
    """Cleansing: hapus URL, mention, hashtag, HTML, angka, karakter khusus."""
    if not isinstance(text, str):
        return ""
    text = re.sub(r'http\S+|www\S+', ' ', text)          # URL
    text = re.sub(r'@\w+', ' ', text)                     # mention
    text = re.sub(r'#\w+', ' ', text)                     # hashtag
    text = re.sub(r'<[^>]+>', ' ', text)                  # HTML tag
    text = re.sub(r'\d+', ' ', text)                      # angka
    text = re.sub(r'[^\w\s]', ' ', text)                  # tanda baca
    text = re.sub(r'_', ' ', text)                        # underscore
    text = re.sub(r'\s+', ' ', text).strip()              # spasi ganda
    return text

def normalize(text: str) -> str:
    """Normalisasi kata gaul/singkatan ke bentuk baku."""
    tokens = text.split()
    return ' '.join(NORM_DICT.get(t, t) for t in tokens)

def remove_stopwords(tokens: list) -> list:
    return [t for t in tokens if t not in id_stopwords and len(t) > 1]

def stem_tokens(tokens: list) -> list:
    return [stemmer.stem(t) for t in tokens]

def full_pipeline(text: str) -> str:
    """Pipeline NLP lengkap: clean → casefold → normalize → tokenize → stopword → stem."""
    text = clean_text(text)
    text = text.lower()
    text = normalize(text)
    tokens = text.split()
    tokens = remove_stopwords(tokens)
    tokens = stem_tokens(tokens)
    return ' '.join(tokens)

# ──────────────────────────────────────────────
# 3. LOAD DATASET
# ──────────────────────────────────────────────
DATASET_PATH = os.path.join(os.path.dirname(__file__), '..', 'dataset',
                             'DSPreprocessing_Youtube_fix.csv')
print("📂 Membaca dataset...")
df = pd.read_csv(DATASET_PATH)
print(f"   Total: {len(df):,} baris | Kolom: {list(df.columns)}")

# Gunakan SymbolsRemoval sebagai input (sudah melalui preprocessing awal)
df = df[['SymbolsRemoval', 'Label']].dropna()
print(f"   Setelah drop null: {len(df):,} baris")
print(f"   Label 0 (Non-Toxic): {(df['Label']==0).sum():,}")
print(f"   Label 1 (Toxic)    : {(df['Label']==1).sum():,}")

# ──────────────────────────────────────────────
# 4. PREPROCESSING LANJUTAN (Normalisasi, Stopword, Stem)
# ──────────────────────────────────────────────
print("\n🔄 Preprocessing lanjutan (normalisasi, stopword removal, stemming)...")
print("   Ini membutuhkan beberapa menit untuk 65K data...")
df['processed'] = df['SymbolsRemoval'].apply(full_pipeline)
print("   ✅ Preprocessing selesai")
print(f"   Contoh: '{df['SymbolsRemoval'].iloc[0][:50]}' → '{df['processed'].iloc[0][:50]}'")

# ──────────────────────────────────────────────
# 5. SPLIT TRAIN / TEST (80:20)
# ──────────────────────────────────────────────
X = df['processed']
y = df['Label']
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"\n📊 Split data 80:20")
print(f"   Training : {len(X_train):,} | Test : {len(X_test):,}")

# ──────────────────────────────────────────────
# 6. TF-IDF VECTORIZER
# ──────────────────────────────────────────────
print("\n🔢 TF-IDF Vectorizer (max_features=15000, bigram, sublinear_tf=True)...")
tfidf = TfidfVectorizer(
    max_features=15000,
    ngram_range=(1, 2),
    sublinear_tf=True,
    min_df=2,
)
X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf  = tfidf.transform(X_test)
print(f"   Fitur TF-IDF: {X_train_tfidf.shape[1]:,}")

# ──────────────────────────────────────────────
# 7. TRAIN MULTINOMIAL NAIVE BAYES
# ──────────────────────────────────────────────
print("\n🤖 Melatih Multinomial Naive Bayes...")
model = MultinomialNB(alpha=0.1)
model.fit(X_train_tfidf, y_train)
print("   ✅ Model terlatih")

# ──────────────────────────────────────────────
# 8. EVALUASI MODEL
# ──────────────────────────────────────────────
y_pred = model.predict(X_test_tfidf)
acc  = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred, average='weighted', zero_division=0)
rec  = recall_score(y_test, y_pred, average='weighted', zero_division=0)
f1   = f1_score(y_test, y_pred, average='weighted', zero_division=0)
cm   = confusion_matrix(y_test, y_pred)

print(f"\n📈 HASIL EVALUASI MODEL")
print(f"   Accuracy  : {acc:.4f}  ({acc*100:.2f}%)")
print(f"   Precision : {prec:.4f} ({prec*100:.2f}%)")
print(f"   Recall    : {rec:.4f}  ({rec*100:.2f}%)")
print(f"   F1-Score  : {f1:.4f}  ({f1*100:.2f}%)")
print(f"\n   Confusion Matrix:\n{cm}")
print(f"\n   Classification Report:\n{classification_report(y_test, y_pred, target_names=['Non-Toxic','Toxic'])}")

# ──────────────────────────────────────────────
# 9. SIMPAN MODEL & ARTEFAK
# ──────────────────────────────────────────────
MODELS_DIR = os.path.join(os.path.dirname(__file__))
os.makedirs(MODELS_DIR, exist_ok=True)

metrics = {
    'accuracy' : round(float(acc),  4),
    'precision': round(float(prec), 4),
    'recall'   : round(float(rec),  4),
    'f1_score' : round(float(f1),   4),
    'confusion_matrix': cm.tolist(),
    'total_data'      : int(len(df)),
    'total_toxic'     : int((df['Label']==1).sum()),
    'total_non_toxic' : int((df['Label']==0).sum()),
    'train_size'      : int(len(X_train)),
    'test_size'       : int(len(X_test)),
    'tfidf_features'  : int(X_train_tfidf.shape[1]),
}

# Simpan pickle
with open(os.path.join(MODELS_DIR, 'model.pkl'),   'wb') as f: pickle.dump(model,  f)
with open(os.path.join(MODELS_DIR, 'tfidf.pkl'),   'wb') as f: pickle.dump(tfidf,  f)
with open(os.path.join(MODELS_DIR, 'metrics.pkl'), 'wb') as f: pickle.dump(metrics,f)

# Simpan norm_dict & stopwords untuk inference
with open(os.path.join(MODELS_DIR, 'norm_dict.pkl'),  'wb') as f: pickle.dump(NORM_DICT,     f)
with open(os.path.join(MODELS_DIR, 'stopwords.pkl'),  'wb') as f: pickle.dump(id_stopwords,  f)

print(f"\n✅ Model & artefak tersimpan di: {MODELS_DIR}")
print("   - model.pkl")
print("   - tfidf.pkl")
print("   - metrics.pkl")
print("   - norm_dict.pkl")
print("   - stopwords.pkl")
print("\n🎉 Training selesai!")
