"""Latih model kategori dan sentimen (TF-IDF + Logistic Regression / Linear SVM).

Jalankan dari mana saja:  python src/train.py
Keluaran: models/triase.joblib dan skor di terminal.

Parameter dipilih lewat Macro-F1 pada data validasi. Data uji hanya dipakai sekali di akhir.
Catatan: label kategori berasal dari weak labeling (aturan kata kunci), jadi skor mengukur
kecocokan model dengan aturan tersebut, bukan dengan label manual.
"""
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parent.parent
SEED = 42


def muat(nama):
    df = pd.read_csv(ROOT / "data" / f"dataset_{nama}.csv").dropna(subset=["clean_text"])
    # Sentimen diturunkan dari rating, aturan yang sama dengan notebook.
    df["sentimen"] = pd.cut(df["score"], [0, 2, 3, 5], labels=["Negatif", "Netral", "Positif"]).astype(str)
    return df


def latih(train, val, label):
    kandidat = [
        make_pipeline(TfidfVectorizer(ngram_range=(1, 2), max_features=10000, sublinear_tf=True), model)
        for C in (0.1, 0.3, 1, 2, 5)
        for model in (
            LogisticRegression(C=C, max_iter=1000, class_weight="balanced", random_state=SEED),
            LinearSVC(C=C, class_weight="balanced", random_state=SEED),
        )
    ]
    for model in kandidat:
        model.fit(train["clean_text"], train[label])
    return max(kandidat, key=lambda m: f1_score(val[label], m.predict(val["clean_text"]), average="macro"))


def main():
    train, val, test = muat("train_3500"), muat("val_750"), muat("test_750")
    assert not set(train["reviewId"]) & set(val["reviewId"]) | set(train["reviewId"]) & set(test["reviewId"]), \
        "Kebocoran data: reviewId latih muncul di val/test"

    hasil = {}
    for label in ("kategori", "sentimen"):
        model = latih(train, val, label)
        pred = model.predict(test["clean_text"])
        print(f"\n=== {label.upper()}: {model[-1]} ===")
        print(classification_report(test[label], pred, digits=4))
        print("Confusion matrix (baris = aktual, kolom = prediksi):")
        print(pd.DataFrame(confusion_matrix(test[label], pred, labels=model.classes_),
                           index=model.classes_, columns=model.classes_))
        hasil[label] = model

    tujuan = ROOT / "models" / "triase.joblib"
    tujuan.parent.mkdir(exist_ok=True)
    joblib.dump(hasil, tujuan)
    # Cek: model yang dimuat ulang memberi prediksi yang sama.
    ulang = joblib.load(tujuan)
    for label, model in hasil.items():
        assert list(ulang[label].predict(test["clean_text"])) == list(model.predict(test["clean_text"]))
    print(f"\nModel tersimpan: {tujuan}")


if __name__ == "__main__":
    main()
