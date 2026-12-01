# Sistem Triase Keluhan Pelanggan Otomatis

Tugas Akhir Project-Based Learning (PjBL), Mata Kuliah Natural Language Processing (NLP), Program Studi Sistem Informasi.

Prototipe sistem berbasis web (Streamlit) yang membaca teks tiket keluhan pelanggan e-commerce (Shopee), lalu menghasilkan secara otomatis:

- **Kategori Keluhan** (5 kategori utama: *Akun, Pembayaran, Pengiriman, Teknis Aplikasi, Produk dan Promo*)
- **Sentimen** (Positif / Netral / Negatif, dengan koreksi berbasis konteks masalah & rating)
- **Tingkat Urgensi** (`Tinggi` / `Menengah` / `Rendah`) beserta **Target SLA** dan **Divisi Eskalasi**
- **Kata Pemicu** & **Confidence Prediksi**

---

## Tim & Pembagian Peran

| Nama | Peran | Fokus | Branch |
|---|---|---|---|
| **Rizma** | Ketua & Analis Bisnis | Desain label, aturan bisnis & SLA (`business_logic.py`), UI/UX (`app.py`), analisis dampak bisnis, penggabungan laporan | `rizma` |
| **Ghina** | Data Scientist | Sampling 5.000 data, weak labeling, praproses teks (`preprocessing.py`), split dataset, evaluasi performa | `ghina` |
| **Ferry** | AI Engineer | Pemodelan klasifikasi kategori & sentimen (`src/train.py`, `models/triase.joblib`), optimasi pipeline ML | `ferry` |

---

## Data

- **Sumber:** Dataset Kaggle *Shopee App Reviews from Google Play Store* (Ahmad Selo Abadi), ulasan aplikasi Shopee Indonesia. Data mentah 85.500 ulasan; setelah ulasan kurang dari 15 karakter dan duplikat dibuang, tersisa **85.329 ulasan**.
- **Sampel Model Kategori:** **5.000 ulasan** (1.000 per kategori), dibagi secara stratified menjadi **70% Train**, **15% Validation**, dan **15% Test**:

| File | Isi | Ukuran |
|---|---|---|
| `data/dataset_train_3500.csv` | Data latih (*training set*) | 3.500 |
| `data/dataset_val_750.csv` | Data validasi (*validation set*) | 750 |
| `data/dataset_test_750.csv` | Data uji (*test set*) | 750 |

- **Sampel Model Sentimen:** 5.000 ulasan yang sama dengan model kategori (3.500 latih, 750 validasi, 750 uji). Label diturunkan dari rating bintang, sehingga jumlah per kelas tidak seimbang (data uji: 372 Negatif, 109 Netral, 269 Positif).

**Catatan Penting:**
- Seluruh proses pembagian data dan pelatihan model menggunakan seed tetap (`random_state=42`) agar hasil dapat direproduksi secara konsisten.
- Label kategori dibuat dengan *weak labeling* (aturan kata kunci berurutan); ulasan berkategori `Lainnya` dikeluarkan. Label sentimen berasal dari rating (1-2 Negatif, 3 Netral, 4-5 Positif).
- **Keterbatasan:** karena label kategori dibuat oleh aturan otomatis, skor evaluasi kategori mengukur kecocokan model dengan aturan tersebut, bukan dengan penilaian manusia.
- Berkas `assets/hasil_evaluasi_datascientist.png` berisi grafik eksperimen Linear SVM di notebook, bukan hasil model yang dipakai aplikasi.

---

## Arsitektur & Pipeline Sistem
```text
Teks Keluhan (+ Rating Opsional)
       │
       ├──► preprocessing.py ──► models/triase.joblib (TF-IDF + Logistic Regression)
       │                               ├──► Kategori Keluhan + Confidence
       │                               └──► Sentimen Awal
       │
       └──► Pembersihan Ringan (Utuh) ──► business_logic.py (urgensi())
                                               ├──► Deteksi Kata Pemicu Risiko
                                               ├──► Tingkat Urgensi (Tinggi / Menengah / Rendah)
                                               ├──► Target SLA (< 15 Menit / < 2 Jam / < 24 Jam)
                                               ├──► Divisi Eskalasi
                                               └──► Koreksi Sentimen (Post-Processing)
```

- **Praproses:** huruf kecil, hapus URL/simbol/tanda baca/emoji, ringkas karakter berulang (misal "lamaaa" menjadi "lama"), dan normalisasi kata tidak baku dengan kamus slang (misal "gk" menjadi "tidak")
- **Pembanding Awal (Eksperimen):** Evaluasi dan seleksi otomatis 10 kandidat pipeline (kombinasi TF-IDF n-gram `(1, 2)` dengan Logistic Regression dan LinearSVC / SVM pada berbagai parameter `C`) menggunakan metrik Macro-F1 pada data validasi (`src/train.py`)
- **Model Kategori:** pipeline terpilih di `models/triase.joblib`: TF-IDF unigram + bigram (maks. 10.000 fitur, sublinear TF) dengan Logistic Regression (C=5), input teks hasil `preprocessing.py`, untuk 5 kelas kategori.
- **Model Sentimen:** pipeline terpisah di berkas yang sama, Logistic Regression (C=2), untuk 3 kelas (`Negatif`, `Netral`, `Positif`). Hasilnya dikoreksi di `app.py` berdasarkan kata pemicu masalah, rating pelanggan, dan kata kunci saran/pertanyaan.
- **Urgensi:** fungsi aturan bisnis `urgensi(kategori, sentimen, text_clean, rating)` pada `business_logic.py` menentukan Tingkat Urgensi (`Tinggi`, `Menengah`, `Rendah`), Target SLA, dan Divisi Eskalasi. Target SLA merupakan asumsi operasional proyek ini.

## Hasil Evaluasi
Model aplikasi pada `data/dataset_test_750.csv` (sentimen diukur sebelum koreksi di `app.py`):

| Tugas | Model | Akurasi | Macro-F1 |
|---|---|---|---|
| Kategori | Logistic Regression (C=5) | 0,784 | 0,784 |
| Sentimen | Logistic Regression (C=2) | 0,709 | 0,608 |

Kelas `Netral` paling lemah (F1 0,27). Model belum diuji pada tiket CS asli.

## Struktur Repositori
```text
NLP-triase-keluhan/
├── .streamlit/
│   └── config.toml                     # Konfigurasi tema tampilan Streamlit
├── assets/
│   └── hasil_evaluasi_datascientist.png # Grafik evaluasi model dari Data Scientist
├── data/
│   ├── dataset_train_3500.csv          # Data latih (3.500 baris)
│   ├── dataset_val_750.csv             # Data validasi (750 baris)
│   └── dataset_test_750.csv            # Data uji (750 baris)
├── models/
│   └── triase.joblib                   # Pipeline model aktif (TF-IDF + Logistic Regression)
├── notebooks/
│   └── NLP_triase_keluhan.ipynb        # Eksplorasi data, praproses, dan eksperimen model
├── src/
│   └── train.py                        # Skrip pelatihan model untuk menghasilkan triase.joblib
├── app.py                              # Aplikasi utama Streamlit
├── business_logic.py                   # Aturan bisnis urgensi, SLA, dan divisi eskalasi
├── preprocessing.py                    # Modul praproses teks Bahasa Indonesia
├── requirements.txt                    # Daftar dependensi Python
└── README.md
```

## Live Demo

### Akses Online (Live Demo)
Prototipe aplikasi telah di-deploy dan dapat diakses langsung melalui tautan berikut:
- **URL Aplikasi:** https://nlp-triase-keluhan-cs-ecommerce.streamlit.app/