# Analisis Sentimen Berbasis Aspek (ABSA) terhadap Kecelakaan KRL Bekasi Timur Menggunakan IndoBERT

Proyek tugas akhir (skripsi) S1 Teknik Informatika, Universitas Dian Nuswantoro. Penelitian ini menganalisis opini publik di Twitter/X mengenai kecelakaan kereta di Bekasi Timur pada 2026, dengan memisahkan **sentimen** dan **aspek (faktor kecelakaan)** yang dibicarakan, dari sudut pandang kepentingan institusional PT Kereta Api Indonesia (KAI). Model yang dipakai adalah IndoBERT yang di-fine-tune untuk dua tugas klasifikasi.

Status: skripsi telah dipertahankan pada sidang 30 Juli 2026.

## Ringkasan

| | |
|---|---|
| Pertanyaan | Aspek apa yang paling banyak disorot publik, dan bagaimana sentimennya? |
| Data | Tweet berbahasa Indonesia, 27 April - 11 Mei 2026 |
| Anotasi | Manual, sekitar 2.100 baris, dua label (sentimen dan aspek) oleh dua annotator |
| Kesepakatan annotator | Cohen's Kappa di atas 0,8 untuk kedua jenis label |
| Model | Dua model `indobert-base-p2` terpisah (sentimen dan aspek) |
| Hasil pada data uji | Sentimen: akurasi 0,8571, F1 macro 0,8108. Aspek: akurasi 0,7222, F1 macro 0,7041 |
| Alat | Python, Playwright, Hugging Face Transformers, scikit-learn, Google Colab |

## Latar belakang dan tujuan

Kecelakaan transportasi publik memicu diskusi luas di media sosial. Memahami sentimen secara umum belum cukup bagi operator: yang dibutuhkan adalah gambaran **topik apa** yang memicu reaksi publik. Penelitian ini membangun klasifikasi dua label untuk menjawab kebutuhan itu, dan menyusun hasilnya sebagai dasar rekomendasi bagi KAI.

Tujuan:
1. Mengumpulkan dan menganotasi tweet terkait kecelakaan dengan skema label ganda.
2. Melatih dan mengevaluasi model IndoBERT untuk klasifikasi sentimen dan aspek.
3. Menganalisis sebaran sentimen dan aspek sebagai bahan rekomendasi.

## Data

- **Sumber:** Twitter/X, tweet berbahasa Indonesia, periode 27 April - 11 Mei 2026.
- **Pengumpulan:** thread dicari secara manual dengan kata kunci (misalnya *kecelakaan krl*, *argo bromo*, *dirut kai*, *bobby rasyidin*), lalu tweet pada thread tersebut diambil otomatis dengan Playwright.
- **Pemrosesan:** sekitar 2.650 tweet diproses; sekitar 2.100 baris dianotasi manual.
- **Label sentimen:** `negatif`, `netral`, `positif`.
- **Label aspek (faktor kecelakaan):** `prasarana`, `sarana`, `sdm_operator`, `faktor_eksternal`, `kebijakan`.
- **Data untuk pelatihan:** baris dengan label aspek `tidak_relevan` atau label di luar daftar di atas tidak dipakai, dan teks hasil preprocessing yang lebih pendek dari 3 karakter dibuang. Kedua model dilatih pada **himpunan data yang sama**, sekitar 836 baris.
- **Distribusi kelas:** timpang. Pada data uji sentimen, 85 dari 126 baris (67,5%) negatif; pada data uji aspek, kelas terbesar adalah `faktor_eksternal` (41 dari 126, 32,5%) dan terkecil `sarana` (13 dari 126, 10,3%). Pembagian bersifat stratified, sehingga proporsi ini mendekati sebaran dataset.

> **Data tweet tidak disertakan di repository ini.** Alasannya ketentuan platform dan privasi pengguna. Jika diperlukan contoh, hanya baris yang sudah dianonimkan yang disimpan di `contoh_data/` ([isi atau hapus bagian ini]).

## Metode

1. **Pengumpulan data:** identifikasi thread dengan kata kunci, lalu scraping otomatis (`scraping_twitter.py`).
2. **Penyaringan dan deduplikasi:** membuang tweet tidak relevan dan duplikat.
3. **Anotasi manual:** dua label per tweet oleh dua annotator, lalu dihitung Cohen's Kappa.
4. **Preprocessing** (`preprocessing.py`): pembersihan (awalan RT, URL, mention, simbol hashtag, emoji), normalisasi karakter berulang, normalisasi kata dengan kamus kustom 153 entri (kata tidak baku, singkatan, slang), lalu huruf kecil dan perapian spasi. **Stemming dan stopword removal tidak dilakukan**, karena model berbasis transformer menangani morfologi bahasa secara internal.
5. **Pemodelan** (`finetuning_indobert.py`): fine-tuning dua model `indobert-base-p2` (IndoNLU, Wilie dkk., 2020) secara terpisah, dengan pembobotan kelas (*class weights*, mode `balanced`) pada fungsi loss untuk menangani ketidakseimbangan kelas. Dua model dipakai, bukan satu model multi-tugas, karena keterbatasan sumber daya Google Colab. Skrip `absa_kai_indobert_v2.py` memuat versi dengan pencarian hyperparameter bertingkat.
6. **Evaluasi:** F1 macro dipakai untuk memilih model terbaik dan untuk early stopping, dilaporkan bersama akurasi, F1 weighted, presisi, recall, dan confusion matrix per kelas.
7. **Visualisasi** (`visualisasi_bab4.py`): grafik analisis dataset dan evaluasi model untuk Bab 4.

### Konfigurasi pelatihan

| Parameter | Nilai |
|---|---|
| Model dasar | `indobenchmark/indobert-base-p2` |
| Panjang maksimum token | 128 |
| Epoch maksimum | 5, dengan early stopping (patience 2) |
| Batch size | 16 |
| Learning rate | 2e-5 |
| Weight decay | 0,01 |
| Warmup | 100 langkah |
| Presisi campuran (fp16) | aktif bila GPU tersedia |
| Seed | 42 |

### Pembagian data

Pembagian *stratified* 70/15/15 (latih, validasi, uji) dengan seed 42. Pada tiap model, sekitar 836 data dibagi menjadi 585 latih, 125 validasi, dan 126 uji.

## Hasil

Evaluasi pada data uji (126 baris, satu kali pembagian).

### Model sentimen

| Kelas | Presisi | Recall | F1 | Jumlah data uji |
|---|---|---|---|---|
| negatif | 0,8632 | 0,9647 | 0,9111 | 85 |
| netral | 0,8182 | 0,5806 | 0,6792 | 31 |
| positif | 0,8889 | 0,8000 | 0,8421 | 10 |
| **Akurasi / F1 macro / F1 weighted** | | | **0,8571 / 0,8108 / 0,8486** | 126 |

### Model aspek

| Kelas | Presisi | Recall | F1 | Jumlah data uji |
|---|---|---|---|---|
| prasarana | 0,7778 | 0,7500 | 0,7636 | 28 |
| sarana | 0,6667 | 0,7692 | 0,7143 | 13 |
| sdm_operator | 0,5714 | 0,5714 | 0,5714 | 14 |
| faktor_eksternal | 0,9062 | 0,7073 | 0,7945 | 41 |
| kebijakan | 0,6053 | 0,7667 | 0,6765 | 30 |
| **Akurasi / F1 macro / F1 weighted** | | | **0,7222 / 0,7041 / 0,7265** | 126 |

### Temuan evaluasi

- **Sentimen:** model paling baik pada kelas negatif (F1 0,9111). Kelas netral paling lemah (recall 0,5806): 12 dari 31 data netral diprediksi negatif. Kelas positif tampak baik (F1 0,8421), tetapi hanya berisi 10 data uji, sehingga angkanya rapuh.
- **Aspek:** `faktor_eksternal` dikenali paling baik (presisi 0,9062), sedangkan `sdm_operator` paling sulit (F1 0,5714). Kesalahan yang menonjol: 8 data `faktor_eksternal` dan 5 data `prasarana` diprediksi sebagai `kebijakan`.
- Dengan data uji sekecil ini, selisih beberapa persen antar kelas mudah berubah dengan pembagian data yang berbeda.

Grafik analisis dataset dan evaluasi model ada di folder `figures/`.

![Performa per kelas](figures/B3_f1_per_kelas.png)

## Batasan

- **Ukuran data kecil.** Sekitar 836 data per model, dengan sebaran kelas yang timpang, sehingga performa pada kelas minoritas tidak stabil.
- **Satu kali pembagian data.** Hasil berasal dari satu pembagian latih/validasi/uji, tanpa validasi silang.
- **Satu platform dan periode pendek.** Hasil tidak mewakili seluruh publik, dan tidak semua pengguna media sosial berpendapat di Twitter/X.
- **Bias seleksi.** Tweet dipilih lewat kata kunci dan thread tertentu, sehingga percakapan di luar kata kunci tidak terjangkau.
- **Label manual.** Walau Cohen's Kappa tinggi, anotasi tetap melibatkan penilaian subjektif.
- **Hasil bersifat deskriptif.** Analisis menunjukkan apa yang dibicarakan, bukan penyebab kecelakaan.

## Struktur repository

```
.
├── README.md
├── requirements.txt
├── .gitignore
├── config.py                  # path, label, warna, dan konstanta bersama
├── data_utils.py              # memuat, menyaring, dan membagi data
├── scraping_twitter.py        # pengambilan tweet (Playwright)
├── preprocessing.py           # pembersihan dan normalisasi teks
├── finetuning_indobert.py     # fine-tuning dua model IndoBERT
├── absa_kai_indobert_v2.py    # versi dengan pencarian hyperparameter bertingkat
├── visualisasi_bab4.py        # pembuatan grafik Bab 4
├── laporan_sentimen.json      # hasil evaluasi model sentimen
├── laporan_aspek.json         # hasil evaluasi model aspek
├── figures/                   # gambar hasil visualisasi
└── contoh_data/               # opsional, hanya data yang sudah dianonimkan
```

Folder `data/` (dataset anotasi) dan `output/` (model dan checkpoint) dikecualikan oleh `.gitignore`. Bobot model disimpan di [tautan Google Drive atau Hugging Face].

## Cara menjalankan ulang

1. Pasang PyTorch sesuai GPU-mu, lalu `pip install -r requirements.txt`.
2. Letakkan file anotasi di `data/dataset_anotasi_ABSA_abel.xlsx` (sheet `Anotasi`, header di baris ke-2). Lokasi dan nama file diatur di `config.py` atau lewat variabel lingkungan (`ABSA_DATA_DIR`, `ABSA_OUTPUT_DIR`, `ABSA_FIGURES_DIR`, `ABSA_LAPORAN_DIR`).
3. Jalankan berurutan:
   ```
   python preprocessing.py
   python finetuning_indobert.py            # atau --task sentimen / --task aspek
   python visualisasi_bab4.py
   ```
4. Salin `laporan_sentimen.json` dan `laporan_aspek.json` dari folder `output/` ke folder utama sebelum menjalankan `visualisasi_bab4.py`. Bila file itu tidak ada, skrip memakai nilai cadangan yang tercatat di dalamnya.
5. Di Google Colab, Google Drive di-mount otomatis dan model disimpan di `MyDrive/ABSA_KAI_2026`.

Catatan keamanan: skrip scraping tidak boleh memuat kredensial akun. Bila diperlukan, simpan di variabel lingkungan.

## Etika dan penggunaan data

Data berasal dari tweet publik. Identitas pengguna tidak dipublikasikan di repository ini, dan analisis dilakukan pada tingkat agregat. Pengguna ulang wajib mengikuti ketentuan layanan platform.

## Referensi

- Wilie, B. dkk. (2020). *IndoNLU: Benchmark and Resources for Evaluating Indonesian Natural Language Understanding.* AACL-IJCNLP 2020.

## Penulis

[Nama]. S1 Teknik Informatika, Universitas Dian Nuswantoro. [Email / LinkedIn]
