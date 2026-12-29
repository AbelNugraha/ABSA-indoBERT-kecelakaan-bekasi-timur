"""Fungsi bantu untuk memuat, menyaring, dan membagi data anotasi.

Dipakai bersama oleh `finetuning_indobert.py` dan `visualisasi_bab4.py`, agar
aturan penyaringan data dan pembagian train/validation/test sama persis di
kedua skrip. Modul ini tidak membutuhkan PyTorch.
"""

import pandas as pd
from sklearn.model_selection import train_test_split

from config import (
    ASPEK2ID,
    BARIS_HEADER_PANDAS,
    FILE_ANOTASI_CLEAN,
    LABEL_ASPEK,
    LABEL_SENTIMEN,
    MIN_PANJANG_TEKS,
    SEED,
    SENTIMEN2ID,
    SHEET_ANOTASI,
)

KOLOM_TEKS = "preprocessed_text"
KOLOM_SENTIMEN = "sentimen_final"
KOLOM_ASPEK = "aspek_final"


def muat_dataset_beranotasi(path=FILE_ANOTASI_CLEAN):
    """Membaca file anotasi hasil preprocessing dan menyeragamkan nama kolom.

    Kolom `sentimen_a1.1` dan `aspek_a1.1` (label annotator 1) diubah menjadi
    `sentimen_final` dan `aspek_final` bila kolom final belum ada. Isi ketiga
    kolom teks/label dirapikan menjadi huruf kecil tanpa spasi berlebih.
    """
    df = pd.read_excel(path, sheet_name=SHEET_ANOTASI, header=BARIS_HEADER_PANDAS)

    rename = {}
    if KOLOM_SENTIMEN not in df.columns and "sentimen_a1.1" in df.columns:
        rename["sentimen_a1.1"] = KOLOM_SENTIMEN
    if KOLOM_ASPEK not in df.columns and "aspek_a1.1" in df.columns:
        rename["aspek_a1.1"] = KOLOM_ASPEK
    df = df.rename(columns=rename)

    for kolom in (KOLOM_SENTIMEN, KOLOM_ASPEK, KOLOM_TEKS):
        if kolom in df.columns:
            df[kolom] = df[kolom].astype(str).str.strip().str.lower()
    return df


def filter_berlabel(df, panjang_min=None):
    """Menyisakan baris dengan label sentimen dan aspek yang valid.

    Baris berlabel aspek `tidak_relevan` (atau label lain di luar daftar)
    ikut tersaring. Bila `panjang_min` diisi, teks hasil preprocessing yang
    lebih pendek dari nilai itu juga dibuang.
    """
    mask = (df[KOLOM_SENTIMEN].isin(LABEL_SENTIMEN)
            & df[KOLOM_ASPEK].isin(LABEL_ASPEK))
    if panjang_min:
        mask &= df[KOLOM_TEKS].str.len() >= panjang_min
    return df[mask].copy()


def siapkan_data_model(df):
    """Data untuk pelatihan: label valid dan teks tidak terlalu pendek.

    Kedua model (sentimen dan aspek) dilatih pada himpunan baris yang sama.
    """
    return filter_berlabel(df, MIN_PANJANG_TEKS)


def tambah_label_numerik(data, kolom_label, label2id):
    """Menambah kolom `label` berisi id numerik dari kolom label teks."""
    data = data.copy()
    data["label"] = data[kolom_label].map(label2id)
    return data


def dataset_sentimen(data):
    return tambah_label_numerik(data, KOLOM_SENTIMEN, SENTIMEN2ID)


def dataset_aspek(data):
    return tambah_label_numerik(data, KOLOM_ASPEK, ASPEK2ID)


def split_data(texts, labels, test_size=0.15, val_size=0.15,
               random_state=SEED, verbose=True):
    """Pembagian stratified train/validation/test (default 70/15/15).

    Langkah 1: pisahkan data latih (70%) dari sisa (validation + test, 30%).
    Langkah 2: bagi sisa itu menjadi validation dan test dengan porsi sama.
    """
    X_train, X_temp, y_train, y_temp = train_test_split(
        texts, labels,
        test_size=test_size + val_size,
        stratify=labels,
        random_state=random_state,
    )

    val_ratio = val_size / (test_size + val_size)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp,
        test_size=1 - val_ratio,
        stratify=y_temp,
        random_state=random_state,
    )

    if verbose:
        total = len(texts)
        print(f"  Train : {len(X_train)} ({len(X_train) / total * 100:.1f}%)")
        print(f"  Val   : {len(X_val)} ({len(X_val) / total * 100:.1f}%)")
        print(f"  Test  : {len(X_test)} ({len(X_test) / total * 100:.1f}%)")

    return X_train, X_val, X_test, y_train, y_val, y_test


def distribusi_train(df_task, id2label):
    """Jumlah data latih per kelas, dihitung dengan pembagian yang sama
    seperti saat pelatihan. Hasilnya `pandas.Series` berindeks nama kelas,
    terurut dari yang terbanyak."""
    _, _, _, y_train, _, _ = split_data(
        df_task[KOLOM_TEKS].tolist(),
        df_task["label"].tolist(),
        verbose=False,
    )
    hitung = pd.Series(y_train).value_counts().sort_values(ascending=False)
    hitung.index = [id2label[i] for i in hitung.index]
    return hitung
