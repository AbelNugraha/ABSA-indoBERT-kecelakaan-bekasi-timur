"""Konfigurasi bersama untuk seluruh skrip proyek ABSA KRL Bekasi Timur.

Satu tempat untuk path, nama file, daftar label, warna grafik, dan konstanta
model, supaya tidak ada nilai yang terduplikasi di tiap skrip.

Lokasi folder dapat diubah lewat variabel lingkungan tanpa mengedit kode:
    ABSA_DATA_DIR, ABSA_OUTPUT_DIR, ABSA_FIGURES_DIR, ABSA_LAPORAN_DIR
"""

import os
from pathlib import Path

# =============================================================================
# FOLDER
# =============================================================================

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = Path(os.environ.get("ABSA_DATA_DIR", BASE_DIR / "data"))
OUTPUT_DIR = Path(os.environ.get("ABSA_OUTPUT_DIR", BASE_DIR / "output"))
FIGURES_DIR = Path(os.environ.get("ABSA_FIGURES_DIR", BASE_DIR / "figures"))
LAPORAN_DIR = Path(os.environ.get("ABSA_LAPORAN_DIR", BASE_DIR))

# Lokasi penyimpanan model bila skrip dijalankan di Google Colab
COLAB_OUTPUT_DIR = Path("/content/drive/MyDrive/ABSA_KAI_2026")

# =============================================================================
# FILE DATA ANOTASI (tidak disertakan di repository)
# =============================================================================

FILE_ANOTASI_RAW = DATA_DIR / "dataset_anotasi_ABSA_abel.xlsx"
FILE_ANOTASI_CLEAN = DATA_DIR / "dataset_anotasi_ABSA_abel_clean.xlsx"

SHEET_ANOTASI = "Anotasi"
BARIS_HEADER_PANDAS = 1    # header ada di baris ke-2 Excel (indeks 1 di pandas)

# =============================================================================
# LABEL
# =============================================================================

LABEL_SENTIMEN = ["negatif", "netral", "positif"]
LABEL_ASPEK = ["prasarana", "sarana", "sdm_operator",
               "faktor_eksternal", "kebijakan"]

SENTIMEN2ID = {label: i for i, label in enumerate(LABEL_SENTIMEN)}
ID2SENTIMEN = {i: label for label, i in SENTIMEN2ID.items()}

ASPEK2ID = {label: i for i, label in enumerate(LABEL_ASPEK)}
ID2ASPEK = {i: label for label, i in ASPEK2ID.items()}

NAMA_TAMPIL_ASPEK = {
    "prasarana":        "Prasarana",
    "sarana":           "Sarana",
    "sdm_operator":     "SDM Operator",
    "faktor_eksternal": "Faktor Eksternal",
    "kebijakan":        "Kebijakan",
    "tidak_relevan":    "Tidak Relevan",
}

# =============================================================================
# WARNA GRAFIK
# =============================================================================

WARNA_SENTIMEN = {
    "negatif": "#E74C3C",
    "netral":  "#95A5A6",
    "positif": "#2ECC71",
}

WARNA_ASPEK = {
    "prasarana":        "#2E86AB",
    "sarana":           "#A23B72",
    "sdm_operator":     "#F18F01",
    "faktor_eksternal": "#C73E1D",
    "kebijakan":        "#3B1F2B",
}

# =============================================================================
# MODEL DAN DATA
# =============================================================================

MODEL_NAME = "indobenchmark/indobert-base-p2"
SEED = 42
MIN_PANJANG_TEKS = 3    # teks hasil preprocessing yang lebih pendek dibuang
