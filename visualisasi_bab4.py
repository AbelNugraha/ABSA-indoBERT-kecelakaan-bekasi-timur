"""Visualisasi untuk Bab 4: hasil dataset, evaluasi model, dan temuan.

Bagian A : analisis dataset (A1-A4)
Bagian B : evaluasi model sentimen dan aspek (B1-B4)
Bagian C : jawaban rumusan masalah (C1)
Tambahan : perbandingan distribusi data vs class weight

Cara menjalankan:
    python visualisasi_bab4.py

Masukan:
    data/dataset_anotasi_ABSA_abel_clean.xlsx   (tidak disertakan di repository)
    laporan_sentimen.json, laporan_aspek.json   (keluaran finetuning_indobert.py,
                                                 salin ke folder utama repository)
Bila file laporan JSON tidak ada, bagian B memakai nilai cadangan
`LAPORAN_CADANGAN` di bawah (hasil evaluasi test set 126 data).
Keluaran: folder figures/ (PNG, 300 dpi).
"""

import json

import matplotlib

matplotlib.use("Agg")  # tanpa jendela grafik; hanya menyimpan file

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
from matplotlib import rcParams  # noqa: E402
from sklearn.utils.class_weight import compute_class_weight  # noqa: E402

from config import (  # noqa: E402
    FIGURES_DIR,
    ID2ASPEK,
    ID2SENTIMEN,
    LABEL_ASPEK,
    LABEL_SENTIMEN,
    LAPORAN_DIR,
    NAMA_TAMPIL_ASPEK,
    WARNA_ASPEK,
    WARNA_SENTIMEN,
)
from data_utils import (  # noqa: E402
    dataset_aspek,
    dataset_sentimen,
    distribusi_train,
    filter_berlabel,
    muat_dataset_beranotasi,
    siapkan_data_model,
)

# =============================================================================
# KONSTANTA
# =============================================================================

# Nama pendek dan nama untuk sumbu confusion matrix (aspek)
NAMA_PENDEK_ASPEK = {
    "prasarana": "Prasarana",
    "sarana": "Sarana",
    "sdm_operator": "SDM Op.",
    "faktor_eksternal": "Fakt. Eks.",
    "kebijakan": "Kebijakan",
}
NAMA_CM_ASPEK = {
    "prasarana": "Prasarana",
    "sarana": "Sarana",
    "sdm_operator": "SDM\nOperator",
    "faktor_eksternal": "Faktor\nEksternal",
    "kebijakan": "Kebijakan",
}

# Nilai cadangan bila laporan_*.json tidak tersedia (hasil pada test set)
LAPORAN_CADANGAN = {
    "sentimen": {
        "accuracy": 0.8571,
        "f1_macro": 0.8108,
        "f1_weighted": 0.8486,
        "train_size": 585,
        "val_size": 125,
        "test_size": 126,
        "label_names": ["negatif", "netral", "positif"],
        "confusion_matrix": [[82, 3, 0], [12, 18, 1], [1, 1, 8]],
        "per_class": {
            "negatif": {"precision": 0.8632, "recall": 0.9647,
                        "f1": 0.9111, "support": 85},
            "netral": {"precision": 0.8182, "recall": 0.5806,
                       "f1": 0.6792, "support": 31},
            "positif": {"precision": 0.8889, "recall": 0.8000,
                        "f1": 0.8421, "support": 10},
        },
    },
    "aspek": {
        "accuracy": 0.7222,
        "f1_macro": 0.7041,
        "f1_weighted": 0.7265,
        "train_size": 585,
        "val_size": 125,
        "test_size": 126,
        "label_names": ["prasarana", "sarana", "sdm_operator",
                        "faktor_eksternal", "kebijakan"],
        "confusion_matrix": [[21, 1, 1, 0, 5], [1, 10, 2, 0, 0],
                             [2, 1, 8, 1, 2], [3, 0, 1, 29, 8],
                             [0, 3, 2, 2, 23]],
        "per_class": {
            "prasarana": {"precision": 0.7778, "recall": 0.7500,
                          "f1": 0.7636, "support": 28},
            "sarana": {"precision": 0.6667, "recall": 0.7692,
                       "f1": 0.7143, "support": 13},
            "sdm_operator": {"precision": 0.5714, "recall": 0.5714,
                             "f1": 0.5714, "support": 14},
            "faktor_eksternal": {"precision": 0.9062, "recall": 0.7073,
                                 "f1": 0.7945, "support": 41},
            "kebijakan": {"precision": 0.6053, "recall": 0.7667,
                          "f1": 0.6765, "support": 30},
        },
    },
}


# =============================================================================
# PERSIAPAN
# =============================================================================

def atur_gaya():
    plt.style.use("seaborn-v0_8-whitegrid")
    rcParams["font.family"] = "DejaVu Sans"
    rcParams["font.size"] = 11
    rcParams["axes.titlesize"] = 13
    rcParams["axes.titleweight"] = "bold"
    rcParams["figure.dpi"] = 150
    rcParams["savefig.dpi"] = 300
    rcParams["savefig.bbox"] = "tight"


def simpan(nama_file, **kwargs):
    """Menyimpan gambar aktif ke folder figures/ lalu menutupnya."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plt.savefig(FIGURES_DIR / nama_file, **kwargs)
    plt.close()


def turunkan_per_kelas(cm, label_names):
    """Menghitung precision, recall, F1, dan support per kelas dari
    confusion matrix (baris = aktual, kolom = prediksi)."""
    cm = np.array(cm)
    hasil = {}
    for i, nama in enumerate(label_names):
        tp = cm[i, i]
        diprediksi = cm[:, i].sum()
        aktual = cm[i, :].sum()
        precision = tp / diprediksi if diprediksi else 0.0
        recall = tp / aktual if aktual else 0.0
        f1 = (2 * precision * recall / (precision + recall)
              if (precision + recall) else 0.0)
        hasil[nama] = {"precision": float(precision), "recall": float(recall),
                       "f1": float(f1), "support": int(aktual)}
    return hasil


def muat_laporan(task):
    """Membaca laporan_<task>.json bila ada; bila tidak, memakai cadangan."""
    path = LAPORAN_DIR / f"laporan_{task}.json"
    if path.exists():
        with open(path, encoding="utf-8") as f:
            laporan = json.load(f)
        laporan["per_class"] = turunkan_per_kelas(
            laporan["confusion_matrix"], laporan["label_names"])
        print(f"  Laporan {task}: dibaca dari {path.name}")
        return laporan
    print(f"  Laporan {task}: {path.name} tidak ditemukan, "
          "memakai nilai cadangan di skrip")
    return LAPORAN_CADANGAN[task]


# =============================================================================
# BAGIAN A - ANALISIS DATASET
# =============================================================================

def buat_a1_pie_sentimen(final):
    jumlah = final["sentimen_final"].value_counts().reindex(LABEL_SENTIMEN)

    fig, ax = plt.subplots(figsize=(7, 6))
    _, _, autotexts = ax.pie(
        jumlah,
        labels=[s.capitalize() for s in LABEL_SENTIMEN],
        colors=[WARNA_SENTIMEN[s] for s in LABEL_SENTIMEN],
        autopct=lambda p: f"{p:.1f}%\n({int(round(p * len(final) / 100))})",
        startangle=90,
        explode=[0.05, 0.05, 0.08],
        textprops={"fontsize": 12},
        pctdistance=0.75,
    )
    for at in autotexts:
        at.set_fontsize(11)
        at.set_fontweight("bold")
    ax.set_title("Distribusi Sentimen Publik terhadap KAI\n"
                 "Kecelakaan Bekasi Timur 2026", pad=15)
    simpan("A1_pie_sentimen.png")
    print("  [OK] A1 - Pie chart sentimen")


def buat_a2_bar_aspek(final):
    jumlah = final["aspek_final"].value_counts().reindex(LABEL_ASPEK).dropna()

    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(
        [NAMA_TAMPIL_ASPEK[a] for a in jumlah.index],
        jumlah.values,
        color=[WARNA_ASPEK[a] for a in jumlah.index],
        edgecolor="white",
        linewidth=1.2,
        zorder=3,
    )
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 5,
                f"{int(h)}\n({h / len(final) * 100:.1f}%)",
                ha="center", va="bottom", fontsize=10, fontweight="bold")
    ax.set_xlabel("Kategori Aspek", labelpad=10)
    ax.set_ylabel("Jumlah Tweet", labelpad=10)
    ax.set_title("Distribusi Aspek yang Disoroti Publik terhadap KAI\n"
                 "Kecelakaan Bekasi Timur 2026")
    ax.set_ylim(0, jumlah.max() * 1.2)
    ax.grid(axis="y", alpha=0.5, zorder=0)
    plt.xticks(rotation=15, ha="right")
    simpan("A2_bar_aspek.png")
    print("  [OK] A2 - Bar chart aspek")


def buat_a3_stacked_sentimen_per_aspek(final):
    """Stacked bar sentimen per aspek (menjawab rumusan masalah)."""
    jumlah = {
        sent: [int(((final["aspek_final"] == aspek)
                    & (final["sentimen_final"] == sent)).sum())
               for aspek in LABEL_ASPEK]
        for sent in LABEL_SENTIMEN
    }

    fig, ax = plt.subplots(figsize=(11, 6))
    x = np.arange(len(LABEL_ASPEK))
    lebar = 0.55
    bawah = np.zeros(len(LABEL_ASPEK))

    for sent in LABEL_SENTIMEN:
        vals = jumlah[sent]
        bars = ax.bar(x, vals, lebar, bottom=bawah,
                      label=sent.capitalize(),
                      color=WARNA_SENTIMEN[sent],
                      edgecolor="white", linewidth=0.8)
        for i, (bar, val) in enumerate(zip(bars, vals)):
            if val >= 8:  # label hanya bila batang cukup tinggi
                ax.text(bar.get_x() + bar.get_width() / 2,
                        bawah[i] + val / 2, str(int(val)),
                        ha="center", va="center", fontsize=9,
                        fontweight="bold", color="white")
        bawah += np.array(vals)

    for i, total in enumerate(bawah):
        ax.text(i, total + 3, f"n={int(total)}", ha="center",
                va="bottom", fontsize=9, color="gray")

    ax.set_xticks(x)
    ax.set_xticklabels([NAMA_TAMPIL_ASPEK[a] for a in LABEL_ASPEK],
                       rotation=10, ha="right")
    ax.set_xlabel("Kategori Aspek", labelpad=10)
    ax.set_ylabel("Jumlah Tweet", labelpad=10)
    ax.set_title("Distribusi Sentimen per Aspek yang Disoroti Publik "
                 "terhadap KAI\nKecelakaan Bekasi Timur 2026", pad=15)
    ax.legend(title="Sentimen", loc="upper right", framealpha=0.9)
    ax.grid(axis="y", alpha=0.4, zorder=0)
    ax.set_ylim(0, bawah.max() * 1.15)
    simpan("A3_stacked_sentimen_per_aspek.png")
    print("  [OK] A3 - Stacked bar sentimen per aspek")


def buat_a4_heatmap_aspek_sentimen(final):
    matriks = pd.crosstab(final["aspek_final"], final["sentimen_final"],
                          normalize="index") * 100
    matriks = matriks.reindex(LABEL_ASPEK)
    matriks.columns = [c.capitalize() for c in matriks.columns]
    matriks.index = [NAMA_TAMPIL_ASPEK[i] for i in matriks.index]

    fig, ax = plt.subplots(figsize=(8, 5))
    sns.heatmap(
        matriks, annot=True, fmt=".1f", cmap="RdYlGn",
        linewidths=0.5, linecolor="white", ax=ax,
        cbar_kws={"label": "Persentase (%)"},
        annot_kws={"size": 11}, vmin=0, vmax=100,
    )
    ax.set_title("Heatmap Persentase Sentimen per Aspek (%)\n"
                 "Kecelakaan KAI Bekasi Timur 2026", pad=12)
    ax.set_xlabel("Sentimen", labelpad=10)
    ax.set_ylabel("Aspek", labelpad=10)
    plt.yticks(rotation=0)
    simpan("A4_heatmap_aspek_sentimen.png")
    print("  [OK] A4 - Heatmap aspek x sentimen")


# =============================================================================
# BAGIAN B - EVALUASI MODEL
# =============================================================================

def buat_b1_confusion_matrix_sentimen(laporan):
    nama = [n.capitalize() for n in laporan["label_names"]]
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        np.array(laporan["confusion_matrix"]), annot=True, fmt="d",
        cmap="Blues", xticklabels=nama, yticklabels=nama,
        linewidths=0.5, linecolor="white", ax=ax,
        cbar_kws={"label": "Jumlah"},
        annot_kws={"size": 13, "weight": "bold"},
    )
    ax.set_title("Confusion Matrix - Model Sentimen\n"
                 "(IndoBERT pada Test Set)", pad=12)
    ax.set_xlabel("Prediksi", labelpad=10)
    ax.set_ylabel("Aktual", labelpad=10)
    simpan("B1_confusion_matrix_sentimen.png")
    print("  [OK] B1 - Confusion matrix sentimen")


def buat_b2_confusion_matrix_aspek(laporan):
    nama = [NAMA_CM_ASPEK[n] for n in laporan["label_names"]]
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        np.array(laporan["confusion_matrix"]), annot=True, fmt="d",
        cmap="Blues", xticklabels=nama, yticklabels=nama,
        linewidths=0.5, linecolor="white", ax=ax,
        cbar_kws={"label": "Jumlah"},
        annot_kws={"size": 12, "weight": "bold"},
    )
    ax.set_title("Confusion Matrix - Model Aspek\n"
                 "(IndoBERT pada Test Set)", pad=12)
    ax.set_xlabel("Prediksi", labelpad=10)
    ax.set_ylabel("Aktual", labelpad=10)
    simpan("B2_confusion_matrix_aspek.png")
    print("  [OK] B2 - Confusion matrix aspek")


def _gambar_f1_per_kelas(ax, laporan, label_x, ukuran_angka, rotasi, judul):
    kelas = list(laporan["per_class"].keys())
    p = [laporan["per_class"][k]["precision"] for k in kelas]
    r = [laporan["per_class"][k]["recall"] for k in kelas]
    f = [laporan["per_class"][k]["f1"] for k in kelas]
    x = np.arange(len(kelas))
    lebar = 0.25

    ax.bar(x - lebar, p, lebar, label="Precision", color="#3498DB", alpha=0.85)
    ax.bar(x, r, lebar, label="Recall", color="#E67E22", alpha=0.85)
    ax.bar(x + lebar, f, lebar, label="F1-Score", color="#2ECC71", alpha=0.85)
    for i, (pi, ri, fi) in enumerate(zip(p, r, f)):
        ax.text(i - lebar, pi + 0.01, f"{pi:.2f}", ha="center",
                fontsize=ukuran_angka)
        ax.text(i, ri + 0.01, f"{ri:.2f}", ha="center", fontsize=ukuran_angka)
        ax.text(i + lebar, fi + 0.01, f"{fi:.2f}", ha="center",
                fontsize=ukuran_angka)
    ax.axhline(y=laporan["f1_macro"], color="red", linestyle="--", alpha=0.7,
               label=f"F1 Macro ({laporan['f1_macro']:.2f})")
    ax.set_xticks(x)
    if rotasi:
        ax.set_xticklabels(label_x, rotation=rotasi, ha="right")
    else:
        ax.set_xticklabels(label_x)
    ax.set_ylim(0, 1.15)
    ax.set_title(judul)
    ax.set_ylabel("Nilai")
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.4)


def buat_b3_f1_per_kelas(laporan_s, laporan_a):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    _gambar_f1_per_kelas(
        axes[0], laporan_s,
        [k.capitalize() for k in laporan_s["per_class"]],
        ukuran_angka=8, rotasi=0,
        judul="Performa Model Sentimen\nper Kelas")
    _gambar_f1_per_kelas(
        axes[1], laporan_a,
        [NAMA_PENDEK_ASPEK[k] for k in laporan_a["per_class"]],
        ukuran_angka=7.5, rotasi=10,
        judul="Performa Model Aspek\nper Kelas")
    plt.suptitle("Evaluasi Model IndoBERT - ABSA KAI Bekasi Timur 2026",
                 fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    simpan("B3_f1_per_kelas.png")
    print("  [OK] B3 - Bar chart F1 per kelas")


def _warnai_tabel(tbl, warna_baris=None):
    """Header biru; isi berwarna bergantian atau sesuai `warna_baris`."""
    for (baris, _), sel in tbl.get_celld().items():
        if baris == 0:
            sel.set_facecolor("#2E74B5")
            sel.set_text_props(color="white", fontweight="bold")
        elif warna_baris is not None:
            sel.set_facecolor(warna_baris[baris - 1])
        elif baris % 2 == 1:
            sel.set_facecolor("#DEEAF1")
        else:
            sel.set_facecolor("#FFFFFF")
        sel.set_edgecolor("#CCCCCC")


def buat_b4_tabel_performa(laporan_s, laporan_a):
    fig, ax = plt.subplots(figsize=(9, 3.5))
    ax.axis("off")

    def baris(nama, laporan):
        return [nama, str(len(laporan["label_names"])),
                f"{laporan['train_size']}",
                f"{laporan['accuracy']:.4f}",
                f"{laporan['f1_macro']:.4f}",
                f"{laporan['f1_weighted']:.4f}"]

    kolom = ["Task", "Jumlah\nKelas", "Train\nSize",
             "Accuracy", "F1 Macro", "F1 Weighted"]
    tbl = ax.table(cellText=[baris("Sentimen", laporan_s),
                             baris("Aspek", laporan_a)],
                   colLabels=kolom, loc="center", cellLoc="center")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(11)
    tbl.scale(1.3, 2.2)
    _warnai_tabel(tbl)

    ax.set_title("Tabel Ringkasan Performa Model IndoBERT - "
                 "ABSA KAI Bekasi Timur 2026\n"
                 f"(indobert-base-p2 | Split 70/15/15 Stratified | "
                 f"Test Set n={laporan_s['test_size']})",
                 pad=20, fontsize=11, fontweight="bold")
    simpan("B4_tabel_performa.png")
    print("  [OK] B4 - Tabel ringkasan performa")


# =============================================================================
# BAGIAN C - JAWABAN RUMUSAN MASALAH
# =============================================================================

def buat_c1_tabel_aspek_dominan(final):
    """Tabel aspek dominan dan sentimen dominan; mengembalikan ringkasannya."""
    relevan = final[final["aspek_final"].isin(LABEL_ASPEK)]

    ringkasan = []
    for aspek in LABEL_ASPEK:
        sub = relevan[relevan["aspek_final"] == aspek]
        if len(sub) == 0:
            continue
        hitung = sub["sentimen_final"].value_counts()
        ringkasan.append({
            "Aspek": NAMA_TAMPIL_ASPEK[aspek],
            "Jumlah Tweet": len(sub),
            "% dari Total": f"{len(sub) / len(relevan) * 100:.1f}%",
            "Sentimen Dominan": hitung.idxmax().capitalize(),
            "% Sentimen Dom.": f"{hitung.max() / len(sub) * 100:.1f}%",
        })

    df_ringkasan = (pd.DataFrame(ringkasan)
                    .sort_values("Jumlah Tweet", ascending=False))

    warna = []
    for dominan in df_ringkasan["Sentimen Dominan"]:
        if dominan == "Negatif":
            warna.append("#FCE4D6")
        elif dominan == "Positif":
            warna.append("#E2EFDA")
        else:
            warna.append("#F2F2F2")

    fig, ax = plt.subplots(figsize=(11, 3.5))
    ax.axis("off")
    tbl = ax.table(cellText=df_ringkasan.values,
                   colLabels=df_ringkasan.columns,
                   loc="center", cellLoc="center")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(10)
    tbl.scale(1.2, 2.2)
    _warnai_tabel(tbl, warna_baris=warna)

    ax.set_title("Ringkasan Aspek Dominan dan Sentimen Publik terhadap KAI\n"
                 "Kecelakaan Bekasi Timur 2026",
                 pad=20, fontsize=11, fontweight="bold")
    simpan("C1_tabel_aspek_dominan.png")
    print("  [OK] C1 - Tabel aspek dominan dan sentimen")
    return df_ringkasan


# =============================================================================
# TAMBAHAN - DISTRIBUSI DATA vs CLASS WEIGHT
# =============================================================================

def hitung_bobot(jumlah):
    """Class weight 'balanced' dari jumlah data latih per kelas."""
    kelas = np.arange(len(jumlah))
    y = np.repeat(kelas, np.asarray(jumlah))
    return compute_class_weight("balanced", classes=kelas, y=y)


def cetak_tabel_bobot(judul, label, jumlah, bobot, lebar_label):
    total = int(np.sum(jumlah))
    k = len(label)
    print("=" * 55)
    print(f"  {judul} - Sebelum dan Sesudah Class Weighting")
    print("=" * 55)
    print(f"{'Kelas':<{lebar_label}} {'Jumlah':>8} {'Proporsi':>10} {'Bobot':>10}")
    print("-" * 55)
    for lb, jml, w in zip(label, jumlah, bobot):
        print(f"{lb:<{lebar_label}} {jml:>8} {jml / total * 100:>9.1f}% {w:>10.4f}")
    print(f"\nFormula: w_i = {total} / ({k} x n_i)")
    for lb, jml in zip(label, jumlah):
        print(f"  w_{lb:<{lebar_label - 2}} = {total} / ({k} x {jml:>3}) "
              f"= {total / (k * jml):.4f}")


def _panel_distribusi(ax, label, jumlah, warna, ukuran_label, rotasi):
    total = int(np.sum(jumlah))
    persen = np.asarray(jumlah) / total * 100
    ax.bar(label, persen, color=warna, alpha=0.85)
    ax.set_ylabel("Persentase (%)")
    for i, (v, j) in enumerate(zip(persen, jumlah)):
        ax.text(i, v + persen.max() * 0.01, f"{v:.1f}%\n(n={j})",
                ha="center", fontsize=ukuran_label)
    ax.set_ylim(0, persen.max() * 1.25)
    ax.grid(axis="y", alpha=0.4)
    if rotasi:
        ax.set_xticks(range(len(label)))
        ax.set_xticklabels(label, rotation=rotasi, ha="right", fontsize=9)


def _panel_bobot(ax, label, bobot, warna, ukuran_label, rotasi):
    ax.bar(label, bobot, color=warna, alpha=0.85)
    ax.set_ylabel("Nilai Bobot")
    for i, v in enumerate(bobot):
        ax.text(i, v + bobot.max() * 0.01, f"{v:.4f}", ha="center",
                fontsize=ukuran_label, fontweight="bold")
    ax.set_ylim(0, bobot.max() * 1.2)
    ax.grid(axis="y", alpha=0.4)
    if rotasi:
        ax.set_xticks(range(len(label)))
        ax.set_xticklabels(label, rotation=rotasi, ha="right", fontsize=9)


def buat_perbandingan_class_weight(df):
    """Jumlah data latih per kelas dihitung dari data, dengan pembagian
    yang sama seperti saat pelatihan (lihat data_utils.split_data)."""
    data = siapkan_data_model(df)

    jumlah_s = distribusi_train(dataset_sentimen(data), ID2SENTIMEN)
    label_s = list(jumlah_s.index)
    n_s = jumlah_s.values
    bobot_s = hitung_bobot(n_s)

    jumlah_a = distribusi_train(dataset_aspek(data), ID2ASPEK)
    label_a = list(jumlah_a.index)
    n_a = jumlah_a.values
    bobot_a = hitung_bobot(n_a)

    cetak_tabel_bobot("SENTIMEN", label_s, n_s, bobot_s, lebar_label=18)
    print()
    cetak_tabel_bobot("ASPEK", label_a, n_a, bobot_a, lebar_label=20)

    warna_s = [WARNA_SENTIMEN[x] for x in label_s]
    warna_a = [WARNA_ASPEK[x] for x in label_a]

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    _panel_distribusi(axes[0, 0], label_s, n_s, warna_s, 9, 0)
    axes[0, 0].set_title("Sentimen - Distribusi Data\n(Sebelum Weighting)",
                         fontweight="bold")
    _panel_bobot(axes[0, 1], label_s, bobot_s, warna_s, 9, 0)
    axes[0, 1].set_title("Sentimen - Class Weight\n(Sesudah Weighting)",
                         fontweight="bold")
    _panel_distribusi(axes[1, 0], label_a, n_a, warna_a, 8, 15)
    axes[1, 0].set_title("Aspek - Distribusi Data\n(Sebelum Weighting)",
                         fontweight="bold")
    _panel_bobot(axes[1, 1], label_a, bobot_a, warna_a, 8, 15)
    axes[1, 1].set_title("Aspek - Class Weight\n(Sesudah Weighting)",
                         fontweight="bold")

    plt.suptitle("Perbandingan Distribusi Data vs Class Weight\n"
                 "ABSA KAI Bekasi Timur 2026",
                 fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout()
    simpan("class_weight_comparison.png", dpi=150, bbox_inches="tight")
    print("\n[OK] Perbandingan class weight tersimpan")


# =============================================================================
# FUNGSI UTAMA
# =============================================================================

def main():
    atur_gaya()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading data...")
    df = muat_dataset_beranotasi()
    final = filter_berlabel(df)

    print(f"Total data berlabel final: {len(final)}")
    print(f"Distribusi sentimen:\n{final['sentimen_final'].value_counts()}")
    print(f"\nDistribusi aspek:\n{final['aspek_final'].value_counts()}")

    print("\n[A] Membuat visualisasi dataset...")
    buat_a1_pie_sentimen(final)
    buat_a2_bar_aspek(final)
    buat_a3_stacked_sentimen_per_aspek(final)
    buat_a4_heatmap_aspek_sentimen(final)

    print("\n[B] Membuat visualisasi evaluasi model...")
    laporan_s = muat_laporan("sentimen")
    laporan_a = muat_laporan("aspek")
    buat_b1_confusion_matrix_sentimen(laporan_s)
    buat_b2_confusion_matrix_aspek(laporan_a)
    buat_b3_f1_per_kelas(laporan_s, laporan_a)
    buat_b4_tabel_performa(laporan_s, laporan_a)

    print("\n[C] Membuat analisis jawaban rumusan masalah...")
    ringkasan = buat_c1_tabel_aspek_dominan(final)

    print(f"\n{'=' * 60}")
    print("  JAWABAN RUMUSAN MASALAH:")
    print("  'Faktor apa yang dominan disoroti dan bagaimana sentimennya?'")
    print(f"{'=' * 60}")
    print(ringkasan.to_string(index=False))

    teratas = ringkasan.iloc[0]
    print("\n  KESIMPULAN:")
    print(f"  Aspek paling dominan disoroti: {teratas['Aspek']}")
    print(f"  Jumlah tweet                 : {teratas['Jumlah Tweet']}")
    print(f"  Sentimen dominan             : {teratas['Sentimen Dominan']}")
    print(f"  Persentase sentimen dominan  : {teratas['% Sentimen Dom.']}")

    print("\n[Tambahan] Perbandingan distribusi data vs class weight...")
    buat_perbandingan_class_weight(df)

    print(f"\n{'=' * 60}")
    print("  SEMUA VISUALISASI SELESAI")
    print(f"  Output tersimpan di folder: {FIGURES_DIR}")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
