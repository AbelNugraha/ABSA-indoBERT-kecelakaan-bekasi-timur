"""Preprocessing teks untuk ABSA KRL Bekasi Timur (opsi B untuk IndoBERT).

Membaca file anotasi mentah, mengisi kolom `preprocessed_text` (kolom J) dari
teks asli (kolom I), lalu menyimpan file baru beserta log dan laporan.

Urutan pipeline (lihat fungsi `preprocess`):
    1. Cleaning       : awalan RT, URL, mention, simbol hashtag, emoji
    2. Karakter ulang : tanda baca dan huruf yang berulang
    3. Normalisasi    : kata tidak baku/slang menjadi bentuk baku (kamus)
    4. Karakter khusus, huruf kecil (case folding), dan spasi berlebih

Stemming dan stopword removal TIDAK dilakukan, karena IndoBERT menangani
morfologi bahasa Indonesia secara internal.

Cara menjalankan:
    python preprocessing.py
File input dan output diatur di `config.py` (folder `data/`, tidak disertakan
di repository).
"""

import re
import shutil
from datetime import datetime

import pandas as pd
from openpyxl import load_workbook
from openpyxl.styles import Alignment, PatternFill

from config import (
    DATA_DIR,
    FILE_ANOTASI_CLEAN,
    FILE_ANOTASI_RAW,
    MIN_PANJANG_TEKS,
    SHEET_ANOTASI,
)

# =============================================================================
# KONFIGURASI
# =============================================================================

LOG_FILE = DATA_DIR / "preprocessing_log.csv"
REPORT_FILE = DATA_DIR / "preprocessing_report.txt"
BACKUP_DIR = DATA_DIR / "backup"

HEADER_ROW = 2
DATA_START_ROW = 3
COL_CONTENT = 9          # kolom I: teks asli
COL_PREPROCESSED = 10    # kolom J: hasil preprocessing

# =============================================================================
# KAMUS NORMALISASI
# Disusun berdasarkan karakteristik data penelitian ini.
# =============================================================================

KAMUS_NORMALISASI = {
    # Negasi
    "gak": "tidak", "ga": "tidak", "ngga": "tidak", "nggak": "tidak",
    "gk": "tidak", "ndak": "tidak", "enggak": "tidak", "engga": "tidak",
    "kagak": "tidak",

    # Kata ganti
    "gw": "saya", "gue": "saya", "w": "saya", "lo": "kamu", "lu": "kamu",
    "elo": "kamu", "min": "admin", "minn": "admin", "minnn": "admin",
    "mimin": "admin", "mrk": "mereka", "mreka": "mereka",

    # Kata umum
    "udah": "sudah", "udh": "sudah", "sdh": "sudah", "blm": "belum",
    "blum": "belum", "blom": "belum", "mo": "mau", "jgn": "jangan",
    "kalo": "kalau", "klo": "kalau", "kl": "kalau", "bsk": "besok",
    "kmrn": "kemarin", "skrg": "sekarang", "skrang": "sekarang",
    "bwt": "untuk", "tuk": "untuk", "utk": "untuk", "yg": "yang",
    "dg": "dengan", "dgn": "dengan", "dng": "dengan", "dpt": "dapat",
    "bs": "bisa", "lg": "lagi", "lgi": "lagi", "sm": "sama", "aja": "saja",
    "doang": "saja", "aj": "saja", "jg": "juga", "jga": "juga", "tp": "tapi",
    "tpi": "tapi", "emg": "memang", "emang": "memang", "mmg": "memang",
    "nih": "ini", "neh": "ini", "tuh": "itu", "trus": "terus", "trs": "terus",
    "hrs": "harus", "hrsnya": "harusnya", "bngt": "banget", "bgt": "banget",
    "bener": "benar", "bner": "benar", "kyk": "seperti", "kyak": "seperti",
    "kaya": "seperti", "kayak": "seperti", "sperti": "seperti",
    "gimana": "bagaimana", "gmn": "bagaimana", "knp": "kenapa",
    "knapa": "kenapa", "napa": "kenapa", "kmna": "kemana", "ntah": "entah",

    # Kata sifat & ekspresi
    "parah": "parah", "prh": "parah", "gilak": "gila", "gils": "gila",
    "anjir": "anjing", "anjg": "anjing", "kasian": "kasihan",
    "kesel": "kesal", "cape": "capek", "males": "malas", "mantep": "mantap",
    "lemes": "lemas", "waswas": "khawatir", "was-was": "khawatir",

    # Domain KAI
    "kajj": "kereta api jarak jauh", "ka jj": "kereta api jarak jauh",
    "aba": "argo bromo anggrek", "kemenhub": "kementerian perhubungan",
    "pemda": "pemerintah daerah", "pemprov": "pemerintah provinsi",
    "DDT": "double double track",

    # Kata sambung & singkatan
    "krn": "karena", "karna": "karena", "kpd": "kepada", "sbg": "sebagai",
    "sbgai": "sebagai", "spy": "supaya", "biar": "supaya", "ttg": "tentang",
    "ttng": "tentang", "dlm": "dalam", "bkn": "bukan", "adlh": "adalah",
    "mrpkn": "merupakan", "rb": "ribu", "jt": "juta", "trilyun": "triliun",
    "kmh": "kilometer per jam",

    # Singkatan umum
    "tlg": "tolong", "tlng": "tolong", "mhn": "mohon", "tq": "terima kasih",
    "thx": "terima kasih", "makasih": "terima kasih", "mksh": "terima kasih",
    "mks": "terima kasih", "thanks": "terima kasih", "pls": "tolong",
    "plz": "tolong", "please": "tolong", "fyi": "untuk diketahui",
    "otw": "sedang menuju", "imo": "menurut saya", "btw": "ngomong-ngomong",
    "ngl": "jujur", "cmiiw": "koreksi jika saya salah",

    # Ekspresi medsos (dihapus — tidak bermakna)
    "wkwk": "", "wkwkwk": "", "haha": "", "hehe": "", "hihi": "",
    "hahaha": "", "lol": "", "waduh": "", "waduhh": "", "duhh": "",
    "astaga": "", "astagfirullah": "", "astaghfirullah": "",

    # Doa (pertahankan bentuk baku)
    "innalilahi": "innalillahi", "inshaallah": "insya allah",
    "insyaallah": "insya allah",
}

# Diurutkan dari yang terpanjang ke terpendek (menghindari partial match)
KAMUS_SORTED = dict(
    sorted(KAMUS_NORMALISASI.items(), key=lambda x: len(x[0]), reverse=True)
)


# =============================================================================
# FUNGSI PREPROCESSING
# =============================================================================

def hapus_url(text):
    text = re.sub(r'http[s]?://\S+', ' ', text)
    text = re.sub(r'www\.\S+', ' ', text)
    text = re.sub(r't\.co/\S+', ' ', text)
    return text


def hapus_mention(text):
    return re.sub(r'@[\w.]+', ' ', text)


def hapus_hashtag_simbol(text):
    return re.sub(r'#(\w+)', r'\1', text)


def hapus_rt_prefix(text):
    return re.sub(r'^RT\s*:?\s*', '', text.strip())


def hapus_emoji_nonascii(text):
    return re.sub(r'[^\x00-\x7F\u00C0-\u024F]', ' ', text)


def normalisasi_berulang(text):
    text = re.sub(r'([!?.,;:])\1+', r'\1', text)        # tanda baca berulang -> 1
    text = re.sub(r'([a-zA-Z])\1{2,}', r'\1\1', text)   # huruf > 2 -> 2
    return text


def hapus_karakter_khusus(text):
    return re.sub(r"[^a-zA-Z0-9\s.,!?;:\-']", ' ', text)


def lowercase(text):
    return text.lower()


def normalisasi_kata(text):
    for slang, baku in KAMUS_SORTED.items():
        if not slang:
            continue
        pattern = r'\b' + re.escape(slang) + r'\b'
        text = re.sub(pattern, ' ' + baku + ' ', text, flags=re.IGNORECASE)
    return text


def normalisasi_spasi(text):
    return re.sub(r'\s+', ' ', text).strip()


def preprocess(text):
    """Pipeline preprocessing lengkap untuk IndoBERT.

    Urutan: RT -> URL -> Mention -> Hashtag -> Emoji -> Berulang ->
            Normalisasi kata -> Karakter khusus -> Lowercase -> Spasi
    """
    if not text or str(text).strip() in ('', 'None', 'nan'):
        return ''
    text = str(text)
    text = hapus_rt_prefix(text)
    text = hapus_url(text)
    text = hapus_mention(text)
    text = hapus_hashtag_simbol(text)
    text = hapus_emoji_nonascii(text)
    text = normalisasi_berulang(text)
    text = normalisasi_kata(text)
    text = hapus_karakter_khusus(text)
    text = lowercase(text)
    text = normalisasi_spasi(text)
    return text


# =============================================================================
# FUNGSI UTAMA
# =============================================================================

def main():
    print("=" * 65)
    print("  PREPROCESSING TEKS - ABSA KAI BEKASI TIMUR 2026")
    print("  Opsi B: Case Folding + Cleaning + Normalisasi")
    print("  (Tanpa Stemming & Stopword Removal - dioptimalkan IndoBERT)")
    print("=" * 65)

    if not FILE_ANOTASI_RAW.exists():
        print(f"\nFile '{FILE_ANOTASI_RAW}' tidak ditemukan.")
        print("Letakkan file anotasi di folder data/ (lihat config.py).")
        return

    BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    stempel = datetime.now().strftime('%Y%m%d_%H%M%S')
    file_backup = BACKUP_DIR / f"backup_preprocessing_{stempel}.xlsx"
    shutil.copy2(FILE_ANOTASI_RAW, file_backup)
    print(f"\n  Backup  : {file_backup}")

    print("\n[1/4] Membuka file Excel...")
    wb = load_workbook(FILE_ANOTASI_RAW)
    ws = wb[SHEET_ANOTASI]
    total_rows = ws.max_row - HEADER_ROW
    print(f"      {total_rows} baris data ditemukan")

    print("\n[2/4] Memproses teks...")
    log_data = []
    count_ok = 0
    count_kosong = 0
    count_pendek = 0
    fill_kuning = PatternFill("solid", start_color="FFFF99")

    for row_num in range(DATA_START_ROW, ws.max_row + 1):
        original = ws.cell(row=row_num, column=COL_CONTENT).value
        hasil = preprocess(original)

        cell_pre = ws.cell(row=row_num, column=COL_PREPROCESSED)
        cell_pre.value = hasil
        cell_pre.alignment = Alignment(wrap_text=True, vertical="top")

        if not original or str(original).strip() in ('', 'None', 'nan'):
            status = "konten_kosong"
            count_kosong += 1
        elif len(hasil) < MIN_PANJANG_TEKS:
            status = "hasil_pendek"
            count_pendek += 1
            cell_pre.fill = fill_kuning
        else:
            status = "ok"
            count_ok += 1

        log_data.append({
            "row": row_num,
            "content_asli": str(original)[:200] if original else "",
            "preprocessed_text": hasil,
            "panjang_asli": len(str(original)) if original else 0,
            "panjang_hasil": len(hasil),
            "status": status,
        })

        processed = row_num - DATA_START_ROW + 1
        if processed % 200 == 0 or processed == total_rows:
            pct = processed / total_rows * 100
            bar = "#" * int(pct / 5) + "-" * (20 - int(pct / 5))
            print(f"      [{bar}] {processed:>4}/{total_rows} ({pct:.0f}%)",
                  flush=True)

    print("\n[3/4] Menyimpan file Excel...")
    wb.save(FILE_ANOTASI_CLEAN)
    print(f"      Tersimpan -> {FILE_ANOTASI_CLEAN}")

    print("\n[4/4] Menyimpan log...")
    df_log = pd.DataFrame(log_data)
    df_log.to_csv(LOG_FILE, index=False, encoding="utf-8-sig")
    print(f"      Tersimpan -> {LOG_FILE}")

    df_ok = df_log[df_log["status"] == "ok"]
    avg_before = df_ok["panjang_asli"].mean() if len(df_ok) > 0 else 0
    avg_after = df_ok["panjang_hasil"].mean() if len(df_ok) > 0 else 0
    reduksi = (1 - avg_after / avg_before) * 100 if avg_before > 0 else 0
    min_after = df_ok["panjang_hasil"].min() if len(df_ok) > 0 else 0
    max_after = df_ok["panjang_hasil"].max() if len(df_ok) > 0 else 0

    laporan = f"""
{'=' * 65}
  LAPORAN PREPROCESSING - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
{'=' * 65}

HASIL
  Total baris          : {total_rows:,}
  Berhasil (ok)        : {count_ok:,}
  Konten kosong        : {count_kosong:,}
  Hasil terlalu pendek : {count_pendek:,}  (ditandai kuning di Excel)

STATISTIK PANJANG TEKS (tweet ok)
  Rata-rata sebelum    : {avg_before:.0f} karakter
  Rata-rata sesudah    : {avg_after:.0f} karakter
  Reduksi rata-rata    : {avg_before - avg_after:.0f} karakter ({reduksi:.1f}%)
  Min sesudah          : {min_after} karakter
  Max sesudah          : {max_after} karakter

LANGKAH YANG DILAKUKAN
  1. Cleaning (RT, URL, mention, hashtag, emoji)  [ya]
  2. Normalisasi karakter berulang                [ya]
  3. Normalisasi kata ({len(KAMUS_NORMALISASI)} entri kamus)         [ya]
  4. Karakter khusus, lowercase, spasi            [ya]
  Stemming                                        [tidak, untuk IndoBERT]
  Stopword Removal                                [tidak, untuk IndoBERT]

{'=' * 65}
"""
    print(laporan)
    with open(REPORT_FILE, 'w', encoding='utf-8') as f:
        f.write(laporan)

    print("  CONTOH HASIL (5 sampel acak):")
    sampel = df_ok.sample(min(5, len(df_ok)), random_state=42)
    for _, row in sampel.iterrows():
        print(f"\n    Sebelum : {str(row['content_asli'])[:80]}")
        print(f"    Sesudah : {str(row['preprocessed_text'])[:80]}")

    print(f"\n{'=' * 65}")
    print("  SELESAI. Kolom preprocessed_text sudah terisi.")
    print("  Langkah selanjutnya: fine-tuning IndoBERT")
    print(f"{'=' * 65}\n")


if __name__ == "__main__":
    main()
