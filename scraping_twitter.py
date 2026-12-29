"""
=============================================================================
SCRAPING KOMENTAR THREAD TWITTER/X — ANALISIS SENTIMEN KAI BEKASI TIMUR 2026
Metode  : Thread-based Scraping (Reply-chain Extraction)
Output  : CSV (raw) + XLSX (siap anotasi ABSA dual-label)
=============================================================================

PERSIAPAN (jalankan sekali di CMD jika belum):
    pip install playwright pandas openpyxl
    playwright install chromium

CARA JALANKAN:
    python scraping_twitter.py

DUAL-LABEL ABSA:
    Label 1 — Sentimen : positif | negatif | netral
    Label 2 — Aspek    : prasarana | sarana | sdm_operator |
                         faktor_eksternal | kebijakan | tidak_relevan
=============================================================================
"""

import asyncio
import os
import re
import time
from datetime import datetime

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import (Alignment, Font, PatternFill, Border, Side)
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation
from playwright.async_api import async_playwright, TimeoutError as PWTimeout

# =============================================================================
# TARGET TWEET
# =============================================================================

TARGET_TWEETS = [
    {
        "url"   : "https://x.com/KAI121/status/2048791282613682343?s=20",
        "label" : "Berita",
    },
    {
        "url"   : "https://x.com/CommuterLine/status/2048863073973448707?s=20",
        "label" : "Berita",
    },
    {
        "url"   : "https://x.com/CommuterLine/status/2048782400944210356?s=20",
        "label" : "Berita",
    },
    {
        "url"   : "https://x.com/CommuterLine/status/2050106192643625172?s=20",
        "label" : "Berita",
    },
    {
        "url"   : "https://x.com/txttransportasi/status/2049662568214769694?s=20",
        "label" : "Berita",
    },
    {
        "url"   : "https://x.com/txttransportasi/status/2049473819644219504?s=20",
        "label" : "Berita",
    },
    {
        "url"   : "https://x.com/yappingfess/status/2048983713807995070?s=20",
        "label" : "Berita",
    },
    {
        "url"   : "https://x.com/agv48/status/2048938120801075233?s=20",
        "label" : "Berita",
    },
    {
        "url"   : "https://x.com/KapudS640/status/2049053609904762890?s=20",
        "label" : "Berita",
    },
    {
        "url"   : "https://x.com/cozyaltruis/status/2049033735753085267?s=20",
        "label" : "Berita",
    },
    {
        "url"   : "https://x.com/txtdrbekasi/status/2048853990352572657?s=20",
        "label" : "Berita",
    },
    {
        "url"   : "https://x.com/detikcom/status/2048964168074530903?s=20",
        "label" : "Berita",
    },
    {
        "url"   : "https://x.com/yappingfess/status/2048797218077884881?s=20",
        "label" : "Berita",
    },
    {
        "url"   : "https://x.com/txtdrbekasi/status/2049371324200718563?s=20",
        "label" : "Berita",
    },
    {
        "url"   : "https://x.com/txtdrbekasi/status/2048965525162590692?s=20",
        "label" : "Berita",
    },
    {
        "url"   : "https://x.com/CommuterLine/status/2048976837536051636?s=20",
        "label" : "Berita",
    },
    {
        "url"   : "https://x.com/txttransportasi/status/2048979321411584303?s=20",
        "label" : "Berita",
    },
    {
        "url"   : "https://x.com/merapi_uncover/status/2048777214221811927?s=20",
        "label" : "Berita",
    },
    {
        "url"   : "https://x.com/TMCPoldaMetro/status/2048783963368702263?s=20",
        "label" : "Berita",
    },
    {
        "url"   : "https://x.com/txtdrbekasi/status/2048773558118334621?s=20",
        "label" : "Berita",
    },
    {
        "url"   : "https://x.com/txtdrbekasi/status/2048812334051958845?s=20",
        "label" : "Berita",
    },
    {
        "url"   : "https://x.com/txtdrbekasi/status/2048781845500936544?s=20",
        "label" : "Berita",
    },
    {
        "url"   : "https://x.com/Teamsosmed/status/2049102610389709099?s=20",
        "label" : "Berita",
    },
]

# =============================================================================
# KONFIGURASI
# =============================================================================

PROFILE_DIR           = os.path.join(os.getcwd(), "browser_profile")
OUTPUT_FOLDER         = "hasil_scraping_thread"
SINCE_DATE            = "2026-04-27"
UNTIL_DATE            = datetime.today().strftime("%Y-%m-%d")
MAX_REPLIES_PER_TWEET = 500
SCROLL_PAUSE_SEC      = 3.5
MAX_EMPTY_SCROLL      = 10
DELAY_BETWEEN_TWEET   = 8

os.makedirs(OUTPUT_FOLDER, exist_ok=True)
os.makedirs(PROFILE_DIR, exist_ok=True)

# =============================================================================
# SKEMA LABEL ABSA
# =============================================================================

LABEL_SENTIMEN = ["negatif", "netral", "positif"]

LABEL_ASPEK = [
    "prasarana",        # Rel, sinyal, infrastruktur jalur KA
    "sarana",           # Kondisi fisik kereta, gerbong, lokomotif
    "sdm_operator",     # Masinis, PPKA, petugas KAI
    "faktor_eksternal", # Taksi, pihak luar, cuaca
    "kebijakan",        # SOP, keputusan direksi, respons KAI
    "tidak_relevan",    # Tweet tidak cukup spesifik ke aspek manapun
]

KETERANGAN_ASPEK = {
    "prasarana"        : "Rel, sistem sinyal, infrastruktur jalur kereta api",
    "sarana"           : "Kondisi fisik kereta, gerbong, lokomotif, perawatan armada",
    "sdm_operator"     : "Masinis, PPKA, petugas operasional KAI",
    "faktor_eksternal" : "Taksi, pihak luar, hambatan eksternal, cuaca",
    "kebijakan"        : "SOP, keputusan direksi, manajemen krisis, respons resmi KAI",
    "tidak_relevan"    : "Tweet tidak menunjuk aspek spesifik KAI manapun",
}

# =============================================================================
# BLACKLIST MEDIA
# =============================================================================

MEDIA_ACCOUNTS = {
    "kompascom", "detikcom", "cnnindonesia", "liputan6dotcom",
    "tribunnews", "antaranews", "vivacocoid", "okezonenews",
    "mncnewsid", "sindonews", "jpnncom", "suaradotcom",
    "katadataid", "alineadotid", "geloraco", "mediaakalsehat",
    "hariankompas", "mediaindonesia", "republika_co_id",
    "temponews", "korantempo", "metro_tv", "tvonews",
    "kompastv", "cnbcindonesia", "rctiplus", "sctv",
    "indosiar", "tvrinews", "officialbitv", "tribunjogja",
    "tribunjateng", "tribunjatim", "tribunjabar",
    "pikiran_rakyat", "suaramerdeka", "beritasatuid",
    "idntimes", "kumparan", "medcom_id", "beritagar",
    "oposisicerdas", "akuratco", "commuterline",
    "divhumas_polri", "kai121", "suara_usu",
}

# =============================================================================
# HELPER
# =============================================================================

def parse_count(text: str) -> int:
    if not text:
        return 0
    text = text.strip().replace(",", "")
    try:
        if text.upper().endswith("K"):
            return int(float(text[:-1]) * 1_000)
        if text.upper().endswith("M"):
            return int(float(text[:-1]) * 1_000_000)
        return int(text)
    except ValueError:
        return 0


def is_media_account(username: str) -> bool:
    return username.lower() in MEDIA_ACCOUNTS


def apply_filter(tweet: dict) -> tuple[bool, str]:
    if tweet.get("tweet_type") == "retweet":
        return False, "retweet"
    if is_media_account(tweet.get("username", "")):
        return False, f"media(@{tweet.get('username', '')})"
    return True, ""


async def sudah_login(page) -> bool:
    try:
        await page.wait_for_selector(
            '[data-testid="SideNav_AccountSwitcher_Button"],'
            '[data-testid="AppTabBar_Home_Link"]',
            timeout=6_000
        )
        return True
    except Exception:
        return False

# =============================================================================
# AMBIL INFO TWEET INDUK
# =============================================================================

async def ambil_tweet_induk(page) -> dict:
    info = {
        "parent_tweet_id"     : "",
        "parent_username"     : "",
        "parent_display_name" : "",
        "parent_content"      : "",
        "parent_created_at"   : "",
        "parent_like_count"   : 0,
        "parent_retweet_count": 0,
        "parent_reply_count"  : 0,
        "parent_view_count"   : 0,
    }
    try:
        current_url = page.url
        match = re.search(r'/status/(\d+)', current_url)
        if match:
            info["parent_tweet_id"] = match.group(1)

        primary = await page.query_selector(
            '[data-testid="primaryColumn"] '
            '[data-testid="tweet"]:first-of-type'
        )
        if not primary:
            return info

        user_el = await primary.query_selector('[data-testid="User-Name"]')
        if user_el:
            user_link = await user_el.query_selector('a[href^="/"]')
            if user_link:
                u_href = await user_link.get_attribute("href") or ""
                info["parent_username"] = u_href.strip("/").split("/")[0]
            first_span = await user_el.query_selector("span > span")
            if first_span:
                info["parent_display_name"] = (
                    await first_span.inner_text()).strip()

        text_el = await primary.query_selector('[data-testid="tweetText"]')
        if text_el:
            info["parent_content"] = re.sub(
                r'\s+', ' ', (await text_el.inner_text()).strip()
            )

        time_el = await primary.query_selector("time[datetime]")
        if time_el:
            dt_str = await time_el.get_attribute("datetime") or ""
            try:
                dt = datetime.fromisoformat(dt_str.replace("Z", "+00:00"))
                info["parent_created_at"] = dt.strftime("%Y-%m-%d %H:%M:%S")
            except Exception:
                info["parent_created_at"] = dt_str

        async def get_m(testid):
            m = await primary.query_selector(f'[data-testid="{testid}"]')
            return parse_count((await m.inner_text()).strip()) if m else 0

        info["parent_like_count"]    = await get_m("like")
        info["parent_retweet_count"] = await get_m("retweet")
        info["parent_reply_count"]   = await get_m("reply")
    except Exception:
        pass
    return info

# =============================================================================
# EKSTRAK KOMENTAR DARI HALAMAN
# =============================================================================

async def ekstrak_replies(page, source_url: str,
                           source_label: str,
                           parent_info: dict) -> list[dict]:
    results   = []
    parent_id = parent_info.get("parent_tweet_id", "")

    try:
        await page.wait_for_selector('[data-testid="tweet"]', timeout=12_000)
    except PWTimeout:
        return results

    tweet_els = await page.query_selector_all('[data-testid="tweet"]')

    for el in tweet_els:
        try:
            link_el = await el.query_selector('a[href*="/status/"]')
            if not link_el:
                continue
            href  = await link_el.get_attribute("href") or ""
            match = re.search(r'/status/(\d+)', href)
            if not match:
                continue
            tweet_id  = match.group(1)
            tweet_url = f"https://x.com{href}"

            if tweet_id == parent_id:
                continue

            username = display_name = ""
            user_el  = await el.query_selector('[data-testid="User-Name"]')
            if user_el:
                user_link = await user_el.query_selector('a[href^="/"]')
                if user_link:
                    u_href   = await user_link.get_attribute("href") or ""
                    username = u_href.strip("/").split("/")[0]
                first_span = await user_el.query_selector("span > span")
                if first_span:
                    display_name = (await first_span.inner_text()).strip()

            content = ""
            text_el = await el.query_selector('[data-testid="tweetText"]')
            if text_el:
                content = re.sub(
                    r'\s+', ' ', (await text_el.inner_text()).strip()
                )
            if not content:
                continue

            created_at = created_date = created_time_str = ""
            time_el = await el.query_selector("time[datetime]")
            if time_el:
                dt_str = await time_el.get_attribute("datetime") or ""
                try:
                    dt = datetime.fromisoformat(dt_str.replace("Z", "+00:00"))
                    created_at       = dt.strftime("%Y-%m-%d %H:%M:%S")
                    created_date     = dt.strftime("%Y-%m-%d")
                    created_time_str = dt.strftime("%H:%M:%S")
                except Exception:
                    created_at = dt_str

            if created_date and created_date < SINCE_DATE:
                continue

            has_quoted = await el.query_selector(
                '[data-testid="tweet"] [role="link"] '
                '[data-testid="tweetText"]'
            )
            tweet_type = "quote" if has_quoted else "reply"

            async def get_metric(testid):
                m = await el.query_selector(f'[data-testid="{testid}"]')
                return parse_count((await m.inner_text()).strip()) if m else 0

            hashtags    = ", ".join(re.findall(r'#\w+', content))
            mentions    = ", ".join(re.findall(r'@\w+', content))
            media_count = len(await el.query_selector_all(
                '[data-testid="tweetPhoto"], video'
            ))

            results.append({
                "tweet_id"              : tweet_id,
                "url"                   : tweet_url,
                "tweet_type"            : tweet_type,
                "source_tweet_url"      : source_url,
                "source_label"          : source_label,
                "parent_tweet_id"       : parent_info.get("parent_tweet_id"),
                "parent_username"       : parent_info.get("parent_username"),
                "parent_content_preview": parent_info.get(
                                            "parent_content", "")[:100],
                "created_at"            : created_at,
                "created_date"          : created_date,
                "created_time"          : created_time_str,
                "content"               : content,
                "username"              : username,
                "display_name"          : display_name,
                "like_count"            : await get_metric("like"),
                "retweet_count"         : await get_metric("retweet"),
                "reply_count"           : await get_metric("reply"),
                "bookmark_count"        : await get_metric("bookmark"),
                "media_count"           : media_count,
                "hashtags"              : hashtags,
                "mentioned_users"       : mentions,
                # ── Kolom ABSA — diisi anotator ───────────────────────
                "preprocessed_text"     : "",
                "sentimen_a1"           : "",   # Anotator 1
                "aspek_a1"              : "",   # Anotator 1
                "sentimen_a2"           : "",   # Anotator 2
                "aspek_a2"              : "",   # Anotator 2
                "sentimen_final"        : "",   # Setelah kesepakatan
                "aspek_final"           : "",   # Setelah kesepakatan
                "catatan_anotator"      : "",   # Kasus ambigu / sarkasme
            })

        except Exception:
            continue

    return results

# =============================================================================
# SCRAPE SATU THREAD
# =============================================================================

async def scrape_thread(page, target: dict) -> tuple[list, dict]:
    url   = target["url"]
    label = target["label"]

    print(f"  Label  : {label}")
    print(f"  URL    : {url}")

    try:
        await page.goto(url, timeout=30_000, wait_until="domcontentloaded")
        await asyncio.sleep(4)
    except Exception as e:
        print(f"  ⚠ Gagal buka: {e}")
        return [], {}

    if "login" in page.url or "signin" in page.url:
        print("  ❌ Redirect ke login.")
        return [], {}

    parent_info = await ambil_tweet_induk(page)
    print(f"  Tweet induk  : @{parent_info.get('parent_username', '?')}")
    print(f"  Preview      : {parent_info.get('parent_content','')[:70]}...")
    print(f"  Reply count  : {parent_info.get('parent_reply_count', '?')}")

    seen_ids    = set()
    all_replies = []
    stat        = {"total_raw": 0, "dibuang_retweet": 0,
                   "dibuang_media": 0, "lolos": 0}
    empty_count = 0

    while len(all_replies) < MAX_REPLIES_PER_TWEET:
        batch = await ekstrak_replies(page, url, label, parent_info)
        new   = 0

        for tw in batch:
            if tw["tweet_id"] in seen_ids:
                continue
            seen_ids.add(tw["tweet_id"])
            stat["total_raw"] += 1

            lolos, alasan = apply_filter(tw)
            if not lolos:
                if alasan == "retweet":
                    stat["dibuang_retweet"] += 1
                else:
                    stat["dibuang_media"] += 1
                continue

            all_replies.append(tw)
            stat["lolos"] += 1
            new += 1

        if new > 0:
            empty_count = 0
            print(f"  ↳ {len(all_replies):>4} komentar (+{new})", flush=True)
        else:
            empty_count += 1
            if empty_count >= MAX_EMPTY_SCROLL:
                print(f"  ✓ Tidak ada komentar baru setelah "
                      f"{MAX_EMPTY_SCROLL}x scroll.")
                break

        if len(all_replies) >= MAX_REPLIES_PER_TWEET:
            print(f"  ✓ Batas {MAX_REPLIES_PER_TWEET} komentar tercapai.")
            break

        await page.evaluate("window.scrollTo(0, document.body.scrollHeight)")
        await asyncio.sleep(SCROLL_PAUSE_SEC)

    return all_replies, stat

# =============================================================================
# BUAT FILE XLSX ANOTASI DENGAN DROPDOWN VALIDASI
# =============================================================================

def buat_xlsx_anotasi(df: pd.DataFrame, output_path: str):
    """
    Membuat file Excel siap anotasi dengan:
    - Sheet 'Anotasi'   : data + dropdown sentimen & aspek per anotator
    - Sheet 'Panduan'   : panduan pengisian label untuk anotator
    - Sheet 'Referensi' : daftar label valid (sumber dropdown)
    """

    wb = Workbook()

    # ── Warna & Style ─────────────────────────────────────────────────────────
    # Header utama
    FILL_HEADER   = PatternFill("solid", start_color="1F3864")   # Biru gelap
    FONT_HEADER   = Font(name="Arial", bold=True, color="FFFFFF", size=10)
    # Kelompok kolom metadata (abu)
    FILL_META     = PatternFill("solid", start_color="D9D9D9")
    FONT_META     = Font(name="Arial", bold=True, color="000000", size=10)
    # Kelompok kolom anotator 1 (kuning)
    FILL_ANO1     = PatternFill("solid", start_color="FFF2CC")
    FONT_ANO1     = Font(name="Arial", bold=True, color="7F6000", size=10)
    # Kelompok kolom anotator 2 (hijau muda)
    FILL_ANO2     = PatternFill("solid", start_color="E2EFDA")
    FONT_ANO2     = Font(name="Arial", bold=True, color="375623", size=10)
    # Kelompok kolom final (biru muda)
    FILL_FINAL    = PatternFill("solid", start_color="DEEAF1")
    FONT_FINAL    = Font(name="Arial", bold=True, color="1F3864", size=10)
    # Data biasa
    FONT_DATA     = Font(name="Arial", size=9)
    ALIGN_WRAP    = Alignment(wrap_text=True, vertical="top")
    ALIGN_CENTER  = Alignment(horizontal="center", vertical="top")

    def thin_border():
        s = Side(style="thin", color="BFBFBF")
        return Border(left=s, right=s, top=s, bottom=s)

    # ══════════════════════════════════════════════════════════════════════════
    # SHEET 1 — REFERENSI (sumber dropdown, disembunyikan)
    # ══════════════════════════════════════════════════════════════════════════
    ws_ref = wb.active
    ws_ref.title = "Referensi"

    ws_ref["A1"] = "SENTIMEN"
    ws_ref["B1"] = "ASPEK"
    ws_ref["A1"].font = Font(bold=True)
    ws_ref["B1"].font = Font(bold=True)

    for i, s in enumerate(LABEL_SENTIMEN, 2):
        ws_ref[f"A{i}"] = s
    for i, a in enumerate(LABEL_ASPEK, 2):
        ws_ref[f"B{i}"] = a

    # ══════════════════════════════════════════════════════════════════════════
    # SHEET 2 — PANDUAN ANOTASI
    # ══════════════════════════════════════════════════════════════════════════
    ws_panduan        = wb.create_sheet("Panduan")
    ws_panduan.column_dimensions["A"].width = 20
    ws_panduan.column_dimensions["B"].width = 60
    ws_panduan.column_dimensions["C"].width = 50

    def tulis_panduan(ws):
        judul_fill = PatternFill("solid", start_color="1F3864")
        judul_font = Font(name="Arial", bold=True, color="FFFFFF", size=12)
        sub_fill   = PatternFill("solid", start_color="BDD7EE")
        sub_font   = Font(name="Arial", bold=True, size=10)
        isi_font   = Font(name="Arial", size=9)

        r = 1
        ws.merge_cells(f"A{r}:C{r}")
        ws[f"A{r}"] = "PANDUAN ANOTASI — ABSA SENTIMEN KAI BEKASI TIMUR 2026"
        ws[f"A{r}"].fill = judul_fill
        ws[f"A{r}"].font = judul_font
        ws[f"A{r}"].alignment = Alignment(horizontal="center")
        ws.row_dimensions[r].height = 25

        r += 1
        ws.merge_cells(f"A{r}:C{r}")
        ws[f"A{r}"] = (
            "Fokus penelitian: Sentimen masyarakat terhadap KAI sebagai "
            "institusi — BUKAN terhadap korban atau kejadian secara umum."
        )
        ws[f"A{r}"].font = Font(name="Arial", italic=True, size=9, color="FF0000")
        ws.row_dimensions[r].height = 20

        # ── LABEL SENTIMEN ────────────────────────────────────────────────────
        r += 2
        ws.merge_cells(f"A{r}:C{r}")
        ws[f"A{r}"] = "A. LABEL SENTIMEN"
        ws[f"A{r}"].fill = sub_fill
        ws[f"A{r}"].font = sub_font

        headers = ["Label", "Definisi", "Contoh Tweet"]
        r += 1
        for col, h in enumerate(headers, 1):
            c = ws.cell(row=r, column=col, value=h)
            c.font = Font(bold=True, size=9)
            c.fill = PatternFill("solid", start_color="D9D9D9")

        sentimen_data = [
            ("positif",
             "Tweet mengandung apresiasi, dukungan, atau pujian terhadap "
             "tindakan/respons KAI",
             '"KAI langsung turun tangan evakuasi, cukup sigap"'),
            ("negatif",
             "Tweet mengandung kritik, kekecewaan, kemarahan, atau tuntutan "
             "terhadap KAI",
             '"Masinis KAI lalai, SOP jelas dilanggar. Memalukan!"'),
            ("netral",
             "Tweet berisi pernyataan faktual tanpa penilaian positif/negatif "
             "yang jelas terhadap KAI. Termasuk ekspresi doa/belasungkawa umum.",
             '"KAI menyatakan akan memberikan santunan kepada korban"'),
        ]
        for s_label, s_def, s_contoh in sentimen_data:
            r += 1
            ws.cell(row=r, column=1, value=s_label).font = Font(bold=True, size=9)
            ws.cell(row=r, column=2, value=s_def).font   = isi_font
            ws.cell(row=r, column=3, value=s_contoh).font = Font(
                name="Arial", size=9, italic=True)
            ws.row_dimensions[r].height = 30
            for col in range(1, 4):
                ws.cell(row=r, column=col).alignment = Alignment(
                    wrap_text=True, vertical="top")

        # ── LABEL ASPEK ───────────────────────────────────────────────────────
        r += 2
        ws.merge_cells(f"A{r}:C{r}")
        ws[f"A{r}"] = "B. LABEL ASPEK"
        ws[f"A{r}"].fill = sub_fill
        ws[f"A{r}"].font = sub_font

        r += 1
        for col, h in enumerate(headers, 1):
            c = ws.cell(row=r, column=col, value=h)
            c.font = Font(bold=True, size=9)
            c.fill = PatternFill("solid", start_color="D9D9D9")

        aspek_data = [
            ("prasarana",
             "Tweet menyorot masalah rel, sistem sinyal, infrastruktur "
             "jalur kereta api",
             '"Sistem sinyal KAI sudah ketinggalan zaman, kenapa tidak diupgrade?"'),
            ("sarana",
             "Tweet menyorot kondisi fisik kereta, gerbong, lokomotif, "
             "perawatan armada",
             '"Rem KA Argo Bromo harusnya dicek rutin, ini kelalaian teknis"'),
            ("sdm_operator",
             "Tweet menyorot masinis, PPKA, atau petugas operasional KAI",
             '"Masinis harusnya lebih waspada. Ini murni human error"'),
            ("faktor_eksternal",
             "Tweet menyorot peran taksi, pihak luar, atau faktor di luar "
             "kendali KAI",
             '"Taksi harusnya tidak parkir di jalur itu, ini salah sopirnya"'),
            ("kebijakan",
             "Tweet menyorot SOP, keputusan direksi, manajemen krisis, "
             "atau respons resmi KAI",
             '"Bobby Rasyidin harusnya mundur, manajemen KAI gagal total"'),
            ("tidak_relevan",
             "Tweet tidak menunjuk aspek spesifik KAI manapun. Umumnya "
             "ekspresi duka/shock yang tidak menyebut pihak yang bertanggung jawab.",
             '"Innalillahi. Semoga semua dalam lindungan Allah"'),
        ]
        for a_label, a_def, a_contoh in aspek_data:
            r += 1
            ws.cell(row=r, column=1, value=a_label).font = Font(bold=True, size=9)
            ws.cell(row=r, column=2, value=a_def).font   = isi_font
            ws.cell(row=r, column=3, value=a_contoh).font = Font(
                name="Arial", size=9, italic=True)
            ws.row_dimensions[r].height = 35
            for col in range(1, 4):
                ws.cell(row=r, column=col).alignment = Alignment(
                    wrap_text=True, vertical="top")

        # ── ATURAN UMUM ───────────────────────────────────────────────────────
        r += 2
        ws.merge_cells(f"A{r}:C{r}")
        ws[f"A{r}"] = "C. ATURAN UMUM ANOTASI"
        ws[f"A{r}"].fill = sub_fill
        ws[f"A{r}"].font = sub_font

        aturan = [
            "1. Sentimen diukur terhadap KAI sebagai institusi, BUKAN terhadap korban.",
            "2. Jika tweet ambigu atau sarkasme, tandai di kolom 'catatan_anotator'.",
            "3. Jika aspek tidak jelas → pilih 'tidak_relevan'.",
            "4. Jika tidak sepakat dengan anotator lain → kosongkan kolom 'final', "
               "diskusikan dulu.",
            "5. Setiap anotator mengisi kolom masing-masing (A1 atau A2) "
               "tanpa melihat isian anotator lain terlebih dahulu.",
        ]
        for aturan_text in aturan:
            r += 1
            ws.merge_cells(f"A{r}:C{r}")
            ws[f"A{r}"] = aturan_text
            ws[f"A{r}"].font = isi_font
            ws[f"A{r}"].alignment = Alignment(wrap_text=True)
            ws.row_dimensions[r].height = 25

    tulis_panduan(ws_panduan)

    # ══════════════════════════════════════════════════════════════════════════
    # SHEET 3 — ANOTASI (sheet utama)
    # ══════════════════════════════════════════════════════════════════════════
    ws = wb.create_sheet("Anotasi")

    # Definisi kolom
    # Kolom dikelompokkan: Metadata | Konten | Anotator 1 | Anotator 2 | Final
    KOLOM = [
        # (header, lebar, kelompok)
        ("No",                    5,   "meta"),
        ("tweet_id",              20,  "meta"),
        ("source_label",          28,  "meta"),
        ("created_at",            18,  "meta"),
        ("username",              16,  "meta"),
        ("tweet_type",            10,  "meta"),
        ("parent_username",       16,  "meta"),
        ("parent_content_preview",35,  "meta"),
        ("content",               55,  "konten"),
        ("preprocessed_text",     55,  "konten"),
        ("sentimen_a1",           14,  "ano1"),
        ("aspek_a1",              18,  "ano1"),
        ("sentimen_a2",           14,  "ano2"),
        ("aspek_a2",              18,  "ano2"),
        ("sentimen_final",        14,  "final"),
        ("aspek_final",           18,  "final"),
        ("catatan_anotator",      35,  "final"),
    ]

    FILL_MAP = {
        "meta"   : FILL_META,
        "konten" : PatternFill("solid", start_color="F2F2F2"),
        "ano1"   : FILL_ANO1,
        "ano2"   : FILL_ANO2,
        "final"  : FILL_FINAL,
    }
    FONT_MAP = {
        "meta"   : FONT_META,
        "konten" : Font(name="Arial", bold=True, size=10),
        "ano1"   : FONT_ANO1,
        "ano2"   : FONT_ANO2,
        "final"  : FONT_FINAL,
    }

    # ── Baris header kelompok (baris 1) ──────────────────────────────────────
    grup_label = {
        "meta"   : "METADATA",
        "konten" : "KONTEN TWEET",
        "ano1"   : "ANOTATOR 1",
        "ano2"   : "ANOTATOR 2",
        "final"  : "LABEL FINAL & CATATAN",
    }
    urutan_grup = ["meta", "konten", "ano1", "ano2", "final"]
    grup_mulai  = {}
    grup_selesai = {}
    for col_idx, (_, _, grp) in enumerate(KOLOM, 1):
        if grp not in grup_mulai:
            grup_mulai[grp]   = col_idx
        grup_selesai[grp] = col_idx

    for grp in urutan_grup:
        start = grup_mulai[grp]
        end   = grup_selesai[grp]
        if start == end:
            cell = ws.cell(row=1, column=start, value=grup_label[grp])
        else:
            ws.merge_cells(
                start_row=1, start_column=start,
                end_row=1,   end_column=end
            )
            cell = ws.cell(row=1, column=start, value=grup_label[grp])
        cell.fill      = FILL_MAP[grp]
        cell.font      = Font(name="Arial", bold=True,
                              color=FONT_MAP[grp].color, size=11)
        cell.alignment = Alignment(horizontal="center", vertical="center")
    ws.row_dimensions[1].height = 22

    # ── Baris header kolom (baris 2) ──────────────────────────────────────────
    for col_idx, (header, lebar, grp) in enumerate(KOLOM, 1):
        cell = ws.cell(row=2, column=col_idx, value=header)
        cell.fill      = FILL_MAP[grp]
        cell.font      = FONT_MAP[grp]
        cell.alignment = Alignment(horizontal="center", vertical="center",
                                   wrap_text=True)
        cell.border    = thin_border()
        col_letter = get_column_letter(col_idx)
        ws.column_dimensions[col_letter].width = lebar
    ws.row_dimensions[2].height = 30

    # ── Isi data ───────────────────────────────────────────────────────────────
    kolom_headers = [k[0] for k in KOLOM]

    for row_idx, row_data in enumerate(df.itertuples(index=False), 3):
        row_dict = row_data._asdict()

        for col_idx, (header, _, grp) in enumerate(KOLOM, 1):
            if header == "No":
                val = row_idx - 2
            else:
                val = row_dict.get(header, "")
                if pd.isna(val):
                    val = ""

            cell = ws.cell(row=row_idx, column=col_idx, value=val)
            cell.font      = FONT_DATA
            cell.border    = thin_border()
            cell.alignment = (ALIGN_WRAP if header in
                              ("content", "preprocessed_text",
                               "parent_content_preview", "catatan_anotator")
                              else ALIGN_CENTER)

        ws.row_dimensions[row_idx].height = 60

    # ── Dropdown validasi sentimen & aspek ────────────────────────────────────
    n_data    = len(df)
    last_row  = 2 + n_data

    # Sentimen — Anotator 1 (kolom K = 11)
    dv_sent_a1 = DataValidation(
        type="list",
        formula1="Referensi!$A$2:$A$4",
        allow_blank=True,
        showDropDown=False,
        showErrorMessage=True,
        errorTitle="Label Tidak Valid",
        error=f"Pilih salah satu: {', '.join(LABEL_SENTIMEN)}",
    )
    ws.add_data_validation(dv_sent_a1)
    dv_sent_a1.sqref = f"K3:K{last_row}"

    # Aspek — Anotator 1 (kolom L = 12)
    dv_aspek_a1 = DataValidation(
        type="list",
        formula1="Referensi!$B$2:$B$7",
        allow_blank=True,
        showDropDown=False,
        showErrorMessage=True,
        errorTitle="Label Tidak Valid",
        error=f"Pilih salah satu: {', '.join(LABEL_ASPEK)}",
    )
    ws.add_data_validation(dv_aspek_a1)
    dv_aspek_a1.sqref = f"L3:L{last_row}"

    # Sentimen — Anotator 2 (kolom M = 13)
    dv_sent_a2 = DataValidation(
        type="list",
        formula1="Referensi!$A$2:$A$4",
        allow_blank=True,
        showDropDown=False,
    )
    ws.add_data_validation(dv_sent_a2)
    dv_sent_a2.sqref = f"M3:M{last_row}"

    # Aspek — Anotator 2 (kolom N = 14)
    dv_aspek_a2 = DataValidation(
        type="list",
        formula1="Referensi!$B$2:$B$7",
        allow_blank=True,
        showDropDown=False,
    )
    ws.add_data_validation(dv_aspek_a2)
    dv_aspek_a2.sqref = f"N3:N{last_row}"

    # Sentimen Final (kolom O = 15)
    dv_sent_f = DataValidation(
        type="list",
        formula1="Referensi!$A$2:$A$4",
        allow_blank=True,
        showDropDown=False,
    )
    ws.add_data_validation(dv_sent_f)
    dv_sent_f.sqref = f"O3:O{last_row}"

    # Aspek Final (kolom P = 16)
    dv_aspek_f = DataValidation(
        type="list",
        formula1="Referensi!$B$2:$B$7",
        allow_blank=True,
        showDropDown=False,
    )
    ws.add_data_validation(dv_aspek_f)
    dv_aspek_f.sqref = f"P3:P{last_row}"

    # ── Freeze panes & filter ─────────────────────────────────────────────────
    ws.freeze_panes = "A3"   # Beku header
    ws.auto_filter.ref = f"A2:{get_column_letter(len(KOLOM))}2"

    # ── Reorder sheet ────────────────────────────────────────────────────────
    wb.move_sheet("Anotasi",  offset=-2)   # Jadikan sheet pertama
    wb.move_sheet("Panduan",  offset=0)
    wb.move_sheet("Referensi", offset=2)

    wb.save(output_path)
    print(f"  ✅ XLSX anotasi tersimpan → {output_path}")
    print(f"     Sheet: Anotasi | Panduan | Referensi")
    print(f"     Dropdown: sentimen ({', '.join(LABEL_SENTIMEN)}) "
          f"& aspek ({len(LABEL_ASPEK)} pilihan)")


# =============================================================================
# MAIN
# =============================================================================

async def main():
    if not TARGET_TWEETS:
        print("❌ TARGET_TWEETS kosong!")
        return

    print("=" * 65)
    print("  SCRAPING THREAD  |  SENTIMEN KAI BEKASI TIMUR 2026")
    print("=" * 65)
    print(f"  Target  : {len(TARGET_TWEETS)} tweet")
    print(f"  Periode : {SINCE_DATE}  →  {UNTIL_DATE}")
    print(f"  Max     : {MAX_REPLIES_PER_TWEET} komentar/tweet")
    print(f"  Output  : CSV (raw) + XLSX (siap anotasi ABSA)")
    print("=" * 65)

    async with async_playwright() as p:
        context = await p.chromium.launch_persistent_context(
            user_data_dir       = PROFILE_DIR,
            headless            = False,
            args                = [
                "--start-maximized",
                "--disable-blink-features=AutomationControlled",
            ],
            ignore_default_args = ["--enable-automation"],
            viewport            = {"width": 1280, "height": 900},
            user_agent          = (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/124.0.0.0 Safari/537.36"
            ),
        )

        page = context.pages[0] if context.pages else await context.new_page()

        print("\n[CEK] Membuka Twitter/X...")
        await page.goto("https://x.com/home", wait_until="domcontentloaded")
        await asyncio.sleep(3)

        if not await sudah_login(page):
            print("\n" + "─" * 65)
            print("  LOGIN DIPERLUKAN")
            input("  >>> Login di browser lalu tekan ENTER: ")
            await asyncio.sleep(2)
            if not await sudah_login(page):
                print("  ❌ Login gagal.")
                await context.close()
                return
            print("  ✅ Login berhasil!\n")
        else:
            print("  ✅ Sesi valid!\n")

        all_data     = []
        summary_rows = []

        for idx, target in enumerate(TARGET_TWEETS, 1):
            print(f"\n{'─'*65}")
            print(f"[{idx:02d}/{len(TARGET_TWEETS)}] Scraping thread...")

            t0 = time.time()
            replies, stat = await scrape_thread(page, target)
            elapsed = time.time() - t0

            summary_rows.append({
                "no"             : idx,
                "source_label"   : target["label"],
                "source_url"     : target["url"],
                "total_raw"      : stat.get("total_raw", 0),
                "dibuang_retweet": stat.get("dibuang_retweet", 0),
                "dibuang_media"  : stat.get("dibuang_media", 0),
                "lolos"          : len(replies),
                "elapsed_sec"    : round(elapsed, 1),
                "scraped_at"     : datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            })

            if replies:
                df_t   = pd.DataFrame(replies)
                path_t = os.path.join(
                    OUTPUT_FOLDER,
                    f"thread_{idx:02d}_{target['label'][:40]}.csv"
                )
                df_t.to_csv(path_t, index=False, encoding="utf-8-sig")
                print(f"  ✅ {len(replies):,} komentar → {path_t} ({elapsed:.1f}s)")
                all_data.extend(replies)
            else:
                print(f"  ℹ️  0 komentar ({elapsed:.1f}s)")

            if idx < len(TARGET_TWEETS):
                print(f"  ⏳ Jeda {DELAY_BETWEEN_TWEET}s...")
                await asyncio.sleep(DELAY_BETWEEN_TWEET)

        await context.close()

    # ── Finalisasi ─────────────────────────────────────────────────────────────
    print(f"\n{'='*65}")
    print("  FINALISASI DATASET")
    print(f"{'='*65}")

    if all_data:
        df_all  = pd.DataFrame(all_data)
        raw_cnt = len(df_all)
        df_all.drop_duplicates(subset=["tweet_id"], inplace=True)
        uniq_cnt = len(df_all)
        df_all.sort_values("created_at", ascending=True, inplace=True)
        df_all.reset_index(drop=True, inplace=True)

        # Simpan CSV mentah
        merged = os.path.join(OUTPUT_FOLDER, "dataset_thread_merged.csv")
        df_all.to_csv(merged, index=False, encoding="utf-8-sig")

        # Simpan ringkasan
        pd.DataFrame(summary_rows).to_csv(
            os.path.join(OUTPUT_FOLDER, "ringkasan_thread.csv"),
            index=False, encoding="utf-8-sig"
        )

        # Buat XLSX anotasi
        print("\n[XLSX] Membuat file anotasi...")
        xlsx_path = os.path.join(OUTPUT_FOLDER, "dataset_anotasi_ABSA.xlsx")
        buat_xlsx_anotasi(df_all, xlsx_path)

        # Laporan akhir
        print(f"\n  Total komentar (raw)   : {raw_cnt:,}")
        print(f"  Komentar unik          : {uniq_cnt:,}")

        src_dist = df_all["source_label"].value_counts()
        print(f"\n  Distribusi per thread:")
        max_cnt = src_dist.max()
        for src, cnt in src_dist.items():
            bar = "█" * max(1, cnt * 25 // max_cnt)
            print(f"    {src[:38]:38s} {cnt:>4,}  {bar}")

        print(f"\n  📁 File output:")
        print(f"     ├── {merged}")
        print(f"     ├── {xlsx_path}  ← siap anotasi")
        print(f"     ├── {OUTPUT_FOLDER}/ringkasan_thread.csv")
        print(f"     └── thread_[no]_[label].csv")

    else:
        print("\n  Tidak ada data terkumpul.")

    print(f"\n{'='*65}")
    print("  SELESAI")
    print(f"{'='*65}")


if __name__ == "__main__":
    asyncio.run(main())
