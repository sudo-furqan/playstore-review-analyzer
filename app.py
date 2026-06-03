import streamlit as st
import pandas as pd
import re
import requests
import math
import io
from collections import Counter
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory

# ─────────────────────────────────────────────
# KONFIGURASI HALAMAN
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Play Store Review Analyzer",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700;800&display=swap');

    html, body, [class*="css"] { font-family: 'Plus Jakarta Sans', sans-serif; }

    .header-wrap {
        background: linear-gradient(135deg, #01875f 0%, #013220 100%);
        padding: 2.2rem 2rem;
        border-radius: 18px;
        color: white;
        margin-bottom: 1.8rem;
        position: relative;
        overflow: hidden;
    }
    .header-wrap::after {
        content: '';
        position: absolute;
        width: 350px; height: 350px;
        background: radial-gradient(circle, rgba(255,255,255,0.08) 0%, transparent 70%);
        top: -80px; right: -80px;
        border-radius: 50%;
    }
    .header-title { font-size: 2.4rem; font-weight: 800; letter-spacing: -1px; margin: 0; }
    .header-sub   { font-size: 0.95rem; opacity: 0.8; margin-top: 0.3rem; }

    .stButton>button {
        background: linear-gradient(90deg, #01875f, #1a73e8) !important;
        color: white !important; border: none !important;
        padding: 0.55rem 2rem !important; border-radius: 10px !important;
        font-weight: 600 !important; transition: all .25s !important;
        box-shadow: 0 4px 14px rgba(1,135,95,.35) !important;
    }
    .stButton>button:hover { transform: translateY(-2px) !important; }

    .metric-card {
        background: white; border-radius: 14px; padding: 1rem 1.2rem;
        border: 1px solid #e8eaed; box-shadow: 0 2px 8px rgba(0,0,0,.06);
        text-align: center;
    }
    .metric-card .val { font-size: 2rem; font-weight: 800; }
    .metric-card .lbl { font-size: 0.78rem; color: #5f6368; margin-top: .1rem; }

    .badge {
        display: inline-block; padding: .3rem .75rem; border-radius: 20px;
        font-size: .8rem; font-weight: 600; margin: .15rem;
        background: #f1f3f4; color: #3c4043; border: 1px solid #dadce0;
    }
    .badge-pos { background:#e6f4ea; color:#137333; border-color:#a8d5b5; }
    .badge-neg { background:#fce8e6; color:#c5221f; border-color:#f5b8b5; }

    .step-box {
        background:#f8f9fa; border-radius:12px; padding:1rem 1.2rem;
        margin-bottom:1rem; border-left:4px solid #01875f;
    }
    .step-box .step-lbl { font-size:.78rem; color:#01875f; font-weight:700; text-transform:uppercase; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# SASTRAWI TOOLS (CACHED)
# ─────────────────────────────────────────────
@st.cache_resource
def get_nlp_tools():
    stemmer = StemmerFactory().create_stemmer()
    sw_remover = StopWordRemoverFactory().create_stop_word_remover()
    return stemmer, sw_remover

stemmer, sw_remover = get_nlp_tools()

# ─────────────────────────────────────────────
# KAMUS SLANG / SINGKATAN (100+ entri)
# ─────────────────────────────────────────────
SLANG_DICT = {
    # pronoun & sambung
    "yg":"yang","dgn":"dengan","tp":"tapi","krn":"karena","karna":"karena",
    "klo":"kalau","kalo":"kalau","aja":"saja","jg":"juga","juga":"juga",
    "udh":"sudah","udah":"sudah","sdh":"sudah","blm":"belum","belom":"belum",
    "dr":"dari","dlm":"dalam","pd":"pada","utk":"untuk","tuk":"untuk",
    "spy":"supaya","sm":"sama","ke-":"ke","pke":"pakai","pake":"pakai",
    # negasi & intensifier
    "ga":"tidak","gk":"tidak","gak":"tidak","ngga":"tidak","nggak":"tidak",
    "enggak":"tidak","bgt":"banget","bngt":"banget","bet":"banget","pol":"sekali",
    "sgt":"sangat","trlalu":"terlalu","ttp":"tetap","msh":"masih","ttg":"tentang",
    # aplikasi & teknis
    "apk":"aplikasi","app":"aplikasi","apl":"aplikasi","hp":"handphone",
    "kontek":"koneksi","inet":"internet","wifi":"wifi","sinyal":"sinyal",
    "eror":"error","eroor":"error","galat":"error","bug":"bug",
    "fc":"keluar sendiri","forceclose":"keluar sendiri","force close":"keluar sendiri",
    "loading":"memuat","lag":"lambat","lemot":"lambat","slow":"lambat","lelet":"lambat",
    "boros":"boros","hang":"macet","ngehang":"macet","ngelag":"lambat",
    "update":"pembaruan","updet":"pembaruan","upgred":"pembaruan",
    "install":"pasang","instal":"pasang","uninstal":"hapus",
    "down":"tidak bisa diakses","crash":"berhenti tiba tiba",
    "notif":"notifikasi","noti":"notifikasi","spam":"pesan berulang",
    # sentimen slang positif
    "mantap":"bagus","mantul":"bagus","ok":"bagus","oke":"bagus","oks":"bagus",
    "baguss":"bagus","baguus":"bagus","sip":"bagus","siip":"bagus",
    "jos":"bagus","joss":"bagus","keren":"keren","kereen":"keren","asik":"menyenangkan",
    "asoy":"menyenangkan","gokil":"hebat","gilak":"hebat","top":"terbaik",
    "recommended":"rekomendasi","rekomen":"rekomendasi","recommend":"rekomendasi",
    "helpful":"membantu","worth":"sepadan","worth it":"sepadan",
    # sentimen slang negatif
    "nyesel":"menyesal","sesel":"menyesal","nyesal":"menyesal",
    "kesel":"kesal","sebel":"kesal","BT":"kesal","bt":"kesal",
    "parah":"buruk","payah":"buruk","zonk":"mengecewakan","kecewa":"kecewa",
    "cape":"lelah","ribet":"rumit","susah":"sulit","males":"malas",
    "bosen":"bosan","jengkel":"jengkel",
    # keuangan & iklan
    "iklan":"iklan","ads":"iklan","banner":"iklan",
    "premium":"berbayar","bayar":"bayar","gratis":"gratis","free":"gratis",
    "koin":"koin","poin":"poin","saldo":"saldo","topup":"isi ulang","top up":"isi ulang",
    "duit":"uang","duwit":"uang","harga":"harga","murah":"murah","mahal":"mahal",
    # aksi reviewer
    "bintang":"bintang","rate":"penilaian","rating":"penilaian",
    "review":"ulasan","komen":"komentar","feedback":"masukan",
    "hapus":"hapus","download":"unduh","donlod":"unduh",
    "log in":"masuk","login":"masuk","sign in":"masuk","sign up":"daftar",
}

# ─────────────────────────────────────────────
# LEKSIKON SENTIMEN DEFAULT
# ─────────────────────────────────────────────
DEFAULT_POSITIVE = [
    "baik","bagus","senang","bahagia","indah","suka","puas","hebat","keren",
    "aman","sukses","gembira","damai","ramah","membantu","mudah","nyaman",
    "untung","kreatif","bersih","positif","rekomendasi","terbaik","sepadan",
    "menyenangkan","praktis","cepat","stabil","lengkap","lancar","ringan",
]
DEFAULT_NEGATIVE = [
    "buruk","jelek","sedih","benci","marah","susah","kecewa","kesal",
    "gagal","rugi","sakit","takut","bahaya","lemah","salah","sulit",
    "lambat","mahal","rusak","kotor","negatif","bosan","menyesal","jengkel",
    "mengecewakan","rumit","lambat","berhenti","macet","mengganggu","boros",
]

# ─────────────────────────────────────────────
# KAMUS NEGASI
# ─────────────────────────────────────────────
NEGATION_WORDS = {"tidak","bukan","belum","kurang","tanpa","jangan","hampir","nyaris"}

# ─────────────────────────────────────────────
# ASPEK KATEGORI
# ─────────────────────────────────────────────
ASPECT_RULES = {
    "Performa & Bug": [
        "error","bug","lambat","macet","lag","crash","loading","berat","lelet",
        "keluar sendiri","berhenti","hang","memuat","tidak bisa diakses",
    ],
    "Tampilan & UI/UX": [
        "tampilan","desain","ui","ux","warna","tata letak","grafis","font",
        "gambar","layar","gelap","terang","tema","antarmuka","ikon",
    ],
    "Iklan, Biaya & Transaksi": [
        "iklan","bayar","murah","mahal","gratis","isi ulang","koin","poin",
        "uang","harga","langganan","berbayar","saldo","transaksi","gagal bayar",
    ],
    "Fitur & Notifikasi": [
        "fitur","pembaruan","fungsi","notifikasi","pesan","chat","kirim",
        "unduh","pasang","akun","masuk","daftar","filter","pencarian",
    ],
    "Keamanan & Privasi": [
        "keamanan","privasi","data","bocor","hack","aman","password","kata sandi",
        "verifikasi","otp","pin","akun diretas",
    ],
    "Layanan Pelanggan": [
        "cs","customer service","layanan","respon","lambat balas","tidak direspons",
        "support","bantuan","kontak","komplain","laporan",
    ],
}

# ─────────────────────────────────────────────
# TEMPLATE ULASAN
# ─────────────────────────────────────────────
TEMPLATES = {
    "Pujian Fitur & Desain": (
        "Desain UI apk ini keren banget, tampilannya bersih dan rapi. Fiturnya lengkap, "
        "performa cepet, gak lemot sama sekali. Mantap! Recommended bgt buat yang lagi cari "
        "aplikasi buat kerja harian. Udah seminggu pake dan puas banget."
    ),
    "Keluhan Bug & Force Close": (
        "Parah banget apk ini, sering fc sendiri pas lagi di tengah transaksi. "
        "Lemot bgt loadingnya padahal sinyal bagus. Bug-nya banyak, udah lapor ke CS "
        "tapi ga direspons sampe sekarang. Nyesel install aplikasi ini."
    ),
    "Masalah Iklan Berlebihan": (
        "Sebenernya apk ini berguna bgt, tp iklannya kebanyakan dan muncul tiba-tiba "
        "bahkan pas lagi ngetik pesan. Ngganggu banget. Mau hilangin iklan harus bayar "
        "premium yg mahal. Gak worth sama sekali."
    ),
    "Keluhan Keamanan Akun": (
        "Akun saya tiba-tiba diretas dan saldo hilang semua. Udah lapor ke CS tapi "
        "respon lambat banget, hampir seminggu ga ada balasan. Fitur keamanan apk ini "
        "sangat kurang, harap diperbaiki segera."
    ),
    "Saran & Masukan (Netral)": (
        "Aplikasi udah bagus dan stabil. Tp klo bisa ditambahin fitur ekspor laporan ke PDF "
        "dan dark mode di update berikutnya, pasti makin mantap. Overall sip lah, "
        "perlu sedikit penyempurnaan aja."
    ),
}

# ─────────────────────────────────────────────
# FUNGSI HELPER NLP
# ─────────────────────────────────────────────
def clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def normalize_slang(text: str, slang: dict) -> str:
    words = text.split()
    return " ".join(slang.get(w, w) for w in words)

def classify_aspects(text: str) -> list:
    found = []
    for cat, kws in ASPECT_RULES.items():
        for kw in kws:
            if re.search(rf'\b{re.escape(kw)}\b', text):
                found.append(cat)
                break
    return found if found else ["Umum / Feedback Lainnya"]

def predict_rating(score: int) -> tuple:
    if score <= -3: return "Bintang 1 - Sangat Kecewa",  1, "#c5221f"
    if score == -2: return "Bintang 2 - Kecewa",          2, "#e67e22"
    if score == -1: return "Bintang 3 - Kurang Puas",     3, "#f1c40f"
    if score ==  0: return "Bintang 3 - Netral",          3, "#f1c40f"
    if score ==  1: return "Bintang 4 - Puas",            4, "#2ecc71"
    return              "Bintang 5 - Sangat Puas",        5, "#01875f"

def analyze_sentiment(tokens: list, pos_lex: set, neg_lex: set) -> tuple:
    """Analisis sentimen dengan Negation Handling (jendela 2 kata)."""
    pos_matches, neg_matches = [], []
    score = 0
    stem_cache = {}

    for i, token in enumerate(tokens):
        if token not in stem_cache:
            stem_cache[token] = stemmer.stem(token)
        stemmed = stem_cache[token]

        is_pos = stemmed in pos_lex
        is_neg = stemmed in neg_lex
        if not (is_pos or is_neg):
            continue

        negated, negator = False, ""
        for offset in (1, 2):
            if i - offset >= 0 and tokens[i - offset] in NEGATION_WORDS:
                negated, negator = True, tokens[i - offset]
                break

        if is_pos:
            if negated:
                neg_matches.append(f"{negator} {token}")
                score -= 1
            else:
                pos_matches.append(token)
                score += 1
        else:
            if negated:
                pos_matches.append(f"{negator} {token}")
                score += 1
            else:
                neg_matches.append(token)
                score -= 1

    if score > 0:   label, color = "Positif", "#2ecc71"
    elif score < 0: label, color = "Negatif", "#e74c3c"
    else:           label, color = "Netral",  "#f1c40f"

    return label, score, pos_matches, neg_matches, color

# ─────────────────────────────────────────────
# TF-IDF
# ─────────────────────────────────────────────
CORPUS_RAW = [
    "Aplikasi sangat bagus membantu melakukan transaksi setiap hari.",
    "Sering force close sendiri dan lemot banget saat loading.",
    "Banyak iklan mengganggu tidak nyaman memakai aplikasi.",
    "Tampilan desain UI sangat menarik warna bersih menu rapi.",
    "Tolong tambahkan fitur baru di pembaruan versi selanjutnya.",
    "Aplikasi jelek sekali transaksi gagal terus uang koin tidak masuk.",
    "Performa buruk setelah update malah lambat dan sering crash.",
    "Desain antarmuka UI memudahkan pengguna pemula.",
    "Iklan terlalu banyak bayar premium terlalu mahal.",
    "Fitur login error terus tidak bisa daftar akun baru.",
    "Sangat puas dengan layanan cepat dan responsif.",
    "Notifikasi spam terus tidak bisa dimatikan sangat mengganggu.",
    "Akun saya diretas saldo hilang keamanan sangat kurang.",
    "Customer service sangat lambat merespons laporan saya.",
    "Aplikasi stabil ringan tidak boros baterai recommended.",
    "Pas mau bayar tiba-tiba error transaksi gagal uang sudah terpotong.",
    "Fitur pencarian tidak berfungsi sudah update masih bermasalah.",
    "Dark mode bagus sekali mata tidak lelah saat dipakai malam hari.",
    "Setelah update terbaru aplikasi malah makin lemot dan sering error.",
    "Tolong perbaiki fitur notifikasi yang tidak muncul sama sekali.",
    "Sangat membantu pekerjaan saya setiap hari aplikasi terbaik.",
    "Baterai cepat habis saat menggunakan aplikasi ini ada masalah.",
    "Pelayanan CS sangat ramah masalah cepat diselesaikan terima kasih.",
    "Iklan muncul terus bahkan saat sedang mengetik sangat mengganggu.",
    "Fitur transfer antar bank sangat mudah dan cepat tanpa masalah.",
    "Tampilan tidak menarik sama sekali perlu didesain ulang segera.",
    "Aplikasi bagus tapi perlu ditambah fitur ekspor data ke excel.",
    "Sangat kecewa akun tiba-tiba terblokir tanpa alasan yang jelas.",
    "Loading lama sekali padahal koneksi internet saya sangat bagus.",
    "Update terbaru membuat aplikasi lebih ringan dan cepat bagus sekali.",
]

@st.cache_resource
def build_corpus(_stemmer, _sw_remover):
    corpus = []
    for doc in CORPUS_RAW:
        cleaned  = clean_text(doc)
        normed   = normalize_slang(cleaned, SLANG_DICT)
        filtered = _sw_remover.remove(normed)
        stemmed  = _stemmer.stem(filtered)
        corpus.append(stemmed.split())
    return corpus

def tfidf_keywords(user_tokens: list, corpus: list, top_n: int = 10) -> pd.DataFrame:
    all_docs = corpus + [user_tokens]
    N = len(all_docs)
    unique = set(user_tokens)
    df_count = {w: sum(1 for doc in all_docs if w in doc) for w in unique}
    tf = Counter(user_tokens)
    scores = {w: tf[w] * (math.log((1 + N) / (1 + df_count[w])) + 1) for w in unique}
    top = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_n]
    result = pd.DataFrame(top, columns=["Kata Kunci", "Skor TF-IDF"])
    result["Skor TF-IDF"] = result["Skor TF-IDF"].round(3)
    return result

# ─────────────────────────────────────────────
# KAMUS EKSTERNAL (GitHub)
# ─────────────────────────────────────────────
@st.cache_data
def load_external_lexicon():
    urls = {
        "pos": "https://raw.githubusercontent.com/masdevid/ID-OpinionWords/master/positive.txt",
        "neg": "https://raw.githubusercontent.com/masdevid/ID-OpinionWords/master/negative.txt",
    }
    pos_words, neg_words = list(DEFAULT_POSITIVE), list(DEFAULT_NEGATIVE)
    from_ext = False
    try:
        rp = requests.get(urls["pos"], timeout=5)
        rn = requests.get(urls["neg"], timeout=5)
        if rp.status_code == 200 and rn.status_code == 200:
            pos_words = [l.strip().lower() for l in rp.text.splitlines() if l.strip() and not l.startswith("#")]
            neg_words = [l.strip().lower() for l in rn.text.splitlines() if l.strip() and not l.startswith("#")]
            from_ext = True
    except Exception:
        pass
    return pos_words, neg_words, from_ext

# ─────────────────────────────────────────────
# PIPELINE ANALISIS SATU ULASAN
# ─────────────────────────────────────────────
def process_review(text: str, pos_set: set, neg_set: set, corpus: list) -> dict:
    cleaned  = clean_text(text)
    normed   = normalize_slang(cleaned, SLANG_DICT)
    raw_tok  = normed.split()
    filtered = sw_remover.remove(normed)
    fil_tok  = filtered.split()
    stemmed  = stemmer.stem(filtered)
    stem_tok = stemmed.split()

    sentiment, score, pos_m, neg_m, sent_color = analyze_sentiment(raw_tok, pos_set, neg_set)
    aspects  = classify_aspects(normed)
    r_label, r_stars, r_color = predict_rating(score)
    df_kw    = tfidf_keywords(stem_tok, corpus)

    slang_changes = [
        {"Kata Asli": o, "Normalisasi": n}
        for o, n in zip(cleaned.split(), normed.split()) if o != n
    ]

    return dict(
        cleaned=cleaned, normed=normed, raw_tok=raw_tok,
        filtered=filtered, fil_tok=fil_tok, stemmed=stemmed, stem_tok=stem_tok,
        sentiment=sentiment, score=score, pos_m=pos_m, neg_m=neg_m, sent_color=sent_color,
        aspects=aspects, r_label=r_label, r_stars=r_stars, r_color=r_color,
        df_kw=df_kw, slang_changes=slang_changes,
    )

# ─────────────────────────────────────────────
# HEADER
# ─────────────────────────────────────────────
st.markdown("""
<div class="header-wrap">
    <div class="header-title">Play Store Review Analyzer</div>
    <div class="header-sub">
        Analisis Sentimen · Negation Handling · Deteksi Aspek · TF-IDF Keyword · Analisis Batch
    </div>
</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# MUAT DATA
# ─────────────────────────────────────────────
loaded_pos, loaded_neg, from_ext = load_external_lexicon()
corpus_cache = build_corpus(stemmer, sw_remover)

# ─────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────
with st.sidebar:
    st.image("https://img.icons8.com/color/96/000000/google-play.png", width=65)
    st.header("Pengaturan")

    if from_ext:
        st.caption("Kamus Sentimen: Online (GitHub - ID-OpinionWords)")
    else:
        st.caption("Kamus Sentimen: Offline (kamus lokal bawaan)")

    with st.expander("Lihat / Edit Kamus Aktif", expanded=False):
        pos_in = st.text_area("Kata Positif:", ", ".join(loaded_pos), height=130)
        neg_in = st.text_area("Kata Negatif:", ", ".join(loaded_neg), height=130)

    pos_set = set(w.strip().lower() for w in pos_in.split(",") if w.strip())
    neg_set = set(w.strip().lower() for w in neg_in.split(",") if w.strip())

    with st.expander("Kamus Slang / Singkatan", expanded=False):
        st.dataframe(
            pd.DataFrame(list(SLANG_DICT.items()), columns=["Singkatan", "Formal"]),
            width="stretch", hide_index=True
        )

    st.divider()
    st.markdown("**Pipeline NLP Aktif:**")
    for item in [
        "Slang Normalizer (100+ kata)",
        "Sastrawi Stemmer & Stopword",
        "Negation Handling (jendela 2 kata)",
        "TF-IDF Keyword Weighting",
        "Rule-based Aspect Classifier",
        "Star Rating Estimator",
        "Analisis Batch + Export CSV",
    ]:
        st.markdown(f"- {item}")

# ─────────────────────────────────────────────
# MODE SELECTOR
# ─────────────────────────────────────────────
mode = st.radio(
    "Pilih Mode Analisis:",
    ["Analisis Satu Ulasan", "Analisis Batch (Banyak Ulasan)"],
    horizontal=True,
)

st.divider()

# ══════════════════════════════════════════════
# MODE 1 – ANALISIS TUNGGAL
# ══════════════════════════════════════════════
if mode == "Analisis Satu Ulasan":

    col_txt, col_tmpl = st.columns([2, 1])
    with col_tmpl:
        tmpl = st.selectbox("Contoh Ulasan:", ["-- Ketik Sendiri --"] + list(TEMPLATES))
    with col_txt:
        default = TEMPLATES.get(tmpl, "Aplikasi ini gak lambat sama sekali dan tidak mengecewakan!")
        user_text = st.text_area(
            "Teks Ulasan:", value=default, height=110, label_visibility="collapsed"
        )

    if st.button("Analisis Ulasan"):
        if not user_text.strip():
            st.warning("Mohon masukkan teks ulasan terlebih dahulu.")
        else:
            with st.spinner("Sedang menganalisis..."):
                r = process_review(user_text, pos_set, neg_set, corpus_cache)

            tab1, tab2, tab3 = st.tabs(["Hasil Analisis", "Pipeline NLP", "Metodologi"])

            # TAB 1: HASIL
            with tab1:
                c1, c2, c3, c4 = st.columns(4)
                for col, val, lbl, clr in [
                    (c1, r["sentiment"],         "Sentimen",        r["sent_color"]),
                    (c2, r["r_label"],            "Estimasi Rating", r["r_color"]),
                    (c3, f"{r['score']:+d}",      "Skor Sentimen",   r["sent_color"]),
                    (c4, str(len(r["aspects"])),  "Aspek Terdeteksi","#1a73e8"),
                ]:
                    with col:
                        st.markdown(
                            f'<div class="metric-card">'
                            f'<div class="val" style="color:{clr}">{val}</div>'
                            f'<div class="lbl">{lbl}</div></div>',
                            unsafe_allow_html=True
                        )

                st.write("")
                left, right = st.columns(2)

                with left:
                    st.markdown("#### Aspek Kategori Terdeteksi")
                    for a in r["aspects"]:
                        st.markdown(f'<span class="badge">{a}</span>', unsafe_allow_html=True)

                    st.write("")
                    st.markdown("#### Kata Sentimen Terdeteksi")
                    cp, cn = st.columns(2)
                    with cp:
                        st.success(f"Positif ({len(r['pos_m'])})")
                        for w in set(r["pos_m"]):
                            st.markdown(f'<span class="badge badge-pos">{w}</span>', unsafe_allow_html=True)
                    with cn:
                        st.error(f"Negatif ({len(r['neg_m'])})")
                        for w in set(r["neg_m"]):
                            st.markdown(f'<span class="badge badge-neg">{w}</span>', unsafe_allow_html=True)

                with right:
                    st.markdown("#### Kata Kunci Ulasan (TF-IDF)")
                    if not r["df_kw"].empty:
                        st.bar_chart(r["df_kw"].set_index("Kata Kunci"))
                        st.dataframe(r["df_kw"], width="stretch", hide_index=True)

            # TAB 2: PIPELINE
            with tab2:
                steps = [
                    ("1. Ulasan Asli",                    user_text,     "info"),
                    ("2. Setelah Normalisasi Slang",       r["normed"],   "success"),
                    ("3. Setelah Stopword Removal",        r["filtered"], "code"),
                    ("4. Setelah Stemming (Kata Dasar)",   r["stemmed"],  "warning"),
                ]
                for lbl, content, style in steps:
                    st.markdown(
                        f'<div class="step-box"><span class="step-lbl">{lbl}</span></div>',
                        unsafe_allow_html=True
                    )
                    getattr(st, style)(content)

                if r["slang_changes"]:
                    st.markdown("##### Kata yang Dinormalisasi")
                    st.table(pd.DataFrame(r["slang_changes"]))
                else:
                    st.info("Tidak ditemukan kata slang/singkatan dalam ulasan ini.")

            # TAB 3: METODOLOGI
            with tab3:
                st.markdown("""
#### Metodologi Analisis

| Tahap | Metode | Deskripsi |
|---|---|---|
| 1 | **Slang Normalizer** | Mengkonversi 100+ kata slang/singkatan khas Play Store ke bentuk baku |
| 2 | **Sastrawi Stopword** | Menghapus kata hubung yang tidak bermakna (dan, di, yang, dll.) |
| 3 | **Sastrawi Stemmer** | Mengubah kata berimbuhan ke bentuk dasar menggunakan algoritma Confix-Stripping |
| 4 | **Negation Handling** | Mendeteksi kata negasi (tidak, bukan, belum, kurang) dalam jendela 2 kata sebelum kata sentimen dan membalik polaritasnya |
| 5 | **Aspect Classifier** | Mengelompokkan ulasan ke 6 kategori aspek: Performa, Tampilan, Biaya, Fitur, Keamanan, Layanan Pelanggan |
| 6 | **TF-IDF** | Menghitung bobot kata kunci relatif terhadap korpus referensi 30 dokumen ulasan Play Store |
| 7 | **Star Estimator** | Mengkonversi total skor sentimen ke estimasi bintang rating 1 sampai 5 |
                """)

# ══════════════════════════════════════════════
# MODE 2 – ANALISIS BATCH
# ══════════════════════════════════════════════
else:
    st.markdown("#### Analisis Batch Ulasan Play Store")
    st.write(
        "Masukkan **satu ulasan per baris** pada kotak teks di bawah, "
        "atau upload file **CSV** (satu kolom berisi teks ulasan)."
    )

    tab_input, tab_csv = st.tabs(["Input Manual", "Upload CSV"])

    with tab_input:
        batch_text = st.text_area(
            "Masukkan ulasan (satu ulasan per baris):",
            value="\n".join(TEMPLATES.values()),
            height=200,
            label_visibility="collapsed",
        )
        batch_reviews = [l.strip() for l in batch_text.splitlines() if l.strip()]

    with tab_csv:
        uploaded = st.file_uploader("Upload CSV (satu kolom teks ulasan):", type=["csv"])
        if uploaded:
            try:
                df_up = pd.read_csv(uploaded)
                col_choice = st.selectbox("Pilih kolom ulasan:", df_up.columns.tolist())
                batch_reviews = df_up[col_choice].dropna().astype(str).tolist()
                st.success(f"Berhasil memuat {len(batch_reviews)} ulasan dari CSV.")
            except Exception as e:
                st.error(f"Gagal membaca CSV: {e}")
                batch_reviews = []

    if st.button("Analisis Semua Ulasan"):
        if not batch_reviews:
            st.warning("Tidak ada ulasan untuk dianalisis.")
        else:
            results = []
            progress = st.progress(0, text="Sedang menganalisis...")
            for i, review in enumerate(batch_reviews):
                r = process_review(review, pos_set, neg_set, corpus_cache)
                results.append({
                    "Ulasan (Asli)":        review[:120],
                    "Sentimen":             r["sentiment"],
                    "Skor":                 r["score"],
                    "Estimasi Bintang":     r["r_stars"],
                    "Aspek":                " | ".join(r["aspects"]),
                    "Kata Positif":         ", ".join(set(r["pos_m"])),
                    "Kata Negatif":         ", ".join(set(r["neg_m"])),
                    "Kata Kunci (TF-IDF)":  ", ".join(r["df_kw"]["Kata Kunci"].tolist()[:5]),
                })
                progress.progress((i + 1) / len(batch_reviews), text=f"Menganalisis {i+1}/{len(batch_reviews)}...")
            progress.empty()

            df_results = pd.DataFrame(results)

            st.markdown("---")
            st.markdown("### Ringkasan & Distribusi Sentimen")

            counts = df_results["Sentimen"].value_counts()
            total  = len(df_results)
            c1, c2, c3, c4 = st.columns(4)
            for col, sent, clr in [
                (c1, "Positif", "#01875f"),
                (c2, "Negatif", "#c5221f"),
                (c3, "Netral",  "#f9ab00"),
            ]:
                n = counts.get(sent, 0)
                pct = n / total * 100
                with col:
                    st.markdown(
                        f'<div class="metric-card">'
                        f'<div class="val" style="color:{clr}">{n}</div>'
                        f'<div class="lbl">{sent} ({pct:.0f}%)</div></div>',
                        unsafe_allow_html=True
                    )
            with c4:
                avg_rating = df_results["Estimasi Bintang"].mean()
                st.markdown(
                    f'<div class="metric-card">'
                    f'<div class="val" style="color:#1a73e8">{avg_rating:.1f}</div>'
                    f'<div class="lbl">Rata-rata Rating (1-5)</div></div>',
                    unsafe_allow_html=True
                )

            st.markdown("#### Distribusi Sentimen")
            st.bar_chart(counts)

            all_aspects = []
            for row in df_results["Aspek"]:
                all_aspects.extend(row.split(" | "))
            aspect_counts = Counter(all_aspects)
            df_aspect = (
                pd.DataFrame(aspect_counts.items(), columns=["Aspek", "Jumlah"])
                .sort_values("Jumlah", ascending=False)
            )
            st.markdown("#### Distribusi Aspek Ulasan")
            st.bar_chart(df_aspect.set_index("Aspek"))

            st.markdown("#### Tabel Hasil Analisis")
            st.dataframe(df_results, width="stretch", use_container_width=True)

            csv_buf = io.StringIO()
            df_results.to_csv(csv_buf, index=False)
            st.download_button(
                label="Download Hasil Analisis (CSV)",
                data=csv_buf.getvalue().encode("utf-8-sig"),
                file_name="hasil_analisis_playstore.csv",
                mime="text/csv",
            )
