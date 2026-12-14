import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from scipy.stats import binomtest
from sklearn.inspection import permutation_importance
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

st.set_page_config(page_title="Arah Harga Bitcoin - FP-DM-C-02", page_icon="₿", layout="wide")
FILE = "FP-DM-C-02-DATASET.csv"
FITUR = ["return_1d", "RSI_14", "MACD_pct", "MACD_signal_pct", "MACD_hist_pct", "jarak_MA_7", "jarak_MA_30"]
ORANYE, NAIK, TURUN, ABU = "#F7931A", "#1F9D8A", "#D1495B", "#8A8F98"
ARTI_FITUR = {
    "return_1d": "Perubahan harga penutupan dibanding hari sebelumnya (%).",
    "RSI_14": "Kekuatan kenaikan dibanding penurunan selama 14 hari (0 sampai 100).",
    "MACD_pct": "Selisih EMA 12 dan EMA 26, relatif terhadap harga.",
    "MACD_signal_pct": "EMA 9 dari MACD, relatif terhadap harga.",
    "MACD_hist_pct": "Selisih MACD dan garis sinyal, relatif terhadap harga.",
    "jarak_MA_7": "Jarak harga dari rata-rata 7 hari (%).",
    "jarak_MA_30": "Jarak harga dari rata-rata 30 hari (%).",
}

plt.rcParams.update({
    "figure.facecolor": "none", "axes.facecolor": "none", "savefig.facecolor": "none",
    "text.color": ABU, "axes.labelcolor": ABU, "xtick.color": ABU, "ytick.color": ABU,
    "axes.edgecolor": ABU, "axes.spines.top": False, "axes.spines.right": False,
})

# Warna memakai transparansi agar nyaman di tema terang maupun gelap
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Sora:wght@600;700&family=Figtree:wght@400;600&display=swap');
header[data-testid="stHeader"], #MainMenu, footer {display: none;}
.stApp p, .stApp li, .stApp td, .stApp th {font-family: 'Figtree', sans-serif;}
.stApp h1, .stApp h2, .stApp h3 {font-family: 'Sora', sans-serif; letter-spacing: -.01em;}
.stApp h3 {font-size: 1.35rem; margin-top: 1.6rem;}
.block-container {max-width: 1100px; padding-top: 1.5rem;}
.hero {padding: 2.6rem 2.4rem; border-radius: 20px; margin-bottom: 1.4rem;
       background: linear-gradient(120deg, #F7931A, #FFB857); color: #1B1204;}
.hero h1 {margin: 0; padding: 0; font-size: 2.5rem; line-height: 1.15; color: #1B1204;}
.hero p {margin: .9rem 0 0; max-width: 62ch; font-size: 1.1rem;}
[data-testid="stMetric"] {border-top: 3px solid #F7931A; padding: .8rem 0;}
.stTabs [data-baseweb="tab-list"] {gap: .4rem;}
.stTabs [data-baseweb="tab"] {padding: .4rem 1.2rem; border-radius: 999px; background: rgba(138,143,152,.14);}
.stTabs [aria-selected="true"] {background: #F7931A;}
.stTabs [aria-selected="true"] p {color: #1B1204;}
.stTabs [data-baseweb="tab"] p {font-weight: 600;}
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] {display: none;}
.catatan {background: rgba(138,143,152,.10); border-radius: 14px; padding: 1rem 1.3rem;
          margin: .5rem 0 1.2rem; line-height: 1.65;}
table.tbl {width: 100%; border-collapse: collapse; margin-bottom: .8rem;}
.tbl th, .tbl td {border: 0 !important; border-bottom: 1px solid rgba(138,143,152,.25) !important;
          padding: .65rem .8rem; text-align: left !important;}
.tbl thead th {color: #F7931A;}
</style>
""", unsafe_allow_html=True)


def angka(s):
    return pd.to_numeric(s.str.replace(".", "", regex=False).str.replace(",", ".", regex=False), errors="coerce")


@st.cache_data
def muat():
    r = pd.read_csv(FILE, dtype=str, encoding="utf-8-sig")
    df = pd.DataFrame({"Tanggal": pd.to_datetime(r["Tanggal"], format="%d/%m/%Y"), "Close": angka(r["Terakhir"])})
    return df.sort_values("Tanggal").reset_index(drop=True)


@st.cache_data
def siapkan(df):
    # hari unduh (25/11/2026) belum final, tidak dipakai untuk pemodelan
    df = df[df["Tanggal"] <= "2026-11-24"].reset_index(drop=True)
    c = df["Close"]
    f = df.copy()
    f["return_1d"] = c.pct_change() * 100
    d = c.diff()
    naik = d.clip(lower=0).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    turun = (-d.clip(upper=0)).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    f["RSI_14"] = 100 - 100 / (1 + naik / turun)
    macd = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    sinyal = macd.ewm(span=9, adjust=False).mean()
    f["MACD_pct"] = macd / c * 100
    f["MACD_signal_pct"] = sinyal / c * 100
    f["MACD_hist_pct"] = (macd - sinyal) / c * 100
    for n in (7, 30):
        f[f"jarak_MA_{n}"] = (c / c.rolling(n).mean() - 1) * 100
    f["target"] = (c.shift(-1) > c).astype(int)
    # baris terakhir tanpa label dibuang, lalu 34 baris warm-up indikator
    return f.iloc[:-1].iloc[34:].dropna(subset=FITUR).reset_index(drop=True)


def metrik(y, p):
    return {"Accuracy": accuracy_score(y, p) * 100, "Precision": precision_score(y, p, zero_division=0) * 100,
            "Recall": recall_score(y, p, zero_division=0) * 100, "F1-score": f1_score(y, p, zero_division=0) * 100}


def catatan(teks):
    st.markdown(f'<div class="catatan">{teks}</div>', unsafe_allow_html=True)


def tabel_html(t, **opsi):
    st.markdown(t.to_html(classes="tbl", border=0, **opsi), unsafe_allow_html=True)


def gambar(fig):
    st.pyplot(fig)
    plt.close(fig)


try:
    df = muat()
except FileNotFoundError:
    st.error(f"File {FILE} belum ada. Letakkan dataset di folder yang sama dengan app.py.")
    st.stop()

data = siapkan(df)
batas = int(len(data) * 0.8)
train, test = data.iloc[:batas], data.iloc[batas:]
# parameter hasil GridSearchCV + TimeSeriesSplit di notebook
model = DecisionTreeClassifier(criterion="entropy", max_depth=6, min_samples_leaf=10, random_state=42)
model.fit(train[FITUR], train["target"])

# Naive: arah besok dianggap sama dengan arah hari ini
pred = {
    "Naive": {"Train": (train["return_1d"] > 0).astype(int), "Test": (test["return_1d"] > 0).astype(int)},
    "Decision Tree": {"Train": model.predict(train[FITUR]), "Test": model.predict(test[FITUR])},
}
hasil = {m: {s: metrik((train if s == "Train" else test)["target"], p) for s, p in d.items()} for m, d in pred.items()}

st.markdown("""
<div class="hero">
<h1>₿ Prediksi arah harga harian Bitcoin</h1>
<p>Apakah harga penutupan besok akan naik atau tidak? Aplikasi ini mengklasifikasikan arah harga
memakai Decision Tree dan indikator teknikal, lalu membandingkannya dengan tebakan sederhana (Naive).</p>
</div>
""", unsafe_allow_html=True)

a, b, c = st.columns(3)
a.metric("Data harian", f"{len(df):,} hari".replace(",", "."))
b.metric("Jumlah fitur", len(FITUR))
c.metric("Accuracy test Decision Tree", f"{hasil['Decision Tree']['Test']['Accuracy']:.2f}%")

tab_info = st.expander("Tentang proyek: tujuan, alur, dan arti fitur")
tab_eda, tab_model = st.tabs(["Eksplorasi data", "Hasil pemodelan"])

with tab_info:
    st.subheader("Tujuan")
    st.write("Menguji apakah indikator teknikal dari harga penutupan dapat membantu menebak arah harga Bitcoin "
             "satu hari ke depan. Yang diprediksi hanya arahnya (naik, atau turun/tetap), bukan angka harganya.")
    st.subheader("Alur pengerjaan")
    st.markdown("1. **Data**: harga harian dari Investing.com, 2018 sampai 25 November 2026. "
                "Pemodelan memakai data sampai 24 November.\n"
                "2. **Persiapan**: menghitung 7 fitur dalam bentuk persen atau skala relatif.\n"
                "3. **Pembagian data**: 80% awal untuk latih, 20% terakhir untuk uji, tanpa diacak.\n"
                "4. **Pemodelan**: Decision Tree (entropy, kedalaman 6, minimal 10 data per daun).\n"
                "5. **Evaluasi**: accuracy, precision, recall, F1-score, dan confusion matrix.")
    st.subheader("Fitur yang digunakan")
    tabel_html(pd.DataFrame({"Fitur": list(ARTI_FITUR), "Arti": list(ARTI_FITUR.values())}), index=False)

with tab_eda:
    st.write("Bagian ini menggambarkan perilaku harga sebelum dimodelkan.")
    mentah = pd.read_csv(FILE, dtype=str, encoding="utf-8-sig")
    tgl = pd.to_datetime(mentah["Tanggal"], format="%d/%m/%Y")
    st.subheader("Kelengkapan data")
    a, b, c, d = st.columns(4)
    a.metric("Baris × kolom", f"{mentah.shape[0]} × {mentah.shape[1]}")
    b.metric("Missing value", int(mentah.isna().sum().sum()))
    c.metric("Baris duplikat", int(mentah.duplicated().sum()))
    d.metric("Tanggal hilang", len(pd.date_range(tgl.min(), tgl.max()).difference(tgl)))
    tabel_html(mentah.head(), index=False)
    catatan("Lima baris pertama data mentah. Angka memakai format Indonesia (titik ribuan, koma desimal) dan "
            "urutannya terbaru ke terlama, sehingga perlu dikonversi dan diurutkan.")

    st.subheader("Statistik deskriptif")
    nama = {"Pembukaan": "Open", "Tertinggi": "High", "Terendah": "Low", "Terakhir": "Close"}
    harga = pd.DataFrame({v: angka(mentah[k]) for k, v in nama.items()})
    ringkas = harga.describe().T
    ringkas.columns = ["Jumlah", "Rata-rata", "Std. deviasi", "Min", "Q1", "Median", "Q3", "Maks"]
    tabel_html(ringkas, float_format=lambda v: f"{v:,.1f}")
    salah = ((harga["High"] < harga.max(axis=1)) | (harga["Low"] > harga.min(axis=1))).sum()
    catatan(f"Harga dalam USD. Baris OHLC yang tidak wajar (High bukan tertinggi atau Low bukan terendah): {salah}.")

    ret = df["Close"].pct_change().dropna() * 100
    a, b, c = st.columns(3)
    a.metric("Rata-rata return harian", f"{ret.mean():.3f}%")
    b.metric("Rata-rata besar pergerakan", f"{ret.abs().mean():.2f}%")
    c.metric("Hari naik", f"{(ret > 0).mean() * 100:.2f}%")

    st.subheader("Harga penutupan (USD)")
    fig, ax = plt.subplots(figsize=(12, 3.8))
    ax.plot(df["Tanggal"], df["Close"], color=ORANYE, linewidth=1.3)
    ax.fill_between(df["Tanggal"], df["Close"], color=ORANYE, alpha=.15)
    ax.yaxis.set_major_formatter("{x:,.0f}")
    gambar(fig)
    catatan("Harga berubah sangat jauh antarperiode, sehingga fitur dibuat dalam bentuk persen, bukan harga mentah.")

    kiri, kanan = st.columns(2)
    with kiri:
        st.subheader("Sebaran return harian")
        st.caption("Seberapa sering harga bergerak sebesar persentase tertentu dalam sehari.")
        fig, ax = plt.subplots(figsize=(6, 3.5))
        ax.hist(ret, bins=80, color=ORANYE)
        ax.set_xlabel("Return (%)")
        ax.set_ylabel("Jumlah hari")
        gambar(fig)
        catatan(f"Sebagian besar hari bergerak kecil, tetapi ekornya tebal (kurtosis {ret.kurt():.1f}): "
                f"perubahan ekstrem terjadi, dari {ret.min():.1f}% sampai {ret.max():.1f}%.")
    with kanan:
        st.subheader("Persentase hari naik per tahun")
        st.caption("Hijau berarti hari naik minimal 50%, merah di bawahnya.")
        th = (ret > 0).groupby(df.loc[ret.index, "Tanggal"].dt.year).mean() * 100
        fig, ax = plt.subplots(figsize=(6, 3.5))
        ax.bar(th.index.astype(str), th.values, color=[NAIK if v >= 50 else TURUN for v in th])
        ax.axhline(50, color=ABU, linestyle="--")
        ax.set_ylabel("Hari naik (%)")
        gambar(fig)
        catatan(f"Berkisar {th.min():.1f}% sampai {th.max():.1f}%. Karakter pasar berubah dari tahun ke tahun.")
    catatan(f"Autokorelasi return lag-1 {ret.autocorr(1):.3f}: arah hari ini hampir tidak memberi petunjuk arah besok.")

    st.subheader("Return harian dari waktu ke waktu")
    fig, ax = plt.subplots(figsize=(12, 3))
    ax.plot(df.loc[ret.index, "Tanggal"], ret, color=ORANYE, linewidth=.6)
    ax.set_ylabel("Return (%)")
    gambar(fig)
    catatan(f"Gejolak datang berkelompok dan sesekali ekstrem. Standar deviasi {ret.std():.3f}%, skewness {ret.skew():.3f}.")

    st.subheader("Konsistensi satuan volume")
    teks_vol = mentah["Vol."].str.strip()
    satuan = teks_vol.str[-1]
    nilai = angka(teks_vol.str[:-1]) * satuan.map({"K": 1e3, "M": 1e6, "B": 1e9})
    fig, ax = plt.subplots(figsize=(12, 3.2))
    for u, warna in (("K", ORANYE), ("M", NAIK), ("B", TURUN)):
        ax.scatter(tgl[satuan == u], nilai[satuan == u], s=5, color=warna, label=f"akhiran {u}")
    ax.set_yscale("log")
    ax.legend(frameon=False)
    gambar(fig)
    catatan("Akhiran K, M, dan B bercampur sampai 2022 dengan besaran yang berbeda jauh, sedangkan sejak 2023 "
            "seluruhnya K. Karena tidak sebanding antarwaktu, <b>volume tidak dipakai</b> sebagai fitur.")

    kiri, kanan = st.columns(2)
    with kiri:
        st.subheader("Distribusi label")
        jumlah = data["target"].value_counts().sort_index()
        fig, ax = plt.subplots(figsize=(5, 4))
        batang = ax.bar(["Turun/tetap (0)", "Naik (1)"], jumlah.values, color=[TURUN, NAIK])
        ax.bar_label(batang, labels=[f"{v} ({v / len(data):.2%})" for v in jumlah], color=ABU)
        gambar(fig)
        catatan("Kedua kelas hampir seimbang, sehingga accuracy layak dipakai sebagai metrik utama.")
    with kanan:
        st.subheader("Korelasi antar fitur")
        kor = train[FITUR].corr()
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.imshow(kor, vmin=-1, vmax=1, cmap="coolwarm")
        ax.set_xticks(range(len(FITUR)), FITUR, rotation=45, ha="right")
        ax.set_yticks(range(len(FITUR)), FITUR)
        for i in range(len(FITUR)):
            for j in range(len(FITUR)):
                ax.text(j, i, f"{kor.iloc[i, j]:.2f}", ha="center", va="center", fontsize=7,
                        color="white" if abs(kor.iloc[i, j]) > .6 else "black")
        gambar(fig)
        catatan("Dihitung dari data latih. MACD_pct sangat berkorelasi dengan MACD_signal_pct dan jarak_MA_30, "
                "begitu pula RSI_14 dengan jarak_MA_30, sehingga feature importance perlu dibaca hati-hati.")

with tab_model:
    st.write(f"Data dibagi berurutan menurut waktu: {len(train)} hari untuk latih dan {len(test)} hari untuk uji. "
             "Cara ini mencegah model belajar dari masa depan.")
    st.subheader("Perbandingan performa")
    tabel = pd.DataFrame({f"{m} ({s})": v for m, d in hasil.items() for s, v in d.items()}).T
    tabel_html(tabel, float_format=lambda v: f"{v:.2f}%")
    base = (test["target"] == train["target"].mode()[0]).mean() * 100
    st.caption(f"Acuan tambahan, selalu menebak kelas mayoritas data latih: {base:.2f}% pada data test.")
    with st.expander("Arti tiap metrik"):
        st.markdown("- **Accuracy**: bagian tebakan yang benar dari seluruh hari.\n"
                    "- **Precision**: saat ditebak naik, seberapa sering benar-benar naik.\n"
                    "- **Recall**: dari semua hari yang naik, berapa yang berhasil ditebak.\n"
                    "- **F1-score**: gabungan seimbang antara precision dan recall.")

    st.subheader("Confusion matrix (data test)")
    st.caption("Kotak diagonal (kiri atas dan kanan bawah) adalah tebakan yang benar.")
    for kolom, (nama, p) in zip(st.columns(2), pred.items()):
        with kolom, st.container(border=True):
            st.markdown(f"**{nama}**")
            cm = confusion_matrix(test["target"], p["Test"], labels=[0, 1])
            (tn, fp), (fn, tp) = cm
            fig, ax = plt.subplots(figsize=(4.5, 3.5))
            ax.imshow(cm, cmap="Oranges", vmin=0)
            ax.set_xticks([0, 1], ["Prediksi turun", "Prediksi naik"])
            ax.set_yticks([0, 1], ["Aktual turun", "Aktual naik"])
            for i in range(2):
                for j in range(2):
                    ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=16,
                            color="white" if cm[i, j] > cm.max() * 0.6 else "black")
            gambar(fig)
            st.markdown(f"- {tn} hari turun/tetap ditebak benar.\n- {tp} hari naik ditebak benar.\n"
                        f"- {fp} kali ditebak naik, ternyata turun/tetap.\n- {fn} kali ditebak turun, ternyata naik.")
            selisih = hasil[nama]["Train"]["Accuracy"] - hasil[nama]["Test"]["Accuracy"]
            st.caption(f"Selisih accuracy train dan test: {selisih:+.2f} poin.")

    st.subheader("Apakah hasilnya bermakna?")
    y, p = test["target"].to_numpy(), pred["Decision Tree"]["Test"]
    benar = int((y == p).sum())
    uji = binomtest(benar, len(y))
    ci = uji.proportion_ci()
    catatan(f"Decision Tree benar {benar} dari {len(y)} hari. p-value terhadap tebakan acak {uji.pvalue:.4f}; "
            f"selang kepercayaan 95% {ci.low:.1%} sampai {ci.high:.1%}. Karena p-value di atas 0,05, "
            "hasilnya belum terbukti berbeda dari tebakan acak.")

    st.subheader("Stabilitas per periode uji")
    baris = []
    for i in range(4):
        potong = len(y) // 4
        sisa = len(y) % 4
        awal = i * potong + min(i, sisa)
        akhir = awal + potong + (i < sisa)
        baris.append({"Periode": f"{test['Tanggal'].iloc[awal]:%d/%m/%Y} - {test['Tanggal'].iloc[akhir - 1]:%d/%m/%Y}",
                      "Hari": akhir - awal, "Accuracy": f"{(y[awal:akhir] == p[awal:akhir]).mean():.2%}"})
    tabel_html(pd.DataFrame(baris), index=False)
    catatan("Accuracy naik turun antarperiode, jadi kinerja model tidak stabil.")

    st.subheader("Dampak membatasi pohon")
    bebas = DecisionTreeClassifier(random_state=42).fit(train[FITUR], train["target"])
    catatan(f"Pohon tanpa batas mencapai {bebas.score(train[FITUR], train['target']):.2%} di data latih tetapi hanya "
            f"{bebas.score(test[FITUR], test['target']):.2%} di data uji (overfitting). Karena itu kedalaman dan "
            "jumlah data per daun dibatasi.")

    st.subheader("Model yang dipilih")
    acc_dt, acc_nv = hasil["Decision Tree"]["Test"]["Accuracy"], hasil["Naive"]["Test"]["Accuracy"]
    f1_dt, f1_nv = hasil["Decision Tree"]["Test"]["F1-score"], hasil["Naive"]["Test"]["F1-score"]
    pilih = "Decision Tree" if acc_dt > acc_nv else "Naive"
    st.success(f"{pilih}, berdasarkan accuracy test (Decision Tree {acc_dt:.2f}%, Naive {acc_nv:.2f}%).")
    st.warning(f"F1-score kelas naik: Decision Tree {f1_dt:.2f}%, Naive {f1_nv:.2f}%. "
               f"Accuracy terbaik hanya {max(acc_dt, acc_nv):.2f}%, dekat dengan tebakan acak, "
               "sehingga belum layak menjadi dasar keputusan trading.")

    st.subheader("Fitur yang paling dipakai Decision Tree")
    penting = pd.Series(model.feature_importances_, index=FITUR).sort_values()
    fig, ax = plt.subplots(figsize=(10, 3.5))
    batang = ax.barh(penting.index, penting.values, color=ORANYE)
    ax.bar_label(batang, labels=[f"{v:.1%}" for v in penting], padding=4, color=ABU)
    ax.spines["bottom"].set_visible(False)
    ax.set_xticks([])
    gambar(fig)
    atas = penting.sort_values(ascending=False).head(3)
    kosong = ", ".join(penting[penting == 0].index)
    teks = (f"Tiga fitur teratas, <b>{', '.join(atas.index)}</b>, menyumbang {atas.sum():.0%} dari total "
            "kepentingan fitur. Angka ini menunjukkan seberapa besar fitur dipakai untuk memisahkan data latih, "
            "bukan jaminan bahwa prediksinya akurat.")
    if kosong:
        teks += f" Fitur {kosong} tidak dipakai sama sekali oleh pohon ini."
    catatan(teks)

    st.subheader("Permutation importance (data uji)")
    perm = permutation_importance(model, test[FITUR], test["target"], n_repeats=30, random_state=42, scoring="accuracy")
    tabel_html(pd.DataFrame({"Fitur": FITUR, "Penurunan accuracy (poin)": perm.importances_mean * 100,
                             "Std": perm.importances_std * 100}).sort_values("Penurunan accuracy (poin)", ascending=False),
               index=False, float_format=lambda v: f"{v:.2f}")
    catatan("Menunjukkan berapa poin accuracy berubah jika nilai satu fitur diacak. Nilai yang kecil dibanding "
            "Std berarti pengaruhnya belum jelas.")

    st.subheader("Pohon keputusan (dua tingkat pertama)")
    fig, ax = plt.subplots(figsize=(14, 6))
    plot_tree(model, max_depth=2, feature_names=FITUR, class_names=["Turun", "Naik"], rounded=True, fontsize=9, ax=ax)
    for t in ax.texts:
        kotak = t.get_bbox_patch()
        if kotak is None:
            t.set_color(ABU)
            continue
        isi = t.get_text()
        kotak.set_facecolor(NAIK if "class = Naik" in isi else TURUN if "class = Turun" in isi else ABU)
        kotak.set_edgecolor("none")
        t.set_color("white")
    gambar(fig)

    pohon = model.tree_
    kiri_id, kanan_id = pohon.children_left[0], pohon.children_right[0]
    def persen_naik(i):
        return pohon.value[i][0][1] / pohon.value[i][0].sum() * 100
    catatan(f"<b>Cara membaca.</b> Mulai dari kotak paling atas. Jika kondisinya benar, ikuti cabang kiri; jika salah, "
            "cabang kanan. <b>samples</b> adalah jumlah hari latih, <b>value</b> berisi [turun/tetap, naik], "
            "<b>class</b> adalah kelas terbanyak (hijau naik, merah turun), dan <b>entropy</b> mendekati 1 "
            "berarti kedua kelas masih sangat tercampur. Tanda (...) berarti pohon berlanjut.")
    catatan(f"<b>Pemisahan pertama.</b> Pohon bertanya apakah {FITUR[pohon.feature[0]]} &le; {pohon.threshold[0]:.3f}. "
            f"Jika ya ({pohon.n_node_samples[kiri_id]} hari), {persen_naik(kiri_id):.1f}% diikuti kenaikan. "
            f"Jika tidak ({pohon.n_node_samples[kanan_id]} hari), angkanya {persen_naik(kanan_id):.1f}%. "
            "Pola pada kotak yang sampelnya sangat sedikit belum tentu berulang pada data baru.")

st.divider()
st.caption("Final Project Data Mining, Kelompok 02 Kelas C (FP-DM-C-02). Untuk keperluan akademik, bukan saran investasi.")