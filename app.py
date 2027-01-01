"""
Aplikasi UAS Machine Learning - Kelompok C7 (Kelas 3C)
  Modul 1 : Clustering pelanggan  (Online Retail, Agglomerative Clustering)
  Modul 2 : Classification kacang (Dry Bean, AdaBoost)

Cara menjalankan:  streamlit run app.py

PETA KODE (dibaca dari atas ke bawah)
  1. Pengaturan dan memuat file hasil notebook
  2. Fungsi untuk CLUSTERING  (membersihkan data, RFM, memberi label cluster)
  3. Tampilan: gaya (CSS), komponen, dan grafik
  4. Halaman: Beranda, Clustering, Classification
  5. main(): menu navigasi
"""
import io
import json
import os

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.cluster import AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, silhouette_score
from sklearn.preprocessing import StandardScaler

# ======================================================================
# 1. PENGATURAN DAN MEMUAT FILE HASIL NOTEBOOK
# ======================================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

FITUR_RFM = ["Recency", "Frequency", "Monetary"]
KOLOM_TRANSAKSI = ["CustomerID", "InvoiceNo", "InvoiceDate", "Quantity", "UnitPrice"]

WARNA = {"Aktif/Loyal": "#229954", "Menengah": "#2E86C1", "Pasif": "#CB4335"}
ARTI_SEGMEN = {
    "Aktif/Loyal": "Baru saja belanja, sering, dan nilainya besar. Perlu dijaga.",
    "Menengah": "Cukup sering belanja. Bisa didorong agar lebih loyal.",
    "Pasif": "Sudah lama tidak belanja. Cocok diberi promo.",
}

MODE_ULANG = "Clustering ulang (Agglomerative)"
MODE_CENTROID = "Penugasan ke centroid terdekat"
MAKS_PELANGGAN_ULANG = 20000  # Agglomerative memakan memori besar jika datanya terlalu banyak

st.set_page_config(page_title="UAS Machine Learning - Kelompok C7", page_icon="📊", layout="wide")


@st.cache_resource
def muat_model_clustering():
    """Memuat hasil notebook clustering: scaler, centroid, nama segmen, dan tabel RFM berlabel."""
    paket = joblib.load(os.path.join(BASE_DIR, "model_clustering.joblib"))
    rfm = pd.read_csv(os.path.join(BASE_DIR, "rfm_hasil_cluster.csv"))
    if "Segmen" not in rfm.columns:  # jaga-jaga jika CSV disimpan sebelum nama segmen dibuat
        rfm["Segmen"] = rfm["Cluster"].map(paket["nama_cluster"])
    return paket, rfm


@st.cache_resource
def muat_model_klasifikasi():
    """Memuat hasil notebook AdaBoost: model, ringkasan evaluasi, dan contoh data uji."""
    paket = joblib.load(os.path.join(BASE_DIR, "model_adaboost.joblib"))
    with open(os.path.join(BASE_DIR, "evaluasi_adaboost.json"), "r", encoding="utf-8") as f:
        evaluasi = json.load(f)
    path_contoh = os.path.join(BASE_DIR, "contoh_uji_drybean.csv")
    contoh = pd.read_csv(path_contoh) if os.path.isfile(path_contoh) else None
    return paket, evaluasi, contoh


@st.cache_data
def muat_dataset_drybean():
    """Membaca dataset Dry Bean (untuk bagian 'Tentang dataset'). Mengembalikan None jika filenya tidak ada."""
    path = os.path.join(BASE_DIR, "Dry_Bean_Dataset.csv")
    return pd.read_csv(path) if os.path.isfile(path) else None


def angka_id(n):
    """1234567 -> '1.234.567' (format angka Indonesia)."""
    return f"{n:,.0f}".replace(",", ".")


def persen_id(x):
    """0.9048 -> '90,48%'."""
    return f"{x * 100:.2f}%".replace(".", ",")


# ======================================================================
# 2. FUNGSI UNTUK CLUSTERING
# ======================================================================
def baca_csv(file):
    """Membaca CSV dari upload. Mencoba UTF-8 dulu, lalu Latin-1, dan mengenali pemisah titik koma."""
    isi = file.getvalue()
    try:
        teks = isi.decode("utf-8-sig")
    except UnicodeDecodeError:
        teks = isi.decode("latin-1")
    df = pd.read_csv(io.StringIO(teks))
    if df.shape[1] == 1:  # CSV dari Excel Indonesia biasanya memakai titik koma
        df = pd.read_csv(io.StringIO(teks), sep=";", decimal=",")
    return df


def siapkan_rfm_dari_transaksi(df_raw):
    """
    Data transaksi -> data per pelanggan (RFM). Langkahnya sama dengan notebook:
    hapus duplikat, hapus baris tanpa CustomerID, hapus transaksi batal (InvoiceNo diawali 'C'),
    hapus Quantity/UnitPrice <= 0, lalu rangkum per pelanggan.
    Mengembalikan tabel RFM dan daftar langkah (untuk ditampilkan ke pengguna).
    """
    langkah = [("Data awal", len(df_raw))]
    df = df_raw.drop_duplicates()
    langkah.append(("Setelah hapus baris duplikat", len(df)))
    df = df.dropna(subset=["CustomerID"])
    langkah.append(("Setelah hapus baris tanpa CustomerID", len(df)))
    df = df[~df["InvoiceNo"].astype(str).str.startswith("C")]
    langkah.append(("Setelah hapus transaksi pembatalan (InvoiceNo diawali C)", len(df)))

    df = df.copy()
    df["Quantity"] = pd.to_numeric(df["Quantity"], errors="coerce")
    df["UnitPrice"] = pd.to_numeric(df["UnitPrice"], errors="coerce")
    df = df[(df["Quantity"] > 0) & (df["UnitPrice"] > 0)]
    langkah.append(("Setelah hapus Quantity atau UnitPrice <= 0", len(df)))

    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"], errors="coerce")
    df = df.dropna(subset=["InvoiceDate"])
    if df.empty:
        raise ValueError("Tidak ada transaksi valid setelah pembersihan data.")

    # Tangani CustomerID angka maupun teks dengan aman
    if pd.api.types.is_numeric_dtype(df["CustomerID"]):
        df["CustomerID"] = df["CustomerID"].astype(int)
    else:
        df["CustomerID"] = df["CustomerID"].astype(str).str.strip()

    df["TotalPrice"] = df["Quantity"] * df["UnitPrice"]
    tanggal_acuan = df["InvoiceDate"].max() + pd.Timedelta(days=1)  # sehari setelah transaksi terakhir
    rfm = (
        df.groupby("CustomerID")
        .agg(
            Recency=("InvoiceDate", lambda x: (tanggal_acuan - x.max()).days),  # hari sejak belanja terakhir
            Frequency=("InvoiceNo", "nunique"),                                  # jumlah transaksi
            Monetary=("TotalPrice", "sum"),                                      # total belanja
        )
        .reset_index()
    )
    langkah.append(("Jumlah pelanggan (data akhir)", len(rfm)))
    return rfm, langkah


def beri_nama_segmen(df, kolom="Cluster"):
    """
    Nama segmen otomatis dari rata-rata Monetary (tertinggi ke terendah).
    3 cluster -> Aktif/Loyal, Menengah, Pasif. Jumlah lain -> Segmen 1, Segmen 2, dst.
    Penamaan otomatis dipakai karena nomor cluster bisa berubah setiap clustering dijalankan.
    """
    urut = df.groupby(kolom)["Monetary"].mean().sort_values(ascending=False).index.tolist()
    nama = ["Aktif/Loyal", "Menengah", "Pasif"] if len(urut) == 3 else [f"Segmen {i + 1}" for i in range(len(urut))]
    return df[kolom].map(dict(zip(urut, nama)))


def hitung_silhouette(x, label):
    """Silhouette hanya bisa dihitung jika ada minimal 2 cluster dan datanya lebih banyak dari jumlah cluster."""
    if 2 <= len(set(label)) < len(label):
        return silhouette_score(x, label)
    return None


def hitung_pca(x):
    """Meringkas 3 fitur RFM menjadi 2 sumbu supaya bisa digambar."""
    pca = PCA(n_components=2, random_state=42)
    return pca.fit_transform(x), pca.explained_variance_ratio_


@st.cache_data
def hitung_tampilan_utama(rfm_df, _scaler):
    """Silhouette dan PCA untuk hasil notebook. Dihitung sekali lalu disimpan (cache) agar halaman cepat."""
    x = _scaler.transform(np.log1p(rfm_df[FITUR_RFM].clip(lower=0)))
    return (hitung_silhouette(x, rfm_df["Cluster"].values), *hitung_pca(x))


def jalankan_batch(df_rfm, mode, paket, linkage, k):
    """
    Memberi label cluster pada data RFM yang diunggah, dengan dua cara:
      MODE_ULANG    : Agglomerative dijalankan ulang pada data yang diunggah.
      MODE_CENTROID : tiap pelanggan ditetapkan ke centroid terdekat dari hasil notebook.
    Mengembalikan tabel berlabel, data yang sudah di-scale (untuk PCA), dan Silhouette Score.
    """
    df = df_rfm.copy()
    x_log = np.log1p(df[FITUR_RFM].clip(lower=0))  # log1p: meredam nilai ekstrem (sama seperti notebook)

    if mode == MODE_CENTROID:
        x = paket["scaler"].transform(x_log)  # scaler lama dari notebook
        centroid = paket["centroid"]
        jarak = np.linalg.norm(x[:, None, :] - centroid.values[None, :, :], axis=2)
        df["Cluster"] = centroid.index[jarak.argmin(axis=1)]
        df["Segmen"] = df["Cluster"].map(paket["nama_cluster"])
    else:
        x = StandardScaler().fit_transform(x_log)  # scaler baru dari data yang diunggah
        df["Cluster"] = AgglomerativeClustering(n_clusters=k, linkage=linkage).fit_predict(x)
        df["Segmen"] = beri_nama_segmen(df)

    return df, x, hitung_silhouette(x, df["Cluster"].values)


def ringkas_cluster(df):
    """Rata-rata RFM, jumlah, dan persentase pelanggan tiap segmen (diurutkan dari belanja terbesar)."""
    tabel = df.groupby("Segmen")[FITUR_RFM].mean().round(2)
    tabel["Jumlah"] = df["Segmen"].value_counts()
    tabel["Persen (%)"] = (tabel["Jumlah"] / len(df) * 100).round(2)
    return tabel.sort_values("Monetary", ascending=False)


# ======================================================================
# 3. TAMPILAN (gaya CSS, komponen, grafik)
# ======================================================================
CSS = """
<style>
.block-container {padding-top: 2.2rem; max-width: 1180px;}
[data-testid="stSidebar"] {border-right: 1px solid #E2E8F0;}

/* spanduk judul */
.hero {background: linear-gradient(135deg,#1E3A8A,#2563EB); border-radius: 16px; padding: 26px 30px;
       margin-bottom: 22px; box-shadow: 0 6px 18px rgba(37,99,235,.18);}
.hero h1 {margin: 0; padding: 0; font-size: 28px; font-weight: 700; color: #FFFFFF;}
.hero p {margin: 6px 0 14px; font-size: 14.5px; color: #DBEAFE;}
.chip {display: inline-block; background: rgba(255,255,255,.16); color: #FFFFFF; border-radius: 999px;
       padding: 4px 12px; font-size: 12px; font-weight: 600; margin-right: 6px;}

/* judul bagian */
.judul-seksi {display: flex; align-items: center; gap: 10px; margin: 28px 0 12px; font-size: 19px;
              font-weight: 700; color: #1E3A8A;}
.judul-seksi::before {content: ""; width: 5px; height: 22px; border-radius: 3px; background: #2563EB;}

/* kartu dua modul (Beranda) */
.kartu-modul {background: #FFFFFF; border: 1px solid #E2E8F0; border-top: 5px solid var(--warna);
              border-radius: 14px; padding: 18px 20px; box-shadow: 0 2px 8px rgba(15,23,42,.05);}
.kartu-modul h3 {margin: 0 0 6px; padding: 0; font-size: 18px; color: var(--warna);}
.kartu-modul p {margin: 0 0 8px; font-size: 14px; color: #334155; line-height: 1.5;}
.kartu-modul .kecil {font-size: 12.5px; color: #64748B;}

/* langkah bernomor */
.langkah {display: flex; gap: 12px; align-items: flex-start; background: #FFFFFF; border: 1px solid #E2E8F0;
          border-radius: 12px; padding: 14px 16px; height: 100%;}
.langkah .no {flex-shrink: 0; width: 30px; height: 30px; border-radius: 50%; background: #2563EB; color: #FFFFFF;
              font-weight: 700; display: flex; align-items: center; justify-content: center;}
.langkah b {color: #1E293B; font-size: 14.5px;}
.langkah span {display: block; color: #64748B; font-size: 13px; margin-top: 2px; line-height: 1.4;}

/* kartu segmen pelanggan */
.kartu-segmen {background: #FFFFFF; border: 1px solid #E2E8F0; border-top: 5px solid var(--warna);
               border-radius: 14px; padding: 16px 18px; box-shadow: 0 2px 8px rgba(15,23,42,.05);}
.kartu-segmen .nama {font-size: 18px; font-weight: 700; color: var(--warna);}
.kartu-segmen .arti {font-size: 12.5px; color: #64748B; margin: 2px 0 10px; min-height: 34px;}
.kartu-segmen .besar {font-size: 30px; font-weight: 700; color: #1E293B; line-height: 1.1;}
.kartu-segmen .besar span {font-size: 13px; font-weight: 500; color: #64748B;}
.kartu-segmen .baris {display: flex; justify-content: space-between; font-size: 13.5px; color: #475569;
                      padding: 6px 0; border-top: 1px solid #F1F5F9;}
.kartu-segmen .baris:first-of-type {margin-top: 10px;}
.kartu-segmen .baris b {color: #1E293B;}

/* kartu hasil prediksi */
.hasil {background: #FFFFFF; border: 1px solid #BFDBFE; border-left: 6px solid #2563EB; border-radius: 12px;
        padding: 16px 20px; box-shadow: 0 2px 8px rgba(37,99,235,.08);}
.hasil .label {font-size: 12px; font-weight: 600; color: #64748B; text-transform: uppercase; letter-spacing: .04em;}
.hasil .nilai {font-size: 32px; font-weight: 700; color: #1E3A8A; margin: 2px 0;}
.hasil .ket {font-size: 13.5px; color: #334155;}

/* tab dan sidebar */
.stTabs [data-baseweb="tab"] {font-weight: 600;}
.brand {display: flex; align-items: center; gap: 10px; padding: 6px 0;}
.brand .logo {width: 38px; height: 38px; border-radius: 10px; background: linear-gradient(135deg,#1E3A8A,#2563EB);
              color: #FFFFFF; font-weight: 700; display: flex; align-items: center; justify-content: center;}
.brand b {color: #1E293B; font-size: 14px;}
.brand span {display: block; color: #64748B; font-size: 12px;}
</style>
"""


def kepala(judul, ket, *chip):
    """Spanduk judul biru di bagian atas halaman, dengan label kecil (chip)."""
    label = "".join(f'<span class="chip">{c}</span>' for c in chip)
    st.markdown(f'<div class="hero"><h1>{judul}</h1><p>{ket}</p>{label}</div>', unsafe_allow_html=True)


def judul_seksi(teks):
    """Judul bagian dengan garis aksen biru di kiri."""
    st.markdown(f'<div class="judul-seksi">{teks}</div>', unsafe_allow_html=True)


def palet_untuk(label):
    """Warna tetap untuk Aktif/Loyal, Menengah, Pasif. Untuk nama lain dipakai palet bawaan."""
    unik = set(label)
    return {k: WARNA[k] for k in unik} if unik <= set(WARNA) else "Set1"


def gaya_grafik(ax):
    """Gaya grafik yang sama untuk semua gambar: latar terang, grid tipis, tanpa garis atas dan kanan."""
    ax.set_facecolor("#F8FAFC")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.spines[["top", "right"]].set_visible(False)
    ax.title.set_fontsize(10)
    ax.title.set_fontweight("bold")


def tampilkan_kartu_segmen(tabel):
    """Satu kartu per segmen: warna sesuai segmen, jumlah pelanggan, dan rata-rata RFM."""
    for kolom, (nama, b) in zip(st.columns(len(tabel)), tabel.iterrows()):
        warna = WARNA.get(nama, "#64748B")
        arti = ARTI_SEGMEN.get(nama, "Urutan berdasarkan rata-rata belanja (Monetary).")
        kolom.markdown(
            f'<div class="kartu-segmen" style="--warna:{warna}">'
            f'<div class="nama">{nama}</div><div class="arti">{arti}</div>'
            f'<div class="besar">{angka_id(b["Jumlah"])}<span> pelanggan ({b["Persen (%)"]:.1f}%)</span></div>'
            f'<div class="baris"><span>Terakhir belanja</span><b>{b["Recency"]:.0f} hari lalu</b></div>'
            f'<div class="baris"><span>Rata-rata transaksi</span><b>{b["Frequency"]:.1f} kali</b></div>'
            f'<div class="baris"><span>Rata-rata belanja</span><b>£{b["Monetary"]:,.0f}</b></div>'
            "</div>",
            unsafe_allow_html=True,
        )


def kartu_hasil(label, nilai, keterangan):
    """Kartu hasil prediksi: label kecil, hasil besar, dan keterangan."""
    st.markdown(
        f'<div class="hasil"><div class="label">{label}</div><div class="nilai">{nilai}</div>'
        f'<div class="ket">{keterangan}</div></div>',
        unsafe_allow_html=True,
    )


def tampilkan_info_dataset(fitur):
    """Ringkasan dataset Dry Bean: jumlah data, duplikat, distribusi kelas, dan contoh baris."""
    df = muat_dataset_drybean()
    if df is None:
        st.info("File `Dry_Bean_Dataset.csv` tidak ditemukan di folder aplikasi, jadi ringkasan dataset tidak ditampilkan.")
        return
    bersih = df.drop_duplicates()  # sama seperti pembersihan di notebook

    d1, d2, d3, d4 = st.columns(4)
    d1.metric("Jumlah data awal", angka_id(len(df)), border=True)
    d2.metric("Baris duplikat dibuang", angka_id(len(df) - len(bersih)), border=True)
    d3.metric("Data yang dipakai", angka_id(len(bersih)), border=True)
    d4.metric("Jumlah fitur", len(fitur), border=True)
    st.caption("Sumber: UCI Machine Learning Repository, Dry Bean Dataset (#602). Setiap baris adalah satu biji kacang "
               "dengan 16 fitur ukuran dan bentuk, serta kolom `Class` berisi jenis kacangnya.")

    with st.expander("Distribusi kelas dan contoh data"):
        hitung = bersih["Class"].value_counts()
        persen = [f"{v / len(bersih) * 100:.1f}".replace(".", ",") + "%" for v in hitung.values]
        c1, c2 = st.columns([1, 2])
        c1.dataframe(pd.DataFrame({"Kelas": hitung.index, "Jumlah": hitung.values, "Persentase": persen}),
                     hide_index=True, width="stretch")
        c2.bar_chart(hitung, color="#2563EB")
        st.write("**Contoh baris dataset:**")
        s1, s2 = st.columns([2, 1])
        n_baris = s1.slider("Jumlah baris", min_value=5, max_value=100, value=10, step=5)
        acak = s2.checkbox("Ambil acak", value=True,
                           help="Dataset terurut per kelas, jadi baris pertama hanya berisi satu jenis kacang (SEKER).")
        contoh_baris = bersih.sample(n_baris, random_state=42) if acak else bersih.head(n_baris)
        st.dataframe(contoh_baris, hide_index=True, width="stretch")
        st.caption("16 fitur: " + ", ".join(fitur))


def gambar_recency_monetary(df):
    fig, ax = plt.subplots(figsize=(6, 4))
    data_plot = df[df["Monetary"] > 0]
    data_plot = data_plot if not data_plot.empty else df
    sns.scatterplot(data=data_plot, x="Recency", y="Monetary", hue="Segmen",
                    palette=palet_untuk(data_plot["Segmen"]), alpha=0.6, ax=ax)
    if (df["Monetary"] > 0).any():
        ax.set_yscale("log")
        ax.set_ylabel("Total belanja (£, skala log)")
    else:
        ax.set_ylabel("Total belanja (£)")
    ax.set_title("Makin kiri = baru belanja, makin atas = belanja besar")
    ax.set_xlabel("Hari sejak belanja terakhir")
    gaya_grafik(ax)
    return fig


def gambar_pca(pc, rasio, label):
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.scatterplot(x=pc[:, 0], y=pc[:, 1], hue=label, palette=palet_untuk(label), alpha=0.6, ax=ax)
    ax.set_xlabel(f"PC1 ({rasio[0] * 100:.1f}%)")
    ax.set_ylabel(f"PC2 ({rasio[1] * 100:.1f}%)")
    ax.set_title("Ringkasan 3 fitur RFM (PCA)")
    gaya_grafik(ax)
    return fig


def tampilkan_dua_grafik(df, pc=None, rasio=None):
    """Grafik 1: Recency vs Monetary. Grafik 2: PCA 2D."""
    g1, g2 = st.columns(2)
    with g1:
        fig = gambar_recency_monetary(df)
        st.pyplot(fig)
        plt.close(fig)
    with g2:
        if pc is not None:
            fig = gambar_pca(pc, rasio, df["Segmen"])
            st.pyplot(fig)
            plt.close(fig)


def tampilkan_hasil_clustering(df, x_scaled, skor):
    """Hasil clustering batch: ringkasan, kartu segmen, visualisasi, tabel label, dan tombol unduh."""
    judul_seksi("Hasil clustering")
    m1, m2 = st.columns(2)
    m1.metric("Jumlah pelanggan", angka_id(len(df)), border=True)
    m2.metric("Silhouette Score", f"{skor:.4f}".replace(".", ",") if skor is not None else "tidak dapat dihitung", border=True)

    ringkasan = ringkas_cluster(df)
    tampilkan_kartu_segmen(ringkasan)
    st.caption("Agglomerative Clustering tidak menghasilkan label noise: setiap pelanggan masuk ke satu cluster.")

    with st.expander("Tabel ringkasan karakteristik cluster"):
        st.dataframe(ringkasan, width="stretch")

    judul_seksi("Sebaran pelanggan")
    pc, rasio = hitung_pca(x_scaled) if len(df) >= 3 else (None, None)
    tampilkan_dua_grafik(df, pc, rasio)

    judul_seksi("Label cluster per pelanggan (50 baris pertama)")
    st.dataframe(df.head(50), hide_index=True, width="stretch")
    st.download_button("Unduh hasil clustering (CSV)", df.to_csv(index=False).encode("utf-8"),
                       file_name="hasil_clustering_batch.csv", mime="text/csv", on_click="ignore")


# ======================================================================
# 4. HALAMAN
# ======================================================================
def halaman_beranda():
    kepala("Proyek UAS Machine Learning",
           "Kelompok C7 · Kelas 3C · Teknik Informatika · Dosen: Danar Putra Pamungkas, M.Kom",
           "Agglomerative Clustering", "AdaBoost", "Online Retail", "Dry Bean")

    # Angka ringkas dari hasil notebook
    k1, k2, k3, k4 = st.columns(4)
    try:
        _, rfm = muat_model_clustering()
        k1.metric("Pelanggan dikelompokkan", angka_id(len(rfm)), border=True)
        k2.metric("Segmen terbentuk", rfm["Segmen"].nunique(), border=True)
    except Exception:
        st.warning("File hasil clustering belum ditemukan.")
    try:
        _, evaluasi, _ = muat_model_klasifikasi()
        k3.metric("Akurasi AdaBoost", persen_id(evaluasi["accuracy"]), border=True)
        k4.metric("Data uji Dry Bean", angka_id(np.array(evaluasi["confusion_matrix"]).sum()), border=True)
    except Exception:
        st.warning("File hasil classification belum ditemukan.")

    judul_seksi("Dua modul aplikasi")
    kiri, kanan = st.columns(2)
    kiri.markdown(
        '<div class="kartu-modul" style="--warna:#2563EB"><h3>Clustering pelanggan</h3>'
        "<p>Pelanggan toko online dikelompokkan menjadi Aktif/Loyal, Menengah, dan Pasif berdasarkan "
        "Recency, Frequency, dan Monetary (RFM).</p>"
        '<div class="kecil">Agglomerative Clustering · dataset Online Retail </div></div>',
        unsafe_allow_html=True,
    )
    kanan.markdown(
        '<div class="kartu-modul" style="--warna:#1E7D48"><h3>Classification kacang</h3>'
        "<p>Jenis kacang kering ditebak dari 16 fitur ukuran dan bentuk bijinya, dengan 7 kelas "
        "yang mungkin.</p>"
        '<div class="kecil">AdaBoost · dataset Dry Bean </div></div>',
        unsafe_allow_html=True,
    )

    judul_seksi("Alur pengerjaan")
    alur = [("Data", "Online Retail dan Dry Bean dari UCI"),
            ("Preprocessing", "Pembersihan data, RFM, scaling"),
            ("Model", "Agglomerative dan AdaBoost"),
            ("Evaluasi", "Silhouette, akurasi, confusion matrix"),
            ("Aplikasi", "Dua modul dalam satu web")]
    for kolom, (i, (judul, ket)) in zip(st.columns(len(alur)), enumerate(alur, 1)):
        kolom.markdown(f'<div class="langkah"><div class="no">{i}</div><div><b>{judul}</b><span>{ket}</span></div></div>',
                       unsafe_allow_html=True)

    judul_seksi("Cara menggunakan")
    a, b, c = st.columns(3)
    for kolom, (i, judul, ket) in zip((a, b, c), [
        (1, "Pilih menu", "Clustering atau Classification di sebelah kiri."),
        (2, "Masukkan data", "Unggah file CSV, atau isi 16 ukuran kacang sendiri."),
        (3, "Baca hasil", "Lihat segmen pelanggan atau jenis kacang hasil prediksi."),
    ]):
        kolom.markdown(f'<div class="langkah"><div class="no">{i}</div><div><b>{judul}</b><span>{ket}</span></div></div>',
                       unsafe_allow_html=True)


def halaman_clustering():
    kepala("Clustering pelanggan", "Mengelompokkan pelanggan toko online dari kebiasaan belanjanya.",
           "Agglomerative Clustering", "Online Retail", "RFM")

    try:
        paket, rfm = muat_model_clustering()
    except Exception as e:
        st.error(
            f"Gagal memuat file clustering ({e}). Pastikan `model_clustering.joblib` dan "
            "`rfm_hasil_cluster.csv` ada di folder yang sama dengan `app.py`."
        )
        return

    tab_hasil, tab_batch = st.tabs(["Hasil pengelompokan", "Coba data sendiri (CSV)"])

    # ---------- Tab 1: hasil dari notebook ----------
    with tab_hasil:
        skor, pc, rasio = hitung_tampilan_utama(rfm, paket["scaler"])
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Pelanggan", angka_id(len(rfm)), border=True)
        c2.metric("Linkage", str(paket.get("linkage", "ward")), border=True,
                  help="Linkage ward dipilih karena menghasilkan distribusi segmen paling seimbang dibanding average k=2.")
        c3.metric("Jumlah cluster (k)", int(paket.get("n_clusters", 3)), border=True)
        c4.metric("Silhouette Score", f"{skor:.4f}".replace(".", ",") if skor is not None else "-", border=True,
                  help="Rentang -1 sampai 1. Makin tinggi, kelompok makin terpisah.")

        judul_seksi("Tiga kelompok pelanggan")
        ringkasan_utama = ringkas_cluster(rfm)
        tampilkan_kartu_segmen(ringkasan_utama)
        st.caption(
            "Agglomerative Clustering tidak menghasilkan data noise: setiap pelanggan masuk ke satu cluster. "
            "Linkage `ward` (k=3, Silhouette 0,2843) dipilih karena jauh lebih seimbang dibanding "
            "`average` (k=2, Silhouette 0,5495) yang membagi 4.294 vs 44 pelanggan."
        )
        with st.expander("Tabel ringkasan karakteristik cluster"):
            st.dataframe(ringkasan_utama, width="stretch")

        judul_seksi("Sebaran pelanggan")
        st.caption("Satu titik adalah satu pelanggan. Hijau: Aktif/Loyal, biru: Menengah, merah: Pasif.")
        tampilkan_dua_grafik(rfm, pc, rasio)

        with st.expander("Label cluster per pelanggan (50 baris pertama)"):
            st.dataframe(rfm.head(50), hide_index=True, width="stretch")

    # ---------- Tab 2: clustering batch dari file upload ----------
    with tab_batch:
        judul_seksi("1. Siapkan file")
        st.write(
            "Unggah CSV berisi **data transaksi Online Retail** (kolom `CustomerID`, `InvoiceNo`, `InvoiceDate`, "
            "`Quantity`, `UnitPrice`) atau **tabel RFM** (kolom `Recency`, `Frequency`, `Monetary`)."
        )
        st.download_button(
            "Unduh contoh CSV (tabel RFM)",
            rfm[FITUR_RFM].sample(min(100, len(rfm)), random_state=42).to_csv(index=False).encode("utf-8"),
            file_name="contoh_rfm.csv", mime="text/csv", on_click="ignore",
        )

        judul_seksi("2. Pilih metode")
        mode = st.radio("Metode penentuan cluster", [MODE_ULANG, MODE_CENTROID], label_visibility="collapsed")
        linkage, k = "ward", 3
        if mode == MODE_ULANG:
            p1, p2 = st.columns(2)
            linkage = p1.selectbox("Linkage", ["ward", "complete", "average"], index=0)
            k = p2.slider("Jumlah cluster (k)", min_value=2, max_value=6, value=3)
            st.caption("Data yang diunggah dikelompokkan ulang dengan Agglomerative. "
                       "Pengaturan awal (ward, k=3) sama dengan model pada notebook.")
        else:
            st.caption(
                "Pelanggan ditetapkan ke centroid terdekat dari hasil notebook (ruang `log1p` + `StandardScaler`). "
                "Ini adalah pendekatan tambahan, bukan prediksi langsung dari Agglomerative Clustering."
            )

        judul_seksi("3. Unggah dan jalankan")
        file = st.file_uploader("Upload CSV", type=["csv"], key="upload_clustering")
        if file is None:
            return

        try:
            df_in = baca_csv(file)

            # Langkah 1: ubah file menjadi tabel RFM
            if set(FITUR_RFM).issubset(df_in.columns):
                df_rfm = df_in.copy()
                df_rfm[FITUR_RFM] = df_rfm[FITUR_RFM].apply(pd.to_numeric, errors="coerce")
                valid = df_rfm[FITUR_RFM].ge(0).all(axis=1)
                if (~valid).any():
                    st.warning(f"{(~valid).sum()} baris kosong, bukan angka, atau negatif dilewati.")
                df_rfm = df_rfm[valid].reset_index(drop=True)
            elif set(KOLOM_TRANSAKSI).issubset(df_in.columns):
                df_rfm, langkah = siapkan_rfm_dari_transaksi(df_in)
                with st.expander("Proses pembentukan data pelanggan dari transaksi", expanded=True):
                    st.write(
                        "Transaksi dibersihkan lalu dirangkum per pelanggan. **Recency** = hari sejak transaksi "
                        "terakhir, **Frequency** = jumlah transaksi (invoice), **Monetary** = total belanja."
                    )
                    tabel_langkah = pd.DataFrame(langkah, columns=["Tahap", "Jumlah"])
                    tabel_langkah["Jumlah"] = tabel_langkah["Jumlah"].map(angka_id)
                    st.table(tabel_langkah)
            else:
                st.error("Kolom CSV tidak sesuai. Gunakan kolom RFM atau kolom transaksi seperti di atas.")
                return

            # Langkah 2: periksa data, lalu jalankan clustering saat tombol ditekan
            if df_rfm.empty:
                st.error("Tidak ada data yang bisa diproses.")
                return
            if mode == MODE_ULANG and not (k < len(df_rfm) <= MAKS_PELANGGAN_ULANG):
                st.error(
                    f"Untuk clustering ulang, jumlah pelanggan ({angka_id(len(df_rfm))}) harus lebih dari "
                    f"k ({k}) dan maksimal {angka_id(MAKS_PELANGGAN_ULANG)}."
                )
                return

            if st.button("Jalankan clustering", type="primary"):
                with st.spinner("Memproses..."):
                    hasil, x_scaled, skor = jalankan_batch(df_rfm, mode, paket, linkage, k)
                tampilkan_hasil_clustering(hasil, x_scaled, skor)
        except Exception as e:
            st.error(f"Terjadi kesalahan saat memproses file: {e}")


def halaman_classification():
    kepala("Classification kacang", "Menebak jenis kacang kering dari 16 ukuran dan bentuk bijinya.",
           "AdaBoost", "Dry Bean", "7 kelas")

    try:
        paket, evaluasi, contoh = muat_model_klasifikasi()
    except Exception as e:
        st.error(
            f"Gagal memuat file classification ({e}). Pastikan `model_adaboost.joblib` dan "
            "`evaluasi_adaboost.json` ada di folder yang sama dengan `app.py`."
        )
        return

    model, fitur = paket["model"], paket["fitur"]
    kelas = evaluasi.get("kelas", paket["kelas"])
    cm = np.array(evaluasi["confusion_matrix"])

    # Ringkasan angka di bagian atas
    k1, k2, k3 = st.columns(3)
    k1.metric("Akurasi data uji", persen_id(evaluasi["accuracy"]), border=True)
    k2.metric(f"Benar dari {angka_id(cm.sum())} data uji", angka_id(np.trace(cm)), border=True)
    k3.metric("Jenis kacang", len(kelas), border=True)
    st.caption(
        "Preprocessing: penghapusan baris duplikat saja (tanpa encoding maupun standardisasi karena "
        "seluruh 16 fitur sudah numerik dan AdaBoost berbasis pohon keputusan)."
    )

    judul_seksi("Tentang dataset")
    tampilkan_info_dataset(fitur)

    area_prediksi = st.container()  # tempat menu prediksi (diisi di bawah, tampil di atas)

    judul_seksi("Evaluasi model")
    with st.expander("Detail evaluasi model (confusion matrix dan classification report)"):
        st.caption("Baris adalah jenis asli, kolom adalah tebakan. Angka di diagonal berarti tebakan benar.")
        c1, c2 = st.columns([1, 2])
        with c1:
            st.write("**Parameter terbaik (GridSearchCV 5-fold):**")
            st.json(evaluasi.get("parameter", {}))
            st.caption("Split data: 80% latih / 20% uji (`stratify=y`, `random_state=42`).")
        with c2:
            fig, ax = plt.subplots(figsize=(6.2, 4.4))
            sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=kelas, yticklabels=kelas, ax=ax)
            ax.set_xlabel("Prediksi")
            ax.set_ylabel("Asli")
            ax.set_title("Confusion Matrix: AdaBoost")
            plt.xticks(rotation=30)
            plt.yticks(rotation=0)
            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)
        laporan = pd.DataFrame(evaluasi["laporan"]).T.round(3).drop(index="accuracy", errors="ignore")
        st.dataframe(laporan, width="stretch")

    with st.expander("Analisis kesalahan dan keterbatasan"):
        salah = [
            (kelas[i], kelas[j], int(cm[i, j]))
            for i in range(len(kelas))
            for j in range(len(kelas))
            if i != j and cm[i, j] > 0
        ]
        salah.sort(key=lambda t: -t[2])
        st.write(
            f"Salah prediksi: **{angka_id(cm.sum() - np.trace(cm))} dari {angka_id(cm.sum())}** data uji. "
            "Pasangan kelas yang paling sering tertukar:"
        )
        st.table(pd.DataFrame(salah[:5], columns=["Kelas asli", "Diprediksi sebagai", "Jumlah"]))
        st.write(
            "**Keterbatasan:** model hanya mengenal 7 jenis kacang pada dataset ini; nilai probabilitas AdaBoost "
            "tidak terkalibrasi sehingga tidak sama dengan peluang sebenarnya; dan hasil dinilai dari satu kali "
            "pembagian data latih dan uji."
        )

    with area_prediksi:
        judul_seksi("Coba prediksi")
    tab_satu, tab_batch = area_prediksi.tabs(["Coba satu data", "Coba banyak data (CSV)"])

    # ---------- Tab 1: prediksi satu data ----------
    with tab_satu:
        st.write("Pilih nomor contoh, lalu klik tombol prediksi. Angka di bawah juga boleh diubah.")
        idx = 0
        nilai_awal = pd.Series({f: 0.0 for f in fitur})
        if contoh is not None:
            idx = int(st.number_input("Nomor contoh dari data uji", min_value=0, max_value=len(contoh) - 1, value=0, step=1))
            nilai_awal = contoh.iloc[idx]
            if "Class" in contoh.columns:
                st.caption(f"Jenis kacang sebenarnya pada contoh #{idx}: **{nilai_awal['Class']}**")

        kolom = st.columns(4)
        isian = {}
        for i, nama in enumerate(fitur):
            isian[nama] = kolom[i % 4].number_input(
                nama, value=float(nilai_awal[nama]), format="%.6f", key=f"bean_{nama}_{idx}")

        if st.button("Prediksi jenis kacang", type="primary"):
            x = pd.DataFrame([isian], columns=fitur)
            prediksi = model.predict(x)[0]
            proba = model.predict_proba(x)[0]

            kiri, kanan = st.columns([1, 1.4])
            with kiri:
                catatan = f"Probabilitas tertinggi: <b>{proba.max() * 100:.2f}%</b>"
                if contoh is not None and "Class" in contoh.columns:
                    belum_diubah = np.allclose(list(isian.values()), nilai_awal[fitur].astype(float), atol=1e-5)
                    if not belum_diubah:
                        catatan += "<br>Angka sudah diubah, jadi tidak ada label asli untuk dibandingkan."
                    elif prediksi == nilai_awal["Class"]:
                        catatan += f"<br>✅ Sesuai label asli (<b>{nilai_awal['Class']}</b>)."
                    else:
                        catatan += f"<br>❌ Berbeda dari label asli (<b>{nilai_awal['Class']}</b>)."
                kartu_hasil("Hasil prediksi", prediksi, catatan)
            with kanan:
                fig, ax = plt.subplots(figsize=(6, 3.2))
                warna_bar = ["#2563EB" if c == prediksi else "#CBD5E1" for c in model.classes_]
                ax.barh(model.classes_, proba * 100, color=warna_bar, height=0.6)
                ax.set_xlim(0, 110)
                ax.set_xlabel("Probabilitas (%)")
                ax.set_title("Probabilitas tiap kelas")
                for i, v in enumerate(proba * 100):
                    ax.text(v + 1.5, i, f"{v:.1f}%", va="center", fontsize=8)
                gaya_grafik(ax)
                plt.tight_layout()
                st.pyplot(fig)
                plt.close(fig)

    # ---------- Tab 2: prediksi banyak data ----------
    with tab_batch:
        st.write(
            "Unggah CSV yang memuat 16 kolom fitur Dry Bean. Kolom `Class` bersifat opsional; jika ada, "
            "aplikasi menghitung akurasinya."
        )
        if contoh is not None:
            st.download_button(
                "Unduh contoh CSV (data uji Dry Bean)",
                contoh.head(200).to_csv(index=False).encode("utf-8"),
                file_name="contoh_uji_drybean_200.csv", mime="text/csv", on_click="ignore",
            )

        file = st.file_uploader("Upload CSV data Dry Bean", type=["csv"], key="upload_bean")
        if file is None:
            return
        try:
            df = baca_csv(file)
            kurang = [f for f in fitur if f not in df.columns]
            if kurang:
                st.error(f"Kolom fitur berikut tidak ditemukan di CSV: {kurang}")
                return

            hasil = df.copy()
            x_uji = hasil[fitur].apply(pd.to_numeric, errors="coerce")
            valid = x_uji.notna().all(axis=1)
            if (~valid).any():
                st.warning(f"{(~valid).sum()} baris memiliki nilai kosong/bukan angka dan dilewati.")
            hasil = hasil[valid].reset_index(drop=True)
            x_uji = x_uji[valid].reset_index(drop=True)
            if hasil.empty:
                st.error("Tidak ada baris valid untuk diprediksi.")
                return

            hasil["Prediksi"] = model.predict(x_uji)
            if "Class" in hasil.columns:
                st.metric("Akurasi pada file yang diunggah",
                          persen_id(accuracy_score(hasil["Class"], hasil["Prediksi"])), border=True)
                hasil["Benar?"] = hasil["Class"] == hasil["Prediksi"]

            st.write("**Jumlah data per jenis hasil prediksi:**")
            st.bar_chart(hasil["Prediksi"].value_counts(), color="#2563EB")
            st.dataframe(hasil.head(50), hide_index=True, width="stretch")
            st.download_button("Unduh hasil prediksi (CSV)", hasil.to_csv(index=False).encode("utf-8"),
                               file_name="hasil_prediksi_drybean.csv", mime="text/csv", on_click="ignore")
        except Exception as e:
            st.error(f"Gagal memproses CSV: {e}")


# ======================================================================
# 5. MENU NAVIGASI
# ======================================================================
def main():
    st.markdown(CSS, unsafe_allow_html=True)  # gaya tampilan dipasang sekali untuk semua halaman
    halaman = st.navigation([
        st.Page(halaman_beranda, title="Beranda", icon=":material/home:", default=True),
        st.Page(halaman_clustering, title="Clustering", icon=":material/scatter_plot:", url_path="clustering"),
        st.Page(halaman_classification, title="Classification", icon=":material/category:", url_path="classification"),
    ])
    with st.sidebar:
        st.markdown('<div class="brand"><div class="logo">ML</div><div><b>UAS Machine Learning</b>'
                    "<span>Kelompok C7 · Kelas 3C</span></div></div>", unsafe_allow_html=True)
    halaman.run()


if __name__ == "__main__":
    main()