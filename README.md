# Aplikasi UAS Machine Learning - Kelompok C7 (Kelas 3C)

Program Studi Teknik Informatika · Dosen pengampu: Danar Putra Pamungkas, M.Kom

Aplikasi web sederhana (Streamlit) dengan dua modul:

| Modul | Algoritma | Dataset | Fungsi |
|---|---|---|---|
| **Clustering** | Agglomerative Clustering (linkage `ward`, k=3) | Online Retail (UCI #352), fitur RFM | Segmentasi pelanggan, diproses secara batch |
| **Classification** | AdaBoost (GridSearchCV 5-fold) | Dry Bean (UCI #602), 16 fitur numerik, 7 kelas | Prediksi jenis kacang kering |

## Hasil ringkas

- **Clustering:** 541.909 baris transaksi dibersihkan menjadi 392.692 baris, lalu dirangkum menjadi **4.338 pelanggan** (Recency, Frequency, Monetary). Hasil `ward` k=3 dengan Silhouette Score **0,2843**: Aktif/Loyal 1.105, Menengah 1.517, dan Pasif 1.716 pelanggan.
- **Classification:** akurasi **90,48%** pada 2.709 data uji (258 salah prediksi). Parameter terbaik: `max_depth=4`, `n_estimators=50`, `learning_rate=0.5`. Pembagian data 80:20 (`stratify=y`, `random_state=42`).

## Isi folder

```
app.py                              kode aplikasi
requirements.txt                    daftar library
jalankan.bat                        pintasan menjalankan aplikasi di Windows
.streamlit/config.toml              tema tampilan

model_clustering.joblib             scaler, centroid, nama segmen  (hasil notebook clustering)
rfm_hasil_cluster.csv               tabel RFM dan label cluster    (hasil notebook clustering)
model_adaboost.joblib               model AdaBoost                 (hasil notebook classification)
evaluasi_adaboost.json              ringkasan evaluasi model       (hasil notebook classification)
contoh_uji_drybean.csv              data uji untuk dicoba          (hasil notebook classification)

Agglomerative_onlineretail.ipynb    notebook clustering
AdaBoost_DryBean.ipynb              notebook classification
Online Retail.csv                   dataset clustering
Dry_Bean_Dataset.csv                dataset classification
```

Lima file hasil notebook harus berada di folder yang sama dengan `app.py`.
Aplikasi hanya **memuat** hasil notebook dan tidak melatih model.

## Instalasi dan menjalankan

Kebutuhan: Python 3.10 atau lebih baru (dikembangkan pada Python 3.13).

1. Buka terminal di dalam folder proyek ini. Disarankan memakai virtual environment:

   ```
   python -m venv .venv
   .venv\Scripts\activate          (Windows)
   source .venv/bin/activate        (Mac/Linux)
   ```

2. Pasang library:

   ```
   pip install -r requirements.txt
   ```

3. Jalankan aplikasi:

   ```
   streamlit run app.py
   ```

   Aplikasi terbuka di browser pada alamat http://localhost:8501.
   Di Windows bisa juga klik dua kali `jalankan.bat`.

## Cara menggunakan aplikasi

**Beranda:** ringkasan proyek, jumlah pelanggan hasil clustering, dan akurasi AdaBoost.

**Clustering**
- Tab *Hasil pengelompokan*: hasil utama dari notebook, yaitu Silhouette Score, tiga kartu segmen
  (Aktif/Loyal, Menengah, Pasif), grafik sebaran, dan tabel label cluster.
- Tab *Coba data sendiri (CSV)*: unggah `Online Retail.csv` (data transaksi) atau tabel RFM
  (kolom `Recency`, `Frequency`, `Monetary`), pilih metode, lalu klik *Jalankan clustering*.
  Hasilnya dapat diunduh sebagai CSV. Tombol *Unduh contoh CSV* menyediakan contoh tabel RFM.

**Classification**
- Ringkasan dataset Dry Bean, evaluasi model (accuracy, confusion matrix, classification report),
  dan analisis kesalahan prediksi.
- Tab *Coba satu data*: pilih nomor contoh dari data uji atau isi 16 fitur sendiri, lalu klik prediksi.
- Tab *Coba banyak data (CSV)*: unggah CSV berisi 16 kolom fitur (contoh: `contoh_uji_drybean.csv`).

## Catatan metode

- **Agglomerative Clustering tidak dapat memprediksi satu data baru secara langsung**, karena cluster
  dibentuk dari seluruh data sekaligus.
- Karena itu modul clustering bekerja secara **batch**. Metode utamanya adalah **clustering ulang**:
  data yang diunggah dikelompokkan ulang dengan Agglomerative (pengaturan awal `ward`, k=3, sama dengan notebook).
  Hasilnya dapat berbeda dari notebook jika data yang diunggah berbeda.
- Sebagai mekanisme tambahan tersedia **penugasan ke centroid terdekat**: tiap pelanggan ditetapkan ke
  pusat cluster hasil notebook. Ini **bukan** prediksi langsung dari Agglomerative Clustering. Pada data
  Online Retail penuh, sekitar 10% pelanggan mendapat segmen berbeda dibanding clustering ulang.
- Agglomerative tidak menghasilkan data noise: setiap pelanggan masuk ke satu cluster.
- Clustering ulang dibatasi maksimal 20.000 pelanggan karena memakan memori besar.
- File transaksi Online Retail dari UCI berformat `.xlsx`. Simpan sebagai `.csv` sebelum diunggah.

## Melatih ulang model

Jalankan **Run All** pada `Agglomerative_onlineretail.ipynb` dan `AdaBoost_DryBean.ipynb`.
Kedua notebook menyimpan ulang file hasilnya. Setelah itu muat ulang aplikasi. Kelima file hasil harus
berasal dari satu kali jalan yang sama, jangan menimpa sebagian saja.

## Anggota dan peran

| Nama | NPM | Peran |
|---|---|---|
| Destria Ferdiana | 2413020182 | (isi) |
| Iqbal Maulana Ibrahim | 2413020095 | (isi) |
| Rizky Maulana | 2413020183 | (isi) |

## Tautan GDrive kelompok

(isi)
