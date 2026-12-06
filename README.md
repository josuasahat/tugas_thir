# Dashboard Segmentasi Nasabah Pensiun

Dashboard analitis untuk tugas akhir **Analisis Segmentasi dan Klasifikasi Profil Nasabah Pensiun** di Bank BTN KC Pematang Siantar.
Dashboard ini memakai K-Means untuk segmentasi, Random Forest untuk klasifikasi, dan SAW untuk prioritas layanan pada tahap *deployment* CRISP-DM.

Halaman yang tersedia:

- **Ringkasan**: temuan utama, buku saldo (saldo tertahan dalam bulan dana pensiun), kartu segmen, matriks prioritas, dan sebaran per outlet.
- **Profil segmen**: profil tiap segmen, perbandingan dengan segmen lain atau rata-rata, sidik profil, peta PCA, dan jelajah multivariabel.
- **Variabel penentu**: kinerja Random Forest, permutation importance, MDI, dan confusion matrix.
- **Prioritas layanan**: matriks SAW, asal skor tiap kriteria, simulasi bobot, dan daftar nasabah yang bisa diunduh.
- **Simulasi penempatan**: ubah profil nasabah untuk melihat segmen yang dikenali model.

## Isi repositori

| File | Fungsi |
| --- | --- |
| `app.py` | Dashboard Streamlit |
| `latih_model.py` | Menjalankan seluruh analisis dari file Excel dan menghasilkan `artefak.zip` |
| `Dashboard_Segmentasi_Nasabah_Pensiun_BTN.ipynb` | Notebook Colab dengan alur yang sama, ditambah pratinjau dashboard |
| `requirements.txt` | Pustaka untuk Streamlit Community Cloud |
| `.streamlit/config.toml` | Tema warna dashboard |

## Data tidak disimpan di GitHub

Repositori ini publik. Karena itu file berikut **tidak boleh** di-commit, dan sudah dikecualikan di `.gitignore`:

- `DATASET_RAW_CORE_BANKING.xlsx` (data mentah bank)
- `KUNCI_PSEUDONIM_RAHASIA.csv` (penghubung ID samaran ke CIF asli)
- `artefak/` dan `artefak.zip` (hasil analisis per nasabah dengan ID samaran)

Dashboard yang di-deploy akan meminta `artefak.zip` saat dibuka. File itu hanya dipakai selama sesi browser tersebut.

## Langkah 1: buat artefak.zip

**Lewat Google Colab (disarankan)**

1. Buka `Dashboard_Segmentasi_Nasabah_Pensiun_BTN.ipynb` di Google Colab.
2. Jalankan `Runtime → Run all`, lalu unggah `DATASET_RAW_CORE_BANKING.xlsx` saat diminta.
3. Sel **Unduh artefak** akan mengunduh `artefak.zip` ke komputer Anda.

**Lewat komputer sendiri**

```bash
pip install -r requirements.txt
```

```bash
python latih_model.py DATASET_RAW_CORE_BANKING.xlsx
```

Tambahkan `--cepat` untuk uji cepat (grid kecil), atau `--k 4` untuk menetapkan jumlah segmen sendiri.
Nama segmen bisa diisi dengan `--nama-segmen '{"1": "Pensiunan aktif", "2": "..."}'`.

## Langkah 2: deploy ke Streamlit Community Cloud

1. Masuk ke [share.streamlit.io](https://share.streamlit.io) dengan akun GitHub.
2. Pilih **Create app**, lalu **Deploy a public app from GitHub**.
3. Isi: repository `josuasahat/tugas_thir`, branch `main`, main file path `app.py`.
4. Di **Advanced settings**, pilih Python **3.12** atau **3.13**.
5. Klik **Deploy** dan tunggu instalasi selesai (beberapa menit).
6. Buka link aplikasi, lalu unggah `artefak.zip` dari langkah 1.

## Catatan versi

`model_rf.joblib` disimpan dengan pickle, jadi versi `scikit-learn` saat melatih harus sama dengan versi di server.
Keduanya dikunci di `scikit-learn==1.9.1` (di `requirements.txt` dan di sel instalasi notebook).
Bila versinya berbeda, halaman Simulasi penempatan akan menampilkan peringatan.
