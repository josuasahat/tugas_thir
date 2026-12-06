"""Menjalankan alur analisis (Bab III) dan menyimpan artefak untuk dashboard.

Alur yang sama dengan notebook: data understanding, data preparation, K-Means, Random Forest,
dan kriteria SAW. Hasilnya folder `artefak/` dan `artefak.zip` yang dibaca app.py.

Pemakaian:
    pip install -r requirements.txt
    python latih_model.py DATASET_RAW_CORE_BANKING.xlsx            # grid lengkap (lama)
    python latih_model.py DATASET_RAW_CORE_BANKING.xlsx --cepat    # grid kecil untuk uji cepat
    python latih_model.py DATASET_RAW_CORE_BANKING.xlsx --k 4      # tetapkan jumlah segmen sendiri

File `KUNCI_PSEUDONIM_RAHASIA.csv` menghubungkan ID samaran dengan CIF asli.
Jangan unggah file ini ke GitHub atau ke dashboard.
"""
import argparse, os, json, shutil, warnings, joblib
import numpy as np, pandas as pd, sklearn
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.cluster import KMeans
from sklearn.metrics import (silhouette_score, davies_bouldin_score, adjusted_rand_score, accuracy_score,
                             precision_score, recall_score, f1_score, confusion_matrix, classification_report)
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
warnings.filterwarnings("ignore")

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("data", help="file Excel data core banking (DATASET_RAW_CORE_BANKING.xlsx)")
ap.add_argument("--tanggal", default="2026-11-20", help="tanggal posisi data, dasar perhitungan usia (YYYY-MM-DD)")
ap.add_argument("--k", type=int, default=None, help="jumlah segmen; kosongkan untuk memilih silhouette tertinggi")
ap.add_argument("--cepat", action="store_true", help="grid hyperparameter kecil untuk uji cepat")
ap.add_argument("--balanced", action="store_true", help="class_weight='balanced' bila ukuran segmen sangat tidak seimbang")
ap.add_argument("--nama-segmen", default="{}", help='JSON nama segmen, contoh: \'{"1": "Pensiunan aktif", "2": "..."}\'')
ap.add_argument("--keluar", default="artefak", help="folder keluaran artefak")
arg = ap.parse_args()

# ---------------- konfigurasi penelitian ----------------
TANGGAL_REFERENSI = arg.tanggal
RANDOM_STATE      = 42
K_RANGE           = range(2, 11)
K_TERPILIH        = arg.k
ARI_SEEDS         = [0, 1, 2, 3, 4]
GRID_LENGKAP      = not arg.cepat
CLASS_WEIGHT      = "balanced" if arg.balanced else None
NAMA_SEGMEN       = {int(k): v for k, v in json.loads(arg.nama_segmen).items()}
FOLDER_ARTEFAK    = arg.keluar
os.makedirs(FOLDER_ARTEFAK, exist_ok=True)

# ---------------- data understanding ----------------
raw = pd.read_excel(arg.data)
for c in raw.select_dtypes(include="object").columns.union(raw.select_dtypes(include="string").columns):
    raw[c] = raw[c].astype("string").str.strip().replace({"": pd.NA, "-": pd.NA})
raw = raw.rename(columns={"SALDO_MENGENDAP (IDR)": "SALDO_MENGENDAP",
                          "LAMA_MENJADI_NASABAH_TAHUN": "LAMA_NASABAH",
                          "FREKUENSI_TRANSAKSI_PER_BULAN": "FREKUENSI_TRANSAKSI"})
NUM_RAW = ["SALDO_MENGENDAP", "RATA_MUTASI_KREDIT", "LAMA_NASABAH", "FREKUENSI_TRANSAKSI"]
print("Jumlah baris   :", len(raw))
print("CIF unik       :", raw["CIFBTN"].nunique())
print("Rekening unik  :", raw["ACCOUNT_NUMBER"].nunique())
print("Baris duplikat :", raw.duplicated().sum())
print("\nNilai hilang per kolom:\n", raw.isna().sum()[lambda s: s > 0])
print("\nKolom bernilai tunggal:", [c for c in raw.columns if raw[c].nunique(dropna=False) == 1])
print(raw[NUM_RAW].describe().T)

# ---------------- data preparation ----------------
# (a) agregasi ke level nasabah (CIF) + (b) rekayasa fitur
ref = pd.Timestamp(TANGGAL_REFERENSI)
raw["USIA"] = (ref - pd.to_datetime(raw["TANGGALLAHIR"])).dt.days / 365.25
utama = raw.loc[raw.groupby("CIFBTN")["RATA_MUTASI_KREDIT"].idxmax()].set_index("CIFBTN")  # rekening dengan mutasi kredit terbesar
agg = raw.groupby("CIFBTN").agg(SALDO_MENGENDAP=("SALDO_MENGENDAP", "sum"),
                                RATA_MUTASI_KREDIT=("RATA_MUTASI_KREDIT", "sum"),
                                FREKUENSI_TRANSAKSI=("FREKUENSI_TRANSAKSI", "sum"),
                                LAMA_NASABAH=("LAMA_NASABAH", "max"),
                                JUMLAH_REKENING=("ACCOUNT_NUMBER", "nunique"),
                                PUNYA_NO_HP=("NO_HP", lambda s: int(s.notna().any())))
KAT_ASAL = ["USIA", "JENIS_KELAMIN", "DESKRIPSIKODEMITRA", "INSTANSIPENYALUR", "PRODUCT_CODE", "NAMA_OUTLET", "KOTA_KABUPATEN"]
df = agg.join(utama[KAT_ASAL])

# (c) nilai hilang & inkonsistensi
df["DESKRIPSIKODEMITRA"] = df["DESKRIPSIKODEMITRA"].fillna("Tidak diketahui")
df["INSTANSIPENYALUR"]   = df["INSTANSIPENYALUR"].fillna("Tidak diketahui")
df["KOTA_KABUPATEN"] = (df["KOTA_KABUPATEN"].fillna("Tidak diketahui").str.upper()
                        .str.replace(r"\d+", "", regex=True).str.replace(r"^(KOTA|KAB\.?|KABUPATEN)\s+", "", regex=True)
                        .str.replace(r"\s+", "", regex=True))
def kelompok_mitra(x):
    if x in ("TASPEN", "ASABRI", "DANA PENSIUN PERKEBUNAN", "Tidak diketahui"): return x
    if str(x).startswith("DANA PENSIUN"): return "DANA PENSIUN LAINNYA"
    return "LAINNYA"
df["KELOMPOK_MITRA"] = df["DESKRIPSIKODEMITRA"].map(kelompok_mitra)
df["RASIO_SALDO_MUTASI"] = df["SALDO_MENGENDAP"] / df["RATA_MUTASI_KREDIT"]
df["USIA_DI_BAWAH_45"] = (df["USIA"] < 45).astype(int)   # ditandai untuk diverifikasi, tidak dihapus

# (d) anonimisasi: CIF diganti kode samaran; kunci disimpan terpisah dan TIDAK dibaca dashboard
df = df.reset_index()
df.insert(0, "ID_NASABAH", [f"NSB-{i:05d}" for i in range(1, len(df) + 1)])
df[["ID_NASABAH", "CIFBTN"]].to_csv("KUNCI_PSEUDONIM_RAHASIA.csv", index=False)
df = df.drop(columns=["CIFBTN", "DESKRIPSIKODEMITRA"])
print("\nNasabah setelah agregasi:", len(df), "| usia < 45 th:", df["USIA_DI_BAWAH_45"].sum())

# (e) seleksi fitur, transformasi ln, dan standardisasi z-score
FITUR_CLUSTER = ["USIA", "SALDO_MENGENDAP", "RATA_MUTASI_KREDIT", "LAMA_NASABAH", "FREKUENSI_TRANSAKSI", "RASIO_SALDO_MUTASI"]
FITUR_LOG = ["SALDO_MENGENDAP", "RASIO_SALDO_MUTASI"]
assert (df[FITUR_LOG] > 0).all().all(), "Transformasi ln membutuhkan nilai > 0"
X_cl = df[FITUR_CLUSTER].copy()
X_cl[FITUR_LOG] = np.log(X_cl[FITUR_LOG])
scaler = StandardScaler().fit(X_cl)
Z = scaler.transform(X_cl)

# ---------------- modeling 1: K-Means ----------------
hasil_k = []
for k in K_RANGE:
    km = KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=RANDOM_STATE).fit(Z)
    hasil_k.append({"k": k, "WCSS": km.inertia_, "Silhouette": silhouette_score(Z, km.labels_),
                    "DBI": davies_bouldin_score(Z, km.labels_)})
    print(hasil_k[-1])
k_eval = pd.DataFrame(hasil_k)
K = K_TERPILIH or int(k_eval.loc[k_eval["Silhouette"].idxmax(), "k"])
print("k digunakan:", K, "(otomatis: silhouette tertinggi)" if K_TERPILIH is None else "(ditetapkan peneliti)")

# model akhir; label diurutkan berdasarkan ukuran segmen (Segmen 1 = terbesar)
km = KMeans(n_clusters=K, init="k-means++", n_init=10, random_state=RANDOM_STATE).fit(Z)
urut = pd.Series(km.labels_).value_counts().index
peta = {lama: baru for baru, lama in enumerate(urut, start=1)}
df["SEGMEN"] = pd.Series(km.labels_).map(peta).values

# uji stabilitas dengan Adjusted Rand Index
ari = pd.DataFrame([{"random_state": s,
                     "ARI": adjusted_rand_score(km.labels_, KMeans(n_clusters=K, init="k-means++", n_init=10, random_state=s).fit(Z).labels_)}
                    for s in ARI_SEEDS])
print(ari)

# centroid pada skala asli
cent = pd.DataFrame(scaler.inverse_transform(km.cluster_centers_), columns=FITUR_CLUSTER)
cent[FITUR_LOG] = np.exp(cent[FITUR_LOG])
cent.index = [peta[i] for i in range(K)]; cent = cent.sort_index(); cent.index.name = "SEGMEN"

profil = df.groupby("SEGMEN").agg(JUMLAH=("ID_NASABAH", "size"), **{c: (c, "mean") for c in FITUR_CLUSTER},
                                  JUMLAH_REKENING=("JUMLAH_REKENING", "mean"),
                                  PROPORSI_TANPA_HP=("PUNYA_NO_HP", lambda s: 1 - s.mean()))
profil["PERSEN"] = profil["JUMLAH"] / profil["JUMLAH"].sum() * 100
profil["NAMA"] = [NAMA_SEGMEN.get(s, f"Segmen {s}") for s in profil.index]
print(profil.round(2))

pc = PCA(n_components=2, random_state=RANDOM_STATE).fit(Z)
df[["PC1", "PC2"]] = pc.transform(Z)

# ---------------- modeling 2: Random Forest ----------------
FITUR_NUM = FITUR_CLUSTER + ["JUMLAH_REKENING", "PUNYA_NO_HP"]
FITUR_KAT = ["JENIS_KELAMIN", "KELOMPOK_MITRA", "PRODUCT_CODE", "NAMA_OUTLET"]
X, y = df[FITUR_NUM + FITUR_KAT], df["SEGMEN"]
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)

prep = ColumnTransformer([("kat", OneHotEncoder(handle_unknown="ignore"), FITUR_KAT)], remainder="passthrough",
                         verbose_feature_names_out=False)
pipe = Pipeline([("prep", prep), ("rf", RandomForestClassifier(random_state=RANDOM_STATE, class_weight=CLASS_WEIGHT, n_jobs=-1))])
grid = ({"rf__n_estimators": [100, 200, 300], "rf__max_depth": [None, 10, 20], "rf__min_samples_split": [2, 5, 10],
         "rf__min_samples_leaf": [1, 2, 4], "rf__max_features": ["sqrt", "log2"]} if GRID_LENGKAP else
        {"rf__n_estimators": [100], "rf__max_depth": [None, 10]})
gs = GridSearchCV(pipe, grid, scoring="f1_macro", cv=StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE), n_jobs=-1, verbose=1)
gs.fit(X_tr, y_tr)
model = gs.best_estimator_
print("Parameter terbaik:", gs.best_params_, "| F1-macro CV:", round(gs.best_score_, 4))

y_pred = model.predict(X_te)
metrik = {"accuracy": accuracy_score(y_te, y_pred), "precision_macro": precision_score(y_te, y_pred, average="macro"),
          "recall_macro": recall_score(y_te, y_pred, average="macro"), "f1_macro": f1_score(y_te, y_pred, average="macro"),
          "f1_macro_cv": gs.best_score_}
print({k: round(v, 4) for k, v in metrik.items()})
print(classification_report(y_te, y_pred))
cm = confusion_matrix(y_te, y_pred, labels=sorted(y.unique()))

# tingkat kepentingan fitur: MDI (per fitur hasil encoding) dan permutation importance (per variabel asli, data uji)
mdi = pd.Series(model.named_steps["rf"].feature_importances_, index=model.named_steps["prep"].get_feature_names_out()).sort_values(ascending=False)
perm = permutation_importance(model, X_te, y_te, scoring="f1_macro", random_state=RANDOM_STATE, n_jobs=-1)
perm = pd.DataFrame({"mean": perm.importances_mean, "std": perm.importances_std}, index=X_te.columns).sort_values("mean", ascending=False)
print(perm.round(4))

# ---------------- deployment: kriteria SAW & artefak ----------------
kriteria = profil[["RATA_MUTASI_KREDIT", "SALDO_MENGENDAP", "RASIO_SALDO_MUTASI", "FREKUENSI_TRANSAKSI",
                   "PROPORSI_TANPA_HP", "USIA"]].copy()

df.to_csv(f"{FOLDER_ARTEFAK}/data_segmen.csv", index=False)
k_eval.to_csv(f"{FOLDER_ARTEFAK}/k_eval.csv", index=False)
ari.to_csv(f"{FOLDER_ARTEFAK}/ari.csv", index=False)
profil.to_csv(f"{FOLDER_ARTEFAK}/profil.csv")
cent.to_csv(f"{FOLDER_ARTEFAK}/centroid.csv")
kriteria.to_csv(f"{FOLDER_ARTEFAK}/kriteria_saw.csv")
mdi.rename("MDI").to_csv(f"{FOLDER_ARTEFAK}/mdi.csv")
perm.to_csv(f"{FOLDER_ARTEFAK}/permutation.csv")
pd.DataFrame(cm, index=sorted(y.unique()), columns=sorted(y.unique())).to_csv(f"{FOLDER_ARTEFAK}/confusion.csv")
pd.DataFrame(classification_report(y_te, y_pred, output_dict=True)).T.to_csv(f"{FOLDER_ARTEFAK}/class_report.csv")
joblib.dump(model, f"{FOLDER_ARTEFAK}/model_rf.joblib")
json.dump({"K": K, "metrik": metrik, "best_params": {k: (str(v) if v is None else v) for k, v in gs.best_params_.items()},
           "n_baris_awal": int(len(raw)), "n_nasabah": int(len(df)), "tanggal_referensi": TANGGAL_REFERENSI,
           "fitur_num": FITUR_NUM, "fitur_kat": FITUR_KAT,
           "pilihan_kat": {c: sorted(df[c].dropna().unique().tolist()) for c in FITUR_KAT},
           "silhouette": float(k_eval.set_index("k").loc[K, "Silhouette"]), "dbi": float(k_eval.set_index("k").loc[K, "DBI"]),
           "nama_segmen": {int(s): n for s, n in profil["NAMA"].items()},
           "sklearn_version": sklearn.__version__, "class_weight": CLASS_WEIGHT},
          open(f"{FOLDER_ARTEFAK}/meta.json", "w"), indent=1, default=float)
shutil.make_archive(FOLDER_ARTEFAK, "zip", FOLDER_ARTEFAK)
print("\nArtefak tersimpan di", FOLDER_ARTEFAK + "/ dan", FOLDER_ARTEFAK + ".zip:", sorted(os.listdir(FOLDER_ARTEFAK)))
print("scikit-learn", sklearn.__version__, "(versi ini harus sama dengan requirements.txt di Streamlit Cloud)")
