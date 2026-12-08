# Import Library
import os
import itertools
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
import shap
import statsmodels.api as sm
import pmdarima as pm
from scipy import stats
from mpmath import mp, mpf, binomial
from statsmodels.stats.diagnostic import linear_reset
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from sklearn.model_selection import TimeSeriesSplit
from xgboost import XGBRegressor

# Konfigurasi
DATA_PATH = "data_penelitian.csv"
OUT = "hasil"
os.makedirs(OUT, exist_ok=True)
sns.set_theme(style="whitegrid")
ORDER = ["D102265TIC_PV", "D103260PIC_PV", "D101264FTS", "D101460TIC", "D101264FTSCL", "D101463PIC_PV", "GAS_MMBTU"]
XC, Y = ORDER[:-1], ORDER[-1]
NAMA = {"D102265TIC_PV": "X1", "D103260PIC_PV": "X2", "D101460TIC": "X3", "D101264FTS": "X4",
        "D101264FTSCL": "X5", "D101463PIC_PV": "X6", "GAS_MMBTU": "Y"}
URUT = ["X1", "X2", "X3", "X4", "X5", "X6", "Y"]
KOL = {v: k for k, v in NAMA.items()}
LABEL = {"X1": "Temperature Inlet Chamber", "X2": "Chamber Pressure", "X3": "Temperature Preheater",
         "X4": "Feed Density", "X5": "Flow Feed", "X6": "Nozzle Pressure", "Y": "Total Konsumsi Gas"}
SATUAN = {"X1": "°C", "X2": "mbar", "X3": "°C", "X4": "kg/L", "X5": "kg/h", "X6": "bar", "Y": "MMBtu"}
MATH = {"X1": r"$\mathit{Temperature\ Inlet\ Chamber}$ (°C)", "X2": r"$\mathit{Chamber\ Pressure}$ (mbar)",
        "X3": r"$\mathit{Temperature\ of\ Preheater}$ (°C)", "X4": r"$\mathit{Feed\ Density}$ (kg/L)",
        "X5": r"$\mathit{Flow\ Feed}$ (kg/h)", "X6": r"$\mathit{Nozzle\ Pressure}$ (bar)",
        "Y": "Total Konsumsi Gas (MMBtu)"}
LIMIT = {"D102265TIC_PV": (160, 195), "D103260PIC_PV": (-1.0, -0.2), "D101460TIC": (69, 77),
         "D101264FTS": (1.11, 1.17), "D101264FTSCL": (3300, 4900), "D101463PIC_PV": (145, 280)}
LAGS, WIN, LAG_MAX = (1, 2, 3, 4, 168, 699), (8, 24), 699
SEED = 42
GRID = {"n_estimators": [250, 350, 450], "max_depth": [3, 4, 5], "learning_rate": [0.03, 0.08, 0.2],
        "subsample": [0.7, 0.9], "colsample_bytree": [0.7, 0.9], "gamma": [0.1, 0.5],
        "reg_lambda": [1, 6, 9], "reg_alpha": [0.3, 2]}
HP = list(GRID)
N_FOLD, VAL_SIZE, HORIZON = 7, 24, 24
SHAP_LOKAL = pd.Timestamp("2026-03-02 07:00:00")
PRODUK_FORECAST = {"2026-03-04": "CKR"}

def simpan(fig, nama, dpi=200):
    fig.savefig(f"{OUT}/{nama}.png", dpi=dpi, bbox_inches="tight")
    plt.show()
    plt.close(fig)

def tabel(df, nama, desimal=3, index=True):
    df = df.copy()
    num = df.select_dtypes("number").columns
    df[num] = df[num].round(desimal)
    df.to_csv(f"{OUT}/{nama}.csv", index=index)
    print(df.to_string(index=index))

def rmse(a, p):
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(p)) ** 2)))

def rsr(a, p):
    a = np.asarray(a)
    return float(np.sqrt(np.sum((a - p) ** 2)) / np.sqrt(np.sum((a - a.mean()) ** 2)))

def kategori_rsr(r):
    return "Sangat baik" if r <= 0.5 else "Baik" if r <= 0.6 else "Memuaskan" if r <= 0.7 else "Tidak memuaskan"

# Baca Data
raw = pd.read_csv(DATA_PATH, parse_dates=["TANGGAL"])
raw0 = raw.copy()
print("Dimensi data:", raw.shape)
print("Total nilai hilang:", int(raw.isna().sum().sum()))
print("Periode:", raw.TANGGAL.min(), "sampai", raw.TANGGAL.max())
dist = raw.PRODUK.value_counts()
tabel(pd.DataFrame({"Jumlah": dist, "Persentase (%)": dist / len(raw) * 100}), "distribusi_produk", 2)

# Eksplorasi Konsumsi Gas dan Distribusi Variabel
g = raw0[raw0.TANGGAL >= "2026-01-01"]
fig, ax = plt.subplots(figsize=(15, 6))
ax.plot(g.TANGGAL, g.GAS_MMBTU, color="blue", linewidth=1.5)
ax.set_xlabel("Tanggal", fontsize=12)
ax.set_ylabel("Total CNG & PGN (MMBtu)", fontsize=12)
ax.grid(True, linestyle="--", alpha=0.7)
fig.tight_layout()
simpan(fig, "konsumsi_gas_per_jam")

fig, ax = plt.subplots(1, 2, figsize=(16, 5.5))
sns.histplot(raw0.D101460TIC, bins=20, kde=True, color="skyblue", ax=ax[0])
sns.histplot(raw0.GAS_MMBTU, bins=25, kde=True, color="salmon", ax=ax[1])
ax[0].set_xlabel("Temperature Preheater (°C)", fontsize=18)
ax[1].set_xlabel("Total Konsumsi Gas (MMBtu)", fontsize=18)
for a in ax:
    a.set_ylabel("Frekuensi", fontsize=18)
    a.tick_params(labelsize=16)
    a.grid(True, linestyle="--", alpha=0.6)
fig.tight_layout()
simpan(fig, "distribusi_preheater_dan_gas")

for p, q in [("X1", "X2"), ("X3", "X4"), ("X5", "X6")]:
    fig, ax = plt.subplots(1, 2, figsize=(16, 5.5))
    for a, x in zip(ax, (p, q)):
        sns.histplot(raw0[KOL[x]], kde=True, color="skyblue", ax=a)
        a.set_xlabel(f"{LABEL[x]} ({SATUAN[x]})", fontsize=18)
        a.set_ylabel("Frekuensi", fontsize=18)
        a.tick_params(labelsize=16)
        a.grid(True, linestyle="--", alpha=0.6)
    fig.tight_layout()
    simpan(fig, f"distribusi_{p}_{q}")

# Uji Ramsey RESET
hasil = []
for c in XC:
    r = linear_reset(sm.OLS(raw0[Y], sm.add_constant(raw0[c])).fit(), power=3, test_type="fitted", use_f=True)
    p = float(r.pvalue)
    hasil.append({"Variabel": NAMA[c], "F-statistic": round(float(r.statistic), 4),
                  "p-value": f"{p:.4e}" if p > 1e-300 else "< 1e-300",
                  "Keputusan": "Tolak H0" if p < 0.05 else "Gagal tolak H0"})
tabel(pd.DataFrame(hasil), "uji_reset", index=False)

# Pemodelan ARIMAX
arimax = pm.auto_arima(raw0[Y], X=raw0[XC], seasonal=False, stepwise=True, suppress_warnings=True)
print(arimax.summary())
with open(f"{OUT}/arimax_summary.txt", "w", encoding="utf-8") as f:
    f.write(str(arimax.summary()))

# Capping Outlier
on = raw.PRODUK != "OFF"
n_on = int(on.sum())
baris = []
for c, (lo, hi) in LIMIT.items():
    b, a = int((raw.loc[on, c] < lo).sum()), int((raw.loc[on, c] > hi).sum())
    baris.append([NAMA[c], b, a, b + a, (b + a) / n_on * 100])
tabel(pd.DataFrame(baris, columns=["Variabel", "< Batas Bawah", "> Batas Atas", "Total", "Persentase (%)"]),
      "jumlah_capping", 2, index=False)
print("Observasi on-production:", n_on, "| off-production:", len(raw) - n_on)
for c, (lo, hi) in LIMIT.items():
    raw.loc[on, c] = raw.loc[on, c].clip(lo, hi)

# Statistik Deskriptif
desc = raw[ORDER].describe().T[["mean", "std", "min", "max"]]
desc.index = desc.index.map(NAMA)
desc.columns = ["Mean", "Std Dev", "Min", "Max"]
tabel(desc.reindex(URUT), "statistik_deskriptif", 2)
print("Jumlah observasi:", len(raw))

# Plot Deret Waktu
for x in URUT:
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(raw.TANGGAL, raw[KOL[x]], color="tab:blue", linewidth=1)
    ax.set_xlabel("Bulan", fontsize=12)
    ax.set_ylabel(MATH[x], fontsize=12)
    ax.grid(True, linestyle="--", alpha=0.6)
    fig.tight_layout()
    simpan(fig, f"deret_waktu_{x}")

# ACF dan PACF
NLAGS = 336
for x in ["Y"] + URUT[:-1]:
    s = raw[KOL[x]]
    fig, ax = plt.subplots(figsize=(10, 4))
    plot_acf(s, lags=NLAGS, ax=ax, alpha=0.05, title=f"ACF {LABEL[x]}", markersize=0)
    ax.set_xlabel("Lag (jam)")
    if x == "Y":
        ax.axvline(x=168, color="red", linestyle="--", linewidth=1.5)
        ax.text(173, 0.75, "lag = 168", color="black", fontweight="bold")
    fig.tight_layout()
    simpan(fig, f"acf_{x}", 300)
    fig, ax = plt.subplots(figsize=(10, 4))
    plot_pacf(s, lags=NLAGS, ax=ax, alpha=0.05, method="ywm", title=f"PACF {LABEL[x]}", markersize=0)
    ax.set_xlabel("Lag (jam)")
    fig.tight_layout()
    simpan(fig, f"pacf_{x}", 300)

# Periodogram, Uji F, dan Uji Fisher
mp.dps = 50
y = raw[Y].to_numpy(float)
n = len(y)
Xf = np.fft.rfft(y)[1:n // 2 + 1]
I = 2 * np.abs(Xf) ** 2 / n
if n % 2 == 0:
    I[-1] = np.abs(Xf[-1]) ** 2 / n
k = np.arange(1, n // 2 + 1)
f_tabel = stats.f.ppf(0.95, 2, n - 3)
peringkat = np.argsort(I)[::-1]
baris = []
for r in range(2):
    i = peringkat[r]
    F = (n - 3) * I[i] / (2 * (I.sum() - I[i]))
    sub = I[peringkat[r:]]
    m, gs = len(sub), I[i] / sub.sum()
    p = sum((-1) ** (j - 1) * binomial(m, j) * (1 - j * mpf(gs)) ** (m - 1) for j in range(1, int(1 / gs) + 1))
    g_alpha = 1 - (0.05 / m) ** (1 / (m - 1))
    baris.append({"urutan": r + 1, "k": int(k[i]), "periode_jam": n / k[i], "I": I[i], "F_hitung": F,
                  "F_tabel": f_tabel, "T_g": gs, "g_alpha": g_alpha, "p_fisher": float(p),
                  "signifikan_F": bool(F > f_tabel), "signifikan_fisher": bool(gs > g_alpha)})
tabel(pd.DataFrame(baris), "uji_f_dan_fisher", 4, index=False)
fig, ax = plt.subplots(figsize=(8, 5))
ax.stem(k[:100], I[:100], basefmt="r-")
for b in baris:
    ax.annotate(f"k = {b['k']}\nP ≈ {round(b['periode_jam'])} jam", (b["k"], I[b["k"] - 1]),
                textcoords="offset points", xytext=(12, -4), fontsize=14)
ax.set_xlabel("Frekuensi Fourier (k)")
ax.set_ylabel("Ordinat Periodogram I(ωₖ)")
ax.grid(True)
simpan(fig, "periodogram")

# Pembentukan Fitur
PRODUK = sorted(raw.PRODUK.unique())
h, dw = raw.TANGGAL.dt.hour, raw.TANGGAL.dt.dayofweek
sh = np.where((h >= 7) & (h < 15), 1, np.where((h >= 15) & (h < 23), 2, 3))
BASE = pd.DataFrame({"hour_of_day": h, "day_of_week": dw, "hour_sin": np.sin(2 * np.pi * h / 24),
                     "hour_cos": np.cos(2 * np.pi * h / 24), "dow_sin": np.sin(2 * np.pi * dw / 7),
                     "dow_cos": np.cos(2 * np.pi * dw / 7), "shift_1": (sh == 1) * 1.0,
                     "shift_2": (sh == 2) * 1.0, "shift_3": (sh == 3) * 1.0})
for p in PRODUK:
    BASE["PRODUK_" + p] = (raw.PRODUK == p) * 1.0

def fitur_lag(c):
    s, x, o = raw[c], NAMA[c], {}
    for l in LAGS:
        o[f"{x}_lag_{l}"] = s.shift(l)
    for w in WIN:
        o[f"{x}_mean_{w}"] = s.shift(1).rolling(w).mean()
        o[f"{x}_std_{w}"] = s.shift(1).rolling(w).std()
    return pd.DataFrame(o)

F1 = {c: pd.concat([BASE, fitur_lag(c)], axis=1).iloc[LAG_MAX:] for c in XC}
CUR = raw[XC].rename(columns={c: "current_" + NAMA[c] for c in XC})
F2 = pd.concat([BASE, CUR] + [fitur_lag(c) for c in ORDER], axis=1).iloc[LAG_MAX:]

JENIS = ["Date-time", "Cyclical encoding", "Shift", "Jenis produk", "Parameter mesin jam diprediksi",
         "Lag", "Rolling window"]

def jenis_fitur(c):
    if c in ("hour_of_day", "day_of_week"):
        return "Date-time"
    if c.startswith(("hour_sin", "hour_cos", "dow_sin", "dow_cos")):
        return "Cyclical encoding"
    if c.startswith("shift_"):
        return "Shift"
    if c.startswith("PRODUK_"):
        return "Jenis produk"
    if c.startswith("current_"):
        return "Parameter mesin jam diprediksi"
    return "Lag" if "_lag_" in c else "Rolling window"

def hitung_jenis(cols):
    return pd.Series([jenis_fitur(c) for c in cols]).value_counts()

ringkas = pd.DataFrame({"Stage 1": hitung_jenis(F1[XC[0]].columns), "Stage 2": hitung_jenis(F2.columns)})
ringkas = ringkas.reindex(JENIS).fillna(0).astype(int)
ringkas.loc["Total"] = ringkas.sum()
tabel(ringkas, "jumlah_fitur", 0)

# Pembagian Data
TRAIN_END = int(len(raw) * 0.8)
idx = F2.index
tr, te = idx < TRAIN_END, idx >= TRAIN_END
tg = raw.TANGGAL.loc[idx[tr]].reset_index(drop=True)
print("Train:", TRAIN_END, "| Test:", len(raw) - TRAIN_END)
print("Periode train:", raw.TANGGAL.iloc[0], "sampai", raw.TANGGAL.iloc[TRAIN_END - 1])
print("Periode test:", raw.TANGGAL.iloc[TRAIN_END], "sampai", raw.TANGGAL.iloc[-1])
print("Train setelah pembentukan lag:", int(tr.sum()), "mulai", tg.iloc[0])
d = raw.iloc[LAG_MAX:]
for x in URUT:
    fig, ax = plt.subplots(figsize=(10, 3.5))
    ax.plot(d.TANGGAL[d.index < TRAIN_END], d[KOL[x]][d.index < TRAIN_END], color="tab:blue", lw=0.8, label="Train")
    ax.plot(d.TANGGAL[d.index >= TRAIN_END], d[KOL[x]][d.index >= TRAIN_END], color="tab:red", lw=0.8, label="Test")
    ax.set_xlabel("Bulan")
    ax.set_ylabel(f"{LABEL[x]} ({SATUAN[x]})", fontstyle="italic")
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax.grid(alpha=0.3, ls="--")
    ax.legend(loc="lower left")
    fig.tight_layout()
    simpan(fig, f"pembagian_data_{x}", 300)

# Pembagian Fold TimeSeriesSplit
n_train = int(tr.sum())
tscv = TimeSeriesSplit(n_splits=N_FOLD, test_size=VAL_SIZE)
fold = []
fig, ax = plt.subplots(figsize=(10, 3.8))
for i, (a, b) in enumerate(tscv.split(np.arange(n_train)), 1):
    fold.append({"Fold": i, "Jumlah Train": len(a), "Train Awal": tg[a[0]], "Train Akhir": tg[a[-1]],
                 "Validasi Awal": tg[b[0]], "Validasi Akhir": tg[b[-1]]})
    ax.barh(i, len(a), color="tab:blue", height=0.6, label="Train" if i == 1 else None)
    ax.barh(i, len(b), left=b[0], color="tab:red", height=0.6, label="Validasi" if i == 1 else None)
    ax.text(len(a) - 3, i, f"{len(a)}", ha="right", va="center", color="white", fontsize=8)
tabel(pd.DataFrame(fold), "pembagian_fold", index=False)
ax.set_xlim(n_train - 198, n_train + 2)
ax.set_xlabel("Indeks observasi (jam)")
ax.set_ylabel("Fold")
ax.set_yticks(range(1, N_FOLD + 1))
ax.invert_yaxis()
ax.grid(alpha=0.3, ls="--")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, frameon=False)
fig.tight_layout()
simpan(fig, "pembagian_fold", 300)

# Ruang Hyperparameter
def model(p):
    return XGBRegressor(**p, objective="reg:squarederror", tree_method="hist", n_jobs=-1, random_state=SEED, verbosity=0)

DATA = {x: ((F2 if x == "Y" else F1[KOL[x]]), raw[KOL[x]].loc[idx]) for x in URUT}
KANDIDAT = [dict(zip(GRID, v)) for v in itertools.product(*GRID.values())]
tabel(pd.DataFrame({"Hyperparameter": HP, "Nilai yang Diuji": ["; ".join(map(str, v)) for v in GRID.values()]}),
      "ruang_hyperparameter", index=False)
print("Jumlah kandidat per model:", len(KANDIDAT))
print("Jumlah proses training per model:", len(KANDIDAT) * N_FOLD)

# Grid Search
def cv_rmse(X, yy, p):
    ob, pr = [], []
    for a, b in TimeSeriesSplit(n_splits=N_FOLD, test_size=VAL_SIZE).split(X):
        ob.append(yy.iloc[b].to_numpy())
        pr.append(model(p).fit(X.iloc[a], yy.iloc[a]).predict(X.iloc[b]))
    return rmse(np.concatenate(ob), np.concatenate(pr))

BEST, TOP = {}, []
for x in URUT:
    f = f"{OUT}/grid_{x}.csv"
    if os.path.exists(f):
        res = pd.read_csv(f)
    else:
        print("Grid search", x)
        Xt, yt = DATA[x][0][tr], DATA[x][1][tr]
        res = pd.DataFrame([{**p, "rmse_validasi": cv_rmse(Xt, yt, p)} for p in KANDIDAT])
        res.to_csv(f, index=False)
    res = res.sort_values("rmse_validasi").reset_index(drop=True)
    BEST[x] = {**{k_: res.loc[0, k_] for k_ in HP}, "rmse_validasi": res.loc[0, "rmse_validasi"]}
    top3 = res.head(3).copy()
    TOP.append(top3.assign(Model=x, Peringkat=range(1, len(top3) + 1)))
for x in BEST:
    for k_ in HP:
        BEST[x][k_] = int(BEST[x][k_]) if k_ in ("n_estimators", "max_depth") else float(BEST[x][k_])
PARAM = {x: {k_: BEST[x][k_] for k_ in HP} for x in URUT}

# Hyperparameter Optimal
tabel(pd.DataFrame(BEST).loc[HP + ["rmse_validasi"], URUT], "hyperparameter_optimal")
tabel(pd.concat(TOP)[["Model", "Peringkat"] + HP + ["rmse_validasi"]], "hyperparameter_tiga_terbaik", index=False)

# Evaluasi Model Stage 1
MODELS, PRED, EVAL = {}, {}, []

def evaluasi(x, ytr, ptr, yte, pte):
    return {"Variabel": x, "RMSE Train": rmse(ytr, ptr), "RMSE Test": rmse(yte, pte),
            "RSR Train": rsr(ytr, ptr), "RSR Test": rsr(yte, pte),
            "Kategori Train": kategori_rsr(rsr(ytr, ptr)), "Kategori Test": kategori_rsr(rsr(yte, pte))}

for x in URUT[:-1]:
    X, yy = DATA[x]
    m = model(PARAM[x]).fit(X[tr], yy[tr])
    MODELS[x] = m
    ptr, pte = m.predict(X[tr]), m.predict(X[te])
    PRED[x] = (ptr, pte)
    EVAL.append(evaluasi(x, yy[tr], ptr, yy[te], pte))
tabel(pd.DataFrame(EVAL), "evaluasi_stage1", index=False)
karakter = []
for x in URUT:
    a = raw[KOL[x]].loc[idx]
    karakter.append({"Variabel": x, "SD Train": a[tr].std(ddof=0), "SD Test": a[te].std(ddof=0),
                     "Proporsi Nol Train (%)": (a[tr] == 0).mean() * 100,
                     "Proporsi Nol Test (%)": (a[te] == 0).mean() * 100})
tabel(pd.DataFrame(karakter), "karakteristik_train_test", 2, index=False)

# Evaluasi Model Stage 2
F2te = F2[te].copy()
for x in URUT[:-1]:
    F2te["current_" + x] = PRED[x][1]
ay = raw[Y].loc[idx]
m = model(PARAM["Y"]).fit(F2[tr], ay[tr])
MODELS["Y"] = m
ptr, pte = m.predict(F2[tr]), m.predict(F2te)
PRED["Y"] = (ptr, pte)
e2 = evaluasi("Y", ay[tr], ptr, ay[te], pte)
tabel(pd.DataFrame([e2]), "evaluasi_stage2", index=False)
print("Selisih RSR test dan train:", round(e2["RSR Test"] - e2["RSR Train"], 3))
galat = pd.DataFrame({"Tanggal": raw.TANGGAL.loc[idx][te], "Aktual": ay[te], "Prediksi": pte})
galat["Selisih"] = galat.Aktual - galat.Prediksi
tabel(galat.reindex(galat.Selisih.abs().sort_values(ascending=False).index).head(5), "galat_terbesar_test", index=False)

# Plot Aktual dan Prediksi
for x in URUT:
    for bag, mask, pr, nama in [("Train Data", tr, PRED[x][0], "train"), ("Test Data", te, PRED[x][1], "test")]:
        tgl = raw.TANGGAL.loc[idx][mask]
        fig, ax = plt.subplots(figsize=(12, 4))
        ax.plot(tgl, raw[KOL[x]].loc[idx][mask], color="#1f5a99", lw=1, label="Aktual")
        ax.plot(tgl, pr, color="#c24b43", lw=1, label="Prediksi")
        ax.set_title(bag, fontsize=14)
        ax.set_xlabel("Bulan")
        ax.set_ylabel(f"{x} ({SATUAN[x]})", fontstyle="italic")
        ax.legend(loc="lower left")
        fig.tight_layout()
        simpan(fig, f"aktual_vs_prediksi_{x}_{nama}")

# Interpretasi SHAP Global
ex = shap.TreeExplainer(MODELS["Y"])
SV = pd.DataFrame(ex.shap_values(F2te), columns=F2te.columns, index=F2te.index)
shap.summary_plot(SV.values, F2te, max_display=10, show=False)
plt.xlabel("Nilai SHAP (MMBtu)")
plt.tight_layout()
simpan(plt.gcf(), "shap_beeswarm")

def kelompok(c):
    for x in URUT[:-1]:
        if c == f"current_{x}" or c.startswith(x + "_"):
            return x
    if c.startswith("Y_"):
        return "Lag dan rolling window Y"
    return "Jenis produk (X7)" if c.startswith("PRODUK_") else "Fitur waktu"

def nama_fitur(c):
    if c.startswith("current_"):
        x = c.split("_", 1)[1]
        return f"{LABEL[x]} ({x}) pada jam yang diprediksi"
    if "_lag_" in c:
        x, l = c.split("_lag_")
        return f"Lag-{l} {LABEL[x]} ({x})"
    if "_mean_" in c or "_std_" in c:
        x = c.split("_")[0]
        jenis = "Rata-rata" if "_mean_" in c else "Simpangan baku"
        return f"{jenis} {c.split('_')[-1]} jam {LABEL[x]} ({x})"
    return c

grp = pd.Series({c: kelompok(c) for c in SV.columns})
G = SV.T.groupby(grp).sum().T.abs().mean()
t_grup = pd.DataFrame({"Rata-rata |SHAP| (MMBtu)": G, "Jumlah Fitur": grp.value_counts()})
t_grup = t_grup.loc[URUT[:-1] + ["Jenis produk (X7)", "Lag dan rolling window Y", "Fitur waktu"]]
t_grup["Porsi dari X1-X6 (%)"] = t_grup["Rata-rata |SHAP| (MMBtu)"].iloc[:6] / G[URUT[:-1]].sum() * 100
tabel(t_grup, "shap_global_kelompok")
top5 = SV.abs().mean().nlargest(5)
tabel(pd.DataFrame({"Fitur": [nama_fitur(c) for c in top5.index], "Rata-rata |SHAP| (MMBtu)": top5.values}),
      "shap_global_top5", index=False)

# Interpretasi SHAP Lokal
pos = int(np.flatnonzero(raw.TANGGAL.loc[F2te.index].to_numpy() == np.datetime64(SHAP_LOKAL))[0])
sv, fv, base = SV.iloc[pos], F2te.iloc[pos], float(np.ravel(ex.expected_value)[0])
top = sv.abs().nlargest(5).index
lokal = pd.DataFrame({"Fitur": [nama_fitur(c) for c in top], "Nilai Fitur": fv[top].values,
                      "Kontribusi (MMBtu)": sv[top].values})
lokal.loc[len(lokal)] = [f"Fitur lainnya ({len(sv) - 5} fitur)", np.nan, sv.drop(top).sum()]
print("Waktu:", SHAP_LOKAL, "| Base value:", round(base, 3), "| Prediksi:", round(base + sv.sum(), 3))
tabel(lokal, "shap_lokal", index=False)

# Real Forecast 24 Jam
FIN = {x: model(PARAM[x]).fit(DATA[x][0], DATA[x][1]) for x in URUT}
FUT = pd.date_range(raw.TANGGAL.iloc[-1] + pd.Timedelta(hours=1), periods=HORIZON, freq="h")

def fitur_baris(x, tgl, hist, cx=None):
    hr, dy = tgl.hour, tgl.dayofweek
    s = 1 if 7 <= hr < 15 else 2 if 15 <= hr < 23 else 3
    v = [hr, dy, np.sin(2 * np.pi * hr / 24), np.cos(2 * np.pi * hr / 24), np.sin(2 * np.pi * dy / 7),
         np.cos(2 * np.pi * dy / 7), float(s == 1), float(s == 2), float(s == 3)]
    v += [float(PRODUK_FORECAST[tgl.strftime("%Y-%m-%d")] == p) for p in PRODUK]
    if x == "Y":
        v += [cx[c] for c in URUT[:-1]]
    for c in (ORDER if x == "Y" else [KOL[x]]):
        h_ = hist[c]
        v += [h_[-l] for l in LAGS]
        for w in WIN:
            seg = np.asarray(h_[-w:], float)
            v += [seg.mean(), seg.std(ddof=1)]
    return v

FX = {}
for x in URUT[:-1]:
    hist, out = {KOL[x]: raw[KOL[x]].tolist()}, []
    for t in FUT:
        p = float(FIN[x].predict(pd.DataFrame([fitur_baris(x, t, hist)], columns=F1[KOL[x]].columns))[0])
        out.append(p)
        hist[KOL[x]].append(p)
    FX[x] = out
hist, fy = {c: raw[c].tolist() for c in ORDER}, []
for i, t in enumerate(FUT):
    cx = {x: FX[x][i] for x in URUT[:-1]}
    p = float(FIN["Y"].predict(pd.DataFrame([fitur_baris("Y", t, hist, cx)], columns=F2.columns))[0])
    fy.append(p)
    for x in URUT[:-1]:
        hist[KOL[x]].append(cx[x])
    hist[Y].append(p)
tabel(pd.DataFrame(FX, index=FUT.strftime("%H:%M")), "forecast_eksogen")
fc = pd.DataFrame({"Waktu": FUT.strftime("%H:%M"), "Y": fy})
tabel(fc, "forecast_target", 2, index=False)

# Ringkasan Real Forecast
fc["Shift"] = np.where((FUT.hour >= 7) & (FUT.hour < 15), "Shift 1",
                       np.where((FUT.hour >= 15) & (FUT.hour < 23), "Shift 2", "Shift 3"))
print("Rata-rata per jam:", round(np.mean(fy), 2), "| Total 24 jam:", round(np.sum(fy), 2))
print("Minimum:", round(np.min(fy), 2), fc.Waktu[int(np.argmin(fy))], "| Maksimum:", round(np.max(fy), 2), fc.Waktu[int(np.argmax(fy))])
tabel(fc.groupby("Shift").Y.agg(["min", "max", "mean"]), "forecast_target_per_shift", 2)
rentang = {NAMA[c]: bool(((np.array(FX[NAMA[c]]) >= lo) & (np.array(FX[NAMA[c]]) <= hi)).all())
           for c, (lo, hi) in LIMIT.items()}
print("Forecast eksogen dalam rentang operasional:", rentang)
a7 = raw.iloc[-7 * 24:]
fig, ax = plt.subplots(figsize=(12, 4))
ax.plot(a7.TANGGAL, a7[Y], color="#1f5a99", lw=1, label="Aktual")
ax.plot([raw.TANGGAL.iloc[-1], *FUT], [raw[Y].iloc[-1], *fy], color="#c24b43", lw=1.2, ls="--", label="Forecast 24 jam")
ax.set(xlabel="Tanggal", ylabel="Total Konsumsi Gas (MMBtu)")
ax.legend(loc="lower left")
fig.tight_layout()
simpan(fig, "real_forecast_Y")
