"""Sonuç analizi: metrikler, tablolar, istatistiksel testler ve şekiller.

Kullanım:  python analyze.py --out results
Çıktılar:  results/tables/*.csv|*.md   results/figures/*.png|*.pdf   results/SUMMARY.md
"""
import argparse
import glob
import itertools
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

ORDER = ["SNaive", "ETS", "SARIMA", "LightGBM", "DLinear", "LSTM", "GRU"]
FAMILY = {"SNaive": "Taban", "ETS": "İstatistiksel", "SARIMA": "İstatistiksel",
          "LightGBM": "ML", "DLinear": "DL", "LSTM": "DL", "GRU": "DL"}
SET_TR = {"H1": "1 saat ileri (H1)", "D24": "Gün öncesi 24 saat (D24)"}
NEMENYI_Q05 = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949, 8: 3.031,
               9: 3.102, 10: 3.164}
plt.rcParams.update({"figure.dpi": 120, "savefig.dpi": 300, "font.size": 9,
                     "axes.grid": True, "grid.alpha": 0.3})


# ------------------------------------------------------------------------------------------
def load(out):
    data = {}
    for p in glob.glob(os.path.join(out, "data", "*_series.csv.gz")):
        ds = os.path.basename(p).split("_")[0]
        y = pd.read_csv(p, index_col=0, parse_dates=True)
        m = pd.read_csv(p.replace("_series", "_mask"), index_col=0, parse_dates=True).astype(bool)
        f = pd.read_csv(os.path.join(out, "data", f"{ds}_folds.csv"), parse_dates=True)
        for c in f.columns[1:]:
            f[c] = pd.to_datetime(f[c])
        data[ds] = (y, m, f)
    preds = []
    metas = []
    for p in sorted(glob.glob(os.path.join(out, "preds", "*.csv.gz"))):
        preds.append(pd.read_csv(p, parse_dates=["target_time"]))
        j = p.replace(".csv.gz", ".json")
        if os.path.exists(j):
            metas.append(json.load(open(j)))
    P = pd.concat(preds, ignore_index=True)
    # gerçek değerler ve maske
    parts = []
    for ds, g in P.groupby("dataset"):
        y, m, _ = data[ds]
        yl = y.stack().rename("y"); ml = m.stack().rename("mask")
        key = pd.MultiIndex.from_arrays([g.target_time, g.series])
        g = g.copy()
        g["y"] = yl.reindex(key).values
        g["mask"] = ml.reindex(key).fillna(False).values.astype(bool)
        parts.append(g)
    P = pd.concat(parts, ignore_index=True)
    return data, P, metas


def mase_scales(data):
    """MASE ölçeği: her (seri, dilim) için eğitim penceresinde mevsimsel naive (m=168) MAE."""
    rows = []
    for ds, (y, m, f) in data.items():
        for _, fd in f.iterrows():
            w = y.loc[fd.train_start:fd.train_end]
            mm = m.loc[w.index] & m.shift(168).reindex(w.index).fillna(False).astype(bool)
            d = (w - w.shift(168)).abs().where(mm)
            for s in y.columns:
                rows.append((ds, s, fd.fold, float(d[s].mean())))
    return pd.DataFrame(rows, columns=["dataset", "series", "fold", "scale"])


def metrics(P, scales):
    P = P[P["mask"] & P.yhat.notna()].copy()
    P["e"] = P.y - P.yhat
    P["ae"] = P.e.abs()
    P["se"] = P.e ** 2
    den = P.y.abs() + P.yhat.abs()
    P["sape"] = np.where(den > 0, 2 * P.ae / den.replace(0, np.nan), np.nan)
    keys = ["dataset", "series", "fold", "setting", "model", "seed"]
    M = P.groupby(keys).agg(MAE=("ae", "mean"), MSE=("se", "mean"), sMAPE=("sape", "mean"),
                            n=("ae", "size")).reset_index()
    M["RMSE"] = np.sqrt(M.MSE)
    M["sMAPE"] *= 100
    M = M.merge(scales, on=["dataset", "series", "fold"])
    M["MASE"] = M.MAE / M.scale
    return P, M


def seed_avg(M):
    """Derin modeller: tohumlar üzerinden ortalama (blok = seri × dilim)."""
    keys = ["dataset", "series", "fold", "setting", "model"]
    A = M.groupby(keys)[["MAE", "RMSE", "sMAPE", "MASE"]].mean().reset_index()
    S = M.groupby(keys)[["MASE"]].std().rename(columns={"MASE": "MASE_seed_std"}).reset_index()
    return A.merge(S, on=keys)


def models_in(df, ablation=False):
    ms = [m for m in ORDER if m in set(df.model)]
    if ablation:
        ms += sorted(m for m in set(df.model) if m.startswith("LightGBM-"))
    return ms


def fmt(m, s, d=3):
    return f"{m:.{d}f} ± {s:.{d}f}"


def to_md(df, path, index=False):
    with open(path, "w") as f:
        f.write(df.to_markdown(index=index))
    df.to_csv(path.replace(".md", ".csv"), index=index)


# ------------------------------------------------------------------------------------------
# İstatistiksel testler
# ------------------------------------------------------------------------------------------
def dm_test(d, h=1):
    """Diebold–Mariano, Harvey–Leybourne–Newbold küçük örnek düzeltmesiyle. d = L1 - L2."""
    d = np.asarray(d, float)
    d = d[~np.isnan(d)]
    T = len(d)
    if T < 10 or np.allclose(d, d[0]):
        return np.nan, np.nan
    dbar = d.mean()
    gam = [np.mean((d[k:] - dbar) * (d[:T - k] - dbar)) for k in range(h)]
    var = (gam[0] + 2 * sum(gam[1:])) / T
    if var <= 0:
        return np.nan, np.nan
    dm = dbar / np.sqrt(var)
    hln = np.sqrt((T + 1 - 2 * h + h * (h - 1) / T) / T)
    stat = dm * hln
    p = 2 * stats.t.sf(abs(stat), df=T - 1)
    return stat, p


def cliffs_delta(a, b):
    a, b = np.asarray(a), np.asarray(b)
    gt = (a[:, None] > b[None, :]).sum()
    lt = (a[:, None] < b[None, :]).sum()
    return (gt - lt) / (len(a) * len(b))


def cliff_label(d):
    d = abs(d)
    return "ihmal" if d < 0.147 else "küçük" if d < 0.33 else "orta" if d < 0.474 else "büyük"


def bootstrap_ci(x, n=5000, seed=0):
    rng = np.random.default_rng(seed)
    x = np.asarray(x)
    bs = rng.choice(x, size=(n, len(x)), replace=True).mean(1)
    return np.percentile(bs, [2.5, 97.5])


# ------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    T = os.path.join(a.out, "tables"); F = os.path.join(a.out, "figures")
    os.makedirs(T, exist_ok=True); os.makedirs(F, exist_ok=True)
    data, P, metas = load(a.out)
    scales = mase_scales(data)
    P, M = metrics(P, scales)
    M.to_csv(os.path.join(T, "metrics_all_runs.csv"), index=False)
    A = seed_avg(M)
    A.to_csv(os.path.join(T, "metrics_blocks.csv"), index=False)
    summary = ["# Sonuç özeti (otomatik)\n"]

    # ---------------- Tablo 1: veri seti özeti ----------------
    rows = []
    for ds, (y, m, f) in data.items():
        for s in y.columns:
            v = y[s]
            rows.append({"Veri seti": ds, "Seri": s, "Saat": len(v),
                         "Başlangıç": str(v.index[0].date()), "Bitiş": str(v.index[-1].date()),
                         "Ortalama (kWh)": v.mean(), "Std": v.std(), "CV": v.std() / v.mean(),
                         "Min": v.min(), "Maks": v.max(),
                         "Eksik (%)": 100 * (1 - m[s].mean()),
                         "ACF(24)": v.autocorr(24), "ACF(168)": v.autocorr(168)})
    t1 = pd.DataFrame(rows).round(3)
    to_md(t1, os.path.join(T, "T1_dataset_summary.md"))

    # ---------------- Tablo 2: ana sonuçlar ----------------
    main_models = models_in(A)
    rows = []
    for (ds, st), g in A[A.model.isin(main_models)].groupby(["dataset", "setting"]):
        for mdl in main_models:
            h = g[g.model == mdl]
            if h.empty:
                continue
            ci = bootstrap_ci(h.MASE)
            rows.append({"Veri seti": ds, "Ayar": st, "Model": mdl, "Aile": FAMILY[mdl],
                         "MASE": fmt(h.MASE.mean(), h.MASE.std()),
                         "MASE %95 GA": f"[{ci[0]:.3f}, {ci[1]:.3f}]",
                         "sMAPE (%)": fmt(h.sMAPE.mean(), h.sMAPE.std(), 2),
                         "MAE (kWh)": fmt(h.MAE.mean(), h.MAE.std(), 2),
                         "RMSE (kWh)": fmt(h.RMSE.mean(), h.RMSE.std(), 2),
                         "Tohum std (MASE)": (f"{h.MASE_seed_std.mean():.4f}"
                                              if h.MASE_seed_std.notna().any() else "—"),
                         "Blok": len(h), "_m": h.MASE.mean()})
    t2 = pd.DataFrame(rows)
    to_md(t2.drop(columns="_m"), os.path.join(T, "T2_main_results.md"))
    for (ds, st), g in t2.groupby(["Veri seti", "Ayar"]):
        b = g.sort_values("_m").iloc[0]
        summary.append(f"- **{ds} / {st}**: en iyi model **{b.Model}** (MASE {b.MASE}); "
                       f"SNaive MASE {g[g.Model == 'SNaive'].MASE.values[0] if 'SNaive' in set(g.Model) else '—'}")

    # AGG ve HH için kWh cinsinden ayrıntı
    agg = A[A.series.isin(["AGG", "HH"]) & A.model.isin(main_models)]
    t2b = agg.groupby(["series", "setting", "model"])[["MAE", "RMSE", "sMAPE", "MASE"]] \
        .agg(["mean", "std"]).round(3)
    t2b.columns = [f"{a}_{b}" for a, b in t2b.columns]
    to_md(t2b.reset_index(), os.path.join(T, "T2b_AGG_HH_detail.md"))

    # dilim (mevsim) bazında MASE
    t2c = A[A.model.isin(main_models)].pivot_table(index=["dataset", "setting", "model"],
                                                   columns="fold", values="MASE", aggfunc="mean")
    t2c.columns = [f"Dilim {c}" for c in t2c.columns]
    to_md(t2c.round(3).reset_index(), os.path.join(T, "T2c_by_fold.md"))

    # ---------------- Friedman + Nemenyi ----------------
    rows, cd_info = [], {}
    for (ds, st), g in A[A.model.isin(main_models)].groupby(["dataset", "setting"]):
        W = g.pivot_table(index=["series", "fold"], columns="model", values="MASE").dropna(axis=1, how="any")
        W = W[[m for m in main_models if m in W.columns]].dropna()
        k, N = W.shape[1], W.shape[0]
        if k < 3 or N < 2:
            continue
        chi, p = stats.friedmanchisquare(*[W[c] for c in W.columns])
        ranks = W.rank(axis=1).mean()
        cd = NEMENYI_Q05.get(k, np.nan) * np.sqrt(k * (k + 1) / (6 * N))
        cd_info[(ds, st)] = (ranks.sort_values(), cd, N)
        rows.append({"Veri seti": ds, "Ayar": st, "N (blok)": N, "k (model)": k,
                     "Friedman χ²": round(chi, 2), "p": f"{p:.2e}", "Nemenyi CD (α=0.05)": round(cd, 3),
                     **{f"Sıra {m}": round(ranks[m], 2) for m in W.columns}})
        summary.append(f"- Friedman {ds}/{st}: χ²={chi:.2f}, p={p:.2e}, CD={cd:.3f}, "
                       f"ortalama sıralar: " + ", ".join(f"{m} {r:.2f}" for m, r in ranks.sort_values().items()))
    t3 = pd.DataFrame(rows)
    to_md(t3, os.path.join(T, "T3_friedman_nemenyi.md"))

    # CD diyagramları
    for (ds, st), (ranks, cd, N) in cd_info.items():
        k = len(ranks)
        fig, ax = plt.subplots(figsize=(6.5, 0.45 * k + 1.0))
        ax.set_xlim(0.5, k + 0.5); ax.set_ylim(0, k + 1.5)
        ax.invert_xaxis(); ax.set_yticks([]); ax.grid(False)
        for i, (m, r) in enumerate(ranks.items()):
            yy = k - i
            ax.plot([r, r], [yy, k + 0.6], color="0.6", lw=0.6)
            ax.plot(r, yy, "o", color="C0")
            ax.text(r, yy - 0.35, f"{m} ({r:.2f})", ha="center", fontsize=8)
        best = ranks.iloc[0]
        ax.plot([best, best + cd], [k + 0.8, k + 0.8], color="C3", lw=3)
        ax.text(best + cd / 2, k + 0.95, f"CD = {cd:.2f}", ha="center", color="C3", fontsize=8)
        ax.set_xlabel("Ortalama sıra (düşük = daha iyi)")
        ax.set_title(f"Nemenyi kritik fark diyagramı — {ds}, {SET_TR[st]} (N={N})")
        fig.tight_layout()
        for ext in ["png", "pdf"]:
            fig.savefig(os.path.join(F, f"F_cd_{ds}_{st}.{ext}"))
        plt.close(fig)

    # ---------------- Diebold–Mariano ----------------
    Pm = P[P.model.isin(main_models)].copy()
    # derin modellerde kayıp, tohumlar üzerinden ortalama kayıptır
    L = Pm.groupby(["dataset", "series", "setting", "model", "fold", "target_time"]) \
        .agg(se=("se", "mean"), ae=("ae", "mean")).reset_index()
    L["day"] = L.target_time.dt.normalize()
    dm_rows = []
    for (ds, s, st), g in L.groupby(["dataset", "series", "setting"]):
        if st == "D24":   # gün öncesi: her köken (gün) için ortalama kayıp → bağımsıza yakın seri
            g = g.groupby(["model", "day"]).se.mean().reset_index().rename(columns={"day": "t"})
        else:
            g = g.rename(columns={"target_time": "t"})[["model", "t", "se"]]
        W = g.pivot_table(index="t", columns="model", values="se")
        for m1, m2 in itertools.combinations([m for m in main_models if m in W.columns], 2):
            d = (W[m1] - W[m2]).dropna()
            stat, p = dm_test(d.values, h=1)
            dm_rows.append({"dataset": ds, "series": s, "setting": st, "m1": m1, "m2": m2,
                            "mean_d": d.mean(), "DM": stat, "p": p, "T": len(d)})
    DM = pd.DataFrame(dm_rows)
    # Holm düzeltmesi (her veri seti × ayar × seri içinde)
    DM["p_holm"] = np.nan
    for _, idx in DM.groupby(["dataset", "series", "setting"]).groups.items():
        ps = DM.loc[idx, "p"].values
        order = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0
        for r, i in enumerate(order):
            run = max(run, min(1, (m - r) * ps[i])); adj[i] = run
        DM.loc[idx, "p_holm"] = adj
    DM.to_csv(os.path.join(T, "T4_dm_all_pairs.csv"), index=False)
    # kazanma matrisi: satır modeli sütun modelinden anlamlı biçimde daha iyi olduğu seri sayısı
    for (ds, st), g in DM.groupby(["dataset", "setting"]):
        ms = [m for m in main_models if m in set(g.m1) | set(g.m2)]
        mat = pd.DataFrame(0, index=ms, columns=ms)
        for _, r in g.iterrows():
            if r.p_holm < 0.05:
                if r.mean_d < 0:
                    mat.loc[r.m1, r.m2] += 1
                else:
                    mat.loc[r.m2, r.m1] += 1
        n_series = g.series.nunique()
        mat.index.name = f"{ds}/{st} (n seri={n_series})"
        to_md(mat, os.path.join(T, f"T4_dm_wins_{ds}_{st}.md"), index=True)

    # ---------------- Etki büyüklüğü ----------------
    rows = []
    for (ds, st), g in A[A.model.isin(main_models)].groupby(["dataset", "setting"]):
        W = g.pivot_table(index=["series", "fold"], columns="model", values="MASE")
        means = W.mean()
        stat_ms = [m for m in ["ETS", "SARIMA"] if m in W]
        ml_ms = [m for m in ["LightGBM", "DLinear", "LSTM", "GRU"] if m in W]
        pairs = []
        if "SNaive" in W:
            best = means.drop("SNaive").idxmin()
            pairs.append((best, "SNaive"))
        if stat_ms and ml_ms:
            pairs.append((means[ml_ms].idxmin(), means[stat_ms].idxmin()))
        for m in ml_ms:
            if m != "LightGBM" and "LightGBM" in W:
                pairs.append((m, "LightGBM"))
        for m1, m2 in pairs:
            d = (W[m1] - W[m2]).dropna()
            ci = bootstrap_ci(d)
            try:
                wp = stats.wilcoxon(W[m1], W[m2]).pvalue
            except ValueError:
                wp = np.nan
            cdl = cliffs_delta(W[m1], W[m2])
            rows.append({"Veri seti": ds, "Ayar": st, "Karşılaştırma": f"{m1} − {m2}",
                         "ΔMASE ort.": round(d.mean(), 4), "%95 GA (bootstrap)": f"[{ci[0]:.4f}, {ci[1]:.4f}]",
                         "Wilcoxon p": f"{wp:.2e}", "Cliff δ": round(cdl, 3), "Etki": cliff_label(cdl),
                         "Göreli fark (%)": round(100 * d.mean() / W[m2].mean(), 2)})
    t5 = pd.DataFrame(rows)
    to_md(t5, os.path.join(T, "T5_effect_sizes.md"))

    # ---------------- Hesaplama maliyeti ----------------
    rows = []
    n_series = {ds: data[ds][0].shape[1] for ds in data}
    for mt in metas:
        if mt["model"] not in main_models:
            continue
        rows.append({"dataset": mt["dataset"], "model": mt["model"], "fold": mt["fold"],
                     "seed": mt["seed"], "fit_s": mt.get("fit_s", np.nan),
                     "pred_s": mt.get("pred_s", np.nan), "n_params": mt.get("n_params", np.nan),
                     "epochs": mt.get("epochs", np.nan)})
    TM = pd.DataFrame(rows)
    if not TM.empty:
        t6 = TM.groupby(["dataset", "model"]).agg(
            fit_s_per_fold=("fit_s", "mean"), pred_s_per_fold=("pred_s", "mean"),
            n_params=("n_params", "max"), epochs=("epochs", "mean")).reset_index()
        t6["fit_s_per_series"] = t6.apply(lambda r: r.fit_s_per_fold / n_series[r.dataset], axis=1)
        t6["Not"] = t6.model.map(lambda m: "global (tüm seriler tek model)" if FAMILY[m] == "DL"
                                 else "yerel (seri başına)")
        t6 = t6.round(3)
        to_md(t6, os.path.join(T, "T6_compute_cost.md"))
        # doğruluk–maliyet şekli
        fig, axs = plt.subplots(1, 2, figsize=(8, 3.2))
        for ax, st in zip(axs, ["H1", "D24"]):
            g = A[(A.dataset == "ELD") & (A.setting == st)].groupby("model").MASE.mean()
            c = t6[t6.dataset == "ELD"].set_index("model").fit_s_per_series
            for m in g.index:
                if m in c.index:
                    ax.scatter(c[m] + 1e-3, g[m], s=40)
                    ax.annotate(m, (c[m] + 1e-3, g[m]), fontsize=7, xytext=(3, 3),
                                textcoords="offset points")
            ax.set_xscale("log"); ax.set_xlabel("Eğitim süresi / seri / dilim (s, log)")
            ax.set_ylabel("Ortalama MASE"); ax.set_title(f"ELD — {SET_TR[st]}")
        fig.tight_layout()
        for ext in ["png", "pdf"]:
            fig.savefig(os.path.join(F, f"F_accuracy_vs_cost.{ext}"))
        plt.close(fig)

    # ---------------- Ablasyon ----------------
    abl = [m for m in set(A.model) if m.startswith("LightGBM-")]
    if abl:
        rows = []
        for (ds, st), g in A.groupby(["dataset", "setting"]):
            W = g.pivot_table(index=["series", "fold"], columns="model", values="MASE")
            if "LightGBM" not in W:
                continue
            for m in ["LightGBM"] + sorted(abl):
                if m not in W:
                    continue
                d = (W[m] - W["LightGBM"]).dropna()
                try:
                    wp = stats.wilcoxon(W[m], W["LightGBM"]).pvalue if m != "LightGBM" else np.nan
                except ValueError:
                    wp = np.nan
                rows.append({"Veri seti": ds, "Ayar": st, "Varyant": m.replace("LightGBM-", "") if m != "LightGBM" else "tam model",
                             "MASE": fmt(W[m].mean(), W[m].std()),
                             "Δ (%)": round(100 * d.mean() / W["LightGBM"].mean(), 2),
                             "Wilcoxon p": f"{wp:.2e}" if not np.isnan(wp) else "—"})
        to_md(pd.DataFrame(rows), os.path.join(T, "T7_ablation.md"))

    # ---------------- Ufka göre hata (D24) ----------------
    D = P[(P.setting == "D24") & P.model.isin(main_models)]
    D = D.merge(scales, on=["dataset", "series", "fold"])
    D["sae"] = D.ae / D.scale
    for ds, g in D.groupby("dataset"):
        c = g.groupby(["model", "horizon"]).sae.mean().unstack(0)
        fig, ax = plt.subplots(figsize=(5.5, 3.2))
        for m in [m for m in main_models if m in c]:
            ax.plot(c.index, c[m], marker=".", label=m, lw=1.2)
        ax.set_xlabel("Ufuk (saat; köken 00:00)"); ax.set_ylabel("Ölçekli MAE (MASE)")
        ax.set_title(f"{ds} — gün öncesi tahminde ufka göre hata"); ax.legend(fontsize=7, ncol=2)
        fig.tight_layout()
        for ext in ["png", "pdf"]:
            fig.savefig(os.path.join(F, f"F_horizon_{ds}.{ext}"))
        plt.close(fig)

    # ---------------- MASE dağılımı (kutu grafiği) ----------------
    for ds in data:
        fig, axs = plt.subplots(1, 2, figsize=(8, 3.2), sharey=True)
        for ax, st in zip(axs, ["H1", "D24"]):
            g = A[(A.dataset == ds) & (A.setting == st)]
            ms = [m for m in main_models if m in set(g.model)]
            ax.boxplot([g[g.model == m].MASE for m in ms], tick_labels=ms, showfliers=True)
            ax.set_title(f"{ds} — {SET_TR[st]}"); ax.tick_params(axis="x", rotation=45)
        axs[0].set_ylabel("MASE (seri × dilim)")
        fig.tight_layout()
        for ext in ["png", "pdf"]:
            fig.savefig(os.path.join(F, f"F_box_{ds}.{ext}"))
        plt.close(fig)

    # ---------------- Örnek tahmin grafiği ----------------
    for ds, (y, m, f) in data.items():
        s = "AGG" if "AGG" in y.columns else y.columns[0]
        fd = f.iloc[0]
        t0, t1_ = fd.test_start, fd.test_start + pd.Timedelta(days=7) - pd.Timedelta(hours=1)
        fig, axs = plt.subplots(2, 1, figsize=(8, 5), sharex=True)
        for ax, st in zip(axs, ["H1", "D24"]):
            ax.plot(y.loc[t0:t1_, s], color="k", lw=1.5, label="Gerçek")
            g = P[(P.dataset == ds) & (P.series == s) & (P.setting == st) & (P.fold == fd.fold)
                  & (P.seed == 0) & P.model.isin(["SNaive", "SARIMA", "LightGBM", "LSTM", "DLinear"])]
            for mdl, h in g.groupby("model"):
                h = h.set_index("target_time").sort_index().loc[t0:t1_]
                ax.plot(h.yhat, lw=0.9, label=mdl, alpha=0.85)
            ax.set_title(f"{ds}/{s} — {SET_TR[st]} — test diliminin ilk haftası")
            ax.set_ylabel("Yük (kWh)")
        axs[0].legend(fontsize=7, ncol=6)
        fig.autofmt_xdate(); fig.tight_layout()
        for ext in ["png", "pdf"]:
            fig.savefig(os.path.join(F, f"F_example_{ds}.{ext}"))
        plt.close(fig)

    # ---------------- Keşifsel veri analizi (EDA) ----------------
    for ds, (y, m, f) in data.items():
        s = "AGG" if "AGG" in y.columns else y.columns[0]
        v = y[s]
        fig, axs = plt.subplots(2, 2, figsize=(9, 5.5))
        v.resample("D").sum().plot(ax=axs[0, 0], lw=0.7)
        for _, fd in f.iterrows():
            axs[0, 0].axvspan(fd.val_start, fd.test_end, color="C3", alpha=0.25)
        axs[0, 0].set_title(f"{ds}/{s}: günlük toplam tüketim (kırmızı: doğrulama+test dilimleri)")
        axs[0, 0].set_ylabel("kWh/gün")
        prof = pd.DataFrame({"v": v.values, "h": v.index.hour,
                             "wk": np.where(v.index.dayofweek >= 5, "Hafta sonu", "Hafta içi")})
        prof.groupby(["h", "wk"]).v.mean().unstack().plot(ax=axs[0, 1], marker=".")
        axs[0, 1].set_title("Ortalama günlük profil"); axs[0, 1].set_xlabel("Saat")
        lags = np.arange(1, 337)
        ac = [v.autocorr(int(k)) for k in lags]
        axs[1, 0].bar(lags, ac, width=1.0)
        axs[1, 0].set_title("Otokorelasyon (1–336 saat)"); axs[1, 0].set_xlabel("Gecikme (saat)")
        mp = v.groupby(v.index.month).mean()
        axs[1, 1].bar(mp.index, mp.values)
        axs[1, 1].set_title("Aylık ortalama saatlik yük"); axs[1, 1].set_xlabel("Ay")
        fig.tight_layout()
        for ext in ["png", "pdf"]:
            fig.savefig(os.path.join(F, f"F_eda_{ds}.{ext}"))
        plt.close(fig)

    # ---------------- Basit modeller ne zaman yeterli? ----------------
    rows = []
    for (ds, st), g in A[A.model.isin(main_models)].groupby(["dataset", "setting"]):
        y = data[ds][0]; f = data[ds][2]
        W = g.pivot_table(index=["series", "fold"], columns="model", values="MASE")
        if "SNaive" not in W:
            continue
        for (s, k), r in W.iterrows():
            fd = f[f.fold == k].iloc[0]
            tr = y.loc[fd.train_end - pd.Timedelta(weeks=8):fd.train_end, s]
            best = r.drop("SNaive").min()
            rows.append({"dataset": ds, "setting": st, "series": s, "fold": k,
                         "acf168": tr.autocorr(168), "acf24": tr.autocorr(24),
                         "cv": tr.std() / tr.mean(), "mean_kwh": tr.mean(),
                         "gain_vs_snaive_%": 100 * (1 - best / r["SNaive"]),
                         "best_model": r.drop("SNaive").idxmin(),
                         "simple_gap_%": 100 * (min(r.get("ETS", np.inf), r.get("SARIMA", np.inf)) / best - 1)})
    G = pd.DataFrame(rows)
    if not G.empty:
        G.to_csv(os.path.join(T, "T8_when_simple_enough.csv"), index=False)
        cor = []
        for (ds, st), g in G.groupby(["dataset", "setting"]):
            if len(g) < 5:
                continue
            for x in ["acf168", "acf24", "cv", "mean_kwh"]:
                rho, p = stats.spearmanr(g[x], g["simple_gap_%"])
                cor.append({"Veri seti": ds, "Ayar": st, "Değişken": x,
                            "Spearman ρ (en iyi istatistiksel modelin farkı ile)": round(rho, 3),
                            "p": f"{p:.3f}"})
        if cor:
            to_md(pd.DataFrame(cor), os.path.join(T, "T8b_simple_enough_correlations.md"))
        fig, axs = plt.subplots(1, 2, figsize=(8, 3.2))
        for ax, st in zip(axs, ["H1", "D24"]):
            g = G[(G.dataset == "ELD") & (G.setting == st)]
            ax.scatter(g.acf168, g["simple_gap_%"], s=15)
            ax.axhline(0, color="k", lw=0.6)
            ax.set_xlabel("Haftalık otokorelasyon ACF(168), eğitim penceresi")
            ax.set_ylabel("En iyi istatistiksel modelin en iyi\nmodele göre fazla hatası (%)")
            ax.set_title(f"ELD — {SET_TR[st]}")
        fig.tight_layout()
        for ext in ["png", "pdf"]:
            fig.savefig(os.path.join(F, f"F_simple_enough.{ext}"))
        plt.close(fig)

    with open(os.path.join(a.out, "SUMMARY.md"), "w") as fh:
        fh.write("\n".join(summary) + "\n")
    print("\n".join(summary))
    print(f"\nTablolar: {T}\nŞekiller: {F}")


if __name__ == "__main__":
    main()
