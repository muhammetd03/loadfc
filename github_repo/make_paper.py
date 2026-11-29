"""analyze.py çıktılarından bildiri için LaTeX tabloları üretir ve şekilleri kopyalar.

Kullanım:  python make_paper.py --results results --paper paper
"""
import argparse
import os
import shutil

import numpy as np
import pandas as pd

ORDER = ["SNaive", "ETS", "SARIMA", "LightGBM", "DLinear", "LSTM", "GRU"]
ABBR = {"SNaive": "SNv", "ETS": "ETS", "SARIMA": "SAR", "LightGBM": "LGB", "DLinear": "DLin",
        "LSTM": "LSTM", "GRU": "GRU"}
FIGS = ["F_eda_ELD", "F_eda_HH", "F_example_ELD", "F_horizon_ELD", "F_horizon_HH", "F_cd_ELD_H1",
        "F_cd_ELD_D24", "F_accuracy_vs_cost", "F_box_ELD", "F_simple_enough"]


def w(path, s):
    if s.startswith("\\begin{table}"):   # sütun genişliğini aşan tabloları sığdır
        s = s.replace("\\begin{tabular}", "\\begin{adjustbox}{max width=\\columnwidth}\n\\begin{tabular}", 1)
        s = s.replace("\\end{tabular}", "\\end{tabular}\n\\end{adjustbox}", 1)
    with open(path, "w") as f:
        f.write(s)


def tab_main(B, P):
    """Ana tablo: MASE ort. ± std; her sütunda en iyi kalın."""
    cols = [("ELD", "H1"), ("ELD", "D24"), ("HH", "H1"), ("HH", "D24")]
    g = B.groupby(["dataset", "setting", "model"]).MASE.agg(["mean", "std"])
    best = {c: g.loc[c].reset_index()["mean"].min() for c in cols if c in g.index.droplevel(2)}
    lines = []
    for m in ORDER:
        cells = []
        for c in cols:
            try:
                mu, sd = g.loc[(c[0], c[1], m)]
            except KeyError:
                cells.append("--"); continue
            s = f"{mu:.3f} $\\pm$ {sd:.3f}"
            cells.append(f"\\textbf{{{s}}}" if np.isclose(mu, best[c]) else s)
        lines.append(f"{m} & " + " & ".join(cells) + r" \\")
    nblk = B[B.dataset == "ELD"].groupby(["series", "fold"]).ngroups
    s = r"""\begin{table*}[t]
\centering
\caption{Test dilimlerinde MASE (ortalama $\pm$ standart sapma; düşük daha iyi). ELD: %d blok (11 seri $\times$ 4 dilim), HH: 4 blok (1 seri $\times$ 4 dilim). Derin modellerde önce 5 tohumun ortalaması alınmıştır. Her sütundaki en iyi değer kalındır.}
\label{tab:main}
\begin{tabular}{lcccc}
\toprule
 & \multicolumn{2}{c}{ELD (UCI \#321)} & \multicolumn{2}{c}{HH (UCI \#235)} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}
Model & H1 & D24 & H1 & D24 \\
\midrule
%s
\bottomrule
\end{tabular}
\end{table*}
""" % (nblk, "\n".join(lines))
    w(os.path.join(P, "tab_main.tex"), s)


def tab_smape_agg(B, P):
    rows = []
    g = B.groupby(["dataset", "setting", "model"]).sMAPE.mean()
    a = B[B.series == "AGG"].groupby(["setting", "model"])[["MAE", "RMSE"]].mean()
    for m in ORDER:
        c = [f"{g.get(('ELD', st, m), np.nan):.2f}" for st in ["H1", "D24"]]
        c += [f"{g.get(('HH', st, m), np.nan):.1f}" for st in ["H1", "D24"]]
        c += [f"{a.loc[(st, m), 'MAE'] / 1000:.2f}" if (st, m) in a.index else "--" for st in ["H1", "D24"]]
        rows.append(f"{m} & " + " & ".join(c) + r" \\")
    s = r"""\begin{table}[t]
\centering
\caption{sMAPE (\%%) ortalamaları ve toplam yük serisi (AGG) için MAE (MWh). HH serisinde düşük tüketimli gece saatleri sMAPE'yi yükseltir.}
\label{tab:smape}
\setlength{\tabcolsep}{3.5pt}
\begin{tabular}{lcccccc}
\toprule
 & \multicolumn{2}{c}{ELD sMAPE} & \multicolumn{2}{c}{HH sMAPE} & \multicolumn{2}{c}{AGG MAE} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}
Model & H1 & D24 & H1 & D24 & H1 & D24 \\
\midrule
%s
\bottomrule
\end{tabular}
\end{table}
""" % "\n".join(rows)
    w(os.path.join(P, "tab_smape.tex"), s)


def tab_friedman(T, P):
    f = pd.read_csv(os.path.join(T, "T3_friedman_nemenyi.csv"))
    rows = []
    for _, r in f.iterrows():
        rk = " & ".join(f"{r.get('Sıra ' + m, np.nan):.2f}" for m in ORDER)
        rows.append(f"{r['Veri seti']}/{r['Ayar']} & {r['Friedman χ²']:.1f} & {float(r['p']):.1e} & "
                    f"{r['Nemenyi CD (α=0.05)']:.2f} & {rk} \\\\")
    s = r"""\begin{table*}[t]
\centering
\caption{Friedman testi (MASE üzerinden) ve modellerin ortalama sıraları (1 = en iyi). İki model arasındaki sıra farkı Nemenyi kritik farkından (CD, $\alpha=0.05$) büyükse fark anlamlıdır.}
\label{tab:friedman}
\begin{tabular}{lccc%s}
\toprule
Veri/Ayar & $\chi^2_F$ & $p$ & CD & %s \\
\midrule
%s
\bottomrule
\end{tabular}
\end{table*}
""" % ("c" * len(ORDER), " & ".join(ORDER), "\n".join(rows))
    w(os.path.join(P, "tab_friedman.tex"), s)


def tab_dm(T, P):
    parts = []
    for st in ["H1", "D24"]:
        p = os.path.join(T, f"T4_dm_wins_ELD_{st}.csv")
        if not os.path.exists(p):
            continue
        d = pd.read_csv(p, index_col=0)
        rows = [f"{ABBR[i]} & " + " & ".join(str(int(v)) if i != c else "--" for c, v in r.items()) + r" \\"
                for i, r in d.iterrows()]
        parts.append(r"\multicolumn{%d}{l}{\textit{%s}} \\" % (len(d.columns) + 1,
                     "1 saat ileri (H1)" if st == "H1" else "Gün öncesi (D24)") + "\n" + "\n".join(rows))
    s = r"""\begin{table}[t]
\centering
\caption{Diebold--Mariano testi (HLN düzeltmeli, Holm ile çoklu karşılaştırma düzeltmesi, $\alpha=0.05$): satırdaki modelin sütundaki modelden anlamlı biçimde daha doğru olduğu ELD serisi sayısı (en fazla 11). SNv: SNaive, SAR: SARIMA, LGB: LightGBM, DLin: DLinear.}
\label{tab:dm}
\setlength{\tabcolsep}{2.5pt}
\footnotesize
\begin{tabular}{l%s}
\toprule
 & %s \\
\midrule
%s
\bottomrule
\end{tabular}
\end{table}
""" % ("c" * len(ORDER), " & ".join(ABBR[m] for m in ORDER), "\n\\midrule\n".join(parts))
    w(os.path.join(P, "tab_dm.tex"), s)


def tab_effect(T, P):
    e = pd.read_csv(os.path.join(T, "T5_effect_sizes.csv"))
    e = e[e["Veri seti"] == "ELD"]
    rows = [f"{r['Ayar']} & {r['Karşılaştırma'].replace('−', '--')} & {r['ΔMASE ort.']:.3f} & "
            f"{r['%95 GA (bootstrap)'].replace(', ', '; ')} & {float(r['Wilcoxon p']):.1e} & "
            f"{r['Cliff δ']:.2f} ({r['Etki']}) \\\\" for _, r in e.iterrows()]
    s = r"""\begin{table}[t]
\centering
\caption{ELD için etki büyüklükleri: ortalama MASE farkı, \%%95 bootstrap güven aralığı, Wilcoxon işaretli sıra testi ve Cliff's $\delta$ (negatif değer ilk modelin daha iyi olduğunu gösterir).}
\label{tab:effect}
\setlength{\tabcolsep}{2.5pt}
\footnotesize
\begin{tabular}{llcccc}
\toprule
Ayar & Karşılaştırma & $\Delta$MASE & \%%95 GA & $p$ & $\delta$ \\
\midrule
%s
\bottomrule
\end{tabular}
\end{table}
""" % "\n".join(rows)
    w(os.path.join(P, "tab_effect.tex"), s)


def tab_cost(T, P):
    c = pd.read_csv(os.path.join(T, "T6_compute_cost.csv"))
    c = c[c.dataset == "ELD"].set_index("model")
    rows = []
    for m in ORDER:
        if m not in c.index:
            continue
        r = c.loc[m]
        npar = "--" if pd.isna(r.n_params) else f"{int(r.n_params):,}".replace(",", ".")
        typ = "global" if m in ("DLinear", "LSTM", "GRU") else "yerel"
        rows.append(f"{m} & {typ} & {r.fit_s_per_fold:.1f} & {r.pred_s_per_fold:.2f} & {npar} \\\\")
    s = r"""\begin{table}[t]
\centering
\caption{ELD'de hesaplama maliyeti: bir dilim için toplam eğitim ve tahmin süresi (s; 11 seri, H1 ve D24 birlikte). İstatistiksel modeller ve LightGBM CPU'da, derin modeller T4 GPU'da çalıştırılmıştır.}
\label{tab:cost}
\setlength{\tabcolsep}{4pt}
\begin{tabular}{llrrr}
\toprule
Model & Tür & Eğitim (s) & Tahmin (s) & Parametre \\
\midrule
%s
\bottomrule
\end{tabular}
\end{table}
""" % "\n".join(rows)
    w(os.path.join(P, "tab_cost.tex"), s)


def tab_ablation(T, P):
    a = pd.read_csv(os.path.join(T, "T7_ablation.csv"))
    names = {"tam model": "Tam model", "no_calendar": "-- takvim", "no_holiday": "-- tatil",
             "no_weekly_lag": "-- haftalık gecikme"}
    rows = []
    for v in names:
        r = a[a.Varyant == v]
        cells = []
        for ds, st in [("ELD", "H1"), ("ELD", "D24"), ("HH", "H1"), ("HH", "D24")]:
            x = r[(r["Veri seti"] == ds) & (r.Ayar == st)]
            if x.empty:
                cells.append("--"); continue
            x = x.iloc[0]
            mase = x.MASE.split(" ± ")[0]
            cells.append(mase if v == "tam model" else f"{mase} ({x['Δ (%)']:+.1f}\\%)")
        rows.append(f"{names[v]} & " + " & ".join(cells) + r" \\")
    s = r"""\begin{table}[t]
\centering
\caption{LightGBM ablasyonu: öznitelik grubu çıkarıldığında ortalama MASE ve tam modele göre değişim.}
\label{tab:ablation}
\setlength{\tabcolsep}{2.5pt}
\footnotesize
\begin{tabular}{lcccc}
\toprule
Varyant & ELD H1 & ELD D24 & HH H1 & HH D24 \\
\midrule
%s
\bottomrule
\end{tabular}
\end{table}
""" % "\n".join(rows)
    w(os.path.join(P, "tab_ablation.tex"), s)


def tab_data(T, P):
    d = pd.read_csv(os.path.join(T, "T1_dataset_summary.csv"))
    cust = d[(d["Veri seti"] == "ELD") & (d.Seri != "AGG")]
    agg = d[d.Seri == "AGG"].iloc[0]
    hh = d[d.Seri == "HH"].iloc[0]
    rng = lambda c, f="{:.2f}": f"{f.format(cust[c].min())}--{f.format(cust[c].max())}"
    s = r"""\begin{table}[t]
\centering
\caption{Kullanılan seriler (saatlik). ELD müşterileri için en küçük--en büyük aralığı verilmiştir.}
\label{tab:data}
\setlength{\tabcolsep}{3pt}
\footnotesize
\begin{tabular}{lccc}
\toprule
 & ELD müşteri (10) & ELD AGG & HH \\
\midrule
Dönem & \multicolumn{2}{c}{2012-01-01 -- 2014-12-31} & 2007-01-01 -- 2010-11-25 \\
Gözlem (saat) & %d & %d & %d \\
Ort. yük (kWh) & %s & %.0f & %.2f \\
Değişim katsayısı & %s & %.2f & %.2f \\
ACF(24) & %s & %.2f & %.2f \\
ACF(168) & %s & %.2f & %.2f \\
Eksik (\%%) & 0 & 0 & %.2f \\
\bottomrule
\end{tabular}
\end{table}
""" % (cust.Saat.iloc[0], agg.Saat, hh.Saat, rng("Ortalama (kWh)", "{:.1f}"), agg["Ortalama (kWh)"],
       hh["Ortalama (kWh)"], rng("CV"), agg.CV, hh.CV, rng("ACF(24)"), agg["ACF(24)"], hh["ACF(24)"],
       rng("ACF(168)"), agg["ACF(168)"], hh["ACF(168)"], hh["Eksik (%)"])
    w(os.path.join(P, "tab_data.tex"), s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--paper", default="paper")
    a = ap.parse_args()
    T = os.path.join(a.results, "tables")
    PT = os.path.join(a.paper, "tables"); PF = os.path.join(a.paper, "figures")
    os.makedirs(PT, exist_ok=True); os.makedirs(PF, exist_ok=True)
    B = pd.read_csv(os.path.join(T, "metrics_blocks.csv"))
    B = B[B.model.isin(ORDER)]
    tab_data(T, PT); tab_main(B, PT); tab_smape_agg(B, PT); tab_friedman(T, PT)
    tab_dm(T, PT); tab_effect(T, PT); tab_cost(T, PT); tab_ablation(T, PT)
    for f in FIGS:
        src = os.path.join(a.results, "figures", f + ".pdf")
        if os.path.exists(src):
            shutil.copy(src, PF)
    print("Tablolar:", sorted(os.listdir(PT)))
    print("Şekiller:", sorted(os.listdir(PF)))


if __name__ == "__main__":
    main()
