"""Tüm deneyleri çalıştırır. Kaldığı yerden devam eder (biten birimler atlanır).

Kullanım:
    python run_experiments.py --out results --data data            # tam deney
    python run_experiments.py --out results_quick --mode quick     # ~5 dk duman testi
    python run_experiments.py --out results --skip-dl               # GPU yoksa DL'siz
"""
import argparse
import json
import os
import sys
import time
import traceback

import numpy as np
import pandas as pd

from loadfc import config as C
from loadfc import data as D
from loadfc import models as M


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def unit_path(out, ds, model, fold, seed=0):
    return os.path.join(out, "preds", f"{ds}__{model}__f{fold}__s{seed}.csv.gz")


def save_unit(out, ds, model, fold, seed, frames, meta):
    rows = []
    for name, df in frames.items():
        df = df.copy()
        df.insert(0, "series", name)
        rows.append(df)
    df = pd.concat(rows, ignore_index=True)
    df.insert(0, "seed", seed); df.insert(0, "fold", fold)
    df.insert(0, "model", model); df.insert(0, "dataset", ds)
    p = unit_path(out, ds, model, fold, seed)
    df.to_csv(p + ".tmp", index=False, compression="gzip")
    os.replace(p + ".tmp", p)
    meta = dict(meta, dataset=ds, model=model, fold=fold, seed=seed)
    with open(p.replace(".csv.gz", ".json"), "w") as f:
        json.dump(meta, f, default=str)


def run_local(out, ds, model, fn, series, cal, fds, folds, **kw):
    """Seri başına (yerel) modeller."""
    for k in folds:
        p = unit_path(out, ds, model, k)
        if os.path.exists(p):
            continue
        frames, metas = {}, {}
        t0 = time.time()
        for name, y in series.items():
            try:
                frames[name], metas[name] = fn(y, fds[k], cal, **kw)
            except Exception as e:
                log(f"  HATA {model} {name} f{k}: {e}")
                traceback.print_exc()
        if frames:
            meta = {"fit_s": sum(m.get("fit_s", 0) for m in metas.values()),
                    "pred_s": sum(m.get("pred_s", 0) for m in metas.values()),
                    "per_series": metas}
            save_unit(out, ds, model, k, 0, frames, meta)
        log(f"  {ds} {model} f{k} tamam ({time.time() - t0:.0f} s)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results")
    ap.add_argument("--data", default="data")
    ap.add_argument("--mode", default="full", choices=["full", "quick"])
    ap.add_argument("--datasets", default="ELD,HH")
    ap.add_argument("--skip-dl", action="store_true")
    ap.add_argument("--skip-ablation", action="store_true")
    ap.add_argument("--skip-sarima", action="store_true")
    a = ap.parse_args()
    rc = C.RunCfg.quick() if a.mode == "quick" else C.RunCfg()
    os.makedirs(os.path.join(a.out, "preds"), exist_ok=True)
    os.makedirs(os.path.join(a.out, "data"), exist_ok=True)

    try:
        import statsmodels  # noqa
        has_sm = True
    except ImportError:
        has_sm = False
        log("UYARI: statsmodels yok → SARIMA atlanacak")
    try:
        import torch
        has_torch = True
        log(f"PyTorch {torch.__version__}, GPU: {torch.cuda.is_available()}")
    except ImportError:
        has_torch = False
        log("UYARI: PyTorch yok → DL modelleri atlanacak")

    env = {"mode": a.mode, "python": sys.version, "started": time.ctime()}
    for mod in ["numpy", "pandas", "scipy", "sklearn", "statsmodels", "lightgbm", "torch"]:
        try:
            env[mod] = __import__(mod).__version__
        except Exception:
            env[mod] = None
    D.save_report(env, os.path.join(a.out, "environment.json"))

    datasets = {}
    for ds in a.datasets.split(","):
        cfg = C.ELD if ds == "ELD" else C.HH
        if ds == "ELD":
            series, masks, rep = D.build_eld(a.data, rc.n_customers, log)
        else:
            series, masks, rep = D.build_hh(a.data, log)
        D.save_report(rep, os.path.join(a.out, "data", f"{ds}_report.json"))
        frame = pd.DataFrame(series)
        frame.to_csv(os.path.join(a.out, "data", f"{ds}_series.csv.gz"), compression="gzip")
        pd.DataFrame(masks).to_csv(os.path.join(a.out, "data", f"{ds}_mask.csv.gz"),
                                   compression="gzip")
        fds = D.folds(cfg)
        pd.DataFrame(fds).to_csv(os.path.join(a.out, "data", f"{ds}_folds.csv"), index=False)
        cal = D.calendar_frame(frame.index, cfg.country)
        datasets[ds] = (series, cal, fds)
        log(f"{ds}: {len(series)} seri, {len(frame)} saat ({frame.index[0]} → {frame.index[-1]})")

    # ---- 1. aşama: ana modeller ---------------------------------------------------------
    for ds, (series, cal, fds) in datasets.items():
        log(f"=== {ds}: istatistiksel ve ML modelleri")
        run_local(a.out, ds, "SNaive", M.snaive, series, cal, fds, rc.folds)
        run_local(a.out, ds, "ETS", M.ets, series, cal, fds, rc.folds)
        if has_sm and not a.skip_sarima:
            run_local(a.out, ds, "SARIMA", M.sarima, series, cal, fds, rc.folds)
        run_local(a.out, ds, "LightGBM", M.lightgbm, series, cal, fds, rc.folds,
                  n_estimators=rc.lgb_estimators)

    if has_torch and not a.skip_dl:
        for ds, (series, cal, fds) in datasets.items():
            log(f"=== {ds}: derin öğrenme modelleri")
            for model in ["DLinear", "LSTM", "GRU"]:
                for k in rc.folds:
                    for seed in rc.dl_seeds:
                        if os.path.exists(unit_path(a.out, ds, model, k, seed)):
                            continue
                        t0 = time.time()
                        frames, meta = M.deep(model, series, cal, fds[k], seed, rc.dl_epochs, log)
                        save_unit(a.out, ds, model, k, seed, frames, meta)
                        log(f"  {ds} {model} f{k} s{seed}: {meta['epochs']} epoch, "
                            f"{time.time() - t0:.0f} s, val MSE {meta['best_val_mse']:.4f}")

    # ---- 2. aşama: LightGBM ablasyonu ----------------------------------------------------
    if not a.skip_ablation:
        for ds, (series, cal, fds) in datasets.items():
            log(f"=== {ds}: LightGBM ablasyonu")
            for ab in C.ABLATIONS[1:]:
                run_local(a.out, ds, f"LightGBM-{ab}", M.lightgbm, series, cal, fds, rc.folds,
                          ablation=ab, n_estimators=rc.lgb_estimators)
    log("TÜM DENEYLER TAMAMLANDI")


if __name__ == "__main__":
    main()
