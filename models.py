"""Modeller. Her model bir (seri, dilim) için iki ayarda tahmin üretir:

  H1  : 1 saat ileri — her test saati t için yalnızca t-1'e kadarki veri kullanılır.
  D24 : gün öncesi — her test günü için gece yarısı (00:00) kökeninden o günün 24 saati
        (ufuk 1..24) tahmin edilir; yalnızca önceki günün 23:00'üne kadarki veri kullanılır.

Model parametreleri yalnızca eğitim penceresinde öğrenilir; doğrulama penceresi erken durdurma /
seçim için kullanılır; test penceresinde parametreler sabittir, yalnızca gözlenen geçmiş güncellenir.
"""
import time
import warnings

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from . import config as C

H = pd.Timedelta(hours=1)


def _pred_frame(test_idx, yhat_h1, yhat_d24):
    """Ortak çıktı biçimi."""
    test_idx = pd.DatetimeIndex(test_idx)
    h = test_idx.hour + 1
    a = pd.DataFrame({"target_time": test_idx, "setting": "H1", "horizon": 1,
                      "yhat": np.asarray(yhat_h1, float)})
    b = pd.DataFrame({"target_time": test_idx, "setting": "D24", "horizon": h,
                      "yhat": np.asarray(yhat_d24, float)})
    return pd.concat([a, b], ignore_index=True)


def test_index(fd):
    return pd.date_range(fd["test_start"], fd["test_end"], freq="h")


# ==========================================================================================
# 1) Mevsimsel naive (m = 168): ŷ_t = y_{t-168}; 168 ≥ 24 olduğundan iki ayarda da aynıdır.
# ==========================================================================================
def snaive(y, fd, cal=None):
    idx = test_index(fd)
    p = y.reindex(idx - C.SEASON_WEEK * H).values
    return _pred_frame(idx, p, p), {}


# ==========================================================================================
# 2) ETS(A,N,A), m = 168 — hata-düzeltme formu (Hyndman & Athanasopoulos, FPP3 §8.3):
#    ŷ_{t|t-1} = l_{t-1} + s_{t-m};  e_t = y_t - ŷ;  l_t = l_{t-1} + α e_t;  s_t = s_{t-m} + γ e_t
#    Parametreler son STAT_FIT_WEEKS haftada tek-adım SSE minimizasyonu ile kestirilir.
#    (Kendi uygulamamız: sabit parametrelerle test boyunca durum güncellemesi yapabilmek için.)
# ==========================================================================================
def _ets_run(y, alpha, gamma, m, l0, s0, record=None):
    n = len(y)
    S = np.empty(n + m)
    S[:m] = s0
    l = l0
    sse = 0.0
    fc1 = np.empty(n)
    levels = np.empty(n)
    for i in range(n):
        f = l + S[i]
        fc1[i] = f
        e = y[i] - f
        sse += e * e
        l = l + alpha * e
        S[i + m] = S[i] + gamma * e
        levels[i] = l
    return sse, fc1, levels, S


def _ets_init(y, m):
    w = y[: 2 * m].reshape(2, m)
    l0 = w.mean()
    s0 = (w - w.mean(axis=1, keepdims=True)).mean(axis=0)
    return l0, s0


def ets(y, fd, cal=None):
    m = C.ETS_SEASON
    fit_start = fd["train_end"] - pd.Timedelta(weeks=C.STAT_FIT_WEEKS) + H
    yfit = y.loc[fit_start:fd["train_end"]].values
    l0, s0 = _ets_init(yfit, m)
    t0 = time.time()
    obj = lambda p: _ets_run(yfit, p[0], p[1], m, l0, s0)[0]
    res = minimize(obj, x0=[0.3, 0.1], bounds=[(1e-3, 0.999), (0.0, 0.5)], method="L-BFGS-B")
    alpha, gamma = res.x
    fit_s = time.time() - t0
    # sabit parametrelerle uyum başından test sonuna kadar çalıştır
    t0 = time.time()
    yall = y.loc[fit_start:fd["test_end"]]
    _, fc1, levels, S = _ets_run(yall.values, alpha, gamma, m, l0, s0)
    pos = {t: i for i, t in enumerate(yall.index)}
    idx = test_index(fd)
    h1 = np.array([fc1[pos[t]] for t in idx])
    d24 = np.empty(len(idx))
    for j, t in enumerate(idx):
        o = pos[t.normalize()]                # köken: günün ilk saati; veri o-1'e kadar
        h = pos[t] - o + 1
        # ŷ_{o-1+h} = l_{o-1} + s_{o-1+h-m}  (S[k+m] = s_k  =>  s_{o-1+h-m} = S[o-1+h])
        d24[j] = levels[o - 1] + S[o - 1 + h]
    return _pred_frame(idx, h1, d24), {"fit_s": fit_s, "pred_s": time.time() - t0,
                                        "alpha": float(alpha), "gamma": float(gamma)}


# ==========================================================================================
# 3) SARIMA(1,0,1)(0,1,1)_24 + dışsal değişken (hafta sonu/tatil göstergesi), statsmodels
# ==========================================================================================
def sarima(y, fd, cal):
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    fit_start = fd["train_end"] - pd.Timedelta(weeks=C.STAT_FIT_WEEKS) + H
    yfit = y.loc[fit_start:fd["train_end"]]
    xfit = cal.loc[yfit.index, ["is_offday"]].astype(float)
    t0 = time.time()
    order = C.SARIMA_ORDER
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            res = SARIMAX(yfit.values, exog=xfit.values, order=order,
                          seasonal_order=C.SARIMA_SORDER).fit(disp=False, maxiter=100)
        except Exception:                                  # sayısal sorun olursa daha basit yapı
            order = (1, 0, 0)
            res = SARIMAX(yfit.values, exog=xfit.values, order=order,
                          seasonal_order=C.SARIMA_SORDER).fit(disp=False, maxiter=100)
    fit_s = time.time() - t0
    t0 = time.time()
    ynew = y.loc[fd["val_start"]:fd["test_end"]]
    xnew = cal.loc[ynew.index, ["is_offday"]].astype(float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        full = res.append(ynew.values, exog=xnew.values)      # parametreler sabit (refit=False)
    allidx = yfit.index.append(ynew.index)
    pos = {t: i for i, t in enumerate(allidx)}
    idx = test_index(fd)
    p0, p1 = pos[idx[0]], pos[idx[-1]]
    h1 = full.get_prediction(start=p0, end=p1, dynamic=False).predicted_mean   # tek adım
    d24 = []
    for d in pd.date_range(idx[0], idx[-1], freq="D"):
        o = pos[d]
        d24.append(full.get_prediction(start=o, end=o + 23, dynamic=True).predicted_mean)
    d24 = np.concatenate(d24)
    return _pred_frame(idx, h1, d24), {"fit_s": fit_s, "pred_s": time.time() - t0,
                                        "order": str(order)}


# ==========================================================================================
# 4) LightGBM — gecikme + takvim öznitelikleri; H1 ve D24 için ayrı doğrudan (direct) modeller
# ==========================================================================================
CAL_ALL = ["hour", "dow", "month", "is_weekend", "is_holiday", "is_offday", "doy_sin", "doy_cos"]


def lgb_features(y, cal, setting, ablation="full"):
    X = pd.DataFrame(index=y.index)
    if setting == "H1":
        for k in [1, 2, 3, 24, 48, 168, 336]:
            X[f"lag{k}"] = y.shift(k)
        X["roll24"] = y.shift(1).rolling(24).mean()
        X["roll168"] = y.shift(1).rolling(168).mean()
        weekly = ["lag168", "lag336", "roll168"]
    else:  # D24: köken = günün 00:00'ı; yalnızca köken-1'e kadarki bilgi
        for k in [24, 48, 72, 168, 336]:          # k ≥ 24 → her saat için köken öncesinde
            X[f"lag{k}"] = y.shift(k)
        day = y.index.normalize()
        last = y.shift(1)                          # her gün için 00:00 satırında köken-1 değeri
        o_last = last.where(y.index.hour == 0).groupby(day).transform("first")
        o_m24 = y.shift(1).rolling(24).mean().where(y.index.hour == 0).groupby(day).transform("first")
        o_m168 = y.shift(1).rolling(168).mean().where(y.index.hour == 0).groupby(day).transform("first")
        X["origin_last"] = o_last
        X["origin_mean24"] = o_m24
        X["origin_mean168"] = o_m168
        X["horizon"] = y.index.hour + 1
        weekly = ["lag168", "lag336", "origin_mean168"]
    cal_cols = list(CAL_ALL)
    if ablation == "no_calendar":
        cal_cols = []
    elif ablation == "no_holiday":
        cal_cols = [c for c in cal_cols if c not in ("is_holiday", "is_offday")]
    elif ablation == "no_weekly_lag":
        X = X.drop(columns=weekly)
    for c in cal_cols:
        X[c] = cal.loc[y.index, c].values
    return X


def lightgbm(y, fd, cal, ablation="full", n_estimators=None):
    idx = test_index(fd)
    out, meta = {}, {"fit_s": 0.0, "pred_s": 0.0}
    for setting in ["H1", "D24"]:
        X = lgb_features(y, cal, setting, ablation)
        tr = X.loc[fd["train_start"]:fd["train_end"]].dropna()
        va = X.loc[fd["val_start"]:fd["val_end"]]
        te = X.loc[idx]
        t0 = time.time()
        try:
            import lightgbm as lgb
            params = dict(C.LGB_PARAMS)
            if n_estimators:
                params["n_estimators"] = n_estimators
            mdl = lgb.LGBMRegressor(random_state=C.SEED, **params)
            mdl.fit(tr, y.loc[tr.index], eval_set=[(va, y.loc[va.index])],
                    callbacks=[lgb.early_stopping(C.LGB_EARLY_STOP, verbose=False)])
            meta[f"best_iter_{setting}"] = int(mdl.best_iteration_ or params["n_estimators"])
            meta["impl"] = "lightgbm"
        except ImportError:   # yalnızca yerel test için yedek (Colab'da LightGBM kullanılır)
            from sklearn.ensemble import HistGradientBoostingRegressor
            mdl = HistGradientBoostingRegressor(max_iter=n_estimators or 300, random_state=C.SEED)
            mdl.fit(tr, y.loc[tr.index])
            meta["impl"] = "sklearn-HGB-fallback"
        meta["fit_s"] += time.time() - t0
        t0 = time.time()
        out[setting] = mdl.predict(te)
        meta["pred_s"] += time.time() - t0
        if setting == "H1":
            meta["n_features_H1"] = X.shape[1]
    return _pred_frame(idx, out["H1"], out["D24"]), meta


# ==========================================================================================
# 5) Derin öğrenme: DLinear, LSTM, GRU — veri setindeki tüm seriler üzerinde ortak (global)
#    model; girdi: son 168 saat (seri bazında eğitim penceresinden z-ölçekli), çıktı: 24 saat.
#    H1 = her saatlik kökenden 1. çıktı;  D24 = gece yarısı kökenlerinden 24 çıktı.
# ==========================================================================================
DL_CAL = ["hour_sin", "hour_cos", "dow_sin", "dow_cos", "is_offday"]


def _torch_models():
    import torch
    import torch.nn as nn

    class DLinear(nn.Module):
        """Zeng vd. (2023): hareketli ortalama ayrıştırma + iki doğrusal katman (paylaşımlı)."""
        def __init__(self, L, T, k=25):
            super().__init__()
            self.k = k
            self.lin_s = nn.Linear(L, T)
            self.lin_t = nn.Linear(L, T)

        def forward(self, x, xc, fc):           # x: (B, L)
            p = (self.k - 1) // 2
            xp = torch.cat([x[:, :1].repeat(1, p), x, x[:, -1:].repeat(1, p)], dim=1)
            trend = xp.unfold(1, self.k, 1).mean(-1)
            return self.lin_s(x - trend) + self.lin_t(trend)

    class RNN(nn.Module):
        def __init__(self, cell, L, T, hidden, n_cal):
            super().__init__()
            R = nn.LSTM if cell == "LSTM" else nn.GRU
            self.rnn = R(1 + n_cal, hidden, num_layers=2, batch_first=True, dropout=0.1)
            self.head = nn.Sequential(nn.Linear(hidden + T * n_cal, 128), nn.ReLU(),
                                      nn.Linear(128, T))

        def forward(self, x, xc, fc):           # x: (B,L), xc: (B,L,c), fc: (B,T,c)
            h, _ = self.rnn(torch.cat([x.unsqueeze(-1), xc], dim=-1))
            return self.head(torch.cat([h[:, -1], fc.flatten(1)], dim=1))

    return DLinear, RNN


def deep(model_name, series, cal, fd, seed, epochs=C.DL_EPOCHS, log=print):
    """series: {ad: pd.Series}. Tek bir global model eğitir, tüm seriler için tahmin döndürür."""
    import torch
    DLinear, RNN = _torch_models()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(seed); np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    L, T = C.DL_INPUT, C.DL_OUTPUT

    names = list(series)
    idx_all = series[names[0]].index
    pos = {t: i for i, t in enumerate(idx_all)}
    Z, stats = [], {}
    for n in names:
        s = series[n]
        trw = s.loc[fd["train_start"]:fd["train_end"]]
        mu, sd = float(trw.mean()), float(trw.std() + 1e-8)     # yalnızca eğitim penceresi
        stats[n] = (mu, sd)
        Z.append(((s - mu) / sd).values)
    Zt = torch.tensor(np.stack(Z), dtype=torch.float32, device=dev)            # (S, N)
    CAL = torch.tensor(cal.loc[idx_all, DL_CAL].values, dtype=torch.float32, device=dev)
    ar_in = torch.arange(-L, 0, device=dev)
    ar_out = torch.arange(0, T, device=dev)

    def origins(a, b):            # köken o: girdi [o-L, o-1], hedef [o, o+T-1] ⊂ [a, b]
        lo = max(pos[a], L)
        hi = pos[b] - T + 1
        return np.arange(lo, hi + 1)

    tr_start = max(fd["train_start"], fd["train_end"] - pd.Timedelta(days=C.DL_MAX_TRAIN_DAYS))
    o_tr = origins(tr_start, fd["train_end"])
    o_va = origins(fd["val_start"], fd["val_end"])
    S = len(names)
    tr = np.array([(s, o) for s in range(S) for o in o_tr])
    va = np.array([(s, o) for s in range(S) for o in o_va])

    def batch(ix):
        s = torch.as_tensor(ix[:, 0], device=dev)
        o = torch.as_tensor(ix[:, 1], device=dev)
        xi = o[:, None] + ar_in
        yi = o[:, None] + ar_out
        return Zt[s[:, None], xi], CAL[xi], CAL[yi], Zt[s[:, None], yi]

    if model_name == "DLinear":
        net = DLinear(L, T)
    else:
        net = RNN(model_name, L, T, C.DL_HIDDEN, len(DL_CAL))
    net = net.to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=C.DL_LR)
    lossf = torch.nn.MSELoss()
    best, best_state, bad = np.inf, None, 0
    rng = np.random.default_rng(seed)
    t0 = time.time()
    for ep in range(epochs):
        net.train()
        perm = rng.permutation(len(tr))
        for b in range(0, len(perm), C.DL_BATCH):
            x, xc, fc, yt = batch(tr[perm[b:b + C.DL_BATCH]])
            opt.zero_grad()
            loss = lossf(net(x, xc, fc), yt)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        net.eval()
        with torch.no_grad():
            vls = []
            for b in range(0, len(va), 4096):
                x, xc, fc, yt = batch(va[b:b + 4096])
                vls.append(lossf(net(x, xc, fc), yt).item() * len(x))
            vl = float(np.sum(vls) / len(va))
        if vl < best - 1e-5:
            best, bad = vl, 0
            best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= C.DL_PATIENCE:
                break
    if best_state is not None:
        net.load_state_dict(best_state)
    fit_s = time.time() - t0

    t0 = time.time()
    tidx = test_index(fd)
    o_h1 = np.array([pos[t] for t in tidx])
    o_d = np.array([pos[d] for d in pd.date_range(tidx[0], tidx[-1], freq="D")])
    frames = {}
    net.eval()
    with torch.no_grad():
        for si, n in enumerate(names):
            mu, sd = stats[n]
            ix = np.stack([np.full(len(o_h1), si), o_h1], 1)
            h1 = net(*batch(ix)[:3])[:, 0].cpu().numpy() * sd + mu
            ix = np.stack([np.full(len(o_d), si), o_d], 1)
            d24 = net(*batch(ix)[:3]).cpu().numpy().reshape(-1) * sd + mu
            frames[n] = _pred_frame(tidx, h1, d24)
    meta = {"fit_s": fit_s, "pred_s": time.time() - t0, "epochs": ep + 1,
            "best_val_mse": float(best), "n_params": int(sum(p.numel() for p in net.parameters())),
            "device": dev, "n_train": int(len(tr))}
    return frames, meta
