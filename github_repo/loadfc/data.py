"""Veri indirme, okuma, saatlik toplama, yaz saati (DST) düzeltmesi, müşteri seçimi, tatiller ve bölmeler."""
import io
import json
import os
import urllib.request
import zipfile

import numpy as np
import pandas as pd
from dateutil.easter import easter

from . import config as C


# ------------------------------------------------------------------------------------------
# İndirme
# ------------------------------------------------------------------------------------------
def download(url, dest_dir, log=print):
    os.makedirs(dest_dir, exist_ok=True)
    fname = os.path.join(dest_dir, os.path.basename(url.split("?")[0]).replace("+", "_"))
    if not os.path.exists(fname):
        log(f"İndiriliyor: {url}")
        urllib.request.urlretrieve(url, fname)
    with zipfile.ZipFile(fname) as z:
        for m in z.namelist():
            if m.endswith(".txt") and not os.path.exists(os.path.join(dest_dir, os.path.basename(m))):
                with z.open(m) as src, open(os.path.join(dest_dir, os.path.basename(m)), "wb") as dst:
                    dst.write(src.read())
    return fname


# ------------------------------------------------------------------------------------------
# Tatiller (resmi ulusal tatiller; dateutil.easter ile hesaplanır, harici paket gerekmez)
# ------------------------------------------------------------------------------------------
def holidays(country, years):
    days = []
    for y in years:
        e = pd.Timestamp(easter(y))
        if country == "PT":
            fixed = ["01-01", "04-25", "05-01", "06-10", "08-15", "12-08", "12-25"]
            mov = [e - pd.Timedelta(days=2), e]                       # Kutsal Cuma, Paskalya
            if not (2013 <= y <= 2015):                               # 2013–2015'te askıya alınanlar
                fixed += ["10-05", "11-01", "12-01"]
                mov += [e + pd.Timedelta(days=60)]                    # Corpus Christi
        elif country == "FR":
            fixed = ["01-01", "05-01", "05-08", "07-14", "08-15", "11-01", "11-11", "12-25"]
            mov = [e + pd.Timedelta(days=1), e + pd.Timedelta(days=39), e + pd.Timedelta(days=50)]
        else:
            raise ValueError(country)
        days += [pd.Timestamp(f"{y}-{d}") for d in fixed] + mov
    return pd.DatetimeIndex(sorted(set(days)))


def calendar_frame(index, country):
    """Saatlik indeks için takvim öznitelikleri."""
    hol = holidays(country, range(index.year.min(), index.year.max() + 2))
    d = index.normalize()
    df = pd.DataFrame(index=index)
    df["hour"] = index.hour
    df["dow"] = index.dayofweek
    df["month"] = index.month
    df["doy"] = index.dayofyear
    df["is_weekend"] = (index.dayofweek >= 5).astype(int)
    df["is_holiday"] = d.isin(hol).astype(int)
    df["is_offday"] = ((df.is_weekend + df.is_holiday) > 0).astype(int)
    df["hour_sin"] = np.sin(2 * np.pi * df.hour / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df.hour / 24)
    df["dow_sin"] = np.sin(2 * np.pi * df.dow / 7)
    df["dow_cos"] = np.cos(2 * np.pi * df.dow / 7)
    df["doy_sin"] = np.sin(2 * np.pi * df.doy / 365.25)
    df["doy_cos"] = np.cos(2 * np.pi * df.doy / 365.25)
    return df


# ------------------------------------------------------------------------------------------
# ElectricityLoadDiagrams20112014 (UCI #321)
# ------------------------------------------------------------------------------------------
def _last_sunday(year, month):
    d = pd.Timestamp(year=year, month=month, day=1) + pd.offsets.MonthEnd(0)
    return d - pd.Timedelta(days=(d.dayofweek + 1) % 7)


def load_eld(path_txt, log=print):
    """15 dk kW değerlerini saatlik kWh'ye çevirir ve DST düzeltmesi uygular.

    UCI açıklaması: Zaman etiketi aralığın SONUNU gösterir (ilk kayıt 00:15). Mart DST gününde
    01:00–02:00 değerleri tüm müşterilerde sıfırdır; Ekim DST gününde aynı saat iki saatin toplamıdır.
    """
    log("ELD okunuyor (büyük dosya, ~1 dk)...")
    raw = pd.read_csv(path_txt, sep=";", decimal=",", index_col=0, parse_dates=True)
    raw = raw.astype("float32")
    report = {"n_customers_raw": int(raw.shape[1]), "dst": []}

    # DST düzeltmesi 15 dk düzeyinde, etiketler üzerinde yapılır. Gerçek veride etkilenen
    # etiketler 01:00, 01:15, 01:30, 01:45'tir (Mart: hepsi sıfır; Ekim: iki saatin toplamı).
    # Doğrulama: düzeltme öncesi/sonrası bu 4 dilimin toplamı, bir hafta önceki aynı dilimlere oranlanır.
    agg = raw.sum(axis=1)
    for y in sorted(set(raw.index.year)):
        for month, kind in [(3, "spring"), (10, "autumn")]:
            day = _last_sunday(y, month)
            slots = pd.date_range(day + pd.Timedelta(hours=1), periods=4, freq="15min")
            ref = slots - pd.Timedelta(days=7)
            if slots[-1] not in raw.index or ref[0] not in raw.index:
                continue
            before = float(agg.loc[slots].sum() / agg.loc[ref].sum())
            # Ölçüme dayalı karar: Mart'ta toplam tüketim önceki haftanın yarısından azsa dilimler
            # eksik sayılır (enterpolasyon); Ekim'de 1,5 katından fazlaysa ikiye bölünür.
            fixed = []
            if kind == "spring" and before < 0.5:
                raw.loc[slots] = np.nan
                fixed = list(slots)
            elif kind == "autumn" and before > 1.5:
                raw.loc[slots] = raw.loc[slots] / 2.0
                fixed = list(slots)
            report["dst"].append({"date": str(day.date()), "kind": kind,
                                  "fixed_slots": [str(t) for t in fixed],
                                  "ratio_to_prev_week_before_fix": round(before, 3)})
    raw = raw.interpolate(method="time", limit=8)
    after = []
    for d in report["dst"]:
        day = pd.Timestamp(d["date"])
        slots = pd.date_range(day + pd.Timedelta(hours=1), periods=4, freq="15min")
        d["ratio_to_prev_week_after_fix"] = round(
            float(raw.loc[slots].sum().sum() / raw.loc[slots - pd.Timedelta(days=7)].sum().sum()), 3)
        after.append(d["ratio_to_prev_week_after_fix"])
    log(f"DST oranları (önceki haftaya göre, düzeltme sonrası; ~1 beklenir): {after}")

    raw.index = raw.index - pd.Timedelta(minutes=15)          # aralık başlangıcına kaydır
    hourly = raw.resample("h").sum() / 4.0                    # kW·(15 dk) -> kWh
    return hourly, report


def select_customers(hourly, cfg, n, seed=C.SEED, log=print):
    """Analiz döneminde (2012–2014) tam ve aktif verisi olan müşterilerden rastgele n tane seçer.
    Uygunluk: 24 saatten uzun ardışık sıfır yok, eksik yok, ortalama tüketim > 0."""
    sub = hourly.loc[cfg.start:cfg.end]
    ok = []
    for c in sub.columns:
        s = sub[c]
        if s.isna().any() or s.mean() <= 0:
            continue
        z = (s == 0).astype(int)
        run = z.groupby((z != z.shift()).cumsum()).transform("sum") * z
        if run.max() > 24:
            continue
        ok.append(c)
    rng = np.random.default_rng(seed)
    chosen = sorted(rng.choice(ok, size=min(n, len(ok)), replace=False).tolist())
    log(f"Uygun müşteri: {len(ok)}/{sub.shape[1]}; seçilenler: {chosen}")
    return chosen, ok


def build_eld(data_dir, n_customers, log=print):
    txt = os.path.join(data_dir, "LD2011_2014.txt")
    if not os.path.exists(txt):
        download(C.ELD_URL, data_dir, log)
    hourly, rep = load_eld(txt, log)
    chosen, eligible = select_customers(hourly, C.ELD, n_customers, log=log)
    sub = hourly.loc[C.ELD.start:C.ELD.end]
    series = {c: sub[c].astype("float64") for c in chosen}
    series["AGG"] = sub[eligible].sum(axis=1).astype("float64")   # uygun tüm müşterilerin toplamı
    masks = {k: pd.Series(True, index=v.index) for k, v in series.items()}
    rep.update({"n_eligible": len(eligible), "chosen": chosen})
    return series, masks, rep


# ------------------------------------------------------------------------------------------
# Individual Household Electric Power Consumption (UCI #235)
# ------------------------------------------------------------------------------------------
def build_hh(data_dir, log=print):
    txt = os.path.join(data_dir, "household_power_consumption.txt")
    if not os.path.exists(txt):
        download(C.HH_URL, data_dir, log)
    log("HH okunuyor...")
    df = pd.read_csv(txt, sep=";", na_values=["?"], low_memory=False,
                     usecols=["Date", "Time", "Global_active_power"])
    idx = pd.to_datetime(df["Date"] + " " + df["Time"], format="%d/%m/%Y %H:%M:%S")
    s = pd.Series(df["Global_active_power"].astype("float64").values, index=idx)
    g = s.resample("h")
    hourly = g.mean()                               # ortalama kW × 1 saat = kWh
    hourly[g.count() < 30] = np.nan                 # saatin yarısından azı ölçülmüşse eksik say
    hourly = hourly.loc[C.HH.start:C.HH.end]
    mask = hourly.notna()                           # metrikler yalnızca gerçek gözlemlerde
    filled = hourly.copy()
    for _ in range(4):                              # önce geçen haftanın aynı saatiyle doldur
        filled = filled.fillna(filled.shift(C.SEASON_WEEK))
    filled = filled.interpolate(limit_direction="both")
    rep = {"missing_hours": int((~mask).sum()), "missing_frac": float((~mask).mean())}
    log(f"HH eksik saat oranı: {rep['missing_frac']:.3%}")
    return {"HH": filled}, {"HH": mask}, rep


# ------------------------------------------------------------------------------------------
# Rolling-origin dilimleri
# ------------------------------------------------------------------------------------------
def folds(cfg):
    out = []
    for k, ts in enumerate(cfg.test_starts):
        test_start = pd.Timestamp(ts)
        test_end = test_start + pd.Timedelta(days=cfg.test_days) - pd.Timedelta(hours=1)
        val_start = test_start - pd.Timedelta(days=cfg.val_days)
        out.append(dict(fold=k, train_start=pd.Timestamp(cfg.start),
                        train_end=val_start - pd.Timedelta(hours=1),
                        val_start=val_start, val_end=test_start - pd.Timedelta(hours=1),
                        test_start=test_start, test_end=test_end))
    return out


def save_report(rep, path):
    with open(path, "w") as f:
        json.dump(rep, f, indent=2, ensure_ascii=False, default=str)
