"""Deney yapılandırması. Tüm sabitler tek yerde; bildirideki 'Deneysel Kurulum' bölümü buradan yazılır."""
from dataclasses import dataclass, field
from typing import List

SEED = 42                      # müşteri seçimi ve genel tohum
DL_SEEDS = [0, 1, 2, 3, 4]     # derin öğrenme modelleri için 5 tohum
SEASON_DAY = 24
SEASON_WEEK = 168

# --- Veri kaynakları (resmi UCI bağlantıları) -------------------------------------------
ELD_URL = "https://archive.ics.uci.edu/static/public/321/electricityloaddiagrams20112014.zip"
HH_URL = ("https://archive.ics.uci.edu/static/public/235/"
          "individual+household+electric+power+consumption.zip")


@dataclass
class DatasetCfg:
    name: str
    start: str                 # analize dahil edilen ilk saat
    end: str                   # analize dahil edilen son saat
    test_starts: List[str]     # her rolling-origin dilimi için test başlangıcı (Pazartesi 00:00)
    country: str               # tatil takvimi: 'PT' veya 'FR'
    test_days: int = 14
    val_days: int = 14


ELD = DatasetCfg(
    name="ELD",
    start="2012-01-01 00:00", end="2014-12-31 23:00",
    # dört mevsime yayılmış dört test dilimi (genişleyen pencere)
    test_starts=["2014-02-03", "2014-05-05", "2014-08-04", "2014-11-03"],
    country="PT",
)
HH = DatasetCfg(
    name="HH",
    start="2007-01-01 00:00", end="2010-11-25 23:00",
    test_starts=["2010-01-11", "2010-04-12", "2010-07-12", "2010-10-11"],
    country="FR",
)

N_CUSTOMERS = 10               # ELD'den rastgele seçilecek müşteri sayısı (+ toplam seri 'AGG')

# --- Model ayarları -----------------------------------------------------------------------
STAT_FIT_WEEKS = 8             # SARIMA/ETS uyum penceresi (son 8 hafta; hesaplama maliyeti nedeniyle)
SARIMA_ORDER = (1, 0, 1)
SARIMA_SORDER = (0, 1, 1, 24)
ETS_SEASON = 168

LGB_PARAMS = dict(n_estimators=3000, learning_rate=0.03, num_leaves=63, min_child_samples=20,
                  subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
                  verbose=-1)
LGB_EARLY_STOP = 100

DL_INPUT = 168                 # geçmiş pencere (1 hafta)
DL_OUTPUT = 24                 # çok çıktılı: 1..24 saat ileri
DL_HIDDEN = 64
DL_EPOCHS = 30
DL_PATIENCE = 4
DL_BATCH = 512
DL_LR = 1e-3
DL_MAX_TRAIN_DAYS = 365        # DL eğitimi için kullanılan en fazla geçmiş (gün)

MODELS = ["SNaive", "ETS", "SARIMA", "LightGBM", "DLinear", "LSTM", "GRU"]
ABLATIONS = ["full", "no_calendar", "no_holiday", "no_weekly_lag"]  # LightGBM ablasyonu


@dataclass
class RunCfg:
    """--mode quick: hızlı duman testi (1 dilim, 2 müşteri, 1 tohum, az epoch)."""
    mode: str = "full"
    n_customers: int = N_CUSTOMERS
    folds: List[int] = field(default_factory=lambda: [0, 1, 2, 3])
    dl_seeds: List[int] = field(default_factory=lambda: list(DL_SEEDS))
    dl_epochs: int = DL_EPOCHS
    lgb_estimators: int = LGB_PARAMS["n_estimators"]

    @classmethod
    def quick(cls):
        return cls(mode="quick", n_customers=2, folds=[0], dl_seeds=[0], dl_epochs=2,
                   lgb_estimators=200)
