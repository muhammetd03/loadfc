# Kısa Vadeli Elektrik Yükü Tahmini: İstatistiksel, ML ve DL Modellerinin Karşılaştırılması

BLM22501 / VEM25501 Bilimsel Araştırma Teknikleri — 2026–2027 Güz — Konu 8
Muhammet ÖZTÜRK (2662392501)

## Araştırma soruları
- **AS1:** Mevsimsel naive, ETS, SARIMA, LightGBM, DLinear, LSTM ve GRU; 1 saat ileri (H1) ve gün öncesi 24 saat (D24) ufuklarında doğruluk (MAE, RMSE, sMAPE, MASE) açısından nasıl sıralanır?
- **AS2:** Bu modellerin hesaplama maliyetleri (eğitim ve çıkarım süresi) doğrulukla nasıl bir denge oluşturur?
- **AS3:** Basit (istatistiksel/naive) modeller hangi koşullarda yeterlidir (ör. güçlü haftalık mevsimsellik, toplu ve bireysel seri)?

## Veri
| Veri seti | Kaynak | Lisans | Kullanım |
|---|---|---|---|
| ElectricityLoadDiagrams20112014 | UCI #321 — https://archive.ics.uci.edu/dataset/321 | CC BY 4.0 | 2012–2014, 10 rastgele müşteri (tohum 42) + uygun tüm müşterilerin toplamı (AGG) |
| Individual Household Electric Power Consumption | UCI #235 — https://archive.ics.uci.edu/dataset/235 | CC BY 4.0 | 2007-01-01 → 2010-11-25, tek hane (HH) |

Veriler betik tarafından resmi UCI adreslerinden otomatik olarak indirilir. İndirme tarihi `results/environment.json` dosyasına kaydedilir.

**Ön işleme**
- 15 dakikalık kW değerleri saatlik kWh'ye çevrilir (toplam / 4).
- Yaz saati düzeltmesi UCI'nin açıklamasına göre yapılır. Mart'taki geçiş gününde sıfır olan saat enterpolasyonla doldurulur, Ekim'deki geçiş gününde iki katı görünen saat ikiye bölünür.
- HH verisinde yarısından azı ölçülmüş saatler eksik kabul edilir. Bu saatler model girdisi için bir önceki haftanın aynı saatiyle, o da yoksa enterpolasyonla doldurulur. Metrik hesaplarına ise dahil edilmez.

## Değerlendirme protokolü (veri sızıntısı önlemleri)
- **Rolling-origin, genişleyen pencere:** Dört mevsime yayılmış 4 test dilimi kullanılır, her biri 14 gün. Her test diliminden hemen önceki 14 gün doğrulama kümesidir, ondan önceki tüm geçmiş de eğitim kümesidir.
- Model parametreleri yalnızca eğitim kümesinden öğrenilir. Doğrulama kümesi erken durdurma için kullanılır. Test kümesine yalnızca bir kez bakılır.
- Ölçekleme parametreleri (ortalama ve standart sapma) her dilimin eğitim penceresinden hesaplanır.
- **H1 ufku:** Her test saati t için yalnızca t−1'e kadarki veri kullanılır.
- **D24 ufku:** Her gün 00:00'dan o günün 24 saati tahmin edilir. Önceki günün 23:00'ünden sonraki hiçbir veri kullanılmaz.
- Derin öğrenme modelleri 5 farklı tohumla çalıştırılır.

## Modeller
| Model | Uygulama | Ayrıntı |
|---|---|---|
| SNaive | NumPy | ŷ_t = y_{t−168} (taban çizgisi) |
| ETS(A,N,A) | Kendi uygulamamız (SciPy) | m = 168, son 8 haftada SSE minimizasyonu |
| SARIMA | statsmodels | (1,0,1)(0,1,1)₂₄ + hafta sonu/tatil dışsal değişkeni, son 8 hafta |
| LightGBM | lightgbm | Gecikmeler, kayan ortalamalar ve takvim/tatil öznitelikleri; H1 ve D24 için ayrı doğrudan modeller |
| DLinear | PyTorch | Zeng vd. (2023), 168 saat → 24 saat, tüm seriler için ortak (global) model |
| LSTM / GRU | PyTorch | 2 katman, 64 gizli birim, takvim girdileri; global model |

**Ablasyon:** LightGBM şu varyantlarla tekrar çalıştırılır: takvim öznitelikleri olmadan, tatil öznitelikleri olmadan, haftalık gecikmeler olmadan.

**İstatistiksel analiz**
- Diebold–Mariano testi (HLN düzeltmeli, çoklu karşılaştırma için Holm düzeltmesiyle)
- Friedman testi ve Nemenyi kritik fark (CD) diyagramı
- Wilcoxon testi, Cliff's delta etki büyüklüğü ve bootstrap ile %95 güven aralığı

## Çalıştırma
```bash
pip install -r requirements.txt
python run_experiments.py --mode quick --out results_quick   # ~5 dk duman testi
python run_experiments.py --out results                      # tam deney (GPU önerilir, ~1–2 sa)
python analyze.py --out results                              # tablolar + şekiller
```
Betik kesilirse aynı komutla yeniden çalıştırmak yeterlidir. Tamamlanmış birimler atlanır.
Google Colab için `notebooks/colab_run.ipynb` dosyasını kullanın.

## Çıktılar
- `results/preds/`: tüm tahminler (veri seti × model × dilim × tohum)
- `results/tables/`: T1 veri özeti, T2 ana sonuçlar, T3 Friedman, T4 Diebold–Mariano, T5 etki büyüklüğü, T6 hesaplama maliyeti, T7 ablasyon, T8 "basit model ne zaman yeterli" analizi
- `results/figures/`: EDA, örnek tahminler, ufka göre hata, CD diyagramları, doğruluk–maliyet, kutu grafikleri

## Bildirideki sonuçlar (`results/`)
`results/` klasöründe bildiride raporlanan tablolar (`tables/`), şekiller (`figures/`), seçilen müşteriler ve DST raporu (`data/`) ile kütüphane sürümleri (`environment.json`) bulunur. Tahmin dosyaları (`preds/`) boyut nedeniyle depoya eklenmemiştir; `run_experiments.py` ile yeniden üretilir.

**Not (yaz saati düzeltmesi):** Raporlanan sonuçlar, Ekim DST düzeltmesinin uygulandığı ancak Mart DST gününde 01:00–02:00 saatinin henüz enterpolasyonla doldurulmadığı kod sürümüyle elde edilmiştir (her yıl tek saat; yalnızca eğitim verisinde; test dilimlerine denk gelmez). Depodaki güncel kod her iki düzeltmeyi de uygular; yeniden çalıştırma sonuçlarında MASE değerlerinin üçüncü ondalıkta farklılaşması beklenir.

## Tekrarlanabilirlik
Tüm tohumlar `loadfc/config.py` dosyasında sabittir. Kütüphane sürümleri `results/environment.json` dosyasına kaydedilir.

## Atıf
- Trindade, A. (2015). ElectricityLoadDiagrams20112014 [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C58C86
- Hebrail, G., & Berard, A. (2006). Individual Household Electric Power Consumption [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C58K54
