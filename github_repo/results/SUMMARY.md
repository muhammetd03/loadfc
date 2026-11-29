# Sonuç özeti (otomatik)

- **ELD / D24**: en iyi model **LightGBM** (MASE 0.645 ± 0.183); SNaive MASE 0.943 ± 0.324
- **ELD / H1**: en iyi model **LightGBM** (MASE 0.480 ± 0.123); SNaive MASE 0.943 ± 0.324
- **HH / D24**: en iyi model **LightGBM** (MASE 0.732 ± 0.061); SNaive MASE 0.890 ± 0.163
- **HH / H1**: en iyi model **LightGBM** (MASE 0.559 ± 0.073); SNaive MASE 0.890 ± 0.163
- Friedman ELD/D24: χ²=150.01, p=7.70e-30, CD=1.358, ortalama sıralar: LightGBM 1.55, DLinear 2.73, SARIMA 3.07, GRU 4.32, LSTM 4.68, SNaive 5.57, ETS 6.09
- Friedman ELD/H1: χ²=216.09, p=7.10e-44, CD=1.358, ortalama sıralar: LightGBM 1.77, SARIMA 1.80, DLinear 2.66, ETS 4.27, GRU 5.14, LSTM 5.73, SNaive 6.64
- Friedman HH/D24: χ²=18.86, p=4.41e-03, CD=4.505, ortalama sıralar: LightGBM 2.25, DLinear 2.25, SARIMA 2.50, GRU 3.25, LSTM 5.00, SNaive 5.75, ETS 7.00
- Friedman HH/H1: χ²=22.71, p=8.98e-04, CD=4.505, ortalama sıralar: LightGBM 1.25, SARIMA 2.25, DLinear 2.50, GRU 4.25, ETS 4.75, LSTM 6.00, SNaive 7.00
