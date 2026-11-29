| dataset   | model    |   fit_s_per_fold |   pred_s_per_fold |   n_params |   epochs |   fit_s_per_series | Not                            |
|:----------|:---------|-----------------:|------------------:|-----------:|---------:|-------------------:|:-------------------------------|
| ELD       | DLinear  |            4.574 |             0.033 |       8112 |    11.55 |              0.416 | global (tüm seriler tek model) |
| ELD       | ETS      |            0.87  |             0.15  |        nan |   nan    |              0.079 | yerel (seri başına)            |
| ELD       | GRU      |           79.397 |             0.074 |      65560 |    22.6  |              7.218 | global (tüm seriler tek model) |
| ELD       | LSTM     |           78.182 |             0.071 |      78488 |    20.65 |              7.107 | global (tüm seriler tek model) |
| ELD       | LightGBM |           40.417 |             0.322 |        nan |   nan    |              3.674 | yerel (seri başına)            |
| ELD       | SARIMA   |           98.798 |             4.306 |        nan |   nan    |              8.982 | yerel (seri başına)            |
| ELD       | SNaive   |            0     |             0     |        nan |   nan    |              0     | yerel (seri başına)            |
| HH        | DLinear  |            1.016 |             0.004 |       8112 |    25.25 |              1.016 | global (tüm seriler tek model) |
| HH        | ETS      |            0.146 |             0.029 |        nan |   nan    |              0.146 | yerel (seri başına)            |
| HH        | GRU      |            4.56  |             0.009 |      65560 |    16.35 |              4.56  | global (tüm seriler tek model) |
| HH        | LSTM     |            3.907 |             0.009 |      78488 |    13.3  |              3.907 | global (tüm seriler tek model) |
| HH        | LightGBM |            3.252 |             0.016 |        nan |   nan    |              3.252 | yerel (seri başına)            |
| HH        | SARIMA   |           10.493 |             0.441 |        nan |   nan    |             10.493 | yerel (seri başına)            |
| HH        | SNaive   |            0     |             0     |        nan |   nan    |              0     | yerel (seri başına)            |