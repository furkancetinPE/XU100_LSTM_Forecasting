XU100 LSTM Forecasting - Iteration 1 Status Report

1. Executive Summary
The initial iteration of the LSTM forecasting pipeline has been successfully built and executed. However, the out-of-sample evaluation on the 2023 dataset indicates that the model is suffering from the "Lag Trap" and fails to outperform a Naive benchmark.

2. Architecture & Pipeline Specification
Dataset: Borsa Istanbul 100 (XU100.IS)
Data Split: In-Sample (Train) 2013-01-01 to 2022-12-31 | Out-of-Sample (Test) 2023.
Feature Engineering: 60-day rolling window mechanism.
Forecast Horizon: 5-day-ahead (1 week) prediction.
Model Topology: Two-layer LSTM (128 units $\rightarrow$ 64 units) with Dropout regularizations (0.2, 0.2, 0.1).
Preprocessing: MinMaxScaler fitted strictly on the training distribution.

3. Performance Metrics (2023 Out-of-Sample)
The evaluation strictly compares the LSTM network against a Naive Baseline model across 5 metrics.
Metric | LSTM Model | Naive Baseline | Winner
--- | --- | --- | ---
MSE | 115,592 | 90,970 | Naive
RMSE | 340.0 | 301.6 | Naive
MAE | 275.3 | 248.0 | Naive
MAPE | 4.66% | 4.09% | Naive
$R^2$ | 0.9390 | 0.9520 | Naive

4. Statistical Validation (Diebold-Mariano Test)
DM Statistic: 1.8455
$p\text{-value}$: 0.0650
Conclusion: At a significance level of $\alpha = 0.05$, we fail to reject the null hypothesis. There is no statistically significant difference between the predictive accuracy of the LSTM model and the Naive Baseline.

5. Diagnostics & Next Steps (Iteration 2 Planning)
The visual and statistical diagnostics show the model relies heavily on recent prices rather than learning complex market dynamics. For Iteration 2, the following systemic upgrades are required:
Stationarity: Transform raw prices into Logarithmic Returns to stabilize the variance and mean.
Feature Expansion: Transition from a univariate input to a multivariate tensor (including Volume, RSI, MACD).