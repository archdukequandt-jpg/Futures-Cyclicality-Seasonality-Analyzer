# Cyclical Commodity Seasonality (Streamlit)
# https://futures-cyclicality-seasonality-analyzer.streamlit.app/

This app explores **seasonality** (cyclical patterns) in commodity price series and runs an **educational cyclical strategy**.

## Features
- Select a CSV from the included `` folder **or** upload your own CSV
- Compute historical return stats and "certainty" (up-rate):
  - By **month-of-year**
  - By **ISO week-of-year**
- Backtest a simple cyclical strategy:
  - Long-only or long/short
  - Walk-forward by year (recommended) or in-sample (optimistic)
  - Threshold + minimum observations filter

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Notes
- CSVs typically include `Date` and `Adj Close` or `Close`. The loader tries to auto-detect.
- The backtest ignores transaction costs and slippage (educational baseline).

## Launch helper

```bash
python run_app.py
```


## Credits

Creators: Ryan Childs (ryanchilds10@gmail.com) · James Quandt (archdukequandt@gmail.com) · James Belhund (jamesbelhund@gmail.com)

## Launching

### Recommended (cross-platform)
```bash
pip install -r requirements.txt
python run_app.py
```

### macOS/Linux convenience launcher
If double-clicking `run_app.command` fails due to permissions, run:
```bash
chmod +x run_app.command
./run_app.command
```
Or bypass it entirely with:
```bash
python run_app.py
```

### Windows launcher
Double-click `run_app.bat` or run:
```bat
python -m streamlit run app.py
```


## Multi-asset support
You can select **multiple CSVs** from the folder (e.g., Gold + Crude Oil). The app will backtest a **portfolio** using the same cyclical rules per asset.

## Strategy thresholds
Signals are based on bucket statistics:
- **avg return threshold (%)**
- **up-rate threshold** (e.g., 0.55 means “up 55% of years/months/weeks”)

Long-only:
- Long if `avg_return ≥ avg_threshold` OR `up_rate ≥ up_rate_threshold`, else cash.

Long/short:
- Long if long condition above
- Short if `avg_return ≤ -avg_threshold` OR `up_rate ≤ (1 - up_rate_threshold)`, else cash.


## Asset Basket Builder
A new page in the app called **Asset Basket Builder** lets you:
- Choose a basket size **k**
- Build a **lowest-correlation** and **highest-correlation** basket from all commodities in the folder (greedy heuristic)
- Select a timeframe (monthly or yearly basis)
- Evaluate **buy-and-hold** performance and risk statistics (Sharpe, Sortino, Max Drawdown, Calmar, etc.)
