# Trading bots — cRSI strategy backtester

Backtesting and optimisation framework for a **cyclic smoothed RSI (cRSI)**
mean-reversion strategy, built on Backtrader with Yahoo Finance data, plus a
Streamlit dashboard. Research tool only — not investment advice and not
connected to any broker.

## Features

- **cRSI indicator** (dominant cycle, vibration, leveling) with dynamic upper
  and lower bands; long entries, optional short entries.
- **Exits**: fixed % stop-loss / take-profit, or ATR-based exits; optional
  trailing stop and maximum holding period.
- **Regime filter**: SMA trend filter (default 200) for entries, with optional
  exit when the regime flips.
- **Risk management**: position sizing by maximum loss per trade, leverage cap,
  daily loss cap (absolute or % of day-start equity), commission and slippage.
- **Multi-symbol runs** (default: S&P 500, Dow Jones, Nasdaq, Nasdaq-100, SPY,
  DIA, QQQ) on daily or intraday intervals.
- **Robustness**: Optuna optimisation (single symbol, or global search across
  symbols and intervals), walk-forward validation, sensitivity scan around a
  parameter set.
- **Outputs**: results CSV and equity curve export.

## Usage

```bash
pip install -r requirements.txt

# backtest with default parameters
python crsi_backtrader.py --symbols SPY,QQQ --start 2015-01-01

# ATR exits + trailing stop + regime filter
python crsi_backtrader.py --symbols SPY --atr --trail --regime

# Optuna optimisation, then walk-forward check
python crsi_backtrader.py --symbols SPY --optimize --trials 50
python crsi_backtrader.py --symbols SPY --walk-forward

# dashboard (http://localhost:8501)
python run_dashboard.py
```

`python crsi_backtrader.py --help` lists all options.

## Files

| File | Role |
|---|---|
| `crsi_backtrader.py` | indicator, strategy, sizer, backtest / optimisation / walk-forward CLI |
| `dashboard.py` | Streamlit interface: parameters, metrics, equity curves |
| `run_dashboard.py` | launches the dashboard (`HOST` / `PORT` environment variables) |
| `requirements.txt` | dependencies |
