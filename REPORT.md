# Backtest Result Report (Company Submission Draft)

## 1) Executive Summary
This project implements an **LLM-guided, regime-aware equities backtesting engine**.
The strategy combines:
- **Regime filter**: SPY vs 200-day SMA (Bull -> SPY base, Bear -> CASH base)
- **Technical trigger**: RSI oversold + rebound
- **LLM news filter**: Gemini classifies whether the oversold event is a legitimate “buy-the-dip” opportunity
- **Risk controls**: fee modeling, max holding days, take-profit/stop-loss, RSI exit

## 2) Strategy Logic (High-Level)
1. Determine market regime using SPY close relative to its 200D SMA.
2. If Bull: hold SPY as the default base exposure. If Bear: stay in cash by default.
3. When an asset is oversold and rebounds (RSI < 30 and rising), use the LLM to filter entries by macro/news context.
4. Exit positions based on take-profit / stop-loss / RSI>70 / max holding days, then return to the base exposure (SPY or cash).

## 3) Backtest Setup
- Data: daily OHLC from yfinance (auto-adjusted)
- News source: Wikipedia Current Events portal (keyword-filtered)
- Fee: 0.2% per trade
- Initial capital: $100
- Years: 2022–2024

## 4) Reported Results (Example)
Paste your terminal output here (version tag, commit hash, and cache file used).
- Final balance
- Total return
- Sharpe ratio
- Max drawdown
- Per-year breakdown
- PnL attribution

## 5) Key Caveats / Limitations
- Wikipedia current-events pages may be edited after the fact; it is a proxy for news and may introduce timing noise.
- LLM outputs can vary across time/accounts; caching is used to improve reproducibility.
- This is a research backtest; further work is recommended for transaction costs, slippage, survivorship bias, and true timestamped news feeds.

## 6) Next Steps
- Replace Wikipedia proxy with timestamped news APIs.
- Add daily mark-to-market equity curve and slippage modeling.
- Expand to walk-forward or cross-validation, and stress tests (crashes, rate shocks).
