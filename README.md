# LLM Regime Backtester (Gemini + RSI + SPY 200D SMA)

A lightweight research repo that demonstrates **how to fuse an LLM-based news filter into a classical technical/regime strategy**.

Core idea:
- Use **SPY vs 200-day SMA** to determine market regime (Bull/Bear).
- In Bull, keep a **SPY base position**. In Bear, keep a **cash base**.
- Scan for **RSI oversold + rebound** setups.
- Ask **Gemini** to classify whether the news context supports buying the dip.
- Apply **risk controls** (fees, take-profit, stop-loss, max holding days, RSI exit).

> ⚠️ Educational/research use only. Not investment advice.

---

## Performance Snapshot (Example Run)

Strategy version: **V27 “Beast & Hibernation”**  
Assumptions: **0.2% fee per trade**, initial capital **$100**, years **2022–2024**.

**Aggregate (2022–2024)**
- Final Balance: **$552.05**
- Total Return: **+452.05%**
- Sharpe Ratio: **1.26**
- Max Drawdown: **-33.43%**

**By Year**
| Year | Return | Sharpe | Max Drawdown |
|---:|---:|---:|---:|
| 2022 | 29.40% | 0.65 | -33.43% |
| 2023 | 148.09% | 1.92 | -15.88% |
| 2024 | 71.96% | 1.28 | -18.20% |

**PnL Attribution (2022–2024)**
- Top contributors: **MSTR (+232)**, **COIN (+185)**, **NVDA (+166)**  
- Largest detractors: **SHOP (-71)**, **SPY (-25)**

> Note: Metrics reflect the current implementation (event-driven marking, Wikipedia Current Events proxy for news, and LLM decision caching). For strict auditability, pin package versions and preserve the cache file used in the run.

---

## Quickstart

### 1) Install
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2) Set the API key (recommended via env var)
```bash
export GOOGLE_API_KEY="YOUR_KEY_HERE"
```

### 3) Run
```bash
python gemini_backtest.py
```

If you want to run without Gemini:
```bash
python gemini_backtest.py --no_ai
```

Outputs:
- Terminal performance summary
- `trade_log.csv`
- `equity_history.csv`
- `sentiment_cache.json` (LLM decision cache; ignored by git)

## Strategy Summary

### Signals
- **Regime**: SPY close > SMA(200) => Bull; otherwise Bear
- **Entry trigger**: RSI < 30 and RSI rising vs previous day (oversold rebound)
- **LLM filter**: Gemini returns JSON `{decision: BUY_DIP|IGNORE, reason: ...}`

### Risk/Exit
- take-profit / stop-loss (high-beta vs defensive thresholds)
- max holding days
- RSI exit (RSI > 70)

## Reproducibility Notes
- LLM outputs are cached in `sentiment_cache.json`.
- For matchable runs, keep the same cache file and pin package versions.
- News is scraped from Wikipedia (proxy), which may change over time.

## Repository Structure
- `gemini_backtest.py` — main backtest script
- `requirements.txt` — dependencies
- `REPORT.md` — company submission template
- `.env.example` — API key template (do not commit `.env`)
- `sentiment_cache.json` — generated runtime cache (gitignored)

## Security
**Do not commit API keys.** Use environment variables and rotate any keys that were ever stored in code or pushed to a remote.

## License
MIT License (see `LICENSE`).
