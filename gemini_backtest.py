"""
LLM-Guided Regime-Aware Backtester (Event-Driven)

This script backtests a simple long-only rotation strategy that combines:
- Market regime filter (SPY vs 200-day SMA): Bull -> SPY base, Bear -> CASH base
- Technical trigger: RSI oversold + rebound (RSI < 30 and rising vs previous day)
- LLM (Gemini) news filter: decides whether an oversold setup is a "BUY_DIP" or "IGNORE"
- Position management: take-profit / stop-loss / max holding days / RSI>70 exit
- Caching: saves LLM decisions to avoid repeated API calls and improve reproducibility

Disclaimer: This is for research/education. Not investment advice.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests
import yfinance as yf
from bs4 import BeautifulSoup

try:
    import google.generativeai as genai
except Exception:
    genai = None  # Allows running in "no-AI" mode without the package installed.


# -----------------------------
# Configuration
# -----------------------------

@dataclass
class StrategyConfig:
    # Strategy naming (used only for logging)
    strategy_name: str = "V27 Beast & Hibernation"

    # Universe
    base_asset: str = "SPY"
    high_beta: Tuple[str, ...] = ("NVDA", "COIN", "MSTR", "HOOD", "NFLX", "SHOP")
    defensive: Tuple[str, ...] = ("JPM", "RTX", "XOM", "LLY")
    use_defensive: bool = False  # keep False if you want to match V27-style "single bucket" focus

    # Costs / simulation
    commission_rate: float = 0.002  # 0.2%
    initial_cash: float = 100.0
    years: Tuple[int, ...] = (2022, 2023, 2024)

    # Signal / trading rules
    rsi_period: int = 14
    oversold_rsi: float = 30.0
    cooldown_days: int = 3
    max_hold_days: int = 10
    rsi_exit: float = 70.0

    # Position-level exits (different for high-beta vs defensive)
    take_profit_high_beta: float = 0.10
    stop_loss_high_beta: float = -0.05
    take_profit_defensive: float = 0.05
    stop_loss_defensive: float = -0.03

    # Data range for downloads (should cover signal lookback + evaluation window)
    download_start: str = "2021-06-01"
    download_end: str = "2025-01-31"

    # News collection
    wiki_portal_base: str = "https://en.wikipedia.org/wiki/Portal:Current_events"
    keywords: Tuple[str, ...] = (
        "Economy", "Market", "Fed", "Rate", "Tech", "AI", "Nvidia",
        "Crypto", "Bitcoin", "War", "Defense", "Oil",
    )

    # LLM
    model_name: str = "gemini-2.5-flash"
    llm_sleep_sec: float = 1.0
    llm_temperature: float = 0.0

    # Cache
    cache_file: str = "sentiment_cache.json"


MONTHS = (
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
)


# -----------------------------
# Utilities
# -----------------------------

def calculate_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
    rs = gain / loss
    return 100 - (100 / (1 + rs))


def load_cache(path: str) -> Dict[str, dict]:
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {}
    return {}


def save_cache(path: str, cache: Dict[str, dict]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(cache, f, ensure_ascii=False, indent=2)


def get_monthly_news(year: int, month_name: str, keywords: Tuple[str, ...]) -> Dict[str, List[str]]:
    """
    Scrape Wikipedia 'Portal:Current events/<Month>_<Year>' and collect daily headlines
    that match `keywords`. Returns dict: date_str(YYYY-MM-DD) -> list[str]
    """
    url = f"{StrategyConfig().wiki_portal_base}/{month_name}_{year}"
    headers = {"User-Agent": "Mozilla/5.0"}
    try:
        response = requests.get(url, headers=headers, timeout=15)
        response.raise_for_status()
    except Exception:
        return {}

    soup = BeautifulSoup(response.content, "html.parser")
    daily_news: Dict[str, List[str]] = {}
    days = soup.find_all("div", class_="vevent")

    for day in days:
        try:
            date_id = day.get("id")
            if not date_id:
                continue
            dt = datetime.strptime(date_id, "%Y_%B_%d")
            date_str = dt.strftime("%Y-%m-%d")

            headlines: List[str] = []
            for li in day.find_all("li"):
                text = li.get_text().strip()
                if len(text) < 20:
                    continue
                if any(k.lower() in text.lower() for k in keywords):
                    headlines.append(text)

            if headlines:
                # de-dup
                unique = sorted(set(headlines))
                daily_news[date_str] = unique
        except Exception:
            continue

    return daily_news


class LLMNewsFilter:
    def __init__(self, api_key: Optional[str], model_name: str, cache_file: str, temperature: float = 0.0, sleep_sec: float = 1.0):
        self.cache_file = cache_file
        self.cache = load_cache(cache_file)
        self.sleep_sec = sleep_sec
        self.temperature = temperature

        self.enabled = bool(api_key) and (genai is not None)
        self.model = None

        if self.enabled:
            genai.configure(api_key=api_key)
            try:
                self.model = genai.GenerativeModel(model_name)
            except Exception:
                # Fallback for older accounts / model list differences
                self.model = genai.GenerativeModel("gemini-pro")

    def analyze(self, date_str: str, news_list: List[str], ticker: str, regime: str) -> dict:
        """
        Returns {"decision": "BUY_DIP"|"IGNORE", "reason": "..."}
        Uses disk-backed cache for reproducibility and cost control.
        """
        cache_key = f"{date_str}_{ticker}_{regime}"
        if cache_key in self.cache:
            return self.cache[cache_key]

        if not self.enabled or not self.model:
            result = {"decision": "IGNORE", "reason": "LLM disabled (missing GOOGLE_API_KEY or package)."}
            self.cache[cache_key] = result
            save_cache(self.cache_file, self.cache)
            return result

        if not news_list:
            result = {"decision": "IGNORE", "reason": "No news."}
            self.cache[cache_key] = result
            save_cache(self.cache_file, self.cache)
            return result

        news_text = "\n".join([f"- {n}" for n in news_list])

        prompt = f"""
You are a risk-averse trader.

Context:
- Ticker: {ticker}
- Setup: OVERSOLD + early rebound (RSI < 30 and rising)
- Market regime: {regime}  (If BEAR, be extremely cautious)

News headlines:
{news_text}

Task:
Decide whether this is a legitimate "buy the dip" opportunity.
- If BEAR: Only say BUY_DIP if news is unexpectedly positive OR the ticker is defensive.
- If BULL: BUY_DIP can be used for trend pullback opportunities.

Return JSON exactly:
{{"decision": "BUY_DIP" or "IGNORE", "reason": "one concise sentence"}}
""".strip()

        try:
            response = self.model.generate_content(
                prompt,
                generation_config={
                    "response_mime_type": "application/json",
                    "temperature": float(self.temperature),
                },
            )
            result = json.loads(response.text)

            # Basic validation
            if result.get("decision") not in ("BUY_DIP", "IGNORE"):
                result = {"decision": "IGNORE", "reason": "Invalid LLM output schema."}

            self.cache[cache_key] = result
            save_cache(self.cache_file, self.cache)

            time.sleep(self.sleep_sec)
            return result
        except Exception:
            result = {"decision": "IGNORE", "reason": "LLM request failed."}
            self.cache[cache_key] = result
            save_cache(self.cache_file, self.cache)
            return result


def calculate_metrics(daily_values: List[dict]) -> dict:
    if not daily_values:
        return {"total_return": 0.0, "sharpe": 0.0, "mdd": 0.0}

    df = pd.DataFrame(daily_values).copy()
    df["Return"] = df["Value"].pct_change().fillna(0.0)

    total_return = (df["Value"].iloc[-1] / df["Value"].iloc[0]) - 1.0
    mean_ret = df["Return"].mean()
    std_ret = df["Return"].std()

    sharpe = 0.0 if std_ret == 0 else (mean_ret / std_ret) * np.sqrt(252)

    df["Peak"] = df["Value"].cummax()
    df["Drawdown"] = (df["Value"] - df["Peak"]) / df["Peak"]
    mdd = float(df["Drawdown"].min())

    return {"total_return": float(total_return), "sharpe": float(sharpe), "mdd": float(mdd)}


# -----------------------------
# Backtest Engine
# -----------------------------

@dataclass
class Portfolio:
    holding: str = "CASH"          # "CASH" or ticker
    shares: float = 0.0
    cash: float = 100.0
    entry_price: float = 0.0
    entry_date: Optional[pd.Timestamp] = None
    hold_days: int = 0
    trade_log: List[dict] = None
    daily_history: List[dict] = None

    def __post_init__(self):
        if self.trade_log is None:
            self.trade_log = []
        if self.daily_history is None:
            self.daily_history = []


def prepare_market_data(tickers: List[str], cfg: StrategyConfig) -> Dict[str, pd.DataFrame]:
    print("📉 Downloading market data...")
    data = yf.download(
        tickers,
        start=cfg.download_start,
        end=cfg.download_end,
        progress=False,
        group_by="ticker",
        auto_adjust=True,
        threads=True,
    )

    market_data: Dict[str, pd.DataFrame] = {}
    for t in tickers:
        try:
            df = data.copy() if len(tickers) == 1 else data[t].copy()
            df.index = pd.to_datetime(df.index).tz_localize(None)
            df["RSI"] = calculate_rsi(df["Close"], cfg.rsi_period)
            df["Prev_RSI"] = df["RSI"].shift(1)
            if t == cfg.base_asset:
                df["SMA_200"] = df["Close"].rolling(window=200).mean()
            market_data[t] = df
        except Exception:
            continue

    print("✅ Done.\n")
    return market_data


def get_regime(spy_df: pd.DataFrame, asof: datetime) -> Tuple[bool, str]:
    """
    Returns (is_bull, label)
    """
    spy_check = spy_df[spy_df.index <= asof]
    if spy_check.empty:
        return True, "BULL"

    row = spy_check.iloc[-1]
    close = float(row["Close"])
    sma200 = float(row["SMA_200"]) if not pd.isna(row["SMA_200"]) else float("nan")

    if np.isnan(sma200):
        return True, "BULL"

    is_bull = close > sma200
    return is_bull, ("BULL" if is_bull else "BEAR")


def value_portfolio(p: Portfolio, market_data: Dict[str, pd.DataFrame], mark_date: pd.Timestamp) -> float:
    if p.holding == "CASH":
        return float(p.cash)
    df = market_data.get(p.holding)
    if df is None:
        return float(p.cash)
    row = df[df.index <= mark_date]
    if row.empty:
        return float(p.cash)
    close = float(row.iloc[-1]["Close"])
    return float(p.shares * close)


def run_backtest(cfg: StrategyConfig, no_ai: bool = False) -> None:
    # Universe
    targets = list(cfg.high_beta) + (list(cfg.defensive) if cfg.use_defensive else [])
    all_tickers = [cfg.base_asset] + targets

    # Data
    market_data = prepare_market_data(all_tickers, cfg)
    if cfg.base_asset not in market_data:
        raise RuntimeError("SPY market data missing. Check your internet connection or ticker list.")

    # LLM
    api_key = None if no_ai else os.environ.get("GOOGLE_API_KEY", "").strip() or None
    llm = LLMNewsFilter(
        api_key=api_key,
        model_name=cfg.model_name,
        cache_file=cfg.cache_file,
        temperature=cfg.llm_temperature,
        sleep_sec=cfg.llm_sleep_sec,
    )

    # Portfolio initialization
    p = Portfolio(holding="CASH", shares=0.0, cash=cfg.initial_cash)

    print(f"🚀 {cfg.strategy_name} (Fee: {cfg.commission_rate*100:.1f}%)")
    print("ℹ️ Regime rule: BEAR (SPY < 200D SMA) -> CASH base | BULL -> SPY base")
    if not llm.enabled:
        print("⚠️ LLM disabled. Set GOOGLE_API_KEY and install google-generativeai to enable news filtering.")
    print()

    spy_df = market_data[cfg.base_asset]

    # Iterate by month using Wikipedia portal data
    for year in cfg.years:
        print(f"=== {year} Year ===")
        for month in MONTHS:
            print(f"{month[:3]}..", end=" ", flush=True)

            news_data = get_monthly_news(year, month, cfg.keywords)
            if not news_data:
                continue

            for date_str in sorted(news_data.keys()):
                try:
                    news_date = datetime.strptime(date_str, "%Y-%m-%d")
                    decision_day = news_date + timedelta(days=1)

                    # Regime decided as-of the news day (end-of-day close)
                    is_bull, regime = get_regime(spy_df, news_date)
                    base = cfg.base_asset if is_bull else "CASH"

                    # Find next trading day from base_asset calendar
                    spy_future = spy_df[spy_df.index >= decision_day]
                    if spy_future.empty:
                        continue
                    trade_date: pd.Timestamp = spy_future.index[0]

                    # Ensure we hold the correct base (SPY shares in bull, cash in bear)
                    if p.holding == "CASH" and base == cfg.base_asset:
                        # Buy SPY at open
                        spy_open = float(spy_df.loc[trade_date]["Open"])
                        spend = p.cash * (1.0 - cfg.commission_rate)
                        p.shares = spend / spy_open
                        p.entry_price = spy_open
                        p.entry_date = trade_date
                        p.holding = cfg.base_asset
                        p.hold_days = 0

                    elif p.holding == cfg.base_asset and base == "CASH":
                        # Sell SPY at open to go to cash
                        spy_open = float(spy_df.loc[trade_date]["Open"])
                        proceeds = p.shares * spy_open * (1.0 - cfg.commission_rate)
                        pnl = proceeds - (p.shares * p.entry_price)
                        p.trade_log.append({"Ticker": cfg.base_asset, "PnL": pnl, "Year": year})
                        p.cash = proceeds
                        p.shares = 0.0
                        p.entry_price = 0.0
                        p.entry_date = None
                        p.holding = "CASH"
                        p.hold_days = 0

                    # If we're in base state, optionally scan for a dip-buy
                    target_stock: Optional[str] = None
                    if p.holding in ("CASH", cfg.base_asset):
                        p.hold_days += 1
                        if p.hold_days >= cfg.cooldown_days:
                            for stock in targets:
                                stock_df = market_data.get(stock)
                                if stock_df is None:
                                    continue
                                past = stock_df[stock_df.index <= news_date]
                                if past.empty:
                                    continue

                                rsi = float(past.iloc[-1]["RSI"])
                                prev = float(past.iloc[-1]["Prev_RSI"])
                                if np.isnan(rsi) or np.isnan(prev):
                                    continue

                                # Oversold & rebound
                                if rsi < cfg.oversold_rsi and rsi > prev:
                                    res = llm.analyze(date_str, news_data[date_str], stock, regime)
                                    if res.get("decision") == "BUY_DIP":
                                        target_stock = stock
                                        break

                    # Enter target position (from base)
                    if target_stock:
                        # Sell base if needed
                        if p.holding == cfg.base_asset:
                            base_open = float(spy_df.loc[trade_date]["Open"])
                            proceeds = p.shares * base_open * (1.0 - cfg.commission_rate)
                            pnl = proceeds - (p.shares * p.entry_price)
                            p.trade_log.append({"Ticker": cfg.base_asset, "PnL": pnl, "Year": year})
                            p.cash = proceeds
                            p.shares = 0.0

                        # Buy target at open
                        tgt_df = market_data[target_stock]
                        tgt_open = float(tgt_df.loc[trade_date]["Open"])
                        spend = p.cash * (1.0 - cfg.commission_rate)
                        p.shares = spend / tgt_open
                        p.entry_price = tgt_open
                        p.entry_date = trade_date
                        p.holding = target_stock
                        p.cash = 0.0
                        p.hold_days = 0

                    # Exit logic if holding a target stock
                    if p.holding not in ("CASH", cfg.base_asset):
                        hold_df = market_data[p.holding]
                        past = hold_df[hold_df.index <= trade_date]
                        if not past.empty and p.entry_date is not None:
                            curr_close = float(past.iloc[-1]["Close"])
                            curr_rsi = float(past.iloc[-1]["RSI"])
                            days_held = int((trade_date - p.entry_date).days)
                            price_change = (curr_close - p.entry_price) / p.entry_price if p.entry_price else 0.0

                            is_hb = p.holding in cfg.high_beta
                            take_profit = cfg.take_profit_high_beta if is_hb else cfg.take_profit_defensive
                            stop_loss = cfg.stop_loss_high_beta if is_hb else cfg.stop_loss_defensive

                            if (curr_rsi > cfg.rsi_exit) or (days_held > cfg.max_hold_days) or (price_change > take_profit) or (price_change < stop_loss):
                                # Sell at open
                                open_px = float(hold_df.loc[trade_date]["Open"])
                                proceeds = p.shares * open_px * (1.0 - cfg.commission_rate)
                                pnl = proceeds - (p.shares * p.entry_price)
                                p.trade_log.append({"Ticker": p.holding, "PnL": pnl, "Year": year})

                                # Return to base (based on current regime)
                                p.cash = proceeds
                                p.shares = 0.0
                                p.entry_price = 0.0
                                p.entry_date = None
                                p.holding = "CASH"
                                p.hold_days = 0

                                if base == cfg.base_asset:
                                    spy_open = float(spy_df.loc[trade_date]["Open"])
                                    spend = p.cash * (1.0 - cfg.commission_rate)
                                    p.shares = spend / spy_open
                                    p.entry_price = spy_open
                                    p.entry_date = trade_date
                                    p.holding = cfg.base_asset
                                    p.cash = 0.0

                    # Mark-to-market (event-driven sampling, same style as original)
                    val = value_portfolio(p, market_data, trade_date)
                    p.daily_history.append({"Date": trade_date, "Value": val, "Year": year})

                except Exception:
                    continue

        print("Done.")

    if not p.daily_history:
        print("No history collected.")
        return

    metrics = calculate_metrics(p.daily_history)
    final_value = p.daily_history[-1]["Value"]

    print("\n" + "=" * 60)
    print(f"🏆 {cfg.strategy_name} Performance ({cfg.years[0]}-{cfg.years[-1]})")
    print("=" * 60)
    print(f"💰 Final Balance : ${final_value:.2f}")
    print(f"📈 Total Return  : {metrics['total_return']*100:.2f}%")
    print(f"📊 Sharpe Ratio  : {metrics['sharpe']:.2f}")
    print(f"📉 Max Drawdown  : {metrics['mdd']*100:.2f}%")
    print("-" * 60)

    # Per-year metrics
    hist = pd.DataFrame(p.daily_history)
    print("\n📅 Performance by Year")
    print(f"{'Year':<6} | {'Return':<10} | {'Sharpe':<8} | {'MDD':<8}")
    print("-" * 40)
    for y in cfg.years:
        y_data = hist[hist["Year"] == y]
        if not y_data.empty:
            m = calculate_metrics(y_data.to_dict("records"))
            print(f"{y:<6} | {m['total_return']*100:>7.2f}% | {m['sharpe']:>8.2f} | {m['mdd']*100:>7.2f}%")

    # Attribution
    logs = pd.DataFrame(p.trade_log)
    if not logs.empty:
        attribution = (
            logs.groupby("Ticker")
            .agg(PnL=("PnL", "sum"), Trades=("PnL", "count"))
            .sort_values(by="PnL", ascending=False)
        )
        print("\n📊 PnL Attribution by Ticker")
        print(attribution.to_string())

    # Save artifacts
    out_logs = "trade_log.csv"
    out_hist = "equity_history.csv"
    pd.DataFrame(p.trade_log).to_csv(out_logs, index=False)
    pd.DataFrame(p.daily_history).to_csv(out_hist, index=False)
    print(f"\nSaved: {out_logs}, {out_hist}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--no_ai", action="store_true", help="Disable Gemini and run without LLM filtering.")
    parser.add_argument("--cache_file", default=None, help="Override cache file (default: sentiment_cache.json).")
    parser.add_argument("--commission", type=float, default=None, help="Commission rate (e.g., 0.002 for 0.2%).")
    parser.add_argument("--initial_cash", type=float, default=None)
    parser.add_argument("--strategy_name", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = StrategyConfig()

    if args.cache_file:
        cfg.cache_file = args.cache_file
    if args.commission is not None:
        cfg.commission_rate = float(args.commission)
    if args.initial_cash is not None:
        cfg.initial_cash = float(args.initial_cash)
    if args.strategy_name:
        cfg.strategy_name = args.strategy_name

    run_backtest(cfg, no_ai=args.no_ai)


if __name__ == "__main__":
    main()
