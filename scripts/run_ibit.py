#!/usr/bin/env python3
"""TradingAgents analysis for IBIT (iShares Bitcoin Trust ETF)."""

import os
import sys
import logging
from pathlib import Path

# Load .env manually
env_path = Path(__file__).parent / ".env"
if env_path.exists():
    for line in env_path.read_text().strip().splitlines():
        if line.strip() and not line.startswith("#"):
            k, _, v = line.partition("=")
            os.environ.setdefault(k.strip(), v.strip())

TICKER = "IBIT"
DATE = "2026-07-16"

print("=" * 70)
print(f"TRADINGAGENTS -- {TICKER} ANALYSIS")
print("=" * 70)
for key in ["DEEPSEEK_API_KEY", "FRED_API_KEY", "ALPHA_VANTAGE_API_KEY"]:
    print(f"{key}: {'OK' if os.environ.get(key) else 'MISSING'}")

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")

from tradingagents.graph.trading_graph import TradingAgentsGraph
from tradingagents.default_config import DEFAULT_CONFIG

config = DEFAULT_CONFIG.copy()
config["llm_provider"] = "deepseek"
config["deep_think_llm"] = "deepseek-v4-flash"
config["quick_think_llm"] = "deepseek-v4-flash"
config["max_debate_rounds"] = 1
config["max_risk_discuss_rounds"] = 1
config["news_article_limit"] = 5
config["global_news_article_limit"] = 3
config["output_language"] = "English"
config["temperature"] = 0.3
config["data_vendors"] = {
    "core_stock_apis": "yfinance",
    "technical_indicators": "yfinance",
    "fundamental_data": "yfinance",
    "news_data": "yfinance",
    "macro_data": "fred",
    "prediction_markets": "polymarket",
}

ticker = TICKER
trade_date = DATE

print(f"\nTicker:     {ticker}")
print(f"Date:       {trade_date}")
print(f"Asset type: stock")
print()

ta = TradingAgentsGraph(debug=True, config=config)
print("OK Graph initialized\n")

try:
    final_state, signal = ta.propagate(ticker, trade_date, asset_type="stock")

    print("\n" + "=" * 70)
    print("RESULTS")
    print("=" * 70)
    print(f"\nSIGNAL: {signal}")
    print(f"Final decision: {final_state.get('final_trade_decision', 'N/A')}")
    print(f"\nMarket report (first 500 chars):")
    print(final_state.get("market_report", "N/A")[:500])
    print(f"\nNews/macro report (first 500 chars):")
    print(final_state.get("news_report", "N/A")[:500])
    print(f"\nSentiment report (first 500 chars):")
    print(final_state.get("sentiment_report", "N/A")[:500])
    if final_state.get("fundamentals_report"):
        print(f"\nFundamentals (first 500 chars):")
        print(final_state["fundamentals_report"][:500])

    debate = final_state.get("investment_debate_state", {})
    print(f"\nBull researcher:")
    print(debate.get("bull_history", "N/A")[:500])
    print(f"\nBear researcher:")
    print(debate.get("bear_history", "N/A")[:500])
    print(f"\nResearch manager:")
    print(debate.get("judge_decision", "N/A")[:500])

    risk = final_state.get("risk_debate_state", {})
    print(f"\nRisk manager decision:")
    print(risk.get("judge_decision", "N/A")[:500])

    report_path = ta.save_reports(final_state, ticker)
    print(f"\nReports saved to: {report_path}")

except Exception as e:
    print(f"\nERROR: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)
