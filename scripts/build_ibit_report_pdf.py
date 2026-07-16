#!/usr/bin/env python3
"""Generate a clean PDF report from TradingAgents IBIT analysis."""

import os
import re
import json
from pathlib import Path
from datetime import datetime, timedelta

import yfinance as yf
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch
from fpdf import FPDF

def sanitize(text):
    """Replace Unicode chars that latin-1 can't handle."""
    replacements = {
        '\u2014': '-',  # em dash
        '\u2013': '-',  # en dash
        '\u2018': "'",  # left single quote
        '\u2019': "'",  # right single quote
        '\u201c': '"',  # left double quote
        '\u201d': '"',  # right double quote
        '\u2022': '*',  # bullet
        '\u2026': '...', # ellipsis
        '\u00a0': ' ',  # non-breaking space
        '\u2190': '<-', # left arrow
        '\u2192': '->', # right arrow
        '\u2191': '^',  # up arrow
        '\u2193': 'v',  # down arrow
    }
    for old, new in replacements.items():
        text = text.replace(old, new)
    return text

# Config
TICKER = "IBIT"
ASSET_NAME = "iShares Bitcoin Trust ETF"
TRADE_DATE = "2026-07-15"
ANALYSIS_DATE = "2026-07-16"

OUTPUT_DIR = Path.home() / "TradingAgents-output" / "ibit"
CHART_DIR = OUTPUT_DIR / "charts"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
CHART_DIR.mkdir(parents=True, exist_ok=True)

# ============================================================
# 1. FETCH MARKET DATA FOR CHARTS
# ============================================================
print("Fetching IBIT data...")
ibit = yf.Ticker(TICKER)
hist = ibit.history(period="6mo")
hist.index = hist.index.tz_localize(None)

# Window around the analysis date
chart_data = hist.loc[:TRADE_DATE].tail(120)
close = chart_data['Close']
high = chart_data['High']
low = chart_data['Low']
volume = chart_data['Volume']

# Technical indicators
def ema(data, period):
    return data.ewm(span=period, adjust=False).mean()

def sma(data, period):
    return data.rolling(window=period).mean()

chart_data['EMA_10'] = ema(close, 10)
chart_data['SMA_50'] = sma(close, 50)
chart_data['SMA_200'] = sma(close, 200)

# MACD
chart_data['MACD'] = ema(close, 12) - ema(close, 26)
chart_data['MACD_signal'] = ema(chart_data['MACD'], 9)
chart_data['MACD_hist'] = chart_data['MACD'] - chart_data['MACD_signal']

# RSI
delta = close.diff()
gain = delta.where(delta > 0, 0).rolling(14).mean()
loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
rs = gain / loss
chart_data['RSI'] = 100 - (100 / (1 + rs))

# Bollinger Bands
chart_data['BB_mid'] = sma(close, 20)
bb_std = close.rolling(20).std()
chart_data['BB_upper'] = chart_data['BB_mid'] + 2 * bb_std
chart_data['BB_lower'] = chart_data['BB_mid'] - 2 * bb_std

# ATR
tr = np.maximum(
    high - low,
    np.maximum(
        abs(high - close.shift()),
        abs(low - close.shift())
    )
)
chart_data['ATR'] = tr.rolling(14).mean()

dates = chart_data.index

# ============================================================
# 2. GENERATE CHARTS (dark theme)
# ============================================================
plt.style.use('dark_background')
BG = '#1a1a2e'
GRID = '#2a2a4e'
TEXT_C = '#e0e0e0'
GREEN = '#00c853'
RED = '#ff1744'
YELLOW = '#ffd600'
ORANGE = '#ff9100'

def style_ax(ax, title=''):
    ax.set_facecolor(BG)
    ax.grid(True, color=GRID, alpha=0.5, linewidth=0.5)
    ax.tick_params(colors=TEXT_C, labelsize=8)
    ax.spines['bottom'].set_color(GRID)
    ax.spines['top'].set_color(GRID)
    ax.spines['left'].set_color(GRID)
    ax.spines['right'].set_color(GRID)
    ax.set_title(title, color=TEXT_C, fontsize=11, fontweight='bold', pad=8)
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %d'))
    ax.xaxis.set_major_locator(mdates.WeekdayLocator(interval=2))
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=30, ha='right', fontsize=7)

print("Generating charts...")

# --- Chart 1: Price + Moving Averages ---
fig, ax = plt.subplots(figsize=(10, 4.5))
fig.patch.set_facecolor(BG)
style_ax(ax, 'IBIT Price with Moving Averages')

ax.fill_between(dates, close, alpha=0.08, color=GREEN)
ax.plot(dates, close, color='#64ffda', linewidth=1.5, label='Close')
ax.plot(dates, chart_data['EMA_10'], color=YELLOW, linewidth=1, alpha=0.9, label='10 EMA')
ax.plot(dates, chart_data['SMA_50'], color=ORANGE, linewidth=1, alpha=0.9, label='50 SMA')
ax.plot(dates, chart_data['SMA_200'], color=RED, linewidth=1.5, alpha=0.9, label='200 SMA')
ax.axvline(x=pd.Timestamp(TRADE_DATE), color='#ffffff', linestyle='--', alpha=0.3, linewidth=0.8)
# Key levels
ax.axhline(y=71.82, color='#ffd600', linestyle=':', alpha=0.4, linewidth=0.6)
ax.axhline(y=32.84, color='#ff1744', linestyle=':', alpha=0.4, linewidth=0.6)

ax.legend(loc='upper left', facecolor=BG, edgecolor=GRID, labelcolor=TEXT_C, fontsize=7)
ax.set_ylabel('Price (USD)', color=TEXT_C, fontsize=8)
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f'${x:,.0f}'))
plt.tight_layout()
fig.savefig(CHART_DIR / 'price_mas.png', dpi=150, bbox_inches='tight', facecolor=BG)
plt.close()

# --- Chart 2: MACD ---
fig, ax = plt.subplots(figsize=(10, 3))
fig.patch.set_facecolor(BG)
style_ax(ax, 'MACD (12, 26, 9)')

ax.plot(dates, chart_data['MACD'], color='#64ffda', linewidth=1.2, label='MACD')
ax.plot(dates, chart_data['MACD_signal'], color=ORANGE, linewidth=1.2, label='Signal')
colors = [GREEN if v >= 0 else RED for v in chart_data['MACD_hist']]
ax.bar(dates, chart_data['MACD_hist'], color=colors, alpha=0.6, width=1.5, label='Histogram')
ax.axhline(y=0, color=GRID, linewidth=0.8)
ax.axvline(x=pd.Timestamp(TRADE_DATE), color='#ffffff', linestyle='--', alpha=0.3, linewidth=0.8)
ax.legend(loc='upper left', facecolor=BG, edgecolor=GRID, labelcolor=TEXT_C, fontsize=7)
plt.tight_layout()
fig.savefig(CHART_DIR / 'macd.png', dpi=150, bbox_inches='tight', facecolor=BG)
plt.close()

# --- Chart 3: RSI ---
fig, ax = plt.subplots(figsize=(10, 2.5))
fig.patch.set_facecolor(BG)
style_ax(ax, 'RSI (14)')

ax.plot(dates, chart_data['RSI'], color='#64ffda', linewidth=1.5)
ax.axhline(y=70, color=RED, linestyle='--', alpha=0.5, linewidth=0.8)
ax.axhline(y=30, color=GREEN, linestyle='--', alpha=0.5, linewidth=0.8)
ax.axhline(y=50, color=GRID, linestyle='-', alpha=0.3, linewidth=0.5)
ax.axvline(x=pd.Timestamp(TRADE_DATE), color='#ffffff', linestyle='--', alpha=0.3, linewidth=0.8)
ax.fill_between(dates, 70, 30, alpha=0.05, color='#ffffff')
ax.set_ylim(0, 100)
ax.set_ylabel('RSI', color=TEXT_C, fontsize=8)
plt.tight_layout()
fig.savefig(CHART_DIR / 'rsi.png', dpi=150, bbox_inches='tight', facecolor=BG)
plt.close()

# --- Chart 4: Bollinger Bands ---
fig, ax = plt.subplots(figsize=(10, 3))
fig.patch.set_facecolor(BG)
style_ax(ax, 'Bollinger Bands (20, 2s)')

ax.fill_between(dates, chart_data['BB_upper'], chart_data['BB_lower'], alpha=0.1, color='#64ffda')
ax.plot(dates, chart_data['BB_upper'], color=GRID, linewidth=0.8, alpha=0.7)
ax.plot(dates, chart_data['BB_mid'], color=YELLOW, linewidth=1, alpha=0.7, label='20 SMA')
ax.plot(dates, chart_data['BB_lower'], color=GRID, linewidth=0.8, alpha=0.7)
ax.plot(dates, close, color='#64ffda', linewidth=1.5, label='Close')
ax.axvline(x=pd.Timestamp(TRADE_DATE), color='#ffffff', linestyle='--', alpha=0.3, linewidth=0.8)
ax.legend(loc='upper left', facecolor=BG, edgecolor=GRID, labelcolor=TEXT_C, fontsize=7)
ax.set_ylabel('Price (USD)', color=TEXT_C, fontsize=8)
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f'${x:,.0f}'))
plt.tight_layout()
fig.savefig(CHART_DIR / 'bollinger.png', dpi=150, bbox_inches='tight', facecolor=BG)
plt.close()

# --- Chart 5: Volume ---
fig, ax = plt.subplots(figsize=(10, 2))
fig.patch.set_facecolor(BG)
style_ax(ax, 'Trading Volume')

vol_colors = [GREEN if close.iloc[i] >= close.iloc[i-1] else RED for i in range(1, len(close))]
vol_colors.insert(0, GREEN)
ax.bar(dates, volume, color=vol_colors, alpha=0.5, width=1.5)
ax.axvline(x=pd.Timestamp(TRADE_DATE), color='#ffffff', linestyle='--', alpha=0.3, linewidth=0.8)
ax.set_ylabel('Volume', color=TEXT_C, fontsize=8)
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f'{x:.0f}M'))
plt.tight_layout()
fig.savefig(CHART_DIR / 'volume.png', dpi=150, bbox_inches='tight', facecolor=BG)
plt.close()

# --- Chart 6: ATR ---
fig, ax = plt.subplots(figsize=(10, 2))
fig.patch.set_facecolor(BG)
style_ax(ax, 'Average True Range (14)')
ax.fill_between(dates, chart_data['ATR'], alpha=0.3, color=ORANGE)
ax.plot(dates, chart_data['ATR'], color=ORANGE, linewidth=1.5)
ax.axvline(x=pd.Timestamp(TRADE_DATE), color='#ffffff', linestyle='--', alpha=0.3, linewidth=0.8)
ax.set_ylabel('ATR', color=TEXT_C, fontsize=8)
plt.tight_layout()
fig.savefig(CHART_DIR / 'atr.png', dpi=150, bbox_inches='tight', facecolor=BG)
plt.close()

print("Charts saved.")

# ============================================================
# 3. BUILD PDF
# ============================================================
print("Building PDF...")

class ReportPDF(FPDF):
    def header(self):
        if self.page_no() > 1:
            self.set_font('Helvetica', 'I', 7)
            self.set_text_color(120, 120, 120)
            self.cell(0, 5, sanitize(f'TradingAgents Analysis - {TICKER} | {ANALYSIS_DATE}'), align='C')
            self.ln(8)

    def footer(self):
        self.set_y(-15)
        self.set_font('Helvetica', 'I', 7)
        self.set_text_color(120, 120, 120)
        self.cell(0, 10, f'Page {self.page_no()}/{{nb}}', align='C')

    def section_title(self, title):
        self.set_font('Helvetica', 'B', 14)
        self.set_text_color(0, 150, 100)
        self.cell(0, 10, sanitize(title))
        self.ln(3)
        self.set_draw_color(0, 150, 100)
        self.set_line_width(0.5)
        y = self.get_y()
        self.line(self.l_margin, y, self.w - self.r_margin, y)
        self.ln(6)

    def sub_title(self, title):
        self.set_font('Helvetica', 'B', 11)
        self.set_text_color(0, 180, 130)
        self.cell(0, 8, sanitize(title))
        self.ln(6)

    def body_text(self, text):
        self.set_font('Helvetica', '', 9)
        self.set_text_color(50, 50, 50)
        self.multi_cell(0, 4.5, sanitize(text))
        self.ln(2)

    def key_val(self, key, val):
        self.set_font('Helvetica', 'B', 9)
        self.set_text_color(60, 60, 60)
        self.cell(55, 5, sanitize(key))
        self.set_font('Helvetica', '', 9)
        self.set_text_color(40, 40, 40)
        self.cell(0, 5, sanitize(val))
        self.ln(5)

    def add_chart(self, path, w=175):
        if path.exists():
            self.image(str(path), x=self.l_margin + (self.w - self.l_margin - self.r_margin - w) / 2, w=w)
            self.ln(3)

    def verdict_box(self, verdict_text):
        self.set_fill_color(230, 248, 230)
        self.set_draw_color(0, 150, 100)
        y_before = self.get_y()
        x = self.l_margin
        w = self.w - self.l_margin - self.r_margin
        clean = sanitize(verdict_text)
        self.set_font('Helvetica', '', 8.5)
        lines = self.multi_cell(w, 4, clean, dry_run=True, output="LINES")
        h = len(lines) * 4 + 10
        y = y_before
        self.rect(x, y, w, h, style='DF')
        self.set_xy(x + 3, y + 2)
        self.set_font('Helvetica', 'B', 10)
        self.set_text_color(0, 100, 50)
        self.cell(w - 6, 6, sanitize('Portfolio Manager - Final Decision'))
        self.ln(8)
        self.set_x(x + 3)
        self.set_font('Helvetica', '', 8.5)
        self.set_text_color(40, 40, 40)
        self.multi_cell(w - 6, 4, sanitize(verdict_text))
        self.ln(5)


pdf = ReportPDF()
pdf.alias_nb_pages()
pdf.set_auto_page_break(auto=True, margin=20)

# ---- COVER PAGE ----
pdf.add_page()
pdf.ln(40)

pdf.set_font('Helvetica', 'B', 28)
pdf.set_text_color(0, 120, 80)
pdf.cell(0, 15, TICKER, align='C')
pdf.ln(14)

pdf.set_font('Helvetica', '', 14)
pdf.set_text_color(80, 80, 80)
pdf.cell(0, 8, sanitize('Multi-Agent Trading Analysis Report'), align='C')
pdf.ln(6)

pdf.set_font('Helvetica', '', 10)
pdf.set_text_color(100, 100, 100)
pdf.cell(0, 6, sanitize(ASSET_NAME), align='C')
pdf.ln(10)

# Divider
pdf.set_draw_color(0, 150, 100)
pdf.set_line_width(0.5)
pdf.line(60, pdf.get_y(), pdf.w - 60, pdf.get_y())
pdf.ln(8)

# Key details
pdf.set_font('Helvetica', '', 10)
pdf.set_text_color(100, 100, 100)
details = [
    ('Ticker:', 'IBIT (iShares Bitcoin Trust ETF)'),
    ('Exchange:', 'Nasdaq (NGM)'),
    ('Analysis Date:', 'July 16, 2026'),
    ('Last Trading Date:', 'July 15, 2026'),
    ('Close Price:', '$36.81'),
    ('Signal:', 'UNDERWEIGHT'),
    ('Action:', 'Reduce 20-25%, Stop-Loss $33.00'),
    ('Price Target:', '$44.00'),
    ('Framework:', 'TradingAgents v0.3.1 (Multi-Agent LLM)'),
    ('LLM Provider:', 'DeepSeek V4 Flash'),
    ('Data Sources:', 'Yahoo Finance, FRED, Polymarket, StockTwits'),
    ('Macro:', 'Fed 3.63%, 10Y 4.58%, CPI Stable'),
]
for k, v in details:
    pdf.set_font('Helvetica', 'B', 10)
    pdf.set_text_color(60, 60, 60)
    pdf.cell(42, 7, sanitize(k), align='R')
    pdf.set_font('Helvetica', '', 10)
    pdf.set_text_color(80, 80, 80)
    pdf.cell(0, 7, sanitize(v))
    pdf.ln(7)

pdf.ln(15)
pdf.set_font('Helvetica', 'I', 9)
pdf.set_text_color(120, 120, 120)
pdf.cell(0, 5, sanitize('Generated by TradingAgents - Multi-Agent LLM Financial Trading Framework'), align='C')
pdf.ln(5)
pdf.cell(0, 5, 'github.com/TauricResearch/TradingAgents', align='C')

# ---- PAGE 2: EXECUTIVE SUMMARY + KEY METRICS ----
pdf.add_page()
pdf.section_title('Executive Summary')

exec_summary = sanitize("""IBIT (iShares Bitcoin Trust ETF) closed at $36.81 on July 15, 2026, at a critical technical 
inflection point. The ETF tracks Bitcoin and sits within a deeply entrenched bearish structure: price is 21.3% 
below the 200 SMA ($46.74) and 5.7% below the 50 SMA ($39.04) in a death cross configuration. However, 
short-term momentum has improved dramatically -- RSI recovered from 18.6 to 52.1 in six weeks, MACD 
produced its first bullish crossover since February, and ETF inflows reversed an eight-week outflow streak 
with $282M in net inflows last week. The portfolio manager rated the asset Underweight, recommending a 
20-25% reduction into strength with a hard stop-loss at $33.00. The re-entry trigger is a confirmed 
breakout above $39.04 (50 SMA) on volume exceeding 60M shares.""")

pdf.body_text(exec_summary)
pdf.ln(3)

pdf.sub_title('Key Market Metrics')
metrics = [
    ('Close Price:', '$36.81', '52-Week High:', '$71.82'),
    ('52-Week Low:', '$32.84', '50 SMA:', '$39.04'),
    ('200 SMA:', '$46.74', '10 EMA:', '$35.83'),
    ('RSI (14):', '52.14', 'MACD Hist:', '+0.47 (rising)'),
    ('Bollinger Upper:', '$37.72', 'Bollinger Mid:', '$35.33'),
    ('Bollinger Lower:', '$32.95', 'ATR (14):', '1.22'),
    ('Fed Funds:', '3.63%', '10Y Treasury:', '4.58%'),
    ('Yield Curve:', '+0.42%', 'Unemployment:', '4.2%'),
    ('Polymarket:', '82% no rate cuts', 'Recession Prob:', '10%'),
]
for r1, r2, r3, r4 in metrics:
    pdf.set_font('Helvetica', 'B', 8.5)
    pdf.set_text_color(60, 60, 60)
    pdf.cell(28, 5, sanitize(r1))
    pdf.set_font('Helvetica', '', 8.5)
    pdf.set_text_color(40, 40, 40)
    pdf.cell(42, 5, sanitize(r2))
    pdf.set_font('Helvetica', 'B', 8.5)
    pdf.set_text_color(60, 60, 60)
    pdf.cell(28, 5, sanitize(r3))
    pdf.set_font('Helvetica', '', 8.5)
    pdf.set_text_color(40, 40, 40)
    pdf.cell(0, 5, sanitize(r4))
    pdf.ln(5.5)

pdf.ln(2)
pdf.add_chart(CHART_DIR / 'price_mas.png')

# ---- TECHNICAL CHARTS ----
pdf.add_page()
pdf.section_title('Technical Analysis')
pdf.add_chart(CHART_DIR / 'macd.png')
pdf.ln(2)
pdf.add_chart(CHART_DIR / 'rsi.png')
pdf.ln(2)
pdf.add_chart(CHART_DIR / 'bollinger.png')
pdf.ln(2)
pdf.add_chart(CHART_DIR / 'volume.png')
pdf.ln(2)
pdf.add_chart(CHART_DIR / 'atr.png')

# ---- AGENT REPORTS SUMMARY ----
pdf.add_page()
pdf.section_title('Analyst Team Reports')

pdf.sub_title('Market Analyst')
market_body = sanitize("""IBIT is in a deeply bearish long-term structure with the 50 SMA ($39.04) below the 200 SMA ($46.74) 
-- a death cross that formed in January 2026 and has not been invalidated. Price sits in no man's land: 
above short-term averages (10-EMA $35.83, VWMA $34.81, Bollinger mid $35.33) but well below the 
structurally important 50 and 200 SMAs. However, short-term momentum has shifted dramatically. The RSI 
climbed from 18.62 (deeply oversold) on June 5 to 52.14 on July 15 -- a textbook capitulation-to-recovery 
move. MACD produced its first bullish crossover since February with a positive histogram (+0.47). The 
Bollinger bands have narrowed considerably from their February extremes, indicating consolidation after 
a large directional move. The ATR has normalized to 1.22, down from peak volatility. This characterizes 
a bear market rally / potential basing phase -- constructive but not yet confirmed as a reversal.""")

pdf.body_text(market_body)

pdf.sub_title('Sentiment Analyst')
sentiment_body = sanitize("""Overall Sentiment: Mildly Bullish (Score: 6.5/10) - Medium Confidence. News flow is mixed but 
the recent trend is distinctly bullish. Larry Fink (BlackRock CEO) publicly stated he is "very bullish" 
on Bitcoin, citing reduced leverage and market stability. The 8-week ETF outflow streak has ended with 
$282M in net inflows ($197.4M into spot Bitcoin ETFs). StockTwits shows a 4.3:1 bullish/bearish ratio 
among labeled messages on $IBIT, with the SEC options limit increase (250K to 1M contracts) a widely 
discussed catalyst. r/wallstreetbets shows extreme bullish YOLO positioning with massive long-dated 
IBIT call spreads (Dec 2028 expiry). Bearish voices exist but are a distinct minority.""")

pdf.body_text(sentiment_body)

pdf.sub_title('News & Macro Analyst')
news_body = sanitize("""News: The macro backdrop is mixed-to-cautious for IBIT. The Fed Funds Rate sits at 3.63% with 
prediction markets pricing 82% probability of NO rate cuts in 2026 -- a hawkish headwind for zero-yield 
assets. The 10-Year Treasury yield is rising (4.58%, +15bps over 30 days). However, the steepening yield 
curve (+0.42%) suggests growth expectations rather than recession fears. CPI is stable, unemployment at 
4.2% is healthy, and recession probability is only 10%. Prediction markets show a dramatic downside 
re-pricing this week: the probability of Bitcoin dipping to $55K collapsed by 19.5pp (from 67% to 48%), 
and to $45K fell 13.5pp. Japan passed new digital asset regulation -- a positive catalyst for institutional 
adoption. Iran conflict remains a geopolitical risk to monitor.""")

pdf.body_text(news_body)

pdf.sub_title('Fundamentals Analyst')
fund_body = sanitize("""IBIT is a physically-backed spot Bitcoin ETF -- not an operating company -- so traditional fundamental 
metrics (P/E, EPS, revenue, balance sheet) do not apply. The only relevant data: 0% dividend yield, 
$71.82 52-week high, $32.84 52-week low, and a death cross (50 SMA $39.04 below 200 SMA $46.74). 
The fund trades at a significant discount from its high, with the 50 SMA near the bottom of the 52-week 
range. BlackRock's backing provides institutional-grade credibility, and the SEC-approved spot ETF 
structure offers regulated exposure without exchange risk. The expense ratio of ~0.25% is competitive. 
For income-focused investors: this ETF offers zero yield -- all returns come from Bitcoin price movement.""")

pdf.body_text(fund_body)

# ---- DEBATE SECTION ----
pdf.add_page()
pdf.section_title('Research Debate: Bull vs Bear')

pdf.sub_title('Bull Case')
bull_text = sanitize("""The bull case is built on velocity of change: a genuine momentum shift with MACD bullish crossover 
from extreme oversold, RSI recovering to 52.1 from 18.62, and the 19.5pp collapse in the $55K dip 
probability on Polymarket. The death cross is a lagging indicator that often forms near bottoms, not 
the start of new declines. Low volume represents a post-capitulation basing phase (Wyckoff Accumulation) 
rather than distribution -- the weak hands have sold. The Larry Fink "very bullish" endorsement from 
BlackRock's CEO is a top-tier institutional catalyst, backed by $138.9M in IBIT inflows. Price has 
reclaimed short-term support above the 10-EMA, VWMA, and Bollinger middle band. The SEC options limit 
increase from 250K to 1M contracts is a major institutional accessibility upgrade. The CLARITY Act 
hearing (July 17) could provide further positive regulatory clarity.""")
pdf.body_text(bull_text)

pdf.sub_title('Bear Case')
bear_text = sanitize("""The bear case sees this rally as a classic bear market trap. The death cross is meaningful because 
the 200 SMA is still declining at an accelerating rate (-21% from January to $46.74). MACD is still 
negative (-0.54), and three prior MACD bullish crossovers in 2025 each failed to hold above the 50 SMA. 
RSI at 52.1 is neutral, not bullish -- the easy recovery from oversold has already happened. Volume 
tells the real story: the rally from $33 to $37 is on declining volume (30-50M shares vs 284M during 
Feb capitulation), consistent with distribution, not accumulation. The 10-year yield at 4.58% and 
rising creates a dynamic rate headwind for a zero-yield asset. Bitcoin competes directly with Treasuries 
for capital. The 82% probability of no rate cuts means high-for-longer rates are the baseline, not a 
temporary headwind.""")
pdf.body_text(bear_text)

pdf.sub_title('Judge Ruling')
judge_text = sanitize("""Recommendation: Underweight. The bear analyst convincingly won this debate. The bull's momentum 
signals (MACD crossover, RSI recovery) have produced three false positives in 2025 alone -- each 
failing to hold above the 50 SMA. The declining volume on the current rally is more consistent with 
distribution than accumulation. The Larry Fink catalyst was effectively neutralized by BlackRock's own 
39% decline in crypto holdings -- talk is cheap. The macro headwind of higher-for-longer rates is real 
and ongoing for a zero-yield asset. However, short-term momentum improvement and the RSI recovery from 
deeply oversold territory argue against an outright Sell. Strategic actions: (1) Reduce IBIT exposure 
by 25-35% into the $37-39 rally strength. (2) Set a hard stop-loss at $33.00. (3) Monitor the $39 
resistance zone. A confirmed breakout above $39 on volume >60M shares would warrant reassessment.""")
pdf.body_text(judge_text)

# ---- FINAL VERDICT ----
pdf.add_page()
pdf.section_title('Final Decision & Execution Plan')

verdict_text = sanitize("""Rating: Underweight
Action: Reduce IBIT exposure by 20-25% into the current $36.81-$37.50 range. Hard stop-loss at $33.00 on remaining position.

The debate clearly establishes that IBIT is at a technical inflection point. The momentum evidence is genuine -- MACD histogram positive for the first time since February, RSI surging from 18.6 to 52.1, prediction markets re-pricing downside risk by 19.5pp in a single week, $138.9M IBIT inflows, Fink's bullish commentary, and the SEC options limit increase. However, these improvements operate within a structurally damaged framework: price is within 2.4% of the Bollinger Upper Band, volume is down 78% from peak (lack of breakout conviction), the 50 SMA at $39.04 has rejected rallies three times in 2025, and the 10-year yield rising 15bps in a month creates a dynamic rate headwind for a zero-yield asset.

Execution Plan:
1. Reduce IBIT position by 20-25% into the $36.81-$37.50 range
2. Maintain hard stop-loss at $33.00 (below June low but above 52-week low)
3. If IBIT breaks above $39.04 (50 SMA) on volume >60M shares, re-enter reduced position and add up to 10% more with new stop at $35.50
4. Time horizon: 1-3 months for current positioning; re-entry trigger is price-action dependent
5. Monitor catalysts: CLARITY Act hearing (July 17), SEC options increase implementation, Bitcoin price action vs $65K

Price Target: $44.00 (if $39 breakout triggers)
Stop Loss: $33.00""")

pdf.verdict_box(verdict_text)

pdf.ln(5)
pdf.sub_title('Risk Management Summary')
risk_text = sanitize("""The risk team (Aggressive, Conservative, Neutral analysts) converged on Underweight. The aggressive 
analyst favored reducing more aggressively into Bollinger upper band resistance, the conservative 
analyst emphasized protecting capital with tighter stops, and the neutral analyst synthesized both 
views. The final position sizing reflects a balanced approach: moderate reduction (20-25%) to lock in 
partial gains from the $33 base while maintaining exposure to the potential $44 target. The hard stop 
at $33.00 ensures downside protection while giving the position room to breathe above the June low.""")
pdf.body_text(risk_text)

pdf.ln(5)
pdf.sub_title('Decision Log')
mem_text = sanitize("""This decision has been generated by the TradingAgents multi-agent framework with DeepSeek V4 Flash. 
The system deployed 11 agents: Market Analyst, Sentiment Analyst, News/Macro Analyst, Fundamentals 
Analyst, Bull Researcher, Bear Researcher, Research Manager, Trader, and three Risk Analysts 
(Aggressive, Conservative, Neutral), culminating in the Portfolio Manager's final decision. 
Data sources included Yahoo Finance, FRED, Polymarket, StockTwits, and Reddit.""")
pdf.body_text(mem_text)

# ---- APPENDIX ----
pdf.add_page()
pdf.section_title('Agent Architecture')

arch_text = sanitize("""This report was generated by TradingAgents, a multi-agent framework that mirrors the 
collaborative dynamics of real-world trading firms.

The pipeline consists of:

1. Analyst Team -- Fundamental Analyst, Sentiment Analyst, News Analyst, Market (Technical) Analyst, 
   and Social Media Analyst. Each gathers data and produces a specialised report.

2. Researcher Team -- Bull and Bear researchers critically assess the analyst reports through structured 
   debate rounds, challenging each other's assumptions and evidence.

3. Debate Judge -- Evaluates both sides and produces a recommendation.

4. Risk Management Team -- Aggressive, Conservative, and Neutral analysts assess portfolio risk 
   (market volatility, liquidity, exposure).

5. Portfolio Manager -- Reviews all inputs and approves/rejects the final transaction proposal.

6. Memory System -- Every decision is logged with its outcome. On subsequent runs, the system 
   reflects on past performance and injects lessons learned into the Portfolio Manager's context.

Framework: TradingAgents v0.3.1 | LLM: DeepSeek V4 Flash | Data: YFinance + FRED + Polymarket
arXiv: 2412.20138 | github.com/TauricResearch/TradingAgents""")
pdf.body_text(arch_text)

# ---- DISCLAIMER ----
pdf.ln(10)
pdf.set_draw_color(200, 50, 50)
pdf.set_line_width(0.3)
y = pdf.get_y()
pdf.line(pdf.l_margin, y, pdf.w - pdf.r_margin, y)
pdf.ln(4)
pdf.set_font('Helvetica', 'I', 7)
pdf.set_text_color(180, 80, 80)
disclaimer = sanitize("""DISCLAIMER: This report is generated by an AI-driven research framework for educational and research 
purposes only. It is not financial, investment, or trading advice. Trading performance may vary based on 
the chosen language models, model temperature, trading periods, data quality, and other non-deterministic 
factors. Past performance does not guarantee future results.""")
pdf.multi_cell(0, 3.5, disclaimer)

# Save
pdf_path = OUTPUT_DIR / f"{TICKER}_TradingAgents_Report_{ANALYSIS_DATE}.pdf"
pdf.output(str(pdf_path))
print(f"\nPDF saved to: {pdf_path}")
print(f"   Size: {pdf_path.stat().st_size / 1024:.1f} KB")
