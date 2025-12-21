# -*- coding: utf-8 -*-
import os, math, time
from typing import List, Dict, Tuple, Optional
import numpy as np
import pandas as pd
import ccxt
import streamlit as st
import plotly.graph_objects as go

# Sayfa Ayarları
st.set_page_config(page_title="🤖 AI Long/Short PRO - MEXC", layout="wide")
st.title("🤖 AI Long/Short PRO – Kısıtlamasız Veri (MEXC)")

# ===================== Indicator helpers =====================
def ema(s: pd.Series, n: int) -> pd.Series: return s.ewm(span=n, adjust=False).mean()
def rma(s: pd.Series, n: int) -> pd.Series: return s.ewm(alpha=1/n, adjust=False).mean()
def tr(df: pd.DataFrame) -> pd.Series:
    pc = df["close"].shift(1)
    return pd.concat([(df["high"]-df["low"]).abs(), (df["high"]-pc).abs(), (df["low"]-pc).abs()], axis=1).max(axis=1)

def adx_di(df: pd.DataFrame, n: int = 14):
    up, down = df["high"].diff(), -df["low"].diff()
    plus_dm = np.where((up > down) & (up > 0), up, 0.0)
    minus_dm = np.where((down > up) & (down > 0), down, 0.0)
    atr = rma(tr(df), n)
    pdi = 100 * rma(pd.Series(plus_dm, index=df.index), n) / (atr + 1e-9)
    mdi = 100 * rma(pd.Series(minus_dm, index=df.index), n) / (atr + 1e-9)
    dx = 100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)
    return rma(dx, n), pdi, mdi

def supertrend(df: pd.DataFrame, period: int = 10, mult: float = 3.0):
    hl2, atr = (df["high"] + df["low"]) / 2, rma(tr(df), period)
    ub, lb = hl2 + mult*atr, hl2 - mult*atr
    st_dir, st_val = pd.Series(1, index=df.index), pd.Series(0, index=df.index)
    for i in range(1, len(df)):
        if df["close"].iloc[i] > ub.iloc[i-1]: st_dir.iloc[i] = 1
        elif df["close"].iloc[i] < lb.iloc[i-1]: st_dir.iloc[i] = -1
        else:
            st_dir.iloc[i] = st_dir.iloc[i-1]
            if st_dir.iloc[i] > 0 and lb.iloc[i] < lb.iloc[i-1]: lb.iloc[i] = lb.iloc[i-1]
            if st_dir.iloc[i] < 0 and ub.iloc[i] > ub.iloc[i-1]: ub.iloc[i] = ub.iloc[i-1]
        st_val.iloc[i] = lb.iloc[i] if st_dir.iloc[i] > 0 else ub.iloc[i]
    return st_val, st_dir

def rsi(series: pd.Series, n: int = 14):
    d = series.diff()
    gain, loss = np.where(d > 0, d, 0.0), np.where(d < 0, -d, 0.0)
    rs = rma(pd.Series(gain, index=series.index), n) / rma(pd.Series(loss, index=series.index), n).replace(0, np.nan)
    return 100 - 100/(1+rs)

# ===================== Data Logic (MEXC - No Restrictions) =====================

@st.cache_data(ttl=3600)
def get_mexc_symbols(limit=100) -> List[str]:
    ex = ccxt.mexc({'enableRateLimit': True})
    try:
        markets = ex.load_markets()
        # Sadece USDT ile biten vadeli (swap) işlemleri al
        syms = [m["symbol"] for m in markets.values() if m.get("swap") and m.get("quote")=="USDT" and m.get("active")]
        # Hacme göre sıralama imkanı kısıtlı olduğundan ilk N sembolü döndür
        return sorted(syms)[:limit]
    except Exception as e:
        st.error(f"Sembol listesi alınamadı: {e}")
        return ["BTC/USDT:USDT", "ETH/USDT:USDT", "SOL/USDT:USDT"]

@st.cache_data(ttl=300)
def fetch_ohlcv(symbol: str, timeframe: str, limit: int = 300) -> pd.DataFrame:
    ex = ccxt.mexc({'enableRateLimit': True})
    try:
        raw = ex.fetch_ohlcv(symbol, timeframe=timeframe, limit=limit)
        df = pd.DataFrame(raw, columns=["time", "open", "high", "low", "close", "volume"])
        df["time"] = pd.to_datetime(df["time"], unit="ms")
        return df
    except: return pd.DataFrame()

# ===================== Strategy =====================

def analyze(df: pd.DataFrame):
    d = df.copy()
    d["ema20"], d["ema50"], d["ema200"] = ema(d.close, 20), ema(d.close, 50), ema(d.close, 200)
    d["rsi"] = rsi(d.close)
    d["adx"], d["+di"], d["-di"] = adx_di(d)
    d["st_val"], d["st_dir"] = supertrend(d)
    
    last, prev = d.iloc[-1], d.iloc[-2]
    long_score, short_score = 0, 0
    
    # LONG Şartları
    if last["st_dir"] > 0: long_score += 2
    if last["ema20"] > last["ema50"]: long_score += 2
    if last["rsi"] > 50: long_score += 1
    if last["adx"] > 20 and last["+di"] > last["-di"]: long_score += 1
    
    # SHORT Şartları
    if last["st_dir"] < 0: short_score += 2
    if last["ema20"] < last["ema50"]: short_score += 2
    if last["rsi"] < 50: short_score += 1
    if last["adx"] > 20 and last["-di"] > last["+di"]: short_score += 1
    
    return {"long": long_score, "short": short_score, "price": last["close"], "df": d}

# ===================== UI =====================

st.sidebar.header("Tarama Parametreleri")
tf = st.sidebar.selectbox("Zaman Dilimi", ["15m", "1h", "4h", "1d"], index=1)
sym_count = st.sidebar.slider("Sembol Sayısı", 10, 150, 60)
min_score = st.sidebar.slider("Min. Sinyal Skoru", 1, 6, 4)

if st.sidebar.button("Analizi Başlat"):
    symbols = get_mexc_symbols(sym_count)
    longs, shorts = [], []
    
    progress = st.progress(0)
    for i, sym in enumerate(symbols):
        df = fetch_ohlcv(sym, tf)
        if not df.empty and len(df) > 50:
            res = analyze(df)
            if res["long"] >= min_score: longs.append((sym, res))
            if res["short"] >= min_score: shorts.append((sym, res))
        progress.progress((i + 1) / len(symbols))

    c1, c2 = st.columns(2)
    with c1:
        st.success(f"🟢 LONG Sinyalleri ({len(longs)})")
        for s, r in sorted(longs, key=lambda x: x[1]["long"], reverse=True):
            with st.expander(f"{s} - Skor: {r['long']}/6"):
                st.write(f"Fiyat: {r['price']}")
                st.line_chart(r["df"]["close"].tail(50))

    with c2:
        st.error(f"🔴 SHORT Sinyalleri ({len(shorts)})")
        for s, r in sorted(shorts, key=lambda x: x[1]["short"], reverse=True):
            with st.expander(f"{s} - Skor: {r['short']}/6"):
                st.write(f"Fiyat: {r['price']}")
                st.line_chart(r["df"]["close"].tail(50))
