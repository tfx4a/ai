# -*- coding: utf-8 -*-
import os, math, time
from typing import List, Dict, Tuple, Optional
import numpy as np
import pandas as pd
import requests
import streamlit as st
import plotly.graph_objects as go
from tvdatafeed import TvDatafeed, Interval

# Sayfa Ayarları
st.set_page_config(page_title="🤖 AI Long/Short PRO – TradingView Data", layout="wide")
st.title("🤖 AI Long/Short PRO – TradingView Powered")

# TradingView Başlatma
@st.cache_resource
def get_tv_connection():
    return TvDatafeed()

tv = get_tv_connection()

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
    pdi = 100 * rma(pd.Series(plus_dm, index=df.index), n) / atr
    mdi = 100 * rma(pd.Series(minus_dm, index=df.index), n) / atr
    dx = 100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)
    return rma(dx, n), pdi, mdi

def macd(series: pd.Series, fast=12, slow=26, signal=9):
    m = ema(series, fast) - ema(series, slow)
    sig = ema(m, signal)
    return m, sig, m - sig

def rsi(series: pd.Series, n: int = 14):
    d = series.diff()
    gain, loss = np.where(d > 0, d, 0.0), np.where(d < 0, -d, 0.0)
    rs = rma(pd.Series(gain, index=series.index), n) / rma(pd.Series(loss, index=series.index), n)
    return 100 - 100/(1+rs)

def supertrend(df: pd.DataFrame, period: int = 10, mult: float = 3.0):
    hl2, atr = (df["high"] + df["low"]) / 2, rma(tr(df), period)
    ub, lb = hl2 + mult*atr, hl2 - mult*atr
    st_dir, st_val = pd.Series(index=df.index, dtype=float), pd.Series(index=df.index, dtype=float)
    for i in range(len(df)):
        if i == 0: st_dir.iloc[i] = 1; st_val.iloc[i] = ub.iloc[i]; continue
        prev_dir, prev_st = st_dir.iloc[i-1], st_val.iloc[i-1]
        upper, lower = min(ub.iloc[i], ub.iloc[i-1]), max(lb.iloc[i], lb.iloc[i-1])
        if prev_dir == 1:
            if df["close"].iloc[i] < lower: st_dir.iloc[i] = -1; st_val.iloc[i] = upper
            else: st_dir.iloc[i] = 1; st_val.iloc[i] = max(lower, prev_st)
        else:
            if df["close"].iloc[i] > upper: st_dir.iloc[i] = 1; st_val.iloc[i] = lower
            else: st_dir.iloc[i] = -1; st_val.iloc[i] = min(upper, prev_st)
    return st_val, st_dir

# ===================== Data Logic (TradingView) =====================

@st.cache_data
def get_futures_symbols(limit=100) -> List[str]:
    # En yüksek hacimli 100 coin (TradingView Binance Futures formatı)
    full_list = [
        "BTCUSDT.P", "ETHUSDT.P", "SOLUSDT.P", "BNBUSDT.P", "XRPUSDT.P", "ADAUSDT.P", "AVAXUSDT.P", "DOGEUSDT.P", "DOTUSDT.P", "LINKUSDT.P",
        "MATICUSDT.P", "LTCUSDT.P", "NEARUSDT.P", "ARBUSDT.P", "OPUSDT.P", "INJUSDT.P", "TIAUSDT.P", "SUIUSDT.P", "SEIUSDT.P", "ORDIUSDT.P",
        "APTUSDT.P", "FILUSDT.P", "ATOMUSDT.P", "TRXUSDT.P", "ETCUSDT.P", "BCHUSDT.P", "ICPUSDT.P", "STXUSDT.P", "IMXUSDT.P", "HBARUSDT.P",
        "KASUSDT.P", "VETUSDT.P", "GRTUSDT.P", "RENDERUSDT.P", "THETAUSDT.P", "LDOUSDT.P", "EGLDUSDT.P", "AAVEUSDT.P", "FTMUSDT.P", "RNDRUSDT.P",
        "ALGOUSDT.P", "FLOWUSDT.P", "SNXUSDT.P", "MKRUSDT.P", "GALAUSDT.P", "QNTUSDT.P", "AXSUSDT.P", "SANDUSDT.P", "MANAUSDT.P", "MINAUSDT.P",
        "CHZUSDT.P", "DYDXUSDT.P", "RUNEUSDT.P", "KAVAUSDT.P", "WOOUSDT.P", "CFXUSDT.P", "PEPEUSDT.P", "SHIBUSDT.P", "BONKUSDT.P", "FLOKIUSDT.P",
        "JUPUSDT.P", "PYTHUSDT.P", "ENSUSDT.P", "PENDLEUSDT.P", "MAVUSDT.P", "GMXUSDT.P", "JOEUSDT.P", "METISUSDT.P", "BLURUSDT.P", "ILVUSDT.P",
        "STRKUSDT.P", "DYMUSDT.P", "BEAMUSDT.P", "RONUSDT.P", "AXLUSDT.P", "WIFUSDT.P", "MYROUSDT.P", "ZETAUSDT.P", "ALTUSDT.P", "MANTAUSDT.P",
        "PIXELUSDT.P", "XAIUSDT.P", "PORTALUSDT.P", "AEVOUSDT.P", "ETHFIUSDT.P", "BOMEUSDT.P", "ENAUSDT.P", "WUSDT.P", "TNSRUSDT.P", "SAGAUSDT.P",
        "TAOUSDT.P", "OMNIUSDT.P", "REZUSDT.P", "NOTUSDT.P", "IOUSDT.P", "ZKUSDT.P", "LISTAUSDT.P", "TURBOUSDT.P", "ZROUSDT.P", "RENDERUSDT.P"
    ]
    return full_list[:limit]

@st.cache_data(ttl=300)
def fetch_ohlcv_tv(symbol: str, timeframe: str, limit: int = 300) -> pd.DataFrame:
    tf_map = {"15m": Interval.in_15_minute, "30m": Interval.in_30_minute, "1h": Interval.in_1_hour, 
              "4h": Interval.in_4_hour, "1d": Interval.in_daily}
    try:
        data = tv.get_hist(symbol=symbol, exchange='BINANCE', interval=tf_map.get(timeframe, Interval.in_1_hour), n_bars=limit)
        if data is None or data.empty: return pd.DataFrame()
        df = data.reset_index().rename(columns={'datetime': 'time'})
        return df
    except: return pd.DataFrame()

# ===================== Analysis Logic =====================
def build_indicators(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d["ema20"], d["ema50"], d["ema200"] = ema(d.close, 20), ema(d.close, 50), ema(d.close, 200)
    d["rsi"], d["adx"], d["+di"], d["-di"] = rsi(d.close), *adx_di(d)
    d["macd"], d["macd_sig"], d["macd_hist"] = macd(d.close)
    d["st"], d["st_dir"] = supertrend(d)
    return d

def get_score(d: pd.DataFrame) -> Dict:
    last, prev = d.iloc[-1], d.iloc[-2]
    l_pts, s_pts = 0, 0
    
    # Long Scoring
    if (last["st_dir"] > 0 and prev["st_dir"] < 0) or (last["ema20"] > last["ema50"] and prev["ema20"] <= prev["ema50"]): l_pts += 3
    if last["adx"] > 25 and last["+di"] > last["-di"]: l_pts += 2
    if last["close"] > last["ema200"]: l_pts += 1
    if last["rsi"] > 50: l_pts += 1
    
    # Short Scoring
    if (last["st_dir"] < 0 and prev["st_dir"] > 0) or (last["ema20"] < last["ema50"] and prev["ema20"] >= prev["ema50"]): s_pts += 3
    if last["adx"] > 25 and last["-di"] > last["+di"]: s_pts += 2
    if last["close"] < last["ema200"]: s_pts += 1
    if last["rsi"] < 40: s_pts += 1

    return {"long": l_pts, "short": s_pts, "price": last["close"], "adx": last["adx"]}

# ===================== UI & Main =====================
st.sidebar.header("Ayarlar")
tf = st.sidebar.selectbox("Zaman Dilimi", ["15m", "30m", "1h", "4h", "1d"], index=2)
count = st.sidebar.slider("Sembol Sayısı", 10, 100, 50)
min_score = st.sidebar.slider("Min Skor", 1, 7, 5)
start_btn = st.sidebar.button("Taramayı Başlat")

if start_btn:
    symbols = get_futures_symbols(count)
    results = []
    
    prog = st.progress(0)
    for i, sym in enumerate(symbols):
        df = fetch_ohlcv_tv(sym, tf)
        if not df.empty and len(df) > 50:
            d = build_indicators(df)
            res = get_score(d)
            results.append({"Symbol": sym, "Price": res["price"], "Long": res["long"], "Short": res["short"], "ADX": res["adx"]})
        prog.progress((i + 1) / len(symbols))
    
    df_res = pd.DataFrame(results)
    
    c1, c2 = st.columns(2)
    with c1:
        st.success("🟢 LONG Sinyalleri")
        st.dataframe(df_res[df_res["Long"] >= min_score].sort_values("Long", ascending=False))
    with c2:
        st.error("🔴 SHORT Sinyalleri")
        st.dataframe(df_res[df_res["Short"] >= min_score].sort_values("Short", ascending=False))

else:
    st.info("TradingView üzerinden en hacimli 100 coin taranacak. Başlamak için butona basın.")
