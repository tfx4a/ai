# -*- coding: utf-8 -*-
import os, math, time
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from tvdatafeed import TvDatafeed, Interval

# Sayfa Ayarları
st.set_page_config(page_title="AI Trading PRO", layout="wide")
st.title("🤖 AI Long/Short PRO – TradingView Veri Kaynağı")

# TradingView Bağlantısı
@st.cache_resource
def get_tv_connection():
    try:
        return TvDatafeed()
    except:
        st.error("TradingView bağlantısı kurulamadı!")
        return None

tv = get_tv_connection()

# ===================== Gösterge Fonksiyonları =====================
def ema(s, n): return s.ewm(span=n, adjust=False).mean()
def rsi(s, n=14):
    d = s.diff(); gain, loss = np.where(d > 0, d, 0.0), np.where(d < 0, -d, 0.0)
    alpha = 1/n
    mg = pd.Series(gain).ewm(alpha=alpha, adjust=False).mean()
    ml = pd.Series(loss).ewm(alpha=alpha, adjust=False).mean()
    rs = mg / ml.replace(0, np.nan)
    return 100 - (100 / (1 + rs))

# ===================== Sembol Listesi (En Hacimli 100) =====================
@st.cache_data
def get_top_100_symbols():
    return [
        "BTCUSDT.P", "ETHUSDT.P", "SOLUSDT.P", "BNBUSDT.P", "XRPUSDT.P", "ADAUSDT.P", "AVAXUSDT.P", "DOGEUSDT.P", "DOTUSDT.P", "LINKUSDT.P",
        "MATICUSDT.P", "LTCUSDT.P", "NEARUSDT.P", "ARBUSDT.P", "OPUSDT.P", "INJUSDT.P", "TIAUSDT.P", "SUIUSDT.P", "SEIUSDT.P", "ORDIUSDT.P",
        "APTUSDT.P", "FILUSDT.P", "ATOMUSDT.P", "TRXUSDT.P", "ETCUSDT.P", "BCHUSDT.P", "ICPUSDT.P", "STXUSDT.P", "IMXUSDT.P", "HBARUSDT.P",
        "PEPEUSDT.P", "SHIBUSDT.P", "BONKUSDT.P", "WIFUSDT.P", "JUPUSDT.P", "RENDERUSDT.P", "FETUSDT.P", "AGIXUSDT.P", "RNDRUSDT.P", "GALAUSDT.P",
        "LDOUSDT.P", "PENDLEUSDT.P", "ENAUSDT.P", "ETHFIUSDT.P", "BOMEUSDT.P", "STRKUSDT.P", "DYMUSDT.P", "MANTAUSDT.P", "ALTUSDT.P", "ZETAUSDT.P"
        # Liste ihtiyaç duyulursa 100'e kadar manuel uzatılabilir...
    ]

# ===================== Ana Uygulama =====================
st.sidebar.header("Tarama Ayarları")
tf_choice = st.sidebar.selectbox("Zaman Dilimi", ["15m", "1h", "4h", "1d"], index=1)
min_score = st.sidebar.slider("Minimum Sinyal Skoru", 1, 5, 3)

if st.sidebar.button("Analizi Başlat"):
    symbols = get_top_100_symbols()
    results = []
    
    tf_map = {"15m": Interval.in_15_minute, "1h": Interval.in_1_hour, "4h": Interval.in_4_hour, "1d": Interval.in_daily}
    
    bar = st.progress(0)
    for i, sym in enumerate(symbols):
        try:
            df = tv.get_hist(symbol=sym, exchange='BINANCE', interval=tf_map[tf_choice], n_bars=100)
            if df is not None and not df.empty:
                close = df['close']
                # Basit Strateji: EMA20 > EMA50 ve RSI > 50 ise LONG
                e20, e50 = ema(close, 20), ema(close, 50)
                r = rsi(close)
                
                score = 0
                if e20.iloc[-1] > e50.iloc[-1]: score += 2
                if r.iloc[-1] > 50: score += 1
                if close.iloc[-1] > e20.iloc[-1]: score += 1
                
                results.append({"Sembol": sym, "Fiyat": close.iloc[-1], "Skor": score, "RSI": round(r.iloc[-1], 2)})
        except:
            continue
        bar.progress((i + 1) / len(symbols))

    if results:
        res_df = pd.DataFrame(results).sort_values("Skor", ascending=False)
        st.write("### 📈 Tarama Sonuçları")
        st.dataframe(res_df[res_df["Skor"] >= min_score], use_container_width=True)
    else:
        st.warning("Hiçbir veri çekilemedi. Lütfen bağlantınızı kontrol edin.")
