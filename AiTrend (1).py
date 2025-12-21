# -*- coding: utf-8 -*-
# AI Futures Long/Short PRO – Binance USDT Perpetual
# Göstergeler: RSI, MACD, Supertrend, Momentum(ROC), ADX/DI, MFI, Hacim Oranı,
# Destek/Direnç yakınlığı, EMA durumu (20/50/200)
# Çıktı: Long/Short fırsatları + Trend Başlangıcı / Trend Devamı listeleri
# Not: OpenAI anahtarı girilirse doğal dil yorumu ekler, aksi halde yerel yorum çalışır.

import os, math, time
from typing import List, Dict, Tuple, Optional
import numpy as np
import pandas as pd
import ccxt
import requests
import streamlit as st
import plotly.graph_objects as go

st.set_page_config(page_title="🤖 AI Long/Short PRO – Binance Futures", layout="wide")
st.title("🤖 AI Long/Short PRO – Binance USDT Perpetual")

# ===================== Indicator helpers =====================

def ema(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(span=n, adjust=False).mean()

def rma(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(alpha=1/n, adjust=False).mean()

def tr(df: pd.DataFrame) -> pd.Series:
    pc = df["close"].shift(1)
    return pd.concat([(df["high"]-df["low"]).abs(),
                      (df["high"]-pc).abs(),
                      (df["low"]-pc).abs()], axis=1).max(axis=1)

def adx_di(df: pd.DataFrame, n: int = 14):
    up = df["high"].diff()
    down = -df["low"].diff()
    plus_dm = np.where((up > down) & (up > 0), up, 0.0)
    minus_dm = np.where((down > up) & (down > 0), down, 0.0)
    atr = rma(tr(df), n)
    pdi = 100 * rma(pd.Series(plus_dm, index=df.index), n) / atr
    mdi = 100 * rma(pd.Series(minus_dm, index=df.index), n) / atr
    dx = 100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)
    adx = rma(dx, n)
    return adx, pdi, mdi

def macd(series: pd.Series, fast=12, slow=26, signal=9):
    m = ema(series, fast) - ema(series, slow)
    sig = ema(m, signal)
    hist = m - sig
    return m, sig, hist

def rsi(series: pd.Series, n: int = 14):
    d = series.diff()
    gain = np.where(d > 0, d, 0.0)
    loss = np.where(d < 0, -d, 0.0)
    rs = rma(pd.Series(gain, index=series.index), n) / rma(pd.Series(loss, index=series.index), n)
    return 100 - 100/(1+rs)

def supertrend(df: pd.DataFrame, period: int = 10, mult: float = 3.0):
    hl2 = (df["high"] + df["low"]) / 2
    atr = rma(tr(df), period)
    ub = hl2 + mult*atr
    lb = hl2 - mult*atr
    st_dir = pd.Series(index=df.index, dtype=float)
    st_val = pd.Series(index=df.index, dtype=float)
    for i in range(len(df)):
        if i == 0:
            st_dir.iloc[i] = 1; st_val.iloc[i] = ub.iloc[i]; continue
        prev_dir, prev_st = st_dir.iloc[i-1], st_val.iloc[i-1]
        upper = min(ub.iloc[i], ub.iloc[i-1] if not math.isnan(ub.iloc[i-1]) else ub.iloc[i])
        lower = max(lb.iloc[i], lb.iloc[i-1] if not math.isnan(lb.iloc[i-1]) else lb.iloc[i])
        if prev_dir == 1:
            if df["close"].iloc[i] < lower: st_dir.iloc[i] = -1; st_val.iloc[i] = upper
            else: st_dir.iloc[i] = 1; st_val.iloc[i] = max(lower, prev_st)
        else:
            if df["close"].iloc[i] > upper: st_dir.iloc[i] = 1; st_val.iloc[i] = lower
            else: st_dir.iloc[i] = -1; st_val.iloc[i] = min(upper, prev_st)
    return st_val, st_dir

def mfi(df: pd.DataFrame, n: int = 14):
    tp = (df["high"] + df["low"] + df["close"]) / 3
    mf = tp * df["volume"]
    pos = np.where(tp > tp.shift(1), mf, 0.0)
    neg = np.where(tp < tp.shift(1), mf, 0.0)
    pmf = pd.Series(pos, index=df.index).rolling(n).sum()
    nmf = pd.Series(neg, index=df.index).rolling(n).sum()
    mr = pmf / nmf.replace(0, np.nan)
    return 100 - (100 / (1 + mr))

def roc(series: pd.Series, n: int = 10):
    return (series / series.shift(n) - 1.0) * 100.0

def pivots(df: pd.DataFrame, left=5, right=5):
    ph = pd.Series(np.nan, index=df.index)
    pl = pd.Series(np.nan, index=df.index)
    for i in range(left, len(df)-right):
        if df["high"].iloc[i] == df["high"].iloc[i-left:i+right+1].max(): ph.iloc[i] = df["high"].iloc[i]
        if df["low"].iloc[i]  == df["low"].iloc[i-left:i+right+1].min():  pl.iloc[i] = df["low"].iloc[i]
    return ph, pl

def nearest_levels(price: float, ph: pd.Series, pl: pd.Series):
    res = ph.dropna().tail(10)
    sup = pl.dropna().tail(10)
    R = res[res > price].min() if not res.empty else None
    S = sup[sup < price].max() if not sup.empty else None
    return R, S

# ===================== Data =====================

@st.cache_data(ttl=1800)
def get_futures_symbols(limit=200) -> List[str]:
    ex = ccxt.binance()
    markets = ex.load_markets()
    syms = [m["symbol"] for m in markets.values()
            if m.get("contract") and m.get("linear") and m.get("quote")=="USDT" and m.get("active", True)]
    return sorted(syms)[:limit]

@st.cache_data(ttl=600)
def fetch_ohlcv(_ex_id:str, symbol:str, timeframe:str, limit:int=500) -> pd.DataFrame:
    ex = ccxt.binance()
    raw = ex.fetch_ohlcv(symbol, timeframe=timeframe, limit=limit)
    df = pd.DataFrame(raw, columns=["time","open","high","low","close","volume"])
    df["time"] = pd.to_datetime(df["time"], unit="ms", utc=True)
    return df

# ===================== Compute metrics & signals =====================

def build(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d["ema20"], d["ema50"], d["ema200"] = ema(d.close,20), ema(d.close,50), ema(d.close,200)
    d["vol_ma20"] = d["volume"].rolling(20).mean()
    d["rsi"] = rsi(d.close,14)
    d["mfi"] = mfi(d,14)
    d["roc"] = roc(d.close,10)
    adx_, pdi_, mdi_ = adx_di(d,14)
    d["adx"], d["+di"], d["-di"] = adx_, pdi_, mdi_
    d["macd"], d["macd_sig"], d["macd_hist"] = macd(d.close)
    st_line, st_dir = supertrend(d,10,3.0)
    d["st"], d["st_dir"] = st_line, st_dir
    return d

def long_short_scores(d: pd.DataFrame) -> Dict:
    last, prev = d.iloc[-1], d.iloc[-2]

    # ---- Long tarafı ----
    long_start = (last["st_dir"]>0 and prev["st_dir"]<0) or (last["ema20"]>last["ema50"] and prev["ema20"]<=prev["ema50"])
    long_cont  = (last["st_dir"]>0) and (last["adx"]>25) and (last["+di"]>last["-di"]) and (last["close"]>last["ema20"])
    long_pts, long_reasons, long_badges = 0, [], []
    if long_start: long_badges.append("Trend Başlangıcı"); long_reasons.append("Supertrend yukarı / EMA20>EMA50 kırılımı."); long_pts += 3
    if long_cont:  long_badges.append("Trend Devamı");     long_reasons.append("ADX>25 & +DI>-DI & close>EMA20."); long_pts += 3
    if last["close"]>last["ema200"]: long_reasons.append("EMA200 üstünde."); long_pts += 1
    if last["macd_hist"]>0 or last["rsi"]>50: long_reasons.append("MACD hist>0 / RSI>50."); long_pts += 1
    if last["roc"]>0: long_reasons.append("Momentum(ROC) pozitif."); long_pts += 1
    if last["mfi"]>50: long_reasons.append("MFI>50 (para girişi)."); long_pts += 1

    # ---- Short tarafı ----
    short_start = (last["st_dir"]<0 and prev["st_dir"]>0) or (last["ema20"]<last["ema50"] and prev["ema20"]>=prev["ema50"])
    short_cont  = (last["st_dir"]<0) and (last["adx"]>25) and (last["-di"]>last["+di"]) and (last["close"]<last["ema20"])
    short_pts, short_reasons, short_badges = 0, [], []
    if short_start: short_badges.append("Trend Başlangıcı"); short_reasons.append("Supertrend aşağı / EMA20<EMA50 kırılımı."); short_pts += 3
    if short_cont:  short_badges.append("Trend Devamı");     short_reasons.append("ADX>25 & -DI>+DI & close<EMA20."); short_pts += 3
    if last["close"]<last["ema200"]: short_reasons.append("EMA200 altında."); short_pts += 1
    if last["macd_hist"]<0 or last["rsi"]<50: short_reasons.append("MACD hist<0 / RSI<50."); short_pts += 1
    if last["roc"]<0: short_reasons.append("Momentum(ROC) negatif."); short_pts += 1
    if last["mfi"]<50: short_reasons.append("MFI<50 (para çıkışı)."); short_pts += 1

    # SR yakınlığı ve hacim
    ph, pl = pivots(d,5,5)
    R, S = nearest_levels(float(last.close), ph, pl)
    vol_ratio = float(last.volume / (last["vol_ma20"] if last["vol_ma20"] else np.nan))
    if math.isnan(vol_ratio) or vol_ratio==np.inf: vol_ratio = 0.0

    if S and last.close <= S*1.03: long_reasons.append("Destek yakın."); long_pts += 1
    if R and last.close >= R*0.97: short_reasons.append("Direnç yakın."); short_pts += 1
    if vol_ratio>=1.0: long_reasons.append(f"Hacim x{vol_ratio:.2f}."); long_pts += 1
    if vol_ratio>=1.0: short_reasons.append(f"Hacim x{vol_ratio:.2f}."); short_pts += 1

    return dict(
        long=dict(score=min(10,long_pts), start=bool(long_start), cont=bool(long_cont),
                  reasons=long_reasons if long_reasons else ["Nötr"], badges=long_badges if long_badges else ["Trend"],
                  vol_ratio=vol_ratio, support=float(S) if S else None, resistance=float(R) if R else None),
        short=dict(score=min(10,short_pts), start=bool(short_start), cont=bool(short_cont),
                   reasons=short_reasons if short_reasons else ["Nötr"], badges=short_badges if short_badges else ["Trend"],
                   vol_ratio=vol_ratio, support=float(S) if S else None, resistance=float(R) if R else None),
        tech=dict(adx=float(last.adx), pdi=float(last["+di"]), mdi=float(last["-di"]),
                  rsi=float(last.rsi), mfi=float(last.mfi), roc=float(last.roc),
                  macd_hist=float(last.macd_hist), price=float(last.close),
                  ema20=float(last.ema20), ema50=float(last.ema50), ema200=float(last.ema200)),
        df=d
    )

# ===================== AI commentary =====================

def local_comment(symbol: str, side: str, pack: Dict) -> str:
    c = pack[side]
    t = pack["tech"]
    lines = []
    if c["start"]: lines.append("• Olası trend başlangıcı sinyali.")
    if c["cont"]:  lines.append("• Trend devamı teyidi (ADX/DI).")
    if c["vol_ratio"]>=1.2: lines.append("• Hacim, ortalamanın üzerinde.")
    if side=="long" and c["support"] and t["price"] <= c["support"]*1.03: lines.append("• Destek yakın, risk/ödül olumlu.")
    if side=="short" and c["resistance"] and t["price"] >= c["resistance"]*0.97: lines.append("• Direnç yakın, geri dönüş olası.")
    if not lines: lines.append("• Nötr görünüm.")
    return "\n".join(lines)

def openai_comment(symbol: str, side: str, pack: Dict) -> Optional[str]:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key: return None
    try:
        import openai
        client = openai.OpenAI(api_key=api_key)
        c = pack[side]; t = pack["tech"]
        prompt = (
            "Türkçe ve 2-3 kısa madde ile özetle. Tavsiye verme.\n"
            f"Sembol:{symbol} | Taraf:{side.upper()} | Skor:{c['score']}/10 | ADX:{t['adx']:.1f} DI+:{t['pdi']:.1f} DI-:{t['mdi']:.1f}\n"
            f"RSI:{t['rsi']:.1f} MFI:{t['mfi']:.1f} ROC:{t['roc']:.1f} MACD hist:{t['macd_hist']:.4f}\n"
            f"Hacim Oranı:x{c['vol_ratio']:.2f} Destek:{c['support']} Direnç:{c['resistance']}\n"
            f"Nedenler: {', '.join(c['reasons'])}"
        )
        resp = client.chat.completions.create(
            model="gpt-4o-mini", temperature=0.3, max_tokens=120,
            messages=[{"role":"system","content":"You are a concise trading analyst."},
                      {"role":"user","content":prompt}]
        )
        return resp.choices[0].message.content.strip()
    except Exception as e:
        return f"(LLM kapalı: {e})"

# ===================== Charts =====================

def mini_chart(d: pd.DataFrame, title: str):
    fig = go.Figure()
    fig.add_trace(go.Candlestick(x=d["time"], open=d["open"], high=d["high"], low=d["low"], close=d["close"], name="OHLC"))
    fig.add_trace(go.Scatter(x=d["time"], y=d["ema20"], name="EMA20", mode="lines"))
    fig.add_trace(go.Scatter(x=d["time"], y=d["ema50"], name="EMA50", mode="lines"))
    fig.add_trace(go.Scatter(x=d["time"], y=d["st"], name="Supertrend", mode="lines"))
    fig.update_layout(height=260, margin=dict(l=10,r=10,t=30,b=10), title=title, xaxis_rangeslider_visible=False)
    return fig

# ===================== Sidebar =====================

st.sidebar.header("Ayarlar")
timeframe   = st.sidebar.selectbox("Zaman Dilimi", ["15m","30m","1h","2h","4h","1d"], index=3)
limit_syms  = st.sidebar.slider("Sembol sayısı (üstten N)", 20, 400, 160, step=10)
min_long    = st.sidebar.slider("Min LONG Skor", 0, 10, 6)
min_short   = st.sidebar.slider("Min SHORT Skor", 0, 10, 6)
min_adx     = st.sidebar.slider("ADX alt sınır", 0, 50, 20)
vol_ok      = st.sidebar.checkbox("Hacim Oranı ≥ 1.0", value=False)
only_last   = st.sidebar.checkbox("Sinyal SON mumda olsun", value=False)  # agresif kısıt
sort_key    = st.sidebar.selectbox("Sıralama", ["Skor","ADX","Hacim Oranı","RSI","MFI"], index=0)

tg_enable   = st.sidebar.checkbox("Telegram bildirimi (yeni sinyal)", value=False)
tg_token    = st.sidebar.text_input("Bot Token", type="password") if tg_enable else ""
tg_chatid   = st.sidebar.text_input("Chat ID") if tg_enable else ""

btn = st.sidebar.button("Taramayı Başlat")

if "sent" not in st.session_state:
    st.session_state.sent = set()

def telegram_send(token: str, chat_id: str, text: str):
    try:
        url = f"https://api.telegram.org/bot{token}/sendMessage"
        r = requests.post(url, data={"chat_id": chat_id, "text": text, "parse_mode":"Markdown"})
        return r.status_code == 200
    except Exception:
        return False

# ===================== Main =====================

if btn:
    with st.spinner("Semboller alınıyor..."):
        symbols = get_futures_symbols(limit_syms)

    longs, shorts, dropped, errors = [], [], [], []

    for sym in symbols:
        try:
            df = fetch_ohlcv("binance", sym, timeframe, limit=500)
            if len(df) < 220:
                dropped.append((sym, "Yetersiz veri (<220 bar)"))
                continue
            d = build(df)
            pack = long_short_scores(d)

            # Son mum şartı (opsiyonel)
            if only_last:
                L, P = d.iloc[-1], d.iloc[-2]
                long_now  = ((L["st_dir"]>0 and P["st_dir"]<0) or (L["ema20"]>L["ema50"] and P["ema20"]<=P["ema50"])) or ((L["st_dir"]>0) and (L["adx"]>25) and (L["+di"]>L["-di"]) and (L["close"]>L["ema20"]))
                short_now = ((L["st_dir"]<0 and P["st_dir"]>0) or (L["ema20"]<L["ema50"] and P["ema20"]>=P["ema50"])) or ((L["st_dir"]<0) and (L["adx"]>25) and (L["-di"]>L["+di"]) and (L["close"]<L["ema20"]))
                if not (long_now or short_now):
                    dropped.append((sym, "Son mumda sinyal yok"))
                    continue

            tech = pack["tech"]
            # ADX ve hacim filtresi
            if tech["adx"] < min_adx:
                dropped.append((sym, f"ADX {tech['adx']:.1f} < {min_adx}"))
                continue
            if vol_ok and pack["long"]["vol_ratio"] < 1.0:
                dropped.append((sym, f"Hacim x{pack['long']['vol_ratio']:.2f} < 1.0"))
                continue

            # seçimler
            if pack["long"]["score"] >= min_long:
                longs.append((sym, pack))
            if pack["short"]["score"] >= min_short:
                shorts.append((sym, pack))

        except Exception as e:
            errors.append((sym, str(e)))
            continue

    # sıralama
    key_funcs = {
        "Skor": lambda item: -max(item[1]["long"]["score"], item[1]["short"]["score"]),
        "ADX": lambda item: -item[1]["tech"]["adx"],
        "Hacim Oranı": lambda item: -item[1]["long"]["vol_ratio"],
        "RSI": lambda item: -item[1]["tech"]["rsi"],
        "MFI": lambda item: -item[1]["tech"]["mfi"],
    }
    longs.sort(key=lambda x: (key_funcs[sort_key](x),))
    shorts.sort(key=lambda x: (key_funcs[sort_key](x),))

    t1, t2, t3 = st.tabs(["🟢 Long Fırsatlar", "🔴 Short Fırsatlar", "ℹ️ Raporlar"])

    with t1:
        st.subheader(f"Long Fırsatlar • {timeframe} • {len(longs)} adet")
        if longs:
            # CSV
            tbl = pd.DataFrame([{
                "symbol": s, "price": p["tech"]["price"], "score": p["long"]["score"],
                "badges": ", ".join(p["long"]["badges"]), "adx": p["tech"]["adx"],
                "rsi": p["tech"]["rsi"], "mfi": p["tech"]["mfi"],
                "vol_ratio": p["long"]["vol_ratio"],
                "support": p["long"]["support"], "resistance": p["long"]["resistance"]
            } for s,p in longs])
            st.download_button("Long CSV indir", tbl.to_csv(index=False).encode("utf-8"), "long_signals.csv", "text/csv")

        for sym, pack in longs:
            with st.container(border=True):
                c1,c2 = st.columns([2,3], vertical_alignment="top")
                with c1:
                    c = pack["long"]; t = pack["tech"]
                    st.markdown(f"### **{sym}**  |  Skor **{c['score']}/10**")
                    m1,m2,m3,m4 = st.columns(4)
                    m1.metric("Fiyat", f"{t['price']:.4f}")
                    m2.metric("Destek", "-" if not c["support"] else f"{c['support']:.4f}")
                    m3.metric("Direnç", "-" if not c["resistance"] else f"{c['resistance']:.4f}")
                    m4.metric("Hacim Oranı", f"x{c['vol_ratio']:.2f}", "OK" if c["vol_ratio"]>=1.0 else "LOW")
                    st.write(" ".join([("🟢 " + b) for b in c["badges"]]))
                    st.markdown("**Nedenler**"); st.write("- " + "\n- ".join(c["reasons"]))
                    txt = openai_comment(sym, "long", pack) or local_comment(sym, "long", pack)
                    with st.expander("🤖 Yapay Zekâ Yorumu"):
                        st.write(txt)
                    with st.expander("Teknik Özeti"):
                        st.write(f"ADX {t['adx']:.1f} | DI+ {t['pdi']:.1f} / DI- {t['mdi']:.1f} | RSI {t['rsi']:.1f} | MFI {t['mfi']:.1f} | ROC {t['roc']:.1f} | MACD hist {t['macd_hist']:.4f}")

                    # Telegram (yeni sinyal)
                    if tg_enable and tg_token and tg_chatid:
                        key = f"{sym}|{timeframe}|LONG|{c['score']}"
                        if key not in st.session_state.sent:
                            msg = (f"*{sym}* LONG | Skor *{c['score']}/10*\n"
                                   f"Fiyat:{t['price']:.4f} Hacim:x{c['vol_ratio']:.2f}\n"
                                   f"ADX {t['adx']:.1f} RSI {t['rsi']:.1f} MFI {t['mfi']:.1f}")
                            if telegram_send(tg_token, tg_chatid, msg):
                                st.session_state.sent.add(key); st.success("Telegram: gönderildi (yeni).")
                            else:
                                st.warning("Telegram gönderilemedi.")
                with c2:
                    st.plotly_chart(mini_chart(pack["df"].tail(200), sym), use_container_width=True)

    with t2:
        st.subheader(f"Short Fırsatlar • {timeframe} • {len(shorts)} adet")
        if shorts:
            tbl = pd.DataFrame([{
                "symbol": s, "price": p["tech"]["price"], "score": p["short"]["score"],
                "badges": ", ".join(p["short"]["badges"]), "adx": p["tech"]["adx"],
                "rsi": p["tech"]["rsi"], "mfi": p["tech"]["mfi"],
                "vol_ratio": p["short"]["vol_ratio"],
                "support": p["short"]["support"], "resistance": p["short"]["resistance"]
            } for s,p in shorts])
            st.download_button("Short CSV indir", tbl.to_csv(index=False).encode("utf-8"), "short_signals.csv", "text/csv")

        for sym, pack in shorts:
            with st.container(border=True):
                c1,c2 = st.columns([2,3], vertical_alignment="top")
                with c1:
                    c = pack["short"]; t = pack["tech"]
                    st.markdown(f"### **{sym}**  |  Skor **{c['score']}/10**")
                    m1,m2,m3,m4 = st.columns(4)
                    m1.metric("Fiyat", f"{t['price']:.4f}")
                    m2.metric("Destek", "-" if not c["support"] else f"{c['support']:.4f}")
                    m3.metric("Direnç", "-" if not c["resistance"] else f"{c['resistance']:.4f}")
                    m4.metric("Hacim Oranı", f"x{c['vol_ratio']:.2f}", "OK" if c["vol_ratio"]>=1.0 else "LOW")
                    st.write(" ".join([("🔴 " + b) for b in c["badges"]]))
                    st.markdown("**Nedenler**"); st.write("- " + "\n- ".join(c["reasons"]))
                    txt = openai_comment(sym, "short", pack) or local_comment(sym, "short", pack)
                    with st.expander("🤖 Yapay Zekâ Yorumu"):
                        st.write(txt)
                    with st.expander("Teknik Özeti"):
                        st.write(f"ADX {t['adx']:.1f} | DI+ {t['pdi']:.1f} / DI- {t['mdi']:.1f} | RSI {t['rsi']:.1f} | MFI {t['mfi']:.1f} | ROC {t['roc']:.1f} | MACD hist {t['macd_hist']:.4f}")

                    if tg_enable and tg_token and tg_chatid:
                        key = f"{sym}|{timeframe}|SHORT|{c['score']}"
                        if key not in st.session_state.sent:
                            msg = (f"*{sym}* SHORT | Skor *{c['score']}/10*\n"
                                   f"Fiyat:{t['price']:.4f} Hacim:x{c['vol_ratio']:.2f}\n"
                                   f"ADX {t['adx']:.1f} RSI {t['rsi']:.1f} MFI {t['mfi']:.1f}")
                            if telegram_send(tg_token, tg_chatid, msg):
                                st.session_state.sent.add(key); st.success("Telegram: gönderildi (yeni).")
                            else:
                                st.warning("Telegram gönderilemedi.")
                with c2:
                    st.plotly_chart(mini_chart(pack["df"].tail(200), sym), use_container_width=True)

    with t3:
        if errors:
            with st.expander("Hata veren semboller (ilk 30)"):
                st.dataframe(pd.DataFrame(errors[:30], columns=["symbol","error"]))
        if dropped:
            with st.expander("Neden elendi? (ilk 80)"):
                st.dataframe(pd.DataFrame(dropped[:80], columns=["symbol","reason"]))

else:
    st.info("Sol panelden kriterleri seçip **Taramayı Başlat**’a tıklayın. İsterseniz `Sinyal SON mumda olsun` ile daha sıkı filtre uygulayabilirsiniz.")