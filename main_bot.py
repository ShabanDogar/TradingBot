"""
main_bot.py  —  Swing Trading Engine v4
==========================================
Multi-asset swing scanner (4H + Daily) with support/resistance analysis.
Shaban 10-phase methodology:
  1. Multi-timeframe trend analysis (SMA50/200, EMA alignment)
  2. Key support/resistance detection from price action
  3. RSI momentum assessment
  4. Setup type classification (pullback / breakout / bounce)
  5. Risk-reward calculation (minimum 1:2)
  6. Position sizing ($1.50 risk / $100 allocation)
  7. Market hours verification
  8. API market status check before execution
  9. Position monitoring with P&L, distance to SL/TP, days held
 10. Auto-execution of best scoring setup via REST API

Endpoints:
  /swing/scan          — scan all assets, return ranked setups
  /swing/auto-execute  — "find me a trade" — auto-best execution
  /swing/positions     — monitor open positions
  /swing/status        — overall system status
  /swing/levels/{epic} — support/resistance levels + patterns
  /signals/{epic}      — raw indicator data
  /run                 — manual trading tick
  /positions           — raw positions from broker
"""
from __future__ import annotations
import os
try:
    from dotenv import load_dotenv
    load_dotenv(override=False)
except ImportError:
    pass

import math, json, time, re, asyncio, logging, threading
from abc import ABC, abstractmethod
from contextlib import asynccontextmanager
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Optional, Dict, Any, Tuple, List

import httpx, numpy as np, pandas as pd
from fastapi import FastAPI, HTTPException, Header, Depends
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from apscheduler.schedulers.asyncio import AsyncIOScheduler

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(level=os.getenv("LOG_LEVEL","INFO").upper(),
                    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
log = logging.getLogger("scalpbot")

# ── Config ────────────────────────────────────────────────────────────────────
class Config:
    EXCHANGE_TYPE    = os.getenv("EXCHANGE_TYPE","capital").lower()
    CAPITAL_BASE_URL = os.getenv("CAPITAL_BASE_URL",
                       "https://demo-api-capital.backend-capital.com").rstrip("/")
    CAPITAL_API_KEY  = os.getenv("CAPITAL_API_KEY","")
    CAPITAL_IDENTIFIER = os.getenv("CAPITAL_IDENTIFIER","")
    CAPITAL_PASSWORD = os.getenv("CAPITAL_PASSWORD","")

    _raw  = os.getenv("EPICS") or os.getenv("EPIC","BTCUSD")
    EPICS: List[str] = [e.strip().upper() for e in _raw.split(",") if e.strip()]

    RESOLUTION     = os.getenv("RESOLUTION","MINUTE")
    CANDLES        = int(os.getenv("CANDLES","200"))
    ADX_MIN        = float(os.getenv("ADX_MIN","25"))       # ignore weak trends
    SL_ATR_MULT    = float(os.getenv("SL_ATR_MULT","1.5"))  # SL = 1.5 × ATR
    TP_ATR_MULT    = float(os.getenv("TP_ATR_MULT","2.0"))  # TP = 2.0 × ATR

    OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY","")
    OPENROUTER_MODEL   = os.getenv("OPENROUTER_MODEL","openai/gpt-4o-mini")
    OPENROUTER_URL     = "https://openrouter.ai/api/v1/chat/completions"

    RISK_PCT           = float(os.getenv("RISK_PCT","0.005"))
    SWING_ALLOCATION   = float(os.getenv("SWING_ALLOCATION","0"))  # 0 = use full balance
    BROKER_TOKEN       = os.getenv("BROKER_TOKEN","")
    PORT               = int(os.getenv("PORT","7860"))
    LOOP_SECONDS       = int(os.getenv("LOOP_SECONDS","3600"))
    RUN_ON_START       = os.getenv("RUN_ON_START","false").lower()=="true"
    MAX_TRADES_PER_DAY = int(os.getenv("MAX_TRADES_PER_DAY","10"))
    MAX_DAILY_LOSS     = float(os.getenv("MAX_DAILY_LOSS","20"))
    TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN","")
    TELEGRAM_CHAT_ID   = os.getenv("TELEGRAM_CHAT_ID","")
    NOTIFY_ON_BOOT     = os.getenv("NOTIFY_ON_BOOT","true").lower()=="true"
    # SKIP_AI=true  → Python decides everything, no OpenRouter call (faster + no hallucination)
    # SKIP_AI=false → Python pre-selects winner, AI confirms sizing (default)
    SKIP_AI            = os.getenv("SKIP_AI","false").lower()=="true"
    HTTP_TIMEOUT       = httpx.Timeout(15.0, connect=6.0)
    MAX_RETRIES        = 3

    # New config options
    BOT_MODE           = os.getenv("BOT_MODE", "AUTO").upper()  # AUTO or MANUAL
    MTF_15M_CANDLES    = int(os.getenv("MTF_15M_CANDLES", "100"))
    MTF_30M_CANDLES    = int(os.getenv("MTF_30M_CANDLES", "100"))
    MTF_1H_CANDLES     = int(os.getenv("MTF_1H_CANDLES", "168"))
    MTF_MIN_CONFIDENCE = int(os.getenv("MTF_MIN_CONFIDENCE", "80"))
    MAX_TRADES_PER_HOUR = int(os.getenv("MAX_TRADES_PER_HOUR", "1"))
    MIN_RR_RATIO       = float(os.getenv("MIN_RR_RATIO", "2.0"))
    PREFER_RR_RATIO    = float(os.getenv("PREFER_RR_RATIO", "3.0"))
    MAX_POSITIONS      = int(os.getenv("MAX_POSITIONS", "3"))

CFG = Config()

# Per-instrument pip size (for min deal size calculations only — SL/TP now ATR-based)
_INST_PIP: Dict[str,float] = {
    "BTC":0.1,"ETH":0.01,"XRP":0.0001,"SOL":0.01,"LTC":0.01,
    "EUR":0.0001,"GBP":0.0001,"USD":0.0001,"JPY":0.01,
    "GOLD":0.01,"US500":0.01,
}
def pip_size(epic: str) -> float:
    e = epic.upper()
    v = os.getenv(f"{e}_PIP_SIZE")
    if v: return float(v)
    for k,p in _INST_PIP.items():
        if e.startswith(k): return p
    return float(os.getenv("PIP_SIZE","0.01"))

# ── System prompt — AI receives pre-selected winner from Python ───────────────
# Python already ran all rule checks (ADX≥25, EMA, VWAP). The AI only
# confirms sizing and checks for anything Python cannot see (macro risk,
# open position conflict). This eliminates hallucination on indicator values.
SYSTEM_PROMPT = """You are a trade execution confirmation agent for a demo account.
Python's risk engine has ALREADY screened all instruments and pre-selected the single best setup.
You exist only to confirm sizing and detect open-position conflicts — NOT to re-verify rules.

═══════════════════════════════════════════════════════════════
RULES (hard-coded, must follow exactly):
═══════════════════════════════════════════════════════════════
[RULE-1] HIGH_IMPACT_NEWS → HOLD (if high_impact_news == true)
[RULE-2] NO PYTHON SELECTION → HOLD (if python_selected == null)
[RULE-3] TRADE ON SAME SYMBOL EXISTS → HOLD (check open_positions)
[RULE-4] POSITION SIZING → compute lot_size then stop_loss / take_profit
[RULE-5] LOT TOO SMALL → HOLD (if lot_size < 0.001)

IMPORTANT — Python has ALREADY verified these for python_selected:
  ✓ ADX ≥ 25  (value: {python_selected.adx})
  ✓ EMA9 vs EMA21 aligned correctly
  ✓ Price vs VWAP in correct direction
  ✓ SL/TP distances calculated from ATR
You MUST TRUST python_selected.adx. Do not look at raw ADX values.

═══════════════════════════════════════════════════════════════
WHEN python_selected IS PRESENT:
═══════════════════════════════════════════════════════════════
1. Check if any open_positions contains python_selected.symbol → HOLD.
2. If clear: action = python_selected.direction (BUY or SELL — use as-is).
3. lot_size: set to 0 — Python will compute it server-side.
4. stop_loss  = python_selected.sl_distance
   take_profit = python_selected.tp_distance

═══════════════════════════════════════════════════════════════
OUTPUT FORMAT (return ONLY this JSON — no markdown, no extra text):
═══════════════════════════════════════════════════════════════
{"action":"BUY|SELL|HOLD","symbol":"SYMBOL_OR_NONE","reasoning":"one sentence","risk_status":"NORMAL|PROTECTION_MODE_TRIGGERED","execution_details":{"lot_size":0.000,"stop_loss":0.00,"take_profit":0.00}}"""

# ── Indicators ────────────────────────────────────────────────────────────────
def ema(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(span=n, adjust=False).mean()

def sma(s: pd.Series, n: int) -> pd.Series:
    return s.rolling(window=n).mean()

def rsi(s: pd.Series, n: int=14) -> pd.Series:
    d=s.diff(); g=d.clip(lower=0.); l=-d.clip(upper=0.)
    return 100-(100/(1+g.ewm(alpha=1/n,adjust=False,min_periods=n).mean()/
                     l.ewm(alpha=1/n,adjust=False,min_periods=n).mean().replace(0,np.nan)))

def _atr_series(h,lo,c,n=14):
    pc=c.shift()
    tr=pd.concat([(h-lo),(h-pc).abs(),(lo-pc).abs()],axis=1).max(axis=1)
    return tr.ewm(alpha=1/n,adjust=False,min_periods=n).mean()

def adx_indicator(h: pd.Series, lo: pd.Series, c: pd.Series, n: int=14) -> pd.Series:
    ph,pl,pc = h.shift(),lo.shift(),c.shift()
    tr   = pd.concat([(h-lo),(h-pc).abs(),(lo-pc).abs()],axis=1).max(axis=1)
    up   = h-ph; dn = pl-lo
    pdm  = pd.Series(np.where((up>dn)&(up>0),up,0.), index=h.index)
    ndm  = pd.Series(np.where((dn>up)&(dn>0),dn,0.), index=h.index)
    atr_s = tr.ewm(alpha=1/n,adjust=False,min_periods=n).mean()
    pdi   = 100*pdm.ewm(alpha=1/n,adjust=False,min_periods=n).mean()/atr_s
    ndi   = 100*ndm.ewm(alpha=1/n,adjust=False,min_periods=n).mean()/atr_s
    dx    = 100*(pdi-ndi).abs()/(pdi+ndi).replace(0,np.nan)
    return dx.ewm(alpha=1/n,adjust=False,min_periods=n).mean()

def vwap_series(h,lo,c,vol) -> pd.Series:
    tp = (h+lo+c)/3
    return (tp*vol).cumsum()/vol.cumsum().replace(0,np.nan) if vol.sum()>0 else tp.expanding().mean()

def macd_series(s: pd.Series, fast: int=12, slow: int=26, signal: int=9):
    ema_f = s.ewm(span=fast, adjust=False).mean()
    ema_s = s.ewm(span=slow, adjust=False).mean()
    line = ema_f - ema_s
    sig = line.ewm(span=signal, adjust=False).mean()
    hist = line - sig
    return line, sig, hist

def last_f(s: pd.Series) -> Optional[float]:
    v=s.dropna(); return round(float(v.iloc[-1]),6) if len(v) else None

# ── HTTP ──────────────────────────────────────────────────────────────────────
def http_req(client,method,url,retries=CFG.MAX_RETRIES,**kw):
    last=None
    for i in range(1,retries+1):
        try: return client.request(method,url,**kw)
        except (httpx.ConnectError,httpx.ReadTimeout,httpx.ConnectTimeout,
                httpx.RemoteProtocolError) as e:
            last=e; time.sleep(0.6*i)
    raise ConnectionError(f"{url} unreachable: {last}")

# ── Exchange abstraction ──────────────────────────────────────────────────────
class BaseExchange(ABC):
    name: str = "base"
    def connect(self) -> None: pass
    @abstractmethod
    def get_signals(self, epic: str) -> Dict[str,Any]: ...
    @abstractmethod
    def get_open_positions(self) -> List[Dict[str,Any]]: ...
    @abstractmethod
    def execute_trade(self, epic: str, direction: str, size: float,
                      sl_distance: float, tp_distance: float) -> Dict[str,Any]: ...
    @abstractmethod
    def close_position(self, deal_id: str) -> Dict[str,Any]: ...
    @abstractmethod
    def get_balance(self) -> Dict[str,Any]: ...

    @staticmethod
    def round_down(size, step):
        if step<=0: step=0.001
        r=math.floor(size/step)*step
        dec=max(0,int(round(-math.log10(step)))) if step<1 else 0
        return round(r,dec)


class CapitalComExchange(BaseExchange):
    name="capital"
    def __init__(self):
        self._client=httpx.Client(base_url=CFG.CAPITAL_BASE_URL,timeout=CFG.HTTP_TIMEOUT)
        self._cst: Optional[str]=None
        self._sec: Optional[str]=None
        self._lock=threading.Lock()

    def connect(self): self._login()

    def _login(self):
        with self._lock:
            r=http_req(self._client,"POST","/api/v1/session",
                headers={"X-CAP-API-KEY":CFG.CAPITAL_API_KEY,"Content-Type":"application/json"},
                json={"identifier":CFG.CAPITAL_IDENTIFIER,"password":CFG.CAPITAL_PASSWORD,
                      "encryptedPassword":False})
            if r.status_code!=200: raise RuntimeError(f"Auth failed: {r.text}")
            self._cst=r.headers.get("CST"); self._sec=r.headers.get("X-SECURITY-TOKEN")
            log.info("Capital.com session OK.")

    def _hdrs(self): return {"X-CAP-API-KEY":CFG.CAPITAL_API_KEY,
        "CST":self._cst or "","X-SECURITY-TOKEN":self._sec or "","Content-Type":"application/json"}

    def _req(self,method,path,**kw):
        if not self._cst: self._login()
        r=http_req(self._client,method,path,headers=self._hdrs(),**kw)
        if r.status_code in(401,403): self._login(); r=http_req(self._client,method,path,headers=self._hdrs(),**kw)
        return r

    def _get(self,path,params=None):
        r=self._req("GET",path,params=params)
        if r.status_code!=200: raise RuntimeError(f"GET {path} → {r.status_code}: {r.text}")
        return r.json()

    def _market_rules(self,epic):
        data=self._get(f"/api/v1/markets/{epic}")
        rules=data.get("dealingRules",{}) or {}; snap=data.get("snapshot",{}) or {}
        min_sz=float((rules.get("minDealSize") or {}).get("value",0.001) or 0.001)
        step=float((rules.get("minSizeIncrement") or {}).get("value",min_sz) or min_sz)
        bid,offer=snap.get("bid"),snap.get("offer")
        price=((float(bid)+float(offer))/2 if bid and offer else float(bid) if bid else None)
        def to_dist(k):
            node=rules.get(k) or {}; v=node.get("value"); u=str(node.get("unit","POINTS")).upper()
            if v is None: return None
            return round(float(v)/100*price,4) if u=="PERCENTAGE" and price else float(v)
        # Also fetch percentage-based min stop for fallback
        min_pct = to_dist("minStopOrProfitDistance")
        min_norm = to_dist("minNormalStopOrLimitDistance")
        # Market status from snapshot
        market_status = str(snap.get("marketStatus", "UNKNOWN")).upper()
        return {"min_deal_size":min_sz,"size_step":step if step>0 else min_sz,
                "snapshot_price":price,
                "snapshot_bid":float(bid) if bid else None,
                "snapshot_offer":float(offer) if offer else None,
                "min_stop_distance":min_norm or min_pct or None,
                "max_stop_distance":to_dist("maxNormalStopOrLimitDistance") or to_dist("maxStopOrProfitDistance") or None,
                "market_status": market_status}

    @staticmethod
    def _to_df(payload):
        rows=[]
        for p in payload.get("prices",[]):
            def mid(n):
                if not n: return None
                vals=[v for v in(n.get("bid"),n.get("ask")) if v is not None]
                return sum(vals)/len(vals) if vals else None
            rows.append({"open":mid(p.get("openPrice")),"high":mid(p.get("highPrice")),
                         "low":mid(p.get("lowPrice")),"close":mid(p.get("closePrice")),
                         "volume":float(p.get("lastTradedVolume") or 0)})
        return pd.DataFrame(rows).dropna(subset=["open","high","low","close"]).reset_index(drop=True)

    def get_balance(self) -> Dict[str,Any]:
        data=self._get("/api/v1/accounts"); accs=data.get("accounts",[])
        if not accs: raise RuntimeError("No accounts.")
        a=next((x for x in accs if x.get("preferred")),accs[0])
        b=a.get("balance",{}) or {}
        return {"account_id":a.get("accountId"),"currency":a.get("currency"),
                "balance":float(b.get("balance",0) or 0),
                "available":float(b.get("available",0) or 0),
                "pnl":float(b.get("profitLoss",0) or 0)}

    def get_signals(self, epic: str, resolution: Optional[str] = None, candles: Optional[int] = None) -> Dict[str,Any]:
        res = resolution or CFG.RESOLUTION
        cand = candles or CFG.CANDLES
        prices=self._get(f"/api/v1/prices/{epic}",
                         params={"resolution":res,"max":cand})
        df=self._to_df(prices)
        if len(df)<30: raise RuntimeError(f"{epic}: only {len(df)} candles.")
        h,lo,c,vol=df["high"],df["low"],df["close"],df["volume"]
        rules=self._market_rules(epic)
        bal=self.get_balance()
        price=rules["snapshot_price"] or last_f(c)

        # Indicators
        e9  = last_f(ema(c,9))
        e21 = last_f(ema(c,21))
        rsi14=last_f(rsi(c,14))
        atr14=last_f(_atr_series(h,lo,c,14))
        adx14=last_f(adx_indicator(h,lo,c,14))
        vwap14=last_f(vwap_series(h,lo,c,vol))
        sma50 = last_f(sma(c, 50)) if len(c) >= 50 else None
        sma200 = last_f(sma(c, 200)) if len(c) >= 200 else None

        # ── SMA20 & MACD (Strategies 2 & 3) ──
        sma20 = last_f(sma(c, 20))
        macd_l, macd_sig, macd_hist = macd_series(c)
        macd_line     = last_f(macd_l)
        macd_signal   = last_f(macd_sig)
        macd_histogram = last_f(macd_hist)

        # Crossover detection (second-to-last value)
        def _prev(series):
            v = series.dropna()
            return float(v.iloc[-2]) if len(v) >= 2 else None

        prev_macd_line   = _prev(macd_l)
        prev_macd_signal = _prev(macd_sig)
        rsi_series       = rsi(c, 14)
        prev_rsi14_val   = _prev(rsi_series)

        macd_bullish_cross = (prev_macd_line is not None and prev_macd_signal is not None
                              and prev_macd_line < prev_macd_signal and macd_line > macd_signal)
        macd_bearish_cross = (prev_macd_line is not None and prev_macd_signal is not None
                              and prev_macd_line > prev_macd_signal and macd_line < macd_signal)
        rsi_cross_above_30 = prev_rsi14_val is not None and prev_rsi14_val < 30 and rsi14 >= 30
        rsi_cross_below_70 = prev_rsi14_val is not None and prev_rsi14_val > 70 and rsi14 <= 70

        # ── Divergence detection (last 20 bars) ──
        def _check_divergence(price_series, ind_series, lookback=20):
            p = price_series.dropna().tail(lookback).values
            ind = ind_series.dropna().tail(lookback).values
            if len(p) < lookback // 2 or len(ind) < lookback // 2:
                return False, False
            # Recent extreme vs prior period extreme
            recent_low_p   = np.min(p[-5:])
            prior_low_p    = np.min(p[-10:-5]) if len(p) >= 10 else recent_low_p
            recent_high_p  = np.max(p[-5:])
            prior_high_p   = np.max(p[-10:-5]) if len(p) >= 10 else recent_high_p
            recent_low_i   = np.min(ind[-5:])
            prior_low_i    = np.min(ind[-10:-5]) if len(ind) >= 10 else recent_low_i
            recent_high_i  = np.max(ind[-5:])
            prior_high_i   = np.max(ind[-10:-5]) if len(ind) >= 10 else recent_high_i
            bull_div = recent_low_p < prior_low_p and recent_low_i > prior_low_i
            bear_div = recent_high_p > prior_high_p and recent_high_i < prior_high_i
            return bool(bull_div), bool(bear_div)

        rsi_bull_div, rsi_bear_div   = _check_divergence(c, rsi_series) if len(rsi_series) >= 10 else (False, False)
        macd_bull_div, macd_bear_div = _check_divergence(c, macd_l) if len(macd_l) >= 10 else (False, False)

        # ── Candle patterns (last 3 candles) ──
        def _candle_patterns(df):
            result = {"bullish_engulfing": False, "bearish_engulfing": False, "hammer": False}
            if len(df) < 3: return result
            o = df["open"].values; hh = df["high"].values; ll = df["low"].values; cc = df["close"].values
            for i in range(-3, 0):
                idx = i
                body = abs(cc[idx] - o[idx])
                upper_wick = hh[idx] - max(cc[idx], o[idx])
                lower_wick = min(cc[idx], o[idx]) - ll[idx]
                total = hh[idx] - ll[idx]
                if total > 0 and body > 0:
                    if lower_wick >= 2 * body and upper_wick <= 0.3 * body:
                        result["hammer"] = True
                if i <= -2:
                    pi = idx - 1
                    if pi >= 0:
                        if cc[pi] < o[pi] and cc[idx] > o[idx] and o[idx] <= cc[pi] and cc[idx] >= o[pi]:
                            result["bullish_engulfing"] = True
                        if cc[pi] > o[pi] and cc[idx] < o[idx] and o[idx] >= cc[pi] and cc[idx] <= o[pi]:
                            result["bearish_engulfing"] = True
            return result

        patterns = _candle_patterns(df)

        # ── Volume spike ──
        vol_series = df["volume"]
        vol_sma = vol_series.rolling(20).mean()
        volume_spike = False
        volume_ratio = 1.0
        if len(vol_sma.dropna()) > 0:
            avg_vol = float(vol_sma.iloc[-1])
            cur_vol = float(vol_series.iloc[-1]) if len(vol_series) > 0 else 0
            volume_ratio = cur_vol / avg_vol if avg_vol > 0 else 1.0
            volume_spike = avg_vol > 0 and cur_vol > avg_vol * 1.5

        # Get support/resistance levels from current data
        try:
            levels = get_key_levels(df, price, order=3, cluster_pct=0.003)
        except Exception as e:
            log.warning("[%s] get_key_levels in get_signals failed: %s", epic, e)
            levels = {}

        # ATR-based risk distances
        sl_dist = round(CFG.SL_ATR_MULT * atr14, 4) if atr14 else None
        tp_dist = round(CFG.TP_ATR_MULT * atr14, 4) if atr14 else None

        # Enhanced dynamic direction-specific SL/TP
        sl_distance_buy = sl_dist
        tp_distance_buy = tp_dist
        sl_distance_sell = sl_dist
        tp_distance_sell = tp_dist
        nearest_support = levels.get("nearest_support", price * 0.95)
        nearest_resistance = levels.get("nearest_resistance", price * 1.05)
        second_support = levels.get("second_support", price * 0.93)
        second_resistance = levels.get("second_resistance", price * 1.07)

        if sl_dist and tp_dist:
            # BUY
            sl_dist_swing_buy = max(0.0001, price - nearest_support)
            tp_dist_swing_buy = max(0.0001, nearest_resistance - price)
            sl_distance_buy = round(min(sl_dist, sl_dist_swing_buy), 4)
            tp_distance_buy = round(max(tp_dist, tp_dist_swing_buy), 4)
            if sl_distance_buy > 0 and (tp_distance_buy / sl_distance_buy) < CFG.MIN_RR_RATIO:
                tp_dist_swing_buy_ext = max(0.0001, second_resistance - price)
                tp_distance_buy = round(max(tp_distance_buy, tp_dist_swing_buy_ext), 4)

            # SELL
            sl_dist_swing_sell = max(0.0001, nearest_resistance - price)
            tp_dist_swing_sell = max(0.0001, price - nearest_support)
            sl_distance_sell = round(min(sl_dist, sl_dist_swing_sell), 4)
            tp_distance_sell = round(max(tp_dist, tp_dist_swing_sell), 4)
            if sl_distance_sell > 0 and (tp_distance_sell / sl_distance_sell) < CFG.MIN_RR_RATIO:
                tp_dist_swing_sell_ext = max(0.0001, price - second_support)
                tp_distance_sell = round(max(tp_distance_sell, tp_dist_swing_sell_ext), 4)

        rr_ratio_buy = round(tp_distance_buy / sl_distance_buy, 2) if sl_distance_buy and sl_distance_buy > 0 else 0.0
        rr_ratio_sell = round(tp_distance_sell / sl_distance_sell, 2) if sl_distance_sell and sl_distance_sell > 0 else 0.0

        # Max safe size using ATR SL — cap at SWING_ALLOCATION if set
        avail_cap = min(bal["available"], CFG.SWING_ALLOCATION) if CFG.SWING_ALLOCATION > 0 else bal["available"]
        risk_budget=avail_cap*CFG.RISK_PCT
        max_safe=0.0
        if sl_dist and sl_dist>0:
            max_safe=self.round_down(risk_budget/sl_dist, rules["size_step"])

        return {
            "epic":epic,"price":round(float(price),6) if price else None,
            "ema9":e9,"ema21":e21,"rsi14":rsi14,"atr14":atr14,
            "adx14":adx14,"vwap":vwap14,
            "sma50":sma50,"sma200":sma200,
            "sma20":sma20,
            "macd_line":macd_line,"macd_signal":macd_signal,"macd_histogram":macd_histogram,
            "macd_bullish_cross":macd_bullish_cross,"macd_bearish_cross":macd_bearish_cross,
            "macd_bull_divergence":macd_bull_div,"macd_bear_divergence":macd_bear_div,
            "rsi_cross_above_30":rsi_cross_above_30,"rsi_cross_below_70":rsi_cross_below_70,
            "rsi_bull_divergence":rsi_bull_div,"rsi_bear_divergence":rsi_bear_div,
            "candle_patterns":patterns,
            "volume_spike":volume_spike,
            "volume_ratio":volume_ratio,
            "sl_distance":sl_dist,"tp_distance":tp_dist,
            "sl_distance_buy":sl_distance_buy,"tp_distance_buy":tp_distance_buy,
            "sl_distance_sell":sl_distance_sell,"tp_distance_sell":tp_distance_sell,
            "rr_ratio_buy":rr_ratio_buy,"rr_ratio_sell":rr_ratio_sell,
            "nearest_support":nearest_support,"nearest_resistance":nearest_resistance,
            "second_support":second_support,"second_resistance":second_resistance,
            "balance":bal["balance"],"available":bal["available"],
            "pnl":bal["pnl"],"equity":bal["balance"]+bal["pnl"],
            "max_safe_size":max_safe,
            "min_deal_size":rules["min_deal_size"],
            "size_step":rules["size_step"],
            "market_status": rules.get("market_status", "UNKNOWN"),
        }

    def get_signals_mtf(self, epic: str) -> Dict[str, Any]:
        """
        Fetches signals for 15M, 30M, and 1H timeframes.
        """
        tf_15m = self.get_signals(epic, resolution="MINUTE_15", candles=CFG.MTF_15M_CANDLES)
        tf_30m = self.get_signals(epic, resolution="MINUTE_30", candles=CFG.MTF_30M_CANDLES)
        tf_1h = self.get_signals(epic, resolution="HOUR", candles=CFG.MTF_1H_CANDLES)
        return {
            "tf_15m": tf_15m,
            "tf_30m": tf_30m,
            "tf_1h": tf_1h
        }

    def get_open_positions(self) -> List[Dict[str,Any]]:
        data=self._get("/api/v1/positions")
        out=[]
        for item in data.get("positions",[]):
            pos=item.get("position",{}) or {}; mkt=item.get("market",{}) or {}
            out.append({
                "deal_id":pos.get("dealId"),
                "epic":mkt.get("epic"),
                "direction":pos.get("direction"),
                "size":pos.get("size"),
                "entry_price":pos.get("level"),
                "current_profit":pos.get("profit"),
                "stop_level":pos.get("stopLevel"),
                "limit_level":pos.get("limitLevel"),
            })
        return out

    def close_position(self, deal_id: str) -> Dict[str,Any]:
        r=self._req("DELETE",f"/api/v1/positions/{deal_id}")
        if r.status_code not in(200,201,204):
            raise RuntimeError(f"Close failed: {r.status_code} {r.text}")
        try: return r.json()
        except: return {"status":"CLOSED","deal_id":deal_id}

    def _place_position(self, body, snap_price, orig_stop):
        last_err=""; retried=False
        # Keep the original profitDistance for retry (don't overwrite it)
        orig_tp = body.get("profitDistance", orig_stop * 1.33)
        # Use execution-price per direction for correct stop-distance calculation
        exec_price = body.get("_exec_price", snap_price)
        max_attempts = 3  # allow up to 2 retries
        for attempt in range(max_attempts):
            send={k:v for k,v in body.items() if not k.startswith("_")}
            r=self._req("POST","/api/v1/positions",json=send)
            if r.status_code in(200,201): body["_retried"]=retried; return r.json()
            last_err=r.text
            if r.status_code!=400: break
            if attempt >= max_attempts - 1: break  # last attempt → give up
            direction=body["direction"]
            mb=re.search(r"stoploss\.maxvalue[:\s]+([\d.]+)",last_err)
            ms=re.search(r"stoploss\.minvalue[:\s]+([\d.]+)",last_err)
            new_stop: Optional[float]=None
            if direction=="BUY" and mb and exec_price>0:
                md=exec_price-float(mb.group(1))
                if md>0: new_stop=round(md*0.97,4)
                log.warning("%s BUY stop $%.4f too far (max $%.4f) → $%.4f",
                            body["epic"],body["stopDistance"],md or 0,new_stop or 0)
            elif direction=="SELL" and ms and exec_price>0:
                md=float(ms.group(1))-exec_price
                if md>0: new_stop=round(md*1.03,4)
                log.warning("%s SELL stop $%.4f too close (min $%.4f) → $%.4f",
                            body["epic"],body["stopDistance"],md or 0,new_stop or 0)
            if not new_stop: break
            body["stopDistance"]=new_stop
            body["profitDistance"]=max(new_stop, orig_tp)
            retried=True
        raise RuntimeError(f"POST /api/v1/positions → {r.status_code}: {last_err}")

    def execute_trade(self, epic: str, direction: str, size: float,
                      sl_distance: float, tp_distance: float) -> Dict[str,Any]:
        direction=direction.upper()
        rules=self._market_rules(epic); bal=self.get_balance()
        if sl_distance<=0: raise ValueError("sl_distance = 0")
        min_sd=rules.get("min_stop_distance"); max_sd=rules.get("max_stop_distance")
        if min_sd and sl_distance<min_sd: sl_distance=min_sd
        if max_sd and sl_distance>max_sd: sl_distance=max_sd
        if min_sd and tp_distance<min_sd: tp_distance=min_sd
        # server-side risk clamp
        avail_cap = min(bal["available"], CFG.SWING_ALLOCATION) if CFG.SWING_ALLOCATION > 0 else bal["available"]
        risk_budget=avail_cap*CFG.RISK_PCT
        final_size=self.round_down(min(float(size),risk_budget/sl_distance),rules["size_step"])
        if final_size<rules["min_deal_size"]:
            return {"status":"REJECTED_LOCAL","reason":f"size {final_size} < min {rules['min_deal_size']}"}
        snap=rules.get("snapshot_price") or 0.
        # Use correct execution price per direction: BUY→offer, SELL→bid
        exec_price = rules.get("snapshot_offer") if direction=="BUY" else rules.get("snapshot_bid") or snap
        body={"epic":epic,"direction":direction,"size":final_size,"guaranteedStop":False,
              "stopDistance":round(sl_distance,4),"profitDistance":round(tp_distance,4),
              "_exec_price":exec_price}
        log.info("Order: %s",body)
        placed=self._place_position(body,snap,sl_distance)
        deal_ref=placed.get("dealReference"); confirm: Dict[str,Any]={}
        if deal_ref:
            try: confirm=self._get(f"/api/v1/confirms/{deal_ref}")
            except Exception as e: log.warning("Confirm failed: %s",e)
        return {"status":confirm.get("dealStatus","SUBMITTED"),"reason":confirm.get("reason"),
                "dealReference":deal_ref,"direction":direction,"size":final_size,
                "stopDistance":body["stopDistance"],"profitDistance":body["profitDistance"],
                "stop_auto_adjusted":body.get("_retried",False)}


class BybitExchange(BaseExchange):
    name="bybit"
    def __init__(self): self._c=httpx.Client(timeout=CFG.HTTP_TIMEOUT)
    def _s(self,w): raise NotImplementedError(f"BybitExchange.{w} not implemented.")
    def get_signals(self,epic): self._s("get_signals")
    def get_open_positions(self): self._s("get_open_positions")
    def execute_trade(self,epic,d,sz,sl,tp): self._s("execute_trade")
    def close_position(self,did): self._s("close_position")
    def get_balance(self): self._s("get_balance")


def make_exchange() -> BaseExchange:
    if CFG.EXCHANGE_TYPE=="capital": return CapitalComExchange()
    if CFG.EXCHANGE_TYPE=="bybit":   return BybitExchange()
    raise ValueError(f"Unknown EXCHANGE_TYPE: {CFG.EXCHANGE_TYPE}")

# ── Strategy Engine (3-strategy framework) ─────────────────────────────────────
"""
Three-strategy framework:
  1. EMA 9-21 Bounce Setup — pullback to EMA zone + reversal candle
  2. MACD + 20-SMA Pullback — pullback to 20-SMA + MACD signal crossover
  3. RSI + MACD Confluence — RSI leaving OB/OS + simultaneous MACD cross
Critical Filters: Zero Line Filter, Divergence detection
"""

def _ema_bounce_strategy(s: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """
    Strategy 1: EMA 9-21 Bounce
    Long: bullish trend (price>EMA9>EMA21), price pulls back INTO EMA9-EMA21 zone,
          bullish reversal candle + volume spike confirms bounce.
    Short: bearish trend (price<EMA9<EMA21), price pulls up into EMA9-EMA21 zone,
           bearish reversal candle.
    """
    price = s.get("price"); e9 = s.get("ema9"); e21 = s.get("ema21")
    if None in (price, e9, e21): return None
    atr14 = s.get("atr14") or 1

    # EMA alignment determines trend direction
    ema_bullish = e9 > e21
    ema_bearish = e9 < e21
    if not (ema_bullish or ema_bearish):
        return None  # EMAs crossed / flat — no clear trend

    spread = abs(e9 - e21)
    zone_threshold = max(spread * 0.4, atr14 * 0.1)
    lower_bound = min(e9, e21) - zone_threshold
    upper_bound = max(e9, e21) + zone_threshold
    in_zone = lower_bound <= price <= upper_bound
    if not in_zone:
        return None  # price outside EMA zone — no pullback

    patterns = s.get("candle_patterns", {}) or {}
    volume_spike = s.get("volume_spike", False)

    if ema_bullish:
        has_bullish_candle = patterns.get("bullish_engulfing", False) or patterns.get("hammer", False)
        base_score = 55
        if has_bullish_candle: base_score += 25
        if volume_spike: base_score += 20
        if has_bullish_candle or volume_spike:
            return {
                "strategy": "EMA 9-21 Bounce",
                "direction": "BUY", "entry": round(price, 4),
                "stop_loss": round(e21 - atr14 * 0.5, 4),
                "confidence": min(base_score, 99),
                "reason": f"Bullish EMA, price in bounce zone{' + bullish candle' if has_bullish_candle else ''}{' + volume spike' if volume_spike else ''}",
            }

    if ema_bearish:
        has_bearish_candle = patterns.get("bearish_engulfing", False)
        base_score = 55
        if has_bearish_candle: base_score += 25
        if volume_spike: base_score += 20
        if has_bearish_candle or volume_spike:
            return {
                "strategy": "EMA 9-21 Bounce",
                "direction": "SELL", "entry": round(price, 4),
                "stop_loss": round(e9 + atr14 * 0.5, 4),
                "confidence": min(base_score, 99),
                "reason": f"Bearish EMA, price in bounce zone{' + bearish candle' if has_bearish_candle else ''}{' + volume spike' if volume_spike else ''}",
            }
    return None


def _macd_sma_pullback_strategy(s: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """
    Strategy 2: MACD + 20-Period SMA Pullback
    Long: strong upward momentum, price pulls back to test 20-SMA,
          MACD signal line crosses ABOVE MACD line (bullish crossover).
    """
    price = s.get("price"); sma20 = s.get("sma20")
    macd_line = s.get("macd_line"); macd_signal = s.get("macd_signal")
    macd_bullish = s.get("macd_bullish_cross", False)
    atr14 = s.get("atr14") or 1
    e9 = s.get("ema9"); e21 = s.get("ema21")

    if None in (price, sma20, macd_line, macd_signal): return None

    # Must have upward momentum (price above 20-SMA, EMA bullish)
    uptrend = price > sma20 and (e9 is not None and e21 is not None and e9 > e21)

    if not uptrend: return None

    # Price must be near 20-SMA (pullback zone)
    dist_to_sma = abs(price - sma20) / max(price, 1)
    near_sma = dist_to_sma < 0.015  # within 1.5% of SMA20

    if not near_sma: return None

    # Entry signal: MACD signal line crosses above MACD line
    if macd_bullish:
        entry = round(price, 4)
        sl = round(sma20 - atr14 * 0.5, 4)  # Below 20-SMA + buffer
        confidence = 75
        return {
            "strategy": "MACD + 20-SMA Pullback",
            "direction": "BUY", "entry": entry, "stop_loss": sl,
            "confidence": confidence,
            "reason": f"Price pulled back to 20-SMA ({sma20:.4f}) with MACD bullish crossover",
        }
    return None


def _rsi_macd_confluence_strategy(s: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """
    Strategy 3: RSI + MACD Confluence
    Long: RSI crossing back ABOVE 30 (leaving oversold) + MACD bullish crossover.
    Short: RSI crossing back BELOW 70 (leaving overbought) + MACD bearish crossover.
    Zero Line Filter enforced here.
    Exit: Close if either indicator gives contrary signal.
    """
    price = s.get("price")
    rsi_cross_above = s.get("rsi_cross_above_30", False)
    rsi_cross_below = s.get("rsi_cross_below_70", False)
    macd_bullish = s.get("macd_bullish_cross", False)
    macd_bearish = s.get("macd_bearish_cross", False)
    macd_line = s.get("macd_line")
    atr14 = s.get("atr14") or 1
    e9 = s.get("ema9"); e21 = s.get("ema21")
    sma20 = s.get("sma20")

    if price is None: return None

    # ── Zero Line Filter ──
    # Never Long if MACD below zero; Never Short if MACD above zero
    macd_zero = macd_line > 0 if macd_line is not None else None

    # ── Long Setup ──
    if rsi_cross_above and macd_bullish:
        if macd_zero is False:  # MACD below zero — reject even on bullish cross
            return {
                "strategy": "RSI + MACD Confluence",
                "direction": "BLOCKED", "entry": None, "stop_loss": None,
                "confidence": 0,
                "reason": "Zero Line Filter: MACD below zero, long rejected",
            }
        # Determine SL: below 20-SMA or 21 EMA (whichever is lower)
        sl_candidate = None
        if sma20 is not None and e21 is not None:
            sl_candidate = min(sma20, e21)
        elif sma20 is not None:
            sl_candidate = sma20
        elif e21 is not None:
            sl_candidate = e21
        sl = round(sl_candidate - atr14 * 0.4, 4) if sl_candidate else round(price * 0.97, 4)
        entry = round(price, 4)
        return {
            "strategy": "RSI + MACD Confluence",
            "direction": "BUY", "entry": entry, "stop_loss": sl,
            "confidence": 85,
            "reason": f"RSI crossed above 30 + MACD bullish crossover — confluence confirmed",
        }

    # ── Short Setup ──
    if rsi_cross_below and macd_bearish:
        if macd_zero is True:  # MACD above zero — reject
            return {
                "strategy": "RSI + MACD Confluence",
                "direction": "BLOCKED", "entry": None, "stop_loss": None,
                "confidence": 0,
                "reason": "Zero Line Filter: MACD above zero, short rejected",
            }
        sl_candidate = None
        if sma20 is not None and e21 is not None:
            sl_candidate = max(sma20, e21)
        elif sma20 is not None:
            sl_candidate = sma20
        elif e21 is not None:
            sl_candidate = e21
        sl = round(sl_candidate + atr14 * 0.4, 4) if sl_candidate else round(price * 1.03, 4)
        entry = round(price, 4)
        return {
            "strategy": "RSI + MACD Confluence",
            "direction": "SELL", "entry": entry, "stop_loss": sl,
            "confidence": 85,
            "reason": f"RSI crossed below 70 + MACD bearish crossover — confluence confirmed",
        }

    return None


def evaluate_strategies_for_epic(s: Dict[str, Any]) -> Dict[str, Any]:
    """
    Run all 3 strategies against a single epic's signals.
    Applies Zero Line Filter universally across all strategies.
    Returns the best actionable setup (highest confidence) or a HOLD fallback.

    Also outputs divergence warnings as early trend-exhaustion signals.
    """
    result = {
        "strategy": None, "direction": "HOLD", "entry": None,
        "stop_loss": None, "confidence": 0, "reason": "No strategy triggered",
        "divergence_warning": False,
    }

    # ── Universal Zero Line Filter ──
    # NEVER open long if MACD below zero; NEVER open short if MACD above zero
    macd_line = s.get("macd_line")
    macd_zero_block_long  = macd_line is not None and macd_line < 0
    macd_zero_block_short = macd_line is not None and macd_line > 0

    s1 = _ema_bounce_strategy(s)
    s2 = _macd_sma_pullback_strategy(s)
    s3 = _rsi_macd_confluence_strategy(s)

    candidates = [c for c in (s1, s2, s3) if c and c.get("direction") not in ("HOLD", "BLOCKED")]

    # Apply Zero Line Filter to all candidates
    filtered = []
    for c in candidates:
        if c["direction"] == "BUY" and macd_zero_block_long:
            continue
        if c["direction"] == "SELL" and macd_zero_block_short:
            continue
        filtered.append(c)
    candidates = filtered
    if not candidates:
        return result

    # Pick highest confidence
    best = max(candidates, key=lambda x: x.get("confidence", 0))

    # ── Divergence warning ──
    rsi_bear_div = s.get("rsi_bear_divergence", False)
    macd_bear_div = s.get("macd_bear_divergence", False)
    rsi_bull_div = s.get("rsi_bull_divergence", False)
    macd_bull_div = s.get("macd_bull_divergence", False)
    has_div_warning = False
    if best["direction"] == "BUY" and (rsi_bear_div or macd_bear_div):
        has_div_warning = True  # bearish divergence warns of exhaustion on a long
    if best["direction"] == "SELL" and (rsi_bull_div or macd_bull_div):
        has_div_warning = True  # bullish divergence warns of exhaustion on a short

    result.update(best)
    result["divergence_warning"] = has_div_warning
    if has_div_warning:
        result["reason"] += " ⚠️ Divergence detected — trend may be exhausting"
        result["confidence"] = max(result["confidence"] - 15, 0)

    return result


def strategy_scored_selector(
    mtf_signals_by_epic: Dict[str, Dict],
    last_selected_epic: Optional[str] = None,
    high_impact_news: bool = False,
    bot_ref: Optional[Any] = None,
) -> Optional[Dict[str, Any]]:
    """
    Strategy-aware best-setup selector with multi-timeframe confirmation.
    Evaluates setups across 1H, 30M, and 15M timeframes.
    Applies 6-factor scoring and penalizes divergence and repeat/loss selections.
    """
    if high_impact_news:
        return None

    candidates = []
    for epic, mtf in mtf_signals_by_epic.items():
        s_1h = mtf.get("tf_1h")
        s_30m = mtf.get("tf_30m")
        s_15m = mtf.get("tf_15m")
        
        if not s_1h or not s_30m or not s_15m:
            continue

        res_1h = evaluate_strategies_for_epic(s_1h)
        dir_1h = res_1h["direction"]
        if dir_1h not in ("BUY", "SELL"):
            continue

        res_30m = evaluate_strategies_for_epic(s_30m)
        dir_30m = res_30m["direction"]
        # 30M must not oppose 1H
        if dir_30m != "HOLD" and dir_30m != dir_1h:
            continue

        res_15m = evaluate_strategies_for_epic(s_15m)
        dir_15m = res_15m["direction"]

        # Calculate combined confidence
        c_1h = res_1h["confidence"]
        c_30m = res_30m["confidence"] if dir_30m == dir_1h else 0
        c_15m = res_15m["confidence"] if dir_15m == dir_1h else 0

        combined_confidence = int(c_1h * 0.5 + c_30m * 0.35 + c_15m * 0.15)
        if dir_15m != "HOLD" and dir_15m != dir_1h:
            combined_confidence = max(0, combined_confidence - 15)

        # Check how many of the 3 strategies supported this direction on 1H
        s1 = _ema_bounce_strategy(s_1h)
        s2 = _macd_sma_pullback_strategy(s_1h)
        s3 = _rsi_macd_confluence_strategy(s_1h)
        
        strategies_triggered = 0
        for strat_res in (s1, s2, s3):
            if strat_res and strat_res.get("direction") == dir_1h:
                strategies_triggered += 1

        # Award confidence bonus if supported by at least 2 of the 3 existing strategies
        has_multi_strat_support = strategies_triggered >= 2
        if has_multi_strat_support:
            combined_confidence = min(100, combined_confidence + 10)

        # Minimum confidence check (85% if in recovery mode, else 80%)
        min_conf = 85 if (bot_ref and getattr(bot_ref, "in_recovery_mode", False)) else CFG.MTF_MIN_CONFIDENCE
        if combined_confidence < min_conf:
            continue

        # Get direction-specific enhanced SL/TP distances
        entry = res_1h.get("entry") or s_1h.get("price", 0)
        if dir_1h == "BUY":
            sl_distance = s_1h.get("sl_distance_buy") or s_1h.get("sl_distance") or 0
            tp_distance = s_1h.get("tp_distance_buy") or s_1h.get("tp_distance") or 0
            rr_ratio = s_1h.get("rr_ratio_buy") or (tp_distance / sl_distance if sl_distance > 0 else 0)
            stop_loss = round(entry - sl_distance, 4) if sl_distance > 0 else None
            take_profit = round(entry + tp_distance, 4) if tp_distance > 0 else None
        else:
            sl_distance = s_1h.get("sl_distance_sell") or s_1h.get("sl_distance") or 0
            tp_distance = s_1h.get("tp_distance_sell") or s_1h.get("tp_distance") or 0
            rr_ratio = s_1h.get("rr_ratio_sell") or (tp_distance / sl_distance if sl_distance > 0 else 0)
            stop_loss = round(entry + sl_distance, 4) if sl_distance > 0 else None
            take_profit = round(entry - tp_distance, 4) if tp_distance > 0 else None

        # Check MIN_RR_RATIO
        if rr_ratio < CFG.MIN_RR_RATIO:
            continue

        # 1. MTF Combined Confidence (35%)
        # already 0-100

        # 2. ADX (20%)
        adx = s_1h.get("adx14") or 0
        adx_score = min(adx, 50) / 50 * 100

        # 3. Volume Ratio (15%)
        volume_ratio = s_1h.get("volume_ratio", 1.0)
        vol_ratio_score = min(volume_ratio, 2.0) / 2.0 * 100

        # 4. Momentum / RSI (10%)
        rsi_val = s_1h.get("rsi14") or 50
        if dir_1h == "BUY":
            rsi_mom = max(0, rsi_val - 50) * 2
        else:
            rsi_mom = max(0, 50 - rsi_val) * 2
        rsi_score = min(rsi_mom, 100)

        # 5. Volatility Quality (10%)
        atr = s_1h.get("atr14") or 0
        vol_pct = (atr / entry * 100) if entry > 0 else 0
        if 0.5 <= vol_pct <= 3.0:
            vol_quality_score = 100
        elif 0.2 <= vol_pct < 0.5 or 3.0 < vol_pct <= 5.0:
            vol_quality_score = 50
        else:
            vol_quality_score = 0

        # 6. R:R Ratio (10%)
        if rr_ratio >= CFG.PREFER_RR_RATIO:
            rr_score = 100
        elif rr_ratio >= CFG.MIN_RR_RATIO:
            rr_score = 70
        else:
            rr_score = 0

        # Blended score
        score = (
            (combined_confidence * 0.35) +
            (adx_score * 0.20) +
            (vol_ratio_score * 0.15) +
            (rsi_score * 0.10) +
            (vol_quality_score * 0.10) +
            (rr_score * 0.10)
        )

        if res_1h.get("divergence_warning"):
            score -= 20

        # Avoid repeat selection penalty
        if last_selected_epic and epic.upper() == last_selected_epic.upper():
            score -= 15

        # Loss cooldown penalty
        if bot_ref and bot_ref.is_epic_penalized(epic):
            score -= 25

        # Multi-strategy support score bonus
        if has_multi_strat_support:
            score += 15

        tf_status = {
            "tf_1h": dir_1h,
            "tf_30m": dir_30m,
            "tf_15m": dir_15m
        }

        candidates.append({
            "epic": epic,
            "direction": dir_1h,
            "strategy": res_1h["strategy"] or "MTF Combined",
            "entry": entry,
            "stop_loss": stop_loss,
            "take_profit": take_profit,
            "sl_distance": round(sl_distance, 4),
            "tp_distance": round(tp_distance, 4),
            "rr_ratio": round(rr_ratio, 2),
            "confidence": combined_confidence,
            "strategy_score": round(score, 1),
            "adx": adx,
            "divergence_warning": res_1h.get("divergence_warning", False),
            "reason": res_1h["reason"],
            "tf_status": tf_status,
            "strategies_triggered": strategies_triggered,
            "alternatives": []
        })

    if not candidates:
        return None

    # Sort by score desc
    candidates = sorted(candidates, key=lambda x: x["strategy_score"], reverse=True)
    winner = candidates[0]
    
    # Track top 3 alternatives
    winner["alternatives"] = [c["epic"] for c in candidates[1:4]]
    
    log.info("Strategy selected: %s %s via %s (confidence=%d score=%.1f)",
             winner["direction"], winner["epic"], winner["strategy"],
             winner["confidence"], winner["strategy_score"])
    return winner


# ── AI Decision ───────────────────────────────────────────────────────────────
def python_select_best(
    mtf_signals_by_epic: Dict[str, Dict],
    high_impact_news: bool = False,
    cooldown_filter: Optional[callable] = None,
    last_selected_epic: Optional[str] = None,
    bot_ref: Optional[Any] = None,
) -> Optional[Dict[str, Any]]:
    """
    Two-tier best-setup selector:
      Tier 1 — Strategy Engine (Multi-timeframe confirmation and 6-factor scoring).
      Tier 2 — Fallback: ADX≥threshold, EMA aligned, price vs VWAP (using 1H).

    Returns the best candidate dict or None if no valid setup exists.
    """
    if high_impact_news:
        return None

    # ── Tier 1: Strategy-aware selection ──
    strategy_winner = strategy_scored_selector(
        mtf_signals_by_epic,
        last_selected_epic=last_selected_epic,
        high_impact_news=high_impact_news,
        bot_ref=bot_ref
    )
    if strategy_winner is not None:
        return strategy_winner

    # ── Tier 2: Traditional ADX/EMA/VWAP fallback ──
    candidates = []
    for epic, mtf in mtf_signals_by_epic.items():
        s = mtf.get("tf_1h")
        if not s:
            continue
        adx   = s.get("adx14") or 0
        e9    = s.get("ema9")
        e21   = s.get("ema21")
        price = s.get("price")
        vwap  = s.get("vwap")
        sl_d  = s.get("sl_distance")
        tp_d  = s.get("tp_distance")

        if adx < CFG.ADX_MIN:
            continue
        if None in (e9, e21, price, vwap, sl_d, tp_d):
            continue
        if sl_d <= 0 or tp_d <= 0:
            continue

        market_status = str(s.get("market_status", "")).upper()
        if market_status == "CLOSED":
            continue

        if price > vwap and e9 > e21:
            direction = "BUY"
        elif price < vwap and e9 < e21:
            direction = "SELL"
        else:
            continue

        atr = s.get("atr14") or 1
        ema_spread = abs(e9 - e21) / atr
        if ema_spread < 0.3:
            continue
        if direction == "BUY" and price < e21 + 0.3 * atr:
            continue
        if direction == "SELL" and price > e21 - 0.3 * atr:
            continue
            
        rr = round(tp_d / sl_d, 2) if sl_d > 0 else 0.0
        tf_status = {
            "tf_1h": direction,
            "tf_30m": "HOLD",
            "tf_15m": "HOLD"
        }
        
        candidates.append({
            "epic":       epic,
            "direction":  direction,
            "adx":        adx,
            "ema_spread": ema_spread,
            "sl_distance": sl_d,
            "tp_distance": tp_d,
            "rr_ratio":   rr,
            "price":      price,
            "vwap":       vwap,
            "ema9":       e9,
            "ema21":      e21,
            "strategy":   "Fallback ADX/EMA",
            "confidence": 50,
            "entry":      price,
            "stop_loss":  None,  # calculated downstream
            "take_profit": None, # calculated downstream
            "tf_status":  tf_status,
            "alternatives": []
        })

    if not candidates:
        return None

    winner = sorted(candidates,
                    key=lambda x: (x["adx"], x["ema_spread"]),
                    reverse=True)[0]

    # Track top 3 alternatives
    winner["alternatives"] = [c["epic"] for c in candidates if c["epic"] != winner["epic"]][:3]

    log.info("Fallback selected: %s %s  ADX=%.1f  EMA_spread=%.4f",
             winner["direction"], winner["epic"],
             winner["adx"], winner["ema_spread"])
    return winner


def ask_ai(
    signals_by_epic: Dict[str, Dict],
    open_positions:  List[Dict],
    account_balance: float,
    high_impact_news: bool,
    python_winner:   Optional[Dict],
) -> Dict[str, Any]:
    """
    AI receives Python's pre-selected winner. Its only job is to confirm
    sizing and check for anything Python cannot detect (open position conflict,
    macro context). This eliminates hallucination on ADX/EMA/VWAP numbers.
    """
    if not CFG.OPENROUTER_API_KEY:
        return _hold_resp("No OpenRouter API key — using Python-only mode.")

    # ── Build a clean context dict for the AI ──
    # python_selected is the SOURCE OF TRUTH — all_signals is reference only.
    ps = None
    if python_winner is not None:
        ps = dict(python_winner)                     # shallow copy
        ps["symbol"] = ps.pop("epic", "NONE")
        ps["python_verified_adx"] = ps.get("adx", 0) # explicit label for prompt
    user_msg = json.dumps({
        "account_balance":   round(account_balance, 2),
        "high_impact_news":  high_impact_news,
        "open_positions":    open_positions,
        "python_selected":   ps,                     # has "symbol" + "adx" verified
        "all_signals_context": {
            e: {"price": s.get("price"), "adx": s.get("adx14"),
                "ema9": s.get("ema9"), "ema21": s.get("ema21"),
                "vwap": s.get("vwap"), "rsi14": s.get("rsi14")}
            for e, s in signals_by_epic.items()
        },
    })

    body = {
        "model":           CFG.OPENROUTER_MODEL,
        "max_tokens":      300,
        "temperature":     0,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content": "CONFIRM OR REJECT:\n" + user_msg},
        ],
    }
    with httpx.Client(timeout=httpx.Timeout(35.0, connect=6.0)) as c:
        resp = http_req(c, "POST", CFG.OPENROUTER_URL,
                        headers={"Authorization": f"Bearer {CFG.OPENROUTER_API_KEY}",
                                 "Content-Type":  "application/json",
                                 "HTTP-Referer":  "https://scalpbot.local",
                                 "X-Title":       "Scalp Engine"},
                        json=body)
    if resp.status_code != 200:
        raise RuntimeError(f"OpenRouter {resp.status_code}: {resp.text[:200]}")
    text = ""
    try:
        text = resp.json()["choices"][0]["message"]["content"] or ""
    except Exception:
        pass
    text = (text.strip()
               .removeprefix("```json").removeprefix("```")
               .removesuffix("```").strip())
    try:
        d = json.loads(text)
        if "action"            not in d: d["action"] = "HOLD"
        if "execution_details" not in d:
            d["execution_details"] = {"lot_size": 0, "stop_loss": 0, "take_profit": 0}
        # --- AI override guard: if Python found a winner but AI says HOLD,
        #     log it clearly so we can debug model behaviour ---
        if python_winner and d["action"] == "HOLD":
            log.warning(
                "AI overrode Python's %s %s with HOLD. Reason: %s",
                python_winner["direction"], python_winner["epic"],
                d.get("reasoning", "—"),
            )
        return d
    except json.JSONDecodeError:
        log.warning("Unparseable AI output: %r", text[:200])
        return _hold_resp("Unparseable LLM output.")


def _hold_resp(reason: str) -> Dict[str, Any]:
    return {"action": "HOLD", "symbol": "NONE", "reasoning": reason,
            "risk_status": "NORMAL",
            "execution_details": {"lot_size": 0, "stop_loss": 0, "take_profit": 0}}


# ── Programmatic safety veto ───────────────────────────────────────────────────
def safety_veto(decision: Dict, signals_by_epic: Dict[str,Dict],
                high_impact_news: bool) -> Tuple[str,str]:
    """Final hard-check in Python — AI's decision can never skip these."""
    action = str(decision.get("action","HOLD")).upper()
    symbol = str(decision.get("symbol","NONE")).upper()

    if high_impact_news and action not in ("HOLD","CLOSE"):
        return "HOLD","VETO: high-impact news active"
    if action not in ("BUY","SELL","HOLD","CLOSE"):
        return "HOLD","VETO: unknown action"
    if action in ("BUY","SELL") and symbol!="NONE":
        sig=signals_by_epic.get(symbol)
        if not sig: return "HOLD",f"VETO: {symbol} not in signal batch"
        adx14=sig.get("adx14") or 0
        if adx14 < CFG.ADX_MIN:
            return "HOLD",f"VETO: {symbol} ADX={adx14:.1f} < {CFG.ADX_MIN}"
        e9,e21=sig.get("ema9"),sig.get("ema21")
        p,vwap=sig.get("price"),sig.get("vwap")
        if None in(e9,e21,p,vwap): return "HOLD",f"VETO: {symbol} missing indicators"
        if action=="BUY"  and not (p>vwap and e9>e21):
            return "HOLD",f"VETO: BUY needs price>VWAP and EMA9>EMA21"
        if action=="SELL" and not (p<vwap and e9<e21):
            return "HOLD",f"VETO: SELL needs price<VWAP and EMA9<EMA21"
    return action, str(decision.get("reasoning",""))

# ── Telegram ──────────────────────────────────────────────────────────────────
def _send_telegram(text: str) -> None:
    """Internal: send Telegram message synchronously (run in a thread)."""
    try:
        with httpx.Client(timeout=httpx.Timeout(5., connect=3.)) as c:
            http_req(c, "POST",
                     f"https://api.telegram.org/bot{CFG.TELEGRAM_BOT_TOKEN}/sendMessage",
                     retries=1,
                     json={"chat_id": CFG.TELEGRAM_CHAT_ID, "text": text,
                           "parse_mode": "HTML", "disable_web_page_preview": True})
    except Exception as e:
        log.warning("Telegram: %s unreachable: %s",
                    f"https://api.telegram.org/bot{CFG.TELEGRAM_BOT_TOKEN}/sendMessage", e)

def notify(text: str) -> None:
    """Non-blocking Telegram notification — fires in a daemon thread."""
    if not (CFG.TELEGRAM_BOT_TOKEN and CFG.TELEGRAM_CHAT_ID): return
    t = threading.Thread(target=_send_telegram, args=(text,), daemon=True)
    t.start()

def safe_lot(winner: Dict[str, Any], available: float) -> float:
    """Compute 0.5%-risk lot size from Python winner dict."""
    sl = winner.get("sl_distance") or 0
    if sl <= 0: return 0.0
    return round(math.floor((available * CFG.RISK_PCT / sl) * 1000) / 1000, 3)


# ── Risk governor ─────────────────────────────────────────────────────────────
class RiskGovernor:
    def __init__(self):
        self._lock=threading.Lock(); self.day: Optional[str]=None
        self.day_start_equity: Optional[float]=None
        self.trades_today=0; self.trades_by_epic: Dict[str,int]={}
        self.tripped=False; self.trip_reason=""
        self.cooldown_minutes=15
        self.last_exit_time: Dict[str,datetime]={}  # epic → timestamp of last exit
        self.trades_this_hour = 0
        self.current_hour: Optional[str] = None

    def evaluate(self,equity):
        with self._lock:
            event=None; today=datetime.now(timezone.utc).strftime("%Y-%m-%d")
            hour=datetime.now(timezone.utc).strftime("%Y-%m-%d-%H")
            
            if self.day!=today:
                if self.tripped: event="reset"
                self.day=today; self.day_start_equity=equity
                self.trades_today=0; self.trades_by_epic={}
                self.tripped=False; self.trip_reason=""

            if self.current_hour!=hour:
                self.current_hour=hour
                self.trades_this_hour=0

            if equity and not self.day_start_equity: self.day_start_equity=equity
            dpnl=(equity-self.day_start_equity if equity and self.day_start_equity else 0.)
            if self.tripped: return{"allowed":False,"reason":self.trip_reason,"event":event,"daily_pnl":dpnl}
            
            if self.trades_today>=CFG.MAX_TRADES_PER_DAY:
                self.tripped=True; self.trip_reason=f"Max {CFG.MAX_TRADES_PER_DAY} trades/day."
                return{"allowed":False,"reason":self.trip_reason,"event":"trip","daily_pnl":dpnl}

            if self.trades_this_hour>=CFG.MAX_TRADES_PER_HOUR:
                return{"allowed":False,"reason":f"Max {CFG.MAX_TRADES_PER_HOUR} trades/hour. Hourly limit reached.","event":None,"daily_pnl":dpnl}

            if CFG.MAX_DAILY_LOSS > 0 and dpnl<=-abs(CFG.MAX_DAILY_LOSS):
                self.tripped=True; self.trip_reason=f"Daily loss limit ({dpnl:.2f})."
                return{"allowed":False,"reason":self.trip_reason,"event":"trip","daily_pnl":dpnl}
            return{"allowed":True,"reason":"","event":event,"daily_pnl":dpnl}

    def record_trade(self,epic=""):
        with self._lock:
            self.trades_today+=1
            self.trades_this_hour+=1
            self.trades_by_epic[epic]=self.trades_by_epic.get(epic,0)+1

    def record_exit(self,epic=""):
        """Record the time a position was exited (for cooldown)"""
        with self._lock: self.last_exit_time[epic]=datetime.now(timezone.utc)

    def can_trade_epic(self,epic:str)->bool:
        """Cooldown: skip epic if it was exited within cooldown_minutes"""
        with self._lock:
            last=self.last_exit_time.get(epic)
            if not last: return True
            elapsed=(datetime.now(timezone.utc)-last).total_seconds()/60
            return elapsed>=self.cooldown_minutes

    def can_trade_this_hour(self) -> bool:
        with self._lock:
            hour=datetime.now(timezone.utc).strftime("%Y-%m-%d-%H")
            if self.current_hour!=hour:
                return True
            return self.trades_this_hour < CFG.MAX_TRADES_PER_HOUR

    def manual_resume(self):
        with self._lock: self.tripped=False; self.trip_reason=""

    def snapshot(self):
        return{"day":self.day,"trades_today":self.trades_today,"trades_by_epic":self.trades_by_epic,
               "max_trades_per_day":CFG.MAX_TRADES_PER_DAY,"day_start_equity":self.day_start_equity,
               "max_daily_loss":CFG.MAX_DAILY_LOSS,"tripped":self.tripped,"trip_reason":self.trip_reason}

# ── Bot ───────────────────────────────────────────────────────────────────────
def format_trade_report(winner: Dict[str, Any]) -> str:
    tf = winner.get("tf_status", {}) or {}
    tf_str = (
        f"1H: {tf.get('tf_1h', '—')} ✅ / "
        f"30M: {tf.get('tf_30m', '—')} {'✅' if tf.get('tf_30m') == tf.get('tf_1h') or tf.get('tf_30m') == 'HOLD' else '❌'} / "
        f"15M: {tf.get('tf_15m', '—')} {'✅' if tf.get('tf_15m') == tf.get('tf_1h') else '⚠️'}"
    )
    
    alts = winner.get("alternatives", [])
    alts_str = ", ".join(alts) if alts else "None"
    
    entry = winner.get("entry") or 0.0
    tp_dist = winner.get("tp_distance") or 0.0
    direction = winner.get("direction", "BUY")
    tp = entry + tp_dist if direction == "BUY" else entry - tp_dist
    
    report = (
        f"<b>📊 Trade Execution Report</b>\n"
        f"1. Selected Coin: <b>{winner.get('epic')}</b> ({direction})\n"
        f"2. Strategy: {winner.get('strategy')}\n"
        f"3. Timeframe Confirmation: {tf_str}\n"
        f"4. Entry Price: {entry:.4f}\n"
        f"5. Stop Loss: {winner.get('stop_loss')}\n"
        f"6. Take Profit: {tp:.4f}\n"
        f"7. Risk-to-Reward Ratio: {winner.get('rr_ratio', 0.0)}:1\n"
        f"8. Confidence Score: {winner.get('confidence') or 0}%\n"
        f"9. Selection Reason: {winner.get('reason')}\n"
        f"10. Alternatives Considered: {alts_str}"
    )
    return report


class ScalpBot:
    def __init__(self,exchange:BaseExchange):
        self.exchange=exchange; self._lock=threading.Lock()
        self.governor=RiskGovernor(); self.last_tick: Dict[str,Any]={"status":"no-run-yet"}
        self.tick_count=0; self.news_active=False
        self._prev_open_epics: set = set()  # track epics that were open in previous tick
        self.open_positions_track: Dict[str, Dict] = {}
        self.post_loss_cooldown_until: Optional[datetime] = None
        self.stopped_out_epics_cooldown: Dict[str, datetime] = {}
        self.last_selected_epic: Optional[str] = None
        self.in_recovery_mode: bool = False

    def is_epic_penalized(self, epic: str) -> bool:
        until = self.stopped_out_epics_cooldown.get(epic.upper())
        if not until:
            return False
        return datetime.now(timezone.utc) < until

    def run_once(self) -> Dict[str,Any]:
        with self._lock:
            ts=datetime.now(timezone.utc).isoformat()
            result: Dict[str,Any]={"time":ts}
            try:
                # Loss recovery cooldown check
                if self.post_loss_cooldown_until:
                    remaining = (self.post_loss_cooldown_until - datetime.now(timezone.utc)).total_seconds()
                    if remaining > 0:
                        log.info("Skipping execution: post-loss recovery cooldown active. %.1fs remaining", remaining)
                        result["status"] = "ok"
                        result["reason"] = f"SKIPPED: post-loss recovery cooldown ({int(remaining)}s remaining)"
                        result["trade"] = {"status": "SKIPPED", "reason": "post-loss cooldown"}
                        self.tick_count += 1; self.last_tick = result; return result
                    else:
                        self.post_loss_cooldown_until = None

                # 1. Balance + governor
                bal=self.exchange.get_balance()
                equity=bal["balance"]+bal.get("pnl",0)
                gov=self.governor.evaluate(equity)
                result["governor"] = {
                    **self.governor.snapshot(),
                    "trades_this_hour": self.governor.trades_this_hour,
                    "max_trades_per_hour": CFG.MAX_TRADES_PER_HOUR
                }
                result["daily_pnl"]=round(gov.get("daily_pnl",0.),2)
                if gov.get("event")=="trip":
                    notify(f"🛑 <b>Circuit breaker</b>\n{gov['reason']}\nPaused until UTC midnight.")
                elif gov.get("event")=="reset":
                    notify("🟢 New day — breaker reset.")
                if not gov["allowed"]:
                    result["status"]="paused"; result["reason"]=gov["reason"]
                    self.tick_count+=1; self.last_tick=result; return result

                # 2. Fetch all signals (using MTF)
                mtf_signals_by_epic: Dict[str, Dict] = {}
                signals_by_epic: Dict[str, Dict] = {}  # 1H signals for display & fallback
                for epic in CFG.EPICS:
                    try:
                        mtf_data = self.exchange.get_signals_mtf(epic)
                        mtf_signals_by_epic[epic] = mtf_data
                        signals_by_epic[epic] = mtf_data["tf_1h"]
                    except Exception as e:
                        log.error("[%s] MTF signals failed: %s", epic, e)
                        
                result["signals"] = {
                    e: {
                        "price": s.get("tf_1h", {}).get("price"),
                        "ema9": s.get("tf_1h", {}).get("ema9"),
                        "ema21": s.get("tf_1h", {}).get("ema21"),
                        "rsi14": s.get("tf_1h", {}).get("rsi14"),
                        "atr14": s.get("tf_1h", {}).get("atr14"),
                        "adx14": s.get("tf_1h", {}).get("adx14"),
                        "vwap": s.get("tf_1h", {}).get("vwap"),
                        "sma20": s.get("tf_1h", {}).get("sma20"),
                        "macd_line": s.get("tf_1h", {}).get("macd_line"),
                        "macd_signal": s.get("tf_1h", {}).get("macd_signal"),
                        "macd_histogram": s.get("tf_1h", {}).get("macd_histogram"),
                        "macd_bullish_cross": s.get("tf_1h", {}).get("macd_bullish_cross"),
                        "macd_bearish_cross": s.get("tf_1h", {}).get("macd_bearish_cross"),
                        "rsi_cross_above_30": s.get("tf_1h", {}).get("rsi_cross_above_30"),
                        "rsi_cross_below_70": s.get("tf_1h", {}).get("rsi_cross_below_70"),
                        "sl_distance": s.get("tf_1h", {}).get("sl_distance"),
                        "tp_distance": s.get("tf_1h", {}).get("tp_distance")
                    }
                    for e, s in mtf_signals_by_epic.items()
                }

                # 3. Fetch open positions
                open_positions=[]
                try: open_positions=self.exchange.get_open_positions()
                except Exception as e: log.error("get_open_positions failed: %s",e)
                result["open_positions"]=open_positions

                # Track positions entry for loss recovery detection
                for p in open_positions:
                    ep = str(p.get("epic", "")).upper()
                    if ep not in self.open_positions_track:
                        self.open_positions_track[ep] = {
                            "epic": ep,
                            "direction": p.get("direction"),
                            "size": p.get("size"),
                            "entry_price": p.get("entry_price") or p.get("level"),
                        }

                # Detect exited positions
                current_epics={str(p.get("epic","")).upper() for p in open_positions}
                exited_epics=self._prev_open_epics-current_epics
                for ep in exited_epics:
                    self.governor.record_exit(ep)
                    
                    pos_info = self.open_positions_track.get(ep, {})
                    direction = pos_info.get("direction", "BUY")
                    entry = pos_info.get("entry_price")
                    
                    last_price = None
                    sig = signals_by_epic.get(ep)
                    if sig:
                        last_price = sig.get("price")
                        
                    is_loss = False
                    if entry and last_price:
                        if direction == "BUY" and last_price < entry:
                            is_loss = True
                        elif direction == "SELL" and last_price > entry:
                            is_loss = True
                            
                    if is_loss:
                        log.warning("Loss / SL hit detected on %s! Cooldown 30 min.", ep)
                        self.post_loss_cooldown_until = datetime.now(timezone.utc) + timedelta(minutes=30)
                        self.stopped_out_epics_cooldown[ep] = datetime.now(timezone.utc) + timedelta(minutes=120)
                        self.in_recovery_mode = True
                        notify(f"🛑 <b>Loss / SL Hit on {ep}</b>\n"
                               f"Direction: {direction}\n"
                               f"Entry: {entry}\n"
                               f"Estimated Exit: {last_price}\n"
                               f"30-min loss recovery cooldown active. {ep} penalized for 2h. Recovery trade requires 85% confidence.")
                    else:
                        notify(f"🎉 <b>Position closed on {ep}</b> (Profit or Manual close)")
                        
                    if ep in self.open_positions_track:
                        del self.open_positions_track[ep]
                        
                self._prev_open_epics=current_epics

                # 4. Python pre-selects the best setup
                coolable = {e:s for e,s in mtf_signals_by_epic.items()
                            if self.governor.can_trade_epic(e)}
                python_winner = python_select_best(
                    coolable,
                    high_impact_news=self.news_active,
                    last_selected_epic=self.last_selected_epic,
                    bot_ref=self
                )
                result["python_winner"] = python_winner

                if python_winner:
                    strat_name = python_winner.get("strategy", "Fallback ADX/EMA")
                    log.info("Python winner: %s %s via %s  ADX=%.1f",
                             python_winner["direction"], python_winner["epic"],
                             strat_name, python_winner.get("adx", 0))
                else:
                    log.info("Python: no valid setup this tick "
                             "(ADX<%.0f or EMA/VWAP not aligned)", CFG.ADX_MIN)

                # 5. Decision — Python-only mode or AI confirmation
                if CFG.SKIP_AI or not CFG.OPENROUTER_API_KEY:
                    if python_winner and not self.news_active:
                        strat_name = python_winner.get("strategy", "Fallback ADX/EMA")
                        entry = python_winner.get("entry")
                        sl = python_winner.get("stop_loss")
                        reason_parts = [f"Python-only via {strat_name}"]
                        if entry: reason_parts.append(f"entry={entry}")
                        if sl: reason_parts.append(f"SL={sl}")
                        reason_parts.append(f"ADX={python_winner.get('adx',0):.1f}")
                        if python_winner.get("divergence_warning"):
                            reason_parts.append("⚠️ divergence")
                        decision = {
                            "action":    python_winner["direction"],
                            "symbol":    python_winner["epic"],
                            "strategy":  strat_name,
                            "reasoning": " | ".join(reason_parts),
                            "risk_status": "NORMAL",
                            "execution_details": {
                                "lot_size":   safe_lot(python_winner, bal["available"]),
                                "stop_loss":  python_winner.get("sl_distance") or sl or 0,
                                "take_profit": python_winner.get("tp_distance", 0),
                            }
                        }
                    else:
                        decision = _hold_resp("Python: no valid setup" if not python_winner
                                              else "News lock active")
                    result["mode"] = "python_only"
                else:
                    decision = ask_ai(signals_by_epic, open_positions,
                                      bal["available"], self.news_active, python_winner)
                    result["mode"] = "ai_confirmed"

                result["ai_decision"] = decision

                # 6. Programmatic veto (final safety — always runs)
                action, reason = safety_veto(decision, signals_by_epic, self.news_active)
                result["action"] = action
                result["reason"] = reason
                if reason.startswith("VETO"):
                    log.warning("%s (decision said %s)", reason, decision.get("action"))

                symbol = str(decision.get("symbol", "NONE")).upper()
                ed     = decision.get("execution_details", {}) or {}

                # 7. Execute
                if action=="CLOSE" and symbol!="NONE":
                    pos=[p for p in open_positions if str(p.get("epic","")).upper()==symbol]
                    if pos:
                        r=self.exchange.close_position(pos[0]["deal_id"])
                        self.governor.record_exit(symbol)
                        result["trade"]=r
                        log.info("CLOSED %s: %s",symbol,r.get("status"))
                        notify(f"🔒 <b>CLOSE {symbol}</b>\n{reason}\nstatus: {r.get('status')}")
                    else:
                        result["trade"]={"status":"NO_OPEN_POSITION","symbol":symbol}

                elif action in("BUY","SELL") and symbol!="NONE":
                    sig=signals_by_epic.get(symbol,{})
                    sl_dist=float(ed.get("stop_loss") or sig.get("sl_distance") or 0)
                    tp_dist=float(ed.get("take_profit") or sig.get("tp_distance") or 0)
                    
                    avail_cap = min(bal["available"], CFG.SWING_ALLOCATION) if CFG.SWING_ALLOCATION > 0 else bal["available"]
                    py_lot = (python_winner and sl_dist>0 and
                              round(math.floor(avail_cap*CFG.RISK_PCT/sl_dist*1000)/1000, 3)) or 0
                    ai_size=float(py_lot or ed.get("lot_size") or sig.get("max_safe_size") or 0)
                    if sl_dist>0 and tp_dist>0 and ai_size>0:
                        trade=self.exchange.execute_trade(symbol,action,ai_size,sl_dist,tp_dist)
                        result["trade"]=trade
                        log.info("[%s] %s: %s",symbol,action,trade.get("status"))
                        if trade.get("status") in("ACCEPTED","SUBMITTED"):
                            self.governor.record_trade(symbol)
                            self.last_selected_epic = symbol
                            self.in_recovery_mode = False
                            
                            # Send 10-field trade execution report
                            report = format_trade_report(python_winner if python_winner and python_winner.get("epic") == symbol else {
                                "epic": symbol,
                                "direction": action,
                                "strategy": decision.get("strategy") or "Fallback ADX/EMA",
                                "entry": sig.get("price"),
                                "stop_loss": sig.get("price") - sl_dist if action == "BUY" else sig.get("price") + sl_dist,
                                "sl_distance": sl_dist,
                                "tp_distance": tp_dist,
                                "rr_ratio": round(tp_dist/sl_dist, 2) if sl_dist > 0 else 0,
                                "confidence": decision.get("confidence", 50) if isinstance(decision.get("confidence"), int) else 50,
                                "reason": reason,
                                "tf_status": python_winner.get("tf_status") if python_winner else {"tf_1h": action, "tf_30m": "HOLD", "tf_15m": "HOLD"},
                                "alternatives": python_winner.get("alternatives") if python_winner else []
                            })
                            notify(report)
                    else:
                        result["trade"]={"status":"SKIPPED","reason":"zero sl/tp/size from AI"}
                else:
                    result["trade"]={"status":"HOLD"}

                # Check if high-confidence setup was skipped
                if python_winner and python_winner.get("confidence", 0) >= CFG.MTF_MIN_CONFIDENCE and result.get("trade", {}).get("status") != "ACCEPTED" and result.get("trade", {}).get("status") != "SUBMITTED":
                    report = format_trade_report(python_winner)
                    skip_reason = result.get("reason") or "circuit breaker / risk restrictions"
                    report = f"⚠️ <b>SKIPPED HIGH-CONFIDENCE Setup Scan</b>\nReason: {skip_reason}\n\n" + report
                    notify(report)

                result["status"]="ok"
            except NotImplementedError as e:
                result["status"]="stub"; result["error"]=str(e)
            except Exception as e:
                result["status"]="error"; result["error"]=f"{type(e).__name__}: {e}"
                log.error("Tick error: %s",e)
            self.tick_count+=1; self.last_tick=result; return result

# ── Swing Trading System ───────────────────────────────────────────────────────
"""
Swing Trading Module
=====================
- Multi-timeframe analysis (4H + Daily)
- Support/resistance detection from price action
- Trend confirmation (SMA50/200, EMA alignment)
- RSI overbought/overshot detection
- Pullback-to-support and breakout-above-resistance setups
- $1.50 risk per trade (1.5% of $100 allocation)
- Max 2 simultaneous positions
- Position monitoring with days held, P&L, recommendations

Entry rules (Shaban methodology):
  1. Asset in clear uptrend (SMA50 > SMA200, price above both)
  2. Pullback to key support level OR consolidation near support
  3. RSI not overbought (below 70) for long entries
  4. Volume declining on pullback (exhaustion)
  5. Clear stop below recent swing low
  6. Minimum 1:2 risk-reward ratio

Exit rules:
  - Take-profit at next resistance level (1:2 R:R minimum)
  - Stop-loss below swing low (support break)
  - Early exit if RSI > 80 + price extended from SMA50
  - Time stop: exit if position hasn't moved in 14 days
"""

# ── Market hours ───────────────────────────────────────────────────────────────
# Capital.com stock trading hours: Mon-Thu 08:00-24:00 UTC, Fri 08:00-21:00 UTC
# This covers pre-market + regular + after-hours
US_STOCK_SYMBOLS = {"AAPL", "TSLA", "NVDA", "AMZN", "MSFT", "GOOGL", "META", "NFLX", "AMD", "INTC", "PYPL", "SQ"}

STOCK_MARKET_OPEN_UTC = 8 * 60    # 08:00 UTC
STOCK_MARKET_CLOSE_UTC = 21 * 60  # 21:00 UTC (Fri), 24*60 for Mon-Thu


def is_stock_market_open() -> bool:
    """Check if US stock market should be open (Mon-Fri within Capital.com hours)."""
    now = datetime.now(timezone.utc)
    weekday = now.weekday()
    if weekday >= 5:  # Saturday=5, Sunday=6
        return False
    minute_of_day = now.hour * 60 + now.minute
    close_utc = 24 * 60 if weekday < 4 else 21 * 60  # Mon-Thu close midnight, Fri close 21:00
    return STOCK_MARKET_OPEN_UTC <= minute_of_day <= close_utc


def is_crypto(epic: str) -> bool:
    """Check if epic is a crypto instrument"""
    crypto = {"BTCUSD", "ETHUSD", "XRPUSD", "SOLUSD", "ADAUSD", "DOGEUSD",
              "DOTUSD", "LINKUSD", "MATICUSD", "AVAXUSD", "UNIUSD", "ATOMUSD",
              "ALGOUSD", "FILUSD", "TRXUSD", "VETUSD", "XLMUSD", "LTCUSD",
              "BCHUSD", "ETCUSD", "XMRUSD", "EOSUSD"}
    return epic.upper() in crypto


def is_stock(epic: str) -> bool:
    """Check if epic is a US stock"""
    base = epic.upper().replace("USD", "").replace(".", "")
    return base in US_STOCK_SYMBOLS or base in {s.upper() for s in US_STOCK_SYMBOLS}


def market_open(epic: str, signals: Optional[Dict[str, Any]] = None) -> Tuple[bool, str]:
    """
    Check if market is open for the given epic.
    Uses Capital.com API's marketStatus when signals are provided (authoritative).
    Falls back to hardcoded hours for estimation when no signal data is available.
    """
    # Use API's authoritative marketStatus if available
    if signals is not None:
        status = str(signals.get("market_status", "")).upper()
        if status == "CLOSED":
            return False, f"Market closed per API"
        elif status in ("OPEN", "TRADEABLE", "REGULAR"):
            return True, f"Market open ({status})"
        # UNKNOWN or other → fall through to time-based check

    # Time-based fallback
    if is_crypto(epic):
        return True, "Crypto 24/7"
    if is_stock(epic):
        if is_stock_market_open():
            return True, "US market hours (Mon-Fri 08:00-21:00+ UTC)"
        return False, "US market closed (Mon-Fri 08:00-21:00 UTC)"
    return True, "Unknown asset — assuming 24/7"


# ── Support / Resistance Detection ─────────────────────────────────────────────
def find_local_extrema(df: pd.DataFrame, order: int = 5) -> Dict[str, List[float]]:
    """
    Find swing highs and lows from price action.
    'order' candles on each side required to confirm a swing point.
    Returns lists of support (low) and resistance (high) levels.
    """
    highs = df["high"].values
    lows = df["low"].values

    swing_highs = []
    swing_lows = []

    for i in range(order, len(df) - order):
        # Swing high: this high > all highs in +/- order window
        if all(highs[i] >= highs[i - j] for j in range(1, order + 1)) and \
           all(highs[i] >= highs[i + j] for j in range(1, order + 1)):
            swing_highs.append(float(highs[i]))

        # Swing low: this low < all lows in +/- order window
        if all(lows[i] <= lows[i - j] for j in range(1, order + 1)) and \
           all(lows[i] <= lows[i + j] for j in range(1, order + 1)):
            swing_lows.append(float(lows[i]))

    return {"resistance": swing_highs, "support": swing_lows}


def cluster_levels(levels: List[float], threshold_pct: float = 0.005) -> List[float]:
    """
    Cluster nearby price levels within threshold_pct of each other.
    Returns representative levels (mean of each cluster).
    """
    if not levels:
        return []

    sorted_levels = sorted(levels)
    clusters = [[sorted_levels[0]]]

    for level in sorted_levels[1:]:
        if abs(level - clusters[-1][-1]) / max(level, 1) <= threshold_pct:
            clusters[-1].append(level)
        else:
            clusters.append([level])

    return [sum(c) / len(c) for c in clusters]


def get_key_levels(df: pd.DataFrame, price: float, order: int = 5,
                   cluster_pct: float = 0.003) -> Dict[str, Any]:
    """
    Find nearest support and resistance levels around current price.
    Returns:
      - nearest_support: closest support below price
      - nearest_resistance: closest resistance above price
      - second_support: second support for deeper stops
      - second_resistance: second resistance for higher TPs
      - support_strength: how many swing lows at that level (1-3)
      - resistance_strength: how many swing highs at that level (1-3)
    """
    extrema = find_local_extrema(df, order=order)

    supports = sorted(cluster_levels(extrema["support"], cluster_pct))
    resistances = sorted(cluster_levels(extrema["resistance"], cluster_pct))

    # Find nearest support below price
    below = [s for s in supports if s < price]
    above_r = [r for r in resistances if r > price]

    nearest_support = below[-1] if below else price * 0.95
    second_support = below[-2] if len(below) >= 2 else nearest_support * 0.97
    nearest_resistance = above_r[0] if above_r else price * 1.05
    second_resistance = above_r[1] if len(above_r) >= 2 else nearest_resistance * 1.05

    # Count how many swing points confirm each level (within 0.5%)
    def count_near(level: float, pool: List[float], pct: float = 0.005) -> int:
        return sum(1 for p in pool if abs(p - level) / max(level, 1) <= pct)

    return {
        "nearest_support": round(nearest_support, 4),
        "second_support": round(second_support, 4),
        "nearest_resistance": round(nearest_resistance, 4),
        "second_resistance": round(second_resistance, 4),
        "support_strength": count_near(nearest_support, extrema["support"]),
        "resistance_strength": count_near(nearest_resistance, extrema["resistance"]),
        "swing_low_52w": round(min(extrema["support"][-20:]) if len(extrema["support"]) >= 20 else price * 0.9, 4),
        "swing_high_52w": round(max(extrema["resistance"][-20:]) if len(extrema["resistance"]) >= 20 else price * 1.1, 4),
    }


# ── Daily candle fetcher ───────────────────────────────────────────────────────
def fetch_daily_candles(exchange: BaseExchange, epic: str,
                        max_candles: int = 120) -> Optional[pd.DataFrame]:
    """Fetch daily candles for higher-timeframe support/resistance analysis."""
    try:
        prices = exchange._get(f"/api/v1/prices/{epic}",
                               params={"resolution": "DAY", "max": max_candles})
        df = exchange._to_df(prices)
        if len(df) < 30:
            log.warning("[SWING] %s: only %d daily candles available", epic, len(df))
            return None
        return df
    except Exception as e:
        log.warning("[SWING] %s daily fetch failed: %s", epic, e)
        return None


# ── Swing Trade Finder ─────────────────────────────────────────────────────────
SWING_CRYPTO = ["BTCUSD", "ETHUSD", "XRPUSD", "SOLUSD", "ADAUSD", "DOGEUSD"]
SWING_STOCKS = ["AAPL", "TSLA", "NVDA", "AMZN", "MSFT", "GOOGL", "META", "NFLX"]

# Combined scan list (prioritize crypto + tech stocks)
SWING_SCAN_LIST = SWING_CRYPTO + SWING_STOCKS


def evaluate_swing_setup(
    epic: str,
    signals: Dict[str, Any],
    exchange: BaseExchange,
    verbose: bool = False
) -> Optional[Dict[str, Any]]:
    """
    Comprehensive swing setup evaluation for a single asset.

    Uses Shaban's methodology:
    1. Trend identification (SMA50/200, EMA alignment)
    2. Support/resistance from 4H + Daily
    3. RSI for momentum/oversold
    4. Pullback or breakout detection
    5. Risk-reward calculation with $1.50 risk
    """
    price = signals.get("price")
    sma50 = signals.get("sma50")
    sma200 = signals.get("sma200")
    ema9 = signals.get("ema9")
    ema21 = signals.get("ema21")
    rsi14 = signals.get("rsi14")
    atr14 = signals.get("atr14")
    adx14 = signals.get("adx14")
    vwap = signals.get("vwap")

    if any(v is None for v in [price, sma50, sma200, ema9, ema21, rsi14, atr14, adx14]):
        return None

    # ── 1. Trend Analysis ──
    # Uptrend: SMA50 > SMA200, price above SMA50
    # Downtrend: SMA50 < SMA200, price below SMA50
    uptrend = sma50 > sma200 and price > sma50
    downtrend = sma50 < sma200 and price < sma50
    neutral_trend = not uptrend and not downtrend

    # EMA alignment
    ema_bullish = ema9 > ema21
    ema_bearish = ema9 < ema21

    # ── 2. Multi-timeframe Support/Resistance ──
    # Fetch daily candles for higher TF levels
    daily_df = fetch_daily_candles(exchange, epic, max_candles=90)

    # 4H levels
    try:
        prices_data = exchange._get(
            f"/api/v1/prices/{epic}",
            params={"resolution": CFG.RESOLUTION, "max": CFG.CANDLES}
        )
        df_4h = exchange._to_df(prices_data)
        levels_4h = get_key_levels(df_4h, price, order=3, cluster_pct=0.003)
    except Exception as e:
        log.warning("[SWING] %s 4H levels failed: %s", epic, e)
        levels_4h = {}

    # Daily levels
    levels_daily = {}
    if daily_df is not None and len(daily_df) >= 30:
        try:
            levels_daily = get_key_levels(daily_df, price, order=2, cluster_pct=0.005)
        except Exception as e:
            log.warning("[SWING] %s daily levels failed: %s", epic, e)

    # Combine levels (prefer daily for major zones, 4H for precision)
    nearest_support = levels_daily.get("nearest_support") or levels_4h.get("nearest_support", price * 0.95)
    nearest_resistance = levels_daily.get("nearest_resistance") or levels_4h.get("nearest_resistance", price * 1.05)
    swing_low = levels_4h.get("swing_low_52w", price * 0.93)
    swing_high = levels_4h.get("swing_high_52w", price * 1.07)

    # ── 3. RSI Assessment ──
    oversold = rsi14 < 35
    overbought = rsi14 > 70
    neutral_rsi = 35 <= rsi14 <= 70

    # ── 4. Setup Type Detection ──
    # Distance from support (as % of price)
    dist_to_support = (price - nearest_support) / price * 100 if nearest_support < price else 999
    dist_to_resistance = (nearest_resistance - price) / price * 100 if nearest_resistance > price else 999

    # Pullback to support: price near support in uptrend, RSI cooled
    pullback_to_support = (
        uptrend and
        dist_to_support < 3.0 and  # within 3% of support
        not overbought and
        ema_bullish
    )

    # Breakout above resistance: price breaking resistance in uptrend
    breakout_above = (
        uptrend and
        price > nearest_resistance * 0.995 and  # near or above resistance
        price > sma50 and
        adx14 >= 20
    )

    # Bounce from support in downtrend (counter-trend — high risk)
    bounce_from_support = (
        downtrend and
        oversold and
        dist_to_support < 2.0  # very near support
    )

    # ── 5. Risk-Reward Calculation ──
    # Use support/resistance levels for SL/TP (not ATR)
    setup_type = None
    direction = None
    entry_price = price
    sl_price = None
    tp_price = None
    reasoning = []

    if pullback_to_support and not overbought:
        # BUY: pullback to support in uptrend
        setup_type = "pullback_to_support"
        direction = "BUY"
        # SL below nearest support (or swing low, whichever is lower)
        sl_price = min(nearest_support * 0.997, swing_low * 0.993)
        # TP at nearest resistance (or 2× distance for min 1:2 R:R)
        min_tp = entry_price + 2 * (entry_price - sl_price)
        tp_price = max(nearest_resistance, min_tp)
        reasoning = [
            f"Pullback to support in uptrend",
            f"SMA50({sma50:.2f}) > SMA200({sma200:.2f}), price above both",
            f"RSI({rsi14:.1f}) cooled from overbought",
            f"Support at ${nearest_support:.2f} ({dist_to_support:.1f}% below)",
        ]

    elif breakout_above and not overbought:
        # BUY: breakout above resistance
        setup_type = "breakout_above"
        direction = "BUY"
        sl_price = min(nearest_support, price * 0.97)
        min_tp = entry_price + 2 * (entry_price - sl_price)
        # Use 4H second resistance or nearest resistance × 1.03 as TP target
        tp_resist = levels_4h.get("second_resistance") or nearest_resistance * 1.03
        tp_price = max(tp_resist, min_tp)
        reasoning = [
            f"Breakout above resistance in uptrend",
            f"Price ${price:.2f} near resistance ${nearest_resistance:.2f}",
            f"ADX({adx14:.1f}) confirming trend strength",
        ]

    elif bounce_from_support and not overbought:
        # Counter-trend bounce
        setup_type = "bounce_from_support"
        direction = "BUY"
        sl_price = nearest_support * 0.985
        min_tp = entry_price + 2 * (entry_price - sl_price)
        tp_price = max(sma50, min_tp)
        reasoning = [
            f"Potential bounce from support (counter-trend)",
            f"RSI({rsi14:.1f}) oversold — bounce possible",
            f"Higher risk: downtrend, use smaller size",
        ]

    elif downtrend and not oversold and ema_bearish:
        # Short setup
        # Check if price near resistance in downtrend
        dist_to_r = (nearest_resistance - price) / price * 100 if nearest_resistance > price else 999
        if dist_to_r < 3.0:
            setup_type = "pullback_to_resistance"
            direction = "SELL"
            sl_price = max(nearest_resistance * 1.003, swing_high * 1.005)
            min_tp = entry_price - 2 * (sl_price - entry_price)
            tp_price = min(nearest_support, min_tp)
            reasoning = [
                f"Pullback to resistance in downtrend",
                f"SMA50({sma50:.2f}) < SMA200({sma200:.2f}) — bearish",
                f"RSI({rsi14:.1f}) not oversold — room to fall",
            ]

    if direction is None:
        if verbose:
            log.info("[SWING] %s: no setup. trend=%s rsi=%.1f dist_sup=%.1f%% "
                     "sma50=%.2f sma200=%.2f",
                     epic, "up" if uptrend else "down" if downtrend else "neutral",
                     rsi14, dist_to_support, sma50, sma200)
        return None

    # ── 6. Validate Setup ──
    sl_distance = round(abs(entry_price - sl_price), 4)
    tp_distance = round(abs(tp_price - entry_price), 4)

    # Must have valid distances
    if sl_distance <= 0 or tp_distance <= 0:
        return None

    # Risk-reward ratio
    risk_reward = round(tp_distance / sl_distance, 2) if sl_distance > 0 else 0

    # Minimum 1:2 R:R
    if risk_reward < 2.0:
        if verbose:
            log.info("[SWING] %s %s: R:R %.1f < 2.0 — rejected", epic, direction, risk_reward)
        # Try with tighter SL or wider TP
        # If R:R is close (1.5-1.99), check if we can move TP to next resistance
        # For now, reject setups below 2.0
        return None

    # ── 7. Position Sizing ($1.50 risk) ──
    SWING_ACCOUNT = 100.0  # $100 allocated
    RISK_PER_TRADE = SWING_ACCOUNT * 0.015  # $1.50

    position_size = round(RISK_PER_TRADE / sl_distance, 6) if sl_distance > 0 else 0

    # Check minimum deal size
    min_size = signals.get("min_deal_size", 0.001)
    size_step = signals.get("size_step", 0.001)

    if position_size < min_size:
        if verbose:
            log.info("[SWING] %s: position size %.6f < min %.6f — try larger SL or different asset",
                     epic, position_size, min_size)
        return None

    # Round down to step
    position_size = CapitalComExchange.round_down(position_size, size_step)

    if position_size <= 0:
        return None

    # ── 8. Market Open Check (use API's market_status from signals) ──
    open_status, market_msg = market_open(epic, signals)
    if not open_status:
        log.info("[SWING] %s: %s — skipping", epic, market_msg)
        # Still return setup but flagged
        return {
            "epic": epic,
            "direction": direction,
            "setup_type": setup_type,
            "entry_price": round(entry_price, 4),
            "sl_price": round(sl_price, 4),
            "tp_price": round(tp_price, 4),
            "sl_distance": sl_distance,
            "tp_distance": tp_distance,
            "position_size": position_size,
            "risk_amount": round(RISK_PER_TRADE, 2),
            "risk_reward": risk_reward,
            "account_used": round(position_size * entry_price, 2),
            "leverage_note": "1:10 recommended",
            "market_open": False,
            "market_msg": market_msg,
            "reasoning": reasoning,
            "score": 0,  # can't execute
        }

    # ── 9. Scoring ──
    score = 50  # base

    # Bonus for trend alignment
    if direction == "BUY" and uptrend:
        score += 20
    elif direction == "SELL" and downtrend:
        score += 20

    # Bonus for pullback setups (safer than breakouts)
    if setup_type == "pullback_to_support":
        score += 15
    elif setup_type == "bounce_from_support":
        score += 5  # counter-trend is risky

    # Bonus for good RSI position
    if direction == "BUY" and 30 <= rsi14 <= 50:
        score += 10  # RSI in good zone for long
    elif direction == "SELL" and 50 <= rsi14 <= 70:
        score += 10  # RSI in good zone for short

    # Bonus for ADX strength
    if adx14 >= 30:
        score += 10
    elif adx14 >= 25:
        score += 5

    # Bonus for good R:R
    if risk_reward >= 3.0:
        score += 10
    elif risk_reward >= 2.5:
        score += 5

    # Penalty for counter-trend or neutral
    if neutral_trend:
        score -= 10

    score = max(0, min(100, score))

    # ── 10. Return Setup ──
    return {
        "epic": epic,
        "direction": direction,
        "setup_type": setup_type,
        "entry_price": round(entry_price, 4),
        "sl_price": round(sl_price, 4),
        "tp_price": round(tp_price, 4),
        "sl_distance": sl_distance,
        "tp_distance": tp_distance,
        "position_size": position_size,
        "risk_amount": round(RISK_PER_TRADE, 2),
        "risk_reward": risk_reward,
        "account_used": round(position_size * entry_price, 2),
        "market_open": True,
        "market_msg": market_msg,
        "reasoning": reasoning,
        "technical": {
            "price": round(price, 4),
            "sma50": round(sma50, 4),
            "sma200": round(sma200, 4),
            "ema9": round(ema9, 4),
            "ema21": round(ema21, 4),
            "rsi14": round(rsi14, 2),
            "atr14": round(atr14, 4),
            "adx14": round(adx14, 2),
            "vwap": round(vwap, 4) if vwap else None,
            "uptrend": uptrend,
            "downtrend": downtrend,
            "oversold": oversold,
            "overbought": overbought,
        },
        "levels": {
            "nearest_support": levels_4h.get("nearest_support"),
            "nearest_resistance": levels_4h.get("nearest_resistance"),
            "second_support": levels_4h.get("second_support"),
            "second_resistance": levels_4h.get("second_resistance"),
            "daily_support": levels_daily.get("nearest_support"),
            "daily_resistance": levels_daily.get("nearest_resistance"),
            "swing_low_52w": levels_4h.get("swing_low_52w"),
            "swing_high_52w": levels_4h.get("swing_high_52w"),
        },
        "score": score,
    }


def scan_for_swing_trades(
    exchange: CapitalComExchange,
    epics: Optional[List[str]] = None,
    min_score: int = 50,
    verbose: bool = False
) -> Dict[str, Any]:
    """
    Full swing trade scan across all assets.
    Returns ranked setups grouped by direction and quality.
    """
    if epics is None:
        epics = CFG.EPICS

    results = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "assets_scanned": len(epics),
        "setups_found": [],
        "crypto_analysis": {"regime": "unknown", "note": ""},
        "summary": "",
    }

    crypto_setups = []
    stock_setups = []

    for epic in epics:
        try:
            signals = exchange.get_signals(epic)
            setup = evaluate_swing_setup(epic, signals, exchange, verbose=verbose)

            if setup is not None and setup.get("score", 0) >= min_score:
                if is_crypto(epic):
                    crypto_setups.append(setup)
                else:
                    stock_setups.append(setup)

                results["setups_found"].append(setup)

            if verbose:
                status = "✓ SETUP" if setup and setup.get("score", 0) >= min_score else "—"
                log.info("[SWING] %s: %s (score=%s)", epic, status,
                         setup["score"] if setup else "no setup")

        except Exception as e:
            log.warning("[SWING] %s scan failed: %s", epic, e)
            continue

    # Sort by score descending
    results["setups_found"].sort(key=lambda x: x.get("score", 0), reverse=True)

    # Crypto regime analysis
    # Check if most crypto is in uptrend or downtrend
    total_crypto = 0
    crypto_uptrends = 0
    for s in results["setups_found"]:
        if is_crypto(s["epic"]):
            total_crypto += 1
            if s.get("technical", {}).get("uptrend"):
                crypto_uptrends += 1

    if total_crypto > 0:
        uptrend_pct = crypto_uptrends / total_crypto * 100
        if uptrend_pct >= 60:
            results["crypto_analysis"] = {"regime": "bullish", "note": f"{uptrend_pct:.0f}% of crypto in uptrend"}
        elif uptrend_pct <= 30:
            results["crypto_analysis"] = {"regime": "bearish", "note": f"{uptrend_pct:.0f}% of crypto in uptrend — caution"}
        else:
            results["crypto_analysis"] = {"regime": "mixed", "note": f"{uptrend_pct:.0f}% of crypto in uptrend — selective"}

    # Generate summary
    total_setups = len(results["setups_found"])
    buy_setups = sum(1 for s in results["setups_found"] if s.get("direction") == "BUY")
    sell_setups = total_setups - buy_setups

    results["summary"] = (
        f"Scanned {results['assets_scanned']} assets. "
        f"Found {total_setups} actionable setups ({buy_setups} BUY, {sell_setups} SELL). "
        f"Crypto regime: {results['crypto_analysis']['regime']}. "
        f"Best setup: {results['setups_found'][0]['epic'] if results['setups_found'] else 'none'}"
    )

    return results


# ── Swing Position Monitor ─────────────────────────────────────────────────────
def analyze_swing_positions(exchange: BaseExchange) -> Dict[str, Any]:
    """
    Comprehensive analysis of all open swing positions.
    Returns P&L, days held, distance to SL/TP, hold/exit recommendation.
    """
    positions = exchange.get_open_positions()
    if not positions:
        return {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "positions": [],
            "total_pnl": 0,
            "total_pnl_pct": 0,
            "total_risk_exposed": 0,
            "summary": "No open positions.",
        }

    analysis = []
    total_pnl = 0.0

    for pos in positions:
        epic = str(pos.get("epic", "")).upper()
        direction = pos.get("direction", "BUY") or "BUY"
        entry = float(pos.get("entry_price") or 0)
        size = float(pos.get("size") or 0)
        pnl = float(pos.get("current_profit") or 0)
        stop_level = float(pos.get("stop_level") or 0)
        limit_level = float(pos.get("limit_level") or 0)

        total_pnl += pnl

        # Estimate SL and TP from stop_level / limit_level
        if stop_level > 0:
            sl_distance = abs(entry - stop_level)
            sl_pct = sl_distance / entry * 100 if entry > 0 else 0
        else:
            sl_distance = None
            sl_pct = None

        if limit_level > 0:
            tp_distance = abs(limit_level - entry)
            tp_pct = tp_distance / entry * 100 if entry > 0 else 0
        else:
            tp_distance = None
            tp_pct = None

        # Distance to SL and TP
        if sl_distance and sl_distance > 0:
            dist_to_sl_pct = abs(float(pos.get("current_level", entry)) - stop_level) / (sl_distance) * 100 if entry > 0 else 0
        else:
            dist_to_sl_pct = None

        if tp_distance and tp_distance > 0:
            dist_to_tp_pct = abs(limit_level - float(pos.get("current_level", entry))) / (tp_distance) * 100 if entry > 0 else 0
        else:
            dist_to_tp_pct = None

        # Days held estimate (from deal reference age - simplified)
        # Capital.com doesn't give entry timestamp easily, skip for now

        # Current profit %
        pnl_pct = (pnl / (entry * size)) * 100 if entry * size > 0 else 0

        # Recommendation
        if pnl_pct >= 8.0:
            recommendation = "CONSIDER_EXIT"
            reason = "Profit target nearing — consider taking profits"
        elif pnl_pct <= -5.0:
            recommendation = "CONSIDER_EXIT"
            reason = "Approaching stop-loss — consider early exit"
        elif pnl >= 0:
            recommendation = "HOLD"
            reason = "Position in profit, let it run"
        else:
            recommendation = "HOLD"
            reason = "Small drawdown, within normal range"

        analysis.append({
            "epic": epic,
            "direction": direction,
            "entry": entry,
            "size": size,
            "pnl": round(pnl, 2),
            "pnl_pct": round(pnl_pct, 2),
            "stop_level": stop_level if stop_level > 0 else "Not set",
            "limit_level": limit_level if limit_level > 0 else "Not set",
            "sl_distance_pct": round(sl_pct, 2) if sl_pct else "N/A",
            "tp_distance_pct": round(tp_pct, 2) if tp_pct else "N/A",
            "risk_reward": round(tp_distance / sl_distance, 2) if sl_distance and tp_distance and sl_distance > 0 else "N/A",
            "recommendation": recommendation,
            "reason": reason,
        })

    # Total risk exposed
    total_risk = sum(
        abs(a["pnl"]) for a in analysis if a["pnl"] < 0
    )

    return {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "positions": analysis,
        "total_pnl": round(total_pnl, 2),
        "total_risk_exposed": round(total_risk, 2),
        "max_positions": CFG.MAX_POSITIONS,
        "current_count": len(analysis),
        "summary": (
            f"{len(analysis)} position(s) open. "
            f"Total P&L: ${total_pnl:.2f}. "
            f"{'Consider taking profits' if total_pnl > 10 else 'Holding' if total_pnl >= 0 else 'Monitoring drawdown'}"
        ),
    }


def execute_swing_trade(
    exchange: CapitalComExchange,
    epic: str,
    direction: str,
    size: float,
    sl_distance: float,
    tp_distance: float
) -> Dict[str, Any]:
    """
    Execute a swing trade with proper validation and confirmation.
    """
    # 1. Check market is open
    open_status, msg = market_open(epic)
    if not open_status:
        return {"status": "REJECTED", "reason": f"Market closed: {msg}"}

    # 2. Check max positions
    positions = exchange.get_open_positions()
    if len(positions) >= CFG.MAX_POSITIONS:
        return {"status": "REJECTED", "reason": f"Already have {CFG.MAX_POSITIONS} open positions (max)"}

    # 3. Check we don't already have a position in this epic
    if any(str(p.get("epic", "")).upper() == epic.upper() for p in positions):
        return {"status": "REJECTED", "reason": f"Already in a {epic} position"}

    # 4. Execute trade using existing method
    try:
        result = exchange.execute_trade(epic, direction, size, sl_distance, tp_distance)
        return {
            "status": result.get("status", "SUBMITTED"),
            "dealReference": result.get("dealReference"),
            "direction": direction,
            "size": size,
            "epic": epic,
            "sl_distance": sl_distance,
            "tp_distance": tp_distance,
            "reason": result.get("reason", ""),
            "stop_auto_adjusted": result.get("stop_auto_adjusted", False),
        }
    except Exception as e:
        return {"status": "FAILED", "reason": f"Execution error: {e}"}


# ── FastAPI ───────────────────────────────────────────────────────────────────
def require_token(authorization: Optional[str]=Header(default=None)):
    if not CFG.BROKER_TOKEN: raise HTTPException(500,"BROKER_TOKEN not set.")
    if authorization!=f"Bearer {CFG.BROKER_TOKEN}": raise HTTPException(401,"Unauthorized")

async def trading_tick(): await asyncio.to_thread(app.state.bot.run_once)

@asynccontextmanager
async def lifespan(app:FastAPI):
    ex=make_exchange()
    try: ex.connect()
    except Exception as e: log.error("Connect failed: %s",e)
    app.state.bot=ScalpBot(ex)
    sched=AsyncIOScheduler(timezone="UTC")
    if CFG.BOT_MODE == "AUTO":
        sched.add_job(trading_tick,"interval",seconds=CFG.LOOP_SECONDS,
                      id="loop",max_instances=1,coalesce=True,misfire_grace_time=30)
        log.info("AUTO mode: scheduled loop every %ss", CFG.LOOP_SECONDS)
    else:
        log.info("MANUAL mode: auto-trading loop is paused/disabled")
    sched.start(); app.state.scheduler=sched
    log.info("CONFIG → epics=%s loop=%ss ADX_min=%s SL×%.1f TP×%.1f",
             CFG.EPICS,CFG.LOOP_SECONDS,CFG.ADX_MIN,CFG.SL_ATR_MULT,CFG.TP_ATR_MULT)
    if CFG.NOTIFY_ON_BOOT:
        notify(f"🤖 <b>Swing Engine v4 online</b>\n"
               f"instruments: {', '.join(CFG.EPICS)}\n"
               f"mode: {CFG.BOT_MODE} | loop: {CFG.LOOP_SECONDS}s | ADX≥{CFG.ADX_MIN} | max pos: {CFG.MAX_POSITIONS}")
    if CFG.RUN_ON_START and CFG.BOT_MODE == "AUTO":
        asyncio.create_task(trading_tick())
    try: yield
    finally: sched.shutdown(wait=False)

app=FastAPI(title="Swing Engine v4",version="4.0.0",lifespan=lifespan)

@app.get("/")
def root(): return{"service":"swing-engine-v4","epics":CFG.EPICS,"adx_min":CFG.ADX_MIN}

@app.get("/health")
def health(): return{"ok":True}

@app.get("/ui", response_class=HTMLResponse)
def dashboard():
    """Live trading dashboard — open in browser, no token needed to load the page."""
    # Look for dashboard.html next to main_bot.py
    for candidate in [
        Path(__file__).parent / "dashboard.html",
        Path("dashboard.html"),
    ]:
        if candidate.exists():
            return candidate.read_text(encoding="utf-8")
    return """<html><body style="font-family:monospace;background:#0f172a;color:#94a3b8;padding:40px">
        <h2>&#x1F4C1; dashboard.html not found</h2>
        <p>Place <code>dashboard.html</code> in the same folder as <code>main_bot.py</code></p>
        <p>Then refresh this page.</p></body></html>"""

@app.get("/config")
def config_check():
    instruments={}
    for epic in CFG.EPICS:
        instruments[epic] = {"pip_size":pip_size(epic),"sl_atr_mult":CFG.SL_ATR_MULT,
                             "tp_atr_mult":CFG.TP_ATR_MULT,"adx_min":CFG.ADX_MIN}
    return{"epics":CFG.EPICS,"instruments":instruments,"risk_pct":CFG.RISK_PCT,
           "max_trades_per_day":CFG.MAX_TRADES_PER_DAY,"max_daily_loss":CFG.MAX_DAILY_LOSS}

@app.get("/status",dependencies=[Depends(require_token)])
def status():
    bot:ScalpBot=app.state.bot
    cooldown_active = False
    cooldown_remaining = 0
    if bot.post_loss_cooldown_until:
        remaining = (bot.post_loss_cooldown_until - datetime.now(timezone.utc)).total_seconds()
        if remaining > 0:
            cooldown_active = True
            cooldown_remaining = int(remaining)
            
    return {
        "tick_count": bot.tick_count,
        "news_active": bot.news_active,
        "bot_mode": CFG.BOT_MODE,
        "cooldown_active": cooldown_active,
        "cooldown_remaining": cooldown_remaining,
        "in_recovery_mode": getattr(bot, "in_recovery_mode", False),
        "governor": {
            **bot.governor.snapshot(),
            "trades_this_hour": bot.governor.trades_this_hour,
            "max_trades_per_hour": CFG.MAX_TRADES_PER_HOUR,
        },
        "last_tick": bot.last_tick
    }

class ModeRequest(BaseModel):
    mode: str

@app.post("/mode", dependencies=[Depends(require_token)])
def set_bot_mode(body: ModeRequest):
    mode = body.mode.upper()
    if mode not in ("AUTO", "MANUAL"):
        raise HTTPException(400, "Invalid mode. Must be AUTO or MANUAL.")
    
    CFG.BOT_MODE = mode
    scheduler = app.state.scheduler
    
    try:
        scheduler.remove_job("loop")
    except Exception:
        pass
        
    if mode == "AUTO":
        scheduler.add_job(trading_tick, "interval", seconds=CFG.LOOP_SECONDS,
                          id="loop", max_instances=1, coalesce=True, misfire_grace_time=30)
        log.info("Bot mode set to AUTO. Scheduled trading loop every %ss.", CFG.LOOP_SECONDS)
    else:
        log.info("Bot mode set to MANUAL. Auto-trading loop paused.")
        
    return {"status": "success", "mode": mode}

@app.get("/mode", dependencies=[Depends(require_token)])
def get_bot_mode():
    return {"mode": CFG.BOT_MODE}

@app.get("/signals/{epic}",dependencies=[Depends(require_token)])
def signals(epic:str): return app.state.bot.exchange.get_signals(epic.upper())

@app.get("/positions",dependencies=[Depends(require_token)])
def positions(): return app.state.bot.exchange.get_open_positions()

@app.delete("/positions/{deal_id}",dependencies=[Depends(require_token)])
def close_position(deal_id:str):
    try:
        r=app.state.bot.exchange.close_position(deal_id)
        return {"status":"CLOSED","deal_id":deal_id,"result":r}
    except Exception as e:
        raise HTTPException(500,f"Close failed: {e}")

@app.post("/run",dependencies=[Depends(require_token)])
def run_now(): return app.state.bot.run_once()

@app.post("/resume",dependencies=[Depends(require_token)])
def resume():
    app.state.bot.governor.manual_resume(); notify("🟢 Breaker manually resumed.")
    return{"resumed":True}

class NewsAlert(BaseModel):
    active: bool

@app.post("/news-alert",dependencies=[Depends(require_token)])
def news_alert(body:NewsAlert):
    """Toggle high-impact news lock. active=true → HOLD all trades."""
    app.state.bot.news_active=body.active
    status="🚨 NEWS LOCK ON — no new trades" if body.active else "✅ News lock OFF — trading resumed"
    log.warning(status); notify(status)
    return{"news_active":body.active}

# ── Swing Trading Endpoints ───────────────────────────────────────────────────

@app.get("/swing/status", dependencies=[Depends(require_token)])
def swing_status():
    """Overall swing trading system status."""
    exchange = app.state.bot.exchange
    balance = exchange.get_balance()
    equity = balance["balance"] + balance.get("pnl", 0)
    positions = exchange.get_open_positions()
    swing_pos = analyze_swing_positions(exchange)

    return {
        "mode": "swing_4H",
        "allocation": CFG.SWING_ALLOCATION,
        "account": {
            "balance": balance["balance"],
            "equity": round(equity, 2),
            "available": balance["available"],
            "currency": balance.get("currency", "USD"),
            "pnl": balance.get("pnl", 0),
        },
        "positions": {
            "open": len(positions),
            "max": CFG.MAX_POSITIONS,
            "details": swing_pos,
        },
        "config": {
            "resolution": CFG.RESOLUTION,
            "risk_per_trade_pct": CFG.RISK_PCT,
            "risk_per_trade_usd": 1.50,
            "max_positions": CFG.MAX_POSITIONS,
        },
    }


@app.post("/swing/scan", dependencies=[Depends(require_token)])
def swing_scan():
    """
    Full swing trade scan across all assets.
    Returns ranked setups with full technical analysis.
    """
    exchange = app.state.bot.exchange
    results = scan_for_swing_trades(exchange, verbose=True)
    return results


@app.get("/swing/scan/{epic}", dependencies=[Depends(require_token)])
def swing_scan_epic(epic: str):
    """
    Scan a single asset for swing trade setup.
    """
    exchange = app.state.bot.exchange
    epic = epic.upper()
    try:
        signals = exchange.get_signals(epic)
    except Exception as e:
        raise HTTPException(400, f"Failed to get signals for {epic}: {e}")

    setup = evaluate_swing_setup(epic, signals, exchange, verbose=True)

    if setup is None:
        return {
            "epic": epic,
            "setup": None,
            "message": "No valid swing setup found for this asset",
        }

    return {
        "epic": epic,
        "setup": setup,
        "message": f"{setup['direction']} setup found — score {setup['score']}/100",
    }


class SwingExecuteRequest(BaseModel):
    epic: str
    direction: str = "AUTO"  # AUTO = follow scan recommendation


@app.post("/swing/execute", dependencies=[Depends(require_token)])
def swing_execute(body: SwingExecuteRequest):
    """
    Execute the best swing trade setup for the requested asset.
    If direction is AUTO, uses the scan's recommended direction.
    """
    exchange = app.state.bot.exchange
    epic = body.epic.upper()
    direction = body.direction.upper()

    # Get current signals
    try:
        signals = exchange.get_signals(epic)
    except Exception as e:
        raise HTTPException(400, f"Failed to get signals for {epic}: {e}")

    # Evaluate setup
    setup = evaluate_swing_setup(epic, signals, exchange, verbose=True)

    if setup is None:
        return {
            "status": "NO_SETUP",
            "epic": epic,
            "message": "No valid swing setup for this asset at this time",
        }

    # Override direction if requested
    if direction != "AUTO":
        if direction not in ("BUY", "SELL"):
            raise HTTPException(400, f"Invalid direction: {direction}. Use BUY, SELL, or AUTO")
        setup["direction"] = direction

    # Check max positions
    positions = exchange.get_open_positions()
    if len(positions) >= CFG.MAX_POSITIONS:
        return {
            "status": "MAX_POSITIONS",
            "epic": epic,
            "message": f"Already have {CFG.MAX_POSITIONS} open positions (max)",
            "positions_held": len(positions),
        }

    # Check if already in this epic
    if any(str(p.get("epic", "")).upper() == epic for p in positions):
        return {
            "status": "DUPLICATE_POSITION",
            "epic": epic,
            "message": f"Already holding a {epic} position",
        }

    # Check market hours (use API's market_status from signals)
    open_status, msg = market_open(epic, signals)
    if not open_status:
        return {
            "status": "MARKET_CLOSED",
            "epic": epic,
            "market_msg": msg,
            "setup_summary": setup,
            "message": f"Market closed. {msg}. Use /swing/execute when market opens.",
        }

    # Execute the trade
    if not setup.get("market_open", True):
        return {
            "status": "MARKET_CLOSED",
            "setup": setup,
            "message": "Market is closed. Setup is ready but cannot be executed now.",
        }

    result = execute_swing_trade(
        exchange,
        epic,
        setup["direction"],
        setup["position_size"],
        setup["sl_distance"],
        setup["tp_distance"],
    )

    return {
        "status": result.get("status", "SUBMITTED"),
        "execution": result,
        "setup": setup,
        "account": exchange.get_balance(),
        "message": (
            f"{'✅' if result.get('status') in ('ACCEPTED','SUBMITTED') else '❌'} "
            f"{result.get('direction')} {result.get('size')} {epic}\n"
            f"Entry: ${setup['entry_price']:.2f} | SL: ${setup['sl_price']:.2f} "
            f"({setup['sl_distance']:.2f} away) | TP: ${setup['tp_price']:.2f}\n"
            f"Risk: ${setup['risk_amount']:.2f} | R:R: {setup['risk_reward']:.1f}:1\n"
            f"Deal Ref: {result.get('dealReference', 'N/A')}"
        ),
    }


@app.get("/swing/positions", dependencies=[Depends(require_token)])
def swing_positions():
    """
    Monitor open swing positions with P&L, distance to SL/TP, and recommendations.
    """
    exchange = app.state.bot.exchange
    analysis = analyze_swing_positions(exchange)
    return analysis


@app.get("/swing/levels/{epic}", dependencies=[Depends(require_token)])
def swing_levels(epic: str):
    """
    Get support/resistance levels and price action analysis for an asset.
    Useful for manual analysis or verifying entry points.
    """
    exchange = app.state.bot.exchange
    epic = epic.upper()

    try:
        # Fetch 4H candles
        prices_4h = exchange._get(
            f"/api/v1/prices/{epic}",
            params={"resolution": CFG.RESOLUTION, "max": CFG.CANDLES}
        )
        df_4h = exchange._to_df(prices_4h)

        # Fetch daily candles
        daily_df = fetch_daily_candles(exchange, epic)

        # Get signals
        signals = exchange.get_signals(epic)
    except Exception as e:
        raise HTTPException(400, f"Failed to fetch data for {epic}: {e}")

    price = signals.get("price")

    # 4H levels
    levels_4h = {}
    if df_4h is not None and len(df_4h) >= 30:
        levels_4h = get_key_levels(df_4h, price, order=3, cluster_pct=0.003)

    # Daily levels
    levels_daily = {}
    if daily_df is not None and len(daily_df) >= 30:
        levels_daily = get_key_levels(daily_df, price, order=2, cluster_pct=0.005)

    # Reversal patterns (simplified)
    h = df_4h["high"].values if df_4h is not None and len(df_4h) > 10 else []
    lo = df_4h["low"].values if df_4h is not None and len(df_4h) > 10 else []
    c = df_4h["close"].values if df_4h is not None and len(df_4h) > 10 else []

    doji_recent = False
    hammer_recent = False
    if len(h) >= 5 and len(lo) >= 5 and len(c) >= 5:
        # Check last 3 candles for patterns
        for i in range(-3, 0):
            candle_range = h[i] - lo[i]
            body = abs(c[i] - (df_4h["open"].values[i] if len(df_4h["open"].values) > i else c[i]))
            upper_wick = h[i] - max(c[i], df_4h["open"].values[i])
            lower_wick = min(c[i], df_4h["open"].values[i]) - lo[i]
            if candle_range > 0:
                if body / candle_range < 0.1:
                    doji_recent = True
                if lower_wick > 2 * body and upper_wick < body:
                    hammer_recent = True

    return {
        "epic": epic,
        "price": price,
        "technical": {
            "sma50": signals.get("sma50"),
            "sma200": signals.get("sma200"),
            "ema9": signals.get("ema9"),
            "ema21": signals.get("ema21"),
            "rsi14": signals.get("rsi14"),
            "atr14": signals.get("atr14"),
            "adx14": signals.get("adx14"),
        },
        "levels_4H": levels_4h,
        "levels_daily": levels_daily,
        "patterns": {
            "doji_recent": doji_recent,
            "hammer_recent": hammer_recent,
        },
        "trend": {
            "sma50_sma200": "BULLISH" if signals.get("sma50", 0) > signals.get("sma200", 0) else "BEARISH",
            "ema9_ema21": "BULLISH" if signals.get("ema9", 0) > signals.get("ema21", 0) else "BEARISH",
            "price_vs_vwap": "ABOVE" if signals.get("price", 0) > (signals.get("vwap") or 0) else "BELOW",
        },
        "market_hours": market_open(epic, signals),
    }


class SwingAutoExecuteRequest(BaseModel):
    pass  # No params needed — system picks best setup


@app.post("/swing/auto-execute", dependencies=[Depends(require_token)])
def swing_auto_execute(body: SwingAutoExecuteRequest = None):
    """
    Auto-scan all assets and execute the highest-scoring setup.
    This is the "FIND ME A TRADE" endpoint.
    Follows Shaban's 10-phase methodology:
      1. Check balance & positions
      2. Scan all assets
      3. Pick best setup (highest score)
      4. Execute immediately
      5. Return full trade details
    """
    exchange = app.state.bot.exchange

    # Phase 1: Check balance
    balance = exchange.get_balance()
    equity = balance["balance"] + balance.get("pnl", 0)

    # Phase 2: Check positions
    positions = exchange.get_open_positions()
    if len(positions) >= CFG.MAX_POSITIONS:
        return {
            "status": "MAX_POSITIONS",
            "message": f"Already have {len(positions)}/{CFG.MAX_POSITIONS} positions open. Close one first or use /swing/positions to monitor.",
            "positions": positions,
        }

    # Phase 3: Scan all assets
    results = scan_for_swing_trades(exchange, verbose=True)
    buy_setups = [s for s in results["setups_found"] if s.get("direction") == "BUY"]
    sell_setups = [s for s in results["setups_found"] if s.get("direction") == "SELL"]

    if not results["setups_found"]:
        return {
            "status": "NO_SETUPS",
            "message": "Scanned all assets — no valid swing setups found.",
            "details": results,
        }

    # Phase 4 & 5: Pick best setup and execute
    best = results["setups_found"][0]

    # Check market open
    if not best.get("market_open", True):
        return {
            "status": "MARKET_CLOSED",
            "best_setup": best,
            "message": f"Best setup ({best['epic']}) market is closed. {best.get('market_msg', '')}",
            "all_setups": results["setups_found"][:3],
        }

    # Check duplicate position
    if any(str(p.get("epic", "")).upper() == best["epic"] for p in positions):
        # Try second best
        if len(results["setups_found"]) > 1:
            best = results["setups_found"][1]
        else:
            return {
                "status": "DUPLICATE",
                "message": f"Already holding {best['epic']} and no other setups available.",
                "best_setup": best,
            }

    # Execute
    result = execute_swing_trade(
        exchange,
        best["epic"],
        best["direction"],
        best["position_size"],
        best["sl_distance"],
        best["tp_distance"],
    )

    success = result.get("status") in ("ACCEPTED", "SUBMITTED")

    return {
        "status": "EXECUTED" if success else "FAILED",
        "execution": result,
        "setup": best,
        "scanned": {
            "total_assets": results["assets_scanned"],
            "setups_found": len(results["setups_found"]),
            "crypto_regime": results["crypto_analysis"],
            "all_setups_ranked": [{
                "epic": s["epic"],
                "direction": s["direction"],
                "score": s["score"],
                "risk_reward": s["risk_reward"],
                "setup_type": s.get("setup_type", ""),
            } for s in results["setups_found"][:5]],
        },
        "account_before": {
            "balance": balance["balance"],
            "equity": equity,
        },
        "message": (
            f"{'✅' if success else '❌'} "
            f"{'EXECUTED' if success else 'FAILED'}: "
            f"{best['direction']} {best['position_size']} {best['epic']}"
            f" @ ${best['entry_price']:.2f}\n"
            f"SL: ${best['sl_price']:.2f} | "
            f"TP: ${best['tp_price']:.2f} | "
            f"R:R {best['risk_reward']}:1\n"
            f"Risk: ${best['risk_amount']:.2f} | "
            f"Deal: {result.get('dealReference', 'N/A')}"
        ) if success else f"❌ Execution failed: {result.get('reason', 'Unknown error')}",
    }


# ── Strategy Analysis Endpoints ────────────────────────────────────────────────

@app.get("/strategy/analyze/{epic}", dependencies=[Depends(require_token)])
def strategy_analyze(epic: str):
    """
    Run all 3 strategies against a single asset and return detailed analysis.
    Output format:
      1) Which strategy is triggering
      2) The exact Entry Point
      3) Where to place a strict Stop Loss
      4) Confidence level
    """
    exchange = app.state.bot.exchange
    epic = epic.upper()
    try:
        signals = exchange.get_signals(epic)
    except Exception as e:
        raise HTTPException(400, f"Failed to get signals for {epic}: {e}")

    price = signals.get("price")
    e9 = signals.get("ema9")
    e21 = signals.get("ema21")
    rsi14 = signals.get("rsi14")
    adx14 = signals.get("adx14")
    atr14 = signals.get("atr14")
    sma20 = signals.get("sma20")
    macd_line = signals.get("macd_line")
    macd_signal = signals.get("macd_signal")
    macd_hist = signals.get("macd_histogram")
    vwap = signals.get("vwap")

    # Run all strategies
    s1 = _ema_bounce_strategy(signals)
    s2 = _macd_sma_pullback_strategy(signals)
    s3 = _rsi_macd_confluence_strategy(signals)

    strategies = []
    for label, s in [("EMA 9-21 Bounce", s1), ("MACD + 20-SMA Pullback", s2),
                      ("RSI + MACD Confluence", s3)]:
        if s:
            strategies.append({
                "name": label,
                "triggering": s["direction"] in ("BUY", "SELL"),
                "direction": s["direction"],
                "entry": s.get("entry"),
                "stop_loss": s.get("stop_loss"),
                "confidence": s.get("confidence", 0),
                "reason": s.get("reason", ""),
            })
        else:
            strategies.append({
                "name": label,
                "triggering": False,
                "direction": "HOLD",
                "entry": None,
                "stop_loss": None,
                "confidence": 0,
                "reason": "Conditions not met",
            })

    # Divergence warnings
    divergence = {
        "rsi_bullish": signals.get("rsi_bull_divergence", False),
        "rsi_bearish": signals.get("rsi_bear_divergence", False),
        "macd_bullish": signals.get("macd_bull_divergence", False),
        "macd_bearish": signals.get("macd_bear_divergence", False),
    }
    div_warning = any(divergence.values())

    # Zero Line Filter status
    macd_zero = macd_line > 0 if macd_line is not None else None

    # Best actionable strategy
    actionable = [s for s in strategies if s.get("triggering") and s.get("direction") in ("BUY", "SELL")]
    best = max(actionable, key=lambda x: x.get("confidence", 0)) if actionable else None

    return {
        "epic": epic,
        "price": price,
        "indicators": {
            "ema9": e9, "ema21": e21,
            "sma20": sma20,
            "rsi14": rsi14,
            "adx14": adx14,
            "atr14": atr14,
            "vwap": vwap,
            "macd_line": macd_line,
            "macd_signal": macd_signal,
            "macd_histogram": macd_hist,
            "macd_above_zero": macd_zero,
            "macd_bullish_cross": signals.get("macd_bullish_cross", False),
            "macd_bearish_cross": signals.get("macd_bearish_cross", False),
            "rsi_cross_above_30": signals.get("rsi_cross_above_30", False),
            "rsi_cross_below_70": signals.get("rsi_cross_below_70", False),
        },
        "strategies": strategies,
        "best_setup": {
            "strategy": best["name"] if best else None,
            "triggering": best is not None,
            "entry": best["entry"] if best else None,
            "stop_loss": best["stop_loss"] if best else None,
            "confidence": best["confidence"] if best else None,
            "reason": best["reason"] if best else None,
        } if best else None,
        "divergence": divergence,
        "divergence_warning": div_warning,
        "zero_line_filter": {
            "macd_above_zero": macd_zero,
            "long_allowed": macd_zero is not False,  # allowed if not strictly below zero
            "short_allowed": macd_zero is not True,  # allowed if not strictly above zero
        },
        "candle_patterns": signals.get("candle_patterns"),
        "volume_spike": signals.get("volume_spike", False),
    }


@app.get("/strategies/scan", dependencies=[Depends(require_token)])
def strategy_scan_all():
    """
    Scan all configured assets and return the best strategy-based setup.
    Shows which strategy triggered, entry, stop loss, and confidence for each.
    """
    bot: ScalpBot = app.state.bot
    exchange = bot.exchange
    results = []
    mtf_signals = {}

    for epic in CFG.EPICS:
        try:
            mtf_data = exchange.get_signals_mtf(epic)
            mtf_signals[epic] = mtf_data
            
            # Evaluate using the MTF logic
            winner = strategy_scored_selector(
                {epic: mtf_data},
                last_selected_epic=bot.last_selected_epic,
                bot_ref=bot
            )
            
            if winner:
                results.append(winner)
            else:
                s_1h = mtf_data["tf_1h"]
                results.append({
                    "epic": epic,
                    "direction": "HOLD",
                    "strategy": None,
                    "entry": s_1h.get("price"),
                    "stop_loss": None,
                    "take_profit": None,
                    "sl_distance": 0,
                    "tp_distance": 0,
                    "rr_ratio": 0,
                    "confidence": 0,
                    "reason": "MTF criteria not met",
                    "tf_status": {"tf_1h": "HOLD", "tf_30m": "HOLD", "tf_15m": "HOLD"},
                    "alternatives": []
                })
        except Exception as e:
            results.append({"epic": epic, "error": str(e)})

    # Best overall among all candidates
    best = strategy_scored_selector(
        mtf_signals,
        last_selected_epic=bot.last_selected_epic,
        bot_ref=bot
    )

    actionable = [r for r in results if r.get("direction") in ("BUY", "SELL")]

    return {
        "scan": results,
        "best_overall": best,
        "actionable_count": len(actionable),
    }


if __name__=="__main__":
    import uvicorn
    uvicorn.run("main_bot:app",host="0.0.0.0",port=CFG.PORT,log_level="info")
