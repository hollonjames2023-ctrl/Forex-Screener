import os
import time
import json
import requests
import pandas as pd
import numpy as np
from dotenv import load_dotenv

load_dotenv()

API_KEY = os.getenv("TWELVE_DATA_API_KEY")
BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
CHAT_ID = os.getenv("TELEGRAM_CHAT_ID")

PAIRS = [
    "EUR/USD", "GBP/USD", "AUD/USD", "NZD/USD", "USD/CAD", "USD/JPY",
    "EUR/GBP", "EUR/JPY", "EUR/AUD", "EUR/NZD", "EUR/CAD",
    "GBP/JPY", "GBP/AUD", "GBP/NZD", "GBP/CAD",
    "AUD/JPY", "NZD/JPY", "CAD/JPY", "AUD/CAD", "AUD/NZD", "NZD/CAD"
]

STATE_FILE = "signal_state.json"
REQUEST_DELAY_SECONDS = 8
HTTP_TIMEOUT = 20


def load_state():
    if os.path.exists(STATE_FILE):
        try:
            with open(STATE_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {}
    return {}


def save_state(state):
    with open(STATE_FILE, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)


def already_sent(state, symbol, side, candle_time):
    key = f"{symbol}|{side}"
    return state.get(key) == candle_time


def mark_sent(state, symbol, side, candle_time):
    key = f"{symbol}|{side}"
    state[key] = candle_time


def send_telegram(msg):
    url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendMessage"
    payload = {
        "chat_id": CHAT_ID,
        "text": msg
    }
    r = requests.post(url, data=payload, timeout=HTTP_TIMEOUT)
    r.raise_for_status()


def get_data(symbol, interval, size=200):
    url = "https://api.twelvedata.com/time_series"
    params = {
        "symbol": symbol,
        "interval": interval,
        "outputsize": size,
        "apikey": API_KEY,
        "format": "JSON",
        "timezone": "UTC"
    }

    try:
        response = requests.get(url, params=params, timeout=HTTP_TIMEOUT)
        response.raise_for_status()
        data = response.json()
    except Exception as e:
        print(f"HTTP error for {symbol} {interval}: {e}")
        return None

    if "values" not in data:
        print(f"API Error {symbol} {interval}: {data}")
        return None

    df = pd.DataFrame(data["values"])
    if df.empty:
        print(f"No data for {symbol} {interval}")
        return None

    df = df.iloc[::-1].reset_index(drop=True)

    for col in ["open", "high", "low", "close"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df["datetime"] = pd.to_datetime(df["datetime"], errors="coerce", utc=True)
    df = df.dropna().reset_index(drop=True)

    return df


def add_sma(df, n):
    df[f"sma{n}"] = df["close"].rolling(n).mean()


def add_adx(df, n=14):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    up_move = high.diff()
    down_move = -low.diff()

    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)

    tr1 = high - low
    tr2 = (high - close.shift(1)).abs()
    tr3 = (low - close.shift(1)).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    atr = tr.rolling(n).mean()
    plus_dm_series = pd.Series(plus_dm, index=df.index).rolling(n).mean()
    minus_dm_series = pd.Series(minus_dm, index=df.index).rolling(n).mean()

    plus_di = 100 * (plus_dm_series / atr)
    minus_di = 100 * (minus_dm_series / atr)

    dx = ((plus_di - minus_di).abs() / (plus_di + minus_di)) * 100
    adx = dx.rolling(n).mean()

    df["plus_di"] = plus_di
    df["minus_di"] = minus_di
    df["adx"] = adx


def bullish_cross(df):
    return (
        df["sma50"].iloc[-2] <= df["sma200"].iloc[-2]
        and df["sma50"].iloc[-1] > df["sma200"].iloc[-1]
    )


def bearish_cross(df):
    return (
        df["sma50"].iloc[-2] >= df["sma200"].iloc[-2]
        and df["sma50"].iloc[-1] < df["sma200"].iloc[-1]
    )


def format_price(symbol, price):
    if "JPY" in symbol:
        return f"{price:.3f}"
    return f"{price:.5f}"


def build_alert(symbol, side, d, h):
    return (
        f"🚨 {side} SIGNAL\n"
        f"Pair: {symbol}\n"
        f"Timeframe: H1\n"
        f"Price: {format_price(symbol, h['close'])}\n"
        f"Daily close / SMA50: {format_price(symbol, d['close'])} / {format_price(symbol, d['sma50'])}\n"
        f"H1 close / SMA500: {format_price(symbol, h['close'])} / {format_price(symbol, h['sma500'])}\n"
        f"H1 SMA50 / SMA200: {format_price(symbol, h['sma50'])} / {format_price(symbol, h['sma200'])}\n"
        f"ADX: {h['adx']:.2f}\n"
        f"+DI: {h['plus_di']:.2f}\n"
        f"-DI: {h['minus_di']:.2f}\n"
        f"Candle UTC: {h['datetime']}"
    )


def check_pair(symbol, state):
    try:
        print(f"Checking {symbol}...")

        daily = get_data(symbol, "1day", 120)
        time.sleep(REQUEST_DELAY_SECONDS)

        h1 = get_data(symbol, "1h", 650)
        time.sleep(REQUEST_DELAY_SECONDS)

        if daily is None or h1 is None:
            return

        add_sma(daily, 50)

        add_sma(h1, 50)
        add_sma(h1, 200)
        add_sma(h1, 500)
        add_adx(h1, 14)

        daily = daily.dropna().reset_index(drop=True)
        h1 = h1.dropna().reset_index(drop=True)

        if len(daily) < 2 or len(h1) < 2:
            print(f"Not enough cleaned data for {symbol}")
            return

        d = daily.iloc[-1]
        h = h1.iloc[-1]
        candle_time = str(h["datetime"])

        buy_signal = (
            d["close"] > d["sma50"] and
            h["close"] > h["sma500"] and
            bullish_cross(h1) and
            h["adx"] > 20 and
            h["plus_di"] > h["minus_di"]
        )

        sell_signal = (
            d["close"] < d["sma50"] and
            h["close"] < h["sma500"] and
            bearish_cross(h1) and
            h["adx"] > 20 and
            h["minus_di"] > h["plus_di"]
        )

        if buy_signal and not already_sent(state, symbol, "BUY", candle_time):
            send_telegram(build_alert(symbol, "BUY", d, h))
            mark_sent(state, symbol, "BUY", candle_time)
            print(f"BUY sent for {symbol}")

        elif sell_signal and not already_sent(state, symbol, "SELL", candle_time):
            send_telegram(build_alert(symbol, "SELL", d, h))
            mark_sent(state, symbol, "SELL", candle_time)
            print(f"SELL sent for {symbol}")

        else:
            print(f"No signal for {symbol}")

    except Exception as e:
        print(f"Error {symbol}: {e}")


def validate_env():
    if not API_KEY:
        raise ValueError("Missing TWELVE_DATA_API_KEY in .env")
    if not BOT_TOKEN:
        raise ValueError("Missing TELEGRAM_BOT_TOKEN in .env")
    if not CHAT_ID:
        raise ValueError("Missing TELEGRAM_CHAT_ID in .env")


def run():
    validate_env()
    state = load_state()

    print("Scanning...")
    for pair in PAIRS:
        check_pair(pair, state)

    save_state(state)
    print("Done.")


if __name__ == "__main__":
    run()