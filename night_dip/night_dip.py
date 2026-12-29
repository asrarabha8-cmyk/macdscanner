"""One-night dip on SPY and QQQ. Paper only: this script never sends orders.

Rule (fixed 2026-12-29, tested in phscanner branch classics-bt):
  price at 15:48 New York above the 200-day average and RSI(2) under 10
  -> paper buy of one call, strike nearest the price, first expiry after today, at 15:55
  -> paper sale the next session at 09:35. No stop.
Modes: alert (before the close), sell (09:36 reminder), score (after the close, real prices from Polygon).
REPLAY_DATE=YYYY-MM-DD runs alert and score for an old day, marks the messages as a test and stores nothing.
"""
import datetime as dt
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import yfinance as yf

NY, RIYADH = ZoneInfo("America/New_York"), ZoneInfo("Asia/Riyadh")
SYMBOLS = ["SPY", "QQQ"]
SLIP, FEE = 0.02, 1.30
TARGET = 30
DATA = Path("docs/night/data/trades.json")
PAGE = "https://asrarabha8-cmyk.github.io/macdscanner/night/"
MODE = os.getenv("MODE", "alert")
REPLAY = os.getenv("REPLAY_DATE", "").strip()
POLY = os.getenv("POLYGON_API_KEY", "").strip()


def now():
    return dt.datetime.now(NY)


def telegram(text):
    if REPLAY:
        text = "🧪 تجربة على يوم سابق، مو إشارة اليوم\n\n" + text
    print(text, "\n", flush=True)
    token, chat = os.getenv("TG_TOKEN"), os.getenv("TG_CHAT")
    if not token or not chat:
        raise SystemExit("telegram secrets are missing")
    data = urllib.parse.urlencode({"chat_id": chat, "text": text, "disable_web_page_preview": "true"}).encode()
    for attempt in range(3):
        try:
            with urllib.request.urlopen(f"https://api.telegram.org/bot{token}/sendMessage", data=data, timeout=20) as reply:
                if json.load(reply).get("ok"):
                    return
        except Exception as error:
            print("telegram failed:", type(error).__name__, getattr(error, "code", ""))
        time.sleep(5)
    raise SystemExit("telegram message was not delivered")


def frame(symbol, **options):
    for attempt in range(4):
        try:
            data = yf.download(symbol, progress=False, **options)
            if data is not None and len(data):
                if isinstance(data.columns, pd.MultiIndex):
                    data.columns = [column[0] for column in data.columns]
                return data.rename(columns=str.lower)
        except Exception as error:
            print("yahoo failed:", error)
        time.sleep(10)
    raise SystemExit(f"no price data for {symbol}")


def polygon(ticker, first, last):
    url = f"https://api.polygon.io/v2/aggs/ticker/{ticker}/range/5/minute/{first}/{last}?adjusted=false&sort=asc&limit=5000&apiKey={POLY}"
    for attempt in range(6):
        try:
            rows = json.load(urllib.request.urlopen(url, timeout=30)).get("results") or []
            bars = pd.DataFrame(rows)
            if len(bars):
                bars.index = pd.to_datetime(bars.t, unit="ms", utc=True).dt.tz_convert(NY)
            return bars
        except urllib.error.HTTPError as error:
            print("polygon", error.code)
        except Exception as error:
            print("polygon", type(error).__name__)
        time.sleep(20)
    return None


def bar_open(bars, day, first, last):
    if bars is None or bars.empty:
        return None
    picked = bars[(bars.index.date == day)].between_time(first, last)
    return float(picked.o.iloc[0]) if len(picked) else None


def path(bars, day, entry):
    """Best and worst value of the contract in the sale session (5-minute closes, 09:35 to 15:50), and a second paper exit:
    target +200%, stop -50%, otherwise sold at 12:00 (fixed 2026-12-29 from phscanner excursion_test)."""
    session = bars[bars.index.date == day].between_time("09:35", "15:49")
    if session.empty:
        return {}
    value = session.c - SLIP
    top, bottom = value.idxmax(), value.idxmin()
    morning = value.between_time("09:35", "11:59")
    hit = morning[(morning >= 3 * entry) | (morning <= 0.5 * entry)]
    chosen = hit.iloc[0] if len(hit) else (morning.iloc[-1] if len(morning) else value.iloc[0])
    clock = lambda stamp: f"{stamp:%H:%M}"
    return {"peak": round(float(value.max()), 2), "peak_time": clock(top), "low": round(float(max(value.min(), 0)), 2), "low_time": clock(bottom),
            "pnl_noon": round((max(float(chosen), 0) - entry) * 100 - FEE, 2)}


def rsi2(close):
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=0.5, adjust=False).mean().iloc[-1]
    loss = (-delta.clip(upper=0)).ewm(alpha=0.5, adjust=False).mean().iloc[-1]
    return 100.0 * gain / (gain + loss) if gain + loss else 50.0


def live_price(symbol, day):
    """Last price of the session, or None when the market is closed (holiday or 1 pm close)."""
    if REPLAY:
        bars = polygon(symbol, day, day)
        if bars is None or bars.empty:
            return None
        picked = bars.between_time("15:45", "15:45")
        return float(picked.c.iloc[0]) if len(picked) else None
    bars = frame(symbol, interval="1m", period="1d", auto_adjust=False)
    stamp = bars.index[-1].tz_convert(NY)
    if stamp.date() != day or now() - stamp > dt.timedelta(minutes=12):
        return None
    return float(bars.close.iloc[-1])


def reading(symbol, day):
    price = live_price(symbol, day)
    if price is None:
        return None
    close = frame(symbol, start="2023-01-01", auto_adjust=True)["close"].dropna()
    close.index = pd.to_datetime(close.index).tz_localize(None)
    past = close[close.index.date < day].iloc[-600:]
    if REPLAY:                                   # put the old price on the adjusted scale
        raw = frame(symbol, start="2023-01-01", auto_adjust=False)["close"].dropna()
        adjusted_close = close[close.index.date == day].iloc[0]
        price_adjusted = price * float(adjusted_close) / float(raw[pd.to_datetime(raw.index).date == day].iloc[0])
    else:
        price_adjusted = price
    series = pd.concat([past, pd.Series([price_adjusted], index=[pd.Timestamp(day)])])
    average, value = float(series.iloc[-200:].mean()), rsi2(series)
    return {"price": round(price, 2), "rsi": round(value, 1), "avg200": round(average, 2),
            "signal": bool(price_adjusted > average and value < 10)}


def next_session(day):
    """Next New York weekday that is not a full market holiday."""
    from pandas.tseries.holiday import (AbstractHolidayCalendar, GoodFriday, Holiday, USLaborDay, USMartinLutherKingJr,
                                        USMemorialDay, USPresidentsDay, USThanksgivingDay, nearest_workday, sunday_to_monday)

    class Exchange(AbstractHolidayCalendar):
        rules = [Holiday("New Year", month=1, day=1, observance=sunday_to_monday), USMartinLutherKingJr, USPresidentsDay, GoodFriday,
                 USMemorialDay, Holiday("Juneteenth", month=6, day=19, observance=nearest_workday),
                 Holiday("Independence Day", month=7, day=4, observance=nearest_workday), USLaborDay, USThanksgivingDay,
                 Holiday("Christmas", month=12, day=25, observance=nearest_workday)]

    closed = {stamp.date() for stamp in Exchange().holidays(day, day + dt.timedelta(days=15))}
    step = day + dt.timedelta(days=1)
    while step.weekday() > 4 or step in closed:
        step += dt.timedelta(days=1)
    return step


def quote(symbol, expiry, strike):
    try:
        calls = yf.Ticker(symbol).option_chain(expiry).calls
        row = calls[calls.strike == float(strike)].iloc[0]
        return float(row.bid or 0), float(row.ask or 0)
    except Exception as error:
        print("no quote:", symbol, type(error).__name__)
        return 0.0, 0.0


def contract(trade):
    expiry = dt.date.fromisoformat(trade["expiry"])
    return f"O:{trade['symbol']}{expiry:%y%m%d}C{int(trade['strike']) * 1000:08d}"


def riyadh(day, clock):
    hour, minute = map(int, clock.split(":"))
    moment = dt.datetime.combine(day, dt.time(hour, minute), NY).astimezone(RIYADH)
    return f"{moment.hour % 12 or 12}:{moment:%M} {'مساءً' if moment.hour >= 12 else 'صباحًا'}"


def wait_until(clock):
    hour, minute = map(int, clock.split(":"))
    target = now().replace(hour=hour, minute=minute, second=0, microsecond=0)
    seconds = (target - now()).total_seconds()
    if 0 < seconds < 2400:
        time.sleep(seconds)


def nights(store):
    """One result per night: SPY when it has a signal, otherwise QQQ."""
    chosen = {}
    for trade in store["trades"]:
        if trade.get("pnl") is not None and (trade["date"] not in chosen or trade["symbol"] == "SPY"):
            chosen[trade["date"]] = trade
    return [chosen[key] for key in sorted(chosen)]


def alert(store, day):
    if any(run == str(day) for run in store["runs"]) and not REPLAY:
        print("already handled")
        return
    if not REPLAY:
        wait_until("15:48")
        if not dt.time(15, 40) <= now().time() < dt.time(15, 59):
            print("outside the alert window")
            return
    readings = {symbol: reading(symbol, day) for symbol in SYMBOLS}
    if any(value is None for value in readings.values()):
        print("market closed or price is old", readings)
        return
    print(readings)
    session = next_session(day)
    found = []
    for symbol, value in readings.items():
        if value["signal"]:
            trade = {"date": str(day), "symbol": symbol, "price": value["price"], "rsi": value["rsi"], "strike": round(value["price"]),
                     "expiry": str(session), "sell_day": str(session), "entry": None, "exit": None, "pnl": None}
            found.append(trade)
    if found:
        lines = ["🌙 إشارة شراء الهبوط، ليلة وحدة (ورقي)", ""]
        for trade in found:
            ask = 0 if REPLAY else quote(trade["symbol"], trade["expiry"], trade["strike"])[1]
            lines += [f"• {trade['symbol']} كول {trade['strike']} ينتهي {trade['expiry']}",
                      f"  السعر الحالي {trade['price']} | RSI {trade['rsi']}" + (f" | العقد تقريبًا {ask * 100:.0f}$" if ask else "")]
        lines += ["", f"الدخول: {riyadh(day, '15:55')}", f"البيع: {riyadh(session, '09:35')} يوم {session}",
                  "ما فيه وقف بالليل: ممكن يخسر العقد كله."]
        if len(found) == 2:
            lines.append("المؤشرين نفس الرهان، والحساب يمشي على SPY.")
        lines += ["", f"تجربة على الورق، ليلة {len(nights(store)) + 1} من {TARGET}.", PAGE]
        telegram("\n".join(lines))
        store["trades"] += found
    elif day.weekday() == 4 and not REPLAY:
        week = {str(day - dt.timedelta(days=back)) for back in range(5)}
        if not any(trade["date"] in week for trade in store["trades"]):
            telegram("🌙 شراء الهبوط: ما فيه إشارة هذا الأسبوع. البوت شغال.")
    if REPLAY and not found:
        telegram(f"🌙 {day}: ما فيه إشارة.")
    store["runs"] = (store["runs"] + [str(day)])[-30:]
    store["last"] = {"date": str(day), **readings}


def sell(store, day):
    due = [trade for trade in store["trades"] if trade["sell_day"] == str(day) and trade["pnl"] is None and not trade.get("reminded")]
    if not due:
        print("nothing to sell")
        return
    wait_until("09:35")
    if not dt.time(9, 30) <= now().time() < dt.time(11, 0):
        return
    lines = ["⏰ وقت البيع، شراء الهبوط (ورقي)", ""]
    for trade in due:
        bid = quote(trade["symbol"], trade["expiry"], trade["strike"])[0]
        lines.append(f"• {trade['symbol']} كول {trade['strike']}" + (f" | السعر تقريبًا {bid * 100:.0f}$" if bid else ""))
        trade["reminded"] = True
    lines += ["", "النتيجة النهائية توصلك بعد الإغلاق."]
    telegram("\n".join(lines))


def score(store, day):
    done = []
    for trade in store["trades"]:
        if trade["pnl"] is not None or trade.get("void") or (trade["sell_day"] >= str(day) and now().time() < dt.time(10, 0) and not REPLAY) or trade["sell_day"] > str(now().date()):
            continue
        entry_day, sell_day = dt.date.fromisoformat(trade["date"]), dt.date.fromisoformat(trade["sell_day"])
        bars = polygon(contract(trade), entry_day, sell_day)
        buy, sale = bar_open(bars, entry_day, "15:55", "15:59"), bar_open(bars, sell_day, "09:35", "09:45")
        if buy is None or sale is None:
            print("price missing:", trade)
            if (day - sell_day).days > 5:
                trade["void"] = True
                telegram(f"🌙 {trade['symbol']} {trade['date']}: ما لقيت سعر العقد، فالصفقة ما تنحسب.")
            continue
        trade["entry"], trade["exit"] = round(buy + SLIP, 2), round(max(sale - SLIP, 0), 2)
        trade["pnl"] = round((trade["exit"] - trade["entry"]) * 100 - FEE, 2)
        trade["pct"] = round(trade["pnl"] / trade["entry"], 1)
        trade.update(path(bars, sell_day, trade["entry"]))
        done.append(trade)
    if done:
        lines = ["🌙 نتيجة شراء الهبوط (ورقي)", ""]
        for trade in done:
            lines.append(f"{'✅' if trade['pnl'] > 0 else '❌'} {trade['symbol']} كول {trade['strike']}: {trade['entry'] * 100:.0f}$ ← {trade['exit'] * 100:.0f}$ | {trade['pnl']:+.0f}$ ({trade['pct']:+.0f}%)")
            if "peak" in trade:
                lines.append(f"   أعلى قيمة {trade['peak'] * 100:.0f}$ الساعة {riyadh(dt.date.fromisoformat(trade['sell_day']), trade['peak_time'])} | أدنى {trade['low'] * 100:.0f}$")
                lines.append(f"   لو انتظرت لين {riyadh(dt.date.fromisoformat(trade['sell_day']), '12:00')} (هدف +200%، وقف -50%): {trade['pnl_noon']:+.0f}$")
        if not REPLAY:
            results = [trade["pnl"] for trade in nights(store)]
            lines += ["", f"المجموع: {len(results)} من {TARGET} ليلة | ربح {sum(value > 0 for value in results)} | المتوسط {sum(results) / len(results):+.0f}$ لليلة"]
            if len(results) == TARGET:
                lines += ["", "وصلنا 30 ليلة. " + ("المتوسط موجب، القرار لك." if sum(results) > 0 else "المتوسط سالب، نوقف الطريقة.")]
        telegram("\n".join(lines + ["", PAGE]))


def main():
    store = json.loads(DATA.read_text(encoding="utf-8")) if DATA.exists() else {"start": str(now().date()), "runs": [], "trades": []}
    if REPLAY:
        day = dt.date.fromisoformat(REPLAY)
        store = {"start": REPLAY, "runs": [], "trades": []}
        alert(store, day)
        score(store, day + dt.timedelta(days=5))
        return
    {"alert": alert, "sell": sell, "score": score}[MODE](store, now().date())
    store["updated"] = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%MZ")
    DATA.parent.mkdir(parents=True, exist_ok=True)
    DATA.write_text(json.dumps(store, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
