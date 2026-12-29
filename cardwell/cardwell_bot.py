"""Cardwell Range Analyze on XSP, 1-hour bars, regular hours. Paper only: this script never sends orders.

Rule (fixed 2026-12-29, tested in phscanner branch classics-bt, cardwell_xsp.py), script defaults, no filters:
  RSI 14, SMA 50, bull 40-80, bear 20-60, two confirming bars; a signal is the change into a regime at a bar's close.
  Stop 1.5 ATR(14), targets 1/2/3 ATR. Main result: exit at TP3 or stop. TP2 is recorded beside it. Out after 35 trading hours.
  Contract: SPY, nearest strike, call for BUY and put for SELL, first expiry at least 7 days away.
  Paper prices: first 5-minute bar after the event (Polygon), $0.03 slippage a side, $1.30 commission.
XSP level = S&P 500 / 10. REPLAY=1 rebuilds the last weeks, sends one test message and stores nothing.
"""
import datetime as dt
import json
import os
import sys
import time
from pathlib import Path

import pandas as pd
import yfinance as yf

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "night_dip"))
import night_dip as base  # noqa: E402

NY, SLIP, FEE, TARGET, BARS_LIMIT = base.NY, 0.03, 1.30, 30, 420
DATA = Path("docs/cardwell/data/trades.json")
PAGE = "https://asrarabha8-cmyk.github.io/macdscanner/cardwell/"
REPLAY = os.getenv("REPLAY", "") == "1"


def wild(series, length):
    return series.ewm(alpha=1 / length, adjust=False).mean()


def session_bars(symbol, interval, period):
    bars = base.frame(symbol, interval=interval, period=period, auto_adjust=False)[["open", "high", "low", "close"]].dropna()
    bars.index = bars.index.tz_convert(NY)
    return bars.between_time("09:30", "15:59")


def regime(close):
    change = close.diff()
    rsi = 100 * wild(change.clip(lower=0), 14) / wild(change.abs(), 14)
    average = close.rolling(50).mean()
    bull, bear = (close > average) & rsi.between(40, 80), (close < average) & rsi.between(20, 60)
    state = pd.Series(0, index=close.index)
    state[bull & bull.shift(fill_value=False)] = 1
    state[bear & bear.shift(fill_value=False)] = -1
    return state, rsi


def bar_end(stamp):
    return min(stamp + pd.Timedelta(hours=1), stamp.normalize() + pd.Timedelta(hours=16))


def signals(hourly):
    close, previous = hourly.close, hourly.close.shift()
    true_range = pd.concat([hourly.high - hourly.low, (hourly.high - previous).abs(), (hourly.low - previous).abs()], axis=1).max(axis=1)
    atr = wild(true_range, 14)
    state, rsi = regime(close)
    keys = [hourly.index.normalize(), (hourly.index.hour * 60 + hourly.index.minute - 570) // 240]
    big = regime(close.groupby(keys).last())[0].shift().fillna(0).reindex(pd.MultiIndex.from_arrays(keys)).values
    found = []
    for i in range(110, len(hourly)):
        side = int(state.iloc[i])
        if side and side != state.iloc[i - 1]:
            found.append({"bar": hourly.index[i], "side": side, "entry": float(close.iloc[i]), "atr": float(atr.iloc[i]), "h4": bool(big[i] == side)})
    return found, int(state.iloc[-1]), float(rsi.iloc[-1])


def follow(trade, minutes):
    """First touch of the stop or a target on finished 5-minute index bars; the stop wins a tie."""
    start = pd.Timestamp(trade["start"])
    path = minutes[minutes.index >= start].iloc[:BARS_LIMIT]
    side, entry, atr = trade["side"], trade["index"], trade["atr"]
    stop = (path.low <= entry - 1.5 * atr) if side > 0 else (path.high >= entry + 1.5 * atr)
    for name, multiple in (("tp2", 2), ("tp3", 3)):
        if trade.get(name):
            continue
        reach = (path.high >= entry + multiple * atr) if side > 0 else (path.low <= entry - multiple * atr)
        first_stop = stop.values.argmax() if stop.any() else None
        first_reach = reach.values.argmax() if reach.any() else None
        if first_stop is not None and (first_reach is None or first_stop <= first_reach):
            spot, why = first_stop, "stop"
        elif first_reach is not None:
            spot, why = first_reach, "target"
        elif len(path) >= BARS_LIMIT:
            spot, why = BARS_LIMIT - 1, "time"
        else:
            continue
        trade[name] = {"why": why, "at": (path.index[spot] + pd.Timedelta(minutes=5)).isoformat()}
        yield name, why


def next_open(end, minutes_now=None):
    """The moment the contract is bought: straight away, or at the next session's open after the last bar of the day."""
    if end.time() < dt.time(16, 0):
        return end
    return pd.Timestamp(dt.datetime.combine(base.next_session(end.date()), dt.time(9, 30)), tz=NY)


def new_trade(signal, spot, expiries):
    start = next_open(bar_end(signal["bar"]))
    if expiries is None:
        day = start.date() + dt.timedelta(days=7)
        while day.weekday() > 4:
            day += dt.timedelta(days=1)
    else:
        day = next((d for d in expiries if d >= start.date() + dt.timedelta(days=7)), None)
    side, entry, atr = signal["side"], signal["entry"], signal["atr"]
    level = lambda multiple: round(entry + side * multiple * atr, 2)
    return {"id": signal["bar"].isoformat(), "side": side, "start": start.isoformat(), "index": entry, "atr": atr, "h4": signal["h4"], "stop": level(-1.5),
            "t1": level(1), "t2": level(2), "t3": level(3), "strike": round(spot), "expiry": str(day), "tp2": None, "tp3": None, "buy": None}


def cheap_contract(trade, spot):
    """Side by side (added 2026-12-29 at the owner's request): the dearest out-of-the-money contract at $0.30 or less, next session's expiry."""
    day = str(base.next_session(pd.Timestamp(trade["start"]).date()))
    chain = yf.Ticker("SPY").option_chain(day)
    table = chain.calls if trade["side"] > 0 else chain.puts
    price = table.ask.where(table.ask > 0, table.lastPrice)
    table = table.assign(price=price)[((table.strike - spot) * trade["side"] >= 0) & price.between(0.05, 0.30) & (table.strike % 1 == 0)]
    if table.empty:
        return None
    row = table.loc[((table.strike - spot).abs()).idxmin()]
    return {"strike": int(row.strike), "expiry": day, "quote": round(float(row.price), 2), "buy": None, "sell": None, "pnl": None, "peak": None}


def score_cheap(trade):
    cheap = trade.get("cheap")
    if not cheap or cheap["pnl"] is not None or cheap.get("void"):
        return False
    last = pd.Timestamp(f"{cheap['expiry']} 15:50", tz=NY)
    out = min(pd.Timestamp(trade["tp3"]["at"]), last) if trade["tp3"] else last
    if out > base.now():
        return False
    start = pd.Timestamp(trade["start"])
    bars = base.polygon(ticker({**trade, **cheap}), start.date(), dt.date.fromisoformat(cheap["expiry"]))
    buy = price_at(bars, start, 30)
    if buy is None:
        cheap["void"] = base.now() - start > pd.Timedelta(days=5)
        return False
    held = bars[(bars.index > start) & (bars.index < out)]
    sale = price_at(bars, out, 30)
    if sale is None:
        sale = 0.0 if base.now().date() > last.date() and held.empty else (float(held.c.iloc[-1]) if len(held) else None)
    if sale is None:
        return False
    cheap["buy"], cheap["sell"] = round(buy + 0.01, 2), round(max(sale - (0.01 if sale < 1 else SLIP), 0), 2)
    cheap["pnl"] = round((cheap["sell"] - cheap["buy"]) * 100 - FEE, 2)
    cheap["peak"] = round(float(held.c.max()), 2) if len(held) else cheap["buy"]
    return True


def ticker(trade):
    return f"O:SPY{dt.date.fromisoformat(trade['expiry']):%y%m%d}{'C' if trade['side'] > 0 else 'P'}{int(trade['strike']) * 1000:08d}"


def price_at(bars, moment, minutes):
    if bars is None or bars.empty:
        return None
    moment = pd.Timestamp(moment)
    # an event on the last bar of a day is filled at the next session's open
    if moment.time() >= dt.time(16, 0):
        moment = pd.Timestamp(dt.datetime.combine(base.next_session(moment.date()), dt.time(9, 30)), tz=NY)
    picked = bars[(bars.index >= moment) & (bars.index <= moment + pd.Timedelta(minutes=minutes))].between_time("09:30", "15:59")
    return float(picked.o.iloc[0]) if len(picked) else None


def score(trade):
    """Real contract prices, once they are published. Returns True when TP3's result was added."""
    if trade.get("void") or (trade.get("pnl3") is not None and trade.get("pnl2") is not None) or not (trade["tp2"] or trade["tp3"]):
        return False
    bars = base.polygon(ticker(trade), pd.Timestamp(trade["start"]).date(), base.now().date())
    if trade["buy"] is None:
        buy = price_at(bars, trade["start"], 30)
        if buy is None:
            if base.now() - pd.Timestamp(trade["start"]) > pd.Timedelta(days=5):
                trade["void"] = True
            return False
        trade["buy"] = round(buy + SLIP, 2)
    added = False
    for name, key in (("tp2", "pnl2"), ("tp3", "pnl3")):
        if trade[name] and trade.get(key) is None:
            sale = price_at(bars, trade[name]["at"], 60)
            if sale is not None:
                trade["sell" + key[-1]] = round(max(sale - SLIP, 0), 2)
                trade[key] = round((trade["sell" + key[-1]] - trade["buy"]) * 100 - FEE, 2)
                added = added or key == "pnl3"
    return added


def score_rule(trade):
    """Side by side (added 2026-12-30 at the owner's request): the same contract sold at the first 5-minute close at +100% or -50% after costs, else at
    expiry, whatever the index does. Highest and lowest value and their times are kept until expiry."""
    if trade.get("void") or trade.get("path_done"):
        return
    start, last = pd.Timestamp(trade["start"]), pd.Timestamp(f"{trade['expiry']} 15:50", tz=NY)
    if base.now() < start:
        return
    bars = base.polygon(ticker(trade), start.date(), min(base.now().date(), last.date()))
    if trade["buy"] is None:
        buy = price_at(bars, start, 30)
        if buy is None:
            return
        trade["buy"] = round(buy + SLIP, 2)
    held = bars[(bars.index > start) & (bars.index < last)].between_time("09:30", "15:55")
    if held.empty:
        return
    gain = ((held.c - SLIP).clip(lower=0) - trade["buy"] - FEE / 100) / trade["buy"] * 100
    stamp = lambda moment: pd.Timestamp(moment).isoformat()
    trade.update(top=round(float(gain.max()), 1), top_at=stamp(gain.idxmax()), low=round(float(gain.min()), 1), low_at=stamp(gain.idxmin()), now=round(float(gain.iloc[-1]), 1))
    over = base.now() >= last + pd.Timedelta(minutes=30)
    if trade.get("rule") is None:
        hit = gain[(gain >= 100) | (gain <= -50)]
        if len(hit) or over:
            value, moment = (hit.iloc[0], hit.index[0]) if len(hit) else (gain.iloc[-1], gain.index[-1])
            trade["rule"] = {"pct": round(float(value), 1), "pnl": round(float(value) * trade["buy"], 2), "at": stamp(moment), "why": "target" if value >= 100 else "stop" if value <= -50 else "time"}
    trade["path_done"] = bool(over)


def clock(stamp):
    local = pd.Timestamp(stamp).tz_convert(base.RIYADH)
    return f"{local.hour % 12 or 12}:{local:%M} {'مساءً' if local.hour >= 12 else 'صباحًا'}"


def label(trade):
    return f"SPY {'كول' if trade['side'] > 0 else 'بوت'} {trade['strike']} ينتهي {trade['expiry']}"


def entry_text(trade, others, count, ask=0):
    start = pd.Timestamp(trade["start"])
    lines = [f"{'🟢 شراء' if trade['side'] > 0 else '🔴 بيع'} | كاردويل XSP ساعة (ورقي)", "", f"XSP عند {trade['index']:.2f}", f"🎯 الهدف {trade['t3']:.2f} (TP2 عند {trade['t2']:.2f})", f"🛑 الوقف {trade['stop']:.2f}", "",
             f"العقد: {label(trade)}" + (f"، تقريبًا {ask * 100:.0f}$" if ask else ""), "الدخول: " + ("الحين" if start.time() != dt.time(9, 30) else f"افتتاح الجلسة القادمة {start.date()} {clock(start)}")]
    if trade.get("cheap"):
        cheap = trade["cheap"]
        lines.append(f"💵 الرخيص للمقارنة: {'كول' if trade['side'] > 0 else 'بوت'} {cheap['strike']} ينتهي {cheap['expiry']}، تقريبًا {cheap['quote'] * 100:.0f}$")
    if trade["h4"]:
        lines.append("فريم 4 ساعات موافق ✅")
    if others:
        lines.append(f"فيه {others} صفقة ورقية مفتوحة من قبل.")
    return "\n".join(lines + ["", f"تجربة ورقية، صفقة {count} من {TARGET}.", PAGE])


def results(store):
    return [trade["pnl3"] for trade in store["trades"] if trade.get("pnl3") is not None]


def score_text(trade, store):
    why = {"target": "وصل TP3 ✅", "stop": "ضرب الوقف ❌", "time": "انتهى الوقت ⏱"}[trade["tp3"]["why"]]
    lines = ["📊 نتيجة كاردويل XSP (ورقي)", "", f"{label(trade)}: {why}", f"{trade['buy'] * 100:.0f}$ ← {trade['sell3'] * 100:.0f}$ | {trade['pnl3']:+.0f}$"]
    if trade.get("pnl2") is not None:
        lines.append(f"لو خرجت عند TP2: {trade['pnl2']:+.0f}$")
    if trade.get("rule"):
        lines.append(f"قاعدة +100% / -50%: {trade['rule']['pct']:+.0f}% ({trade['rule']['pnl']:+.0f}$)")
    done = results(store)
    if done:
        lines += ["", f"المجموع: {len(done)} من {TARGET} | ربح {sum(x > 0 for x in done)} | المتوسط {sum(done) / len(done):+.0f}$"]
        if len(done) == TARGET:
            lines += ["", "وصلنا 30 صفقة. " + ("المتوسط موجب، القرار لك." if sum(done) > 0 else "المتوسط سالب، نوقف الطريقة.")]
    return "\n".join(lines + ["", PAGE])


def load_index(now):
    hourly, minutes = session_bars("^GSPC", "1h", "120d") / 10, session_bars("^GSPC", "5m", "1mo") / 10
    hourly = hourly[[bar_end(stamp) <= now for stamp in hourly.index]]
    return hourly, minutes[minutes.index + pd.Timedelta(minutes=5) <= now]


def replay():
    now = pd.Timestamp(base.now())
    hourly, minutes = load_index(now)
    spy = session_bars("SPY", "1h", "120d").close
    store = {"trades": []}
    for signal in signals(hourly)[0]:
        if signal["bar"] < minutes.index[0] or signal["bar"] > now - pd.Timedelta(days=3):
            continue
        trade = new_trade(signal, float(spy.asof(signal["bar"])), None)
        list(follow(trade, minutes))
        store["trades"].append(trade)
        score(trade)
        trade["cheap"] = {"strike": round(float(spy.asof(signal["bar"])) * (1 + 0.014 * trade["side"])), "expiry": str(base.next_session(pd.Timestamp(trade["start"]).date())), "quote": 0.3, "pnl": None}
        score_cheap(trade)
        score_rule(trade)
        print("rule", trade.get("rule"), trade.get("top"), trade.get("top_at"), trade.get("low"), trade.get("low_at"))
        print({key: trade.get(key) for key in ("id", "side", "index", "stop", "t2", "t3", "h4", "strike", "expiry", "tp2", "tp3", "buy", "pnl2", "pnl3")}, flush=True)
    done = [trade for trade in store["trades"] if trade.get("pnl3") is not None]
    print("replayed", len(store["trades"]), "priced", len(done))
    head = "🧪 تجربة على صفقة سابقة، مو إشارة اليوم\n\n"
    if done:
        base.telegram(head + entry_text(done[-1], 0, 1))
        base.telegram(head + score_text(done[-1], {"trades": []}))


def main():
    if REPLAY:
        return replay()
    now = pd.Timestamp(base.now())
    if now.minute % 30 < 2:                      # let the hourly bar settle
        time.sleep(100 - now.second if now.minute % 30 == 0 else 40)
        now = pd.Timestamp(base.now())
    store = json.loads(DATA.read_text(encoding="utf-8")) if DATA.exists() else {"start": str(now.date()), "trades": [], "last": None}
    before = json.dumps(store, sort_keys=True)
    hourly, minutes = load_index(now)
    known = {trade["id"] for trade in store["trades"]}
    found, state, rsi = signals(hourly)
    for signal in found:
        end = bar_end(signal["bar"])
        if signal["bar"].isoformat() in known or end.date() != now.date() or str(end.date()) < store["start"]:
            continue
        spot = float(session_bars("SPY", "5m", "5d").close.asof(end - pd.Timedelta(minutes=5)))
        try:
            expiries = [dt.date.fromisoformat(day) for day in yf.Ticker("SPY").options] or None
        except Exception as error:
            print("no expiries:", type(error).__name__)
            expiries = None
        trade = new_trade(signal, spot, expiries)
        others = sum(1 for old in store["trades"] if not old["tp3"] and not old.get("void"))
        ask = 0
        try:
            chain = yf.Ticker("SPY").option_chain(trade["expiry"])
            table = chain.calls if trade["side"] > 0 else chain.puts
            ask = float(table[table.strike == float(trade["strike"])].iloc[0].ask or 0)
        except Exception as error:
            print("no quote:", type(error).__name__)
        try:
            trade["cheap"] = cheap_contract(trade, spot)
        except Exception as error:
            print("no cheap contract:", type(error).__name__)
        base.telegram(entry_text(trade, others, len(store["trades"]) + 1, ask) + ("" if now - end < pd.Timedelta(minutes=20) else f"\n⚠️ تأخر التنبيه، الإشارة كانت {clock(end)}."))
        store["trades"].append(trade)
    for trade in store["trades"]:
        if trade["tp3"]:
            continue
        for name, why in list(follow(trade, minutes)):
            if name == "tp3":
                base.telegram(f"⏰ وقت الخروج، كاردويل XSP (ورقي)\n\n{label(trade)}\n" + {"target": "وصل الهدف TP3 ✅", "stop": "ضرب الوقف ❌", "time": "انتهت المدة ⏱"}[why] + "\n\nالنتيجة بالدولار توصلك بعد الإغلاق.")
            elif why == "target":
                base.telegram(f"🎯 كاردويل XSP (ورقي): وصل TP2\n\n{label(trade)}\nنكمل على الورق إلى {trade['t3']:.2f}.")
    if now.time() >= dt.time(16, 20):
        for trade in store["trades"]:
            score_rule(trade)
            if score(trade):
                base.telegram(score_text(trade, store))
            if score_cheap(trade):
                cheap, done = trade["cheap"], [t["cheap"]["pnl"] for t in store["trades"] if t.get("cheap") and t["cheap"]["pnl"] is not None]
                base.telegram(f"💵 العقد الرخيص، كاردويل XSP (ورقي)\n\nSPY {'كول' if trade['side'] > 0 else 'بوت'} {cheap['strike']}: {cheap['buy'] * 100:.0f}$ ← {cheap['sell'] * 100:.0f}$ | {cheap['pnl']:+.0f}$\nأعلى قيمة وصلها {cheap['peak'] * 100:.0f}$\n\nالمجموع: {len(done)} صفقة | المتوسط {sum(done) / len(done):+.0f}$")
    store["last"] = {"bar": hourly.index[-1].isoformat(), "state": state, "rsi": round(rsi, 1), "price": round(float(hourly.close.iloc[-1]), 2)}
    if json.dumps(store, sort_keys=True) != before:
        DATA.parent.mkdir(parents=True, exist_ok=True)
        DATA.write_text(json.dumps(store, ensure_ascii=False, indent=1), encoding="utf-8")
    print("bar", store["last"], "trades", len(store["trades"]))


if __name__ == "__main__":
    main()
