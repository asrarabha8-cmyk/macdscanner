"""Two-month iron condor on quiet large stocks. Paper only: this script never sends orders.

Rule (fixed 2026-12-29, tested in phscanner branch classics-bt, research/classics/heavy60.md):
  once a week (first session), for each stock without an open trade: listed expiry nearest 60 days (45-75);
  trade only when no earnings report falls between today and that expiry;
  sell the put and the call at about 20 delta, S*exp(-/+0.84*sd), buy wings 0.6*sd further, sd from the at-the-money straddle;
  hold to expiry. No stop. One open trade per stock.
Entry price as in the test: last trade of each leg between 14:00 and 16:00, else its last trade of the day; $0.03 + $0.65 a leg.
Modes: alert (in the session), score (after the close). REPLAY_DATE=YYYY-MM-DD plays an old day and stores nothing.
"""
import datetime as dt
import json
import math
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd
import yfinance as yf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "night_dip"))
from night_dip import NY, POLY, REPLAY, live_price, now, polygon, telegram  # noqa: E402

STOCKS = ["KO", "PG", "JNJ", "WMT", "PEP", "MCD", "VZ", "CL", "DUK", "SO", "MRK", "BRK.B"]
NAMES = {"KO": "كوكاكولا", "PG": "بروكتر", "JNJ": "جونسون", "WMT": "وول مارت", "PEP": "بيبسي", "MCD": "ماكدونالدز", "VZ": "فيرايزون",
         "CL": "كولجيت", "DUK": "ديوك", "SO": "ساوذرن", "MRK": "ميرك", "BRK.B": "بيركشاير"}
COST = 0.03 + 0.0065
TARGET = 30
SIGNS = [1, -1, 1, -1]                    # short put, long put, short call, long call
DATA = Path("docs/condor/data/trades.json")
PAGE = "https://asrarabha8-cmyk.github.io/macdscanner/condor/"
MODE = os.getenv("MODE", "alert")
day_of = dt.date.fromisoformat


def api(path, **query):
    url = "https://api.polygon.io" + path + "?" + urllib.parse.urlencode({**query, "apiKey": POLY})
    for attempt in range(6):
        try:
            return json.load(urllib.request.urlopen(url, timeout=40)).get("results") or []
        except urllib.error.HTTPError as error:
            print("polygon", error.code)
        except Exception as error:
            print("polygon", type(error).__name__)
        time.sleep(15)
    raise RuntimeError("polygon is not answering")


def closes(symbol, first, last):
    rows = api(f"/v2/aggs/ticker/{symbol}/range/1/day/{first}/{last}", adjusted="false", sort="asc", limit=500)
    # daily bars are stamped 04:00/05:00 UTC, and since late 2026 stocks at 02:00 UTC: the UTC date is the session in every case
    return {dt.datetime.fromtimestamp(row["t"] / 1000, dt.timezone.utc).date(): float(row["c"]) for row in rows}


def last_trades(ticker, first, last):
    """Last trade of every session, taken after 14:00 when there is one."""
    bars = polygon(ticker, first, last)
    if bars is None:
        raise RuntimeError("polygon is not answering")
    if bars.empty:
        return pd.Series(dtype=float)
    price = bars.c.between_time("09:30", "15:59")
    late = price.between_time("14:00", "15:59")
    return late.groupby(late.index.date).last().combine_first(price.groupby(price.index.date).last())


def reports(symbol, day):
    """(last report, next report, is the next one only an estimate)"""
    for attempt in range(4):
        try:
            table = yf.Ticker(symbol.replace(".", "-")).get_earnings_dates(limit=24)
            dates = sorted({stamp.date() for stamp in table.index})
            break
        except Exception as error:
            print("earnings", symbol, type(error).__name__, error)
            time.sleep(8)
    else:
        return None
    past = [date for date in dates if date < day]
    ahead = [date for date in dates if date >= day]
    if not past:
        return None
    if ahead and (ahead[0] - past[-1]).days <= 110:
        return past[-1], ahead[0], False
    return past[-1], max(past[-1] + dt.timedelta(days=84), day), True      # no date published: assume an early one


def spread_sd(value, gap, price):
    """Expected move from a straddle whose strike is `gap` away from the price (normal model)."""
    if value <= gap * 1.02:
        return None
    low, high = 1e-4 * price, 2 * price
    for _ in range(60):
        mid = (low + high) / 2
        worth = 2 * mid * math.exp(-0.5 * (gap / mid) ** 2) / math.sqrt(2 * math.pi) + gap * math.erf(gap / mid / math.sqrt(2))
        low, high = (mid, high) if worth < value else (low, mid)
    return low / price


def chain_quotes(symbol, expiry):
    """{(kind, strike): (bid, ask, last)} from Yahoo; empty when it does not answer."""
    if REPLAY:
        return {}
    for attempt in range(3):
        try:
            chain = yf.Ticker(symbol.replace(".", "-")).option_chain(expiry)
            table = {}
            for kind, rows in (("put", chain.puts), ("call", chain.calls)):
                for row in rows.itertuples():
                    table[kind, float(row.strike)] = tuple(0.0 if pd.isna(x) else float(x) for x in (row.bid, row.ask, row.lastPrice))
            return table
        except Exception as error:
            print("chain", symbol, type(error).__name__)
            time.sleep(5)
    return {}


def contracts(symbol, day, **query):
    rows = []
    for kind in ("put", "call"):
        options = dict(underlying_ticker=symbol, contract_type=kind, limit=1000, **query)
        if REPLAY:
            options["as_of"] = str(day)
        rows += api("/v3/reference/options/contracts", **options)
    return [row for row in rows if row.get("shares_per_contract", 100) == 100]


def build(symbol, day, price, next_report):
    """A trade, or a short reason why there is none."""
    span = lambda days: str(day + dt.timedelta(days=days))
    near_money = contracts(symbol, day, **{"expiration_date.gte": span(45), "expiration_date.lte": span(75),
                                           "strike_price.gte": price * 0.95, "strike_price.lte": price * 1.05})
    expiries = sorted({row["expiration_date"] for row in near_money}, key=lambda e: abs((day_of(e) - day).days - 60))
    if not expiries:
        return "no expiry"
    expiry = expiries[0]
    if day_of(expiry) >= next_report:
        return "earnings"
    table = {"put": {}, "call": {}}
    for row in contracts(symbol, day, expiration_date=expiry, **{"strike_price.gte": price * 0.6, "strike_price.lte": price * 1.6}):
        table[row["contract_type"]][float(row["strike_price"])] = row["ticker"]
    both = set(table["put"]) & set(table["call"])
    if not both:
        return "no strikes"
    quotes = chain_quotes(symbol, expiry)

    def value(kind, strike):
        bid, ask, last = quotes.get((kind, strike), (0, 0, 0))
        if bid > 0 and ask > 0:
            return (bid + ask) / 2
        if last > 0:
            return last
        series = last_trades(table[kind][strike], day, day)
        return float(series.iloc[-1]) if len(series) else None

    center = min(both, key=lambda strike: abs(strike - price))
    put, call = value("put", center), value("call", center)
    if put is None or call is None:
        return "no price"
    sd = spread_sd(put + call, abs(price - center), price)
    if sd is None:
        return "no price"
    near = lambda kind, goal, allowed: min((k for k in table[kind] if allowed(k)), key=lambda k: abs(k - goal), default=None)
    sp = near("put", price * math.exp(-0.84 * sd), lambda k: k < price)
    sc = near("call", price * math.exp(0.84 * sd), lambda k: k > price)
    lp = near("put", sp - 0.6 * sd * price, lambda k: k < sp) if sp else None
    lc = near("call", sc + 0.6 * sd * price, lambda k: k > sc) if sc else None
    if None in (sp, sc, lp, lc):
        return "no strikes"
    legs = [("put", sp), ("put", lp), ("call", sc), ("call", lc)]
    values = [value(*leg) for leg in legs]
    if None in values:
        return "no price"
    credit = sum(sign * x for sign, x in zip(SIGNS, values))
    width = max(sp - lp, lc - sc)
    if not 0 < credit < width:
        return "no price"
    natural = None
    if all(leg in quotes and quotes[leg][0] > 0 and quotes[leg][1] > 0 for leg in legs):
        natural = round(sum(quotes[leg][0] if sign > 0 else -quotes[leg][1] for sign, leg in zip(SIGNS, legs)), 2)
    return {"date": str(day), "symbol": symbol, "price": round(price, 2), "expiry": expiry, "strikes": [sp, lp, sc, lc],
            "tickers": [table[kind][strike] for kind, strike in legs], "width": width, "estimate": round(credit, 2), "natural": natural,
            "sd": round(sd, 4), "next_report": str(next_report), "credit": None, "pnl": None}


def closed(store):
    return [trade for trade in store["trades"] if trade.get("pnl") is not None]


def active(store):
    return [trade for trade in store["trades"] if trade.get("pnl") is None and not trade.get("void")]


def show(number):
    return f"{number:g}"


def describe(trade):
    sp, lp, sc, lc = trade["strikes"]
    credit = trade["credit"] or trade["estimate"]
    lines = [f"• {NAMES[trade['symbol']]} ({trade['symbol']})، السعر {trade['price']}",
             f"  بوت: بيع {show(sp)} وشراء {show(lp)}", f"  كول: بيع {show(sc)} وشراء {show(lc)}", f"  ينتهي {trade['expiry']}",
             f"  تكسب بالكثير حوالي {credit * 100 - 400 * COST:.0f}$ | تخسر بالكثير حوالي {(trade['width'] - credit) * 100 + 800 * COST:.0f}$"]
    if trade.get("natural") is not None and trade["natural"] < 0.6 * trade["estimate"]:
        lines.append(f"  ⚠️ فرق البيع والشراء واسع: التنفيذ الفوري يعطيك {max(trade['natural'], 0) * 100:.0f}$ بس")
    return lines


def week_of(date):
    return date.isocalendar()[:2]


def stock_price(symbol, day):
    if REPLAY:
        return closes(symbol, day, day).get(day)
    return live_price(symbol.replace(".", "-"), day)


def alert(store, day):
    if any(week_of(day_of(run)) == week_of(day) for run in store["runs"]):
        print("this week is done")
        return
    if not REPLAY and not dt.time(14, 0) <= now().time() < dt.time(15, 58):
        print("outside the alert window")
        return
    if stock_price("SPY", day) is None:
        print("market closed")
        return
    busy, found, coming, notes = {trade["symbol"] for trade in active(store)}, [], [], {}
    for symbol in STOCKS:
        if symbol in busy:
            notes[symbol] = "open"
            continue
        try:
            dates, price = reports(symbol, day), stock_price(symbol, day)
            if not dates or price is None:
                notes[symbol] = "no data"
                continue
            coming.append((dates[1], symbol, dates[2]))
            result = build(symbol, day, price, dates[1])
        except (Exception, SystemExit) as error:
            print(symbol, type(error).__name__, error)
            result = "no data"
        if isinstance(result, dict):
            found.append(result)
            notes[symbol] = "new"
        else:
            notes[symbol] = result
    print(notes)
    if len([1 for note in notes.values() if note == "no data"]) > 6:
        raise SystemExit("most stocks have no data; the next run tries again")
    upcoming = [f"{NAMES[symbol]} {date:%d/%m}" + (" تقريبًا" if guess else "") for date, symbol, guess in sorted(coming) if notes[symbol] == "earnings"][:4]
    if found:
        lines = ["🦅 كوندور الشهرين (ورقي)", ""]
        for trade in found:
            lines += describe(trade) + [""]
        lines += ["ما فيه إعلان أرباح قبل انتهاء العقود. نمسكها للنهاية.", "الأسعار تقريبية، والمحسوب سعر آخر الجلسة."]
    else:
        lines = ["🦅 كوندور الشهرين: ما فيه صفقة جديدة هذا الأسبوع."]
        if upcoming:
            lines += ["ننتظر إعلانات الأرباح: " + "، ".join(upcoming) + "."]
    running = [trade for trade in active(store) if trade.get("value") is not None]
    if running:
        lines += ["", "المفتوحة (لو قفلناها الحين):"] + [f"• {NAMES[t['symbol']]}: {t['now']:+.0f}$ | ينتهي {t['expiry']}" for t in running]
    telegram("\n".join(lines + ["", f"اكتمل {len(closed(store))} من {TARGET} صفقة.", PAGE]))
    store["trades"] += found
    store["runs"] = (store["runs"] + [str(day)])[-60:]
    store["last"] = {"date": str(day), "notes": notes, "coming": [[str(d), s, g] for d, s, g in sorted(coming)]}


def follow(trade, day):
    """Fill the entry, today's value and the result. Returns True when the trade has just ended."""
    start, expiry = day_of(trade["date"]), day_of(trade["expiry"])
    legs = [last_trades(ticker, start, min(day, expiry)) for ticker in trade["tickers"]]
    if trade["credit"] is None:
        if any(start not in leg.index for leg in legs):
            if (day - start).days > 5:
                trade["void"] = True
                telegram(f"🦅 {NAMES[trade['symbol']]} {trade['date']}: ما تداولت كل العقود يوم الدخول، فالصفقة ما تنحسب.")
            return False
        credit = sum(sign * float(leg[start]) for sign, leg in zip(SIGNS, legs))
        if not 0 < credit < trade["width"]:
            trade["void"] = True
            telegram(f"🦅 {NAMES[trade['symbol']]} {trade['date']}: أسعار الدخول غير منطقية، فالصفقة ما تنحسب.")
            return False
        trade["credit"] = round(credit, 2)
    credit, cost = trade["credit"], 4 * COST
    joined = pd.concat(legs, axis=1, join="inner")
    values = sum(sign * joined.iloc[:, i] for i, sign in enumerate(SIGNS)).clip(lower=0, upper=trade["width"])
    values = values[[date < expiry for date in values.index]]
    result = lambda value: round((credit - value - 2 * cost) * 100, 2)
    later = values.iloc[1:]
    if len(later):
        trade.update(value=round(float(later.iloc[-1]), 2), value_date=str(later.index[-1]), now=result(float(later.iloc[-1])),
                     best=result(float(later.min())), best_date=str(later.idxmin()), worst=result(float(later.max())), worst_date=str(later.idxmax()))
        hits = [i for i in range(len(later)) if later.iloc[i] <= 0.5 * credit]
        if hits and hits[0] + 1 < len(later) and trade.get("half") is None:       # comparison only: taken back the next session
            trade["half"], trade["half_date"] = result(float(later.iloc[hits[0] + 1])), str(later.index[hits[0] + 1])
    if day < expiry or (day == expiry and now().time() < dt.time(16, 30) and not REPLAY):
        return False
    final = closes(trade["symbol"], expiry, expiry).get(expiry)
    if final is None:
        return False
    sp, lp, sc, lc = trade["strikes"]
    owed = max(sp - final, 0) - max(lp - final, 0) + max(final - sc, 0) - max(final - lc, 0)
    trade["final"] = final
    trade["pnl"] = round((credit - owed - cost - (cost if owed > 0 else 0)) * 100, 2)
    if trade.get("half") is None:
        trade["half"] = trade["pnl"]
    dates = reports(trade["symbol"], start)
    trade["report_inside"] = bool(dates and not dates[2] and dates[1] <= expiry)
    return True


def score(store, day):
    done = []
    for trade in active(store):
        try:
            if follow(trade, day):
                done.append(trade)
        except RuntimeError as error:
            print(trade["symbol"], error)
    if not done:
        return
    lines = ["🦅 نتيجة كوندور الشهرين (ورقي)", ""]
    for trade in done:
        lines.append(f"{'✅' if trade['pnl'] > 0 else '❌'} {NAMES[trade['symbol']]}: {trade['pnl']:+.0f}$ | السهم قفل على {trade['final']:.2f}")
        if "best" in trade:
            lines.append(f"   أحسن وقت {trade['best']:+.0f}$ يوم {trade['best_date']} | أسوأ وقت {trade['worst']:+.0f}$")
        lines.append(f"   لو قفلنا عند نص الربح: {trade['half']:+.0f}$")
        if trade["report_inside"]:
            lines.append("   ⚠️ نزل إعلان أرباح داخل المدة على غير الموعد المتوقع.")
    if not REPLAY:
        results = [trade["pnl"] for trade in closed(store)]
        lines += ["", f"المجموع: {len(results)} من {TARGET} | ربح {sum(x > 0 for x in results)} | المتوسط {sum(results) / len(results):+.0f}$"]
        if len(results) >= TARGET > len(results) - len(done):
            lines += ["", f"وصلنا {TARGET} صفقة. " + ("المتوسط موجب، القرار لك." if sum(results) > 0 else "المتوسط سالب، نوقف الطريقة.")]
    telegram("\n".join(lines + ["", PAGE]))


def main():
    fresh = {"start": str(now().date()), "runs": [], "trades": []}
    if REPLAY:
        day = day_of(REPLAY)
        alert(fresh, day)
        for trade in fresh["trades"]:
            print(json.dumps(trade, ensure_ascii=False))
        score(fresh, min(day + dt.timedelta(days=80), now().date()))
        for trade in fresh["trades"]:
            print(json.dumps(trade, ensure_ascii=False))
        return
    store = json.loads(DATA.read_text(encoding="utf-8")) if DATA.exists() else fresh
    {"alert": alert, "score": score}[MODE](store, now().date())
    store["updated"] = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%MZ")
    DATA.parent.mkdir(parents=True, exist_ok=True)
    DATA.write_text(json.dumps(store, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
