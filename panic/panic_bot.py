"""One-year calls when many large companies are oversold together. Paper only: this script never sends orders.

Rule (fixed 2026-12-30, tested in phscanner branch classics-bt, research/classics/leaps3-6.md): after the last session of each week, count how many
of 80 large companies have weekly RSI(14) below a level.
  white  5+ below 30: get ready, no purchase            yellow 8+ below 33: small early entry
  red    8+ below 30: main entry, first third           red2 / red3  11+ / 16+ below 30: second and third part
Each level speaks once, then waits until it has been quiet for 13 weeks. Paper purchases: at-the-money calls about 365 days out on SPY, QQQ,
QQQM, SMH and on the companies below the level, at the close of the next session, 3% paid away on each side.
Exit: half at the first close at or above +100%, the rest 30 days before expiry. Highest and lowest value and their days are recorded.
REPLAY_DATE=YYYY-MM-DD (a Friday) plays an old week and stores nothing.
"""
import datetime as dt
import json
import sys
import time
from pathlib import Path

import pandas as pd
import yfinance as yf

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "night_dip"), str(ROOT / "condor")]
from condor_bot import api, closes  # noqa: E402
from night_dip import REPLAY, next_session, now, telegram  # noqa: E402

COMPANIES = """AA AAPL ABT AEP AIG ALL AMGN AXP BA BAC BAX BKR BMY C CAT CI CL CMCSA COF COP COST CPB CSCO CVS CVX D DIS ETR EXC F FDX GD GE GOOG
GS HAL HD HIG HON HPQ IBM INTC IP JNJ JPM MDLZ KO LMT BBWI MCD MDT MMM MO MRK MS MSFT NSC ORCL OXY PEP PFE PG QCOM RF SLB SO T TGT TXN UNH UPS
USB RTX VZ WFC WMB WMT WY XOM XRX""".split()
FUNDS = ["SPY", "QQQ", "QQQM", "SMH"]
LEVELS = [("white", 30, 5), ("yellow", 33, 8), ("red", 30, 8), ("red2", 30, 11), ("red3", 30, 16)]
TITLES = {"white": "⚪ استعد: الخوف بدأ", "yellow": "🟡 إشارة مبكرة", "red": "🔴 ذعر: الدفعة الأولى", "red2": "🔴🔴 الذعر زاد: الدفعة الثانية",
          "red3": "🔴🔴🔴 ذعر قوي: الدفعة الثالثة"}
SIDE = 0.03
DATA = Path("docs/panic/data/trades.json")
PAGE = "https://asrarabha8-cmyk.github.io/macdscanner/panic/"
day_of = dt.date.fromisoformat


def weekly_rsi(day):
    """{symbol: weekly RSI(14, Wilder) on the close of `day`}"""
    for attempt in range(4):
        table = yf.download(COMPANIES, start="2012-01-01", end=str(day + dt.timedelta(days=1)), auto_adjust=False, progress=False)["Close"]
        fresh = [s for s in table.columns if table[s].last_valid_index() is not None and table[s].last_valid_index().date() == day]
        if len(fresh) >= 72:
            break
        print("only", len(fresh), "fresh prices")
        time.sleep(30)
    else:
        return None
    values = {}
    for symbol in fresh:
        week = table[symbol].dropna().resample("W-FRI").last().dropna()
        if len(week) < 60:
            continue
        delta = week.diff()
        gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean().iloc[-1]
        loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean().iloc[-1]
        values[symbol] = round(float(100 * gain / (gain + loss)), 1)
    return values


def pick(symbol, day, days=365, low=300, high=450, step=20):
    """At-the-money call about `days` out that traded in the last days."""
    price = closes(symbol, day - dt.timedelta(days=6), day)
    if not price:
        return None
    price = price[max(price)]
    query = dict(underlying_ticker=symbol, contract_type="call", limit=1000)
    if REPLAY:
        query["as_of"] = str(day)
    rows = api("/v3/reference/options/contracts", **query, **{"expiration_date.gte": str(day + dt.timedelta(days=low)),
               "expiration_date.lte": str(day + dt.timedelta(days=high)), "strike_price.gte": price * 0.93, "strike_price.lte": price * 1.07})
    rows = [row for row in rows if row.get("shares_per_contract", 100) == 100]
    rows.sort(key=lambda row: (abs((day_of(row["expiration_date"]) - day).days - days) // step, abs(row["strike_price"] - price)))
    for row in rows[:12]:
        paid = closes(row["ticker"], day - dt.timedelta(days=6), day)
        if paid:
            return {"symbol": symbol, "ticker": row["ticker"], "strike": row["strike_price"], "expiry": row["expiration_date"],
                    "price": round(price, 2), "estimate": round(paid[max(paid)], 2)}
    return None


def signal(store, day, values):
    counts = {30: sorted((s for s in values if values[s] < 30), key=values.get), 33: sorted((s for s in values if values[s] < 33), key=values.get)}
    fired = []
    for name, level, need in LEVELS:
        if len(counts[level]) >= need:
            last = store["quiet"].get(name)
            if last is None or (day - day_of(last)).days > 91:
                fired.append((name, level))
            store["quiet"][name] = str(day)
    store["last"] = {"date": str(day), "below30": counts[30], "below33": counts[33], "stocks": len(values)}
    store["history"] = (store["history"] + [[str(day), len(counts[30]), len(counts[33])]])[-160:]
    if not fired:
        text = f"😌 مقياس الذعر: {len(counts[30])} من {len(values)} شركة تحت 30، و{len(counts[33])} تحت 33. "
        return telegram(text + ("ما فيه إشارة." if not counts[30] else "ما وصلنا إشارة جديدة."))
    name, level = fired[-1]
    parts = [n for n, _ in fired if n.startswith("red")]
    title = TITLES[name]
    if len(parts) > 1:                            # the count jumped over a step: these parts are due together
        title = title.split(":")[0] + ": الدفعات " + " و".join({"red": "الأولى", "red2": "الثانية", "red3": "الثالثة"}[n] for n in parts) + " مع بعض"
    lines = [title, "", f"{len(counts[level])} من {len(values)} شركة كبيرة تحت RSI {level} الأسبوعي."]
    if name == "white":
        telegram("\n".join(lines + ["لا تشتري الحين. جهّز الكاش وانتظر 8 شركات.", "", PAGE]))
        return None
    session, found = next_session(day), []
    for symbol in FUNDS + counts[level]:
        if any(t["symbol"] == symbol and t["level"] == name and t["date"] == str(day) for t in store["trades"]):
            continue
        try:
            choice = pick(symbol, day)
        except RuntimeError as error:
            print(symbol, error)
            choice = None
        if choice:
            found.append({"date": str(day), "level": name, "buy_day": str(session), "fund": symbol in FUNDS, **choice, "entry": None, "pct": None})
        else:
            print("no contract:", symbol)
    row = lambda t: f"• {t['symbol']} كول {t['strike']:g} ينتهي {t['expiry']} | تقريبًا {t['estimate'] * 100:,.0f}$"
    funds, others = [t for t in found if t["fund"]], sorted((t for t in found if not t["fund"]), key=lambda t: t["estimate"])
    lines += ["", "الصناديق:"] + [row(t) for t in funds]
    if others:
        lines += ["", "شركات نازلة (الأرخص عقدًا):"] + [row(t) for t in others[:6]] + ([f"و{len(others) - 6} غيرها في الصفحة."] if len(others) > 6 else [])
    lines += ["", f"الشراء على الورق: بسعر إغلاق يوم {session}.", "بيع النص عند +100%، والباقي قبل النهاية بشهر.",
              "ممكن العقد ينزل للنص قبل ما يرتفع، وممكن يروح كله." + (" هذي إشارة أضعف: مبلغ صغير بس." if name == "yellow" else ""), "", PAGE]
    telegram("\n".join(lines))
    store["trades"] += found


def follow(trade, day, before=30, halves=True):
    """Update one trade from daily closes. Returns 'double', 'done' or None."""
    expiry, start = day_of(trade["expiry"]), day_of(trade["buy_day"])
    if day < start:
        return None
    stop = expiry - dt.timedelta(days=before)
    paid = closes(trade["ticker"], start, min(day, stop))
    if trade["entry"] is None:
        early = [d for d in sorted(paid) if (d - start).days <= 7]
        if not early:
            if (day - start).days > 9:
                trade["void"] = True
            return None
        trade["entry"], trade["entry_day"] = round(paid[early[0]], 2), str(early[0])
    entry, first = trade["entry"], day_of(trade["entry_day"])
    value = pd.Series({d: paid[d] * (1 - SIDE) / (entry * (1 + SIDE)) - 1 for d in sorted(paid) if d > first}, dtype=float)
    if not len(value):
        return None
    percent = lambda x: round(100 * float(x), 1)
    trade.update(now=percent(value.iloc[-1]), top=percent(value.max()), top_day=str(value.idxmax()), low=percent(value.min()), low_day=str(value.idxmin()))
    event = None
    for goal in (50, 100, 200):
        reached = value[value >= goal / 100]
        if len(reached) and f"day{goal}" not in trade:
            trade[f"day{goal}"] = (reached.index[0] - first).days
            if goal == 100:
                trade["half"], event = percent(reached.iloc[0]), "double"
    if day >= stop:
        trade["pct"] = round((trade["half"] + trade["now"]) / 2, 1) if halves and "half" in trade else trade["now"]
        trade["end"], event = trade["now"], "done"
    return event


def follow_all(store, day):
    double, done = [], []
    for trade in store["trades"]:
        if trade["pct"] is None and not trade.get("void"):
            try:
                event = follow(trade, day)
            except RuntimeError as error:
                print(trade["symbol"], error)
                continue
            (double if event == "double" else done if event == "done" else []).append(trade)
    if double:
        telegram("\n".join(["🎯 وصل +100%: وقت بيع النص (ورقي)", ""] + [f"• {t['symbol']} كول {t['strike']:g}: {t['half']:+.0f}% بعد {t['day100']} يوم" for t in double] + ["", PAGE]))
    if done:
        average = lambda rows: sum(t["pct"] for t in rows) / len(rows)
        lines = ["🏁 انتهت صفقات الذعر (ورقي)", ""]
        for t in [t for t in done if t["fund"]]:
            lines += [f"{'✅' if t['pct'] > 0 else '❌'} {t['symbol']}: {t['pct']:+.0f}% | أعلى {t['top']:+.0f}% ({t['top_day']}) | أدنى {t['low']:+.0f}% ({t['low_day']})"]
        others = [t for t in done if not t["fund"]]
        if others:
            lines += [f"الشركات: ربحت {sum(t['pct'] > 0 for t in others)} من {len(others)}، والمتوسط {average(others):+.0f}%"]
        telegram("\n".join(lines + ["", PAGE]))


def main():
    fresh = {"start": str(now().date()), "runs": [], "quiet": {}, "history": [], "trades": []}
    if REPLAY:
        day = day_of(REPLAY)
        signal(fresh, day, weekly_rsi(day))
        follow_all(fresh, min(day + dt.timedelta(days=430), now().date() - dt.timedelta(days=1)))
        print(json.dumps(fresh, ensure_ascii=False))
        return
    store, day = json.loads(DATA.read_text(encoding="utf-8")) if DATA.exists() else fresh, now().date()
    if day.weekday() > 4 or now().time() < dt.time(16, 20):
        print("the session is not over")
        return
    follow_all(store, day)
    week = day.isocalendar()[:2]
    if next_session(day).isocalendar()[:2] != week and not any(day_of(run).isocalendar()[:2] == week for run in store["runs"]):
        values = weekly_rsi(day)
        if values is None:
            raise SystemExit("not enough prices; the next run tries again")
        signal(store, day, values)
        store["runs"] = (store["runs"] + [str(day)])[-60:]
    store["updated"] = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%MZ")
    DATA.parent.mkdir(parents=True, exist_ok=True)
    DATA.write_text(json.dumps(store, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
