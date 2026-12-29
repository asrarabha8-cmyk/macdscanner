"""Weekly EMA 8 crossing above EMA 48, followed on real call contracts. Paper only: this script never sends orders.

Rule (fixed 2026-12-30, tested in phscanner branch classics-bt, research/classics/paths.md, "ema"): after the last session of each week, every stock of
the public list in ema_cross_scanner.py whose EMA 8 has just closed above EMA 48 -> at-the-money call nearest 120 days, bought at the close of the
next session, held to 20 days before expiry, 3% paid away on each side. Highest and lowest value and their days are kept.
The alerts themselves still come from ema_cross_scanner.py; this script only writes at the end of trades. REPLAY_DATE plays an old Friday.
"""
import datetime as dt
import json
import re
import sys
import time
from pathlib import Path

import yfinance as yf

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "night_dip"), str(ROOT / "condor"), str(ROOT / "panic")]
from night_dip import REPLAY, next_session, now, telegram  # noqa: E402
from panic_bot import day_of, follow, pick  # noqa: E402

TARGET = 50
DATA = Path("docs/cross/data/trades.json")
PAGE = "https://asrarabha8-cmyk.github.io/macdscanner/desk/"
LIST = re.search(r'UNIVERSE = """(.*?)"""', (ROOT / "ema_cross_scanner.py").read_text(encoding="utf-8"), re.S).group(1).split()


def crosses(day):
    for attempt in range(4):
        table = yf.download(LIST, start=str(day - dt.timedelta(days=1830)), end=str(day + dt.timedelta(days=1)), auto_adjust=False, progress=False)["Close"]
        fresh = [s for s in table.columns if table[s].last_valid_index() is not None and table[s].last_valid_index().date() == day]
        if len(fresh) >= 0.85 * len(LIST):
            break
        print("only", len(fresh), "fresh prices")
        time.sleep(30)
    else:
        raise SystemExit("not enough prices; the next run tries again")
    found = []
    for symbol in fresh:
        week = table[symbol].dropna().resample("W-FRI").last().dropna()
        if len(week) < 60:
            continue
        gap = week.ewm(span=8, adjust=False).mean() - week.ewm(span=48, adjust=False).mean()
        if gap.iloc[-1] > 0 >= gap.iloc[-2]:
            found.append(symbol)
    return sorted(found)


def signal(store, day):
    names, session = crosses(day), next_session(day)
    print(day, "crosses:", names)
    for symbol in names:
        if any(t["symbol"] == symbol and t["pct"] is None and not t.get("void") for t in store["trades"]):
            continue
        try:
            choice = pick(symbol, day, 120, 85, 160, 15)
        except RuntimeError as error:
            print(symbol, error)
            choice = None
        if choice:
            store["trades"].append({"date": str(day), "buy_day": str(session), **choice, "entry": None, "pct": None})
        else:
            print("no contract:", symbol)
    store["last"] = {"date": str(day), "crosses": names}


def follow_all(store, day):
    done = []
    for trade in store["trades"]:
        if trade["pct"] is None and not trade.get("void"):
            try:
                if follow(trade, day, before=20, halves=False) == "done":
                    done.append(trade)
            except RuntimeError as error:
                print(trade["symbol"], error)
    if done:
        results = [t["pct"] for t in store["trades"] if t["pct"] is not None]
        lines = ["🔀 انتهت صفقات التقاطع 8/48 (ورقي)", ""]
        lines += [f"{'✅' if t['pct'] > 0 else '❌'} {t['symbol']}: {t['pct']:+.0f}% | أعلى {t['top']:+.0f}% | أدنى {t['low']:+.0f}%" for t in done[:15]]
        lines += ["", f"المجموع: {len(results)} من {TARGET} | ربح {sum(x > 0 for x in results)} | المتوسط {sum(results) / len(results):+.0f}%", PAGE]
        telegram("\n".join(lines))


def main():
    fresh = {"start": str(now().date()), "runs": [], "trades": []}
    if REPLAY:
        day = day_of(REPLAY)
        signal(fresh, day)
        follow_all(fresh, min(day + dt.timedelta(days=165), now().date() - dt.timedelta(days=1)))
        print(json.dumps(fresh, ensure_ascii=False))
        return
    store, day = json.loads(DATA.read_text(encoding="utf-8")) if DATA.exists() else fresh, now().date()
    if day.weekday() > 4 or now().time() < dt.time(16, 20):
        print("the session is not over")
        return
    follow_all(store, day)
    week = day.isocalendar()[:2]
    if next_session(day).isocalendar()[:2] != week and not any(day_of(run).isocalendar()[:2] == week for run in store["runs"]):
        signal(store, day)
        store["runs"] = (store["runs"] + [str(day)])[-60:]
    store["updated"] = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%MZ")
    DATA.parent.mkdir(parents=True, exist_ok=True)
    DATA.write_text(json.dumps(store, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
