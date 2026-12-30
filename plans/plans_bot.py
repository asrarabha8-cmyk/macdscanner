"""Follows hand-made paper plans built from option spreads, on real closing prices. This script never sends orders.
Plans live in docs/plans/data/plans.json. Fees: $2 a contract to buy and $2 to sell. Value = what the open parts would bring at the close, after fees."""
import datetime as dt
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "night_dip"), str(ROOT / "condor")]
from condor_bot import closes  # noqa: E402
from night_dip import now, telegram  # noqa: E402

DATA = Path("docs/plans/data/plans.json")
PAGE = "https://asrarabha8-cmyk.github.io/macdscanner/desk/"
FEE = 2
day_of = dt.date.fromisoformat


def ticker(symbol, part, strike):
    return f"O:{symbol}{day_of(part['expiry']):%y%m%d}{part['kind']}{int(strike * 1000):08d}"


def update(plan, today):
    start = day_of(plan["date"])
    stock = pd.Series(closes(plan["symbol"], start, today), dtype=float).sort_index()
    total = pd.Series(0.0, index=stock.index)
    for part in plan["parts"]:
        width, expiry = abs(part["buy"] - part["sell"]), day_of(part["expiry"])
        legs = [pd.Series(closes(ticker(plan["symbol"], part, strike), start, min(today, expiry)), dtype=float).reindex(stock.index).ffill() for strike in (part["buy"], part["sell"])]
        value = (legs[0] - legs[1]).clip(0, width).fillna(part["cost"])
        ended = [day for day in stock.index if day >= expiry]
        if ended:                                        # settled on the stock's close of the last day
            final, sign = stock[ended[0]], 1 if part["kind"] == "C" else -1
            worth = lambda strike: max(sign * (final - strike), 0)
            value[ended] = worth(part["buy"]) - worth(part["sell"])
        fees = pd.Series([0 if day >= expiry else 2 * FEE for day in stock.index], index=stock.index)
        money = (value * 100 - fees).clip(lower=0)
        part["now"], total = round(float(money.iloc[-1])), total + money
    after = total[total.index > start]
    paid = plan["paid"]
    plan.update(stock=round(float(stock.iloc[-1]), 2), asof=str(stock.index[-1]), now=round(float(total.iloc[-1])))
    if len(after):
        plan.update(top=round(float(after.max())), top_day=str(after.idxmax()), low=round(float(after.min())), low_day=str(after.idxmin()))
    notes = []
    for key, reached, text in (("p80", stock.iloc[-1] <= 80, "وصل 80$: وقت بيع سبريد البوت وشراء كول من القاع."), ("p200", stock.iloc[-1] >= 200, "تعدى 200$: سبريد الكول دخل منطقة الربح."),
                               ("p250", stock.iloc[-1] >= 250, "وصل 250$: سقف سبريد الكول، فكر في البيع."), ("x2", total.iloc[-1] >= 2 * paid, "قيمة الخطة صارت الضعف."), ("x3", total.iloc[-1] >= 3 * paid, "قيمة الخطة صارت 3 أضعاف.")):
        if reached and key not in plan["told"]:
            plan["told"][key] = str(stock.index[-1])
            notes.append(text)
    if notes:
        telegram("\n".join([f"🧩 {plan['name']} (ورقي)", "", f"السهم {plan['stock']}$ | الخطة {plan['now']:,}$ (دفعنا {paid:,}$)"] + notes + ["", PAGE]))


def main():
    store = json.loads(DATA.read_text(encoding="utf-8"))
    for plan in store["plans"]:
        if day_of(max(part["expiry"] for part in plan["parts"])) + dt.timedelta(days=7) >= now().date():
            update(plan, now().date())
            print(json.dumps(plan, ensure_ascii=False))
    store["updated"] = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%MZ")
    DATA.write_text(json.dumps(store, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
