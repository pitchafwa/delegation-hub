"""NBA trade odds from Kalshi ("will this player be traded before the deadline"), once a day (2026-12-23, Tommy).

Kalshi confirmed to Tommy by email that using the API for a personal tool like this one is fine (DECISIONS.md).
PRIVATE: the numbers never go in the repo, the public page files or a workflow log. They are written under data/trade_odds/ (git-ignored, carried in the
cloud's own storage); refresh-model.yml copies latest.json to R2 private/trade_odds.json, and the hub's Worker serves it at /api/trade-odds behind the login.

  data/trade_odds/log.csv      one row per player per day: every market, for later grading
  data/trade_odds/latest.json  {generated, players: [{n, by, lo, hi, wk: [lo, hi] a week ago or null}]}
lo-hi is the best bid to the best ask. Shown only for a market somebody has traded in, with both sides quoted no more than MAX_GAP apart.
Non-critical step in refresh_all.py.   python research/pull_trade_odds.py   (from ingest/)
"""
import csv
import json
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import requests

sys.stdout.reconfigure(encoding="utf-8")
OUT = Path(__file__).resolve().parent / "data" / "trade_odds"
URL = "https://api.elections.kalshi.com/trade-api/v2/markets"
SERIES = "KXNBATRADE"
ET = ZoneInfo("America/New_York")
MAX_GAP = 0.20
FIELDS = ["date", "ticker", "name", "by", "bid", "ask", "last", "volume", "open_interest"]


def pull():
    out, cursor = [], ""
    for _ in range(20):
        r = requests.get(URL, params={"status": "open", "limit": 1000, "series_ticker": SERIES, "cursor": cursor},
                         headers={"User-Agent": "delegation-hub (personal tool)"}, timeout=30)
        r.raise_for_status()
        j = r.json()
        out += j["markets"]
        cursor = j.get("cursor") or ""
        if not cursor:
            return out
    raise RuntimeError("too many pages")


def rows_from(markets, today):
    rows = []
    for m in markets:
        try:
            close = datetime.fromisoformat(m["close_time"].replace("Z", "+00:00")).astimezone(ET)
            rows.append({"date": today, "ticker": m["ticker"], "name": m["yes_sub_title"].strip(), "by": close.date().isoformat(),
                         "bid": float(m["yes_bid_dollars"]), "ask": float(m["yes_ask_dollars"]), "last": float(m["last_price_dollars"]),
                         "volume": float(m["volume_fp"]), "open_interest": float(m["open_interest_fp"])})
        except (KeyError, TypeError, ValueError, AttributeError):
            continue
    return rows


def usable(r):
    bid, ask = float(r["bid"]), float(r["ask"])
    return float(r["volume"]) > 0 and 0 < bid < ask < 1 and ask - bid <= MAX_GAP + 1e-9


def build(rows, log, today):
    """the page's file: the nearest deadline's market per player, with the reading from about a week ago"""
    d0 = date.fromisoformat(today)
    old = {}
    for r in log:                                   # date order: the latest reading 6-9 days back wins
        if 6 <= (d0 - date.fromisoformat(r["date"])).days <= 9 and usable(r):
            old[r["ticker"]] = [float(r["bid"]), float(r["ask"])]
    best = {}
    for r in sorted(rows, key=lambda r: r["by"]):
        if usable(r) and r["name"] not in best:
            best[r["name"]] = {"n": r["name"], "by": r["by"], "lo": r["bid"], "hi": r["ask"], "wk": old.get(r["ticker"])}
    return sorted(best.values(), key=lambda p: -(p["lo"] + p["hi"]))


def main():
    today = datetime.now(ET).date().isoformat()
    markets = pull()
    rows = rows_from(markets, today)
    if markets and not rows:
        raise RuntimeError("markets came back but none could be read: the feed's format changed")
    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / "log.csv"
    log = [r for r in csv.DictReader(open(f, encoding="utf-8", newline=""))] if f.exists() else []
    log = [r for r in log if r["date"] != today] + rows          # a rerun replaces the day
    tmp = f.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8", newline="") as h:
        w = csv.DictWriter(h, FIELDS)
        w.writeheader()
        w.writerows(log)
    tmp.replace(f)
    players = build(rows, log, today)
    (OUT / "latest.json").write_text(json.dumps({"generated": datetime.now(timezone.utc).isoformat(timespec="seconds"), "players": players},
                                                ensure_ascii=False), encoding="utf-8")
    print(f"{len(rows)} trade markets logged, {len(players)} shown")       # counts only: workflow logs are public


if __name__ == "__main__":
    main()
