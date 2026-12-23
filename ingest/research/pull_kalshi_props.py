"""Kalshi NBA player props, logged through the day (2026-12-23, Tommy). Logged and graded only: no plan, projection or page uses them (grade_kalshi.py).

PRIVATE like the trade odds (DECISIONS.md): never in the repo, `dashboard/` files or a workflow log. Called every 10 minutes by the DFF monitor workflow; it decides
itself whether a snapshot is due, so most calls do nothing:
  every hour from 9am ET until the day's last tip    every game not yet tipped
  every 10 minutes in a game's last 45               that game only (the last one before tip-off is the closing price)
Kalshi keeps trading during games: a game is dropped once its scheduled tip has passed. Tip = close_time - 48h (the market closes 48 hours after the scheduled start;
checked against nba_schedule.json 12-23). A player who never takes the court settles at a fair price, so a price is conditional on him playing, like a sportsbook prop.
Writes <out>/<ET game date>/<UTC stamp>.csv.gz and keeps its state in data/dfs/kalshi_state.json (carried by that workflow).
  python research/pull_kalshi_props.py <out folder> [--force]        (from ingest/)
"""
import csv
import gzip
import json
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import requests

sys.stdout.reconfigure(encoding="utf-8")
ET = ZoneInfo("America/New_York")
URL = "https://api.elections.kalshi.com/trade-api/v2/markets"
SERIES = {"KXNBAPTS": "PTS", "KXNBAREB": "REB", "KXNBAAST": "AST", "KXNBA3PT": "FG3M", "KXNBASTL": "STL", "KXNBABLK": "BLK", "KXNBAPRA": "PRA"}
STATE = Path(__file__).resolve().parent / "data" / "dfs" / "kalshi_state.json"
FIELDS = ["tip", "game", "team", "player", "stat", "k", "bid", "ask", "bid_n", "ask_n", "vol", "oi"]        # k: he needs k or more
HOURLY, NEAR = timedelta(minutes=55), timedelta(minutes=45)
MAX_SECONDS = 120


def get(params, deadline):
    for wait in (2, 5, 12, 25, None):
        r = requests.get(URL, params=params, headers={"User-Agent": "delegation-hub (personal tool)"}, timeout=20)
        if r.status_code != 429 and r.status_code < 500:
            r.raise_for_status()
            return r.json()
        if wait is None or time.time() + wait > deadline:
            r.raise_for_status()
        time.sleep(wait)


def fetch(series, deadline):
    out, cursor = [], ""
    while True:
        j = get({"status": "open", "limit": 1000, "series_ticker": series, "cursor": cursor}, deadline)
        out += j["markets"]
        cursor = j.get("cursor") or ""
        time.sleep(0.6)
        if not cursor:
            return out


def when(s):
    return datetime.fromisoformat(s.replace("Z", "+00:00"))


def tip_of(m):
    return when(m["close_time"]) - timedelta(hours=48)


def row(m, stat):
    """one market as a log row, or None when nobody quotes it"""
    bid, ask = float(m["yes_bid_dollars"]), float(m["yes_ask_dollars"])
    if bid <= 0 and ask >= 1:
        return None
    game, who = m["ticker"].split("-")[1:3]
    return {"tip": tip_of(m).strftime("%Y-%m-%dT%H:%MZ"), "game": game, "team": who[:3], "player": m["yes_sub_title"].rsplit(":", 1)[0].strip(), "stat": stat,
            "k": int(float(m["floor_strike"]) + 0.5), "bid": bid, "ask": ask, "bid_n": round(float(m.get("yes_bid_size_fp") or 0)), "ask_n": round(float(m.get("yes_ask_size_fp") or 0)),
            "vol": round(float(m.get("volume_fp") or 0)), "oi": round(float(m.get("open_interest_fp") or 0))}


def due(state, now):
    """'all', 'near' or None"""
    last = when(state["last_all"]) if state.get("last_all") else None
    tips = [when(t) for t in state.get("tips", [])]
    et = now.astimezone(ET)
    if et.hour >= 9 or et.hour < 2:
        fresh_day = last is None or last.astimezone(ET).date() != et.date()
        if (fresh_day and et.hour >= 9) or (not fresh_day and now - last >= HOURLY and any(t > now for t in tips)):
            return "all"
        # no games known for today yet: keep looking once an hour until mid-afternoon
        if not fresh_day and not any(t > now for t in tips) and et.hour < 16 and et.hour >= 9 and now - last >= HOURLY:
            return "all"
    return "near" if any(timedelta(0) < t - now <= NEAR for t in tips) else None


def main():
    out, force = Path(sys.argv[1]), "--force" in sys.argv
    now = datetime.now(timezone.utc)
    state = json.loads(STATE.read_text(encoding="utf-8")) if STATE.exists() else {}
    mode = "all" if force else due(state, now)
    if not mode:
        print("kalshi props: not due")
        return
    deadline = time.time() + MAX_SECONDS
    rows, tips, failed, bad = [], set(), [], 0
    for series, stat in SERIES.items():
        try:
            markets = fetch(series, deadline)
        except Exception as ex:
            failed.append(f"{stat} ({type(ex).__name__})")
            continue
        for m in markets:
            try:
                tip = tip_of(m)
                if tip <= now:
                    continue
                tips.add(m["close_time"])
                if mode == "near" and tip - now > NEAR:
                    continue
                r = row(m, stat)
            except (KeyError, TypeError, ValueError, IndexError):
                bad += 1
                continue
            if r:
                rows.append(r)
    by = {}
    for r in rows:
        by.setdefault(when(r["tip"]).astimezone(ET).date().isoformat(), []).append(r)
    for day, rs in by.items():
        f = out / day / f"{now:%Y%m%dT%H%MZ}.csv.gz"
        f.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(f, "wt", encoding="utf-8", newline="") as h:
            w = csv.DictWriter(h, FIELDS)
            w.writeheader()
            w.writerows(rs)
    if len(failed) < len(SERIES):                                # a full failure leaves the state alone, so the next call tries again
        if mode == "all":
            state["last_all"] = now.isoformat(timespec="seconds")
            state["tips"] = sorted({(when(t) - timedelta(hours=48)).isoformat() for t in tips})
        STATE.parent.mkdir(parents=True, exist_ok=True)
        STATE.write_text(json.dumps(state), encoding="utf-8")
    # counts only: workflow logs are public
    print(f"kalshi props ({mode}): {len(rows)} prices, {len({r['game'] for r in rows})} games" + (f"; failed: {', '.join(failed)}" if failed else "") + (f"; unreadable: {bad}" if bad else ""))
    if len(failed) == len(SERIES) or (bad and not rows):
        sys.exit(1)


if __name__ == "__main__":
    main()
