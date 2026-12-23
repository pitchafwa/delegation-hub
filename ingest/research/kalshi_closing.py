"""Kalshi player props: closing prices and the fantasy points they imply (2026-12-23, Tommy). Private (data/ only); prints counts, never prices.

  data/kalshi_props/closing.csv   the last pre-tip quote of every market:  date, game, team, player, stat, k, bid, ask, vol, oi, t, tip, src
  data/kalshi_props/proj.csv      one row per player-game:  date, player, kalshi (league points if he plays), min, n (stats priced), src
Points: each stat's prices (he needs k or more, several k) -> one mean (kalshi_mean), then props_projection.fantasy_from_rates fills free throws, turnovers and any
unpriced stat from DELCO's per-minute rates, exactly like the Vegas number. RAW, no trim.

  python research/kalshi_closing.py <raw folder>          yesterday and any missed day, from pull_kalshi_props.py's snapshots. refresh-model.yml runs it BEFORE the
                                                          model refresh, so the DELCO rates do not include the games being priced (src live; late = an older missed day)
  python research/kalshi_closing.py --backfill 21         past days from Kalshi's price history (src backfill: today's DELCO rates, a slight look-ahead for the filled stats)
(from ingest/)
"""
import gzip
import json
import sys
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.stdout.reconfigure(encoding="utf-8")
import props_projection as PP
import pull_kalshi_props as K

R = Path(__file__).resolve().parent
OUT = R / "data" / "kalshi_props"
COLS = ["date", "game", "team", "player", "stat", "k", "bid", "ask", "vol", "oi", "t", "tip", "src"]
MAX_GAP = 0.15
HI = {"PTS": 60, "REB": 25, "AST": 20, "FG3M": 10, "STL": 6, "BLK": 7}


def kalshi_mean(stat, q):
    """the mean that best fits every usable price of one stat. q: [(k, bid, ask)]"""
    u = [(k, (b + a) / 2, max(a - b, .01)) for k, b, a in q if b > 0 and a < 1 and 0 < a - b <= MAX_GAP]
    if not u or not any(.08 <= m <= .92 for _, m, _ in u):
        return None                                             # only near-certain prices: they say too little about the mean
    f = lambda mu: sum((PP._sf_ge(stat, mu, k) - m) ** 2 / (g + .02) for k, m, g in u)
    return float(minimize_scalar(f, bounds=(.02, HI[stat]), method="bounded").x)


def project(closing, rates):
    out = []
    for (d, pl), x in closing[closing.stat != "PRA"].groupby(["date", "player"]):
        means = {}
        for st, y in x.groupby("stat"):
            mu = kalshi_mean(st, list(zip(y.k, y.bid, y.ask)))
            if mu is not None:
                means[st] = mu
        r = PP.fantasy_from_rates(means, rates.get(PP.norm(pl))) if "PTS" in means else None
        if r:
            out.append({"date": d, "player": pl, "kalshi": round(r[0], 2), "min": r[2]["min"], "n": len(means), "src": x.src.iloc[0]})
    return pd.DataFrame(out, columns=["date", "player", "kalshi", "min", "n", "src"])


def load_rates():
    r = pd.read_csv(R / "data" / "delco_rates.csv").sort_values("GAME_DATE")
    return {PP.norm(x.PLAYER_NAME): {k: float(getattr(x, k)) for k in ("MIN", "PTS", "REB", "AST", "STL", "BLK", "FG3M", "FTM", "FTA", "TOV")} for x in r.itertuples()}


def from_snapshots(folder, day, src):
    """last snapshot before tip for each player's stat, with every k it held"""
    L = []
    for f in sorted((folder / day).glob("*.csv.gz")):
        with gzip.open(f, "rt", encoding="utf-8") as h:
            L.append(pd.read_csv(h).assign(t=f.name[:14]))
    if not L:
        return pd.DataFrame(columns=COLS)
    x = pd.concat(L)
    x = x[pd.to_datetime(x.t, format="%Y%m%dT%H%MZ", utc=True) < pd.to_datetime(x.tip, utc=True)]
    x = x[x.t == x.groupby(["game", "player", "stat"]).t.transform("max")]
    return x.assign(date=day, src=src)[COLS]


def from_history(day, tips):
    """closing quotes of a finished day from Kalshi's one-minute history. tips: {'AAABBB' teams: tip}"""
    dl = time.time() + 600
    M = []
    d0 = datetime.fromisoformat(day + "T17:00:00+00:00")
    for series, stat in K.SERIES.items():
        cur = ""
        while True:
            j = K.get({"status": "settled", "limit": 1000, "series_ticker": series, "min_close_ts": int(d0.timestamp()), "max_close_ts": int((d0 + timedelta(hours=60)).timestamp()), "cursor": cur}, dl)
            M += [(m, stat) for m in j["markets"] if m["event_ticker"].split("-")[1][:7] == d0.strftime("%y%b%d").upper()]
            cur = j.get("cursor") or ""
            time.sleep(.6)
            if not cur:
                break
    by = {}
    for m, stat in M:
        g = m["event_ticker"].split("-")[1]
        tip = tips.get(g[7:])
        if tip and m.get("floor_strike") is not None:
            by.setdefault(tip, []).append((m, stat, g))
    rows, url = [], K.URL
    for tip, L in by.items():
        e = int(tip.timestamp())
        for i in range(0, len(L), 100):
            part = L[i:i + 100]
            K.URL = url + "/candlesticks"
            try:
                j = K.get({"market_tickers": ",".join(m["ticker"] for m, _, _ in part), "start_ts": e - 600, "end_ts": e, "period_interval": 1, "include_latest_before_start": "true"}, dl)
            finally:
                K.URL = url
            C = {c["market_ticker"]: c["candlesticks"] for c in j["markets"]}
            for m, stat, g in part:
                c = [q for q in C.get(m["ticker"], []) if q["end_period_ts"] <= e and (q.get("yes_bid") or {}).get("close_dollars") and (q.get("yes_ask") or {}).get("close_dollars")]
                if not c:
                    continue
                c = max(c, key=lambda q: q["end_period_ts"])
                b, a = float(c["yes_bid"]["close_dollars"]), float(c["yes_ask"]["close_dollars"])
                if b <= 0 and a >= 1:
                    continue
                rows.append({"date": day, "game": g, "team": m["ticker"].split("-")[2][:3], "player": m["yes_sub_title"].rsplit(":", 1)[0].strip(), "stat": stat, "k": int(float(m["floor_strike"]) + .5),
                             "bid": b, "ask": a, "vol": np.nan, "oi": round(float(c.get("open_interest_fp") or 0)), "t": datetime.fromtimestamp(c["end_period_ts"], timezone.utc).strftime("%Y%m%dT%H%MZ"),
                             "tip": tip.strftime("%Y-%m-%dT%H:%MZ"), "src": "backfill"})
            time.sleep(.6)
    return pd.DataFrame(rows, columns=COLS)


def tips_of(day):
    g = json.load(open(R.parent.parent / "dashboard" / "nba_schedule.json", encoding="utf-8"))["games"].get(day, [])
    out = {}
    for a, b, t in g:
        h = int(t[:2])
        d = date.fromisoformat(day) + timedelta(days=1 if h < 12 else 0)          # the schedule's times are UTC: after midnight there is still that evening here
        tip = datetime.fromisoformat(f"{d}T{t[:5]}:00+00:00")
        out[a + b] = out[b + a] = tip
    return out


def save(new):
    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / "closing.csv"
    if f.exists():
        old = pd.read_csv(f)
        new = pd.concat([old[~old.date.isin(new.date.unique())], new])
    new.sort_values(["date", "game", "player", "stat", "k"]).to_csv(f, index=False)


def main():
    today = datetime.now(K.ET).date()
    f = OUT / "closing.csv"
    have = set(pd.read_csv(f, usecols=["date"]).date) if f.exists() else set()
    done = []
    if sys.argv[1] == "--backfill":
        for i in range(1, int(sys.argv[2]) + 1):
            day = (today - timedelta(days=i)).isoformat()
            tips = tips_of(day)
            if day in have or not tips:
                continue
            x = from_history(day, tips)
            print(f"{day}: {len(tips) // 2} games, {len(x)} closing prices, {x.player.nunique()} players", flush=True)
            if len(x):
                save(x)
                done.append(x)
    else:
        raw = Path(sys.argv[1])
        for day in sorted(p.name for p in raw.iterdir() if p.is_dir()) if raw.exists() else []:
            if day in have or day >= today.isoformat():
                continue
            x = from_snapshots(raw, day, "live" if day == (today - timedelta(days=1)).isoformat() else "late")
            if len(x):
                save(x)
                done.append(x)
    if not done:
        print("kalshi closing: nothing new")
        return
    p = project(pd.concat(done), load_rates())
    g = OUT / "proj.csv"
    if g.exists():
        old = pd.read_csv(g)
        p = pd.concat([old[~old.date.isin(p.date.unique())], p])
    p.sort_values(["date", "player"]).to_csv(g, index=False)
    print(f"kalshi closing: {sum(len(x) for x in done)} prices over {len(done)} days; projections now {len(p)} player-games")


if __name__ == "__main__":
    main()
