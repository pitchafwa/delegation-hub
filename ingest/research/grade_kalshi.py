"""Kalshi grade (2026-12-23, Tommy: log and grade Kalshi's player props before any use).

1. FANTASY POINTS: kalshi_closing.py's closing number vs Vegas (trimmed, as the site uses it), DailyFantasyFuel's last pre-tip number and next-game DELCO, each on
   the SAME player-games (players who played), and whether averaging Kalshi in helps. Ranges resample whole days.
2. PRICES: when Kalshi says 30%, does it happen 30% of the time? By stat, middle of bid and ask, gap 0.10 or less.
Backfilled days (before 2026-12-23) used later DELCO rates for the stats nobody prices, a slight look-ahead in 1 only.
Run from ingest/:  .venv/Scripts/python research/grade_kalshi.py      (also run monthly by calibration_check.py; prints to the PC only)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.stdout.reconfigure(encoding="utf-8")
import form_common as F
from grade_dfs import tips_for
from props_projection import VEGAS_TRIM, norm

R = Path(__file__).resolve().parent
HUB = R.parent.parent / "dashboard"
KD = R / "data" / "kalshi_props"
WANT = 600
rng = np.random.default_rng(5)


def days_boot(d, f, n=1000):
    g = [x for _, x in d.groupby("date")]
    v = [f(pd.concat([g[i] for i in rng.integers(0, len(g), len(g))])) for _ in range(n)]
    return np.percentile(v, 2.5), np.percentile(v, 97.5)


def load():
    games = F.load_all(cache=False)
    games = games[games.date >= "2026-10-01"].copy()
    games["key"], games["day"] = games["name"].map(norm), games["date"].dt.strftime("%Y-%m-%d")
    act = games[games["min"] > 0].sort_values("date").drop_duplicates(["day", "key"]).set_index(["day", "key"])
    p = pd.read_csv(KD / "proj.csv")
    p["key"] = p.player.map(norm)
    p = p.merge(act[["fp"]].reset_index().rename(columns={"day": "date", "fp": "actual"}), on=["date", "key"], how="inner")
    log = pd.read_csv(HUB / "projection_log.csv", usecols=["date", "espn_id", "name", "st", "model"], low_memory=False).drop_duplicates(["date", "espn_id"])
    log["delco"] = pd.to_numeric(log.st, errors="coerce").fillna(pd.to_numeric(log.model, errors="coerce"))
    log = log.merge(pd.read_csv(HUB / "vegas_log.csv")[["date", "espn_id", "vegas"]], on=["date", "espn_id"], how="left")
    log["vegas"] *= VEGAS_TRIM
    log["key"] = log.name.map(norm)
    p = p.merge(log.drop_duplicates(["date", "key"])[["date", "key", "delco", "vegas"]], on=["date", "key"], how="left")
    dl = pd.read_csv(R / "data" / "dfs" / "log.csv")
    dl = dl[dl.game_date.isin(p.date.unique())].copy()
    dl["t"], dl["key"] = pd.to_datetime(dl.fetched_utc, utc=True), dl.name.map(norm)
    dl["tip"] = pd.to_datetime([tips_for(d).get(t) for d, t in dl[["game_date", "team"]].itertuples(index=False)], utc=True) if len(dl) else pd.NaT
    dl = dl[dl.t < dl.tip].sort_values("t").drop_duplicates(["game_date", "key"], keep="last")
    p = p.merge(dl[["game_date", "key", "league_proj"]].rename(columns={"game_date": "date", "league_proj": "dff"}), on=["date", "key"], how="left")
    return p, act


def points(p):
    print(f"KALSHI GRADE: {len(p)} player-games, {p.date.nunique()} days, {p.date.min()} .. {p.date.max()} (logged live: {(p.src == 'live').sum()})")
    e = p.kalshi - p.actual
    sc = (p.kalshi * p.actual).sum() / (p.kalshi ** 2).sum()
    print(f"  all: miss {e.abs().mean():.2f}, lean {e.mean():+.2f}; best scale x{sc:.3f}")
    for lo, hi in ((0, 25), (25, 35), (35, 45), (45, 99)):
        x = p[(p.kalshi >= lo) & (p.kalshi < hi)]
        if len(x) >= 20:
            print(f"    projected {lo}-{hi}: n={len(x):4} lean {(x.kalshi - x.actual).mean():+.2f}")
    # scale picked on the other days, so it is never judged on its own games
    p = p.copy()
    p["scaled"] = np.nan
    for d in p.date.unique():
        o = p[p.date != d]
        p.loc[p.date == d, "scaled"] = p.kalshi * ((o.kalshi * o.actual).sum() / (o.kalshi ** 2).sum()) if len(o) else p.kalshi
    for other in ("vegas", "dff", "delco"):
        x = p.dropna(subset=[other])
        if len(x) < 50:
            print(f"  vs {other}: only {len(x)} shared player-games")
            continue
        m = lambda c: (x[c] - x.actual).abs().mean() if isinstance(c, str) else (c - x.actual).abs().mean()
        gap = lambda q: (q.scaled - q.actual).abs().mean() - (q[other] - q.actual).abs().mean()
        mix = lambda q: ((q.scaled + q[other]) / 2 - q.actual).abs().mean() - (q[other] - q.actual).abs().mean()
        (a, b), (c, d) = days_boot(x, gap), days_boot(x, mix)
        print(f"  vs {other:5} (n={len(x)}): miss {other} {m(other):.2f} lean {(x[other] - x.actual).mean():+.2f} | kalshi raw {m('kalshi'):.2f}, scaled {m('scaled'):.2f} (scaled minus {other} {gap(x):+.2f}, 95% {a:+.2f}..{b:+.2f})"
              f" | average of the two {m((x.scaled + x[other]) / 2):.2f} ({mix(x):+.2f}, 95% {c:+.2f}..{d:+.2f})")
    x = p.dropna(subset=["vegas", "dff"])
    if len(x) >= 50:
        print(f"  same games, all sources (n={len(x)}): " + ", ".join(f"{c} {(x[c] - x.actual).abs().mean():.2f}" for c in ("scaled", "vegas", "dff", "delco")))
    print(f"  {'ENOUGH TO JUDGE' if len(p) >= WANT else 'WAIT'} ({len(p)} of {WANT} player-games)")


def prices(act):
    c = pd.read_csv(KD / "closing.csv")
    c = c[(c.bid > 0) & (c.ask < 1) & (c.ask - c.bid <= .10)].copy()
    c["key"], c["mid"] = c.player.map(norm), (c.bid + c.ask) / 2
    a = act.reset_index()[["day", "key", "pts", "reb", "ast", "fg3m", "stl", "blk"]].rename(columns={"day": "date"})
    a["pra"] = a.pts + a.reb + a.ast
    c = c.merge(a, on=["date", "key"], how="inner")
    c["hit"] = (c[["pts", "reb", "ast", "fg3m", "stl", "blk", "pra"]].to_numpy()[np.arange(len(c)), c.stat.str.lower().map({s: i for i, s in enumerate(["pts", "reb", "ast", "fg3m", "stl", "blk", "pra"])}).to_numpy()] >= c.k).astype(float)
    print(f"\nPRICES vs RESULTS: {len(c)} closing prices, players who played")
    c["b"] = pd.cut(c.mid, [0, .1, .25, .4, .6, .75, .9, 1])
    for b, x in c.groupby("b", observed=True):
        lo, hi = days_boot(x, lambda q: q.hit.mean() - q.mid.mean(), 400)
        print(f"  priced {b.left:.0%}-{b.right:.0%}: n={len(x):5} average price {x.mid.mean():.1%}, happened {x.hit.mean():.1%} (difference 95% {lo:+.1%}..{hi:+.1%})")
    for s, x in c.groupby("stat"):
        lo, hi = days_boot(x, lambda q: q.hit.mean() - q.mid.mean(), 400)
        print(f"  {s:4}: n={len(x):5} average price {x.mid.mean():.1%}, happened {x.hit.mean():.1%} (difference 95% {lo:+.1%}..{hi:+.1%}); half the bid-ask gap {(x.ask - x.bid).mean() / 2:.1%}")


if __name__ == "__main__":
    if not (KD / "proj.csv").exists():
        print("KALSHI GRADE: nothing logged yet (run cloud_data.py pull)")
        sys.exit(0)
    P, A = load()
    points(P)
    prices(A)
