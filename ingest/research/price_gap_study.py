"""Worth more than his price? (2026-12-24, Tommy: "whether a player's true or future value is higher than their *perceived* value ... that's the marker for a good trade candidate")
Price = the league price saved in trade_board.json that day (LeaguePerception: ESPN's projection + season average, what was paid for him on draft day, youth). Worth now =
DELCO that day; worth later = the 5-season keeper asset. Gap = his worth minus the usual worth of players at the same price that day (a smooth curve through the league).
Test: do players with a big gap then outscore others at the same price? Real saved values from 2026-11-09 on, a snapshot every 7 days, games after the snapshot.
The keeper side cannot be graded inside one season. Run from ingest/:  .venv/Scripts/python research/price_gap_study.py"""
import json
import subprocess
import sys
import unicodedata
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
REPO = Path(__file__).resolve().parents[2]
nm = lambda s: "".join(c for c in unicodedata.normalize("NFKD", s).lower().replace(" jr.", "").replace(" iii", "").replace(" ii", "") if c.isalpha())
W = json.load(open(REPO / "dashboard/watch_signs.json", encoding="utf-8"))
d0 = date.fromisoformat(W["day0"])
G = {nm(p["n"]): [(d0 + timedelta(days=d), f) for d, f in zip(p["d"], p["f"])] for p in W["players"].values()}
git = lambda *a: subprocess.run(["git", *a], cwd=REPO, capture_output=True, text=True, encoding="utf-8").stdout


def curve(x, y):
    """usual y at price x: local average over the 25 nearest prices"""
    x, y = np.asarray(x, float), np.asarray(y, float)
    out = []
    for i, v in enumerate(x):
        d = np.abs(x - v); d[i] = np.inf
        j = np.argsort(d)[:25]
        b = np.polyfit(x[j], y[j], 1) if np.ptp(x[j]) > 1 else (0, y[j].mean())
        out.append(np.polyval(b, v))
    return np.array(out)


def snap(h, day):      # price = the old formula throughout (pv0 since 2026-12-24, when the league price became the middle of the price range)
    b = json.loads(git("show", f"{h}:dashboard/trade_board.json"))
    r = [dict(day=day, n=p["n"], t=p["t"], me=p["tid"] == b["me_id"], price=p.get("pv0", p["pv"]), delco=p["delco"], avg=p.get("avg"), espn=p.get("espn"), er=p["er"] + p["ep"], keep=p["af"], out=p["out"], age=p.get("age"),
              gp=p.get("gp") or 0, tag=",".join(x[0] for x in p.get("tags") or [])) for p in b["players"] if p.get("delco") and p["pv"] > 0]
    x = pd.DataFrame(r)
    x["g_now"], x["g_keep"], x["g_er"] = x.delco - curve(x.price, x.delco), x.keep - curve(x.price, x.keep), x.er - curve(x.price, x.er)
    return x


if __name__ == "__main__":
    last = {}
    for ln in git("log", "--reverse", "--format=%H %ad", "--date=format-local:%Y-%m-%d", "--", "dashboard/trade_board.json").split("\n"):
        if ln:
            last.setdefault(ln.split()[1], ln.split()[0])
    days = sorted(last)
    X = pd.concat([snap(last[d], date.fromisoformat(d)) for d in days[:-7:7]])
    fut = [[f for d, f in G.get(nm(r.n), []) if d >= r.day] for r in X.itertuples()]
    X["ng"], X["fut"] = [len(f) for f in fut], [np.mean(f) if f else np.nan for f in fut]
    X = X[(X.ng >= 5) & (X.gp >= 5)].copy()
    X["beat"] = X.groupby("day", group_keys=False)[["price", "fut"]].apply(lambda q: pd.Series(q.fut - curve(q.price, q.fut), index=q.index)).to_numpy() if X.index.is_unique else np.concatenate([(q.fut - curve(q.price, q.fut)).to_numpy() for _, q in X.groupby("day", sort=False)])
    print(f"{X.day.nunique()} snapshots, {len(X)} player-snapshots, {X.n.nunique()} players")
    rng = np.random.default_rng(1)

    def show(q, lab):
        if len(q) < 8:
            print(f"{lab:40} n {len(q)}"); return
        by = [v.to_numpy() for _, v in q.groupby("n").beat]
        bs = [np.concatenate([by[i] for i in rng.integers(0, len(by), len(by))]).mean() for _ in range(1500)]
        print(f"{lab:40} n {len(q):4} ({q.n.nunique():3} players) gap {q.g_now.mean():+5.1f} | then vs same-priced players {q.beat.mean():+5.1f} [{np.percentile(bs, 5):+.1f}, {np.percentile(bs, 95):+.1f}], better {(q.beat > 0).mean():4.0%} | vs his average {(q.fut - q.avg).mean():+5.1f} vs DELCO {(q.fut - q.delco).mean():+5.1f}")
    print("slope of 'beat' on gap:", round(np.polyfit(X.g_now, X.beat, 1)[0], 2), " correlation", round(X.g_now.corr(X.beat), 2))
    for lo, hi in ((5, 99), (3, 5), (1, 3), (-1, 1), (-3, -1), (-5, -3), (-99, -5)):
        show(X[(X.g_now > lo) & (X.g_now <= hi)], f"DELCO vs price {lo} to {hi}")
    B = X.tag.str.contains("Buy low")
    show(X[B], "Buy low label"); show(X[B & (X.g_now >= 3)], "Buy low and worth 3+ over price"); show(X[B & (X.g_now < 1)], "Buy low, not worth more than price"); show(X[~B & (X.g_now >= 3)], "3+ over price, no Buy low label")
    show(X[X.tag.str.contains("Sell high")], "Sell high label")
    print("\nTODAY, other teams' players: worth now above price (3+), and keeper worth above price")
    t = snap("HEAD", date.today()); t["ks"] = t.g_keep / t.keep.std()
    q = t[~t.me]
    c = ["n", "t", "price", "delco", "avg", "espn", "g_now", "er", "g_er", "keep", "g_keep", "ks", "out", "tag"]
    print(q.sort_values("g_now", ascending=False).head(16)[c].round(1).to_string(index=False))
    print(q.sort_values("g_keep", ascending=False).head(14)[c].round(1).to_string(index=False))
    print("both:", q[(q.g_now >= 3) & (q.ks > .3)].n.tolist())
    print("MINE, priced above worth\n", t[t.me].sort_values("g_now")[c].round(1).to_string(index=False))
    print("\nCHECKS")
    M = X[X.price < 28]
    show(M[M.g_now >= 3], "no stars (price < 28): 3+ over"); show(M[M.g_now <= -3], "no stars: 3+ under"); show(M[(M.g_now >= 3) & ~M.out], "no stars, healthy that day: 3+ over")
    f = M.sort_values("day").query("g_now >= 3").drop_duplicates("n"); show(f, "no stars: first time only")
    # another idea of price: only what everyone sees (ESPN projection and season average, no draft cost or youth)
    V = X[X.espn.fillna(0) > 0].copy(); V["price"] = (V.espn + V.avg) / 2
    V["g_now"] = np.concatenate([(q.delco - curve(q.price, q.delco)).to_numpy() for _, q in V.groupby("day", sort=False)])
    V["beat"] = np.concatenate([(q.fut - curve(q.price, q.fut)).to_numpy() for _, q in V.groupby("day", sort=False)])
    print("price = ESPN and average only: slope", round(np.polyfit(V.g_now, V.beat, 1)[0], 2)); show(V[V.g_now >= 2], "  2+ over"); show(V[V.g_now <= -2], "  2+ under")
    z = q0 = t[~t.me & (t.price < 28) & (t.g_now >= 2)].sort_values("g_now", ascending=False)
    print(z[c].round(1).to_string(index=False))
    z = t[~t.me & t.tag.str.contains("Buy low")]; print("Buy low today\n", z.sort_values("g_now")[c].round(1).to_string(index=False))
