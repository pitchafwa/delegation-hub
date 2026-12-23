"""Does an in-season NBA trade move a player's fantasy scoring, and could the direction have been predicted? (2026-12-23, for using Kalshi trade odds in values)

Traded = changed teams in season, last old-team game by Feb 20, 20+ games before, 10+ after (a few waived players slip in: the logs only show teams).
Surprise = points a game after the move (rest of that season) minus DELCO right after his last old-team game.
Comparison = players who stayed all season, same season, cut at the same dates (a random traded player's cut date each), same filters.
Real trade = somebody else moved the opposite way between the two teams within 21 days (misses pick-only and three-team deals), and he played for the new team within 21 days.
Direction = predict the surprise from what was known before the move (A), then also with the destination known (B); each season judged by a fit on the others.
  python research/trade_direction_study.py    (from ingest/)
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
D = Path(__file__).resolve().parent / "data"
MIN_LEVEL = 18.0
MIN_PRE = int(os.environ.get("MIN_PRE", "20"))        # games before the move; MIN_PRE=5 also writes the short-season players trade_adjust_study.py checks
rng = np.random.default_rng(7)


def load():
    g = pd.read_csv(D / "game_logs_unified.csv", parse_dates=["GAME_DATE"], dtype={"GAME_ID": str})
    g = g[g.MIN > 0].copy()
    g["fp"] = g.PTS + 1.5 * g.REB + 2 * g.AST + 3 * g.STL + 3 * g.BLK + g.FG3M + 2 * g.FTM - g.FTA - g.TOV
    d = pd.read_csv(D / "delco_pregame_all.csv.gz")
    d["GAME_DATE"] = pd.to_datetime(d.GAME_DATE)
    g = g.merge(d[["PLAYER_ID", "GAME_DATE", "after"]].drop_duplicates(["PLAYER_ID", "GAME_DATE"]), on=["PLAYER_ID", "GAME_DATE"], how="left")
    return g.sort_values(["PLAYER_ID", "GAME_DATE"])


def team_table(g):
    """team win rate to date, from summed player points"""
    t = g.groupby(["SEASON", "GAME_ID", "GAME_DATE", "TEAM"]).PTS.sum().reset_index()
    t["win"] = (t.PTS == t.groupby("GAME_ID").PTS.transform("max")).astype(float)
    return {k: x.sort_values("GAME_DATE") for k, x in t.groupby(["SEASON", "TEAM"])}


def wr(T, season, team, day):
    x = T.get((season, team))
    x = x[x.GAME_DATE < day] if x is not None else None
    return x.win.mean() if x is not None and len(x) >= 10 else np.nan


def mates(S, team, day, pid):
    """recent rotation of a team: points a game of players with 5+ games there in the 30 days before the day"""
    x = S[(S.TEAM == team) & (S.GAME_DATE < day) & (S.GAME_DATE >= day - pd.Timedelta(days=30)) & (S.PLAYER_ID != pid)]
    m = x.groupby("PLAYER_ID").agg(fp=("fp", "mean"), n=("fp", "size"))
    return m[m.n >= 5].fp


def row(p, pre, post, S, T, new):
    old, day = pre.TEAM.iloc[-1], post.GAME_DATE.iloc[0]
    lvl = pre.after.iloc[-1]
    if not np.isfinite(lvl) or lvl < MIN_LEVEL or len(pre) < MIN_PRE or len(post) < 10:
        return None
    mo, mn = mates(S, old, day, p), mates(S, new, day, p)
    if len(mo) < 6 or len(mn) < 6:
        return None
    return {"pid": p, "name": pre.PLAYER_NAME.iloc[-1], "season": pre.SEASON.iloc[0], "day": day, "npre": len(pre), "old": old, "new": new, "gap": (day - pre.GAME_DATE.iloc[-1]).days, "lvl": lvl, "sur": post.fp.mean() - lvl, "dmin": post.MIN.mean() - pre.MIN.tail(20).mean(),
            "min": pre.MIN.tail(20).mean(), "form": pre.fp.tail(10).mean() - lvl, "rank_old": (mo > lvl).sum(), "wr_old": wr(T, pre.SEASON.iloc[0], old, day),
            "rank_new": (mn > lvl).sum(), "wr_new": wr(T, pre.SEASON.iloc[0], new, day), "top5_old": mo.nlargest(5).mean(), "top5_new": mn.nlargest(5).mean()}


def loso(df, cols, lam=10.0):
    """season-by-season held-out predictions (ridge)"""
    out = pd.Series(np.nan, df.index)
    for s in df.season.unique():
        a, b = df[df.season != s], df[df.season == s]
        mu, sd = a[cols].mean(), a[cols].std()
        X, Z = ((a[cols] - mu) / sd).to_numpy(), ((b[cols] - mu) / sd).to_numpy()
        m = a.sur.mean()
        out[b.index] = m + Z @ np.linalg.solve(X.T @ X + lam * np.eye(len(cols)), X.T @ (a.sur.to_numpy() - m))
    return out


def rows():
    g = load()
    T = team_table(g)
    moved, stay = [], []
    for s, S in g.groupby("SEASON"):
        y = int(s[:4]) + 1
        if y >= 2027:
            continue
        end = pd.Timestamp(y, 2, 20)
        nt = S.groupby("PLAYER_ID").TEAM.nunique()
        cuts = []
        mv = S.assign(prev=S.groupby("PLAYER_ID").TEAM.shift())
        mv = mv[mv.prev.notna() & (mv.prev != mv.TEAM)][["PLAYER_ID", "prev", "TEAM", "GAME_DATE"]]      # every in-season move, any player
        for p, x in S[S.PLAYER_ID.isin(nt[nt == 2].index)].groupby("PLAYER_ID"):
            i = int((x.TEAM != x.TEAM.iloc[0]).to_numpy().argmax())
            pre, post = x.iloc[:i], x.iloc[i:]
            if pre.GAME_DATE.iloc[-1] > end or post.TEAM.nunique() > 1:
                continue
            r = row(p, pre, post, S, T, post.TEAM.iloc[0])
            if r:
                k = mv[(mv.prev == r["new"]) & (mv.TEAM == r["old"]) & (mv.PLAYER_ID != p)]
                r["trade"] = bool(((k.GAME_DATE - r["day"]).abs().dt.days <= 21).any()) and r["gap"] <= 21
                moved.append(r)
                cuts.append(r["day"])
        for p, x in S[S.PLAYER_ID.isin(nt[nt == 1].index)].groupby("PLAYER_ID") if cuts else []:
            day = cuts[rng.integers(len(cuts))]
            pre, post = x[x.GAME_DATE < day], x[x.GAME_DATE >= day]
            if len(pre) >= 20 and len(post) >= 10 and pre.after.iloc[-1] >= MIN_LEVEL:
                stay.append({"season": s, "lvl": pre.after.iloc[-1], "sur": post.fp.mean() - pre.after.iloc[-1], "dmin": post.MIN.mean() - pre.MIN.tail(20).mean()})
    return pd.DataFrame(moved), pd.DataFrame(stay)


def group(lab, a, b):
    if len(a) < 8:
        return
    d, se = a.sur.mean() - b.sur.mean(), np.sqrt(a.sur.var() / len(a) + b.sur.var() / len(b))
    print(f"  {lab:28} n={len(a):4} vs stayers {d:+.2f} (se {se:.2f}) | median {a.sur.median() - b.sur.median():+.2f} | spread {a.sur.std():.1f} vs {b.sur.std():.1f} | "
          f"up 4+ {np.mean(a.sur >= 4):.0%} vs {np.mean(b.sur >= 4):.0%}, down 4+ {np.mean(a.sur <= -4):.0%} vs {np.mean(b.sur <= -4):.0%} | minutes {a.dmin.mean() - b.dmin.mean():+.1f}")


def judge(m, sets):
    base = loso(m.assign(k=0.0 + rng.normal(size=len(m))), ["k"], lam=1e9)
    e0 = (m.sur - base) ** 2
    for lab, cols in sets.items():
        q = loso(m, cols)
        e1 = (m.sur - q) ** 2
        bs = []
        for _ in range(2000):
            i = rng.integers(0, len(m), len(m))
            bs.append(1 - e1.to_numpy()[i].sum() / e0.to_numpy()[i].sum())
        hi, lo = m.sur[q >= q.quantile(2 / 3)], m.sur[q <= q.quantile(1 / 3)]
        print(f"  {lab:26} explained {1 - e1.sum() / e0.sum():+.1%} (95% {np.percentile(bs, 2.5):+.1%}..{np.percentile(bs, 97.5):+.1%}) | miss {np.sqrt(e0.mean()):.2f} -> {np.sqrt(e1.mean()):.2f} | "
              f"best third {hi.mean():+.2f}, worst third {lo.mean():+.2f}")


def main():
    f = D / ("trade_direction_rows.pkl" if MIN_PRE == 20 else f"trade_direction_rows_{MIN_PRE}.pkl")
    if "--cached" in sys.argv and f.exists():
        m, c = pd.read_pickle(f)
    else:
        m, c = rows()
        pd.to_pickle((m, c), f)
    m["d_wr"], m["d_rank"], m["d_top5"] = m.wr_new - m.wr_old, m.rank_new - m.rank_old, m.top5_new - m.top5_old
    m["yr"] = m.season.str[:4].astype(int)
    for lab, x in (("ALL MOVES", m), ("REAL TRADES", m[m.trade]), ("OTHER MOVES", m[~m.trade])):
        print(f"{lab} {x.season.min()}..{x.season.max()} n={len(x)} (stayers {len(c)})")
        group("everyone", x, c)
        for l, lo, hi in (("18-27 pts", 18, 27), ("27-35 pts", 27, 35), ("35+ pts", 35, 99)):
            group(l, x[x.lvl.between(lo, hi, "left")], c[c.lvl.between(lo, hi, "left")])
        for l, lo, hi in (("to a much worse team", -1, -.15), ("to a similar team", -.15, .15), ("to a much better team", .15, 1)):
            group(l, x[x.d_wr.between(lo, hi, "left")], c)
        group("before 2018-19", x[x.yr < 2018], c[c.season.str[:4].astype(int) < 2018])
        group("2018-19 on", x[x.yr >= 2018], c[c.season.str[:4].astype(int) >= 2018])
        x = x.dropna().reset_index(drop=True)
        if len(x) > 60:
            judge(x, {"before: level": ["lvl"], "before: old team record": ["wr_old"], "before: all": ["lvl", "min", "form", "rank_old", "wr_old", "top5_old"],
                      "after: record change only": ["d_wr"], "after: level + record change": ["lvl", "d_wr"], "after: all": ["lvl", "min", "form", "rank_old", "wr_old", "top5_old", "d_rank", "d_wr", "d_top5"]})
            b = np.polyfit(x.d_wr, x.sur, 1)
            print(f"  each +10 points of team win rate: {b[0] / 10:+.2f} a game")
    x = m[m.trade & (m.lvl >= 30)].sort_values("day").tail(14)
    print(x[["name", "season", "old", "new", "lvl", "sur", "d_wr", "dmin"]].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
