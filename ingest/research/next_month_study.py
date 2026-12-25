"""Which likely free agents are worth far more a month from now? (2026-12-24, Tommy: pickups are rated on the coming two weeks; nothing points at who is about to matter.)
Every Monday since 2015-16 the pool is rebuilt: players who played in the last 10 days and are NOT among the 170 best by the season DELCO the site shows (12 teams x ~14).
A HIT = 32+ points a game over his games 3 to 7 weeks later (at least 6 of them): a starter on most teams here. Fit on 2015-22, checked on 2022-26.
Compared: who we would list now (highest DELCO), last 10 games, the watch-list score, and models built from what is known that Monday.
Run from ingest/:  .venv/Scripts/python research/next_month_study.py"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
import watch_signs as WS                                    # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
D = Path(__file__).resolve().parent / "data"
HIT, POOL = 32.0, 170
C = ["pid", "name", "gid", "season", "date", "team", "min", "fp", "fg3m", "fg3a", "fgm", "fga", "ftm", "fta", "tov", "reb", "ast", "stl", "blk", "started", "delco", "delco_min", "gp_season", "out_fp", "age", "season_day"]
F = ["site", "age", "rate", "min3", "dmin", "l10", "use5", "play5", "luck5", "job", "rise", "out3", "exp", "start5"]


def load():
    P = pd.read_parquet(D / "st_panel.parquet", columns=C).sort_values(["pid", "date", "gid"]).reset_index(drop=True)
    P = P[P["min"] > 0].reset_index(drop=True)
    P["date"] = pd.to_datetime(P["date"])
    P = WS.features(P)
    P["live"] = WS.score(P, json.load(open(Path(__file__).resolve().parent / "watch_signs_model.json", encoding="utf-8")))
    g = P.groupby(["pid", "season"], sort=False)
    ro = lambda c, k: g[c].transform(lambda s: s.rolling(k, min_periods=1).mean())
    P["l10"], P["out3"], P["start5"], P["m10"] = ro("fp", 10), ro("out_fp", 3), ro("started", 5), ro("min", 10)
    P["dmin"], P["rate"] = P["delco_min"], P["delco"] / P["delco_min"].clip(lower=8) * 36
    y = P["season"].str[:4].astype(int)
    P["exp"] = y - y.groupby(P["pid"]).transform("min")                       # seasons since his first one in the data (2015-16 on)
    P["yr"] = y
    return P


def weeks(P):
    out = []
    for s, q in P.groupby("season"):
        if s in ("2019-20", "2026-27"):
            continue
        d0, d1 = q.date.min(), q.date.max()
        for d in pd.date_range(d0 + pd.Timedelta(days=21), d1 - pd.Timedelta(days=42), freq="W-MON"):
            z = q[(q.date < d) & (q.date >= d - pd.Timedelta(days=60))].groupby("pid").tail(1)
            z = z.sort_values("site", ascending=False)
            z = z.iloc[POOL:]
            z = z[(z.date >= d - pd.Timedelta(days=10)) & (z.gp_season >= 5) & (z.site >= 10)].copy()
            f = q[(q.date >= d + pd.Timedelta(days=21)) & (q.date < d + pd.Timedelta(days=49))].groupby("pid").fp.agg(["size", "mean"])
            n = q[(q.date >= d) & (q.date < d + pd.Timedelta(days=14))].groupby("pid").fp.mean()
            z["day"], z["n_l"], z["later"], z["soon"] = d, z.pid.map(f["size"]).fillna(0), z.pid.map(f["mean"]), z.pid.map(n)
            z["hit"] = ((z.n_l >= 6) & (z.later >= HIT)).astype(int)
            out.append(z)
    return pd.concat(out, ignore_index=True)


def top(X, col, k, lab):
    t = X.sort_values(col, ascending=False).groupby("day").head(k)
    u = t.sort_values("day").drop_duplicates(["pid", "season"])
    by = t.groupby("season").hit.mean()
    print(f"{lab:36} top {k:2} | hit {t.hit.mean():5.1%} | later avg {t.later.mean():4.1f} | 28+ {((t.n_l >= 6) & (t.later >= 28)).mean():4.0%} | next 2 weeks {t.soon.mean():4.1f} | DELCO now {t.site.mean():4.1f} | first listing only: hit {u.hit.mean():5.1%} ({len(u)}) | seasons {[f'{v:.0%}' for v in by]}")
    return t


def models(A):
    X = A[F].fillna({"min3": 0, "use5": 0, "play5": 0, "luck5": 0, "job": 0}).fillna(A[F].median())
    l = make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=500)).fit(X, A.hit)
    b = HistGradientBoostingClassifier(max_iter=120, max_depth=3, learning_rate=0.05, min_samples_leaf=150, random_state=1).fit(X, A.hit)
    return l, b


def predict(m, Z, med):
    X = Z[F].fillna({"min3": 0, "use5": 0, "play5": 0, "luck5": 0, "job": 0}).fillna(med)
    return m[0].predict_proba(X)[:, 1], m[1].predict_proba(X)[:, 1]


if __name__ == "__main__":
    P = load()
    X = weeks(P)
    A, T = X[X.season <= "2021-22"], X[X.season > "2021-22"].copy()
    print(f"pool {len(X)} player-weeks, {X.day.nunique()} Mondays, about {len(X) / X.day.nunique():.0f} a week; hit rate {X.hit.mean():.1%}; hits a week {X.hit.sum() / X.day.nunique():.1f}")
    m = models(A)
    T["lin"], T["gbm"] = predict(m, T, A[F].median())
    T["mix"] = (T.lin + T.gbm) / 2
    print("linear weights", dict(zip(F, m[0][-1].coef_[0].round(2))))
    for k in (5, 10):
        for c, l in (("site", "highest DELCO (the list now)"), ("l10", "last 10 games"), ("live", "watch-list score"), ("lin", "linear model"), ("gbm", "tree model"), ("mix", "both")):
            top(T, c, k, l)
    # does it add to DELCO, or is it the same names? and are the chances honest?
    t = T.sort_values("mix", ascending=False).groupby("day").head(5); s = T.sort_values("site", ascending=False).groupby("day").head(5)
    print("overlap of the two top 5s", round(len(t.merge(s[["pid", "day"]], on=["pid", "day"])) / len(t), 2))
    o = t.merge(s[["pid", "day"]].assign(x=1), on=["pid", "day"], how="left"); print("model's names DELCO's top 5 misses: hit", round(o[o.x.isna()].hit.mean(), 3), "n", int(o.x.isna().sum()))
    b = pd.cut(T.mix, [0, .02, .05, .1, .15, .2, .3, 1]); print(T.groupby(b, observed=True).agg(n=("hit", "size"), said=("mix", "mean"), hit=("hit", "mean"), ge28=("later", lambda v: (v >= 28).mean())).round(3).to_string())
    print("AUC-like: mean chance of hits vs others", round(T[T.hit == 1].mix.mean(), 3), round(T[T.hit == 0].mix.mean(), 3))
    # among the 15 free agents DELCO likes most: does anything known that Monday split them? both halves must agree
    X["sh"], X["mn"] = X.groupby("day").site.rank(ascending=False), X.m10
    Z = X[X.sh <= 15].copy()
    Z["trend"] = Z.site + 0.5 * (Z.l10 - Z.site)
    Z["half"] = np.where(Z.season <= "2020-21", "to 2021", "since")
    cuts = {"all 15": Z.site > 0, "21 and under": Z.age < 22, "22 to 24": Z.age.between(22, 24.99), "25 to 28": Z.age.between(25, 28.99), "29+": Z.age >= 29, "first or second season": Z.exp <= 1, "under 22 minutes, high rate (40+ per 36)": (Z.m10 < 22) & (Z.rate >= 40),
            "28+ minutes": Z.m10 >= 28, "starting (4+ of last 5)": Z.start5 >= .8, "bench (0-1 of last 5)": Z.start5 <= .2, "teammates' missing points 45+": Z.out3 >= 45, "missing under 15": Z.out3 < 15, "hot: last 10 5+ over DELCO": Z.l10 - Z.site >= 5, "cold: last 10 5+ under": Z.l10 - Z.site <= -5,
            "minutes up 4+": Z.min3 >= 4, "minutes down 4+": Z.min3 <= -4, "watch-list strong sign up": Z.live >= 2, "before January": Z.day.dt.month >= 10, "January on": Z.day.dt.month < 10}
    print()
    for l, mk in cuts.items():
        q = Z[mk]
        print(f"{l:44} n {len(q):4} ({q.pid.nunique():3} players) hit {q.hit.mean():5.1%} | " + " | ".join(f"{h}: {v.hit.mean():5.1%} (all 15: {Z[Z.half == h].hit.mean():5.1%})" for h, v in q.groupby("half", sort=False)) + f" | DELCO {q.site.mean():.1f} later {q.later.mean():.1f}")
    for c in ("site", "trend"):
        top(X.assign(trend=X.site + 0.5 * (X.l10 - X.site)), c, 5, {"site": "season DELCO, all years", "trend": "tilted to last 10, all years"}[c])
