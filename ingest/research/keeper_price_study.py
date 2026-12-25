"""Whose FUTURE does this league underprice? (2026-12-24, Tommy: true or future value above perceived value.) Price = where he went on draft day (keepers first, by their owner's
own order unknown, so all keepers share the top), or his ESPN draft position. Then his seasons AFTER that one: keeper value = points a game above 30, times share of a 65-game
season, averaged over the next 1-3 finished seasons (gone from the NBA = 0). "Beat" = that minus what players at the same price in the other drafts gave.
  1  traits known on draft day   2  a forecast fit only on seasons finished before that draft, against the price: does its gap find the bargains?
Run from ingest/:  .venv/Scripts/python research/keeper_price_study.py"""
import json
import re
import sys
import unicodedata
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
sys.stdout.reconfigure(encoding="utf-8")
D = Path(__file__).resolve().parent / "data"
LAST = 2026                                                    # last finished season (2025-26)
BASE = 30.0


def key(n):
    n = unicodedata.normalize("NFKD", str(n)).encode("ascii", "ignore").decode().lower()
    return re.sub(r"\s+", " ", re.sub(r"[^a-z ]", "", re.sub(r"\b(jr|sr|ii|iii|iv)\b\.?", "", n))).strip()


b = pd.read_csv(D / "player_season_base.csv")
b["fpg"] = (b.PTS + 1.5 * b.REB + 2 * b.AST + 3 * b.STL + 3 * b.BLK + b.FG3M + 2 * b.FTM - b.FTA - b.TOV + 3 * b.TD3) / b.GP.replace(0, np.nan)
b["y"], b["k"], b["mpg"] = b.SEASON.str[:4].astype(int) + 1, b.PLAYER_NAME.map(key), b.MIN / b.GP.replace(0, np.nan)
b = b.sort_values("GP", ascending=False).drop_duplicates(["k", "y"])
GAMES = b.groupby("y").GP.max().clip(upper=82).to_dict()       # short seasons (2020, 2021)
b["share"] = [min(1.0, g / (0.79 * GAMES[y])) for g, y in zip(b.GP, b.y)]
b["kv"] = (b.fpg - BASE).clip(lower=0) * b.share
KV = {(r.k, r.y): r.kv for r in b.itertuples()}
ROW = {(r.k, r.y): r for r in b.itertuples()}
FIRST = b.groupby("k").y.min().to_dict()


def later(k, y, last=LAST):
    """his keeper value in the seasons after draft season y"""
    v = [KV.get((k, q), 0.0) for q in range(y + 1, min(y + 3, last) + 1)]
    return float(np.mean(v)) if v else np.nan


FEAT = ["fpg", "age", "yng", "mpg", "share", "f2", "chg", "best", "exp"]


def feats(k, y):
    """known before season y: last season, the one before, age, years in the league"""
    a, p = ROW.get((k, y - 1)), ROW.get((k, y - 2))
    if a is None and p is None:
        return None
    z = a if a is not None else p
    f = z.fpg
    age = z.AGE + (1 if a is not None else 2)
    return dict(fpg=f, age=age, yng=max(0, 25 - age), mpg=z.mpg, share=a.share if a is not None else 0.0, f2=p.fpg if p is not None else np.nan, chg=(a.fpg - p.fpg) if a is not None and p is not None else np.nan,
                best=np.nanmax([r.fpg for q in range(y - 4, y) if (r := ROW.get((k, q))) is not None]), exp=y - FIRST[k])


def panel(y):
    return [dict(k=k, y=y, **f) for k in {k for (k, q) in ROW if q in (y - 1, y - 2)} if (f := feats(k, y)) and f["mpg"] >= 12]


PAN = pd.DataFrame([r for y in range(2012, 2027) for r in panel(y)])


def forecast(X, y):
    """keeper value over the three seasons after y, fit only on player-seasons whose three later seasons were over before season y began"""
    T = PAN[PAN.y + 3 <= y - 1].copy()
    T["t"] = [later(k, q) for k, q in zip(T.k, T.y)]
    m1 = make_pipeline(SimpleImputer(), StandardScaler(), RidgeCV(np.logspace(0, 3, 10))).fit(T[FEAT], T.t)
    m2 = HistGradientBoostingRegressor(max_iter=120, max_depth=3, learning_rate=0.05, min_samples_leaf=40, random_state=1).fit(T[FEAT], T.t)
    return (np.clip(m1.predict(X[FEAT]), 0, None) + np.clip(m2.predict(X[FEAT]), 0, None)) / 2


def board(rows, label):
    """rows: k, y, rank (price). Adds later value, forecast, and both measured against the same price in the OTHER years"""
    X = pd.DataFrame(rows)
    X = X[X.y + 1 <= LAST]
    f = [feats(k, y) or {} for k, y in zip(X.k, X.y)]
    X = pd.concat([X.reset_index(drop=True), pd.DataFrame(f)], axis=1)
    X["rookie"] = [FIRST.get(k, 9999) >= y for k, y in zip(X.k, X.y)]
    X["later"], X["now"] = [later(k, y) for k, y in zip(X.k, X.y)], [KV.get((k, y), 0.0) for k, y in zip(X.k, X.y)]
    X["fc"] = np.nan
    for y in X.y.unique():
        m = (X.y == y) & X.fpg.notna()
        X.loc[m, "fc"] = forecast(X[m], y)

    def at_price(col, same_year_ok=False):
        out = []
        for r in X.itertuples():
            o = X[(X.y != r.y) & X[col].notna()] if not same_year_ok else X[(X.index != r.Index) & X[col].notna()]
            w = np.exp(-0.5 * ((np.log(o["rank"] + 6) - np.log(r.rank + 6)) / 0.12) ** 2)
            out.append(np.average(o[col], weights=w))
        return np.array(out)
    X["beat"], X["beat_now"] = X.later - at_price("later"), X.now - at_price("now")
    X["gap"] = X.fc - at_price("fc", True)                       # forecast above what this price usually buys, all known on draft day
    X["src"] = label
    return X


rng = np.random.default_rng(1)


def show(q, l):
    if len(q) < 12:
        print(f"{l:44} n {len(q)}"); return
    by = [v.to_numpy() for _, v in q.groupby("k").beat]
    bs = [np.concatenate([by[i] for i in rng.integers(0, len(by), len(by))]).mean() for _ in range(800)]
    yr = q.groupby("y").beat.mean()
    print(f"{l:44} n {len(q):4} ({q.k.nunique():3} players) | later {q.later.mean():5.1f}, vs same price {q.beat.mean():+5.1f} [{np.percentile(bs, 5):+.1f}, {np.percentile(bs, 95):+.1f}], better {(q.beat > 0).mean():4.0%} | that season {q.beat_now.mean():+5.1f} | years up {int((yr > 0).sum())}/{len(yr)}")


if __name__ == "__main__":
    h = pd.read_csv(D / "draft_history_2021_2026.csv")
    rows = []
    for y, g in h.groupby("year"):
        g = g.sort_values(["keeper", "n"], ascending=[False, True])
        nk = int(g.keeper.sum())
        for i, r in enumerate(g.itertuples()):
            rows.append(dict(k=key(r.name if isinstance(r.name, str) else r.name), y=y, rank=(nk + 1) / 2 if r.keeper else i + 1, keeper=bool(r.keeper)))
    L = board(rows, "league")
    a = pd.read_csv(D / "espn_adp.csv")
    a = a[a.adp.notna() & (a.adp < 140)].sort_values("adp")
    E = board([dict(k=key(n), y=int(y), rank=i + 1, keeper=False) for y, g in a.groupby("season_id") if y <= 2026 for i, n in enumerate(g.name) if i < 150], "espn")
    print("matched to NBA seasons: league", round((L.later.notna() & (L.fpg.notna() | L.rookie)).mean(), 2), "| ESPN drafts", sorted(E.y.unique()), "| league drafts", sorted(L.y.unique()))
    # keepers have no price order of their own, so a forecast would get credit just for spotting stars among them: only drafted players count here
    for X, l in ((L[~L.keeper], "OUR LEAGUE'S DRAFTS, drafted players only (price = draft spot)"), (E, "ESPN DRAFT POSITION")):
        print(f"\n{l}: {len(X)} player-drafts")
        show(X[X.rookie], "rookies")
        for lo, hi in ((0, 22), (23, 25), (26, 28), (29, 31), (32, 50)):
            show(X[~X.rookie & X.age.between(lo, hi + .99)], f"age {lo}-{hi}" if lo else f"age 22 and under (not rookies)")
        V = X[~X.rookie & X.fpg.notna()]
        show(V[(V.share < .6) & (V.age < 30)], "missed 40%+ of last season, under 30"); show(V[(V.share < .6) & (V.age >= 30)], "missed 40%+ of last season, 30+")
        show(V[V.chg >= 6], "jumped 6+ last season"); show(V[V.chg <= -4], "dropped 4+ last season"); show(V[(V.chg <= -4) & (V.age < 27)], "dropped 4+, under 27")
        Q = V[V.gap.notna()]
        print(f"forecast gap vs what followed: rank corr {Q.gap.corr(Q.beat, method='spearman'):+.2f} | by year {[round(g.gap.corr(g.beat, method='spearman'), 2) for _, g in Q.groupby('y')]}")
        c = Q.gap.quantile([.15, .35, .65, .85]).to_list()
        for lo, hi, t in ((c[3], 99, "forecast far above price (top 15%)"), (c[2], c[3], "above"), (c[1], c[2], "about even"), (c[0], c[1], "below"), (-99, c[0], "far below price (bottom 15%)")):
            show(Q[Q.gap.between(lo, hi)], t)
        usual = Q.fc - Q.gap                                       # THE LABELS (price_range.py): top / bottom 15% gap and at least 20% away from the usual
        show(Q[(Q.gap >= c[3]) & (Q.fc >= 1.2 * usual)], "KEEPER BARGAIN"); show(Q[(Q.gap <= c[0]) & (Q.fc <= 0.8 * usual)], "KEEPER TRAP")
        A = Q.copy()
        A["ageonly"] = A.beat - A.groupby(pd.cut(A.age, [0, 23, 26, 29, 32, 60])).beat.transform("mean")
        print("  after taking age out: rank corr", round(A.gap.corr(A.ageonly, method="spearman"), 2))
        P = Q[Q.beat_now.notna()]                                  # is it the future, or just a better player this season too?
        B = np.linalg.lstsq(np.column_stack([np.ones(len(P)), P.gap, P.beat_now]), P.beat, rcond=None)[0]
        print(f"  later value beat = {B[1]:.2f} x gap + {B[2]:.2f} x how much he beat his price that season")
        nxt = {(r.k, r.y): r.rank for r in X.itertuples()}
        M = Q[[(y + 1) in set(X.y) for y in Q.y]].copy()
        M["up"] = [np.log(r.rank + 6) - np.log(nxt.get((r.k, r.y + 1), 170) + 6) for r in M.itertuples()]
        M["up"] -= [np.average(M.up[M.y != r.y], weights=np.exp(-0.5 * ((np.log(M["rank"][M.y != r.y] + 6) - np.log(r.rank + 6)) / .15) ** 2)) for r in M.itertuples()]
        if l.startswith("ESPN"):
            print(f"  his price a year later vs same price: gap top 15% {M.up[M.gap >= c[3]].mean():+.2f}, bottom 15% {M.up[M.gap <= c[0]].mean():+.2f} (log draft spot; +0.3 = about a quarter earlier)")

    # keeper choices: last day's rosters of season y-1 against who was kept for season y
    print("\nKEEPER CHOICES")
    hist = {y: {key(n) for n in g.name[g.keeper]} for y, g in h.groupby("year")}
    out = []
    for y in (2025, 2026):
        days = json.load(open(D / f"league_days_{y - 1}.json"))
        recs = days[max((d for d in days if sum(len(r["e"]) for r in days[d]) > 120), key=int)]
        ro = [(r["team"], key(e[1])) for r in recs for e in r["e"]]
        R = pd.DataFrame(ro, columns=["t", "k"]).drop_duplicates("k")
        R["kept"] = R.k.isin(hist[y])
        f = pd.DataFrame([feats(k, y) or {} for k in R.k])
        R = pd.concat([R.reset_index(drop=True), f], axis=1)
        R = R[R.fpg.notna()]
        R["fc"] = forecast(R, y)
        R["got"] = [np.mean([KV.get((k, q), 0.0) for q in range(y, LAST + 1)]) for k in R.k]
        for t, g in R.groupby("t"):
            K, U = g[g.kept], g[~g.kept]
            if len(K) < 3 or not len(U):
                continue
            w, u = K.loc[K.fc.idxmin()], U.loc[U.fc.idxmax()]
            out.append(dict(y=y, t=t, kept=w.k, left=u.k, dfc=u.fc - w.fc, d=u.got - w.got, da=u.age - w.age, by_avg=U.loc[U.fpg.idxmax()].got - K.loc[K.fpg.idxmin()].got if U.fpg.max() > K.fpg.min() else np.nan))
    S = pd.DataFrame(out)
    q = S[S.dfc > 0]
    print(f"teams {len(S)}; forecast preferred someone left out: {len(q)} times; he then gave {q.d.mean():+.1f} a season more, better {(q.d > 0).sum()}, same {(q.d == 0).sum()}, worse {(q.d < 0).sum()}; age gap {q.da.mean():+.1f}")
    print(f"clear cases (forecast 2+ better): {len(q[q.dfc >= 2])}, {q[q.dfc >= 2].d.mean():+.1f}, better {(q[q.dfc >= 2].d > 0).mean():.0%} | just picking last season's best scorer left out: {S.by_avg.notna().sum()} times, {S.by_avg.mean():+.1f}")
    if "--dump" in sys.argv:
        pd.concat([L, E]).to_pickle(sys.argv[-1])
