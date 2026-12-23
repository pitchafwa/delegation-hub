"""In-season trade adjustment for this season's projection: size, fade and overlap with what the site already does (2026-12-23, Tommy approved).

Players: the cached list from trade_direction_study.py (18+ points a game, 20+ games before, 10+ after). "Real trade" as defined there.
Base = season DELCO after his latest game + the riser correction (delco_riser_model.json). The site shows a veteran's preseason path + 0.7 x (base - path): checked at the end, 2020-26.
After k games with the new team (k = 0: traded, not played yet):
  rest   the mean of his remaining games (8+)         -> the size of the adjustment at each k, and so its fade
  next 3 his next three games, with next-few-days DELCO (st_model.json, which has its own first-10-games trade terms) added, as the site does -> overlap check
Fit on real trades only; each season is judged by a fit on the other seasons. Writes trade_adjust_model.json (next to this file, in git).
  python research/trade_adjust_study.py        (from ingest/; needs trade_direction_study.py run once)
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
R = Path(__file__).resolve().parent
D = R / "data"
CAP = 6.0                                    # never move anybody more than this
KS = [0, 1, 2, 3, 5, 8, 12, 16, 20]
rng = np.random.default_rng(11)
RM = json.load(open(D / "delco_riser_model.json"))
RLAB = ["3-5", "8-12", "16-20", "25-50"]
ST = json.load(open(R / "st_model.json", encoding="utf-8"))


def riser(f, mn, now, amin):
    n = len(f)
    if n < 3:
        return 0.0
    c = RM["models"]["F3"][RLAB[next(i for i, (lo, hi) in enumerate(RM["stages"]) if lo <= n <= hi)]]
    return c[0] + c[1] * (f.mean() - now) + c[2] * (f[-10:].mean() - f.mean()) + c[3] * (mn.mean() - amin) + c[4] * (mn[-5:].mean() - mn.mean())


def short(h, season, start, now, mn_):
    """build_redraft.st_model: the change vs season DELCO for each days-ahead bucket"""
    rate = now / max(mn_, 8.0)
    fp, mi = h.fp.to_numpy(), h.MIN.to_numpy()
    ew = lambda v, hl: float(pd.Series(v[-60:]).ewm(halflife=hl).mean().iloc[-1])
    fp_gap, min_gap = ew(fp, 4) - now, (ew(mi, 2) - mn_) * rate
    c = h[h.SEASON == season]
    tm, post, pg, r1, r25 = c.TEAM.to_numpy(), 0.0, 0.0, 0.0, 0.0
    t = np.flatnonzero(tm[1:] != tm[:-1]) + 1
    if len(t) and len(c) - 1 - t[-1] <= 10:
        post, pg = 1.0, float(c.fp.to_numpy()[t[-1]:].mean()) - now
    gaps = np.r_[0, np.diff(c.GAME_DATE.to_numpy()).astype("timedelta64[D]").astype(int)]
    s = np.flatnonzero(gaps >= 6)
    if len(s) and s[-1] == len(c) - 1:
        r1 = 1.0
    elif len(s) and len(c) - 1 - s[-1] <= 4:
        r25 = 1.0
    sd = (h.GAME_DATE.iloc[-1] - start).days
    early, late, rook = float(sd <= 30), float(sd >= 150), float(h.SEASON.nunique() == 1)
    hot = lambda v: float(v[-5:].mean() - v[-40:].mean()) if len(v) >= 15 else 0.0
    f = {"fp_gap": fp_gap, "min_gap": min_gap, "delco_lvl": now - 24, "post": post, "post_x_newgap": post * pg, "ret1": r1, "ret25": r25, "early": early, "early_x_fp": early * fp_gap,
         "early_x_min": early * min_gap, "late": late, "late_star": late * float(now >= 35), "rook": rook, "rook_x_min": rook * min_gap,
         "hot_threes": hot(h.FG3M.to_numpy()), "hot_turnovers": hot(-h.TOV.to_numpy())}
    return [q["const"] + sum(q[k] * v for k, v in f.items()) for q in ST["coef"]]


def panel(rows="trade_direction_rows.pkl"):
    g = pd.read_csv(D / "game_logs_unified.csv", parse_dates=["GAME_DATE"], usecols=["PLAYER_ID", "SEASON", "GAME_DATE", "TEAM", "MIN", "PTS", "REB", "AST", "STL", "BLK", "TOV", "FG3M", "FTM", "FTA"])
    g = g[g.MIN > 0]
    start = g.groupby("SEASON").GAME_DATE.min()
    m, _ = pd.read_pickle(D / rows)
    if "npre" in m and rows != "trade_direction_rows.pkl":
        m = m[m.npre < 20]
    g = g[g.PLAYER_ID.isin(m.pid)].copy()
    g["fp"] = g.PTS + 1.5 * g.REB + 2 * g.AST + 3 * g.STL + 3 * g.BLK + g.FG3M + 2 * g.FTM - g.FTA - g.TOV
    d = pd.read_csv(D / "delco_pregame_all.csv.gz", usecols=["PLAYER_ID", "GAME_DATE", "after", "afterMIN"])
    d = d[d.PLAYER_ID.isin(m.pid)].drop_duplicates(["PLAYER_ID", "GAME_DATE"])
    d["GAME_DATE"] = pd.to_datetime(d.GAME_DATE)
    g = g.merge(d, on=["PLAYER_ID", "GAME_DATE"], how="left").sort_values(["PLAYER_ID", "GAME_DATE"])
    by = {p: x.reset_index(drop=True) for p, x in g.groupby("PLAYER_ID")}
    out = []
    for r in m.itertuples():
        x = by[r.pid]
        ix = np.flatnonzero((x.SEASON == r.season).to_numpy())
        i0 = int(ix[(x.GAME_DATE.iloc[ix] >= r.day).to_numpy()][0])          # first game with the new team
        for k in KS:
            i = i0 + k
            if ix[-1] - i + 1 < 8:
                break
            now, am = x.after.iloc[i - 1], x.afterMIN.iloc[i - 1]
            c = x.iloc[ix[0]:i]
            base = now + riser(c.fp.to_numpy(), c.MIN.to_numpy(), now, am)
            fut = x.iloc[i:ix[-1] + 1]
            e = {"pid": r.pid, "season": r.season, "trade": r.trade, "k": k, "lvl": r.lvl, "d_wr": r.wr_new - r.wr_old, "base": base, "rest": fut.fp.mean() - base, "s3": np.nan}
            last = x.GAME_DATE.iloc[i - 1]
            if (fut.GAME_DATE.iloc[0] - last).days <= 14:
                sh = short(x.iloc[:i], r.season, start[r.season], now, am)
                dd = [min(max((q - last).days, 1), 14) for q in fut.GAME_DATE.iloc[:3]]
                e["s3"] = fut.fp.iloc[:3].mean() - base - np.mean([sh[next(j for j, (lo, hi) in enumerate(ST["buckets"]) if lo <= q <= hi)] for q in dd])
            out.append(e)
    return pd.DataFrame(out).dropna(subset=["d_wr"])


FORMS = {"record": ["d_wr"], "record+level": ["d_wr", "lv"]}


def fit(t, cols, y, lam=3.0):
    X = np.c_[np.ones(len(t)), t[cols].to_numpy()]
    P = np.diag([lam] + [lam * t[c].var() for c in cols])           # pulls size, not just slope, toward no adjustment
    return np.linalg.solve(X.T @ X + P, X.T @ y)


def main():
    P = panel()
    P["lv"] = (P.lvl - 30) / 10
    P["d_wr"] = P.d_wr.clip(-.4, .4)
    T = P[P.trade]
    print(f"real trades {T.pid.size and T[T.k == 0].shape[0]}, other moves {P[~P.trade & (P.k == 0)].shape[0]}")
    print("\nFREE FIT AT EACH k (real trades, rest of season): what is still missing from the site's number")
    for k in KS:
        t = T[T.k == k]
        b = np.linalg.lstsq(np.c_[np.ones(len(t)), t.d_wr], t.rest, rcond=None)[0]
        t3 = t.dropna(subset=["s3"])
        b3 = np.linalg.lstsq(np.c_[np.ones(len(t3)), t3.d_wr], t3.s3, rcond=None)[0]
        print(f"  after {k:2} games n={len(t):3}  mean {t.rest.mean():+.2f}  const {b[0]:+.2f}  per +10 pts win rate {b[1] / 10:+.2f} | next 3 games (n={len(t3)}) mean {t3.s3.mean():+.2f} const {b3[0]:+.2f} per +10 {b3[1] / 10:+.2f}")

    def predict(tr, te, cols, h):
        """one set of coefficients, faded by games with the new team (half after h games), fit on all k at once"""
        w, q = 0.5 ** (tr.k / h), 0.5 ** (te.k / h)
        X = np.c_[np.ones(len(tr)), tr[cols]] * w.to_numpy()[:, None]
        lam = np.diag([3.0 * len(KS)] + [3.0 * len(KS) * tr[c].var() for c in cols])
        b = np.linalg.solve(X.T @ X + lam, X.T @ tr.rest.to_numpy())
        return np.clip((np.c_[np.ones(len(te)), te[cols]] @ b) * q.to_numpy(), -CAP, CAP), b

    print("\nHELD-OUT SEASONS: miss (rms, points a game) without -> with")
    best = None
    for f, cols in FORMS.items():
        for h in (2, 4, 6, 10, 15, 30, 1000):
            a = pd.Series(np.nan, P.index)
            for s in P.season.unique():
                te = P[P.season == s]
                a[te.index] = predict(T[T.season != s], te, cols, h)[0]
            r0, r1 = (T.rest ** 2).mean() ** .5, ((T.rest - a[T.index]) ** 2).mean() ** .5
            print(f"  {f:13} half-life {h:4}: rest of season {r0:.3f} -> {r1:.3f}")
            if best is None or r1 < best[0] - 0.01:                       # a simpler / earlier option stays unless clearly beaten
                best = (r1, f, cols, h, a)
    _, f, cols, h, a = best
    print(f"\nCHOSEN: {f}, half-life {h}")
    for lab, S in (("real trades", T), ("other moves (never fit)", P[~P.trade])):
        for k in KS:
            t = S[S.k == k]
            t3 = t.dropna(subset=["s3"])
            i, i3 = a[t.index], a[t3.index]
            e0, e1 = t.rest.to_numpy() ** 2, (t.rest - i).to_numpy() ** 2
            bs = [np.sqrt(e1[q].mean()) - np.sqrt(e0[q].mean()) for q in (rng.integers(0, len(t), len(t)) for _ in range(1000))]
            print(f"  {lab:24} after {k:2}: rest {np.sqrt(e0.mean()):.2f} -> {np.sqrt(e1.mean()):.2f} (change 95% {np.percentile(bs, 2.5):+.2f}..{np.percentile(bs, 97.5):+.2f}), lean {t.rest.mean():+.2f} -> {(t.rest - i).mean():+.2f}"
                  f" | next 3: {(t3.s3 ** 2).mean() ** .5:.2f} -> {((t3.s3 - i3) ** 2).mean() ** .5:.2f}, half size {((t3.s3 - i3 / 2) ** 2).mean() ** .5:.2f}")
    b = predict(T, T, cols, h)[1]
    print("\ncoefficients", dict(zip(["const"] + cols, b.round(3))))
    for l, x, w in (("star to a much better team", 40, .3), ("30-point player to a much better team", 30, .3), ("30-point player, same record", 30, 0), ("30-point player to a much worse team", 30, -.3)):
        v = {"d_wr": w, "lv": (x - 30) / 10}
        print(f"  {l}: {b[0] + sum(b[i + 1] * v[c] for i, c in enumerate(cols)):+.1f}")
    # the number the site really shows for a veteran: preseason path + 0.7 x (corrected DELCO - path) (asset_value_v2.py). Held-out paths exist for some seasons.
    E = pd.read_pickle(D / "_engine_blend_rows.pkl")
    E = E[E.h == 1]
    path = {(p, o + 1): 0.75 * r_ + 0.25 * a_ for p, o, r_, a_ in zip(E.PLAYER_ID, E.origin, E.B_ridge, E.A_kalman)}
    P["path"] = [path.get((p, int(y[:4])), np.nan) for p, y in zip(P.pid, P.season)]
    V = P.dropna(subset=["path"]).copy()
    V["miss"] = V.rest + V.base - (V.path + 0.7 * (V.base - V.path))
    print(f"\nON THE SHOWN NUMBER (seasons {V.season.min()}..{V.season.max()})")
    for lab, S in (("real trades", V[V.trade]), ("all moves", V)):
        for k in (0, 1, 3, 5, 8, 12, 20):
            t = S[S.k == k]
            i = a[t.index]
            e0, e1 = t.miss.to_numpy() ** 2, (t.miss - i).to_numpy() ** 2
            bs = [np.sqrt(e1[q].mean()) - np.sqrt(e0[q].mean()) for q in (rng.integers(0, len(t), len(t)) for _ in range(1000))]
            print(f"  {lab:12} after {k:2}: n={len(t):3} miss {np.sqrt(e0.mean()):.2f} -> {np.sqrt(e1.mean()):.2f} (change 95% {np.percentile(bs, 2.5):+.2f}..{np.percentile(bs, 97.5):+.2f}), 0.7 size {((t.miss - .7 * i) ** 2).mean() ** .5:.2f}, lean {t.miss.mean():+.2f} -> {(t.miss - i).mean():+.2f}")
    short_f = "trade_direction_rows_5.pkl"          # players with 5-19 games before the move (hurt early, or an early trade): never fit
    if (D / short_f).exists():
        Q = panel(short_f)
        Q["lv"], Q["d_wr"] = (Q.lvl - 30) / 10, Q.d_wr.clip(-.4, .4)
        for lab, S in (("5-19 games before, all", Q), ("  of those, real trades", Q[Q.trade])):
            for k in (0, 3, 8):
                t = S[S.k == k]
                i = predict(T, t, cols, h)[0]
                print(f"  {lab:24} after {k:2}: n={len(t):3} rest {(t.rest ** 2).mean() ** .5:.2f} -> {((t.rest - i) ** 2).mean() ** .5:.2f}, lean {t.rest.mean():+.2f} -> {(t.rest - i).mean():+.2f}")
    if "--save" in sys.argv:
        json.dump({"note": "trade_adjust_study.py (2026-12-23): points a game added to this season's projection after an in-season trade = (const + d_wr * change in team win rate + lv * (level - 30) / 10), halved every half_life games with the new team",
                   "const": round(b[0], 3), "d_wr": round(b[1], 3), "lv": round(b[2], 3) if len(b) > 2 else 0.0, "half_life": h, "d_wr_max": 0.4, "cap": CAP, "min_level": 18.0, "n": int((T.k == 0).sum())},
                  open(R / "trade_adjust_model.json", "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()
