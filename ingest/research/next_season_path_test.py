"""Do later seasons on the career path react enough to THIS season? (2026-12-27, Tommy re Cooper Flagg: 65 this season, then 61, 62, 62, 63.)
Replays seasons 2020-21 to 2024-25: held-out preseason path (data/_engine_blend_rows.pkl) + the live in-season rule after N games, judged on points per game
in the next season (h=2) and the one after (h=3). Riser coefficients: F3_train (fit on 2011-21).
Run from ingest/:  .venv/Scripts/python research/next_season_path_test.py
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.stdout.reconfigure(encoding="utf-8")
D = Path(__file__).resolve().parent / "data"
RM = json.load(open(D / "delco_riser_model.json")); CO = RM["models"]["F3_train"]; LABS = ["3-5", "8-12", "16-20", "25-50"]
C = ["PTS", "REB", "AST", "STL", "BLK", "TOV", "FG3M", "FTM", "FTA"]
g = pd.read_csv(D / "game_logs_unified.csv", usecols=["PLAYER_ID", "GAME_DATE", "MIN"] + C)
g = g[g.MIN > 0]
g["fp"] = g.PTS + 1.5*g.REB + 2*g.AST + 3*g.STL + 3*g.BLK + g.FG3M + 2*g.FTM - g.FTA - g.TOV
g["GAME_DATE"] = pd.to_datetime(g.GAME_DATE).dt.normalize()
k = pd.read_csv(D / "delco_pregame_all.csv.gz", usecols=["PLAYER_ID", "GAME_DATE", "SEASON", "MIN", "after", "afterMIN", "career"])
k = k[k.MIN > 0]; k["GAME_DATE"] = pd.to_datetime(k.GAME_DATE).dt.normalize()
m = k.merge(g[["PLAYER_ID", "GAME_DATE", "fp"]], on=["PLAYER_ID", "GAME_DATE"]).sort_values(["PLAYER_ID", "GAME_DATE"])
m["yr"] = m.SEASON.str[:4].astype(int)
act = m.groupby(["PLAYER_ID", "yr"]).fp.agg(["mean", "size"])
E = pd.read_pickle(D / "_engine_blend_rows.pkl"); print(E.columns.tolist(), sorted(E.origin.unique()), sorted(E.h.unique()))
age = E.drop_duplicates(["PLAYER_ID", "origin"]).set_index(["PLAYER_ID", "origin"])["AGE"] if "AGE" in E else None
if age is None:
    p = pd.read_csv(D / "breakout_panel_ctx2.csv", usecols=["PLAYER_ID", "yr", "AGE"]); age = p.drop_duplicates(["PLAYER_ID", "yr"]).set_index(["PLAYER_ID", "yr"])["AGE"]
P = E.pivot_table(index=["PLAYER_ID", "origin"], columns="h", values=["A_kalman", "B_ridge"])
rows = []
for (pid, t), x in m[m.yr >= 2016].groupby(["PLAYER_ID", "yr"], sort=False):
    if (pid, t-1) not in P.index: continue
    r = P.loc[(pid, t-1)]; f, mn, af, am, ca = (x[c].to_numpy(float) for c in ("fp", "MIN", "after", "afterMIN", "career"))
    for N in (10, 20, 30, 40, 55):
        if len(f) < N: continue
        st = next(i for i, (lo, hi) in enumerate(RM["stages"]) if lo <= N <= hi); c = CO[LABS[st]]; a = af[N-1]
        adj = c[0] + c[1]*(f[:N].mean()-a) + c[2]*(f[N-10:N].mean()-f[:N].mean()) + c[3]*(mn[:N].mean()-am[N-1]) + c[4]*(mn[N-5:N].mean()-mn[:N].mean())
        for h in (2, 3):
            A, B = r.get(("A_kalman", h), np.nan), r.get(("B_ridge", h), np.nan)
            if np.isnan(A) or np.isnan(B) or (pid, t+h-1) not in act.index: continue
            y, n = act.loc[(pid, t+h-1)]
            if n < 20: continue
            kal = A + ca[N-1] - r[("A_kalman", 1)]            # the live Kalman half already carries this season's games
            rows.append(dict(pid=pid, t=t, N=N, h=h, age=age.get((pid, t-1), np.nan)+1, path=.5*B+.5*kal, S=a, Sc=a+adj, avg=f[:N].mean(), prev=act["mean"].get((pid, t-1), np.nan), y=y))
R = pd.DataFrame(rows).dropna(); R.to_pickle(D / "_next_season_path_rows.pkl")
w = {2: lambda N: np.interp(N, [2, 5, 20], [.4, .4, .5]), 3: lambda N: np.interp(N, [2, 3, 20], [.2, .3, .4])}
R["cur"] = [p + w[h](N)*(s-p) for p, h, N, s in zip(R.path, R.h, R.N, R.S)]
rm = lambda e: float(np.sqrt((e**2).mean()))
def X(d):
    yg = np.clip(25-d.age, 0, 6); old = np.clip(d.age-29, 0, 8); gap = d.Sc-d.path
    return {"level": np.c_[np.ones(len(d)), gap], "level+age": np.c_[np.ones(len(d)), gap, yg, old], "level+age x gap": np.c_[np.ones(len(d)), gap, yg, old, gap*yg]}
res = {}
for (h, N), d in R.groupby(["h", "N"]):
    pr = {n: pd.Series(index=d.index, dtype=float) for n in X(d)}
    for t in d.t.unique():                                     # leave one season out
        tr, te = d[d.t != t], d[d.t == t]
        for n in pr:
            b = np.linalg.lstsq(X(tr)[n], tr.y-tr.path, rcond=None)[0]; pr[n][te.index] = te.path + X(te)[n] @ b
    for n in pr: R.loc[d.index, n] = pr[n]
    b = np.linalg.lstsq(X(d)["level+age x gap"], d.y-d.path, rcond=None)[0]; b1 = np.linalg.lstsq(X(d)["level"], d.y-d.path, rcond=None)[0]
    print(f"h{h} N{N} n={len(d)} rmse cur {rm(d.y-d.cur):.2f} | corrected DELCO alone {rm(d.y-d.Sc):.2f} | " + " | ".join(f"{n} {rm(d.y-pr[n]):.2f}" for n in pr) + f" | w={b1[1]:.2f} full={b.round(2)}")
M = ["cur", "Sc", "level", "level+age", "level+age x gap"]
def show(q, lab):
    print("\n" + lab + "  (mean actual minus forecast; + = we were too low)")
    for h in (2, 3):
        for N in (20, 30, 40):
            d = R[q & (R.h == h) & (R.N == N)]
            if len(d) >= 5: print(f" h{h} N{N} n={len(d):4d} actual {d.y.mean():.1f} avg-so-far {d.avg.mean():.1f} | " + "  ".join(f"{c} {np.mean(d.y-d[c]):+.2f}/{rm(d.y-d[c]):.2f}" for c in M))
up = R.avg-R.path
show(R.age < 22.5, "age<=22"); show((R.age < 22.5) & (up >= 6), "age<=22, averaging 6+ above path"); show((R.age < 24.5) & (R.avg >= 40), "age<=24 averaging 40+")
show((R.age < 24.5) & (up >= 6) & (R.avg >= 38), "age<=24, 6+ above path, 38+"); show((R.age >= 25) & (R.age < 30) & (up >= 6), "25-29, 6+ above path"); show((R.age >= 30) & (up >= 6), "30+, 6+ above path")
show(up <= -6, "6+ below path")
nm = k.PLAYER_ID; names = pd.read_csv(D / "delco_pregame_all.csv.gz", usecols=["PLAYER_ID", "PLAYER_NAME"]).drop_duplicates("PLAYER_ID").set_index("PLAYER_ID").PLAYER_NAME
d = R[(R.N == 30) & (R.h == 2) & (R.age < 23.5) & (R.avg >= 42)].copy(); d["who"] = d.pid.map(names)
print(d.sort_values("avg", ascending=False)[["who", "t", "age", "prev", "avg", "path", "S", "Sc", "cur", "level+age", "y"]].round(1).to_string())

# season by season, and what the fits say for one live player (Flagg, 29 games, 2026-12-26: path before the in-season move backed out of unified_paths)
print("\nN30 by season, rmse current -> level+age, and players <=24 averaging 40+: average miss")
for h in (2, 3):
    for t, d in R[(R.N == 30) & (R.h == h)].groupby("t"):
        q = d[(d.age < 24.5) & (d.avg >= 40)]
        print(f" h{h} {t}: {rm(d.y-d.cur):.2f} -> {rm(d.y-d['level+age']):.2f} (n={len(d)}) | young {len(q)}: {np.mean(q.y-q.cur):+.1f} -> {np.mean(q.y-q['level+age']):+.1f}")
u = pd.read_csv(D / "unified_paths.csv").set_index("PLAYER_ID"); T = pd.read_csv(D / "current_player_trajectories.csv").set_index("PLAYER_ID")
last = pd.read_csv(D / "delco_pregame_all.csv.gz", usecols=["PLAYER_ID", "GAME_DATE", "after"]).sort_values("GAME_DATE").groupby("PLAYER_ID").after.last()
pid = 1642843; S = last[pid]; Sc = S + T.riser_adj[pid]
for h, wt in ((2, .5), (3, .4)):
    p = (u.loc[pid, f"E{h}"] - wt*S)/(1-wt); d = R[(R.N == 30) & (R.h == h)]; one = pd.DataFrame({"Sc": [Sc], "path": [p], "age": [20.0]})
    print(f"Flagg h{h}: live {u.loc[pid, f'E{h}']:.1f} path {p:.1f} S {S} Sc {Sc:.1f} | " + "  ".join(f"{n} {p + (X(one)[n] @ np.linalg.lstsq(X(d)[n], d.y-d.path, rcond=None)[0])[0]:.1f}" for n in X(one)))
