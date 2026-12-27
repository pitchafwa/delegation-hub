"""Stress test of the later-season fix (next_season_path_test.py, 2026-12-27). Rebuilds walk-forward keeper paths for in-season years 2014-15 on
(engine_blend_test.py's method, wider origins), h = 2, 3, 4 (one, two, three seasons after the current one), fits candidates ONLY on outcomes known before each test season.
Run from ingest/:  .venv/Scripts/python research/next_season_path_validate.py [--rebuild]
"""
import json, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
warnings.filterwarnings("ignore"); sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parent; D = ROOT / "data"; REB = "--rebuild" in sys.argv; OUT = D / "_next_season_validate_rows.pkl"
if REB or not OUT.exists():
    sys.argv = ["x"]
    src = open(ROOT / "engine_blend_test.py", encoding="utf-8").read()
    src = src.replace('test = R[(R["origin"] + R["h"] > TRAIN_MAXT) & (R["origin"] >= 2016)].copy()', 'test = R[R["origin"] >= 2013].copy()')
    src = src.replace('    recs.append(', '    if len(tr) < 200 or not len(tt): continue\n    recs.append(') if False else src
    a, b = src.split("for (oy, h), grp in K.groupby([\"origin\", \"h\"]):")
    b = b.replace("    te = POOL[POOL[\"yr\"] == oy]", "    if len(tr) < 200: continue\n    te = POOL[POOL[\"yr\"] == oy]", 1).split("E[\"exp_rel\"]")[0]
    a = a.replace("np.where(gp >= 20, f, np.nan)", "np.where(gp >= 20, f, np.nan)")
    b = b.replace('.dropna(subset=["y", "A_kalman", "B_ridge"])', "")
    exec(a + "for (oy, h), grp in K.groupby([\"origin\", \"h\"]):" + b)
    P = E.pivot_table(index=["PLAYER_ID", "origin"], columns="h", values=["A_kalman", "B_ridge", "age"])
    RM = json.load(open(D / "delco_riser_model.json")); CO = RM["models"]["F3_train"]; LABS = ["3-5", "8-12", "16-20", "25-50"]
    k = pd.read_csv(D / "delco_pregame_all.csv.gz", usecols=["PLAYER_ID", "PLAYER_NAME", "GAME_DATE", "SEASON", "MIN", "after", "afterMIN", "career"]); k = k[k.MIN > 0]
    k["GAME_DATE"] = pd.to_datetime(k.GAME_DATE).dt.normalize()
    i = pd.read_csv(D / "kalman_input.csv", usecols=["PLAYER_ID", "GAME_DATE", "PTS", "REB", "AST", "STL", "BLK", "TOV", "FG3M", "FTM", "FTA", "TD3"]); i["GAME_DATE"] = pd.to_datetime(i.GAME_DATE).dt.normalize()
    i["fp"] = i.PTS + 1.5*i.REB + 2*i.AST + 3*i.STL + 3*i.BLK + i.FG3M + 2*i.FTM - i.FTA - i.TOV + 3*i.TD3
    m = k.merge(i[["PLAYER_ID", "GAME_DATE", "fp", "TD3"]], on=["PLAYER_ID", "GAME_DATE"]).drop_duplicates(["PLAYER_ID", "GAME_DATE"]).sort_values(["PLAYER_ID", "GAME_DATE"]); m["yr"] = m.SEASON.str[:4].astype(int)
    act = m.groupby(["PLAYER_ID", "yr"]).fp.agg(["mean", "size"]); act.to_pickle(D / "_nsv_act.pkl"); AC = act.to_dict("index"); rows = []
    for (pid, t), x in m[(m.yr >= 2014) & (m.yr <= 2025)].groupby(["PLAYER_ID", "yr"], sort=False):
        if (pid, t-1) not in P.index: continue
        r = P.loc[(pid, t-1)]; f, mn, af, am, ca, td = (x[c].to_numpy(float) for c in ("fp", "MIN", "after", "afterMIN", "career", "TD3"))
        for N in (5, 10, 20, 30, 40, 55, 70):
            if len(f) < N: continue
            c = CO[LABS[next(j for j, (lo, hi) in enumerate(RM["stages"]) if lo <= N <= hi)]]; a = af[N-1]; f0 = f - 3*td
            adj = c[0] + c[1]*(f0[:N].mean()-a) + c[2]*(f0[max(0,N-10):N].mean()-f0[:N].mean()) + c[3]*(mn[:N].mean()-am[N-1]) + c[4]*(mn[N-5:N].mean()-mn[:N].mean())
            for h in (1, 2, 3, 4):
                A, B = r.get(("A_kalman", h), np.nan), r.get(("B_ridge", h), np.nan); 
                if np.isnan(A) or np.isnan(B): continue
                if h == 1:
                    if len(f)-N < 10: continue
                    y, n, path = f[N:].mean(), len(f)-N, .75*B+.25*A
                else:
                    q = AC.get((pid, t+h-1))
                    if q is None or t+h-1 > 2025: continue
                    y, n = q["mean"], q["size"]; A1 = r.get(("A_kalman", 1), np.nan); path = .5*B+.5*(A + (ca[N-1]-A1 if not np.isnan(A1) else 0))
                rows.append(dict(pid=pid, who=x.PLAYER_NAME.iloc[0], t=t, N=N, h=h, age=r[("age", h)], path=path, S=a, Sc=a+adj, avg=f[:N].mean(), y=y, n=n))
    pd.DataFrame(rows).to_pickle(OUT)
R0 = pd.read_pickle(OUT); R0 = R0[(R0.path >= 18) | (R0.Sc >= 18)]
print("rows", len(R0), "seasons", sorted(R0.t.unique())); print(R0[R0.N == 30].groupby(["h", "t"]).size().unstack().to_string())
wt = {1: lambda N: .7+0*N, 2: lambda N: np.interp(N, [2, 5, 20], [.4, .4, .5]), 3: lambda N: np.interp(N, [2, 3, 20], [.2, .3, .4]), 4: lambda N: .7*np.interp(N, [2, 3, 20], [.2, .3, .4])}
R0["cur"] = np.concatenate([(d.path + wt[h](d.N.to_numpy())*((d.Sc if h == 1 else d.S)-d.path)).to_numpy() for h, d in R0.groupby("h")])[np.argsort(np.concatenate([d.index.to_numpy() for h, d in R0.groupby("h")]))] if R0.index.is_monotonic_increasing else np.nan
rm = lambda e: float(np.sqrt((e**2).mean()))
def X(d):
    o = np.ones(len(d)); gap = (d.Sc-d.path).to_numpy(); gS = (d.S-d.path).to_numpy(); s = (d.N/(d.N+25)).to_numpy(); yg = np.clip(25-d.age, 0, 6).to_numpy(); old = np.clip(d.age-29, 0, 8).to_numpy(); lv = ((d.path+d.Sc)/2-35).to_numpy()/10
    return {"no age": np.c_[o, gap, gap*s], "AGE FIX": np.c_[o, gap, gap*s, yg, old], "old DELCO+age": np.c_[o, gS, gS*s, yg, old], "+age x gap": np.c_[o, gap, gap*s, yg, old, gap*yg], "+level": np.c_[o, gap, gap*s, yg, old, lv, lv*yg], "+up/down": np.c_[o, gap, gap*s, yg, old, np.maximum(gap, 0)]}
M = list(X(R0.head(2)))
def boot(d, a, b, B=1000):
    g = pd.DataFrame({"p": d.pid, "x": (d.y-d[a])**2, "z": (d.y-d[b])**2}).groupby("p").agg(x=("x", "sum"), z=("z", "sum"), n=("x", "size")).to_numpy(); rg = np.random.default_rng(1); v = []
    for _ in range(B):
        s = g[rg.integers(0, len(g), len(g))].sum(0); v.append(np.sqrt(s[0]/s[2])-np.sqrt(s[1]/s[2]))
    return np.percentile(v, [2.5, 97.5])
fits = {}; R = []
for h, d in R0[R0.h >= 2].groupby("h"):
    d = d[d.n >= 20].copy()
    for t in sorted(d.t.unique()):
        tr, te = d[d.t+h-1 < t], d[d.t == t]                     # outcomes already finished before season t
        if tr.t.nunique() < 2: continue
        for n in M: d.loc[te.index, n] = te.path + X(te)[n] @ np.linalg.lstsq(X(tr)[n], tr.y-tr.path, rcond=None)[0]
    fits[h] = {n: np.linalg.lstsq(X(d)[n], d.y-d.path, rcond=None)[0] for n in M}; R.append(d.dropna())
R = pd.concat(R)
print("\n1) FORWARD TEST: fit only on earlier seasons. Typical miss (RMSE)")
for h, d in R.groupby("h"):
    lo, hi = boot(d, "cur", "AGE FIX"); w = [rm(q.y-q.cur) > rm(q.y-q["AGE FIX"]) for _, q in d.groupby("t")]
    print(f"h{h} n={len(d)} players {d.pid.nunique()} t {d.t.min()}-{d.t.max()} | cur {rm(d.y-d.cur):.3f} | " + " ".join(f"{n} {rm(d.y-d[n]):.3f}" for n in M) + f" | AGE FIX gain 95% [{lo:+.2f},{hi:+.2f}] seasons better {sum(w)}/{len(w)}")
    v = d[(d.cur >= 38) | (d["AGE FIX"] >= 38)]; q = d[d.t >= 2021]
    lo, hi = boot(v, "cur", "AGE FIX"); print(f"     keeper-level (38+) n={len(v)} cur {rm(v.y-v.cur):.3f} " + " ".join(f"{n} {rm(v.y-v[n]):.3f}" for n in M) + f" gain 95% [{lo:+.2f},{hi:+.2f}]" + (f" | t>=2021 cur {rm(q.y-q.cur):.3f} fix {rm(q.y-q['AGE FIX']):.3f}" if len(q) else ""))
    print("     by N: " + "  ".join(f"{N}: {rm(q.y-q.cur):.2f}->{rm(q.y-q['AGE FIX']):.2f}" for N, q in d.groupby("N")) + "  coefs " + str(fits[h]["AGE FIX"].round(2)))
print("\n2) AVERAGE MISS by group at 30 games (+ = we were too low): current -> AGE FIX")
R["ag"] = pd.cut(R.age, [17, 21.5, 24.5, 28.5, 31.5, 45], labels=["<=21", "22-24", "25-28", "29-31", "32+"]); R["lv"] = pd.cut((R.path+R.Sc)/2, [0, 28, 38, 100], labels=["<28", "28-38", "38+"]); R["mv"] = pd.cut(R.Sc-R.path, [-99, -4, 4, 99], labels=["down", "same", "up"])
z = R[R.N == 30]
for by in (["ag"], ["ag", "lv"], ["ag", "mv"]):
    for h in (2, 3, 4):
        print(f" h{h} " + " | ".join(f"{'/'.join(map(str, kk))} {len(q)}: {np.mean(q.y-q.cur):+.1f}->{np.mean(q.y-q['AGE FIX']):+.1f}" for kk, q in z[z.h == h].groupby(by, observed=True) if len(q) >= 12))
print("\n3) OTHER BLIND SPOTS: rest of THIS season (h1), 30 games, average miss of the live rule")
o = R0[(R0.h == 1) & (R0.N == 30)].copy(); o["ag"] = pd.cut(o.age, [17, 21.5, 24.5, 28.5, 31.5, 45], labels=["<=21", "22-24", "25-28", "29-31", "32+"]); o["lv"] = pd.cut(o.cur, [0, 28, 38, 48, 100], labels=["<28", "28-38", "38-48", "48+"]); o["mv"] = pd.cut(o.Sc-o.path, [-99, -4, 4, 99], labels=["down", "same", "up"])
for by in (["ag"], ["lv"], ["mv"], ["ag", "mv"]):
    print("  " + " | ".join(f"{'/'.join(map(str, kk))} {len(q)}: {np.mean(q.y-q.cur):+.1f}±{q.eval('y-cur').std()/len(q)**.5:.1f}" for kk, q in o.groupby(by, observed=True) if len(q) >= 12))
print("\n4) SURVIVORS: h2 with any 1+ games next season, bias at 30"); s = R0[(R0.h == 2) & (R0.N == 30)]; s = s.assign(fx=s.path + X(s)["AGE FIX"] @ fits[2]["AGE FIX"])
for lab, q in (("<=24", s[s.age < 24.5]), ("<=24 & 38+", s[(s.age < 24.5) & (s.Sc >= 38)]), ("30+", s[s.age >= 30])): print(f"  {lab} n={len(q)}: {np.mean(q.y-q.cur):+.2f} -> {np.mean(q.y-q.fx):+.2f}")
print("\n5) NO MODEL: every player 22 or younger averaging 50+ over his first 30 games since 2010-11 (rookies included): same season through 30, next season, two later")
act = pd.read_pickle(D / "_nsv_act.pkl"); kk = pd.read_csv(D / "kalman_input.csv", usecols=["PLAYER_ID", "PLAYER_NAME", "SEASON", "GAME_DATE", "AGE_AT_GAME", "MIN", "PTS", "REB", "AST", "STL", "BLK", "TOV", "FG3M", "FTM", "FTA", "TD3"]); kk = kk[kk.MIN > 0].sort_values(["PLAYER_ID", "GAME_DATE"])
kk["fp"] = kk.PTS + 1.5*kk.REB + 2*kk.AST + 3*kk.STL + 3*kk.BLK + kk.FG3M + 2*kk.FTM - kk.FTA - kk.TOV + 3*kk.TD3; kk["yr"] = kk.SEASON.str[:4].astype(int)
hd = kk.groupby(["PLAYER_ID", "yr"]).head(30).groupby(["PLAYER_ID", "yr"]).agg(who=("PLAYER_NAME", "first"), age=("AGE_AT_GAME", "last"), avg=("fp", "mean"), n=("fp", "size")).reset_index(); hd = hd[(hd.n == 30) & (hd.age < 23) & (hd.avg >= 50) & (hd.yr < 2026)]
G = lambda p, y: act["mean"].get((p, y), np.nan) if act["size"].get((p, y), 0) >= 20 else np.nan
for j in (1, 2, 3): hd[f"y{j}"] = [G(p, y+j) for p, y in zip(hd.PLAYER_ID, hd.yr)]
print(hd.sort_values("avg", ascending=False).drop(columns=["PLAYER_ID", "n"]).round(1).to_string(index=False)); print("  mean change vs first 30:", {j: (round((hd[f'y{j}']-hd.avg).mean(), 1), int(hd[f'y{j}'].notna().sum()), round(float((hd[f'y{j}'] >= hd.avg).mean()), 2)) for j in (1, 2, 3)})
print("\n6) FLAGG"); u = pd.read_csv(D / "unified_paths.csv").set_index("PLAYER_ID"); S, Sc = 64.0, 69.3
for h, w_ in ((2, .5), (3, .4), (4, .28)):
    p = (u.loc[1642843, f"E{h}"]-w_*S)/(1-w_); q = pd.DataFrame(dict(path=[p], S=[S], Sc=[Sc], N=[29], age=[20.0])); print(f"  h{h} live {u.loc[1642843, f'E{h}']:.1f} | " + "  ".join(f"{n} {p+(X(q)[n] @ fits[h][n])[0]:.1f}" for n in M))
