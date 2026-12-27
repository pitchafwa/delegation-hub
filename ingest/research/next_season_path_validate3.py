"""Final form of the age-aware update (2026-12-27): triple-double bonus added to the in-season target, and stars 35+ handled so they are not cut too far. Forward only.
Writes data/career_age_fix.json (asset_value_v2.py YOUNG_FIX). Run after next_season_path_validate.py."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.stdout.reconfigure(encoding="utf-8"); D = Path(__file__).resolve().parent / "data"
R = pd.read_pickle(D / "_next_season_validate_rows.pkl"); R = R[((R.path >= 18) | (R.Sc >= 18)) & ((R.h == 1) | (R.n >= 20)) & (R.h <= 3)]
i = pd.read_csv(D / "kalman_input.csv", usecols=["PLAYER_ID", "SEASON", "GAME_DATE", "MIN", "TD3"]); i = i[i.MIN > 0].sort_values(["PLAYER_ID", "GAME_DATE"]); i["t"] = i.SEASON.str[:4].astype(int)
g = i.groupby(["PLAYER_ID", "t"]); i["N"] = g.cumcount()+1; i["td"] = 3*g.TD3.cumsum()/i.N
R = R.merge(i[["PLAYER_ID", "t", "N", "td"]].rename(columns={"PLAYER_ID": "pid"}), on=["pid", "t", "N"]); R["T"] = R.Sc+R.td
rm = lambda e: float(np.sqrt((e**2).mean()))
def F(d, cap):
    q = (d["T"]-d.path).to_numpy(); return np.c_[q, q*(d.N/(d.N+25)), np.clip(25-d.age, 0, 6), np.clip(d.age-29, 0, cap)]
def keep(d): return (np.clip((d["T"]-34)/4, 0, 1)*np.clip(d.age-34, 0, 1)).to_numpy()      # 1 = star 35+: keep the old rule
out = {}
for h, d in R.groupby("h"):
    d = d.copy(); w = {1: .7+0*d.N, 2: np.interp(d.N, [2, 5, 20], [.4, .4, .5]), 3: np.interp(d.N, [2, 3, 20], [.2, .3, .4])}[h]; st = .5 if h == 3 else 1
    d["cur"] = d.path+w*((d.Sc if h == 1 else d.S)-d.path)
    for cap in (8, 5, 3):
        X = F(d, cap)
        for t in sorted(d.t.unique()):
            tr, te = (d.t+h-1 < t).to_numpy(), (d.t == t).to_numpy()
            if d.t[tr].nunique() < 2: continue
            d.loc[te, f"cap{cap}"] = (1-st)*d.cur[te]+st*(d.path[te]+X[te] @ np.linalg.lstsq(X[tr], (d.y-d.path)[tr], rcond=None)[0])
    k = keep(d) if h > 1 else 0*keep(d); d["cap8+keep"] = k*d.cur+(1-k)*d.cap8; out[str(h)] = {"coef": [round(float(x), 4) for x in np.linalg.lstsq(F(d, 8), d.y-d.path, rcond=None)[0]], "strength": st}
    d = d.dropna(); C = ["cur", "cap8", "cap5", "cap3", "cap8+keep"]
    print(f"h{h} " + " ".join(f"{c} {rm(d.y-d[c]):.3f}" for c in C) + f" | cap8+keep better {sum(rm(z.y-z.cur) > rm(z.y-z['cap8+keep']) for _, z in d.groupby('t'))}/{d.t.nunique()}")
    for lab, q in (("35+ & 38+", d[(d.age >= 34.6) & (d["T"] >= 38)]), ("35+ & <38", d[(d.age >= 34.6) & (d["T"] < 38)]), ("30-34 & 38+", d[d.age.between(29.6, 34.5) & (d["T"] >= 38)])):
        print(f"   {lab} n={len(q)}/{q.pid.nunique()}: " + "  ".join(f"{c} {np.mean(q.y-q[c]):+.1f}/{rm(q.y-q[c]):.2f}" for c in C))
json.dump({"note": "next_season_path_validate3.py: move from path = gap*(a + b*N/(N+25)) + c*clip(25-age,0,6) + d*clip(age-29,0,8); gap = corrected DELCO + triple-double bonus - path. strength mixes with the old rule. Stars 35+ keep the old rule for later seasons.", "h": out}, open(D / "career_age_fix.json", "w"), indent=1)
