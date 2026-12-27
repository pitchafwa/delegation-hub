"""Follow-up to next_season_path_validate.py: why the fix failed at h4 (league-wide drift in the constant?), how strongly to apply it by horizon, and an age term for THIS season (h1).
Forward only: each season is predicted from outcomes already finished. Run after next_season_path_validate.py."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.stdout.reconfigure(encoding="utf-8"); D = Path(__file__).resolve().parent / "data"
R = pd.read_pickle(D / "_next_season_validate_rows.pkl"); R = R[(R.path >= 18) | (R.Sc >= 18)]; R = R[(R.h == 1) | (R.n >= 20)].reset_index(drop=True)
w = np.select([R.h == 1, R.h == 2, R.h == 3], [.7, np.interp(R.N, [2, 5, 20], [.4, .4, .5]), np.interp(R.N, [2, 3, 20], [.2, .3, .4])], .7*np.interp(R.N, [2, 3, 20], [.2, .3, .4]))
R["cur"] = R.path + w*(np.where(R.h == 1, R.Sc, R.S)-R.path)
rm = lambda e: float(np.sqrt((e**2).mean()))
def F(d, k):
    g = (d.Sc-d.path).to_numpy(); s = (d.N/(d.N+25)).to_numpy(); yg = np.clip(25-d.age, 0, 6).to_numpy(); old = np.clip(d.age-29, 0, 8).to_numpy(); o = np.ones(len(d))
    return {"const": np.c_[o, g, g*s, yg, old], "noconst": np.c_[g, g*s, yg, old], "yearfx": np.c_[g, g*s, yg, old], "ageonly": np.c_[yg, old]}[k]
def fit(tr, k):
    x = F(tr, k); y = (tr.y-(tr.cur if k == "ageonly" else tr.path)).to_numpy()
    if k in ("yearfx", "ageonly"):                                   # season averages removed: a league-wide rise is not read as a player effect
        c = tr.t.to_numpy(); x = x - pd.DataFrame(x).groupby(c).transform("mean").to_numpy(); y = y - pd.Series(y).groupby(c).transform("mean").to_numpy()
    return np.linalg.lstsq(x, y, rcond=None)[0]
def boot(d, a, b):
    g = pd.DataFrame({"p": d.pid, "x": (d.y-d[a])**2, "z": (d.y-d[b])**2}).groupby("p").agg(["sum", "size"]).to_numpy()[:, [0, 2, 1]]; r = np.random.default_rng(1); v = []
    for _ in range(1000): s = g[r.integers(0, len(g), len(g))].sum(0); v.append(np.sqrt(s[0]/s[2])-np.sqrt(s[1]/s[2]))
    return np.percentile(v, [2.5, 97.5]).round(2)
K = ["const", "noconst", "yearfx", "ageonly"]; live = {}
u = pd.read_csv(D / "unified_paths.csv").set_index("PLAYER_ID")
for h, d in R.groupby("h"):
    d = d.copy()
    for t in sorted(d.t.unique()):
        tr, te = d[d.t+h-1 < t], d[d.t == t]
        if tr.t.nunique() < 2: continue
        for k in K: d.loc[te.index, k] = (te.cur if k == "ageonly" else te.path) + F(te, k) @ fit(tr, k)
    full = {k: fit(d, k) for k in K}; d = d.dropna(subset=K); live[h] = full
    print(f"\nh{h} n={len(d)} seasons {d.t.min()}-{d.t.max()} cur {rm(d.y-d.cur):.3f} league-wide miss {np.mean(d.y-d.cur):+.2f}")
    for k in K:
        b = [f"{a:.2f}:{rm(d.y-(d.cur+a*(d[k]-d.cur))):.3f}" for a in (.25, .5, .75, 1)]; v = d[(d.cur >= 38) | (d[k] >= 38)]
        q = d[(d.age < 24.5)]; q2 = q[q.Sc >= 38]; o = d[d.age >= 30]
        print(f"  {k:8s} strength {' '.join(b)} | gain {boot(d, 'cur', k)} seasons {sum(rm(z.y-z.cur) > rm(z.y-z[k]) for _, z in d.groupby('t'))}/{d.t.nunique()} | 38+ {rm(v.y-v.cur):.2f}->{rm(v.y-v[k]):.2f} | miss <=24 {np.mean(q.y-q.cur):+.1f}->{np.mean(q.y-q[k]):+.1f}, <=24&38+ {np.mean(q2.y-q2.cur):+.1f}->{np.mean(q2.y-q2[k]):+.1f}, 30+ {np.mean(o.y-o.cur):+.1f}->{np.mean(o.y-o[k]):+.1f} | {full[k].round(2)}")
print("\nFLAGG by candidate")
for h, w_ in ((1, .7), (2, .5), (3, .4), (4, .28)):
    e = u.loc[1642843, f"E{h}"]; tg = 69.3 if h == 1 else 64.0; p = (e-w_*tg)/(1-w_); q = pd.DataFrame(dict(path=[p], S=[64.0], Sc=[69.3], N=[29], age=[20.0]))
    print(f"  h{h} live {e:.1f} " + " ".join(f"{k} {(e if k == 'ageonly' else p)+(F(q, k) @ live[h][k])[0]:.1f}" for k in K))
