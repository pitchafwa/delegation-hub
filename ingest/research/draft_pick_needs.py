"""Does who is on the clock matter?  Adds to draft_pick_model.py's appeal: centers already on the team, how crowded his position group is, and the owner's past taste for young players.
Graded by how likely the real picks were (log-likelihood per pick) in drafts left out of the fit.  From ingest/:  python research/draft_pick_needs.py"""
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parent))
import draft_pick_model as M

T, seat = M.load()
base = M.SETS["ADP + ESPN total"]
old = pickle.load(open(M.D / "draft_replay.pkl", "rb"))
real = json.load(open(M.D / "draft_2027.json", encoding="utf-8"))
ab = {p["team"]: None for p in real}
h = pd.read_csv(M.D / "draft_history_2021_2026.csv")
h["yng"] = h.age - h.groupby("year").age.transform("mean")
id_of = dict(zip(h[h.year == 2026].abbrev, h[h.year == 2026].team))
grp = lambda s: "C" if "C" in s else ("G" if "G" in s else "F")
data = {}
for y, d in T.items():
    if y == 2027:
        import subprocess
        dd = M.snap("draft_data")
        kp = [(id_of.get(p["team"], p["team"]), grp((dd["players"].get(str(p["pid"])) or {}).get("slots") or [])) for p in real if p["keeper"]]
        order = [id_of.get(t, t) for t in seat[y]]
    else:
        kp = [(t, grp(old[y]["players"][q]["slots"])) for t, q, k, _ in old[y]["picks"] if k]
        order = seat[y]
    taste = h[(h.year < y) & ~h.keeper].groupby("team").yng.agg(["mean", "size"])
    taste = (taste["mean"] - taste["mean"].mean()) * taste["size"] / (taste["size"] + 10)          # against the average owner, short records pulled in
    g = d.slots.map(grp).to_numpy()
    X = M.mat(d, base)
    print(y, "ages known", round(d.age.notna().mean(), 2), "picked", round(d.age[d.pick.notna()].notna().mean(), 2))
    pk = d.pick.to_numpy(float)
    ros = {t: [z for a, z in kp if a == t] for t in set(order)}
    left = np.ones(len(d), bool)
    yg = np.clip((26 - d.age.fillna(26)) / 6, -1, 1).to_numpy()
    S = []
    for n, t in enumerate(order[:110], 1):
        w = np.where(pk == n)[0]
        if not len(w):
            continue
        r = ros[t]
        c, tot = r.count("C"), max(1, len(r))
        need = np.column_stack([(g == "C") * min(c, 4), np.array([r.count(z) for z in g]) / (tot + 3), -yg * np.nan_to_num(taste.get(t, 0.0)) / 2, yg])
        S.append((np.c_[X, need][left], int(np.sum(left[: w[0]]))))
        left[w[0]] = False
        ros[t] = r + [g[w[0]]]
    data[y] = S


def nll(b, Ss, cols, ridge=1.0):
    L, G = ridge * .5 * b @ b, ridge * b
    for S in Ss:
        for X, j in S:
            X = X[:, cols]
            u = X @ b
            e = np.exp(u - u.max())
            p = e / e.sum()
            L -= np.log(p[j])
            G = G - (X[j] - p @ X)
    return L, G


nb = len(base)
for nm, ex in (("no needs", []), ("+ centers", [0]), ("+ crowded position", [1]), ("+ youth, same for all", [3]), ("+ youth, by owner", [2, 3]), ("+ youth by owner, crowded", [1, 2, 3])):
    cols = list(range(nb)) + [nb + e for e in ex]
    r, bs = [], []
    for y in data:
        b = minimize(nll, np.zeros(len(cols)), args=([data[z] for z in data if z != y], cols), jac=True, method="L-BFGS-B").x
        r.append(-nll(b, [data[y]], cols, 0)[0] / len(data[y]))
        bs.append(b[nb:])
    print(f"{nm:28s} {np.mean(r):.4f}  " + " ".join(f"{x:.3f}" for x in r), "weights", np.round(bs, 2).tolist() if ex else "")
