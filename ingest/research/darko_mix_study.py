"""Do the two fixes proposed on 2026-12-14 hold together? DARKO mixed into next-few-days DELCO, and the free agents' flat markdown (2026-12-22, Tommy approved both).
Fit on the earlier 60% of dates, judged on the later 40%. Horizons: tonight (no DFF number), next 3 games, games 4-6. Free agents also as the plan meets them:
the best few per day by our number (a pick is made because it looks good).    python research/darko_mix_study.py"""
import re
from pathlib import Path
import numpy as np
import pandas as pd
R = Path(__file__).resolve().parent
src = (R / "blend_study.py").read_text(encoding="utf-8").split("# ---------------- Q1 tonight")[0]
exec(compile(src, str(R / "blend_study.py"), "exec"))
log = log[log.date >= "2026-11-09"].copy()
for c in ("st", "is_fa", "model"):
    log[c] = pd.to_numeric(log[c], errors="coerce")
later = {k: (g["day"].to_numpy(), g["fp"].to_numpy(float)) for k, g in games.groupby("key")}


def ahead(d, k, a, b):
    if k not in later:
        return np.nan
    f = later[k][1][later[k][0] > d]
    return float(f[a:b].mean()) if len(f) >= b else np.nan


log["n3"] = [ahead(d, k, 0, 3) for d, k in zip(log.date, log.key)]
log["n6"] = [ahead(d, k, 3, 6) for d, k in zip(log.date, log.key)]
W = [0, .2, .3, .4, .5, .6, .7, .8, 1]
F = [0, 1, 2, 2.5, 3, 4, 5]


def mark(v, flat):
    return np.minimum(v - flat, 22 + .6 * (v - 22))


def se(a, b, g):
    d = pd.DataFrame({"d": a - b, "g": g}).groupby("g").d.agg(["sum", "count"]).to_numpy()
    i = np.random.default_rng(0).integers(0, len(d), (1000, len(d)))
    return (d[i, 0].sum(1) / d[i, 1].sum(1)).std()


for lab, y, only in (("TONIGHT, no DFF", "actual", True), ("TONIGHT, all", "actual", False), ("NEXT 3", "n3", False), ("GAMES 4-6", "n6", False)):
    q = log.dropna(subset=[y, "st", "darko", "is_fa"])
    if only:
        q = q[q.dff.isna()]
    ds = sorted(q.date.unique()); cut = ds[int(len(ds) * .6)]
    a, b = q[q.date < cut], q[q.date >= cut]
    print(f"\n{lab}: fit n={len(a)}, later n={len(b)} from {cut}")
    e = lambda d, w: ((1 - w) * d.st + w * d.darko - d[y]).to_numpy()
    print("  share    " + " ".join(f"{w:6}" for w in W))
    for nm, d in (("fit", a), ("later", b), ("later rostered", b[b.is_fa == 0]), ("later FA", b[b.is_fa == 1])):
        print(f"  {nm:15}" + " ".join(f"{np.abs(e(d, w)).mean():5.2f}({e(d, w).mean():+.1f})" for w in W))
    print(f"  0.5 vs 0, later: {np.abs(e(b, .5)).mean() - np.abs(e(b, 0)).mean():+.2f} (se {se(np.abs(e(b, .5)), np.abs(e(b, 0)), b.key.to_numpy()):.2f})")
    for w in (0, .5, .6):
        for nm, d in (("fit", a), ("later", b)):
            f = d[d.is_fa == 1].copy(); f["v"] = (1 - w) * f.st + w * f.darko
            for grp, g in (("all FA", f), ("top 10/day", f[f.groupby("date").v.rank(ascending=False) <= 10])):
                print(f"  FA mix {w} {nm:5} {grp:10} n={len(g):4} raw bias {(g.v - g[y]).mean():+.1f} | markdown -> miss(bias): " + " ".join(f"{m}:{np.abs(mark(g.v, m) - g[y]).mean():.2f}({(mark(g.v, m) - g[y]).mean():+.1f})" for m in F))
