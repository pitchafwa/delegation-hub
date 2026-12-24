"""Buy low: bounce back or real decline? (2026-12-24, Tommy.) The site's rule (season average 5+ under the DELCO the site shows, 5+ games) replayed on 2015-26 and this
season: a player's first label of a spell (14+ days since the last), then his next 20 games (10+) against that DELCO and that average. Then: what known that morning tells
the ones who came back from the ones who were really falling? Splits picked on 2015-22, checked on 2022-26, then this season. See grade_buy_low.py for the real labels.
Run from ingest/:  .venv/Scripts/python research/buy_low_study.py"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import watch_signs as WS                                    # noqa: E402
import json                                                 # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
D = Path(__file__).resolve().parent / "data"
C = ["pid", "gid", "season", "date", "min", "fp", "fg3m", "fg3a", "fgm", "fga", "ftm", "fta", "tov", "started", "delco", "delco_min", "gp_season", "days_since_prev"]
P = pd.read_parquet(D / "st_panel.parquet", columns=C).sort_values(["pid", "date", "gid"]).reset_index(drop=True)
P = P[P["min"] > 0].reset_index(drop=True)
P = WS.features(P)
P["sign"] = WS.score(P, json.load(open(Path(__file__).resolve().parent / "watch_signs_model.json", encoding="utf-8")))
s = P.groupby(["pid", "season"], sort=False)
P["n"] = s.cumcount() + 1
ex = lambda c: s[c].transform(lambda x: x.expanding().mean())
P["avg"], P["mavg"] = ex("fp"), ex("min")
P["gap"] = P["avg"] - P["site"]
ro = lambda c, k: s[c].transform(lambda x: x.rolling(k, min_periods=min(k, 5)).mean())
P["l5"], P["m5"] = ro("fp", 5), ro("min", 5)
P["open"], P["mopen"] = s["delco"].transform("first"), s["delco_min"].transform("first")
P["job_now"] = s["started"].transform(lambda x: x.astype(float).rolling(5, min_periods=3).mean())
P["job_was"] = P.groupby("pid")["started"].transform(lambda x: x.astype(float).shift(5).rolling(40, min_periods=10).mean())
f = np.column_stack([s["fp"].shift(-k) for k in range(1, 21)])
c = np.isfinite(f).sum(1)
P["fut"], P["nf"] = np.where(c >= 10, np.nansum(f, 1) / np.maximum(c, 1), np.nan), c
P["dl20"] = s["site"].shift(-10)
# why he is under, in points a game: minutes he is not getting, shots not falling (this season against his 60+ games before), the rest
rate = P["site"] / P["delco_min"].clip(lower=8)
P["w_min"] = (P["mavg"] - P["delco_min"]) * rate
P["m_vs_open"] = P["m5"] - P["mopen"]                      # minutes lately vs the minutes he was expected to get in October
P["m_trend"] = P["m5"] - P["mavg"]
P["_2m"], P["_2a"] = P.fgm - P.fg3m, P.fga - P.fg3a
g = P.groupby("pid", sort=False)
cum = {k: s[k].cumsum() for k in ("fg3m", "fg3a", "_2m", "_2a", "ftm", "fta")}
prior = {k: (g[k].cumsum() - cum[k]) for k in cum}
pct = lambda m, a, K, lg: (prior[m] + K * lg) / (prior[a] + K)
P["luck"] = (4 * (cum["fg3m"] - pct("fg3m", "fg3a", 250, .355) * cum["fg3a"]) + 2 * (cum["_2m"] - pct("_2m", "_2a", 300, .535) * cum["_2a"]) + 3 * (cum["ftm"] - pct("ftm", "fta", 120, .775) * cum["fta"])) / P["n"]
P["w_rest"] = P["gap"] - P["w_min"] - P["luck"]
L = P[(P.n >= 5) & (P.gap <= -5) & (P.season != "2019-20")].copy()
prev = L.groupby(["pid", "season"]).date.diff().dt.days
A = L[(prev.isna() | (prev > 14)) & L.fut.notna() & (L.site >= 20)].copy()
A["set"] = np.where(A.season <= "2021-22", "fit", np.where(A.season < "2026-27", "later", "new"))
A["vsd"], A["vsa"] = A.fut - A.site, A.fut - A.avg


def line(q, lab):
    o = []
    for t in ("fit", "later", "new"):
        x = q[q.set == t]
        o.append(f"{t}: n{len(x):5} vs avg {x.vsa.mean():+5.1f} vs DELCO {x.vsd.mean():+5.1f} reached {(x.vsd >= 0).mean():4.0%} 2+short {(x.vsd <= -2).mean():4.0%} no better {(x.vsa <= 0).mean():4.0%}" if len(x) >= 8 else f"{t}: n{len(x):5}")
    print(f"{lab:34}" + " | ".join(o))


line(A, "Buy low (DELCO 20+)")
N = P[(P.n >= 5) & (P.gap > -5) & (P.gap < 7) & (P.site >= 20) & P.fut.notna() & (P.season != "2019-20") & (P.n % 7 == 5)].copy()
N["set"] = np.where(N.season <= "2021-22", "fit", np.where(N.season < "2026-27", "later", "new")); N["vsd"], N["vsa"] = N.fut - N.site, N.fut - N.avg
line(N, "no label")
for col, cuts in (("m_vs_open", (-6, -3, 0)), ("m_trend", (-3, -1, 1, 3)), ("w_min", (-5, -3, -1)), ("luck", (-3, -2, -1, 0)), ("w_rest", (-6, -4, -2)), ("sign", (-1, -.5, 0, .5, 1)), ("n", (8, 12, 20, 30))):
    e = [-np.inf, *cuts, np.inf]
    for lo, hi in zip(e, e[1:]):
        line(A[(A[col] > lo) & (A[col] <= hi)], f"  {col} {lo:g} to {hi:g}")
A["form"] = A.l5 - A.avg
for lo, hi in ((-99, -2), (-2, 2), (2, 99)):
    line(A[(A.form > lo) & (A.form <= hi)], f"  last 5 vs avg {lo} to {hi}")
lost = (A.job_was >= .6) & (A.job_now <= .4)
line(A[lost], "  lost starting job"); line(A[~lost], "  kept his role")
F = ["gap", "m_vs_open", "m_trend", "w_min", "luck", "sign"]
T = A[A.set == "fit"].dropna(subset=F); X = np.c_[np.ones(len(T)), T[F]]
b, *_ = np.linalg.lstsq(X, T.vsd, rcond=None); print("fit vs DELCO:", dict(zip(["c", *F], b.round(3))))
A["pred"] = np.c_[np.ones(len(A)), A[F].fillna(0)] @ b
q = A[A.set == "fit"].pred.quantile([.33, .67]).to_list()
for lo, hi, l in ((-99, q[0], "worst third"), (q[0], q[1], "middle"), (q[1], 99, "best third")):
    line(A[(A.pred > lo) & (A.pred <= hi)], f"  model {l}")
A.to_pickle(sys.argv[1]) if len(sys.argv) > 1 else None
print("\nTHE SIMPLE RULE: down sign (-0.5 or lower) that morning")
line(A[A.sign <= -.5], "  down sign"); line(A[A.sign > -.5], "  no down sign")
