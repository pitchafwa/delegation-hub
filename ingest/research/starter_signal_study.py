"""Does winning or losing a starting job belong in the next-few-days number? (outside-analytics idea 3, 2026-12-23, Tommy approved testing.)
Follow-up to st_test2.py (October): the same signal, but on top of what the plan really uses, i.e. the LIVE model A coefficients (st_model.json, untouched) plus
the usage-flow boost for teammates who are out (usage_flow.uplifts, same long-absence discount), so nothing already credited is counted twice.
  chg = started his last game (0/1) - his share of starts over the 10 games before his last 5 (0 when unknown)
Fit 2015-22; judged on 2022-26 and on 2026-27 (never seen by any earlier study). Boost: teammates who really missed the target game (what a listed-out report says).
Run from ingest/:  .venv/Scripts/python research/starter_signal_study.py     (needs st_panel.py's panel; about a minute)"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import st_harness as H                                     # noqa: E402
import usage_flow as UF                                    # noqa: E402

D, P = H.D, H.P
NEW = ["2026-27"]
M = json.load(open(Path(__file__).resolve().parent / "st_model.json", encoding="utf-8"))
B = [tuple(b) for b in M["buckets"]]
LAB = [f"{a}" if a == b else f"{a}-{b}" for a, b in B]

# ---------------- live model A, per days-ahead bucket
F = H.a_feats()
A = np.column_stack([(P["delco"] + c["const"] + sum(c[k] * F[k].fillna(0.0) for k in F)).to_numpy(np.float32) for c in M["coef"]])
pos_of = {i: n for n, i in enumerate(P.index)}
chg = (P["start_l1"] - P["start_prev10"]).fillna(0.0)

# ---------------- the teammate-out boost for every team game
raw = pd.read_parquet(D / "st_panel.parquet", columns=["pid", "team", "gid", "date", "season", "min", "reb", "ast", "blk", "stl", "fg3m", "delco", "delco_min", "start_l5"])
raw = raw.sort_values(["date", "gid"]).reset_index(drop=True)
g = raw.groupby("pid")
r40 = lambda c: g[c].transform(lambda s: s.rolling(40, min_periods=1).sum())
mm = r40("min").clip(lower=1)
z = np.column_stack([(r40(c) / mm * 36).to_numpy() for c in ("reb", "ast", "blk", "stl", "fg3m")]) @ UF._COEF.T + UF._INT
z = np.exp(z - z.max(1, keepdims=True)); z /= z.sum(1, keepdims=True)
ix = {c: i for i, c in enumerate(UF._CLASSES)}
raw["pos"] = list(zip(z[:, ix["C"]], z[:, ix["F"]], z[:, ix["G"]]))
state, sched, boost, starter_out = defaultdict(dict), defaultdict(list), {}, {}
where = {}
for (date, gid, team), d in raw.groupby(["date", "gid", "team"], sort=True):
    season = d["season"].iloc[0]
    n = len(sched[team]); sched[team].append((gid, date))
    st = state[team]
    here = set(d["pid"])
    pl, so = [], False
    for pid, s in list(st.items()):
        if s["season"] != season or where.get(pid) != team or (date - s["date"]).days > 60:
            del st[pid]; continue
        out = pid not in here
        if out and s["mpg"] >= 12 and s["sl5"] >= 0.6:
            so = True
        pl.append({"id": pid, "fp": s["fp"], "mpg": s["mpg"], "pos": s["pos"], "p_out": 1.0 if out else 0.0, "w": 1.0 - 0.45 * min(1.0, (n - s["n"]) / 15.0) if out else 1.0})
    starter_out[gid, team] = so
    if any(p["p_out"] for p in pl):
        for pid, v in UF.uplifts(pl).items():
            if v >= 0.3 and pid in here:
                boost[pid, gid] = v
    for r in d.itertuples(index=False):
        where[r.pid] = team
        if np.isfinite(r.delco):
            st[r.pid] = {"season": season, "date": date, "n": n, "fp": float(r.delco), "mpg": float(r.delco_min), "pos": r.pos, "sl5": float(np.nan_to_num(r.start_l5))}
idx = {(t, gd): i for t, l in sched.items() for i, (gd, _) in enumerate(l)}

# ---------------- target rows
T = H.TP[(H.TP["days_ahead"] <= 14) & (H.TP["days_ahead"] >= 1)][["info_id", "k", "days_ahead", "fp", "season"]].copy()
r = P.loc[T["info_id"], ["pid", "team", "gid"]]
tg = [sched[t][idx[t, gd] + k][0] if idx[t, gd] + k < len(sched[t]) else None for t, gd, k in zip(r["team"], r["gid"], T["k"])]
T["pid"] = r["pid"].to_numpy()
T["b"] = T["days_ahead"].map(lambda d: next(i for i, (lo, hi) in enumerate(B) if lo <= d <= hi)).to_numpy()
T["boost"] = np.array([boost.get((p, x), 0.0) for p, x in zip(T["pid"], tg)], np.float32)
T["A"] = A[[pos_of[i] for i in T["info_id"]], T["b"]]
T["chg"] = chg.reindex(T["info_id"]).to_numpy(np.float32)
T["spot"] = np.array([starter_out[gd, t] for gd, t in zip(r["gid"], r["team"])])       # a regular starter missed the game that set the signal
T["mpg"] = P["delco_min"].reindex(T["info_id"]).to_numpy(np.float32)
T["live"] = T["A"] + T["boost"]
T["e"] = T["fp"] - T["live"]
T["cl"] = T["pid"].astype(str) + T["season"]
T["set"] = np.select([T.season.isin(H.TRAIN), T.season.isin(H.TEST), T.season.isin(NEW)], ["fit", "later", "new"], "")
T = T[(T["set"] != "") & T["e"].notna()]
T["up"], T["down"] = T["chg"].clip(lower=0), T["chg"].clip(upper=0)
if __name__ == "__main__" and "--rows" in sys.argv:           # save the rows for a quicker follow-up
    T.to_parquet(sys.argv[sys.argv.index("--rows") + 1], index=False)
    sys.exit(0)
if __name__ == "__main__":
    rm = lambda e: float(np.sqrt(np.mean(np.square(e))))

    def ci(e0, e1, cl, n=400):
        """95% range of the change in typical miss, resampling player-seasons"""
        d = pd.DataFrame({"a": e0 ** 2, "b": e1 ** 2, "c": cl}).groupby("c").agg(a=("a", "sum"), b=("b", "sum"), n=("a", "size")).to_numpy()
        i = np.random.default_rng(0).integers(0, len(d), (n, len(d)))
        s = d[i].sum(1)
        return np.percentile(np.sqrt(s[:, 1] / s[:, 2]) - np.sqrt(s[:, 0] / s[:, 2]), [2.5, 97.5])

    print("rows", T.groupby("set").size().to_dict(), "| share with |chg| >= 0.5:", T.groupby("set")["chg"].apply(lambda s: round(float((s.abs() >= .5).mean()), 3)).to_dict())
    print("typical miss, model A alone vs A + teammate boost:", {s: (round(rm(d.fp - d.A), 3), round(rm(d.e), 3)) for s, d in T.groupby("set")})
    print("\nLEFTOVER points (actual - live number) by change of role, |chg| >= 0.5")
    q = T[T.chg.abs() >= .5].assign(way=lambda d: np.where(d.chg > 0, "won job", "lost job"), days=lambda d: d.b.map(dict(enumerate(LAB))))
    print(q.pivot_table(index=["way", "days"], columns="set", values="e", aggfunc=["mean", "size"]).round(2).to_string())
    print("\nwon job, by whether a regular starter was missing that night (days 1-7):")
    print(q[(q.b <= 4)].pivot_table(index=["way", "spot"], columns="set", values="e", aggfunc=["mean", "size"]).round(2).to_string())
    VAR = {"one weight": ["chg"], "up and down apart": ["up", "down"], "apart, spot starts apart": ["up", "down", "up_spot"]}
    T["up_spot"] = T["up"] * T["spot"]
    for nm, cols in VAR.items():
        co = {b: np.linalg.lstsq(d[cols].to_numpy(float), d["e"].to_numpy(float), rcond=None)[0] for b, d in T[T.set == "fit"].groupby("b")}
        T["p_" + nm] = 0.0
        for b, c in co.items():
            m = T.b == b
            T.loc[m, "p_" + nm] = T.loc[m, cols].to_numpy(float) @ c
        print(f"\n{nm}: weights by days ahead", {LAB[b]: [round(float(x), 2) for x in c] for b, c in co.items()})
        for s in ("later", "new"):
            d = T[(T.set == s) & (T.chg.abs() >= .2)]
            for lab, dd in (("changed role, days 1-7", d[d.b <= 4]), ("  day 1", d[d.b == 0]), ("  days 2-3", d[d.b.isin([1, 2])]), ("  days 4-7", d[d.b.isin([3, 4])]), ("  days 8-14", d[d.b >= 5]),
                            ("  won, days 1-7", d[(d.b <= 4) & (d.chg > 0)]), ("  lost, days 1-7", d[(d.b <= 4) & (d.chg < 0)])):
                e1 = dd.e - dd["p_" + nm]; lo, hi = ci(dd.e, e1, dd.cl)
                print(f"  {s:5} {lab:24} n={len(dd):6} miss {rm(dd.e):6.3f} -> {rm(e1):6.3f} ({rm(e1) - rm(dd.e):+.3f}, 95% {lo:+.3f}..{hi:+.3f})  lean {dd.e.mean():+.2f} -> {e1.mean():+.2f}")
