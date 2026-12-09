"""Study: does the win-probability spread scale better with starts left than with days left?  (2026-12-09, Tommy: a 2-team Friday widened the spread as much as a full day)

Same data and baseline as win_prob_study.py. Exposure = starts actually made by the two teams on the days still to play (the live tracker knows these from the plan).
Models, graded leave-one-matchup-period-out (fit on the other periods, score on the held-out one):
  days    : sigma by days left (what the tracker uses now)
  starts  : sigma = c * sqrt(starts left)
  mix     : sigma^2 = c0 + c1 * starts left
Run from ingest/:  .venv/Scripts/python research/win_prob_games_study.py
"""
import json, math, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config
from espn_api.basketball import League
sys.stdout.reconfigure(encoding="utf-8")
R = Path(__file__).resolve().parent
days = json.load(open(R / "data" / "league_days_2026.json"))
lg = League(league_id=config.LEAGUE_ID, year=2026, espn_s2=config.ESPN_S2, swid=config.SWID)
raw = lg.espn_request.league_get(params={"view": ["mMatchupScore"]})
pairs = [(m["matchupPeriodId"], m["home"]["teamId"], m["away"]["teamId"]) for m in raw["schedule"] if "away" in m and m.get("playoffTierType") in (None, "NONE")]
daily, nst, mp_days = {}, {}, {}
for sp, recs in days.items():
    for r in recs:
        st = [e for e in r["e"] if e[2] in range(12) and e[3]]
        daily[(r["mp"], r["team"], int(sp))] = sum((e[4] or 0) for e in st)
        nst[(r["mp"], r["team"], int(sp))] = len(st)
        mp_days.setdefault(r["mp"], set()).add(int(sp))
Phi = lambda x: 0.5 * (1 + math.erf(x / math.sqrt(2)))
BETA = 0.72
rows = []
for mp, a, b in pairs:
    ds = sorted(mp_days.get(mp, []))
    if len(ds) != 7 or mp < 4:
        continue
    def rate(t):
        p = [daily.get((m, t, sp), np.nan) for m in range(mp - 3, mp) for sp in sorted(mp_days.get(m, [])) if m not in (1, 17)]
        p = [x for x in p if not np.isnan(x)]
        return float(np.mean(p)) if p else np.nan
    ra, rb = rate(a), rate(b)
    final = sum(daily.get((mp, a, s), 0) for s in ds) - sum(daily.get((mp, b, s), 0) for s in ds)
    for d in range(7):
        now = sum(daily.get((mp, a, s), 0) for s in ds[:d]) - sum(daily.get((mp, b, s), 0) for s in ds[:d])
        sl = sum(nst.get((mp, a, s), 0) + nst.get((mp, b, s), 0) for s in ds[d:]) / 2.0
        rows.append(dict(mp=mp, d=d, rem=7 - d, now=now, e_rem=(ra - rb) * (7 - d), final=final, starts=sl))
df = pd.DataFrame(rows).dropna()
m = df.copy(); m["now"], m["e_rem"], m["final"] = -m.now, -m.e_rem, -m.final
df = pd.concat([df, m], ignore_index=True)
df["res"] = df.final - df.now - BETA * df.e_rem
df["win"] = (df.final > 0).astype(float)
df["mu"] = df.now + BETA * df.e_rem
print(len(df) // 2, "observations; starts left per day-boundary: mean %.0f" % df.starts.mean())
print("SD per sqrt(start) by days left:", {r: round(float((df[df.rem == r].res ** 2 / df[df.rem == r].starts).mean() ** .5), 1) for r in range(1, 8)})
def fit(tr, kind):
    if kind == "days":
        sg = {r: float(tr[tr.rem == r].res.std()) for r in range(1, 8)}
        return lambda x: x.rem.map(sg)
    if kind == "starts":
        c = float(((tr.res ** 2) / tr.starts).mean() ** .5)
        return lambda x: c * np.sqrt(x.starts)
    A = np.c_[np.ones(len(tr)), tr.starts]; co = np.linalg.lstsq(A, tr.res ** 2, rcond=None)[0]
    return lambda x: np.sqrt(np.maximum(co[0] + co[1] * x.starts, 400))
out = {}
for kind in ("days", "starts", "mix"):
    ps = []
    for mp in sorted(df.mp.unique()):
        f = fit(df[df.mp != mp], kind); te = df[df.mp == mp]
        ps.append(te.assign(p=[Phi(a / b) for a, b in zip(te.mu, f(te))]))
    t = pd.concat(ps)
    ll = -float((t.win * np.log(t.p.clip(1e-4)) + (1 - t.win) * np.log((1 - t.p).clip(1e-4))).mean())
    out[kind] = t
    print(f"{kind:7s} held-out Brier {((t.p - t.win) ** 2).mean():.4f}  log loss {ll:.4f}")
t0, t1 = out["days"], out["starts"]
low = t0.starts < t0.groupby("rem").starts.transform("median") * 0.85     # fewer starts than a typical week has left: the case that matters
for nm, msk in (("light-schedule remainders", low), ("heavy/normal", ~low)):
    print(f"{nm:26s} n={int(msk.sum()):4d}  Brier days {((t0.p - t0.win)[msk] ** 2).mean():.4f}  starts {((t1.p - t1.win)[msk] ** 2).mean():.4f}")
f = fit(df, "starts"); c = float(((df.res ** 2) / df.starts).mean() ** .5)
print("FIT starts model: sigma = %.2f * sqrt(starts left, averaged over the two teams)" % c)
json.dump({"c_starts": c}, open(R / "data" / "win_prob_starts_fit.json", "w"))
A = np.c_[np.ones(len(df)), df.starts]; co = np.linalg.lstsq(A, df.res ** 2, rcond=None)[0]
print("MIX fit: sigma^2 = %.0f + %.0f x starts left" % (co[0], co[1]))
sg = {r: float(df[df.rem == r].res.std()) for r in range(1, 8)}
print("typical starts left by days left:", {r: round(float(df[df.rem == r].starts.mean()), 1) for r in range(1, 8)})
for nm, s_, r_ in (("this week now (Thu-Sun, ~Fri 2 starts)", 8.5 + 2 + 7 + 5, 4), ("same without Friday", 8.5 + 7 + 5, 3)):
    print(f"{nm}: mix sigma {math.sqrt(max(co[0] + co[1] * s_, 400)):.0f}  starts sigma {c * math.sqrt(s_):.0f}  days sigma {sg[r_]:.0f}")
