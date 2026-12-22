"""Are long-absence return calls good enough for an injured-star buy list? (2026-12-22, PLAN_trade_deadline.md check 1)
A. Official-report history, fit 2021-24, tested 2024-26: players already out 4+ weeks, P(back within k team games), only where k games were left in the season.
B. This season: ESPN's return dates as the plan saw them each day (git history of week_plan.json) against the day the player really played again.
    python research/long_injury_check.py"""
import json, subprocess, sys
from collections import defaultdict
from datetime import date
from pathlib import Path
import numpy as np
import pandas as pd
R = Path(__file__).resolve().parent
ROOT = R.parents[1]
src = (R / "injury_return_study.py").read_text(encoding="utf-8").split("# ---- out-of-sample check of A")[0]
exec(compile(src, "irs", "exec"))
tr, te = ep[ep.season <= "2023-24"], ep[ep.season > "2023-24"]
cells = build(tr)
rows_ = []
for r in te.itertuples():
    for s in (3, 12, 20):
        if r.n_out < s:
            continue
        # team games left after s missed ones: about 0.47 a day
        start = r.end - pd.Timedelta(days=int(r.n_out / 0.47))
        left = (season_last[r.season] - start).days * 0.47 - s
        c, n, _ = lookup(cells, r.group, r.tier2, sbin(s))
        for ki, k in enumerate(KS):
            if k in (12, 20, 30) and left >= k:
                rows_.append(dict(out=s, within=k, tier=r.tier2, pred=c[ki], act=float(r.n_out - s <= k and not r.censored)))
q = pd.DataFrame(rows_)
print("A. predicted vs actual share back"); print(q.groupby(["out", "within"]).agg(pred=("pred", "mean"), actual=("act", "mean"), n=("act", "size")).round(2).to_string())
print(q[q.out >= 12].groupby(["tier", "within"]).agg(pred=("pred", "mean"), actual=("act", "mean"), n=("act", "size")).round(2).to_string())

lines = subprocess.run(["git", "log", "--format=%H %cI", "--since=2026-10-20", "--", "dashboard/week_plan.json"], capture_output=True, text=True, cwd=ROOT).stdout.split("\n")
perday = {}
for l in lines:
    if l:
        h, t = l.split(); perday[t[:10]] = h                 # newest first, so the last kept is the day's first plan
calls = {}
p = subprocess.Popen(["git", "cat-file", "--batch"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, cwd=ROOT)
for d_, h in sorted(perday.items()):
    p.stdin.write(f"{h}:dashboard/week_plan.json\n".encode()); p.stdin.flush()
    hd = p.stdout.readline().split()
    if hd[-1] == b"missing":
        continue
    w = json.loads(p.stdout.read(int(hd[2]))); p.stdout.read(1)
    for t in (w["teams"] if isinstance(w["teams"], list) else w["teams"].values()):
        for a in t.get("injury_advice") or []:
            er = (a.get("injury") or {}).get("espn_return")
            if er:
                calls[(a["name"], d_)] = (er[:10], a.get("p_back_playoffs"), a["level"])
p.stdin.close()
print(len(perday), "days,", len(calls), "calls")
json.dump([[*k, *v] for k, v in calls.items()], open(R / "data" / "espn_return_calls.json", "w"))
s2 = (R / "blend_study.py").read_text(encoding="utf-8").split("# ---------------- Q1 tonight")[0]

g_ = {"__file__": str(R / "blend_study.py"), "__name__": "x"}
if True:
    exec(compile(s2.replace("sys.stdout.reconfigure", "(lambda **k: None)"), "bs", "exec"), g_)
games, norm = g_["games"], g_["norm"]
play = {k: sorted(str(x)[:10] for x in v["day"]) for k, v in games.groupby("key")}
last = max(x for v in play.values() for x in v)
rec, seen = [], set()
for (n, d_), (er, pb, lv) in sorted(calls.items(), key=lambda x: x[0][1]):
    ahead = (date.fromisoformat(er) - date.fromisoformat(d_)).days
    b = "1-7" if 1 <= ahead <= 7 else "8-21" if 8 <= ahead <= 21 else "22-60" if 22 <= ahead <= 60 else None
    if not b or norm(n) not in play:
        continue
    prev = [x for x in play[norm(n)] if x < d_]
    ep_id = (n, prev[-1] if prev else "", b)               # one call per absence and distance
    if ep_id in seen:
        continue
    seen.add(ep_id)
    nx = next((x for x in play[norm(n)] if x >= d_), None)
    late = (date.fromisoformat(nx or last) - date.fromisoformat(er)).days
    if nx is None and er > last:
        continue                                            # date not reached yet
    rec.append(dict(b=b, name=n, called=d_, espn=er, back=nx, late=late, open=nx is None, lv=lv))
q = pd.DataFrame(rec)
print("\nB. ESPN's return date vs real return (days late; still out = at least that late)")
for b, g in q.groupby("b"):
    print(b, "days ahead: n", len(g), "median late", g.late.median(), "| by the date+3:", round((g.late.le(3) & ~g.open).mean(), 2), "+14:", round((g.late.le(14) & ~g.open).mean(), 2), "+28:", round((g.late.le(28) & ~g.open).mean(), 2), "still out", int(g.open.sum()))
print(q[(q.b == "22-60")].to_string())

# C. share back within X days after ESPN's date, only calls whose date + X has already passed (no unfinished absences counted as misses)
print("\nC. back within X days after ESPN's date, by how far ahead the date was")
for lab, m in (("1-7", q.b == "1-7"), ("8+", q.b != "1-7")):
    g = q[m]
    for x in (0, 7, 14, 21, 28, 42):
        h = g[[(date.fromisoformat(e) - date.fromisoformat("2026-10-20")).days + x <= (date.fromisoformat(last) - date.fromisoformat("2026-10-20")).days for e in g.espn]]
        print(f"  {lab:4} +{x}: {(h.late.le(x) & ~h.open).mean():.2f} (n={len(h)})")
