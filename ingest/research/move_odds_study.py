"""Did the plan's "clear" moves really work out more often than the "coin flip" ones? (idea 6, 2026-12-23)
Every move the site suggested to all 12 teams this season (the day's last plan before 6pm ET, from git history), replayed with move_odds.swings using only what that plan
knew, then scored with what the players really did: points from starting the best projected available players each day, with the move and without it.
Rosters stay as they were that day. A move repeated on later days counts each day, so the ranges resample whole team-weeks.
Run from ingest/:  .venv/Scripts/python research/move_odds_study.py  (~1 min; laptop only)"""
import json
import re
import subprocess
import sys
import unicodedata
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

R = Path(__file__).resolve().parent
sys.path.insert(0, str(R))
import move_odds as MO                                     # noqa: E402

ET = ZoneInfo("America/New_York")
nk = lambda n: re.sub(r"[^a-z]", "", re.sub(r"\b(jr|sr|ii|iii|iv)\b\.?", "", unicodedata.normalize("NFKD", n).encode("ascii", "ignore").decode().lower()))


def git(*a):
    return subprocess.run(["git", *a], cwd=R, capture_output=True).stdout


def snapshot(h):
    P = json.loads(git("show", h + ":dashboard/week_plan.json"))
    return {"mu": P["matchup"], "fa": P["fa_pool"], "teams": [{k: t.get(k) for k in ("id", "abbrev", "roster", "sequence", "starts_so_far")} for t in P["teams"]]}


def player_days(p, days, nba, fa=False):
    """his remaining games this matchup as that day's plan saw them: {iso: (points if he plays, chance he plays)}"""
    out, first, lvl = {}, True, p.get("level") or 0.0
    b = p.get("boost") if isinstance(p.get("boost"), dict) else {}
    for i, d in enumerate(days):
        if p["team"] not in nba.get(d, ()):
            continue
        if p.get("ir") or p.get("status") in ("OUT", "INJURY_RESERVE", "SUSPENSION") or (p.get("back") and d < p["back"]) or (p.get("from") and d < p["from"]) or (p.get("until") and d > p["until"]):
            continue
        if i == 0 and p.get("tonight") is not None:
            v = p["tonight"]
        elif first and p.get("next") is not None and i > 0 and not fa:
            v = p["next"]
        else:
            v = lvl + b.get(d, 0.0)
        first = first and i == 0
        off = p.get("official") if i == 0 else None
        q = {"Out": 0.0, "Doubtful": 0.05, "Questionable": 0.5}.get(off, 0.94 if p.get("status") != "DAY_TO_DAY" else 0.6) if i == 0 else (0.61 if lvl < 15 else 0.81 if lvl < 20 else 0.85)
        out[d] = (float(v), q)
    return out


def realized(before, after, room, act):
    """the same lineup rule, scored with who played and what they scored"""
    keys, val, _, _, sides = MO.index(before, after)
    if not len(val) or room <= 0:
        return 0.0
    nm = {p["id"]: p["key"] for s in (before, after) for p in s}
    got = [act.get((nm[i], d)) for i, d in keys]
    played, pts = np.array([[v is not None for v in got]]), np.array([[v or 0.0 for v in got]])
    days = sorted({k[1] for k in keys})
    x, y = (MO.week_points(s, val, played, pts, days, room)[0] for s in sides)
    return float(y - x)


def one_day(a):
    d0, S, act, last = a
    mu, rows = S["mu"], []
    days = [d for d in mu["planned_days"]]
    if not days or mu["end"] > last:                       # the matchup must be over
        return rows
    nba = mu.get("nba_games") or {}
    fa = {f["id"]: f for f in S["fa"]}
    for t in S["teams"]:
        cur = [{"id": p["id"], "key": nk(p["name"]), "slots": p["slots"], "days": player_days(p, days, nba)} for p in t["roster"]]
        room = int(round(mu["cap"] - (t["starts_so_far"] or 0)))
        for i, m in enumerate(t["sequence"] or []):
            f = fa.get(m["add"]["id"])
            on, until = m.get("on") or days[0], m.get("hold_through") or days[-1]
            if f is None:
                f = dict(m["add"], status="ACTIVE", tonight=None)
            new = {"id": f["id"], "key": nk(f["name"]), "slots": f["slots"], "days": {d: v for d, v in player_days(f, days, nba, True).items() if on <= d <= until}}
            dr = (m["drop"] or {}).get("id")
            aft = [dict(p, days={d: v for d, v in p["days"].items() if d < on}) if p["id"] == dr else p for p in cur] + [new]
            sw = MO.swings(cur, aft, room, 200, seed=i)
            rows.append(dict(day=d0, team=t["abbrev"], week=mu["id"], step=i, add=f["name"], drop=(m["drop"] or {}).get("name"), gain=m["gain"], wk=m["week_gain"], fut=m.get("future_cost") or 0.0, mine=m.get("on") is not None,
                             sim=sw.mean(), sd=sw.std(), p0=(sw > 0).mean() + .5 * (sw == 0).mean(), pnet=(sw > (m.get("future_cost") or 0.0)).mean(), real=realized(cur, aft, room, act), games=len(new["days"])))
            cur = aft
    return rows


def main():
    day = {}
    for l in git("log", "--format=%H %cI", "--since=2026-10-19", "--", "../../dashboard/week_plan.json").decode().split("\n"):
        if l:
            h, i = l.split()
            t = datetime.fromisoformat(i).astimezone(ET)
            if 6 <= t.hour < 18:
                day.setdefault(t.date().isoformat(), h)
    with ThreadPoolExecutor(4) as ex:
        snaps = dict(zip(sorted(day), ex.map(snapshot, [day[d] for d in sorted(day)])))
    g = pd.read_csv(R / "data" / "game_logs" / "nba_api_2026-27.csv")
    dbl = sum((g[c] >= 10).astype(int) for c in ("PTS", "REB", "AST", "STL", "BLK"))
    g["fp"] = g.PTS + 1.5 * g.REB + 2 * g.AST + 3 * g.STL + 3 * g.BLK + g.FG3M + 2 * g.FTM - g.FTA - g.TOV + 3 * (dbl >= 3)
    g["d"] = pd.to_datetime(g.GAME_DATE).dt.strftime("%Y-%m-%d")
    act = {(nk(n), d): f for n, d, f, m in zip(g.PLAYER_NAME, g.d, g.fp, g.MIN) if m > 0}
    with ProcessPoolExecutor(3) as ex:
        X = pd.DataFrame([r for x in ex.map(one_day, [(d, s, act, g.d.max()) for d, s in snaps.items()]) for r in x])
    X["tw"] = X.team + X.week.astype(str)
    if len(sys.argv) > 1:
        X.to_pickle(sys.argv[1])
    X = X[X.games > 0]
    print(len(X), "moves,", X.tw.nunique(), "team-weeks,", X.day.min(), X.day.max(), "| planned gain", X.wk.mean().round(1), "replay mean", X["sim"].mean().round(1), "real", X.real.mean().round(1))
    rng = np.random.default_rng(0)

    def table(Y, col, cuts, y):
        out = []
        for (lo, hi) in zip(cuts[:-1], cuts[1:]):
            q = Y[(Y[col] >= lo) & (Y[col] < hi)]
            if len(q) < 8:
                continue
            tw = q.groupby("tw").agg(s=(y, "sum"), n=(y, "size")).to_numpy(float)
            b = [(lambda z: z[:, 0].sum() / z[:, 1].sum())(tw[rng.integers(0, len(tw), len(tw))]) for _ in range(1000)]
            out.append(f"{lo:.2f}-{hi:.2f}: n={len(q)} said {q[col].mean():.2f} came out {q[y].mean():.0%} ({np.percentile(b, 5):.0%}-{np.percentile(b, 95):.0%}) real gain {q.real.mean():+.1f}")
        print("\n    ".join(out))

    X["won"] = (X.real > 0) + .5 * (X.real == 0)
    X["net"] = (X.real > X.fut).astype(float)
    from scipy.stats import norm
    c = X.fut.clip(lower=0)
    X["pn"], X["wn"] = norm.cdf((X["sim"] - c) / X.sd.clip(lower=.1)), ((X.real - c) > 0) + .5 * ((X.real - c) == 0)
    first = X.sort_values("day").drop_duplicates("tw")
    for nm, Y in (("all", X), ("to 11-20", X[X.day <= "2026-11-20"]), ("after 11-20", X[X.day > "2026-11-20"]), ("DRNK", X[X.mine]), ("first per team-week", first)):
        print("\nLIVE LABELS, points this week minus the later cost:", nm); print("   ", end=" "); table(Y, "pn", (0, MO.COIN, MO.CLEAR, 1.01), "wn")
    for nm, Y in (("ALL TEAMS", X), ("DRNK (my plan)", X[X.mine]), ("first step only", X[X.step == 0])):
        print("\n" + nm, len(Y)); print("  chance of more points this week:"); print("   ", end=" "); table(Y, "p0", (0, .5, .6, .7, .8, .9, 1.01), "won")
        print("  the same moves by the plan's own gain:"); print("   ", end=" "); table(Y, "wk", (-99, 0, 8, 14, 22, 35, 999), "won")
        k = Y.real != 0
        print("  ranking skill (corr with won): chance", round(np.corrcoef(Y.p0, Y.won)[0, 1], 3), " planned week gain", round(np.corrcoef(Y.wk, Y.won)[0, 1], 3), "gain", round(np.corrcoef(Y.gain, Y.won)[0, 1], 3), "| brier chance", round(((Y.p0 - Y.won) ** 2).mean(), 4), "flat", round(((Y.won.mean() - Y.won) ** 2).mean(), 4))


if __name__ == "__main__":
    main()
