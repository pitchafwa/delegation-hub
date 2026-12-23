"""Old whole-number start count against counting starts as uncertain (start_count.py), on this season's saved plans, all 12 teams (2026-12-23).
A: the moves the site suggested: promised gain against the real one.  B: the pick itself: each rule chooses its own best add from that day's free agents.
Real gain = points actually scored when each day's starters are chosen from who is available that day, knowing only chances for later days (never who will miss them).
Run from ingest/:  .venv/Scripts/python research/start_count_study.py [snaps.pkl]"""
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

R = Path(__file__).resolve().parent
sys.path.insert(0, str(R))
import move_odds as MO                                     # noqa: E402
import move_odds_study as ST                               # noqa: E402
import start_count as SC                                   # noqa: E402

RULES = ("old", "plain", "cover")


def split(roster, d):
    c = sorted(((p["days"][d][0], p["days"][d][1], p) for p in roster if d in p["days"] and p["days"][d][1] > 0), key=lambda x: -x[0] * x[1])
    chosen, a, b = {}, [], []
    for x in c:
        (a if len(a) < 10 and MO._fits(chosen, x[2]) else b).append(x)
    return a, b


def options(roster, d, rule):
    a, b = split(roster, d)
    o, e = [(v, q) for v, q, _ in a], [(v, q) for v, q, _ in b]
    if rule == "cover":
        o.sort(key=lambda x: -x[0])
        return SC.day_cover(o, e)
    if rule == "plain":
        return SC.day_plain(o)
    out, v, n = [(0.0, [1.0])], 0.0, 0.0
    for x, q in o:                                         # the old rule: same points, the count rounded and certain
        v, n = v + x * q, n + q
        k = int(round(n))
        out.append((v, [0.0] * k + [1.0]))
    return out


def value(roster, days, room, rule, cache=None):
    return SC.best_total([options(roster, d, rule) for d in days], room)


def real(roster, days, room, rule, act):
    """play the week out with that rule's own start/sit table"""
    _, tab = value(roster, days, room, rule)
    c = tot = 0
    for i, d in enumerate(days):
        if c >= room:
            break
        av = sorted(((p["days"][d][0], j, p) for j, p in enumerate(roster) if d in p["days"] and (p["key"], d) in act), key=lambda x: -x[0])
        chosen, m = {}, tab[i][c]
        n = 0
        for v, _, p in av:
            if n < m and MO._fits(chosen, p):
                n += 1
                tot += act[(p["key"], d)]
        c += n
    return tot


def job(a):
    d0, S, act, last, full = a
    mu, A, B, T = S["mu"], [], [], []
    days = mu["planned_days"]
    if not days or mu["end"] > last:
        return A, B, T
    nba, fa = mu.get("nba_games") or {}, {f["id"]: f for f in S["fa"]}
    mk = lambda p, isfa: {"id": p["id"], "key": ST.nk(p["name"]), "slots": p["slots"], "lvl": p.get("level") or 0, "days": ST.player_days(p, days, nba, isfa)}
    cut = lambda p, lo=None, hi=None: dict(p, days={d: v for d, v in p["days"].items() if (lo is None or d >= lo) and (hi is None or d < hi)})
    for t in S["teams"]:
        cur = [mk(p, False) for p in t["roster"]]
        room = int(round(mu["cap"] - (t["starts_so_far"] or 0)))
        if room <= 0:
            continue
        tag = dict(day=d0, team=t["abbrev"], tw=t["abbrev"] + str(mu["id"]), room=room, left=len(days))
        r0 = {r: real(cur, days, room, r, act) for r in RULES}
        base = {r: value(cur, days, room, r)[0] for r in RULES}
        T.append(dict(tag, **{"p_" + r: base[r] for r in RULES}, **{"r_" + r: r0[r] for r in RULES}))
        seq = [m for m in t["sequence"] or [] if m["add"]["id"] in fa]
        x, bx, rx = cur, base, r0
        for i, m in enumerate(seq):
            on, until = m.get("on") or days[0], m.get("hold_through") or days[-1]
            new = mk(fa[m["add"]["id"]], True)
            new["days"] = {d: v for d, v in new["days"].items() if on <= d <= until}
            dr = (m["drop"] or {}).get("id")
            y = [cut(p, hi=on) if p["id"] == dr else p for p in x] + [new]
            by, ry = {r: value(y, days, room, r)[0] for r in RULES}, {r: real(y, days, room, r, act) for r in RULES}
            if new["days"]:
                A.append(dict(tag, step=i, add=new["key"], site=m["week_gain"], fut=max(0, m.get("future_cost") or 0), **{"g_" + r: by[r] - bx[r] for r in RULES}, **{"real_" + r: ry[r] - rx[r] for r in RULES}))
            x, bx, rx = y, by, ry
        if not full:
            continue
        act_r = [p for p in t["roster"] if not p.get("ir")]                      # the drop is the same for every rule: the plan's own first drop, else the lowest number
        dr = (seq[0]["drop"] or {}).get("id") if seq and seq[0]["drop"] else min(act_r, key=lambda p: p.get("level") or 0)["id"]
        top = {r: (0.0, None) for r in RULES}
        for f in sorted(S["fa"], key=lambda f: -(f.get("level") or 0))[:25]:
            n = mk(f, True)
            for on in list(n["days"])[:3]:
                y = [cut(p, hi=on) if p["id"] == dr else p for p in cur] + [cut(n, lo=on)]
                for r in RULES:
                    g = value(y, days, room, r)[0] - base[r]
                    if g > top[r][0]:
                        top[r] = (g, y)
        B.append(dict(tag, **{"g_" + r: top[r][0] for r in RULES}, **{"real_" + r: (real(top[r][1], days, room, "cover", act) - r0["cover"]) if top[r][1] else 0.0 for r in RULES}))
    return A, B, T


def main():
    snaps = pickle.load(open(sys.argv[1], "rb"))
    g = pd.read_csv(R / "data" / "game_logs" / "nba_api_2026-27.csv")
    dbl = sum((g[c] >= 10).astype(int) for c in ("PTS", "REB", "AST", "STL", "BLK"))
    g["fp"] = g.PTS + 1.5 * g.REB + 2 * g.AST + 3 * g.STL + 3 * g.BLK + g.FG3M + 2 * g.FTM - g.FTA - g.TOV + 3 * (dbl >= 3)
    g["d"] = pd.to_datetime(g.GAME_DATE).dt.strftime("%Y-%m-%d")
    act = {(ST.nk(n), d): f for n, d, f, m in zip(g.PLAYER_NAME, g.d, g.fp, g.MIN) if m > 0}
    with ProcessPoolExecutor(2) as ex:
        out = list(ex.map(job, [(d, s, act, g.d.max(), i % 3 == 0) for i, (d, s) in enumerate(sorted(snaps.items()))]))
    A, B, T = (pd.DataFrame([r for o in out for r in o[k]]) for k in range(3))
    pd.to_pickle((A, B, T), Path(sys.argv[1]).with_name("start_count.pkl"))
    per = lambda X: (("all", X), ("to 11-20", X[X.day <= "2026-11-20"]), ("after 11-20", X[X.day > "2026-11-20"]))
    for nm, X in per(A):
        print(f"\nA {nm}: {len(X)} moves; site promised {X.site.mean():.1f}")
        for r in RULES:
            for w in ("old", "cover"):
                y = X["real_" + w]
                print(f"   {r:6s} promised {X['g_' + r].mean():5.1f}  real ({w} start/sit) {y.mean():5.1f}  miss {np.abs(X['g_' + r] - y).mean():5.1f}  corr {np.corrcoef(X['g_' + r], y)[0, 1]:.2f}")
    rng = np.random.default_rng(0)
    for nm, X in per(B):
        print(f"\nB {nm}: {len(X)} team-days, each rule's own best pickup")
        for r in RULES:
            print(f"   {r:6s} promised {X['g_' + r].mean():5.1f}  real {X['real_' + r].mean():5.1f}")
        for r in RULES[1:]:
            q = (X["real_" + r] - X.real_old).groupby(X.tw).agg(["sum", "size"]).to_numpy(float)
            b = [(lambda z: z[:, 0].sum() / z[:, 1].sum())(q[rng.integers(0, len(q), len(q))]) for _ in range(1000)]
            print(f"   {r} minus old {np.mean(X['real_' + r] - X.real_old):+.2f} a pick (90% {np.percentile(b, 5):+.2f} to {np.percentile(b, 95):+.2f})")
    for nm, X in per(T):
        print(f"\nT {nm}: {len(X)} team-days, rest-of-week totals:", {r: (round(X['p_' + r].mean(), 1), round(X['r_' + r].mean(), 1), round(np.abs(X['p_' + r] - X['r_' + r]).mean(), 1)) for r in RULES}, "(promised, real, miss)")


if __name__ == "__main__":
    main()
