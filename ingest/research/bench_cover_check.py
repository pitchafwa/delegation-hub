"""Bench-cover check (BACKLOG watch-list item 1, agreed 2026-10-25; first run 2026-11-16).

Question: build_week_plan.py's day_options()/plan_team() count each starter at level x chance he plays and give bench players no credit. When a starter sits, a bench
player with a game can take his slot, so (a) teams with spare players on a day may be under-projected and (b) dropping a bench player looks cheaper than it is.

Data:
  * WHAT THE PLAN EXPECTED: the git history of dashboard/week_plan.json (every team's 7-day plan, committed each run). For each day we take the FIRST plan whose
    first day is that date (overnight run, before any game) and read every team's day-0 row: planned starters (ef = level x p, p), bench players with a game
    (ef only; their p = ef / that player's 'tonight' level from the roster block), planned points, locked flag.
  * WHAT HAPPENED: ESPN mBoxscore per scoring period (period 1 = 2026-10-20), cached in data/bench_cover_espn.json: team points per day, and each rostered
    player's lineup slot, whether he played and his fantasy points.

Spare players on a team-day = players the plan saw with a game and a chance to play (starters + bench_playing) beyond the 10 lineup slots.
Capped team-days are dropped: the plan locked or rationed starts that day, or the team's real starts reached the cap before or during that day.

Cover model: expected points = average, over random absences (each player plays with his own p), of the best legal lineup from the players who play, valued at
their level (ef / p). The plan's number is the same thing without the replacement (each starter counted at ef, bench at 0).

  .venv/Scripts/python research/bench_cover_check.py          (from ingest/; add --refresh to re-pull ESPN)
"""
import json
import math
import random
import subprocess
import sys
import time
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
REPO = HERE.parent.parent
DATA = HERE / "data"
CACHE = DATA / "bench_cover_espn.json"
OUT = DATA / "bench_cover_check.txt"
OPENER = date(2026, 10, 20)
MATCHUPS = (1, 2, 3, 4)
MY_ID = 12
SLOTS = ["PG", "SG", "SF", "PF", "C", "G", "F", "UT", "UT", "UT"]
N_SLOTS = len(SLOTS)
STARTING = set(range(0, 12))
N_DRAW = 2000

import season_calendar as SCAL

CAL = SCAL.load()
PERIODS = {p["id"]: p for p in CAL["periods"] if p["id"] in MATCHUPS}
DAYS = []
for p in PERIODS.values():
    d0, d1 = date.fromisoformat(p["start"]), date.fromisoformat(p["end"])
    while d0 <= d1:
        DAYS.append((d0, p["id"]))
        d0 += timedelta(days=1)
DAYS.sort()


# ---------------------------------------------------------------- what happened (ESPN)
def pull_espn():
    import config
    from espn_api.basketball import League
    lg = League(league_id=config.LEAGUE_ID, year=config.SEASON, espn_s2=config.ESPN_S2, swid=config.SWID)
    out = {}
    for d, mp in DAYS:
        sp = (d - OPENER).days + 1
        raw = lg.espn_request.league_get(params={"view": "mBoxscore", "scoringPeriodId": sp})
        teams = {}
        for m in raw.get("schedule", []):
            if m.get("matchupPeriodId") != mp:
                continue
            for side in ("home", "away"):
                t = m.get(side, {})
                ents = []
                for e in (t.get("rosterForCurrentScoringPeriod") or {}).get("entries", []):
                    pl = e.get("playerPoolEntry", {}).get("player", {})
                    st = [s for s in pl.get("stats", []) if s.get("scoringPeriodId") == sp and s.get("statSourceId") == 0]
                    gp = bool(st and st[0].get("stats", {}).get("42", 0))
                    pts = float(st[0].get("appliedTotal", 0.0)) if st else 0.0
                    ents.append([pl.get("id"), pl.get("fullName"), e.get("lineupSlotId"), int(gp), round(pts, 1)])
                teams[str(t.get("teamId"))] = {"pts": float((t.get("pointsByScoringPeriod") or {}).get(str(sp), 0.0)), "e": ents}
        out[d.isoformat()] = {"sp": sp, "mp": mp, "teams": teams}
        time.sleep(0.3)
        print("ESPN", d, len(teams), "teams")
    CACHE.write_text(json.dumps(out, separators=(",", ":")), encoding="utf-8")
    return out


# ---------------------------------------------------------------- what the plan expected (git history of week_plan.json)
def git(*a):
    return subprocess.run(["git", *a], cwd=REPO, capture_output=True, text=True, encoding="utf-8").stdout


def plan_snapshots():
    commits = [l.split() for l in git("log", "--reverse", "--format=%H %aI", "--since=2026-10-18", "--", "dashboard/week_plan.json").splitlines() if l.strip()]
    want = {d.isoformat() for d, _ in DAYS}
    snaps = {}
    for h, ts in commits:
        try:
            w = json.loads(git("show", f"{h}:dashboard/week_plan.json"))
        except Exception:
            continue
        t0 = (w.get("teams") or [{}])[0]
        if not t0.get("days"):
            continue
        d0 = t0["days"][0]["date"]
        if d0 in want and d0 not in snaps:
            snaps[d0] = {"commit": h[:8], "ts": ts, "generated": w.get("generated"), "teams": {}}
            for t in w["teams"]:
                day = t["days"][0]
                if day["date"] != d0:
                    continue
                lvl = {r["id"]: (r.get("tonight") or r.get("level") or 0.0) for r in t.get("roster", [])}
                slots = {r["id"]: r.get("slots", []) for r in t.get("roster", [])}
                cands = []
                for s in day["start"]:
                    cands.append({"id": s["id"], "name": s["name"], "ef": s["ef"], "p": s["p"], "start": True, "slots": slots.get(s["id"], ["UT"])})
                for b in day["bench_playing"]:
                    L = lvl.get(b["id"]) or 0.0
                    p = min(1.0, b["ef"] / L) if L > 0 else 0.9
                    cands.append({"id": b["id"], "name": b["name"], "ef": b["ef"], "p": p, "start": False, "slots": slots.get(b["id"], ["UT"])})
                # day_options keeps at most 10 players (the slot matcher stops there), so players beyond the 10 slots are NOT in bench_playing.
                # Add them from the roster block: a game that day, not on IR, not ruled out. Their chance to play is not saved; approximated from status
                # (ACTIVE 0.92 = the plan's 0.94/0.89 mix; DAY_TO_DAY / Questionable 0.5; Doubtful 0.1).
                listed = {c["id"] for c in cands}
                for r in t.get("roster", []):
                    if r["id"] in listed or r.get("ir") or d0 not in (r.get("games") or []):
                        continue
                    off = r.get("official") or ""
                    st_ = r.get("status") or "ACTIVE"
                    if st_ in ("OUT", "INJURY_RESERVE", "SUSPENSION") or off == "Out":
                        continue
                    pp = 0.1 if off == "Doubtful" else 0.5 if (off == "Questionable" or st_ == "DAY_TO_DAY") else 0.92
                    L = r.get("tonight") or r.get("level") or 0.0
                    if L <= 0:
                        continue
                    cands.append({"id": r["id"], "name": r["name"], "ef": round(pp * L, 1), "p": pp, "start": False, "slots": r.get("slots", ["UT"]), "extra": True})
                snaps[d0]["teams"][str(t["id"])] = {"abbrev": t["abbrev"], "pts": day["pts"], "locked": day["locked"], "n_start": len(day["start"]),
                                                    "starts_before": day.get("starts_before", 0), "cands": cands, "eff": t.get("eff")}
    return snaps


# ---------------------------------------------------------------- cover model
def matcher_size(players):
    """greedy matroid selection in the given order; returns accepted indexes"""
    match = {}

    def try_assign(ci, seen):
        for si, s in enumerate(SLOTS):
            if s in players[ci]["slots"] and si not in seen:
                seen.add(si)
                if si not in match or try_assign(match[si], seen):
                    match[si] = ci
                    return True
        return False

    acc = []
    for ci in range(len(players)):
        if try_assign(ci, set()):
            acc.append(ci)
            if len(acc) == N_SLOTS:
                break
    return acc


def cover_expected(cands, rng, n=N_DRAW):
    """expected points of the best lineup after random absences (each player plays with his p, worth ef/p when he plays) and expected starts"""
    if not cands:
        return 0.0, 0.0
    pl = sorted(cands, key=lambda c: -(c["ef"] / max(c["p"], 1e-6)))
    tot = st = 0.0
    for _ in range(n):
        av = [c for c in pl if rng.random() < c["p"]]
        acc = matcher_size(av)
        tot += sum(av[i]["ef"] / max(av[i]["p"], 1e-6) for i in acc)
        st += len(acc)
    return tot / n, st / n


def ols(x, y):
    n = len(x)
    mx, my = sum(x) / n, sum(y) / n
    sxx = sum((a - mx) ** 2 for a in x)
    b = sum((a - mx) * (c - my) for a, c in zip(x, y)) / sxx
    res = [c - my - b * (a - mx) for a, c in zip(x, y)]
    se = math.sqrt(sum(r * r for r in res) / (n - 2) / sxx)
    return b, se


def cluster_se_slope(x, y, groups):
    """slope with a standard error clustered by group (team): days of the same team are not independent"""
    n = len(x)
    mx, my = sum(x) / n, sum(y) / n
    sxx = sum((a - mx) ** 2 for a in x)
    b = sum((a - mx) * (c - my) for a, c in zip(x, y)) / sxx
    g = defaultdict(float)
    for a, c, k in zip(x, y, groups):
        g[k] += (a - mx) * (c - my - b * (a - mx))
    G = len(g)
    se = math.sqrt(sum(v * v for v in g.values()) * G / max(G - 1, 1)) / sxx
    return b, se


def main():
    espn = pull_espn() if ("--refresh" in sys.argv or not CACHE.exists()) else json.load(open(CACHE, encoding="utf-8"))
    missing = [d.isoformat() for d, _ in DAYS if d.isoformat() not in espn]
    if missing:
        espn = pull_espn()
    snaps = plan_snapshots()
    rng = random.Random(20261116)
    L = []
    def p(*a):
        s = " ".join(str(x) for x in a)
        print(s)
        L.append(s)

    # real starts per team per matchup, day by day (for the cap test)
    cum = defaultdict(float)
    rows = []
    for d, mp in DAYS:
        iso = d.isoformat()
        cap = PERIODS[mp]["cap"]
        e_day = espn[iso]["teams"]
        snap = snaps.get(iso)
        for tid, t in e_day.items():
            starts = sum(1 for e in t["e"] if e[2] in STARTING and e[3])
            before = cum[(mp, tid)]
            cum[(mp, tid)] = before + starts
            if not snap or tid not in snap["teams"]:
                continue
            pt = snap["teams"][tid]
            cands = pt["cands"]
            n_c = len(cands)
            spare = max(0, n_c - N_SLOTS)
            rationed = pt["n_start"] < min(N_SLOTS, n_c)
            capped = pt["locked"] or rationed or before >= cap or before + starts > cap
            # real-roster spare count (non-IR players whose game happened; ESPN), as a cross-check of the plan's count
            played_any = sum(1 for e in t["e"] if e[2] != 13 and e[3])
            started_played = starts
            exp_cover, st_cover = cover_expected(cands, rng)
            exp_starts_plan = sum(c["p"] for c in cands if c["start"])
            # did a planned starter sit, and did a bench player who played take a slot?
            planned = {c["id"] for c in cands if c["start"]}
            sat = [e for e in t["e"] if e[0] in planned and not e[3]]
            bench_in = [e for e in t["e"] if e[0] not in planned and e[2] in STARTING and e[3]]
            rows.append({"d": iso, "mp": mp, "tid": tid, "abbrev": pt["abbrev"], "exp": pt["pts"], "exp_cover": exp_cover, "act": t["pts"], "spare": spare, "n_c": n_c,
                         "capped": capped, "starts": starts, "st_plan": exp_starts_plan, "st_cover": st_cover, "sat": len(sat), "bench_in": len(bench_in),
                         "played_nonir": played_any, "eff": pt.get("eff") or 1.0, "cands": cands})

    have = sorted({r["d"] for r in rows})
    p("BENCH-COVER CHECK  (run", date.today().isoformat() + ")")
    p("=" * 78)
    p(f"Matchups {MATCHUPS}: {len(DAYS)} days; plan snapshots found for {len(snaps)} days ({min(have)} to {max(have)}); ESPN days {len(espn)}.")
    nodays = [d.isoformat() for d, _ in DAYS if d.isoformat() not in snaps]
    if nodays:
        p("  days with no pre-game plan snapshot (skipped):", ", ".join(nodays))
    use = [r for r in rows if not r["capped"]]
    p(f"Team-days: {len(rows)} total, {len(rows) - len(use)} dropped as capped/locked/rationed, {len(use)} used.")
    p()

    # 1. forecast error by spare players
    p("1. FORECAST ERROR (real minus plan) BY SPARE PLAYERS THAT DAY  (uncapped team-days)")
    p(f"   {'spare':>5} {'days':>5} {'plan':>7} {'real':>7} {'err':>7} {'err/plan':>8} | {'cover-plan':>10} {'real-cover':>10} | {'starts plan':>11} {'cover':>6} {'real':>6}")
    def bucket(s):
        return "3+" if s >= 3 else str(s)
    by = defaultdict(list)
    for r in use:
        by[bucket(r["spare"])].append(r)
    for k in ("0", "1", "2", "3+"):
        g = by.get(k, [])
        if not g:
            continue
        n = len(g)
        m = lambda f: sum(f(r) for r in g) / n
        p(f"   {k:>5} {n:>5} {m(lambda r: r['exp']):7.1f} {m(lambda r: r['act']):7.1f} {m(lambda r: r['act'] - r['exp']):+7.1f} {m(lambda r: r['act'] - r['exp']) / m(lambda r: r['exp']):+8.1%} |"
          f" {m(lambda r: r['exp_cover'] - r['exp']):+10.1f} {m(lambda r: r['act'] - r['exp_cover']):+10.1f} | {m(lambda r: r['st_plan']):11.2f} {m(lambda r: r['st_cover']):6.2f} {m(lambda r: r['starts']):6.2f}")
    x = [r["spare"] for r in use]
    y = [r["act"] - r["exp"] for r in use]
    b, se = cluster_se_slope(x, y, [r["tid"] for r in use])
    p(f"   Slope: each extra spare player -> real minus plan changes by {b:+.1f} pts/day (se {se:.1f}, clustered by team).")
    # within-team: subtract each team's own average error (owner lineup habits, roster quality) and average spare count
    mt = defaultdict(list)
    for r in use:
        mt[r["tid"]].append(r)
    xw, yw = [], []
    for tid, g in mt.items():
        ms = sum(r["spare"] for r in g) / len(g)
        me = sum(r["act"] - r["exp"] for r in g) / len(g)
        for r in g:
            xw.append(r["spare"] - ms)
            yw.append(r["act"] - r["exp"] - me)
    bw, sew = cluster_se_slope(xw, yw, [r["tid"] for tid, g in mt.items() for r in g])
    p(f"   Same team, days with more vs fewer spares: {bw:+.1f} pts/day per spare player (se {sew:.1f}).")
    # control for the number of games: errors scale with how many players play
    xs = [r["spare"] for r in use]
    ratio = [(r["act"] - r["exp"]) / r["exp"] for r in use if r["exp"] > 0]
    br, ser = cluster_se_slope([r["spare"] for r in use if r["exp"] > 0], ratio, [r["tid"] for r in use if r["exp"] > 0])
    p(f"   As a share of the plan's points: {br:+.1%} per spare player (se {ser:.1%}).")
    p()

    # 2. starts: the mechanism
    p("2. THE MECHANISM: STARTS")
    sp_ = [r for r in use if r["spare"] >= 1]
    s0 = [r for r in use if r["spare"] == 0]
    for lab, g in (("no spare players", s0), ("1+ spare players", sp_)):
        if g:
            n = len(g)
            p(f"   {lab:>17}: {n:4d} team-days; plan counted {sum(r['st_plan'] for r in g)/n:.2f} starts, cover model {sum(r['st_cover'] for r in g)/n:.2f}, real {sum(r['starts'] for r in g)/n:.2f};"
              f" planned starters who sat {sum(r['sat'] for r in g)/n:.2f}/day, bench players who played in a lineup slot {sum(r['bench_in'] for r in g)/n:.2f}/day")
    p()

    # 3. which forecast fits better
    p("3. WHICH FORECAST MATCHES REAL POINTS BETTER (uncapped team-days)")
    def fit(g, key):
        n = len(g)
        e = [r["act"] - r[key] for r in g]
        return sum(e) / n, math.sqrt(sum(v * v for v in e) / n), sum(abs(v) for v in e) / n
    for lab, g in (("all teams", use), ("owner-adjusted (x eff)", use), ("Tommy (DRNK)", [r for r in use if r["tid"] == str(MY_ID)])):
        if not g:
            continue
        if lab.startswith("owner"):
            g = [dict(r, exp=r["exp"] * r["eff"], exp_cover=r["exp_cover"] * r["eff"]) for r in g]
        a, b_ = fit(g, "exp"), fit(g, "exp_cover")
        p(f"   {lab:>22} ({len(g):3d} days): plan     bias {a[0]:+6.1f}  rmse {a[1]:6.1f}  mae {a[2]:6.1f}")
        p(f"   {'':>22}            with cover bias {b_[0]:+6.1f}  rmse {b_[1]:6.1f}  mae {b_[2]:6.1f}")
    # does the cover version remove the spare-player slope?
    yc = [r["act"] - r["exp_cover"] for r in use]
    bc, sec = cluster_se_slope(x, yc, [r["tid"] for r in use])
    p(f"   Slope of (real minus cover forecast) on spare players: {bc:+.1f} pts/day (se {sec:.1f})  [plan: {b:+.1f}]")
    p()

    # 4. per matchup
    p("4. PER MATCHUP (all days incl. capped; plan = sum of first-run day forecasts)")
    hit = [(k, v) for k, v in cum.items()]
    n_hit = sum(1 for (mp, tid), v in hit if v >= PERIODS[mp]["cap"])
    p(f"   Real starts reached the games cap in {n_hit} of {len(hit)} team-matchups; DRNK: " +
      ", ".join(f"m{mp} {int(v)}/{PERIODS[mp]['cap']}" for (mp, tid), v in sorted(hit) if tid == str(MY_ID)) +
      "  (a team that reaches the cap anyway gains from cover only the quality of the covered start, not an extra game)")
    pm = defaultdict(list)
    for r in rows:
        pm[(r["mp"], r["tid"])].append(r)
    mrows = []
    for (mp, tid), g in sorted(pm.items(), key=lambda kv: (kv[0][0], int(kv[0][1]))):
        full = len(g) == sum(1 for d, m in DAYS if m == mp)
        e1 = sum(r["exp"] for r in g); e2 = sum(r["exp_cover"] if not r["capped"] else r["exp"] for r in g); a = sum(r["act"] for r in g)
        sp = sum(r["spare"] for r in g) / len(g)
        mrows.append({"mp": mp, "tid": tid, "sp": sp, "err": a - e1, "errc": a - e2, "full": full})
        if tid == str(MY_ID) or len(pm) <= 60:
            pass
    for mp in MATCHUPS:
        g = [m for m in mrows if m["mp"] == mp]
        if not g:
            continue
        p(f"   matchup {mp}: {len(g)} teams, full days {all(m['full'] for m in g)}; mean real-plan {sum(m['err'] for m in g)/len(g):+.1f}, mean real-cover {sum(m['errc'] for m in g)/len(g):+.1f}")
    for m in mrows:
        if m["tid"] == str(MY_ID):
            p(f"   DRNK matchup {m['mp']}: spare/day {m['sp']:.1f}, real-plan {m['err']:+.1f}, real-cover {m['errc']:+.1f}")
    fm = [m for m in mrows if m["full"]]
    if len(fm) > 3:
        bm, sem = cluster_se_slope([m["sp"] for m in fm], [m["err"] for m in fm], [m["tid"] for m in fm])
        p(f"   Across {len(fm)} team-matchups: real-plan vs average spare players a day: {bm:+.1f} pts per matchup per extra spare/day (se {sem:.1f})")
    p()

    # 5. what it is worth for DRNK and for drop decisions
    p("5. WHAT COVER IS WORTH FOR DRNK (uncapped days, model numbers)")
    mine = [r for r in use if r["tid"] == str(MY_ID)]
    if mine:
        gain = sum(r["exp_cover"] - r["exp"] for r in mine)
        nweeks = len({r["mp"] for r in mine})
        p(f"   Cover adds {gain:.0f} pts over {len(mine)} uncapped days in {nweeks} matchups = {gain / len(mine) * 7:.0f} per 7 days (before the games cap; extra starts also use cap room).")
        # drop cost: value of the lowest-ranked spare player under the cover model
        vals = []
        for r in mine:
            bench = [c for c in r["cands"] if not c["start"]]
            if not bench:
                continue
            worst = min(bench, key=lambda c: c["ef"])
            full, _ = cover_expected(r["cands"], rng, 1500)
            less, _ = cover_expected([c for c in r["cands"] if c["id"] != worst["id"]], rng, 1500)
            vals.append((r["d"], worst["name"], full - less))
        if vals:
            p(f"   Cover value of the weakest bench player on days he had a game: {sum(v for *_, v in vals)/len(vals):.1f} pts/day over {len(vals)} days (plan counts 0).")
            for d, nm, v in vals[-8:]:
                p(f"     {d} {nm:<24} {v:5.1f}")
    allv = []
    for r in use:
        bench = [c for c in r["cands"] if not c["start"]]
        if bench:
            worst = min(bench, key=lambda c: c["ef"])
            full, _ = cover_expected(r["cands"], rng, 800)
            less, _ = cover_expected([c for c in r["cands"] if c["id"] != worst["id"]], rng, 800)
            allv.append(full - less)
    if allv:
        p(f"   League-wide: weakest bench player with a game is worth {sum(allv)/len(allv):.1f} pts on such a day ({len(allv)} team-days).")
    p()
    OUT.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
