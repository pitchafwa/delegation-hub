"""Lineup autopilot (2026-12-28, Tommy, for vacations): sets his ESPN lineup to the plan's starters by itself. OFF unless dashboard/autopilot.json says "on" (switch on the site ->
autopilot.yml). It never adds, drops, trades, claims or touches an IR slot: the only thing it can send is set_lineup.write_lineup(), whose lineup_only() check refuses every
request that is not a current player moving between the lineup and the bench.

  python research/autopilot.py --out DIR            one run (does nothing when the switch is off)
  python research/autopilot.py --out DIR --dry-run  works out the moves and sends nothing, whatever the switch says

Runs from set-lineup.yml (mode autopilot): after every plan build (refresh-league, refresh-gameday) and when alerts.py sees a starter ruled out. Each run covers today and the rest of
the matchup, so a missed run still leaves a sensible lineup. Exit code 1 = today's lineup could not be set (the workflow then asks alerts.py for one phone alert a day).
"""
import json
import sys
import time
from datetime import date, datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import set_lineup as SL

KEEP = 40            # changes kept for the site
RETRY_WAIT = 20      # seconds before a failed day is tried once more


def cover_scratches(cur, elig, want, plays, locked_teams, team_of, hold, is_out, value):
    """the plan's starters with every ruled-out one (game not started) replaced by the best bench player who can still fill in, sliding other starters if needed.
    A scratch nobody can cover keeps his slot. value: points if he plays (start/sit never discounts by the chance of playing)."""
    locked = {p for p in cur if team_of.get(p) in locked_teams}
    want = dict(want)
    outs = [p for p in want if p in cur and p in plays and is_out(p)]      # also after his own tip: his cover may play later and must stay in
    covering = sum(1 for p in locked if p in plays and p not in want and cur[p][1] in SL.SLOT_CAP)
    for o in outs[:covering]:                                 # a cover whose game has started already took this start
        want.pop(o)
    outs = outs[covering:]
    pool = sorted((p for p in cur if p in plays and p not in want and p not in locked and cur[p][1] != "IR" and not is_out(p)), key=lambda p: -value(p))
    probs = lambda w: len(SL.minimal_moves(cur, elig, w, plays, True, locked_teams, team_of, hold)[1])
    for o in outs:
        rest = {p: s for p, s in want.items() if p != o}
        base = probs(rest)
        b = next((p for p in pool if probs({**rest, p: want[o]}) <= base), None)
        if b is not None:
            want = {**rest, b: want[o]}
            pool.remove(b)
    return want


def late_news(me):
    """hook for set_lineup.fresh_day_moves: swaps today's scratches out, from ESPN's status right now and the NBA's official report"""
    import alerts as A
    lvl = {p["id"]: p.get("tonight") or p.get("level") or 0 for p in me["roster"]}

    def hook(cur, elig, want, plays, locked_teams, team_of, hold, status):
        key = {p: A.norm(v[0]).replace(" ", "") for p, v in cur.items()}
        off = A.official_today(set(key.values()))
        return cover_scratches(cur, elig, want, plays, locked_teams, team_of, hold, lambda p: A.ruled_out(status.get(p), off.get(key[p])), lambda p: lvl.get(p, 0))
    return hook


def plan_problem(d, me, sched):
    """why a plan day must not be trusted (2026-10-27: a failed schedule fetch planned no games and said bench everyone), or None"""
    if d.get("locked"):
        return None
    if sched.get("games", {}).get(d["date"]) and not d.get("nba_teams"):
        return "the plan is missing that day's NBA games"
    if not d["start"] and any(d["date"] in p.get("games", []) and not p.get("ir") and p.get("status") not in ("OUT", "INJURY_RESERVE", "SUSPENSION") for p in me["roster"]):
        return "the plan starts nobody although you have players with games"
    return None


def run(lg, dry=False, today=None, wait=RETRY_WAIT):
    """returns (today ok, message, {date: moves sent}, {date: scoring period})"""
    W, SP = SL.load("week_plan.json"), SL.load("schedule_plan.json")
    me = next(t for t in W["teams"] if t["abbrev"] == W["my_abbrev"])
    today = today or datetime.now(SL.ET).date().isoformat()
    if W["matchup"]["start"] > today:
        return True, "The next matchup has not started.", {}, {}
    days = [d for d in me["days"] if d["date"] >= today]
    if not days or days[0]["date"] != today:
        return False, "The plan has no lineup for today.", {}, {}
    sched, first_day, hook = SL.load("nba_schedule.json"), date.fromisoformat(SP["calendar"][0]["start"]), late_news(me)
    done, sps, bad = {}, {}, {}
    for d in days:                                            # one bad day never stops the others
        ds = d["date"]
        why = plan_problem(d, me, sched)
        if why:
            bad[ds] = why
            continue
        sps[ds] = SL.scoring_period(date.fromisoformat(ds), first_day)
        for attempt in (0, 1):
            try:
                moves = SL.fresh_day_moves(lg, ds, hook)      # read again on a retry: the first try may have gone through
                if moves:
                    SL.write_lineup(lg, sps[ds], moves, team_id=me["id"], dry=dry)
                    done[ds] = moves
                bad.pop(ds, None)
                break
            except SL.RosterChanged as ex:                    # never keep writing on a roster that is changing
                return False, f"Stopped: {ex}", done, sps
            except Exception as ex:
                bad[ds] = str(ex)[:200]
                if attempt == 0:
                    time.sleep(wait)
    n = sum(len(m) for m in done.values())
    msg = f"{'Would make' if dry else 'Made'} {n} move{'' if n == 1 else 's'}." if n else "Nothing to change."
    if bad:
        msg += " Could not set " + "; ".join(f"{k}: {v}" for k, v in bad.items())
    return today not in bad, msg, done, sps


def main():
    import season_calendar as SCAL
    if SCAL.over():
        print("our season is over")
        return 0
    dry, out = "--dry-run" in sys.argv, Path(SL.arg("--out", "."))
    if not dry and not SL.autopilot_on():
        print("autopilot is off")
        return 0
    out.mkdir(parents=True, exist_ok=True)
    done, sps, now = {}, {}, datetime.now(timezone.utc).isoformat()
    try:
        import config
        from espn_api.basketball import League
        lg = League(league_id=config.LEAGUE_ID, year=SL.load("week_plan.json")["season"], espn_s2=config.ESPN_S2, swid=config.SWID)
        ok, msg, done, sps = run(lg, dry)
    except Exception as ex:
        ok, msg = False, f"Could not run: {type(ex).__name__}: {str(ex)[:160]}"
    print("RESULT:", msg)
    for ds, moves in done.items():
        for m in moves:
            print(f"  {ds} {m['name']} {m['from']} -> {m['to']}")
    if dry:
        return 0 if ok else 1
    f = out / "lineup_autopilot.json"
    try:
        old = json.loads(f.read_text(encoding="utf-8")).get("changes", [])
    except Exception:
        old = []
    new = [{"ts": now, "date": ds, "name": m["name"], "from": m["from"], "to": m["to"]} for ds, ms in done.items() for m in ms]
    f.write_text(json.dumps({"ts": now, "ok": ok, "message": msg, "changes": (new + old)[:KEEP], "run": SL.arg("--run-url")}, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    if done:                                                  # Undo on the site works for these too
        (out / "lineup_last_apply.json").write_text(json.dumps({"ts": now, "preview_hash": "autopilot", "days": [{"date": ds, "sp": sps[ds], "moves": ms} for ds, ms in done.items()]},
                                                               ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
