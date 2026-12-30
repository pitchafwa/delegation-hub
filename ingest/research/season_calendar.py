"""The season's dates, derived instead of typed in once a year.

What used to be hard-coded in about eight scripts (opener date, the 6/7/14-day matchup lengths, last fantasy week, playoff weeks, season-end year) now comes from here.

Rules (they reproduce the calendar confirmed against ESPN's real scoreboard on 2026-09-27: matchup 1 = Oct 20-25, matchups 2-17 = Mon-Sun weeks, matchup 18 = the 14-day
All-Star matchup Feb 15-28, matchups 19-22 = Mon-Sun weeks with the playoffs = 20-22):
  * the OPENER is the first game date in dashboard/nba_schedule.json (the current season's NBA schedule);
  * matchup 1 runs from the opener through the first Sunday;
  * after that, Monday-Sunday weeks. ESPN's fantasy season has M matchup periods in total (regular-season count + playoff rounds); M-1 normal weeks after the opener plus ONE extra
    week that is merged into the lightest regular-season week (the All-Star break: fewest NBA games), giving that matchup 14 days. Total scoring periods = opener days + 7 x M.
  * playoff weeks = the last `rounds` periods; rounds come from ESPN's playoffTeamCount (6 teams = 3 rounds);
  * cap (games-played limit) = ESPN's per-scoring-period limit (lineupSlotStatLimits, 40/7) x the matchup's days on which ESPN'S OWN pro schedule lists a game, rounded to
    the nearest whole number (2026-11-02, Tommy: week 1's 34.29 behaved as 34, RIP's 34 games were flagged limitExceeded; election-day week 3 has 6 game days = 34, not 40).
    ESPN's days, not the NBA's (2026-12-07, Tommy): the NBA Cup final is on the NBA schedule but counts for no stats and ESPN leaves it off, so Cup week 8 is 29, not 34.
    The dates are saved as espn_game_dates and reused if ESPN can't be read; the NBA schedule is only the last resort.
ESPN supplies the counts (matchupPeriodCount, playoffTeamCount, finalScoringPeriod) when a league object is available (refresh(lg), run early in the workflows); the result is
written to dashboard/season_calendar.json so scripts without ESPN access (schedule plan, draft data, alerts) read the same answer. If that file and ESPN are both unavailable the
defaults below are used (19 regular matchups + 3 playoff rounds, as this league is set up).
"""
import json
import math
from datetime import date, timedelta
from pathlib import Path

HUB = Path(__file__).resolve().parent.parent.parent / "dashboard"
CAL_PATH = HUB / "season_calendar.json"
CAP_PER_7 = 40.0
DEFAULT_REGULAR, DEFAULT_ROUNDS = 19, 3


def _schedule_days():
    sched = json.load(open(HUB / "nba_schedule.json", encoding="utf-8"))["games"]
    return {date.fromisoformat(d): len(g) for d, g in sched.items()}


def rounds_for(teams):
    return 1 if teams <= 2 else (2 if teams <= 4 else 3)


def compute(regular=DEFAULT_REGULAR, rounds=DEFAULT_ROUNDS, games_by_day=None, cap_per_day=CAP_PER_7 / 7.0, adds_per_day=8 / 7.0, espn_dates=None):
    games_by_day = games_by_day or _schedule_days()
    opener = min(games_by_day)
    m_total = regular + rounds
    first_end = opener + timedelta(days=(6 - opener.weekday()) % 7)        # through the first Sunday
    weeks, d = [], first_end + timedelta(days=1)
    for _ in range(m_total):                                                # M Monday-Sunday weeks after the opener; one gets merged, leaving M-1 + the opener = M periods
        weeks.append((d, d + timedelta(days=6)))
        d += timedelta(days=7)
    eligible = range(0, m_total - rounds - 1)                               # a regular-season week that has a following week to merge into

    def n_games(i):
        a, b = weeks[i]
        return sum(games_by_day.get(a + timedelta(days=k), 0) for k in range(7))
    # the All-Star break = the longest run of days with no NBA games; the Monday-Sunday week it starts in is merged with the next week (ESPN's 14-day matchup).
    # (Not simply the lightest week: the NBA Cup knockout week looks sparse too while its games are still TBD.) Fallback with no clear break: the lightest eligible week.
    best_run, run_start, run_len, cur_len, cur_start = None, None, 0, 0, None
    d0, d1 = weeks[0][0], weeks[max(eligible)][1]
    day = d0
    while day <= d1:
        if games_by_day.get(day, 0) == 0:
            if cur_len == 0:
                cur_start = day
            cur_len += 1
            if cur_len > run_len:
                run_len, run_start = cur_len, cur_start
        else:
            cur_len = 0
        day += timedelta(days=1)
    merge = None
    if run_len >= 3 and run_start is not None:
        merge = next((i for i in eligible if weeks[i][0] <= run_start <= weeks[i][1]), None)
    if merge is None:
        merge = min(eligible, key=lambda i: (n_games(i), i))
    spans = [(opener, first_end)]
    i = 0
    while i < len(weeks):
        a, b = weeks[i]
        if i == merge:
            b = weeks[i + 1][1]
            i += 1
        spans.append((a, b))
        i += 1
    periods = []
    for k, (a, b) in enumerate(spans, start=1):
        n = (b - a).days + 1
        span = [a + timedelta(days=i) for i in range(n)]
        gd = sum(1 for x in span if (x.isoformat() in espn_dates if espn_dates else games_by_day.get(x, 0) > 0))
        periods.append({"id": k, "start": a.isoformat(), "end": b.isoformat(), "days": n, "game_days": gd, "cap": games_cap(gd, cap_per_day), "adds": games_cap(gd, adds_per_day),
                        "cap_exact": round(cap_per_day * gd, 2), "playoff": k > m_total - rounds})
    return {"opener": opener.isoformat(), "periods": periods, "last_week": len(periods), "regular_weeks": regular, "playoff_rounds": rounds,
            "playoff_weeks": [p["id"] for p in periods if p["playoff"]], "final_scoring_period": sum(p["days"] for p in periods)}


def _schedule_days_iso():
    return {d.isoformat() for d, n in _schedule_days().items() if n > 0}


def games_cap(game_days, cap_per_day=CAP_PER_7 / 7.0):
    """ESPN's per-matchup limit (games played, or adds with the adds-per-day rate): per-day limit x days with NBA games, rounded to the nearest whole number"""
    return int(math.floor(cap_per_day * game_days + 0.5))     # nearest whole number: ESPN shows 7 adds for 6 game days x 8/7 = 6.86 (2026-11-02), and 34 games for 34.29


def espn_game_dates(lg, first_day):
    """the dates on which ESPN's pro schedule lists at least one NBA game (scoring period 1 = the opener)"""
    teams = lg.espn_request.get_pro_schedule()["settings"]["proTeams"]
    sps = {int(k) for t in teams for k, v in (t.get("proGamesByScoringPeriod") or {}).items() if v}
    return sorted((first_day + timedelta(days=sp - 1)).isoformat() for sp in sps)


def load():
    """the saved calendar (written by refresh) or, failing that, one computed from the NBA schedule alone"""
    if CAL_PATH.exists():
        try:
            return json.load(open(CAL_PATH, encoding="utf-8"))
        except Exception:
            pass
    return compute()


def verify_against_espn(lg, cal):
    """compare the first and last scoring period of every REGULAR-SEASON matchup with the matchup number ESPN's own scoreboard reports for that day (ESPN publishes it for future
    days too). Playoff periods are skipped: ESPN has no playoff matchups until the bracket exists. Returns (all matched, list of mismatches)."""
    sp, bad = 1, []
    for p in cal["periods"]:
        if p["playoff"]:
            break
        for probe in (sp, sp + p["days"] - 1):
            raw = lg.espn_request.league_get(params={"view": "mBoxscore", "scoringPeriodId": probe})
            # the schedule lists every matchup of the season; the one that is ON that day is the one carrying rosters for that scoring period
            ids = {m.get("matchupPeriodId") for m in raw.get("schedule", []) if m.get("matchupPeriodId") is not None
                   and ((m.get("home") or {}).get("rosterForCurrentScoringPeriod") or (m.get("away") or {}).get("rosterForCurrentScoringPeriod"))}
            if ids != {p["id"]}:
                bad.append(f"matchup {p['id']}: scoring period {probe} is {sorted(ids) or 'unscheduled'} in ESPN")
        sp += p["days"]
    return (not bad), bad


def refresh(lg):
    """read ESPN's counts, compute, sanity-check against ESPN's own final scoring period, verify against ESPN's scoreboard (only when the calendar changed or was never verified:
    it is ~40 requests), and save. Returns the calendar dict (cal['verified'] True when every regular-season matchup boundary matches ESPN)."""
    regular, rounds, final_sp = DEFAULT_REGULAR, DEFAULT_ROUNDS, None
    try:
        ss = lg.espn_request.league_get(params={"view": ["mSettings"]})["settings"]["scheduleSettings"]
        regular = int(ss.get("matchupPeriodCount") or regular)
        rounds = rounds_for(int(ss.get("playoffTeamCount") or 6))
        final_sp = (lg.espn_request.league_get(params={"view": ["mStatus"]}).get("status") or {}).get("finalScoringPeriod")
    except Exception as ex:
        print("season_calendar: could not read ESPN's schedule settings, using defaults:", repr(ex)[:80])
    cap_per_day = CAP_PER_7 / 7.0
    try:                                                     # the games-played limit straight from ESPN (statId 42 = games played), so a league change is picked up
        lim = lg.espn_request.league_get(params={"view": ["mSettings"]})["settings"]["rosterSettings"]["lineupSlotStatLimits"]
        cap_per_day = float(next(v["limitValue"] for v in lim.values() if int(v.get("statId", -1)) == 42))
    except Exception as ex:
        print("season_calendar: could not read ESPN's games-played limit, using 40 per 7 days:", repr(ex)[:80])
    adds_per_day = 8 / 7.0
    try:                                                     # the adds allowance per scoring period, also from ESPN (matchupAcquisitionLimit)
        adds_per_day = float(lg.espn_request.league_get(params={"view": ["mSettings"]})["settings"]["acquisitionSettings"]["matchupAcquisitionLimit"])
    except Exception as ex:
        print("season_calendar: could not read ESPN's adds limit, using 8 per 7 days:", repr(ex)[:80])
    old = None
    try:
        old = json.load(open(CAL_PATH, encoding="utf-8")) if CAL_PATH.exists() else None
    except Exception:
        old = None
    dates = None
    try:
        dates = espn_game_dates(lg, min(_schedule_days()))
    except Exception as ex:
        print("season_calendar: could not read ESPN's pro schedule, keeping the last saved game days:", repr(ex)[:80])
    dates = dates or (old or {}).get("espn_game_dates")
    cal = compute(regular, rounds, cap_per_day=cap_per_day, adds_per_day=adds_per_day, espn_dates=set(dates or ()))
    if dates:
        cal["espn_game_dates"] = dates
    cal["cap_per_day"], cal["adds_per_day"] = round(cap_per_day, 6), round(adds_per_day, 6)
    if final_sp and int(final_sp) != cal["final_scoring_period"]:
        print(f"season_calendar WARNING: computed {cal['final_scoring_period']} scoring periods but ESPN says {final_sp}; check the matchup lengths")
        cal["warning"] = f"ESPN final scoring period {final_sp} != computed {cal['final_scoring_period']}"
    if old and old.get("periods") == cal["periods"] and old.get("espn_game_dates") == cal.get("espn_game_dates") and old.get("verified") and not cal.get("warning"):
        return old
    try:
        ok, bad = verify_against_espn(lg, cal)
        cal["verified"], cal["mismatches"] = bool(ok and not cal.get("warning")), bad[:6]
        print("season_calendar: verified against ESPN's scoreboard" if cal["verified"] else f"season_calendar: NOT verified: {bad[:3]}")
    except Exception as ex:
        cal["verified"], cal["mismatches"] = False, [f"verification failed: {repr(ex)[:80]}"]
    CAL_PATH.write_text(json.dumps(cal, separators=(",", ":")), encoding="utf-8")
    return cal


# ---- helpers the scripts use
def opener(cal=None):
    return date.fromisoformat((cal or load())["opener"])


def season(cal=None):
    """ESPN's seasonId of the season on file (its opener's year + 1). Everything that follows our matchups uses this, not the July 1 label: over the summer the label says next season,
    which ESPN has not opened yet. build_week_plan.py moves the calendar on (2026-12-30)."""
    return opener(cal).year + 1


def over(today=None, cal=None):
    """our title week has ended and the next season has not been set up yet: the weekly jobs leave the final pages as they are"""
    from season import _today
    return (today or _today()) > date.fromisoformat((cal or load())["periods"][-1]["end"])


def next_open():
    """once our season is over: the new season's league if it can start (the NBA schedule on file is the new one and ESPN has the league with players on its rosters), else None"""
    from new_season import open_league
    from season import current_season_id
    new = current_season_id()
    if new == season() or min(_schedule_days()).year != new - 1:
        return None
    lg, sid = open_league(new)
    return lg if sid == new else None


def bounds(cal=None):
    """[(id, start date, end date)] like build_week_plan's old BOUNDS"""
    return [(p["id"], date.fromisoformat(p["start"]), date.fromisoformat(p["end"])) for p in (cal or load())["periods"]]


def verified(cal=None):
    return bool((cal or load()).get("verified"))


def first_tip(cal=None):
    """(date, 'HH:MM' UTC) of the earliest tip-off on the opener, from the NBA schedule file"""
    from datetime import datetime
    o = opener(cal)
    sched = json.load(open(HUB / "nba_schedule.json", encoding="utf-8"))["games"].get(o.isoformat(), [])
    # tip strings are UTC 'HH:MM' (newer files add a trailing 'Z'); a tip before 10:00 UTC is the same ET evening but the NEXT UTC date, so sort on the real UTC time
    from datetime import timedelta
    tips = []
    for g in sched:
        if len(g) > 2 and g[2]:
            hm = str(g[2]).rstrip("Z")[:5]
            d = o + timedelta(days=1) if int(hm[:2]) < 10 else o
            tips.append((d, hm))
    if not tips:
        return o, None
    return min(tips)


def lengths(cal=None):
    return [p["days"] for p in (cal or load())["periods"]]


if __name__ == "__main__":
    c = compute()
    print("opener", c["opener"], "| periods", len(c["periods"]), "| final scoring period", c["final_scoring_period"], "| playoffs", c["playoff_weeks"])
    for p in c["periods"]:
        print(f"  {p['id']:2d}  {p['start']} to {p['end']}  {p['days']:2d} days  cap {p['cap']}" + ("  PLAYOFF" if p["playoff"] else ""))
