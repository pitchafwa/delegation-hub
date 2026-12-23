"""Live side of the availability model: for a player listed on today's official injury report, work out the STATE that the table in availability_table.json
is conditioned on:  first (not listed in the previous 7 days), played (listed before and played his last game), missed (listed before and missed it).
Sources: the previous days' 5:30 PM official reports (nba_injury_reports.py) and ESPN's public per-player game log.  Every step fails soft: unknown -> None,
and the plan falls back to the pooled rate for that status.
"""
import json
import re
import sys
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nba_injury_reports as NIR

ET = ZoneInfo("America/New_York")
_T = json.load(open(Path(__file__).resolve().parent / "availability_table.json"))["table"]
HDR = {"User-Agent": "Mozilla/5.0"}
_prior_cache = {}


def p_table(status, tier, state):
    """P(play) for an official status; tier 'rotation'|'bench'; state 'first'|'played'|'missed'|None (None = pooled). Returns None if the status is not in the table."""
    if status == "Out":
        return _T["Out|any|all"]["p"]
    for st in ([state] if state else []) + ["all"]:
        v = _T.get(f"{status}|{tier}|{st}")
        if v:
            return v["p"]
    return None


def _report(d):
    """parsed rows (game_date, key, status) of the 5:30 PM report on date d, cached; tries the 15-minute file name, then the hourly one"""
    if d in _prior_cache:
        return _prior_cache[d]
    rows = []
    c = NIR.fetch(d, 5, 30, "PM")
    if not c:
        for s in ("05PM",):
            try:
                r = requests.get(f"https://ak-static.cms.nba.com/referee/injury/Injury-Report_{d.isoformat()}_{s}.pdf", headers=HDR, timeout=30)
                if r.status_code == 200 and r.content[:4] == b"%PDF":
                    c = r.content
            except Exception:
                pass
    if c:
        try:
            rows = [(g, k, s) for g, k, s in NIR.parse_pdf(c) if g == d.isoformat()]
        except Exception:
            rows = []
    _prior_cache[d] = rows
    return rows


def prior_listings(today, days=7):
    """{player key: (game_date, status)} = his most recent listing on a report in the previous `days` days (before today)"""
    out = {}
    for k in range(days, 0, -1):
        d = today - timedelta(days=k)
        for g, key, status in _report(d):
            out[key] = (g, status)
    return out


_gl_cache = {}


def game_dates(espn_id):
    """{ET date iso: minutes} for the games the player has actually played, from ESPN's public game log; None if unavailable"""
    if espn_id in _gl_cache:
        return _gl_cache[espn_id]
    res = None
    try:
        j = requests.get(f"https://site.web.api.espn.com/apis/common/v3/sports/basketball/nba/athletes/{espn_id}/gamelog", headers=HDR, timeout=30).json()
        ev = j.get("events", {})
        res = {}
        for st in j.get("seasonTypes", []):
            for cat in st.get("categories", []):
                for e in cat.get("events", []):
                    meta = ev.get(e["eventId"])
                    if not meta:
                        continue
                    d = datetime.fromisoformat(meta["gameDate"].replace("Z", "+00:00")).astimezone(ET).date().isoformat()
                    try:
                        mins = float(e["stats"][0])
                    except Exception:
                        mins = 1.0
                    res[d] = mins
    except Exception:
        res = None
    _gl_cache[espn_id] = res
    return res


def state_for(key, espn_id, today, prior):
    """'first' | 'played' | 'missed' | None"""
    p = prior.get(key)
    if p is None:
        return "first"
    g, status = p
    if status == "Out":
        return "missed"
    dates = game_dates(espn_id)
    if dates is None:
        return None
    return "played" if dates.get(g, 0) > 0 else "missed"


_team_days = {}


def games_missed(espn_id, team, today, start):
    """team games in a row this player has missed before today: his ESPN game log against the season schedule, from `start` (the opener) on; None if unknown.
    2026-12-23: replaces out_streak wherever a player's id is known. out_streak stops at the first day his team is off, so it was too short for 36 of 41 players then
    listed out. On this season's logged injuries the return forecasts miss about 15% less with this count (games_missed_check.py)."""
    if today < start:
        return 0
    if not _team_days:
        try:
            from team_abbr import canon
            f = Path(__file__).resolve().parents[2] / "dashboard" / "nba_schedule.json"
            for ds, gl in json.load(open(f, encoding="utf-8"))["games"].items():
                for g in gl:
                    for t in g[:2]:
                        if t != "TBD":
                            _team_days.setdefault(canon(t), set()).add(ds)
        except Exception as ex:
            print("games missed: schedule unavailable:", ex)
    tds = [d for d in _team_days.get(team, ()) if start.isoformat() <= d < today.isoformat()]
    dates = game_dates(int(espn_id)) if espn_id and tds else None
    if dates is None:
        return None
    last = max((d for d, v in dates.items() if v > 0 and d < today.isoformat()), default="")
    return sum(1 for d in tds if d > last)


def games_out(key, espn_id, team, today, start):
    """games out so far for the return curves (injury_advisor.out_curve), at least 1; the injury-report count when his game log is unavailable"""
    n = games_missed(espn_id, team, today, start)
    return max(1, n if n is not None else out_streak(key, today))


def prefetch(ids):
    """load many players' game logs at once (cached for the calls above)"""
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(8) as ex:
        list(ex.map(game_dates, {int(i) for i in ids if i}))


def out_streak(key, today, max_days=7):
    """number of consecutive listings as Out ending today (today counts as 1), read from the previous days' 5:30 PM reports; capped at max_days + 1.
    Stops at the first day his team is off: use games_missed when the player's id is known."""
    n = 0
    for k in range(1, max_days + 1):
        d = today - timedelta(days=k)
        rows = _prior_cache.get(d)
        if rows is None:
            rows = _report(d)
        st = [s for g, kk, s in rows if kk == key]
        if not st:
            if not rows:              # no report that day (off day league-wide): skip it
                continue
            break
        if st[-1] != "Out":
            break
        n += 1
    return n + 1
