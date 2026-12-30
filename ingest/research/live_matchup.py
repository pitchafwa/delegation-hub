"""Live matchup tracker data: writes live_matchup.json (score so far, expected remaining points, win probability, and its history through the week).

Runs every 20 minutes from the alerts workflow (needs ESPN_S2 / SWID) and publishes the file to the `live-data` branch, which the page reads from raw.githubusercontent.com.
  score          ESPN's live matchup totals for the user's team and this week's opponent
  score          ESPN's LIVE totals (totalPointsLive: includes games in progress)
  expected rest  players in each team's ACTUAL lineup today: the unplayed share of their game (from ESPN's NBA scoreboard clock) x their level (tonight's projection when the plan has one)
                 x chance of playing for players not in yet, plus the plan's expected points for the days after today
  win chance     Phi( (margin now + today's expected remaining margin + 0.72 x the later days' expected margin) / sigma(days left) ), fit and checked on 2025-26
                 (win_prob_study.py: calibrated within ~2 points); today's part counts in full since 2026-11-25 (see TODAY COUNTS IN FULL below)
  the cap        starts so far vs the games-played cap (a locked lineup ends scoring for the week)
Test on last season:  LIVE_YEAR=2026 LIVE_DATE=2026-01-15 LIVE_MP=13 uv run python research/live_matchup.py --dry
"""
import json
import math
import os
import sys
import time
from types import SimpleNamespace
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config
from espn_api.basketball import League

sys.stdout.reconfigure(encoding="utf-8")
ET = ZoneInfo("America/New_York")
ROOT = Path(__file__).resolve().parent.parent.parent
DASH = ROOT / "dashboard"
RAW_URL = "https://raw.githubusercontent.com/pitchafwa/delegation-hub/live-data/live_matchup.json"
API_URL = "https://api.github.com/repos/pitchafwa/delegation-hub/contents/live_matchup.json?ref=live-data"
from season import current_season_id
YEAR = int(os.environ.get("LIVE_YEAR", current_season_id()))
import season_calendar as SCAL
SEASON_START = SCAL.opener() if YEAR == current_season_id() else {2026: date(2025, 10, 21)}.get(YEAR, SCAL.opener())      # derived for this season; last season's opener only for the --dry replay test
# the fantasy day runs until 6am ET: games that tip at 10:30pm still belong to that day's scoring period, so after midnight keep tracking them (2026-10-29)
TODAY = date.fromisoformat(os.environ["LIVE_DATE"]) if os.environ.get("LIVE_DATE") else (datetime.now(ET) - timedelta(hours=6)).date()
NOW = datetime.now(ET)
DRY = "--dry" in sys.argv
OUT = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else ROOT / "ingest" / "live_out" / "live_matchup.json"
MODEL = json.load(open(Path(__file__).resolve().parent / "win_prob_model.json"))
BETA = MODEL["beta"]
SIG = {int(k): v for k, v in MODEL["sigma"].items()}
Phi = lambda x: 0.5 * (1 + math.erf(x / math.sqrt(2)))
CAP7 = 40.0


def sigma(rem):
    if rem <= 0:
        return 1e-6
    if rem < 1:
        return SIG[1] * math.sqrt(rem)
    if rem <= 7:
        lo = int(rem)
        hi = min(7, lo + 1)
        return SIG[lo] + (SIG[hi] - SIG[lo]) * (rem - lo)
    return SIG[7] * math.sqrt(rem / 7.0)


ESPN_SB = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard"
GAME_INFO = {}             # canon team -> {state pre/in/post, clock text, tip} for today's games (filled by game_progress)


def game_progress():
    """canon NBA team -> share of its game still to play today (1.0 = not started, 0.0 = final), from ESPN's public NBA scoreboard (the NBA's own live feed blocks scripts).
    {} if unavailable: then a player counts as 'to play' until ESPN marks him as having played, which is the old behaviour."""
    from team_abbr import canon, is_cup_final
    evs = None
    for _try in range(3):                  # a failed fetch made every starter count as playing today: one-point win-chance drops of ~15 (2026-10-27/28)
        try:
            evs = requests.get(ESPN_SB, params={"dates": TODAY.strftime("%Y%m%d")}, timeout=20).json().get("events", [])
            if evs:
                break
        except Exception as ex:
            print("NBA scoreboard unavailable:", repr(ex)[:80])
        time.sleep(4)
    evs = [e for e in (evs or []) if not is_cup_final(e)]       # the NBA Cup final does not count in fantasy
    if not evs:
        return {}
    out = {}
    GAME_INFO.clear()
    for e in evs:
        c = e["competitions"][0]
        st = c["status"]
        state = st["type"]["state"]
        info = {"state": state, "clock": (st.get("type") or {}).get("shortDetail") or "", "tip": e.get("date"), "event": e.get("id"),
                "per": int(st.get("period") or 0), "secs": float(st.get("clock") or 0.0)}
        sc = {canon(t["team"]["abbreviation"]): float(t.get("score") or 0) for t in c["competitors"]}
        for t in c["competitors"]:
            ab = canon(t["team"]["abbreviation"])
            GAME_INFO[ab] = dict(info, marg=sc[ab] - sum(v for k, v in sc.items() if k != ab))
        if state == "pre":
            left = 1.0
        elif state == "post":
            left = 0.0
        else:
            per = int(st.get("period") or 1)
            secs = float(st.get("clock") or 0.0)
            left = max(0.0, ((4 - per) * 720 + secs) / 2880.0) if per <= 4 else max(0.0, secs / 2880.0)    # overtime: at most five more minutes
        for t in c["competitors"]:
            out[canon(t["team"]["abbreviation"])] = left
    return out


# LIVE IN-GAME FINAL PROJECTION (2026-10-31, Tommy; live_proj_study.py / live_proj_fit.py: 600 games of 2025-26 replayed from play-by-play, 180 held out).
# final = points so far + expected remaining minutes x scoring rate. The rate is his pregame points per DELCO minute, moved toward tonight's rate only by
# minutes / (minutes + K) with K = 120: tonight's hot or cold start predicts almost nothing beyond the pregame rate. Remaining minutes come from a fitted
# regression by game phase (pregame minutes left, his minutes pace tonight, score margin x time, fouls). Held-out error 6.49 vs 6.60 for the old
# "pregame x share of game left" and 10.0 for naive pace (hot first quarters: naive pace 121, actual 49, this model 49).
LPM = json.load(open(Path(__file__).resolve().parent / "live_proj_model.json", encoding="utf-8"))
try:
    RD_MIN = {int(r["id"]): (r.get("dmin") or r.get("m10") or r.get("s_min")) for r in json.load(open(DASH / "redraft_data.json", encoding="utf-8"))["players"]}
except Exception:
    RD_MIN = {}


def live_final(e, gi, pre):
    """projected final fantasy points for a player in a game in progress; None when his pregame minutes are unknown"""
    pre_min = RD_MIN.get(int(e["id"])) if e.get("id") is not None else None
    if not pre_min or not pre or gi.get("per", 0) < 1:
        return None
    per, secs = gi["per"], gi.get("secs", 0.0)
    t = min(47.99, (per - 1) * 12 + (720 - secs) / 60.0) if per <= 4 else 47.99
    ef = t / 48.0
    mn, fp, pf, am = e.get("mn", 0.0), e["pts"], e.get("pf", 0.0), abs(gi.get("marg", 0.0))
    x = [pre_min * (1 - ef), mn / max(ef, 1 / 48) * (1 - ef), am * ef, am * ef * ef, max(am - 15, 0) * ef, pf * (1 - ef), (pf >= 5) * (1 - ef),
         (pf >= 4) * (1 - ef) * (ef < 0.75), mn * (1 - ef)]
    a_, b_ = next((a, b) for a, b in LPM["phases"] if a <= t < b)
    m = LPM["rem_min"][f"{a_}-{b_}"]
    rem = min(max(sum(c * v for c, v in zip(m["coef"], x)) + m["intercept"], 0.0), 48 - t)
    if per > 4:
        rem = min(rem, secs / 60.0)
    if pf >= 6:                                             # fouled out
        rem = 0.0
    rp = pre / pre_min
    rg = fp / mn if mn > 0 else rp
    w = mn / (mn + LPM["K"])
    return fp + rem * (w * rg + (1 - w) * rp)


_BOX = {}


def ruled_out(event):
    """ESPN athlete ids listed as Out on the game's own page (ESPN game summary 'injuries'), which updates at tip-off even when the fantasy injury tag lags.
    ESPN athlete ids are the fantasy player ids. Empty set if unavailable."""
    if not event:
        return set()
    if event not in _BOX:
        try:
            j = requests.get("https://site.api.espn.com/apis/site/v2/sports/basketball/nba/summary", params={"event": event}, timeout=20).json()
            _BOX[event] = {int(i["athlete"]["id"]) for t in j.get("injuries", []) for i in t.get("injuries", []) if str(i.get("status", "")).lower() == "out"}
        except Exception as ex:
            print("game summary unavailable:", repr(ex)[:80])
            _BOX[event] = set()
    return _BOX[event]


def load(name):
    p = DASH / name
    return json.load(open(p, encoding="utf-8")) if p.exists() else None


def main():
    if SCAL.over() and not os.environ.get("LIVE_YEAR"):
        return print("our season is over: nothing to track")
    if TODAY < SEASON_START and not os.environ.get("LIVE_YEAR"):
        print("before the season: nothing to track")
        return
    W = load("week_plan.json") or {}
    plan_ok = W.get("season") == YEAR
    my_ab = W.get("my_abbrev", "DRNK")
    lg = League(league_id=config.LEAGUE_ID, year=YEAR, espn_s2=config.ESPN_S2, swid=config.SWID)
    raw = lg.espn_request.league_get(params={"view": ["mMatchupScore", "mTeam"]})
    teams = {t["id"]: (t.get("abbrev") or t.get("name") or str(t["id"])) for t in raw["teams"]}
    names = {t["id"]: ((t.get("location", "") + " " + t.get("nickname", "")).strip() or t.get("name", "")) for t in raw["teams"]}
    my_id = next((i for i, a in teams.items() if a == my_ab), None)
    if my_id is None:
        print("cannot find my team")
        return
    # the matchup that contains the fantasy day (late on the last night of a matchup ESPN may already show the next one)
    mp = int(os.environ.get("LIVE_MP") or next((i for i, a_, b_ in SCAL.bounds() if a_ <= TODAY <= b_), None) or raw.get("status", {}).get("currentMatchupPeriod") or 0)
    m = next((x for x in raw["schedule"] if x.get("matchupPeriodId") == mp and "away" in x and my_id in (x["home"]["teamId"], x["away"]["teamId"])), None)
    if m is None:
        print("no matchup found for period", mp)
        return
    mine_side, opp_side = ("home", "away") if m["home"]["teamId"] == my_id else ("away", "home")
    opp_id = m[opp_side]["teamId"]
    week_games = [x for x in raw["schedule"] if x.get("matchupPeriodId") == mp and "away" in x and "home" in x]      # the whole league's matchups this week
    _sides = [x[k] for x in week_games for k in ("home", "away")]
    pts = {t["teamId"]: float(t.get("totalPointsLive") or t.get("totalPoints") or 0) for t in _sides}
    by_sp = {t["teamId"]: t.get("pointsByScoringPeriod") or {} for t in _sides}
    if os.environ.get("LIVE_DATE"):                              # testing on a finished season: only count periods up to the test date
        lim = (TODAY - SEASON_START).days + 1
        for tid in pts:
            pts[tid] = float(sum(v for k, v in by_sp[tid].items() if int(k) <= lim))
    plan_match = plan_ok and W["matchup"]["id"] == mp
    days = [date.fromisoformat(d) for d in W["matchup"]["days"]] if plan_match else None
    if days is None:                                        # no matching plan: infer the week from the scoring periods ESPN has scored so far
        sp_keys = sorted(int(k) for k in by_sp[my_id])
        first = SEASON_START + timedelta(days=(sp_keys[0] - 1)) if sp_keys else TODAY
        days = [first + timedelta(days=i) for i in range(7)]
    if plan_match:
        cap = W["matchup"]["cap"]
    else:                                                   # the saved calendar's cap for this matchup (counted on ESPN's game days)
        import season_calendar as _SC
        cap = float(next(p["cap"] for p in _SC.load()["periods"] if p["id"] == mp))
    sp_of = lambda d: (d - SEASON_START).days + 1
    today_sp = sp_of(TODAY)

    def box(sp):
        b = lg.espn_request.league_get(params={"view": "mBoxscore", "scoringPeriodId": sp})
        res = {tid: [] for tid in teams}
        for mm in b.get("schedule", []):
            if mm.get("matchupPeriodId") != mp:
                continue
            for side in ("home", "away"):
                t = mm.get(side, {})
                if t.get("teamId") not in res:
                    continue
                for e in (t.get("rosterForCurrentScoringPeriod") or {}).get("entries", []):
                    pl = e.get("playerPoolEntry", {}).get("player", {})
                    st = [s for s in pl.get("stats", []) if s.get("scoringPeriodId") == sp and s.get("statSourceId") == 0]
                    played = bool(st and st[0].get("stats", {}).get("42", 0))
                    ss = st[0].get("stats", {}) if st else {}
                    res[t["teamId"]].append(dict(id=pl.get("id"), name=pl.get("fullName"), slot=e.get("lineupSlotId"), played=played, pts=(st[0].get("appliedTotal") if st else None) or 0.0,
                                                 status=pl.get("injuryStatus"), team=pl.get("proTeamId"), mn=float(ss.get("40") or 0.0), pf=float(ss.get("9") or 0.0)))
        return res

    # ---- starts so far (past days + players who already played today)
    starts = {tid: 0 for tid in teams}
    sb = {tid: 0 for tid in teams}                       # starts at the START of today: ESPN checks the games cap at the start of each day
    today_box = None
    boxes = {}
    for d in days:
        if d > TODAY:
            break
        b = box(sp_of(d))
        boxes[d] = b
        if d == TODAY:
            today_box = b
        for tid in teams:
            n_ = sum(1 for e in b[tid] if e["slot"] is not None and e["slot"] <= 11 and e["played"])
            starts[tid] += n_
            if d < TODAY:
                sb[tid] += n_
    # ---- history (kept on the live-data branch between runs)
    # A failed read must not count as "no history yet": that published an empty chart over the good one (2026-11-04 19:55 UTC). Retry, then skip this run and leave the last
    # published file alone; the next run is 5 minutes away. Only a matchup never published before starts from nothing.
    hist, prev_proj, prev_league, prev = [], {}, {}, None
    for _try in range(4):
        try:
            # GitHub's API first: the raw address serves a newly published file about 5 minutes late (measured 2026-11-05), so each run built on an old copy and lost readings
            _tok = os.environ.get("GITHUB_TOKEN")
            _r = requests.get(API_URL + f"&t={int(NOW.timestamp())}{_try}", timeout=20, headers={"Accept": "application/vnd.github.raw+json", **({"Authorization": f"Bearer {_tok}"} if _tok else {})}) if _try < 3 \
                else requests.get(RAW_URL + f"?t={int(NOW.timestamp())}{_try}", timeout=20)
            _r.raise_for_status()
            prev = _r.json()
            break
        except Exception as ex:
            print("could not read the last published file:", ex)
            if _try < 3:
                time.sleep(5 * (_try + 1))
    if prev is None:
        _led = ROOT / "ledger" / f"live-{TODAY.strftime('%Y-%m')}.jsonl"
        if _led.exists() and f'"matchup":{mp},' in _led.read_text(encoding="utf-8"):
            print("skipping this run so the published history is kept")
            return
    elif prev.get("matchup") == mp and prev.get("season") == YEAR:
        hist = prev.get("history", [])
        prev_proj = prev.get("proj_by_day") or {}
        if (prev.get("league_proj") or {}).get("date") == TODAY.isoformat():
            prev_league = prev["league_proj"]["teams"]
    # ---- expected points still to come
    plan_team = {t["id"]: t for t in W.get("teams", [])} if plan_match else {}
    plan_roster = {tid: {p["id"]: p for p in plan_team[tid]["roster"]} for tid in plan_team}
    _ng = (W.get("matchup", {}).get("nba_games") or {}) if plan_match else {}
    games_known = TODAY.isoformat() in _ng                  # the plan lists today's NBA teams (an empty list = no games today, e.g. election day)
    nba_today = set(_ng.get(TODAY.isoformat(), []))
    from espn_api.basketball.constant import PRO_TEAM_MAP
    from team_abbr import canon
    prog = game_progress() if not os.environ.get("LIVE_DATE") else {}
    from espn_api.basketball.constant import POSITION_MAP as _PM

    def pregame(tid):
        """projections saved before today's tip-offs: {player id: points}"""
        if tid in (my_id, opp_id):
            return (prev_proj.get(TODAY.isoformat()) or {}).get("me" if tid == my_id else "opp") or {}
        return prev_league.get(str(tid)) or {}

    def project(a_id, b_id):
        """Expected rest of the week and a_id's win chance for one matchup. My own team (always a_id) follows the plan's days after its suggested moves; every other team
        follows its plan days scaled by its owner's habits, plus its usual gain from adds (2026-12-23: the same math for all six matchups, so they compare with mine)."""
        mine = a_id == my_id
        plan_id = my_id if mine else None
        rem_today = {a_id: 0.0, b_id: 0.0}
        left_today = {a_id: [], b_id: []}
        p_start = {a_id: [], b_id: []}                       # chance each not-yet-played starter adds a start today (for the cap lockout odds)
        full_day = {a_id: 0.0, b_id: 0.0}
        lineup = {a_id: [], b_id: []}
        for tid in (a_id, b_id):
            for e in (today_box or {}).get(tid, []):
                if e["slot"] is None or e["slot"] > 11:
                    continue
                pr = plan_roster.get(tid, {}).get(e["id"], {})
                tcanon = canon(PRO_TEAM_MAP.get(e["team"]) or "")
                gi = GAME_INFO.get(tcanon)
                started = bool(gi and gi["state"] in ("in", "post"))
                not_dressed = bool(gi) and not e["played"] and e["id"] is not None and int(e["id"]) in ruled_out(gi.get("event"))      # ruled out on the game page
                lvl = pr.get("tonight") or pr.get("level", 22.0)
                boost = 0.0 if pr.get("tonight") else ((pr.get("boost") or {}).get(TODAY.isoformat(), 0.0) if isinstance(pr.get("boost"), dict) else 0.0)   # "tonight" already includes it
                # PREGAME NUMBER STAYS PUT (2026-11-25, Tommy): once his game tips, use the projection saved before tip-off (proj_by_day), not the current plan's.
                # A plan rebuilt mid-game (after the props come down, or after the lock) can carry a different number, which changed his "proj" partway through the game.
                _saved = pregame(tid).get(str(e["id"])) if started else None
                if _saved:
                    lvl, boost = float(_saved), 0.0
                fin = live_final(e, gi, lvl) if (e["played"] and gi and gi["state"] == "in") else None
                if gi is not None or not prog:
                    outp = e["status"] in ("OUT", "INJURY_RESERVE", "SUSPENSION") or not_dressed
                    stt = ("out" if outp and not e["played"] else ("final" if gi and gi["state"] == "post" else ("live" if gi and gi["state"] == "in" else "pre"))) if gi else ("final" if e["played"] else "pre")
                    lineup[tid].append({"name": e["name"], "slot": _PM.get(e["slot"], ""), "pts": round(e["pts"], 1) if e["played"] else (0.0 if started and not outp else None), "st": stt,
                                        "clock": gi["clock"] if gi else "", "tip": gi["tip"] if gi else None, "proj": round(float(_saved or pr.get("tonight") or pr.get("level") or 0), 1), "played": bool(e["played"]),
                                        "left": prog.get(tcanon), "final": round(fin, 1) if fin is not None else None})   # share of his game left; projected final (live_final)
                left = prog.get(canon(PRO_TEAM_MAP.get(e["team"]) or ""), None)
                if left is None:
                    if prog or (games_known and tcanon not in nba_today):   # his team is not on the NBA board (or, without it, not in the plan's games for today): no game today
                        # (2026-11-03: on election day, with no games and no board, the old check needed a non-empty list, so CAST's whole lineup counted as playing:
                        # 9.4 phantom starts, a projected cap lockout and his weekend wiped out, 1,480 -> 1,214)
                        continue
                    left = 0.0 if e["played"] else 1.0                   # no board at all: fall back to "to play until ESPN marks him as played"
                p_play = 0.0 if (e["status"] in ("OUT", "INJURY_RESERVE", "SUSPENSION") or not_dressed) else 0.94
                full_day[tid] += (lvl + boost) * p_play
                if left <= 0.0 or p_play <= 0.0:
                    continue
                if e["played"]:
                    ef = max(0.0, fin - e["pts"]) if fin is not None else (lvl + boost) * left       # on the floor tonight: what the in-game model expects from here
                    left_today[tid].append({"name": e["name"], "ef": round(ef, 1), "live": round(e["pts"], 1)})
                else:
                    ef = (lvl + boost) * p_play * left                   # not in yet: late in a game he is likely sitting, so scale by what is left
                    q_ = p_play * (1.0 if left >= 1.0 else left)
                    left_today[tid].append({"name": e["name"], "ef": round(ef, 1), "pre": not started, "q": round(q_, 3)})
                    p_start[tid].append(q_)
                rem_today[tid] += ef
        # OPPONENT'S UNSET LINEUP (2026-10-30): before his games tip, the opponent's ESPN lineup may not be set yet (in the morning it had 4 of his players with games
        # in it; the plan expects ~8 and already scales for how well he usually sets lineups, eff). Until a game starts, his expected points and starts from games
        # not yet started are at least the plan's. Once a game tips, its lineup is locked and the real lineup counts.
        pre_n = {a_id: None, b_id: None}
        _played = {tid: {e["id"] for e in (today_box or {}).get(tid, []) if e["played"]} for tid in (a_id, b_id)}

        def not_begun(x, tid):
            """has this planned starter's game not begun? Goes by the NBA board, not the scheduled time (2026-11-06): games tip 10-15 minutes after their listed time, and ESPN
            marks a player as played a few minutes after that. Going by the clock dropped everyone in that game from both lists for those minutes: 100-170 points gone on the
            hour, back 15 minutes later. Without the board (or for a planned add the roster does not list yet) the listed time plus 20 minutes stands in."""
            if x["id"] in _played[tid]:
                return False
            tm_ = (plan_roster.get(tid, {}).get(x["id"]) or {}).get("team")
            gi_ = GAME_INFO.get(canon(tm_)) if tm_ else None
            if gi_:
                return gi_["state"] == "pre"
            return bool(x.get("tip")) and datetime.fromisoformat(x["tip"].replace("Z", "+00:00")) + timedelta(minutes=20) > datetime.now(timezone.utc)
        for o_id in ([b_id] if mine else [a_id, b_id]):       # in a matchup without me both teams get the opponent rules
            _ot = plan_team.get(o_id) or {}
            _orow = next((x for x in _ot.get("days", []) if x["date"] == TODAY.isoformat()), None)
            if _orow and sb[o_id] < cap:
                _pre = [x for x in _orow.get("start", []) if not_begun(x, o_id)]
                _plan_pts = sum(x.get("ef", 0.0) for x in _pre) * float(_ot.get("eff") or 1.0)
                _act_pre = [x for x in left_today[o_id] if x.get("pre")]
                _begun = [x for x in left_today[o_id] if "live" not in x and not x.get("pre")]      # game under way, not marked as played yet: they stay as they are
                _act_pts = sum(x["ef"] for x in _act_pre)
                if _plan_pts > _act_pts:
                    rem_today[o_id] += _plan_pts - _act_pts
                    pre_n[o_id] = max(len(_act_pre) * 0.94, sum(x.get("p", 0.94) for x in _pre)) + sum(x["q"] for x in _begun)
                    if sum(x.get("p", 0.94) for x in _pre) >= len(_act_pre) * 0.94:
                        p_start[o_id] = [x.get("p", 0.94) for x in _pre] + [x["q"] for x in _begun]
                    print(f"{teams[o_id]} lineup not set yet: {len(_act_pre)} starters still to play vs {len(_pre)} in his plan; using the plan's {_plan_pts:.0f} (lineup {_act_pts:.0f})")
            # OPPONENT OVER THE CAP BEFORE TIP-OFF (2026-11-28, Tommy: "assuming my opponent will not set his lineup by the time games tip off and thus will finish saturday
            # over the cap"). The rule above only covered a lineup with too few starters. BLCK at 32 of 34 had 5 starters in his ESPN lineup at noon, which counted Sunday
            # (his plan: 10 starters, ~347 points) as 100% lost and put the win chance at 94.5%. His plan starts only Shai and keeps Sunday open. Until his games tip he
            # can still bench them, so when his lineup would lock tomorrow and his plan would not, his not-yet-started games follow the plan (as mine do below). Once
            # a game tips, its lineup is real: starters in tipped games count, so a lockout he really sets still shows within minutes.
            if _orow and sb[o_id] < cap and pre_n[o_id] is None and float(_orow.get("starts_after") or 1e9) < cap:
                _pre = [x for x in _orow.get("start", []) if not_begun(x, o_id)]
                _act_pre = [x for x in left_today[o_id] if x.get("pre")]
                _begun = [x for x in left_today[o_id] if "live" not in x and not x.get("pre")]
                _done = sum(1 for e in (today_box or {}).get(o_id, []) if e["slot"] is not None and e["slot"] <= 11 and e["played"]) + sum(x["q"] for x in _begun)
                _n_act, _n_plan = len(_act_pre) * 0.94, sum(x.get("p", 0.94) for x in _pre)
                if sb[o_id] + _done + _n_act >= cap and sb[o_id] + _done + _n_plan < cap:
                    _plan_pts = sum(x.get("ef", 0.0) for x in _pre) * float(_ot.get("eff") or 1.0)
                    rem_today[o_id] += _plan_pts - sum(x["ef"] for x in _act_pre)
                    pre_n[o_id] = _n_plan + sum(x["q"] for x in _begun)
                    p_start[o_id] = [x.get("p", 0.94) for x in _pre] + [x["q"] for x in _begun]
                    print(f"{teams[o_id]} lineup over the cap before tip-off: {len(_act_pre)} starters still to play vs {len(_pre)} in his plan, which keeps tomorrow open; using the plan")
        # MY UNLOCKED LINEUP (2026-10-31, Tommy): until a game tips I can still change who starts in it, and I follow the plan. My ESPN lineup at 6am had one
        # start too many for the cap (the plan benches someone), which counted Sunday as lost (81% -> 63%) until Tommy fixed the lineup. So for my games not
        # yet started, today's points and starts are the plan's (after its moves), not whatever ESPN shows; started games count as played.
        _mt = (plan_team.get(a_id) or {}) if mine else {}
        _mrow = next((x for x in (_mt.get("days_after") or _mt.get("days") or []) if x["date"] == TODAY.isoformat()), None)
        if _mrow and sb[a_id] < cap:
            _pre = [x for x in _mrow.get("start", []) if not_begun(x, a_id)]
            _act_pre = [x for x in left_today[a_id] if x.get("pre")]
            _begun = [x for x in left_today[a_id] if "live" not in x and not x.get("pre")]       # game under way, not marked as played yet: they stay as they are
            rem_today[a_id] += sum(x.get("ef", 0.0) for x in _pre) - sum(x["ef"] for x in _act_pre)
            pre_n[a_id] = sum(x.get("p", 0.94) for x in _pre) + sum(x["q"] for x in _begun)
            p_start[a_id] = [x.get("p", 0.94) for x in _pre] + [x["q"] for x in _begun]
        # GAMES CAP, for BOTH teams: a team that began today at or over the cap cannot start anyone today or later (nothing more counts), and a team projected to cross it by the end of
        # today loses the days after. The plan assumes every team uses the cap perfectly and is only refreshed a few times a day, so without this a locked opponent still "scores" in the forecast.
        lock_note = {}
        cum = {}
        for tid in (a_id, b_id):
            if sb[tid] >= cap:
                rem_today[tid], left_today[tid] = 0.0, []
                lock_note[tid] = "locked"
            started_today = sum(1 for e in (today_box or {}).get(tid, []) if e["slot"] is not None and e["slot"] <= 11 and e["played"])
            cum[tid] = sb[tid] + started_today + (0 if sb[tid] >= cap else (pre_n[tid] if pre_n[tid] is not None else sum(1 for x in left_today[tid] if "live" not in x) * 0.94))   # players already on the floor are counted in started_today
        # LOCKOUT ODDS (2026-10-24): whether tomorrow is still open depends on how many of today's starters actually play. A team at 25 starts with 10 starters today and a
        # 34 cap locks itself out of tomorrow only if all 10 play (about 54%). The day after today is weighted by that chance instead of being treated as all or nothing.
        def p_open_tomorrow(tid):
            base = sb[tid] + sum(1 for e in (today_box or {}).get(tid, []) if e["slot"] is not None and e["slot"] <= 11 and e["played"])
            if sb[tid] >= cap:
                return 0.0
            dist = [1.0]                                            # distribution of today's remaining starts (each starter plays or not)
            for q in p_start[tid]:
                nd = [0.0] * (len(dist) + 1)
                for k, v in enumerate(dist):
                    nd[k] += v * (1 - q)
                    nd[k + 1] += v * q
                dist = nd
            return sum(v for k, v in enumerate(dist) if base + k < cap)
        p_open = {tid: p_open_tomorrow(tid) for tid in (a_id, b_id)}
        next_day = next((x for x in days if x > TODAY), None)
        cum_end = dict(cum)                                         # expected starts at the end of today (before tomorrow's games)
        fut = {a_id: 0.0, b_id: 0.0}
        fut_days = 0
        # OPPONENT STREAMING (opponent_adds_net.py): his usual net gain from in-week adds, per day still open to him, capped at ~30 points per add he had left when the plan was built
        # (an add made since then is not in the plan's days yet, so the estimate keeps standing in for it until the plan refreshes). MY days are the plan's days after its suggested moves.
        _tus = (load("team_usage.json") or {}).get("stream") or {}
        streamers = [b_id] if mine else [a_id, b_id]
        o_rate = {tid: float((_tus.get(str(tid)) or {}).get("r", 41.0)) / 7.0 for tid in streamers}
        o_adds = {tid: (plan_team.get(tid) or {}).get("adds_left") for tid in streamers}
        stream = {tid: 0.0 for tid in streamers}
        # BOTH teams re-plan (2026-10-29, Tommy): the plan's days already keep each team's last day open under the cap. Running a start or two ahead of the plan
        # used to push the projected count over the cap and wipe out the whole last day (-200 points, win chance 73% -> 52%), when the team would simply bench
        # one or two cheap starts earlier. So each team's plan decides which later days are open, the extra starts cost what that team's cheapest planned starts
        # are worth, and a lockout counts only once it is real (at the cap when a day begins) or set by tonight's lineups (tomorrow's odds, p_open).
        rows_ = {tid: ((plan_team.get(tid) or {}).get("days_after" if tid == plan_id else "days") or (plan_team.get(tid) or {}).get("days") or []) for tid in (a_id, b_id)}
        today_ = {tid: next((x for x in rows_[tid] if x["date"] == TODAY.isoformat()), None) for tid in (a_id, b_id)}
        # PLAN ALREADY STARTS TOMORROW (2026-12-16, Tommy: 71% -> 25% from 12:12am to 6am). A plan rebuilt after midnight begins at the next day while this tracker still
        # counts the night before (until 6am), so it has no row for "today". That is still a plan to follow: without this, a count of 40.04 against a cap of 40 wiped out
        # Sunday (-379). The starts the plan expects by the end of today are then the ones it has at the start of its next day.
        ahead_ = {tid: next((x for x in rows_[tid] if x["date"] > TODAY.isoformat()), None) for tid in (a_id, b_id)}
        plan_end = {tid: today_[tid]["starts_after"] if today_[tid] else (ahead_[tid] or {}).get("starts_before") for tid in (a_id, b_id)}
        replan = {tid: plan_end[tid] is not None and sb[tid] < cap for tid in (a_id, b_id)}
        extra = {tid: max(0.0, cum_end[tid] - plan_end[tid]) if replan[tid] else 0.0 for tid in (a_id, b_id)}
        for d in days:
            if d <= TODAY:
                continue
            got = False
            for tid in (a_id, b_id):
                t = plan_team.get(tid)
                dd = next((x for x in (t or {}).get("days_after" if tid == plan_id and (t or {}).get("days_after") else "days", []) if x["date"] == d.isoformat()), None)
                w_open = p_open[tid] if d == next_day else (1.0 if cum[tid] < cap else 0.0)
                if replan[tid] and dd and d != next_day:
                    # any later day stays open as long as tonight does not lock him: he benches starts in between, and `extra` below charges for that. Treating a big overshoot as
                    # a lost day wiped out CAST's Sunday for half an hour after his two adds filled tonight's lineup (-212, 95% -> 99.5%, 2026-11-06); the rebuilt plan kept Sunday.
                    w_open = p_open[tid]
                if w_open <= 0.0:                                     # certainly at the cap when this day begins: the day is locked
                    lock_note.setdefault(tid, "locks after today" if d == next_day else "locked from " + d.strftime("%a"))
                    continue
                if d == next_day and w_open < 0.95:
                    lock_note.setdefault(tid, f"may lock after today ({1 - w_open:.0%} chance)")
                if dd:
                    fut[tid] += w_open * dd["pts"] * (float(t.get("eff") or 1.0) if tid != plan_id else 1.0)      # the plan's days assume perfect lineups: scale by the owner's real habits
                    if tid in stream:
                        stream[tid] += w_open * o_rate[tid]
                    cum[tid] += w_open * max(0.0, dd.get("starts_after", 0) - dd.get("starts_before", 0))
                    got = got or dd["pts"] > 0
                elif not plan_match:                             # crude fallback: this team's average points per day so far
                    played_days = max(1, len(by_sp[tid]))
                    fut[tid] += pts[tid] / played_days
                    got = True
            fut_days += 1 if got else 0
        for tid in (a_id, b_id):                              # the starts each team now has to give up, at the value of its cheapest remaining planned starts
            per = [x["pts"] / (x["starts_after"] - x["starts_before"]) for x in rows_[tid] if x["date"] > TODAY.isoformat() and x.get("starts_after", 0) > x.get("starts_before", 0) + 0.5]
            if extra[tid] > 0 and per:
                fut[tid] = max(0.0, fut[tid] - extra[tid] * 0.8 * min(per) * (float((plan_team.get(tid) or {}).get("eff") or 1.0) if tid != plan_id else 1.0))
        for tid in streamers:
            stream[tid] = max(0.0, min(stream[tid], 30.0 * o_adds[tid] if o_adds[tid] is not None else 1e9))
            fut[tid] += stream[tid]
        frac_today = 0.0
        if full_day[a_id] + full_day[b_id] > 0:
            frac_today = min(1.0, (rem_today[a_id] + rem_today[b_id]) / (full_day[a_id] + full_day[b_id]))
        elif TODAY in days and not (games_known and not nba_today):    # no NBA games today (2026-12-09): no phantom half day of uncertainty either
            frac_today = 0.5
        rem_days = frac_today + fut_days
        exp_rem = {tid: rem_today[tid] + fut[tid] for tid in (a_id, b_id)}
        margin = pts[a_id] - pts[b_id]
        # TODAY COUNTS IN FULL (2026-11-25, Tommy: "my win prob dropped a lot during the early games even though those players were only scoring at or near their projections").
        # The 0.72 was fit at day boundaries on a crude baseline (each team's recent points per day), and was applied to tonight's points still to come as well. Points scored
        # count in full, so when one side's games came first, its players scoring exactly on projection moved points from 0.72 to 1.0 and the win chance slid (tonight: 61% -> 53%
        # on schedule alone, then back up as the late games played). Measured on this season's live log (19 complete days): tonight's projected gap from the actual lineups came
        # true at a slope of 0.96 (SE 0.14), and counting it in full fits better (miss 47.9 vs 50.8). The later days keep the 0.72 (their gap came true far less: slope 0.25, n=14).
        mu = margin + (rem_today[a_id] - rem_today[b_id]) + BETA * (fut[a_id] - fut[b_id])
        # SPREAD BY STARTS LEFT (2026-12-09, Tommy: a one-game Friday widened the spread as much as a full day: 3 -> 4 days left is 170 -> 206). The spread follows how many starts are
        # still to come (average of the two teams), not how many calendar days: sigma^2 = c0 + c1 x starts left (win_prob_games_study.py; scored on held-out weeks a hair better than by days).
        starts_left = sum(max(0.0, cum[tid] - starts[tid]) for tid in (a_id, b_id)) / 2.0
        _ss = MODEL.get("starts_sigma")
        # The fixed part c0 (lineup/injury/day-to-day uncertainty) fades out over the last ~8 starts: with one player left it was still ~120 points of spread, so +212 with only Ingram
        # left read 93% (2026-12-20, Tommy). By 8+ starts left nothing changes.
        sig_now = math.sqrt(max(_ss["c0"] * min(1.0, starts_left / 8.0) + _ss["c1"] * starts_left, 400.0)) if _ss else sigma(rem_days)
        wp = Phi(mu / sig_now) if rem_days > 0.02 or starts_left > 0.5 else (1.0 if margin > 0 else 0.0 if margin < 0 else 0.5)
        return SimpleNamespace(rem_today=rem_today, left_today=left_today, lineup=lineup, lock_note=lock_note, cum_end=cum_end, fut=fut, stream=stream, extra=extra, p_open=p_open, rem_days=rem_days, exp_rem=exp_rem, margin=margin, mu=mu, wp=wp)

    R = project(my_id, opp_id)
    rem_today = R.rem_today
    left_today = R.left_today
    lineup = R.lineup
    lock_note = R.lock_note
    cum_end = R.cum_end
    fut = R.fut
    extra = R.extra
    p_open = R.p_open
    rem_days = R.rem_days
    exp_rem = R.exp_rem
    margin = R.margin
    mu = R.mu
    wp = R.wp
    stream = R.stream[opp_id]
    # ---- every matchup's score, projected final and win chance, for League > Matchups and Standings (2026-12-23, Tommy)
    def today_pts(tid):
        return round(sum(e["pts"] for e in (today_box or {}).get(tid, []) if e["slot"] is not None and e["slot"] <= 11 and e["played"]), 1) if sb[tid] < cap else 0.0
    league = []
    for g in week_games:
        a_id, b_id = g["away"]["teamId"], g["home"]["teamId"]
        if my_id in (a_id, b_id):
            a_id, b_id, r_ = my_id, opp_id, R
        else:
            try:
                r_ = project(a_id, b_id)
            except Exception as ex:                          # another matchup's trouble must never stop mine
                print(f"{teams[a_id]} vs {teams[b_id]}: no live projection:", repr(ex)[:120])
                continue
        league.append({"wp": round(r_.wp, 3), "teams": [{"id": tid, "pts": round(pts[tid], 1), "exp_final": round(pts[tid] + r_.exp_rem[tid], 1), "starts": starts[tid],
                                                         "today": today_pts(tid)} for tid in (a_id, b_id)]})
    try:                                                     # points put back after that wipe, merged in every run
        _rs = json.load(open(Path(__file__).resolve().parent / "data" / "live_history_restore.json", encoding="utf-8")).get(str(YEAR), {}).get(str(mp), [])
        if _rs:
            hist = sorted({h_["t"]: h_ for h_ in _rs + hist}.values(), key=lambda h_: h_["t"])
    except Exception:
        pass
    # ---- past days of this matchup (2026-11-03, Tommy): each starter's points against his projection that day. ESPN keeps the lineups and points; the projection
    # is saved here while his game has not started (the plan's number for tonight), and carried run to run on the live-data branch.
    proj_by_day = {k: v for k, v in prev_proj.items() if k in {d.isoformat() for d in days}}
    try:                                                     # days from before projections were saved here (2026-11-02), taken from the plan as it stood before tip-off
        _bf = json.load(open(Path(__file__).resolve().parent / "data" / "live_proj_backfill.json", encoding="utf-8")).get(str(YEAR), {}).get(str(mp), {})
        for k, v in _bf.items():
            proj_by_day.setdefault(k, v)
    except Exception:
        pass
    if plan_match and (W["matchup"].get("planned_days") or [None])[0] == TODAY.isoformat():
        _pd = proj_by_day.setdefault(TODAY.isoformat(), {})
        for side, tid in (("me", my_id), ("opp", opp_id)):
            _ps = _pd.setdefault(side, {})
            for e in (today_box or {}).get(tid, []):
                if e["id"] is None:
                    continue
                _tc = canon(PRO_TEAM_MAP.get(e["team"]) or "")
                gi = GAME_INFO.get(_tc)
                if games_known and _tc not in nba_today:
                    continue                                 # no game today
                if gi and gi["state"] != "pre":
                    continue                                 # tipped: keep the pregame number already saved
                pr = plan_roster.get(tid, {}).get(e["id"])
                if pr and (pr.get("tonight") or pr.get("level")):
                    _ps[str(e["id"])] = round(float(pr.get("tonight") or pr.get("level")), 1)
    league_proj = {str(tid): dict(prev_league.get(str(tid)) or {}) for tid in pts if tid not in (my_id, opp_id)}      # the other teams: today only
    if plan_match and (W["matchup"].get("planned_days") or [None])[0] == TODAY.isoformat():
        for tid_, _ps in league_proj.items():
            for e in (today_box or {}).get(int(tid_), []):
                _tc = canon(PRO_TEAM_MAP.get(e["team"]) or "")
                if e["id"] is None or (games_known and _tc not in nba_today) or (GAME_INFO.get(_tc) or {}).get("state", "pre") != "pre":
                    continue
                pr = plan_roster.get(int(tid_), {}).get(e["id"])
                if pr and (pr.get("tonight") or pr.get("level")):
                    _ps[str(e["id"])] = round(float(pr.get("tonight") or pr.get("level")), 1)
    past = {}
    _cum = {my_id: 0, opp_id: 0}
    for d in days:
        if d >= TODAY or d not in boxes:
            break
        row = {}
        for side, tid in (("me", my_id), ("opp", opp_id)):
            _pp = (proj_by_day.get(d.isoformat()) or {}).get(side) or {}
            st_ = [e for e in boxes[d][tid] if e["slot"] is not None and e["slot"] <= 11]
            n_ = sum(1 for e in st_ if e["played"])
            row[side] = {"lineup": [{"name": e["name"], "slot": _PM.get(e["slot"], ""), "pts": round(e["pts"], 1) if e["played"] else None, "played": bool(e["played"]),
                                     "proj": _pp.get(str(e["id"]))} for e in st_],
                         "pts": round(sum(e["pts"] for e in st_ if e["played"]), 1), "s0": _cum[tid], "s1": _cum[tid] + n_}
            _cum[tid] += n_
        past[d.isoformat()] = row
    hist.append({"t": datetime.now(timezone.utc).isoformat(timespec="minutes"), "wp": round(wp, 3), "margin": round(margin, 1), "me": round(pts[my_id], 1), "opp": round(pts[opp_id], 1)})
    # the whole matchup for the week chart (2026-10-28; it kept only the last ~2.5 days): every point from the last 12 hours, one per 30 minutes before that
    _cut = (datetime.now(timezone.utc) - timedelta(hours=12)).isoformat(timespec="minutes")
    _seen, _thin = set(), []
    for h_ in hist:
        b_ = h_["t"][:14] + ("00" if int(h_["t"][14:16]) < 30 else "30")
        if h_["t"] >= _cut or b_ not in _seen:
            _thin.append(h_)
        _seen.add(b_)
    # drop blips: a run of 1-12 readings (up to ~30 minutes) whose win chance sits ~10+ points off the readings on BOTH sides, in the same direction, while
    # the readings on either side agree with each other and the score margin moved under 25 (worth only a few points of win chance). Bad reads (a failed scoreboard fetch, 2026-10-27/28; the
    # midnight day switch, 2026-10-29) look like that; real news (injury, plan rebuild) does not snap straight back. Re-checked every run, so it heals itself.
    drop_ = set()
    # known-bad stretches too long for the blip rule: 2026-10-30 02:41-03:45 UTC, my last day wrongly counted as locked out (see "MY team re-plans" above)
    # and the morning the opponent's unset lineup counted as final; the tip-off gaps and the false Sunday lockout of matchup 3 (see not_begun, w_open)
    _bad = [("2026-10-30T02:41", "2026-10-30T03:45"), ("2026-10-30T09:39", "2026-10-30T14:15"), ("2026-10-31T09:39", "2026-10-31T13:59"),
            ("2026-11-03T01:00", "2026-11-03T01:14"), ("2026-11-03T01:30", "2026-11-03T01:44"), ("2026-11-03T02:00", "2026-11-03T02:07"), ("2026-11-03T03:00", "2026-11-03T03:14"),
            ("2026-11-05T01:00", "2026-11-05T01:14"), ("2026-11-05T02:00", "2026-11-05T02:14"),
            ("2026-11-06T23:15", "2026-11-06T23:48"), ("2026-11-07T00:00", "2026-11-07T00:14"), ("2026-11-07T01:00", "2026-11-07T01:14"),
            ("2026-12-16T05:11", "2026-12-16T10:59")]     # the post-midnight plan above
    for i_, h_ in enumerate(_thin):
        if any(a_ <= h_["t"][:16] <= b_ for a_, b_ in _bad):
            drop_.add(i_)
    for i_ in range(1, len(_thin) - 1):
        for k_ in range(1, 13):                              # two runs every 5 minutes: 12 readings is about half an hour
            if i_ + k_ >= len(_thin):
                break
            a_, z_, seg_ = _thin[i_ - 1], _thin[i_ + k_], _thin[i_:i_ + k_]
            if (abs(a_["wp"] - z_["wp"]) < 0.05 and abs(a_["margin"] - z_["margin"]) < 25
                    and all((x_["wp"] - a_["wp"]) * (x_["wp"] - z_["wp"]) >= 0.01 and abs(x_["margin"] - a_["margin"]) < 25 for x_ in seg_)):
                drop_.update(range(i_, i_ + k_))
                break
    hist = [h_ for i_, h_ in enumerate(_thin) if i_ not in drop_][-1500:]
    my_plan = plan_team.get(my_id, {})
    adds_used = my_plan.get("adds_used")
    best_add = next((a for a in (my_plan.get("sequence") or [])[:1]), None)
    advice = []
    if lock_note.get(opp_id):
        _ln = lock_note[opp_id]
        if _ln == "locked":
            advice.append("Your opponent has reached the games cap: nothing more counts for them, and your win probability reflects that.")
        elif _ln == "locks after today":
            advice.append("Your opponent will reach the games cap after today: nothing counts for them after that, and your win probability reflects that.")
        elif _ln.startswith("may lock"):
            pct = _ln[_ln.index("(") + 1:_ln.index("%")]
            advice.append(f"Your opponent has enough starters today to hit the games cap: if all of them play ({pct}% likely) nothing counts for them tomorrow. Your win chance counts that risk.")
        else:
            advice.append(f"Your opponent is projected to reach the games cap before {_ln.replace('locked from ', '')}: days after that should not count for them, and your win probability reflects that (it is a projection, not yet true).")
    locked = starts[my_id] >= cap
    if locked:
        advice.append("You have reached the games cap: nothing else counts this week.")
    elif TODAY == days[-1] and sb[my_id] < cap:
        advice.append("Last day and you started it under the cap: every start today counts, so start everyone who plays.")
    elif starts[my_id] >= cap - 4:
        advice.append(f"You are {cap - starts[my_id]:.0f} starts from the cap: a day you start at or over it counts nothing, so save starts for your best remaining games.")
    if wp >= 0.9:
        advice.append("The week is nearly won: avoid needless risk, and do not spend adds you do not need.")
    elif wp <= 0.1 and rem_days > 0.5:
        need = -mu
        advice.append(f"A long shot: you need about {need:.0f} points more than expected. Only moves that add expected points matter; variance choices barely change the odds.")
    elif rem_days > 0.5:
        _adds_left = (W["matchup"]["adds_limit"] - adds_used) if (plan_match and adds_used is not None) else None
        # the plan benches players some day to keep starts for a fuller one (2026-12-23): "fill every open slot" would say the opposite
        _sit = [x for x in (my_plan.get("days_after") or my_plan.get("days") or []) if plan_match and x["date"] >= TODAY.isoformat() and x.get("sat") and not x.get("locked")]
        if _sit:
            advice.append(f"Expected final margin {mu:+.0f}. Starts are tight: bench " + " and ".join(
                f"{x['sat']} {'today' if x['date'] == TODAY.isoformat() else 'on ' + date.fromisoformat(x['date']).strftime('%A')}" for x in _sit) + " to keep the last day open.")
        else:
            advice.append(f"Expected final margin {mu:+.0f}. Every extra started game is worth about 36 points, so fill every open slot"
                          + (" and use your remaining adds well." if _adds_left is None or _adds_left > 0 else "."))
    if best_add and rem_days > 1 and (adds_used is None or adds_used < W["matchup"]["adds_limit"]):
        _on = best_add.get("on")
        _when = "today" if (not _on or _on <= TODAY.isoformat()) else datetime.fromisoformat(_on).strftime("%a")
        _dr = (best_add.get("drop") or {}).get("name")
        advice.append(f"Next planned add: {best_add['add']['name']} ({_when}" + (f", drop {_dr}" if _dr else "") + f", about +{best_add['gain']:.0f}).")
    out = {"generated": datetime.now(timezone.utc).isoformat(timespec="seconds"), "season": YEAR, "matchup": mp, "date": TODAY.isoformat(), "plan_used": bool(plan_match),
           "me": {"abbrev": teams[my_id], "name": names[my_id], "pts": round(pts[my_id], 1), "exp_rem": round(exp_rem[my_id], 1), "exp_final": round(pts[my_id] + exp_rem[my_id], 1), "starts": starts[my_id], "adds_used": adds_used, "left_today": sorted(left_today[my_id], key=lambda x: -x["ef"])[:8], "lineup": lineup[my_id], "starts_before_today": sb[my_id], "starts_end_today": round(cum_end[my_id], 1)},
           "opp": {"abbrev": teams[opp_id], "name": names[opp_id], "pts": round(pts[opp_id], 1), "exp_rem": round(exp_rem[opp_id], 1), "exp_final": round(pts[opp_id] + exp_rem[opp_id], 1), "starts": starts[opp_id], "left_today": sorted(left_today[opp_id], key=lambda x: -x["ef"])[:8], "lineup": lineup[opp_id], "starts_before_today": sb[opp_id], "starts_end_today": round(cum_end[opp_id], 1), "exp_stream": round(stream, 1)},
           "cap": cap, "days_left": round(rem_days, 2), "win_prob": round(wp, 3), "expected_margin": round(mu, 1), "advice": advice, "history": hist,
           "past": past, "proj_by_day": proj_by_day,
           "league": league, "league_proj": {"date": TODAY.isoformat(), "teams": league_proj},
           # MY TEAM (2026-12-18): where ESPN has every player slotted today, bench and IR included, for the Today tab's roster table (player id -> PG..UT / BE / IR)
           "slots": {side: {str(e["id"]): _PM.get(e["slot"], "") for e in (today_box or {}).get(tid, []) if e["id"] is not None}
                     for side, tid in (("me", my_id), ("opp", opp_id))}}
    print(json.dumps({k: v for k, v in out.items() if k != "history"}, indent=1)[:40000])
    if DRY:
        return
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, separators=(",", ":")), encoding="utf-8")
    try:                                                     # ledger: one compact snapshot per run (win-probability calibration against the final result)
        led = ROOT / "ledger"
        led.mkdir(exist_ok=True)
        with open(led / f"live-{TODAY.strftime('%Y-%m')}.jsonl", "a", encoding="utf-8") as fh:
            fh.write(json.dumps({"kind": "live", "ts": out["generated"], "season": YEAR, "matchup": mp, "wp": out["win_prob"], "margin": round(margin, 1), "me": out["me"]["pts"], "opp": out["opp"]["pts"],
                                 "exp_me": out["me"]["exp_final"], "exp_opp": out["opp"]["exp_final"], "days_left": out["days_left"], "opp_abbrev": out["opp"]["abbrev"],
                                 "parts": {"today": [round(rem_today[my_id], 1), round(rem_today[opp_id], 1)], "later": [round(fut[my_id], 1), round(fut[opp_id], 1)],
                                           "extra": [round(extra[my_id], 1), round(extra[opp_id], 1)], "open": [round(p_open[my_id], 2), round(p_open[opp_id], 2)], "lock": lock_note.get(opp_id)}}, separators=(",", ":")) + chr(10))
    except Exception:
        pass
    print("wrote", OUT)


if __name__ == "__main__":
    main()
