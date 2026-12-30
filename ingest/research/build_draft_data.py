"""Draft assistant data -> dashboard/draft_data.json (ESPN only, so it can also run in the GitHub Action).

Contents:
  draft   : the league's real draft board for the upcoming draft (ESPN pre-creates every pick slot: 12 teams x 15 rounds, snake; rounds that are
            reserved for keepers are flagged; picks fill in as keepers are entered and as the draft runs)
  teams   : team ids / abbreviations / current rosters (ESPN player ids).  After the keeper deadline, rosters ARE the keepers.
  players : per ESPN player id: league-scored projection (ESPN's own points/game, projected games, season total), eligible lineup slots, NBA team,
            injury status, and ESPN's redraft rank = rank by projected league-scored SEASON TOTAL (the redraft value in this scoring system).
The page joins this to hub_data.json (our VOR / asset / market / model projection) by name and ESPN id.
Run from ingest/:  uv run python research/build_draft_data.py
"""
import json
import re
import sys
import unicodedata
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config
from espn_api.basketball import League

sys.stdout.reconfigure(encoding="utf-8")
HUB = Path(__file__).resolve().parent.parent.parent / "dashboard"
from season import current_season_id
from new_season import keepers_set, open_league, projected_board
from team_abbr import canon
MY_ABBREV = "DRNK"
LINEUP = {"PG", "SG", "SF", "PF", "C", "G", "F", "UT"}


def norm(n):
    n = unicodedata.normalize("NFKD", str(n)).encode("ascii", "ignore").decode()
    n = re.sub(r"\b(jr|sr|ii|iii|iv)\b\.?", "", n, flags=re.I)
    return re.sub(r"\s+", " ", re.sub(r"[^a-z ]", "", n.lower())).strip()


lg, SEASON_ID = open_league(current_season_id())            # last season's league until ESPN has opened the new one
raw = lg.espn_request.league_get(params={"view": ["mDraftDetail", "mSettings"]})
dd = raw["draftDetail"]
ds = raw["settings"]["draftSettings"]
picks = [{"n": p["overallPickNumber"], "r": p["roundId"], "team": p["teamId"], "keeperSlot": bool(p.get("reservedForKeeper")), "keeper": bool(p.get("keeper")),
          "player": p["playerId"] if p.get("playerId", -1) > 0 else None} for p in dd.get("picks") or []]
board_projected = len({p["team"] for p in picks if p["r"] == 1}) < len(lg.teams)
if board_projected:                         # the league is open but its draft board is not up yet
    _prev = League(league_id=config.LEAGUE_ID, year=SEASON_ID - 1, espn_s2=config.ESPN_S2, swid=config.SWID)
    picks = projected_board(_prev, max((p.round_num for p in _prev.draft), default=15))
teams = []
for t in lg.teams:
    teams.append({"id": t.team_id, "abbrev": t.team_abbrev, "name": t.team_name.strip(),
                  "roster": [{"id": p.playerId, "name": p.name, "slot": p.lineupSlot} for p in t.roster]})
_tp = Path(__file__).resolve().parent / "draft_trades.json"
_all = json.load(open(_tp, encoding="utf-8")).get("picks", []) if _tp.exists() else []
trades, trades_next = ([t for t in _all if t["draft"] == y] for y in (SEASON_ID - 1, SEASON_ID))      # season 2027 was drafted in 2026
my = next((t for t in teams if t["abbrev"] == MY_ABBREV), teams[0])


# games each NBA team plays in the FIRST fantasy matchup (what a late-draft streaming slot is worth in week 1). Window comes from schedule_plan.json's
# calendar when present (written by build_schedule_plan.py), else the 6-day opener starting on the season opener.
import season_calendar as SCAL
OPENER = SCAL.opener()                      # derived from the NBA schedule (season_calendar.py)
try:
    _cal = json.load(open(HUB / "schedule_plan.json", encoding="utf-8"))["calendar"][0]
    G1_START, G1_END = _cal["start"], _cal["end"]
except Exception:
    from datetime import timedelta
    G1_START, G1_END = OPENER.isoformat(), (OPENER + timedelta(days=5)).isoformat()
NEW_SCHED = OPENER.year == SEASON_ID - 1       # False from ESPN's new season until the NBA publishes its schedule: no first-week games then, not last year's
_sched = json.load(open(HUB / "nba_schedule.json", encoding="utf-8")).get("games", {})
G1 = {}
for _ds, _gl in _sched.items():
    if G1_START <= _ds <= G1_END:
        for _a, _h, _ in _gl:
            for _t in (canon(_a), canon(_h)):
                G1[_t] = G1.get(_t, 0) + 1


def info(p):
    st = p.stats.get(f"{SEASON_ID}_projected") or {}
    avg = st.get("avg") or {}
    return {"name": p.name, "espn_id": p.playerId, "avg": st.get("applied_avg"), "total": st.get("applied_total"), "gp": avg.get("GP"),
            "slots": [s for s in p.eligibleSlots if s in LINEUP], "team": p.proTeam, "status": p.injuryStatus or "ACTIVE",
            "g1": G1.get(canon(p.proTeam or ""), 0) if NEW_SCHED else None}


players = {}
for t in lg.teams:
    for p in t.roster:
        players[p.playerId] = info(p)
for p in lg.free_agents(size=600):
    players.setdefault(p.playerId, info(p))
ranked = sorted([v for v in players.values() if v["total"]], key=lambda v: -v["total"])
for i, v in enumerate(ranked, 1):
    v["redraft_rank"] = i
n_kslots = sum(1 for p in picks if p["keeperSlot"])
filled_k = sum(1 for p in picks if p["keeperSlot"] and p["player"])
out = {"generated": datetime.now(timezone.utc).isoformat(), "season": SEASON_ID, "my_id": my["id"], "my_abbrev": my["abbrev"],
       "draft": {"date_ms": ds.get("date"), "keeper_deadline_ms": ds.get("keeperDeadlineDate"), "keepers_now": ds.get("keeperCount"), "keepers_future": ds.get("keeperCountFuture"),
                 "type": ds.get("type"), "seconds_per_pick": ds.get("timePerSelection"), "in_progress": bool(dd.get("inProgress")), "drafted": bool(dd.get("drafted")), "board_projected": board_projected,
                 "keepers_set": keepers_set([len(t["roster"]) for t in teams], ds.get("keeperDeadlineDate"), ds.get("keeperCount"), datetime.now(timezone.utc).timestamp() * 1000, bool(dd.get("drafted")) or bool(dd.get("inProgress"))),
                 "keeper_slots": n_kslots, "keeper_slots_filled": filled_k, "trades": trades, "trades_next": trades_next, "picks": picks},
       "g1_window": [G1_START, G1_END] if NEW_SCHED else None, "teams": teams, "players": {str(k): v for k, v in players.items()}}
(HUB / "draft_data.json").write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
sizes = sorted(len(t["roster"]) for t in teams)
print(f"{len(picks)} pick slots ({n_kslots} reserved for keepers, {filled_k} filled), {len(players)} players with ESPN projections, roster sizes {sizes}, my team {my['abbrev']} id {my['id']}")
print("wrote draft_data.json", round((HUB / "draft_data.json").stat().st_size / 1024), "KB")
