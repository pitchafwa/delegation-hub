"""Autopilot safety tests: a fake ESPN, no network.   python research/test_autopilot.py   (from ingest/)"""
import copy
import sys
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
import alerts as A
import autopilot as AP
import requests
import set_lineup as SL

E, ALL = SL.SLOT_ID, ["PG", "SG", "SF", "PF", "C", "G", "F", "UT"]
TODAY = datetime.now(SL.ET).date().isoformat()
P = {1: ("Guard One", "BE", ["PG", "SG", "G", "UT"], "AAA"), 2: ("Guard Two", "PG", ["PG", "G", "UT"], "AAA"), 3: ("Big One", "BE", ["C", "UT"], "BBB"),
     4: ("Big Two", "BE", ["C", "UT"], "BBB"), 5: ("Stash", "IR", ALL, "AAA"), 6: ("Wing", "BE", ["SF", "F", "UT"], "CCC")}
SENT, posts = [], {"roster_glitch": False, "fail": 0}


class FakeESPN:
    scoringPeriodId = 1

    def __init__(self):
        self.slots = {p: v[1] for p, v in P.items()}
        self.status = {}
        self.espn_request = self

    def league_get(self, params):
        return {"teams": [{"id": 12, "roster": {"entries": [{"playerId": p, "lineupSlotId": E[s], "playerPoolEntry": {"player": {
            "fullName": P[p][0], "injuryStatus": self.status.get(p, "ACTIVE"), "eligibleSlots": [E[x] for x in P[p][2]] + [12, 13]}}} for p, s in self.slots.items()]}}]}


def setup(start, locked_teams=(), **day):
    lg = FakeESPN()
    SENT.clear()
    posts.update(roster_glitch=False, fail=0)
    me = {"id": 12, "abbrev": "ME", "roster": [{"id": p, "name": v[0], "team": v[3], "ir": v[1] == "IR", "status": "ACTIVE", "level": 10 * p, "games": [TODAY]} for p, v in P.items()],
          "days": [{"date": TODAY, "nba_teams": 6, "locked": False, "start": [{"id": p, "name": P[p][0], "slot": s, "ef": 1} for p, s in start.items()], **day}]}
    files = {"week_plan.json": {"season": 2027, "my_abbrev": "ME", "generated": TODAY, "matchup": {"id": 1, "start": TODAY, "end": TODAY}, "teams": [me]},
             "schedule_plan.json": {"calendar": [{"start": TODAY}]}, "nba_schedule.json": {"games": {TODAY: [["AAA", "BBB", "23:00Z"]]}}}
    SL.load = lambda n: copy.deepcopy(files[n])
    SL.today_locked_teams = lambda t: set(locked_teams)
    A.official_today = lambda keys: {}

    def post(url, json=None, **kw):
        SENT.append(json)
        if posts["fail"]:
            posts["fail"] -= 1
            return SimpleNamespace(status_code=500, text="down", json=lambda: {"messages": ["down"]})
        for it in json["items"]:
            lg.slots[it["playerId"]] = SL.SLOT_NAME[it["toLineupSlotId"]]
        if posts["roster_glitch"]:
            lg.slots.pop(6)
        return SimpleNamespace(status_code=200, text="", json=lambda: {"status": "EXECUTED"})
    requests.post = post
    return lg


def go(lg, **kw):
    return AP.run(lg, today=TODAY, wait=0, **kw)


def blocked(body, before):
    try:
        SL.lineup_only(body, before)
    except RuntimeError:
        return True
    return False


# ---- the lock: only lineup moves of current players
before = {p: v[1] for p, v in P.items()}
item = lambda **k: {"playerId": 1, "type": "LINEUP", "fromLineupSlotId": E["BE"], "toLineupSlotId": E["PG"], **k}
body = lambda *items, **k: {"isLeagueManager": False, "teamId": 12, "type": "ROSTER", "memberId": "x", "scoringPeriodId": 1, "executionType": "EXECUTE", "items": list(items), **k}
assert not blocked(body(item()), before)
for t in ("DROP", "ADD", "TRADE", "TRADE_PROPOSAL", "WAIVER", "DRAFT"):
    assert blocked(body(item(type=t)), before), t
for t in ("FREEAGENT", "WAIVER", "TRADE_PROPOSAL", "TRADE_ACCEPT"):
    assert blocked(body(item(), type=t), before), t
assert blocked(body(item(toTeamId=3)), before) and blocked(body(item(fromTeamId=12, toTeamId=0)), before)
assert blocked(body(item(toLineupSlotId=E["IR"])), before) and blocked(body(item(playerId=5, fromLineupSlotId=E["IR"])), before)
assert blocked(body(item(playerId=99)), before) and blocked(body(item(), item()), before) and blocked(body(item(fromLineupSlotId=E["C"])), before)
assert blocked(body(item(), isLeagueManager=True), before) and blocked(body(item(), relatedTransactionId="x"), before) and blocked(body(), before)
assert blocked(body(item(), item(playerId=6, type="DROP")), before)

# ---- normal run: plan's starters in, roster and IR untouched, second run sends nothing
lg = setup({1: "PG", 3: "C", 6: "SF"})
ok, msg, done, _ = go(lg)
assert ok and lg.slots == {1: "PG", 2: "BE", 3: "C", 4: "BE", 5: "IR", 6: "SF"}, (msg, lg.slots)
assert all(it["type"] == "LINEUP" for b in SENT for it in b["items"])
n = len(SENT)
assert go(lg)[0] and len(SENT) == n

# ---- dry run sends nothing
lg = setup({1: "PG", 3: "C"})
assert go(lg, dry=True)[2] and not SENT

# ---- late scratch: the best bench player who fits takes over; the official report counts too; with no cover he keeps his place
lg = setup({1: "PG", 3: "C"})
lg.status[3] = "OUT"
go(lg)
assert lg.slots[6] == "SF" and lg.slots[4] == lg.slots[3] == "BE", lg.slots      # the best bench player with a place to play, not just the same position
lg = setup({1: "PG", 3: "C"})
lg.status.update({3: "OUT", 6: "OUT"})
go(lg)
assert lg.slots[4] == "C" and lg.slots[3] == "BE", lg.slots
lg = setup({1: "PG", 3: "C", 6: "SF"})
A.official_today = lambda keys: {"bigone": "Out"}
go(lg)
assert lg.slots[4] == "C"
lg = setup({1: "PG", 3: "C", 4: "UT", 6: "SF", 2: "G"})
lg.status[6] = "OUT"
go(lg)
assert lg.slots[6] == "SF"

# ---- the cover stays in after the scratched player's own game starts, and a cover already playing is not doubled up
def scratch_then_tip(tipped):
    lg = setup({1: "PG", 3: "C"})
    lg.status.update({3: "OUT"})
    go(lg)
    assert lg.slots[6] == "SF" and lg.slots[3] == "BE"
    was = dict(lg.slots)
    SL.today_locked_teams = lambda t: set(tipped)
    ok, _, done, _ = go(lg)
    assert ok and not done and lg.slots == was, (tipped, done)


for tipped in (["BBB"], ["CCC"], ["BBB", "CCC"], ["AAA", "BBB", "CCC"]):
    scratch_then_tip(tipped)

# ---- a scratch whose cover needs another starter to slide over (Guard Two only fits PG/G: Guard One moves off PG)
lg = setup({1: "PG", 3: "SG"})
want = AP.cover_scratches({1: ("a", "PG"), 2: ("b", "BE"), 3: ("c", "SG")}, {1: {"PG", "SG"}, 2: {"PG"}, 3: {"SG"}}, {1: "PG", 3: "SG"}, {1, 2, 3}, set(), {}, [], lambda p: p == 3, lambda p: 1)
mv, pr = SL.minimal_moves({1: ("a", "PG"), 2: ("b", "BE"), 3: ("c", "SG")}, {1: {"PG", "SG"}, 2: {"PG"}, 3: {"SG"}}, want, {1, 2, 3}, True, set(), {})
assert not pr and {m["id"]: m["to"] for m in mv} == {1: "SG", 2: "PG", 3: "BE"}, mv

# ---- players whose game started never move; IR players are never touched even if the plan starts them
lg = setup({1: "PG", 3: "C"}, locked_teams=["AAA"])
go(lg)
assert lg.slots[2] == "PG" and lg.slots[1] == "BE" and lg.slots[3] == "C"
lg = setup({5: "PG", 3: "C"})
go(lg)
assert lg.slots[5] == "IR"

# ---- a broken plan is refused instead of benching everyone
for kw in (dict(nba_teams=0), {}):
    lg = setup({}, **kw)
    ok, msg, _, _ = go(lg)
    assert not ok and not SENT, msg

# ---- one ESPN failure is retried, two are reported; a changing roster stops the run
lg = setup({1: "PG"}); posts["fail"] = 1
assert go(lg)[0] and lg.slots[1] == "PG"
lg = setup({1: "PG"}); posts["fail"] = 2
assert not go(lg)[0]
lg = setup({1: "PG"}); posts["roster_glitch"] = True
ok, msg, _, _ = go(lg)
assert not ok and "Stopped" in msg and len(SENT) == 1

# ---- alerts: with the switch on the first sighting starts the autopilot and holds the phone alert, 10 minutes later the alert goes out; with it off nothing is held
A.DRY = True
A.load = lambda n: {"on": True}
s = {}
assert A.autopilot_first(s, "7", 60)
A.NOW = A.NOW + A.timedelta(minutes=11)
assert not A.autopilot_first(s, "7", 49)
assert not A.autopilot_first({}, "8", 10)
A.load = lambda n: {"on": False}
assert not A.autopilot_first({}, "7", 60)

# ---- the autopilot has no path to the add/drop code
assert "roster_move" not in sys.modules and "import roster_move" not in Path(AP.__file__).read_text(encoding="utf-8") + Path(SL.__file__).read_text(encoding="utf-8")
print("all autopilot tests passed")
