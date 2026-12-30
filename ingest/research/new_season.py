"""ESPN opens the new season's league weeks after our season label moves on (July 1). Until it has one with players on its rosters, everything that reads the league stays on last season's."""
import config
from espn_api.basketball import League
from espn_api.requests.espn_requests import ESPNInvalidLeague


def usable(lg):
    return len(lg.teams) >= 12 and sum(len(t.roster) for t in lg.teams) >= 12


def open_league(season):
    """(league, its season): the season asked for, or the one before while ESPN has nothing for it. Any other ESPN trouble (login, network) still stops the run."""
    get = lambda y: League(league_id=config.LEAGUE_ID, year=y, espn_s2=config.ESPN_S2, swid=config.SWID)
    try:
        lg = get(season)
        if usable(lg):
            return lg, season
        why = "its rosters are empty"
    except ESPNInvalidLeague:
        why = "it does not exist"
    print(f"ESPN's {season} league is not ready ({why}): staying on {season - 1}")
    return get(season - 1), season - 1


def projected_board(prev, rounds):
    """a snake board from last season's table, worst record first (the rule of the last drafts), for the weeks when ESPN has the league but no draft board"""
    order = [t.team_id for t in sorted(prev.teams, key=lambda t: (t.wins, t.points_for))]
    n = len(order)
    return [{"n": i + 1, "r": i // n + 1, "team": order[::-1][i % n] if i // n % 2 else order[i % n], "keeperSlot": False, "keeper": False, "player": None} for i in range(n * rounds)]


def keepers_set(rosters, deadline_ms, count, now_ms, drafted):
    """after the deadline ESPN cuts every roster to its keepers but flags them as keepers only once the draft is over (seen October 2026)"""
    return bool(not drafted and deadline_ms and now_ms > deadline_ms and count and all(0 < k <= count for k in rosters))
