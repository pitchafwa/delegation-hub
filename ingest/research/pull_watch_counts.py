"""How many teams in our league have each player on their ESPN watch list, once a day (2026-12-28, Tommy: save it now, past days cannot be recovered).

ESPN's player card carries the count (`tradeBlock.teamsWatching`) for every player, free agents and waivers included; which teams is not sent. Many watches are old, so the
CHANGES are the signal. The page shows today's count without Tommy's own watch (player card, free agent lists, trade sheet).
PRIVATE like the trade marks: data/watch_counts/ (git-ignored) travels with the cloud's stored model data;
latest.json -> refresh-model.yml -> R2 private/watch_counts.json -> /api/watch-counts. Print counts only.

  data/watch_counts/log.csv   date, pid, n (teams watching, Tommy's included), mine (1 = on Tommy's own list), tid (team he is on, 0 = none), status.
                              Only players with n > 0: a player missing on a day that is in the log had nobody watching.
  data/watch_counts/latest.json   {generated, n: {player id: other teams watching}}, only those above 0
Non-critical step in refresh_all.py.   python research/pull_watch_counts.py   (from ingest/)
"""
import csv
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.stdout.reconfigure(encoding="utf-8")
OUT = Path(__file__).resolve().parent / "data" / "watch_counts"
ET = ZoneInfo("America/New_York")
ME = "DRNK"
FIELDS = ["date", "pid", "n", "mine", "tid", "status"]
FREE_AGENTS, BATCH = 800, 60


def main():
    import config
    from espn_api.basketball import League
    import season_calendar as SCAL
    lg = League(league_id=config.LEAGUE_ID, year=SCAL.season(), espn_s2=config.ESPN_S2, swid=config.SWID)

    def players(view, flt):
        return lg.espn_request.league_get(params={"view": view}, headers={"x-fantasy-filter": json.dumps({"players": flt})})["players"]
    teams = lg.espn_request.league_get(params={"view": ["mTeam", "mRoster"]})["teams"]
    own = {e["playerId"]: t["id"] for t in teams for e in t["roster"]["entries"]}
    mine = set(next(t for t in teams if t["abbrev"] == ME).get("watchList") or [])
    free = {p["id"]: p["status"] for p in players("kona_player_info", {"filterStatus": {"value": ["FREEAGENT", "WAIVERS"]}, "limit": FREE_AGENTS, "sortPercOwned": {"sortPriority": 1, "sortAsc": False}})}
    ids = list(dict.fromkeys([*own, *free, *mine]))
    with ThreadPoolExecutor(4) as ex:
        cards = [p for ps in ex.map(lambda i: players("kona_playercard", {"filterIds": {"value": ids[i:i + BATCH]}}), range(0, len(ids), BATCH)) for p in ps]
    n = {p["id"]: (p.get("tradeBlock") or {}).get("teamsWatching") or 0 for p in cards}
    if not any(n.values()) or len(n) < 0.9 * len(ids):
        raise RuntimeError(f"watch counts missing ({len(n)} of {len(ids)} cards, {sum(v > 0 for v in n.values())} watched): the feed's format changed")
    today = datetime.now(ET).date().isoformat()
    rows = [{"date": today, "pid": i, "n": v, "mine": int(i in mine), "tid": own.get(i, 0), "status": "ONTEAM" if i in own else free.get(i, "")} for i, v in sorted(n.items()) if v]
    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / "log.csv"
    log = list(csv.DictReader(open(f, encoding="utf-8", newline=""))) if f.exists() else []
    log = [r for r in log if r["date"] != today] + rows          # a rerun replaces the day
    tmp = f.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8", newline="") as h:
        w = csv.DictWriter(h, FIELDS)
        w.writeheader()
        w.writerows(log)
    tmp.replace(f)
    others = {str(r["pid"]): r["n"] - r["mine"] for r in rows if r["n"] > r["mine"]}
    (OUT / "latest.json").write_text(json.dumps({"generated": datetime.now(timezone.utc).isoformat(timespec="seconds"), "n": others}), encoding="utf-8")
    print(f"{len(n)} players read, {len(rows)} watched; {len({r['date'] for r in log})} days logged")       # counts only: workflow logs are public


if __name__ == "__main__":
    main()
