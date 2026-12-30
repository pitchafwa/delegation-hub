"""Pull the current season's full NBA schedule from ESPN's public scoreboard (one request per date) and write dashboard/nba_schedule.json:
{"generated":..., "tv": {date: {"AWAY@HOME": "NBC"}} (national broadcasts only), "games": {"2026-10-20": [["BOS","DET","19:00Z"], ...]}}  (away, home, tip-off UTC).  Used for schedule-aware roster planning
(games per team per fantasy week, back-to-backs, playoff-week game counts). Team codes are normalised to nba_api style (NYK, SAS, GSW, ...)."""
import json
import sys
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import requests

from season import current_season_id
from team_abbr import FIX, is_cup_final

sys.stdout.reconfigure(encoding="utf-8")
HUB = Path(__file__).resolve().parent.parent.parent / "dashboard"
SID = current_season_id()
START, END = date(SID - 1, 10, 10), date(SID, 4, 20)          # openers fall Oct 17-24; only regular-season games are kept, so preseason and play-in days drop out
games, tv, d = {}, {}, START
while d <= END:
    for i in range(3):
        try:
            j = requests.get("https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard", params={"dates": d.strftime("%Y%m%d")}, timeout=30).json()
            break
        except Exception:
            j, _ = {}, time.sleep(2)
    day, tvd = [], {}
    for ev in j.get("events", []):
        if (ev.get("season") or {}).get("type", 2) != 2 or is_cup_final(ev):
            continue                  # does not count in fantasy
        comp = ev["competitions"][0]["competitors"]
        h = next((c for c in comp if c["homeAway"] == "home"), None)
        a = next((c for c in comp if c["homeAway"] == "away"), None)
        if h and a and h["team"].get("abbreviation") and a["team"].get("abbreviation"):
            names = [n for b in ev["competitions"][0].get("broadcasts", []) if b.get("market") == "national" for n in b.get("names", [])]
            if names:
                tvd[FIX.get(a["team"]["abbreviation"], a["team"]["abbreviation"]) + "@" + FIX.get(h["team"]["abbreviation"], h["team"]["abbreviation"])] = "/".join(names)
            day.append([FIX.get(a["team"]["abbreviation"], a["team"]["abbreviation"]), FIX.get(h["team"]["abbreviation"], h["team"]["abbreviation"]), ev["date"][11:16] + "Z"])
    if day:
        games[d.isoformat()] = day
    if tvd:
        tv[d.isoformat()] = tvd
    d += timedelta(days=1)
    time.sleep(0.15)
if sum(len(v) for v in games.values()) < 1000:              # July to mid-August: the NBA has not published the new season yet
    sys.exit(print(f"season {SID}: only {sum(len(v) for v in games.values())} games published; keeping the schedule on file"))
out = {"generated": datetime.now(timezone.utc).isoformat(), "games": games, "tv": tv}
(HUB / "nba_schedule.json").write_text(json.dumps(out, separators=(",", ":")), encoding="utf-8")
n = sum(len(v) for v in games.values())
print(f"{len(games)} game days, {n} games, {min(games)} .. {max(games)}")
