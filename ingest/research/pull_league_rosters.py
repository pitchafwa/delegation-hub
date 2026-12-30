"""Pull the CURRENT fantasy rosters of every team in Tommy's ESPN league (2026-27 = seasonId 2027)
and write dashboard/league_rosters.json for the site's league-context features (Owner column,
free-agent filter, Teams view).

Player ids are mapped to the hub's ids ('c'/'p' + NBA person id) via the ESPN->NBA crosswalk, with a
name fallback (same scheme as pull_espn_adp.py); anything that can't be mapped keeps its ESPN name
and shows on the team page but has no valuation.

Published data is deliberately minimal: team name/abbrev/logo and each player's slot, injury status
and how he was acquired. No owner names, no cookies, nothing from .env.
Run:  uv run python research/pull_league_rosters.py   (from ingest/)
"""
import json
import re
import sys
import unicodedata
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from espn_api.basketball import League

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config

from season import current_season_id
from new_season import open_league

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parent
HUB = ROOT.parent.parent / "dashboard"


def norm(n):
    n = unicodedata.normalize("NFKD", n).encode("ascii", "ignore").decode()
    n = re.sub(r"\b(jr|sr|ii|iii|iv)\b\.?", "", n, flags=re.I)
    return re.sub(r"\s+", " ", re.sub(r"[^a-z ]", "", n.lower())).strip()


# ESPN id -> NBA id. The big crosswalk CSV is gitignored (not ours to republish), so a small committed map
# (espn_id_map.json, only ids that matter here) is what CI uses; it is refreshed from the CSV whenever the CSV exists.
MAP_PATH = ROOT / "espn_id_map.json"
CW_PATH = ROOT / "data" / "espn_nba_id_crosswalk.csv"
e2n = {int(k): int(v) for k, v in json.load(open(MAP_PATH)).items()} if MAP_PATH.exists() else {}
if CW_PATH.exists():
    _cw = pd.read_csv(CW_PATH, encoding="latin1").dropna(subset=["ESPNID", "NBAID"])
    e2n.update(dict(zip(_cw["ESPNID"].astype(int), _cw["NBAID"].astype(int))))
hub = json.load(open(HUB / "hub_data.json", encoding="utf-8"))
hub_ids = {p["id"] for p in hub["players"]}
hub_by_name = {norm(p["player"]): p["id"] for p in hub["players"]}


def hub_id(espn_id, name):
    nba = e2n.get(int(espn_id))
    if nba is not None:
        for pre in ("c", "p"):
            if f"{pre}{nba}" in hub_ids:
                return f"{pre}{nba}"
    return hub_by_name.get(norm(name))


lg, SEASON_ID = open_league(current_season_id())          # last season's league until ESPN has opened the new one
teams, unmapped = [], []
for t in lg.teams:
    roster = []
    for pl in t.roster:
        hid = hub_id(pl.playerId, pl.name)
        if hid is None:
            unmapped.append((t.team_abbrev, pl.name))
        roster.append({"espn_id": pl.playerId, "name": pl.name, "id": hid, "slot": pl.lineupSlot,
                       "injury": pl.injuryStatus, "acq": getattr(pl, "acquisitionType", None)})
    teams.append({"id": t.team_id, "name": t.team_name.strip(), "abbrev": t.team_abbrev, "logo": t.logo_url,
                  "roster": roster})

empty_teams = [t["abbrev"] for t in teams if not t["roster"]]
if len(teams) < 12 or empty_teams:
    # NOT a fixed total-player floor (150, assuming a full post-draft roster): real roster size legitimately swings a lot over the season --
    # keepers-only right after the keeper deadline (as low as ~1-5/team, confirmed 2026-09-30: this exact check wrongly refused a real, correct
    # 36-player keepers-only pull), full after the draft, then normal add/drop churn in-season. A per-team emptiness check catches a genuine API
    # failure (a team that got nothing back) without assuming any particular roster size is "right" for wherever the season happens to be.
    sys.exit(f"refusing to write: only {len(teams)} teams came back from ESPN" + (f"; empty rosters: {empty_teams}" if empty_teams else ""))

# second guard, caught 2026-10-01: ESPN itself can return a transiently inconsistent snapshot -- one real pull came back with real-looking but
# WRONG roster sizes (5 to 19 players/team, no two alike) hours before the actual draft, which this looked like genuine data and committed. If
# the league's own draft status says nothing has been drafted yet, nobody should have more than a few keepers on their roster; if any team does,
# this is exactly that bad-snapshot pattern again, not a real state -- refuse rather than publish it.
try:
    draft_detail = lg.espn_request.get_league_draft().get("draftDetail", {})
except Exception as ex:
    draft_detail = {}
    print(f"couldn't check draft status ({ex}); skipping the pre-draft roster-size guard")
# 2026-12-30: only once the keeper deadline has passed. Before it, full rosters (5 to 19 players in September 2026) are what ESPN really has.
try:
    _dl = lg.espn_request.league_get(params={"view": ["mSettings"]})["settings"]["draftSettings"].get("keeperDeadlineDate") or 0
except Exception:
    _dl = 0
if draft_detail and not draft_detail.get("drafted") and not draft_detail.get("inProgress") and datetime.now(timezone.utc).timestamp() * 1000 > _dl:
    KEEPER_CAP_MARGIN = 6   # real cap is 5 keepers/team; a little headroom, not enough to let a bad ~15-19 snapshot through
    bloated = {t["abbrev"]: len(t["roster"]) for t in teams if len(t["roster"]) > KEEPER_CAP_MARGIN}
    if bloated:
        sys.exit(f"refusing to write: draft hasn't started yet but these teams show more than {KEEPER_CAP_MARGIN} players -- "
                  f"a known bad-snapshot pattern (2026-10-01), not a real state: {bloated}")
if CW_PATH.exists():  # keep the committed map current (only hub players' ids)
    nba_hub = {int(i[1:]) for i in hub_ids}
    MAP_PATH.write_text(json.dumps({str(k): v for k, v in sorted(e2n.items()) if v in nba_hub}, separators=(",", ":")))
out = {"generated": datetime.now(timezone.utc).isoformat(), "season": SEASON_ID, "league": lg.settings.name,
       "roster_size": max(len(t["roster"]) for t in teams), "teams": teams}
(HUB / "league_rosters.json").write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
n = sum(len(t["roster"]) for t in teams)
print(f"{len(teams)} teams, {n} rostered players, {n - len(unmapped)} mapped to hub valuations")
for u in unmapped:
    print("  unmapped:", u)
