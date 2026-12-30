"""ESPN's crowd numbers for every player, saved once a day (2026-12-24, Tommy: they feed the league price, and past days cannot be recovered): share of ESPN leagues that
roster him and start him, the 7-day change, average draft position and average auction price. Public feed, no login. Private file data/espn_crowd/<ET date>.csv: git-ignored,
it travels with the model data in R2 (refresh-model.yml). Run from ingest/:  .venv/Scripts/python research/pull_espn_crowd.py"""
import json
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import requests

sys.stdout.reconfigure(encoding="utf-8")
OUT = Path(__file__).resolve().parent / "data" / "espn_crowd"
F = {"own": "percentOwned", "start": "percentStarted", "chg7": "percentChange", "adp": "averageDraftPosition", "adp_chg": "averageDraftPositionPercentChange", "auction": "auctionValueAverage", "auction_chg": "auctionValueAverageChange"}

if __name__ == "__main__":
    now = datetime.now(ZoneInfo("America/New_York"))
    season = now.year + (now.month >= 7)
    r = requests.get(f"https://lm-api-reads.fantasy.espn.com/apis/v3/games/fba/seasons/{season}/segments/0/leaguedefaults/1", params={"view": "kona_player_info"},
                     headers={"x-fantasy-filter": json.dumps({"players": {"limit": 500, "sortPercOwned": {"sortPriority": 1, "sortAsc": False}}})}, timeout=60)
    if r.status_code == 404 and now.month in (7, 8, 9):      # ESPN opens the new season some weeks after July 1
        sys.exit(print(f"ESPN has no season {season} yet: nothing to log"))
    r.raise_for_status()
    rows = []
    for e in r.json()["players"]:
        p = e["player"]
        o = p.get("ownership") or {}
        rows.append({"id": p["id"], "name": p["fullName"], "status": p.get("injuryStatus"), **{k: round(o[v], 3) if o.get(v) is not None else None for k, v in F.items()}})
    x = pd.DataFrame(rows)
    if len(x) < 300 or x.start.notna().sum() < 300 or x.own.max() < 90:
        raise SystemExit(f"ESPN's feed looks wrong ({len(x)} players); nothing saved")
    OUT.mkdir(parents=True, exist_ok=True)
    x.to_csv(OUT / f"{now:%Y-%m-%d}.csv", index=False)
    print(f"saved {len(x)} players, {now:%Y-%m-%d}; {len(list(OUT.glob('*.csv')))} days so far")
