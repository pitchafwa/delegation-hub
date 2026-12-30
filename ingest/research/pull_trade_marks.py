"""ESPN trade marks ("On the block" / "Untouchable"), set by hand by each manager, once a day (2026-12-28, Tommy).

PRIVATE: what other managers marked never goes in the repo, the public page files or a workflow log. Written under data/trade_marks/ (git-ignored, carried in the
cloud's own storage); refresh-model.yml copies latest.json to R2 private/trade_marks.json, and the hub's Worker serves it at /api/trade-marks behind the login.

  data/trade_marks/log.csv      one row per mark per day, NORMAL (a mark taken back) and marks on players since traded away included, for grading later
  data/trade_marks/latest.json  {generated, marks: [{id, tid, m: "block" | "unt", since: first day seen, or null if it was already there when logging began}]}
latest.json keeps a mark only while the player is still on the team that set it: ESPN leaves old marks behind after a trade.
Non-critical step in refresh_all.py.   python research/pull_trade_marks.py   (from ingest/)
"""
import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.stdout.reconfigure(encoding="utf-8")
OUT = Path(__file__).resolve().parent / "data" / "trade_marks"
ET = ZoneInfo("America/New_York")
FIELDS = ["date", "tid", "pid", "mark", "on_team"]
SHOW = {"ON_THE_BLOCK": "block", "UNTOUCHABLE": "unt"}


def rows_from(teams, today):
    if not teams or not any("tradeBlock" in t for t in teams):
        raise RuntimeError("no trade marks field in ESPN's answer: the feed's format changed")
    rows = []
    for t in teams:
        on = {e["playerId"] for e in t["roster"]["entries"]}
        for pid, mark in ((t.get("tradeBlock") or {}).get("players") or {}).items():
            rows.append({"date": today, "tid": t["id"], "pid": int(pid), "mark": mark, "on_team": int(int(pid) in on)})
    return rows


def since(log, r):
    """first day of the unbroken run of this mark, None when it reaches back to the first day logged"""
    days = sorted({x["date"] for x in log}, reverse=True)
    had = {x["date"] for x in log if int(x["tid"]) == r["tid"] and int(x["pid"]) == r["pid"] and x["mark"] == r["mark"] and int(x["on_team"])}
    first = None
    for d in days:
        if d not in had:
            return first
        first = d
    return None


def main():
    import config
    from espn_api.basketball import League
    import season_calendar as SCAL
    lg = League(league_id=config.LEAGUE_ID, year=SCAL.season(), espn_s2=config.ESPN_S2, swid=config.SWID)
    today = datetime.now(ET).date().isoformat()
    rows = rows_from(lg.espn_request.league_get(params={"view": ["mTeam", "mRoster"]})["teams"], today)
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
    marks = [{"id": r["pid"], "tid": r["tid"], "m": SHOW[r["mark"]], "since": since(log, r)} for r in rows if r["on_team"] and r["mark"] in SHOW]
    (OUT / "latest.json").write_text(json.dumps({"generated": datetime.now(timezone.utc).isoformat(timespec="seconds"), "marks": marks}), encoding="utf-8")
    print(f"{len(rows)} trade marks logged, {len(marks)} shown")       # counts only: workflow logs are public


if __name__ == "__main__":
    main()
