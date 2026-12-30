"""Waiver claims other owners lost or canceled this season, once a day (2026-12-28, Tommy): who they wanted, and who they would have dropped.

ESPN shows both players once a claim is lost or canceled (never while it is open). Claims that went through are left out, and so are Tommy's own.
Named drops: 36 of 44 were dropped within 14 days (named_drop_study.py), so `drops` keeps the last DROP_DAYS days, only while he is still on that roster and was not
dropped since. PRIVATE like the offers: data/claims/ (git-ignored) -> refresh-model.yml -> R2 private/claims.json -> /api/claims. Print counts only.

  data/claims/latest.json  {generated, claims: [{d, by, add: [player ids], drop: [player ids], s: "lost" | "canceled"}], drops: [{id, tid, d, s, for: [player ids]}],
                            names: {id: name}}   team ids; newest first
The page (index.html): claims count toward wants and demand (OFFERS block), drops are the Likely drops tab under Today > Free agents.
Non-critical step in refresh_all.py.   python research/pull_claims.py   (from ingest/)
"""
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.stdout.reconfigure(encoding="utf-8")
OUT = Path(__file__).resolve().parent / "data" / "claims"
ET = ZoneInfo("America/New_York")
ME = "DRNK"
DROP_DAYS = 14


def build(tx, me, own, now):
    """(claims, drops). own = {player id: team id} on rosters right now; now = aware datetime."""
    ids = lambda t, kind: sorted(i["playerId"] for i in t.get("items") or [] if i["type"] == kind and i.get("playerId", 0) > 0)
    dropped = {}                                # (team, player) -> last time he was really dropped
    for t in tx:
        if t.get("status") == "EXECUTED" and t["type"] in ("FREEAGENT", "WAIVER", "ROSTER"):
            for i in t.get("items") or []:
                if i["type"] == "DROP":
                    k = (i["fromTeamId"], i["playerId"])
                    dropped[k] = max(dropped.get(k, 0), t["proposedDate"])
    claims, drops, seen = [], {}, set()
    for t in sorted(tx, key=lambda t: t.get("proposedDate") or 0, reverse=True):
        st = str(t.get("status"))
        if t["type"] != "WAIVER" or t["teamId"] == me or not (st == "CANCELED" or st.startswith("FAILED")):
            continue
        at = datetime.fromtimestamp(t["proposedDate"] / 1000, ET)
        c = {"d": at.date().isoformat(), "by": t["teamId"], "add": ids(t, "ADD"), "drop": ids(t, "DROP"), "s": "canceled" if st == "CANCELED" else "lost"}
        if json.dumps(c) in seen or not c["add"]:
            continue
        seen.add(json.dumps(c))
        claims.append(c)
        for p in c["drop"]:
            if at >= now - timedelta(days=DROP_DAYS) and own.get(p) == c["by"] and dropped.get((c["by"], p), 0) < t["proposedDate"]:
                drops.setdefault(p, {"id": p, "tid": c["by"], "d": c["d"], "s": c["s"], "for": c["add"]})      # newest claim only
    return claims, list(drops.values())


def main():
    import config
    from espn_api.basketball import League
    import season_calendar as SCAL
    lg = League(league_id=config.LEAGUE_ID, year=SCAL.season(), espn_s2=config.ESPN_S2, swid=config.SWID)
    get = lambda sp: lg.espn_request.league_get(params={"view": ["mTransactions2"], "scoringPeriodId": sp}).get("transactions", [])
    with ThreadPoolExecutor(4) as ex:
        tx = list({t["id"]: t for ts in ex.map(get, range(0, lg.scoringPeriodId + 1)) for t in ts}.values())
    own = {p.playerId: t.team_id for t in lg.teams for p in t.roster}
    if not tx or not own:
        raise RuntimeError("no transactions or rosters in ESPN's answer: the feed's format changed")
    claims, drops = build(tx, next(t.team_id for t in lg.teams if t.team_abbrev == ME), own, datetime.now(ET))
    names = {p: lg.player_map.get(p) for c in claims for p in c["add"] + c["drop"]}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "latest.json").write_text(json.dumps({"generated": datetime.now(timezone.utc).isoformat(timespec="seconds"), "claims": claims, "drops": drops,
                                                 "names": {str(k): v for k, v in names.items() if v}}, ensure_ascii=False), encoding="utf-8")
    print(f"{len(tx)} transactions read, {len(claims)} claims kept, {len(drops)} named drops still rostered")       # counts only: workflow logs are public


if __name__ == "__main__":
    main()
