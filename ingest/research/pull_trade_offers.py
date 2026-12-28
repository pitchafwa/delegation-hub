"""Trade offers other owners made this season, once a day (2026-12-28, Tommy): what each owner chases and shops.

ESPN shows both sides of an offer between two other teams once it is withdrawn or expires (a declined one shows only that somebody declined: src/offer_watch.js catches those; an open one, nothing), plus
every offer made to Tommy. Offers that went through are left out. Tommy's own offers are left out: they say nothing about the others.
PRIVATE like the trade odds and marks: data/trade_offers/ (git-ignored) -> refresh-model.yml -> R2 private/trade_offers.json -> /api/trade-offers. Print counts only.

  data/trade_offers/latest.json  {generated, offers: [{d: "2026-12-22", by, to, give: [player ids], get: [player ids]}], names: {id: name}}   team ids; newest first
The page turns these into scores (index.html, OFFERS). offer_signal_study.py checks the signal on past seasons.
Non-critical step in refresh_all.py.   python research/pull_trade_offers.py   (from ingest/)
"""
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.stdout.reconfigure(encoding="utf-8")
OUT = Path(__file__).resolve().parent / "data" / "trade_offers"
ET = ZoneInfo("America/New_York")
ME = "DRNK"


def build(tx, me):
    done = {t.get("relatedTransactionId") for t in tx if t["type"] in ("TRADE_ACCEPT", "TRADE_UPHOLD")}
    out, seen = [], set()
    for t in tx:
        if t["type"] != "TRADE_PROPOSAL" or t["id"] in done or t["teamId"] == me:
            continue
        it = [i for i in t.get("items") or [] if i["type"] == "TRADE" and i.get("playerId", 0) > 0]
        by, teams = t["teamId"], {i["fromTeamId"] for i in it} | {i["toTeamId"] for i in it}
        if len(teams) != 2 or by not in teams:
            continue
        o = {"d": datetime.fromtimestamp(t["proposedDate"] / 1000, ET).date().isoformat(), "by": by, "to": (teams - {by}).pop(),
             "give": sorted(i["playerId"] for i in it if i["fromTeamId"] == by), "get": sorted(i["playerId"] for i in it if i["toTeamId"] == by)}
        k = json.dumps(o)
        if k not in seen:                       # the same offer sent twice in a day counts once
            seen.add(k)
            out.append(o)
    return sorted(out, key=lambda o: o["d"], reverse=True)


def main():
    import config
    from espn_api.basketball import League
    lg = League(league_id=config.LEAGUE_ID, year=config.SEASON, espn_s2=config.ESPN_S2, swid=config.SWID)
    get = lambda sp: lg.espn_request.league_get(params={"view": ["mTransactions2"], "scoringPeriodId": sp}).get("transactions", [])
    with ThreadPoolExecutor(4) as ex:
        tx = list({t["id"]: t for ts in ex.map(get, range(0, lg.scoringPeriodId + 1)) for t in ts}.values())
    if not tx:
        raise RuntimeError("no transactions in ESPN's answer: the feed's format changed")
    offers = build(tx, next(t.team_id for t in lg.teams if t.team_abbrev == ME))
    names = {p: lg.player_map.get(p) for o in offers for p in o["give"] + o["get"]}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "latest.json").write_text(json.dumps({"generated": datetime.now(timezone.utc).isoformat(timespec="seconds"), "offers": offers,
                                                 "names": {str(k): v for k, v in names.items() if v}}, ensure_ascii=False), encoding="utf-8")
    print(f"{len(tx)} transactions read, {len(offers)} offers kept")       # counts only: workflow logs are public


if __name__ == "__main__":
    main()
