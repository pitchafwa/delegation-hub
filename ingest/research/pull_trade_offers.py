"""Trade offers other owners made this season, once a day (2026-12-28, Tommy): what each owner chases and shops.

ESPN shows both sides of an offer between two other teams once it is withdrawn or expires (a declined one shows only that somebody declined: src/offer_watch.js catches those; an open one, nothing), plus
every offer made to Tommy. Offers that went through are left out. Tommy's own offers are left out: they say nothing about the others.
PRIVATE like the trade odds and marks: data/trade_offers/ (git-ignored) -> refresh-model.yml -> R2 private/trade_offers.json -> /api/trade-offers. Print counts only.

  data/trade_offers/latest.json  {generated, offers: [{d: "2026-12-22", by, to, give: [player ids], get: [player ids]}], names: {id: name}}   team ids; newest first
                                  + all: [{id, d?, end?, by, to, give, get, how}]   every offer whose players ESPN shows, Tommy's and completed trades too, for Trades > Offers.
    d = day made (unknown for withdrawn ones between others), end = day it ended, how = open | accepted | declined | withdrawn | expired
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


def outcome(l):
    """How an offer ended, from every record under its id. ESPN's own timer (memberId TradeTask...) cancels an expired one; a decline cancels it too."""
    first = lambda f: min((t for t in l if f(t)), key=lambda t: t["proposedDate"], default=None)
    for how, f in (("accepted", lambda t: t["type"] in ("TRADE_ACCEPT", "TRADE_UPHOLD")), ("declined", lambda t: t["type"] == "TRADE_DECLINE"),
                   ("canceled", lambda t: t["type"] == "TRADE_PROPOSAL" and t.get("status") == "CANCELED")):
        t = first(f)
        if t:
            return ("expired" if str(t.get("memberId")).startswith("TradeTask") else "withdrawn") if how == "canceled" else how, t
    return "open", None


def history(tx, trades):
    """trades: completed ones from ESPN's activity feed, [(ms, [(player, from team, to team)])]. It has no offer id: matched to the accept in the 3 days before."""
    day = lambda ms: datetime.fromtimestamp(ms / 1000, ET).date().isoformat()
    by_id, out, used = {}, {}, set()
    for t in tx:
        by_id.setdefault(t.get("relatedTransactionId") or t["id"], []).append(t)
    for k, l in by_id.items():
        p = next((t for t in sorted(l, key=lambda t: t["id"] != k) if t["type"] == "TRADE_PROPOSAL" and t.get("items")), None)
        it = [i for i in (p or {}).get("items") or [] if i["type"] == "TRADE" and i.get("playerId", 0) > 0]
        teams = {i["fromTeamId"] for i in it} | {i["toTeamId"] for i in it}
        if len(teams) != 2 or p["teamId"] not in teams:
            continue
        how, end = outcome(l)
        by = p["teamId"]
        out[k] = {"id": k, "d": day(p["proposedDate"]) if p["id"] == k else None, "end": day(end["proposedDate"]) if end else None, "by": by, "to": (teams - {by}).pop(),
                  "give": sorted(i["playerId"] for i in it if i["fromTeamId"] == by), "get": sorted(i["playerId"] for i in it if i["toTeamId"] == by), "how": how}
    acc = {k: a for k, l in by_id.items() for a in [outcome(l)] if a[0] == "accepted"}
    for ms, moves in sorted(trades):
        teams = {x for _, a, b in moves for x in (a, b)}
        if len(teams) != 2:
            continue
        c = [(a[1]["proposedDate"], k) for k, a in acc.items() if k not in used and a[1]["type"] == "TRADE_ACCEPT" and a[1]["teamId"] in teams and 0 <= ms - a[1]["proposedDate"] <= 3 * 864e5
             and (k not in out or {out[k]["by"], out[k]["to"]} == teams)]
        k = max(c)[1] if c else f"trade{ms}"
        used.add(k)
        if k in out:                                # Tommy's own: already read in full
            continue
        to = acc[k][1]["teamId"] if c else min(teams)      # the team that accepted did not make the offer
        by = (teams - {to}).pop()
        out[k] = {"id": k, "d": None, "end": day(acc[k][1]["proposedDate"] if c else ms), "by": by, "to": to, "give": sorted(p for p, a, _ in moves if a == by),
                  "get": sorted(p for p, a, _ in moves if a == to), "how": "accepted", **({} if c else {"unk": 1})}
    return sorted(out.values(), key=lambda o: o["end"] or o["d"], reverse=True)


def completed(lg):
    f = {"topics": {"filterType": {"value": ["ACTIVITY_TRANSACTIONS"]}, "limit": 200, "limitPerMessageSet": {"value": 100}, "offset": 0,
                    "sortMessageDate": {"sortPriority": 1, "sortAsc": False}, "filterIncludeMessageTypeIds": {"value": [244]}}}      # 244 = traded; nothing else is asked for
    d = lg.espn_request.league_get(extend="/communication/", params={"view": "kona_league_communication"}, headers={"x-fantasy-filter": json.dumps(f)})
    return [(t["date"], [(m["targetId"], m["from"], m["to"]) for m in t["messages"] if m["messageTypeId"] == 244]) for t in d.get("topics", [])]


def main():
    import config
    from espn_api.basketball import League
    import season_calendar as SCAL
    lg = League(league_id=config.LEAGUE_ID, year=SCAL.season(), espn_s2=config.ESPN_S2, swid=config.SWID)
    get = lambda sp: lg.espn_request.league_get(params={"view": ["mTransactions2"], "scoringPeriodId": sp}).get("transactions", [])
    with ThreadPoolExecutor(4) as ex:
        tx = list({t["id"]: t for ts in ex.map(get, range(0, lg.scoringPeriodId + 1)) for t in ts}.values())
    if not tx:
        raise RuntimeError("no transactions in ESPN's answer: the feed's format changed")
    offers = build(tx, next(t.team_id for t in lg.teams if t.team_abbrev == ME))
    every = history(tx, completed(lg))
    names = {p: lg.player_map.get(p) for o in every for p in o["give"] + o["get"]}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "latest.json").write_text(json.dumps({"generated": datetime.now(timezone.utc).isoformat(timespec="seconds"), "offers": offers, "all": every,
                                                 "names": {str(k): v for k, v in names.items() if v}}, ensure_ascii=False), encoding="utf-8")
    print(f"{len(tx)} transactions read, {len(offers)} offers kept, {len(every)} listed")       # counts only: workflow logs are public


if __name__ == "__main__":
    main()
