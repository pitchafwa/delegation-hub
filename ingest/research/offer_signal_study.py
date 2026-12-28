"""Do other owners' trade offers tell us anything? (2026-12-28, Tommy.) ESPN shows both sides of an offer between two other teams once it is withdrawn or expires.
For every offer that did NOT go through, 2023-24 on: (a) was the player its maker offered traded away within 60 days, (b) did its maker end up with the player he asked for?
By the number of tries so far (one try = one partner on one day), next to every other player on the same roster that day. Known on the day only. Counts are printed, no names.
Needs data/league_transactions_<year>.json + league_days (2027: the elig file; its transactions are read live).   Run from ingest/: .venv/Scripts/python research/offer_signal_study.py"""
import json
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
D = HERE / "data"
WIN = 60
res = {"offered": defaultdict(list), "wanted": defaultdict(list), "demand": defaultdict(list)}
base = {"out": [], "in": []}


def live(year):
    import config
    from espn_api.basketball import League
    lg = League(league_id=config.LEAGUE_ID, year=year, espn_s2=config.ESPN_S2, swid=config.SWID)
    get = lambda sp: lg.espn_request.league_get(params={"view": ["mTransactions2"], "scoringPeriodId": sp}).get("transactions", [])
    with ThreadPoolExecutor(6) as ex:
        return list({t["id"]: t for ts in ex.map(get, range(0, lg.scoringPeriodId + 1)) for t in ts}.values())


for y in (2024, 2025, 2026, 2027):
    T = live(y) if y == 2027 else json.load(open(D / f"league_transactions_{y}.json"))
    days = json.load(open(D / (f"league_days_elig_{y}.json" if y == 2027 else f"league_days_{y}.json")))
    on = defaultdict(dict)
    for d, recs in days.items():
        for r in recs:
            for e in r["e"]:
                on[e[0]][int(d)] = r["team"]
    adds = {(i["playerId"], t["scoringPeriodId"]) for t in T if t["type"] in ("FREEAGENT", "WAIVER") and t.get("status") == "EXECUTED" for i in t.get("items", [])}
    trades = defaultdict(list)                       # pid -> [(day, from, to)] by trade
    for p, bd in on.items():
        ds = sorted(bd)
        for a, b in zip(ds, ds[1:]):
            if b == a + 1 and bd[a] != bd[b] and (p, a) not in adds and (p, b) not in adds:
                trades[p].append((b, bd[a], bd[b]))
    last = max(map(int, days))
    done = {t.get("relatedTransactionId") for t in T if t["type"] in ("TRADE_ACCEPT", "TRADE_UPHOLD")}
    tries = defaultdict(set)
    offers = sorted((t for t in T if t["type"] == "TRADE_PROPOSAL" and t["id"] not in done), key=lambda t: t["proposedDate"])
    counted, bdone = set(), set()
    for t in offers:
        o, d = t["teamId"], t["scoringPeriodId"]
        if o == 12 and y == 2027 or d + 14 > last:           # Tommy's own offers this season are not a signal about someone else
            continue
        it = [i for i in t.get("items") or [] if i["type"] == "TRADE" and i.get("playerId", 0) > 0]
        if (o, d) not in bdone:
            bdone.add((o, d))
            for p, bd in on.items():
                h = bd.get(d, bd.get(d + 1))
                if h == o:
                    base["out"].append(any(d < x[0] <= d + WIN and x[1] == o for x in trades[p]))
                elif h:
                    base["in"].append(any(d < x[0] <= d + WIN and x[2] == o for x in trades[p]))
        for i in it:
            p, f, to = i["playerId"], i["fromTeamId"], i["toTeamId"]
            k = "offered" if f == o else "wanted"
            tries[k, o, p].add((to if f == o else f, d))
            n = min(len(tries[k, o, p]), 3)
            if (k, o, p, n) not in counted:                    # each player counts once per level
                counted.add((k, o, p, n))
                res[k][n].append(any(d < x[0] <= d + WIN and (x[1] == o if f == o else x[2] == o) for x in trades[p]))
            if k == "wanted":
                tries["demand", 0, p].add(o)
                m = min(len(tries["demand", 0, p]), 2)
                if ("demand", p, m) not in counted:
                    counted.add(("demand", p, m))
                    res["demand"][m].append(any(d < x[0] <= d + WIN for x in trades[p]))
    print(y, "offers used", len(bdone), "maker-days; trades seen", sum(map(len, trades.values())), "players moved")
pc = lambda v: f"{100 * sum(v) / max(len(v), 1):.0f}% ({sum(v)} of {len(v)})"
print("offered by his owner -> traded away in 60 days | tries 1, 2, 3+:", {n: pc(v) for n, v in sorted(res["offered"].items())}, "| everyone on those rosters", pc(base["out"]))
print("asked for -> maker gets him in 60 days | tries 1, 2, 3+:", {n: pc(v) for n, v in sorted(res["wanted"].items())}, "| any other-team player", pc(base["in"]))
print("asked for -> traded to anyone | 1 owner, 2+ owners:", {n: pc(v) for n, v in sorted(res["demand"].items())})
