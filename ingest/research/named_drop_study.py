"""When an owner's waiver claim is lost or canceled, ESPN then shows who he would have dropped for it. Does that player get dropped soon? (2026-12-28, Tommy.)
Only what was knowable in time: a player dropped in the same waiver run (within 2 hours) is left out, and the clock starts after it. Compared with every rostered player.
Counts only, no names. Run from ingest/: .venv/Scripts/python research/named_drop_study.py [this season's transactions file]"""
import json
import sys
from collections import defaultdict
from pathlib import Path

D = Path(__file__).resolve().parent / "data"
H, DAY = 36e5, 864e5
hits, same, base = defaultdict(list), 0, [0, 0]
for y in (2024, 2025, 2026, 2027):
    T = json.load(open(sys.argv[1] if y == 2027 and len(sys.argv) > 1 else D / f"league_transactions_{y}.json"))
    days = json.load(open(D / (f"league_days_elig_{y}.json" if y == 2027 else f"league_days_{y}.json")))
    end = max(t.get("proposedDate") or 0 for t in T)
    drops, start, seen = defaultdict(list), {}, set()
    for t in T:
        if t.get("proposedDate") and t["type"] != "DRAFT":
            start.setdefault(t["scoringPeriodId"], t["proposedDate"])
        if t.get("status") == "EXECUTED" and t["type"] in ("FREEAGENT", "WAIVER", "ROSTER"):
            for i in t.get("items") or []:
                if i["type"] == "DROP":
                    drops[i["fromTeamId"], i["playerId"]].append(t["proposedDate"])
    for t in sorted(T, key=lambda t: t.get("proposedDate") or 0):
        st = str(t.get("status"))
        if t["type"] != "WAIVER" or not (st == "CANCELED" or st.startswith("FAILED")) or (y == 2027 and t["teamId"] == 12) or t["proposedDate"] > end - 14 * DAY:
            continue
        for i in t.get("items") or []:
            k = (t["teamId"], i["playerId"], t["proposedDate"] // (7 * DAY))
            if i["type"] != "DROP" or k in seen:
                continue
            seen.add(k)
            g = [x - t["proposedDate"] for x in drops[t["teamId"], i["playerId"]] if x > t["proposedDate"] - 2 * H]
            if g and min(g) <= 2 * H:
                same += 1
                continue
            hits["canceled" if st == "CANCELED" else "lost"].append(min(g) / DAY if g else 1e9)
    for d in list(days)[10:-14:10]:
        if int(d) in start:
            for r in days[d]:
                for e in r["e"]:
                    base[1] += 1
                    base[0] += any(0 <= x - start[int(d)] <= 14 * DAY for x in drops.get((r["team"], e[0]), []))
print("dropped in the same run (no use to anyone):", same)
for k, v in hits.items():
    print(k, "claim, named player dropped later within 1 / 3 / 7 / 14 days:", [f"{sum(h <= n for h in v)} of {len(v)}" for n in (1, 3, 7, 14)])
print("any rostered player within 14 days:", f"{base[0] / base[1]:.0%}")
