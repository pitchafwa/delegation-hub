"""What does this league pay for? (2026-12-24, Tommy: get the PRICE right.) Every trade offer in the saved ESPN transactions (2023-24 on), not only the 9 completed trades
trade_acceptance_fit.py used. For each offer: what the asked owner would receive over what he would send, under each candidate price (known that day, 0.5/0.3/0.2 after the
best player as in LEAGUE_PV). A good price separates accepted from declined, and shows proposers asking for at least what they give.
FOUND: 116 different offers, but ESPN hides what was in declined offers between OTHER owners, so only 24 have a known answer (6 yes, 18 no): every price's 90% range
includes a coin flip, none can be called best. "no answer" = withdrawn, expired or hidden. Offers made by other owners ask for more than they give by season average (66%) and
last 10 games (69%), but not by draft cost (45%): owners chase recent production, which argues against draft cost being half the price.
Run from ingest/:  .venv/Scripts/python research/price_evidence_study.py"""
import json
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
D = Path(__file__).resolve().parent / "data"


def key(n):
    n = unicodedata.normalize("NFKD", str(n)).encode("ascii", "ignore").decode()
    n = re.sub(r"\b(jr|sr|ii|iii|iv)\b\.?", "", n, flags=re.I)
    return re.sub(r"\s+", " ", re.sub(r"[^a-z ]", "", n.lower())).strip()


b = pd.read_csv(D / "player_season_base.csv")
b["fp"] = (b.PTS + 1.5 * b.REB + 2 * b.AST + 3 * b.STL + 3 * b.BLK + b.FG3M + 2 * b.FTM - b.FTA - b.TOV + 3 * b.TD3) / b.GP.replace(0, np.nan)
b["y"] = b.SEASON.str[:4].astype(int) + 1
b["k"] = b.PLAYER_NAME.map(key)
prior = {(r.k, r.y): r.fp for r in b.itertuples() if r.GP >= 15}
age = {(r.k, r.y): r.AGE for r in b.itertuples()}
adp = {(key(r.name_), int(r.season_id)): r.adp for r in pd.read_csv(D / "espn_adp.csv").rename(columns={"name": "name_"}).itertuples() if r.adp == r.adp}
OFF = []
for y in (2024, 2025, 2026, 2027):
    T = json.load(open(D / f"league_transactions_{y}.json"))
    days = json.load(open(D / f"league_days_{y}.json"))
    name, pts, starts = {}, defaultdict(list), defaultdict(list)
    for d, recs in days.items():
        for r in recs:
            for e in r["e"]:
                name[e[0]] = e[1]
                if e[3] and e[4] is not None:
                    pts[e[0]].append((int(d), e[4]))
    pick = {}
    for t in T:
        if t["type"] == "DRAFT":
            for i in t["items"]:
                if i.get("playerId", 0) > 0:
                    pick[i["playerId"]] = 1 if i.get("isKeeper") else (i.get("overallPickNumber") or 0)
    by = {t["id"]: t for t in T}
    fate = {}
    for t in T:
        r = t.get("relatedTransactionId")
        if r and t["type"] in ("TRADE_ACCEPT", "TRADE_DECLINE", "TRADE_UPHOLD"):
            fate[r] = "no" if t["type"] == "TRADE_DECLINE" else "yes"
    seen = {}
    for t in T:
        if t["type"] != "TRADE_PROPOSAL":
            continue
        it = [i for i in t["items"] if i["type"] == "TRADE" and i.get("playerId", 0) > 0]
        if not it or len({i["fromTeamId"] for i in it} | {i["toTeamId"] for i in it}) != 2:
            continue
        u = frozenset((i["playerId"], i["fromTeamId"]) for i in it)
        f = fate.get(t["id"]) or seen.get(u, {}).get("fate")
        seen[u] = {"y": y, "day": t["scoringPeriodId"], "by": t["teamId"], "to": next(x for i in it for x in (i["fromTeamId"], i["toTeamId"]) if x != t["teamId"]), "fate": f, "status": t["status"],
                   "recv": [i["playerId"] for i in it if i["fromTeamId"] == t["teamId"]], "sent": [i["playerId"] for i in it if i["fromTeamId"] != t["teamId"]]}
    for o in seen.values():
        def val(p):
            k = key(name.get(p, ""))
            s = [v for d, v in pts[p] if d < o["day"]]
            pr = prior.get((k, y - 1))
            now = np.mean(s) if len(s) >= 5 else pr
            a = age.get((k, y), age.get((k, y - 1), 0) + 1 if (k, y - 1) in age else None)
            n = pick.get(p)
            return {"avg": max(0, (now or 0) - 25), "last10": max(0, (np.mean(s[-10:]) if len(s) >= 5 else pr or 0) - 25), "lastyear": max(0, (pr or 0) - 25), "draft": max(0, 150 - n) / 150 * 35 if n else 0,
                    "adp": max(0, 150 - adp[(k, y)]) / 150 * 35 if (k, y) in adp else 0, "young": a is not None and a <= 25}
        o["R"], o["S"] = [val(p) for p in o["recv"]], [val(p) for p in o["sent"]]
        OFF.append(o)
X = pd.DataFrame(OFF)
print("offers", len(X), "| fate", Counter(X.fate.fillna("no answer")), "| not involving Tommy", int(((X.by != 12) & (X.to != 12)).sum()), "| of those accepted", int(((X.by != 12) & (X.to != 12) & (X.fate == "yes")).sum()))
SW = [1, .5, .3, .2]
side = lambda v: sum(x * SW[min(i, 3)] for i, x in enumerate(sorted(v, reverse=True)))


def ratio(w, youth=0.0):
    f = lambda p: sum(w[c] * p[c] for c in w) * (1 + youth * p["young"])
    return np.array([np.log((side([f(p) for p in o.R]) + 2) / (side([f(p) for p in o.S]) + 2)) for o in X.itertuples()])


def auc(r, m):
    a, c = r[m & (X.fate == "yes").to_numpy()], r[m & (X.fate == "no").to_numpy()]
    return np.mean([(x > z) + .5 * (x == z) for x in a for z in c]) if len(a) and len(c) else np.nan


ALL = np.ones(len(X), bool)
rng = np.random.default_rng(1)
W = {"season average": {"avg": 1}, "last 10": {"last10": 1}, "last year": {"lastyear": 1}, "draft cost": {"draft": 1}, "ESPN draft position": {"adp": 1}, "avg + draft (like the site)": {"avg": .5, "draft": .5},
     "avg + last year": {"avg": .5, "lastyear": .5}, "avg + draft + last year": {"avg": .4, "draft": .3, "lastyear": .3}}
for l, w in W.items():
    for yb in (0, .25):
        r = ratio(w, yb)
        yes, no = r[X.fate == "yes"], r[X.fate == "no"]
        b_ = [np.mean(rng.choice(yes, len(yes))[:, None] > rng.choice(no, len(no))) for _ in range(800)]
        oth = (X.by != 12).to_numpy()
        print(f"{l:30} youth {yb:.2f} | separates yes from no {auc(r, ALL):.2f} [{np.percentile(b_, 5):.2f}, {np.percentile(b_, 95):.2f}] | accepted: typical size of mismatch {np.median(np.abs(yes)):.2f} | offers by others: proposer asks for more {np.mean(r[oth] < 0):.0%}")
