"""Lineup fit: how much each roster's position makeup costs it in starts (Today > Lineup fit card, League > Roster fit).

A night's lineup is 10 slots (PG SG SF PF C G F UT UT UT). A player listed PG/SG can fill 6 of them, an SG/SF wing 7, a C-only player 4, so
a roster heavy at one spot can have 10+ players in action and still leave a slot open. This counts that directly with the same slot matching
the weekly plan uses, instead of counting positions:
  * week   - every day of the current matchup: players in action, how many the slots can hold, the open slot's group and who sits.
             Past days come from the real lineups (scoreboard_days.json), the rest from the weekly plan's players-with-games.
  * help   - for the plan's remaining days, the best free agent in each group (guard / forward / center) and the starts and points he would add.
  * why    - when the plan's first add is not the highest-scoring free agent and the higher one would sit on nights the add starts.
  * season - starts lost to position fit on every completed day (players who played vs what the slots could hold) and the points left behind.
  * shape  - active (non-IR) players listed at PG / SG / SF / PF / C against the league average; squeeze = simulated starts lost per 10 busy
             nights (each player in action 55% of nights, 9+ in action), so schedule luck does not move it; short = the group left open most.
Reads dashboard/week_plan.json and ingest/scoreboard_days.json (positions saved by build_scoreboard.py). Writes dashboard/lineup_fit.json.
Run from ingest/ after build_scoreboard.py:  python research/build_lineup_fit.py
"""
import json
import random
import sys
from collections import Counter
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parent))
import season_calendar as SCAL

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parent.parent
DASH = ROOT.parent / "dashboard"
SLOTS = ["PG", "SG", "SF", "PF", "C", "G", "F", "UT", "UT", "UT"]
POS5 = ["PG", "SG", "SF", "PF", "C"]
GROUP = {"PG": "G", "SG": "G", "G": "G", "SF": "F", "PF": "F", "F": "F", "C": "C"}
GROUP_POS = {"G": ("PG", "SG"), "F": ("SF", "PF"), "C": ("C",)}
PLURAL = {"G": "Guards", "F": "Forwards", "C": "Centers"}
BENCH, IR = 12, 13
P_PLAY = 0.94
ET = ZoneInfo("America/New_York")


def elig(pos):
    """lineup slots for a list of real positions"""
    s = set(pos) | {"UT"}
    if s & {"PG", "SG"}:
        s.add("G")
    if s & {"SF", "PF"}:
        s.add("F")
    return s


def best(players):
    """players: [(value, slot set)] -> (indices that start, open slot names). Greedy by value with augmenting paths: the best-value lineup."""
    match = {}

    def go(i, seen):
        for si, s in enumerate(SLOTS):
            if s in players[i][1] and si not in seen:
                seen.add(si)
                if si not in match or go(match[si], seen):
                    match[si] = i
                    return True
        return False

    acc = [i for i in sorted(range(len(players)), key=lambda i: -players[i][0]) if go(i, set())]
    return acc, [SLOTS[si] for si in range(len(SLOTS)) if si not in match]


def open_group(empty):
    gs = Counter(GROUP[s] for s in empty if s in GROUP)
    return gs.most_common(1)[0][0] if gs else None


def night(players, names=None):
    """one night: players [(value, slots, name)] in action -> summary"""
    acc, empty = best([(v, s) for v, s, _ in players])
    want = min(len(players), len(SLOTS))
    lost = want - len(acc)
    top = sum(sorted((v for v, _, _ in players), reverse=True)[:len(SLOTS)])
    out = {"play": len(players), "fit": len(acc), "want": want, "lost": lost, "pts_lost": round(top - sum(players[i][0] for i in acc), 1)}
    if lost > 0:
        sat = sorted((players[i] for i in range(len(players)) if i not in set(acc)), key=lambda x: -x[0])
        out["open"] = open_group(empty)
        out["sat"] = [{"name": n, "pos": "/".join(p for p in POS5 if p in s)} for _, s, n in sat[:3]]
    return out


def squeeze(ros, seed, n=3000, p=0.55):
    """simulated starts lost per 10 nights with 9+ players in action, and the group left open most"""
    rng = random.Random(seed)
    busy = lost = 0
    opens = Counter()
    for _ in range(n):
        pl = [(1.0, s) for s in ros if rng.random() < p]
        if len(pl) < 9:
            continue
        busy += 1
        acc, empty = best(pl)
        l = min(len(pl), 10) - len(acc)
        if l > 0:
            lost += l
            for s in empty:
                if s in GROUP:
                    opens[GROUP[s]] += 1
    return round(10 * lost / max(busy, 1), 1), (opens.most_common(1)[0][0] if opens else None)


def main():
    W = json.load(open(sys.argv[1] if len(sys.argv) > 1 else DASH / "week_plan.json", encoding="utf-8"))      # a past plan can be given for testing
    SB = json.load(open(ROOT / "scoreboard_days.json", encoding="utf-8"))
    pos = {int(k): v for k, v in (SB.get("pos") or {}).items()}
    names = {int(k): v[0] for k, v in (SB.get("players") or {}).items()}
    opener = SCAL.opener(SCAL.load())
    if isinstance(opener, str):
        opener = date.fromisoformat(opener)
    today = datetime.now(ET).date()
    M = W["matchup"]
    nba = M.get("nba_games") or {}
    my = W["my_abbrev"]
    teams = W["teams"]
    plan_days = sorted({d["date"] for t in teams for d in t["days"]})
    first_plan = plan_days[0] if plan_days else today.isoformat()

    # ---- completed days from the real lineups ----
    hist = {t["id"]: {} for t in teams}
    for sp, byteam in SB.get("days", {}).items():
        dd = (opener + timedelta(days=int(sp) - 1)).isoformat()
        if dd >= first_plan or dd >= today.isoformat():
            continue
        for tid, ents in byteam.items():
            pl = [(pts, elig(pos.get(pid, [])), names.get(pid, "?")) for pid, slot, pts, played in ents if played and slot != IR]
            if pl and int(tid) in hist:
                hist[int(tid)][dd] = night(pl)

    # ---- shapes and squeeze from today's rosters ----
    shapes = {}
    for t in teams:
        act = [p for p in t["roster"] if not p.get("ir")]
        shapes[t["abbrev"]] = ([sum(1 for p in act if q in p["slots"]) for q in POS5], [elig([q for q in POS5 if q in p["slots"]]) for p in act])
    avg = [round(sum(s[0][i] for s in shapes.values()) / len(shapes), 2) for i in range(5)]

    fa = [p for p in W.get("fa_pool") or [] if p.get("status") not in ("OUT", "INJURY_RESERVE", "SUSPENSION") and not p.get("passed")]
    fa.sort(key=lambda p: -(p.get("level") or 0))

    out = {}
    for t in teams:
        ab = t["abbrev"]
        rmap = {p["id"]: p for p in t["roster"]}
        sl = lambda pid: elig([q for q in POS5 if q in (rmap.get(pid) or {}).get("slots", [])])
        # remaining days: players the plan sees in action (starters + bench players with a game)
        fut = {}
        for d in t["days"]:
            if d.get("locked"):
                continue
            pl = [(x.get("ef") or 0, sl(x["id"]), x["name"], x["id"]) for x in d["start"] + (d.get("bench_playing") or [])]
            fut[d["date"]] = pl
        week = []
        for dd in M["days"]:
            if dd in fut:
                n = night([(v, s, nm) for v, s, nm, _ in fut[dd]])
                n["past"] = False
            elif dd in hist[t["id"]]:
                n = dict(hist[t["id"]][dd], past=True)
            elif dd < first_plan:
                continue
            else:
                n = {"play": 0, "fit": 0, "want": 0, "lost": 0, "past": False}
            n["date"] = dd
            week.append(n)

        # best free agent per group over the remaining days
        def gain(cand, drop=None):
            st = pts = 0.0
            sits = []
            cs = elig([q for q in POS5 if q in cand.get("slots", [])])
            for dd, pl in fut.items():
                if cand.get("team") not in (nba.get(dd) or []):
                    continue
                base = [(v, s) for v, s, _, pid in pl if pid != drop]
                a0, _ = best(base)
                a1, _ = best(base + [(P_PLAY * (cand.get("level") or 0), cs)])
                st += len(a1) - len(a0)
                pts += sum((base + [(P_PLAY * (cand.get("level") or 0), cs)])[i][0] for i in a1) - sum(base[i][0] for i in a0)
                if len(base) not in a1:
                    sits.append(dd)
            return st, pts, sits

        help_, used = [], set()
        ranked = {}
        for g, gp in GROUP_POS.items():
            cands = [p for p in fa if set(p.get("slots", [])) & set(gp)][:15]
            if cands and fut:
                ranked[g] = sorted(((gain(c), c) for c in cands), key=lambda x: -x[0][1])
        for g in sorted(ranked, key=lambda g: -ranked[g][0][0][1]):       # a two-group free agent (SG/SF) is shown once, under the group he helps first
            pick = next((x for x in ranked[g] if x[1]["id"] not in used), None)
            if not pick:
                continue
            (st, pts, _), c = pick
            used.add(c["id"])
            help_.append({"g": g, "label": PLURAL[g][:-1], "starts": round(st, 1), "pts": round(pts), "fa": {"name": c["name"], "pos": "/".join(q for q in POS5 if q in c.get("slots", []))}})
        help_.sort(key=lambda h: -h["pts"])

        # why the plan's first add is not the top-scoring free agent
        why = None
        seq = t.get("sequence") or []
        if seq and fut:
            add = seq[0]["add"]
            drop = (seq[0].get("drop") or {}).get("id")
            ag = gain(add, drop)
            for o in fa[:8]:
                if o["id"] == add["id"] or (o.get("level") or 0) < (add.get("level") or 0) + 0.5:
                    continue
                og = gain(o, drop)
                extra = [dd for dd in og[2] if dd not in ag[2] and o.get("team") in (nba.get(dd) or [])]
                if og[1] < ag[1] and extra:
                    og_g = [g for g in GROUP_POS if set(o.get("slots", [])) & set(GROUP_POS[g])]
                    why = {"add": add["name"], "other": o["name"], "more": round(o["level"] - add["level"], 1), "sit": extra,
                           "behind": PLURAL[og_g[0]].lower() if og_g else None}
                    break

        cnt, ros = shapes[ab]
        sq, short = squeeze(ros, seed=t["id"] * 7919)
        heavy = None
        ratio = [cnt[i] / avg[i] if avg[i] else 0 for i in range(5)]
        i_hi = max(range(5), key=lambda i: ratio[i])
        g_hi = GROUP[POS5[i_hi]]
        if ratio[i_hi] >= 1.3 and g_hi != short:
            heavy = PLURAL[g_hi]
        H = hist[t["id"]]
        lost_days = [dict(v, date=k) for k, v in sorted(H.items()) if v["lost"] > 0]
        at_risk = sum(n["lost"] for n in week if not n["past"])
        wk_open = Counter(n.get("open") for n in week if n.get("open"))
        out[ab] = {"id": t["id"], "name": t["name"], "shape": cnt, "squeeze": sq, "short": PLURAL[short] if short and sq >= 0.5 else None,
                   "short_g": short if short and sq >= 0.5 else None, "heavy": heavy, "heavy_g": g_hi if heavy else None,
                   "lost": sum(v["lost"] for v in H.values()), "lost_pts": round(sum(v["pts_lost"] for v in H.values() if v["lost"] > 0)),
                   "lost_days": lost_days[-5:], "week": week, "at_risk": at_risk,
                   "week_short": PLURAL[wk_open.most_common(1)[0][0]] if wk_open else None, "help": help_, "why": why}
    res = {"generated": datetime.now(timezone.utc).isoformat(timespec="seconds"), "matchup": M["id"], "my_abbrev": my, "avg": avg, "teams": out}
    if len(sys.argv) == 1:
        (DASH / "lineup_fit.json").write_text(json.dumps(res, separators=(",", ":")), encoding="utf-8")
    for ab, v in sorted(out.items(), key=lambda x: -x[1]["squeeze"]):
        print(f"{ab:5} shape {v['shape']} squeeze {v['squeeze']:4} short {v['short']} heavy {v['heavy']} lost {v['lost']} ({v['lost_pts']} pts) at risk {v['at_risk']}"
              f" help {[(h['label'], h['starts'], h['pts'], h['fa']['name']) for h in v['help']]}")
    print("why", out[my]["why"])


if __name__ == "__main__":
    main()
