"""What each side of every trade offer would get if it went through today (2026-12-31, Tommy), for Trades > Offers.

Runs the trade analyzer (trade_value.evaluate). An OPEN offer is scored again every morning; once it closes (any way, accepted too) it keeps the last scores recorded.
A closed offer never scored (closed within a day, or before this began) is scored once, if it did not go through and its players are all still on the team giving them.
Offers come from the daily list (data/trade_offers/latest.json) plus the offers the site's watcher saw (ended.json / open.json, copied from R2 by refresh-model.yml).
PRIVATE like the offers: data/offer_evals/latest.json -> R2 private/offer_evals.json -> /api/offer-evals. Print counts only.

  {generated, evals: {key: {d: day scored, "<team id>": {title: [before, after], made: [...], keep: [...], reg, po, drops: [names]}}}}
  key = the two sides "team:ids" sorted and joined by "|" (the page builds the same one: index.html ofKey)
Non-critical step in refresh_all.py.   python research/eval_offers.py   (from ingest/)
--new (alerts.yml, all day): only open offers the watcher sees that have no score yet; touches nothing else.
"""
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.stdout.reconfigure(encoding="utf-8")
import trade_value as T

D = Path(__file__).resolve().parent / "data"


def read(p):
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def offers():
    """[(team a, ids a gives, team b, ids b gives, how)] for every offer"""
    src = D / "trade_offers"
    out = [(o["by"], o["give"], o["to"], o["get"], o["how"]) for o in read(src / "latest.json").get("all", []) + read(src / "ended.json").get("offers", [])]
    for o in (read(src / "open.json").get("open") or {}).values():
        if len(o["teams"]) == 2 and not o.get("gone"):
            (a, x), (b, y) = o["teams"].items()
            out.append((int(a), x, int(b), y, "open"))
    return out


def key(a, give, b, get):
    return "|".join(sorted(f"{t}:{','.join(str(i) for i in sorted(ids))}" for t, ids in ((a, give), (b, get))))


def side(x):
    before, after = x["odds_before"], x["odds_after"]
    return {"title": [before["title"], after["title"]], "made": [before["made"], after["made"]], "keep": [x["keeper_strength"]["before"], x["keeper_strength"]["after"]],
            "reg": x["season_points"]["regular"], "po": x["season_points"]["playoffs"], "drops": x["drops"]}


def main():
    out = D / "offer_evals"
    evals = read(out / "latest.json").get("evals", {})          # what was recorded before: closed offers keep it
    every = offers()
    if "--new" in sys.argv:
        every = [o for o in every if o[4] == "open" and key(*o[:4]) not in evals]
        if not every:
            print("no new open offers")
            return
    W = T.World()
    inp = T.sim_inputs(W)
    today = datetime.now(ZoneInfo("America/New_York")).date().isoformat()
    live = {key(a, give, b, get) for a, give, b, get, how in every if how == "open"}
    done, scored, gone, failed = set(), 0, 0, 0
    for a, give, b, get, how in every:
        k = key(a, give, b, get)
        if k in done or a not in W.teams or b not in W.teams or not give or not get:
            continue
        if k not in live and (k in evals or how == "accepted"):
            continue                                     # closed: frozen (an accepted one never scored cannot be: the players have moved)
        done.add(k)
        names = []
        for t, ids in ((a, give), (b, get)):
            have = {p["id"]: p["name"] for p in W.roster(t)}
            names.append([have[i] for i in ids if i in have])
        if len(names[0]) != len(give) or len(names[1]) != len(get):
            gone += 1                                    # someone has moved since: it can no longer happen
            continue
        try:
            r = T.evaluate(W.abbrev_of[a], W.abbrev_of[b], names[0], names[1], world=W, inp=inp)
        except (Exception, SystemExit) as e:
            failed += 1
            print("one offer failed:", type(e).__name__)
            continue
        evals[k] = {"d": today, str(a): side(r["me"]), str(b): side(r["them"])}
        scored += 1
    out.mkdir(parents=True, exist_ok=True)
    (out / "latest.json").write_text(json.dumps({"generated": datetime.now(timezone.utc).isoformat(timespec="seconds"), "evals": evals}, ensure_ascii=False), encoding="utf-8")
    print(f"{scored} offers scored, {len(evals)} recorded, {gone} never scored and no longer possible, {failed} failed")       # counts only: workflow logs are public


if __name__ == "__main__":
    main()
