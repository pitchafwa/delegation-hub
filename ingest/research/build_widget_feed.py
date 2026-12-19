"""iPhone widget feed (2026-12-19, Tommy): one small JSON with what the Home Screen widget shows.

Matchup win chance and score (live tracker), title odds and their change since the day before, today's to-dos (the same plan steps the
Today tab and the phone alerts use, in short words, plus "Set lineup" when today's ESPN lineup differs from the plan) and my top scorer tonight. Written by the alerts workflow every few minutes, right after
the live tracker, and copied to R2 (widget/feed.json); the public Worker in widget-feed/ serves only that one file. Nothing private goes in:
team abbreviations, NBA player names and the hub's own numbers.

Run from ingest/:  python research/build_widget_feed.py [--out path]
"""
import json
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[2]
DASH = ROOT / "dashboard"
LIVE = Path(sys.argv[sys.argv.index("--live") + 1]) if "--live" in sys.argv else ROOT / "ingest" / "live_out" / "live_matchup.json"
OUT = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else ROOT / "ingest" / "widget_out" / "feed.json"
ET = ZoneInfo("America/New_York")
NOW = datetime.now(timezone.utc)
TODAY = NOW.astimezone(ET).date()


def load(p):
    try:
        return json.loads(Path(p).read_text(encoding="utf-8"))
    except Exception:
        return None


def last(name):
    return name.split()[-1] if name else "?"


def dshort(iso):
    d = date.fromisoformat(iso)
    return "Today" if d <= TODAY else ("Tomorrow" if d == TODAY + timedelta(days=1) else d.strftime("%a"))


def lineup_moves(W):
    """today's lineup moves: the 5-minute check's copy (live_out/lineup_today.json) when it is for today and this plan's matchup, else the plan build's preview"""
    lt = load(LIVE.parent / "lineup_today.json")
    if lt and lt.get("date") == TODAY.isoformat() and lt.get("matchup") == W["matchup"]["id"]:
        return lt.get("moves") or []
    pv = load(DASH / "lineup_preview.json")
    if pv and pv.get("matchup") == W["matchup"]["id"]:
        d = next((x for x in pv.get("days") or [] if x.get("date") == TODAY.isoformat()), None)
        return (d or {}).get("moves") or []
    return []


def lineup_text(moves):
    moves = [m for m in moves if not m.get("problem")]
    if not moves:
        return None
    bench = [last(m["name"]) for m in moves if m["to"] == "BE"]
    start = [last(m["name"]) for m in moves if m["from"] in ("BE", "IR") and m["to"] != "BE"]
    parts = ([f"bench {', '.join(bench)}"] if bench else []) + ([f"start {', '.join(start)}"] if start else [])
    t = "Set lineup: " + "; ".join(parts)
    return t if parts and len(t) <= 40 else f"Set lineup: {len(moves)} move{'s' if len(moves) > 1 else ''}"


def todos(W, T):
    """today's steps first, then the next later one; each {when, text}, short enough for a widget row"""
    M, today = W["matchup"], TODAY.isoformat()
    items = []
    for m in T.get("ir_moves") or []:
        a, on = m.get("action"), m.get("on") or today
        dr = (m.get("drop") or {}).get("name")
        if a == "stay_ir":
            continue
        if a == "return":
            if m.get("drop"):
                items.append((on, f"Drop {last(m['name'])}" if m["drop"]["id"] == m["id"] else f"Activate {last(m['name'])}, drop {last(dr)}"))
            elif m.get("src") == "nba" and m.get("from_ir"):
                items.append((on, f"Move {last(m['name'])} to bench"))
            continue
        text = {"release_ir": f"Drop {last(m['name'])} from IR", "activate_swap": f"Activate {last(m['name'])}, drop {last(dr)}",
                "to_ir": f"Move {last(m['name'])} to IR", "activate": f"Activate {last(m['name'])}"}.get(a, f"IR: {last(m['name'])}")
        items.append((max(on, today), text))
    s = T.get("stash_suggest")
    if s:
        items.append((today, f"Add {last(s['name'])}" + (f", drop {last(s['drop']['name'])}" if s.get("drop") else "") + ", to IR"))
    for a in T.get("sequence") or []:
        d, claim = a.get("on") or today, False
        wv = a["add"].get("waiver") or {}
        if wv.get("date") and a.get("on") and a["on"] <= wv["date"]:          # claim the night before he clears (the page's rule)
            d, claim = max((date.fromisoformat(wv["date"]) - timedelta(days=1)).isoformat(), today), True
        dr = (a.get("drop") or {}).get("name")
        items.append((d, f"{'Claim' if claim else 'Add'} {last(a['add']['name'])}" + (f", drop {last(dr)}" if dr else "")))
    day = next((x for x in T.get("days") or [] if x.get("date") == today), None)
    if day and day.get("locked"):
        items.append((today, "Cap reached: nothing counts"))
    lt = lineup_text(lineup_moves(W))          # after the roster moves: the lineup panel's button fixes it in one tap
    if lt:
        items.append((today, lt))
    items.sort(key=lambda x: x[0])
    now = [{"when": "Today", "text": t} for d, t in items if d <= today]
    later = [{"when": dshort(d), "text": t} for d, t in items if d > today and d <= M["end"]]
    adds_left = M["adds_limit"] - (T.get("adds_used") or 0)
    return now, later, adds_left


def main():
    W, P, H, L = load(DASH / "week_plan.json"), load(DASH / "playoff_odds.json"), load(DASH / "odds_history.json"), load(LIVE)
    if not W:
        raise SystemExit("no week_plan.json")
    T = next(t for t in W["teams"] if t["abbrev"] == W["my_abbrev"])
    O = next((t for t in W["teams"] if t["id"] == T.get("opp")), None)
    M = W["matchup"]
    live = L if L and L.get("matchup") == M["id"] else None
    if live:
        me, op = live["me"], live["opp"]
        wp = live["win_prob"]
        hist = [h for h in live.get("history") or [] if h.get("wp") is not None]
        morning = next((h["wp"] for h in hist if datetime.fromisoformat(h["t"]).astimezone(ET).date() == TODAY), None)
        # the line through the week: one point an hour at most, last point kept
        pts, seen = [], set()
        for h in hist:
            k = h["t"][:13]
            if k not in seen:
                seen.add(k)
                pts.append(round(h["wp"], 3))
        if hist and pts[-1] != round(hist[-1]["wp"], 3):
            pts.append(round(hist[-1]["wp"], 3))
        matchup = {"me": me["abbrev"], "opp": op["abbrev"], "pts": round(me["pts"]), "opp_pts": round(op["pts"]),
                   "proj": round(me["exp_final"]), "opp_proj": round(op["exp_final"]), "starts": me.get("starts"), "cap": live.get("cap"),
                   "days_left": live.get("days_left"), "updated": live["generated"]}
        lineup = me.get("lineup") or []
    else:
        wp, morning, pts, lineup = T.get("win_prob"), None, [], []
        matchup = {"me": T["abbrev"], "opp": O["abbrev"] if O else "?", "pts": round(T.get("pts_so_far") or 0), "opp_pts": None,
                   "proj": round(T.get("proj_final") or T.get("expected_total") or 0), "opp_proj": round(T.get("opp_expected") or (O or {}).get("expected_total") or 0),
                   "starts": T.get("starts_so_far"), "cap": M.get("cap"), "days_left": None, "updated": W["generated"]}
    matchup.update({"week": M["id"], "win": round(wp, 3) if wp is not None else None,
                    "win_morning": round(morning, 3) if morning is not None else None, "line": pts[-60:]})

    title = None
    if P:
        t = next((x for x in P["teams"] if x["abbrev"] == P.get("my_abbrev", W["my_abbrev"])), None)
        if t:
            gen = datetime.fromisoformat(P["generated"].replace("Z", "+00:00")).astimezone(ET).date().isoformat()
            prev = [v[W["my_abbrev"]][1] for d, v in sorted(((H or {}).get("days") or {}).items()) if d < gen and W["my_abbrev"] in v]
            title = {"title": round(t["title"], 3), "prev": round(prev[-1], 3) if prev else None, "playoffs": round(t["made"], 3),
                     "record": f"{t['wins']}-{t['l']}" + (f"-{t['t']}" if t.get("t") else "")}

    # my top scorer tonight: the best so far once games start, else the best projection; none on a day with no games
    top = None
    played = [p for p in lineup if p.get("pts") is not None]
    if played:
        p = max(played, key=lambda x: x["pts"])
        top = {"name": p["name"], "pts": round(p["pts"], 1), "live": p.get("st") == "in", "final": p.get("st") == "post"}
    elif lineup:
        p = max(lineup, key=lambda x: x.get("proj") or 0)
        top = {"name": p["name"], "proj": round(p.get("proj") or 0), "tip": p.get("tip")}

    now, later, adds_left = todos(W, T)
    feed = {"generated": NOW.isoformat(timespec="seconds"), "matchup": matchup, "title": title, "top": top,
            "todo": now[:6], "later": later[:3], "adds_left": adds_left, "adds_limit": M["adds_limit"]}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(feed, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(f"widget feed: win {matchup['win']}, title {title and title['title']}, {len(now)} to do today, top {top and top['name']}")


if __name__ == "__main__":
    main()
