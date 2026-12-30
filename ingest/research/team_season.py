"""Each team's season for the League > Teams page (dashboard/scoreboard/teams.json), written by build_scoreboard.py on every run.
  weeks   finished matchups: the games cap, and per team the points and counted starts
  built   per team: points and starts that counted, by how he got the player: kept / draft / add / trade. Players who have left still count for the days they were his.
How he got a player: ESPN's own label for the players he has now; for one who left, the league draft, or a trade when players went both ways on the same day, else a pickup.
"""
import json
from pathlib import Path

DASH = Path(__file__).resolve().parent.parent.parent / "dashboard"


def origins(days, picks, now):
    """{(team, pid): [(first scoring period, how), ...]}, one entry per stay on the team"""
    sps = sorted(days)
    on = [{t: {r[0] for r in v} for t, v in days[sp].items()} for sp in sps]
    out = {}
    for i, sp in enumerate(sps):
        for t, ids in on[i].items():
            before = on[i - 1].get(t, set()) if i else set()
            for p in ids - before:
                how = "add"
                if not i:
                    how = picks.get((t, p), "add")
                else:
                    src = next((s for s, v in on[i - 1].items() if s != t and p in v), None)
                    if src is not None and any(q in on[i].get(src, set()) for q in before - ids):
                        how = "trade"
                out.setdefault((t, p), []).append((sp, how))
    for (t, p), label in now.items():
        if (t, p) in out:
            how = {"TRADE": "trade", "ADD": "add", "WAIVER": "add"}.get(label) or picks.get((t, p)) or out[(t, p)][-1][1]
            out[(t, p)][-1] = (out[(t, p)][-1][0], how)
    return out


def build(weeks, days, gen, season):
    if not weeks:                     # a new season without games yet: last season's file stays
        return {}

    def read(f):
        x = json.load(open(DASH / f, encoding="utf-8")) if (DASH / f).exists() else {}
        return x if x.get("season", season) == season else {}
    dd, ro, cal = read("draft_data.json"), read("league_rosters.json"), read("season_calendar.json")
    picks = {(p["team"], p["player"]): "kept" if p.get("keeper") else "draft" for p in (dd.get("draft") or {}).get("picks") or [] if p.get("player")}
    now = {(t["id"], p["espn_id"]): p.get("acq") for t in ro.get("teams", []) for p in t["roster"]}
    how = origins(days, picks, now)
    caps = {p["id"]: p for p in cal.get("periods", [])}
    wk, built = {}, {}
    for g in weeks:
        done = g.get("winner") not in (None, "UNDECIDED")
        c = caps.get(g["week"], {})
        for t in g["teams"]:
            if done:
                w = wk.setdefault(g["week"], {"week": g["week"], "cap": c.get("cap_exact") or c.get("cap") or 40, "teams": {}})
                w["teams"][str(t["id"])] = [t["total"], t["starts"], 1 if g["winner"] == t["side"].upper() else 0]
            b = built.setdefault(str(t["id"]), {k: [0.0, 0] for k in ("kept", "draft", "add", "trade")})
            for p in t["players"]:
                for sp, d in zip(g["days"], p["d"]):
                    if d and d[1] == 1:
                        k = [h for s, h in how.get((t["id"], p["id"]), [(0, "add")]) if s <= sp]
                        k = k[-1] if k else "add"
                        b[k][0] = round(b[k][0] + d[0], 1)
                        b[k][1] += 1
    (DASH / "scoreboard" / "teams.json").write_text(json.dumps({"generated": gen, "season": season, "weeks": [wk[k] for k in sorted(wk)], "built": built}, separators=(",", ":")), encoding="utf-8")
    return how
