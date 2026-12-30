"""Every league draft teaches the draft model by itself (2026-12-30). Before a draft: a daily copy of what the page knew (data/draft_pre.json, the last one stands as draft morning).
Three days after it: who was kept, who went when -> a new table in data/draft_tables.json, then build_draft_model.py refits the odds and the owners' habits.
Three days, because a draft has been thrown away and restarted before. Private files (R2). From ingest/:  python research/archive_draft.py"""
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

R = Path(__file__).resolve().parent
sys.path.insert(0, str(R))
import build_draft_model as B
import draft_pick_model as M
from draft_replay_data import key

sys.stdout.reconfigure(encoding="utf-8")
HUB = R.parent.parent / "dashboard"
PRE = B.TABLES.with_name("draft_pre.json")


def rows(dd, hub):
    H = {key(p["player"]): p for p in hub["players"]}
    out = {}
    for i, e in dd["players"].items():
        q = H.get(key(e["name"])) or {}
        out[i] = dict(k=key(e["name"]), espn=e.get("avg"), gp=e.get("gp"), adp=q.get("adp"), rook=q.get("kind") == "prospect" and q.get("pick") is not None, nba=q.get("pick"), age=q.get("age"), slots=e.get("slots") or [])
    return out


def add(tables, season, pre, picks):
    """the finished draft as one more table; picks = ESPN's board"""
    real = sorted((p for p in picks if p["player"]), key=lambda p: p["n"])
    kept, went = {str(p["player"]) for p in real if p["keeper"]}, [p for p in real if not p["keeper"]]
    n = {str(p["player"]): i for i, p in enumerate(went, 1)}
    d = pd.DataFrame([dict(v, pick=n.get(i)) for i, v in pre.items() if i not in kept])
    if d.pick.notna().sum() < .9 * len(went) or d.espn.notna().sum() < 150:
        raise SystemExit(f"season {season}: only {d.pick.notna().sum()} of {len(went)} picks known before the draft; not added")
    d["cost"], d["pick"] = None, pd.to_numeric(d.pick)
    d = M.finish(d)
    num = lambda v: None if isinstance(v, float) and v != v else (v.item() if hasattr(v, "item") else v)
    tables["drafts"][str(season)] = {"seat": [int(p["team"]) for p in went], "players": [[num(v) for v in r] for r in d[B.COLS].astype(object).values.tolist()]}
    return d


def main():
    dd = json.load(open(HUB / "draft_data.json", encoding="utf-8"))
    y, dr = dd["season"], dd["draft"]
    tables = json.loads(B.TABLES.read_text(encoding="utf-8"))
    if str(y) in tables["drafts"]:
        return print(f"the draft of season {y} is in already")
    if not dr["drafted"]:
        hub = json.load(open(HUB / "hub_data.json", encoding="utf-8"))
        if hub.get("season", y) == y and not dr["in_progress"]:
            PRE.write_text(json.dumps({"season": y, "at": dd["generated"], "p": rows(dd, hub)}), encoding="utf-8")
            print(f"saved the board before the draft of season {y}")
        return None
    if datetime.now(timezone.utc).timestamp() * 1000 - (dr["date_ms"] or 0) < 3 * 864e5:
        return print("the draft is under three days old: waiting, it may be restarted")
    pre = json.loads(PRE.read_text(encoding="utf-8")) if PRE.exists() else {}
    if pre.get("season") != y:
        raise SystemExit(f"no copy of the board before the draft of season {y}")
    add(tables, y, pre["p"], dr["picks"])
    B.TABLES.write_text(json.dumps(tables), encoding="utf-8")
    subprocess.run([sys.executable, str(R / "build_draft_model.py")], check=True, cwd=R.parent)
    print(f"learned from the draft of season {y}")


if __name__ == "__main__":
    main()
