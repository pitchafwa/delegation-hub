"""The watch list's nightly numbers (2026-12-24, Tommy): for EVERY player with games this season, his recent-change score against his season DELCO (watch_signs.py,
thresholds from watch_signs_study.py) and this season's games, so the page can tell what happened since he was tagged. Written for everyone on purpose: who Tommy tags is
private (R2 private/watch.json) and is matched only in his browser. Writes dashboard/watch_signs.json. Runs in the daily model refresh, after DELCO.
Run from ingest/:  .venv/Scripts/python research/build_watch_signs.py"""
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import form_common as F                                     # noqa: E402
import watch_signs as WS                                    # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parent
OUT = HERE.parent.parent / "dashboard" / "watch_signs.json"
MODEL = json.load(open(HERE / "watch_signs_model.json", encoding="utf-8"))


def build():
    g = F.load_all(cache=False)
    season = g.loc[g["date"].idxmax(), "season"]
    active = g.loc[g["season"] == season, "pid"].unique()
    g = g[g["pid"].isin(active) & (g["date"] >= g["date"].max() - pd.Timedelta(days=900))].copy()
    k = pd.read_csv(F.D.parent / "delco_pregame_all.csv.gz", usecols=["PLAYER_ID", "GAME_DATE", "after", "afterMIN"])
    k["GAME_DATE"] = pd.to_datetime(k["GAME_DATE"])
    g = g.merge(k.drop_duplicates(["PLAYER_ID", "GAME_DATE"]).rename(columns={"PLAYER_ID": "pid", "GAME_DATE": "date", "after": "delco", "afterMIN": "delco_min"}), on=["pid", "date"], how="left")
    b = pd.concat([pd.read_csv(f, usecols=["gameId", "personId", "position", "minutes"]) for f in sorted(F.D.glob("box_v3_*.csv"))[-3:]], ignore_index=True)
    b = b[b["minutes"].notna()].drop_duplicates(["gameId", "personId"])
    b["started"] = b["position"].notna().astype(float)
    g["gid"] = g["gid"].astype("int64")
    b["gameId"] = b["gameId"].astype("int64")
    g = g.merge(b[["gameId", "personId", "started"]].rename(columns={"gameId": "gid", "personId": "pid"}), on=["gid", "pid"], how="left")
    g = g.sort_values(["pid", "date", "gid"]).reset_index(drop=True)
    g = WS.features(g)
    g["score"] = WS.score(g, MODEL)
    sh = g["fga"] + 0.44 * g["fta"]
    by = lambda s, n, m: s.groupby(g["pid"], sort=False).transform(lambda x: x.rolling(n, min_periods=m).sum())
    g["sh5"] = by(sh, 5, 5) / by(g["min"], 5, 5) * 36
    g["sh60"] = (by(sh, 60, 10) / by(g["min"], 60, 10) * 36).groupby(g["pid"], sort=False).shift(5)
    return g, season


if __name__ == "__main__":
    g, season = build()
    day0 = pd.Timestamp(g.loc[g["season"] == season, "date"].min())
    r1 = lambda v, n=1: None if pd.isna(v) else round(float(v), n)
    out = {}
    for pid, d in g[g["season"] == season].groupby("pid", sort=False):
        z = d.iloc[-1]
        if pd.isna(z["delco"]):
            continue
        out[int(pid)] = {"n": z["name"], "t": z["team"], "dl": r1(z["site"]), "dm": r1(z["delco_min"]), "m3": r1(d["min"].iloc[-3:].mean()),
                         "s5": r1(z["sh5"]), "s0": r1(z["sh60"]), "st": None if d["started"].iloc[-10:].isna().any() else "".join(str(int(x)) for x in d["started"].iloc[-10:]),
                         "d": [(x - day0).days for x in d["date"]], "f": [r1(x) for x in d["fp"]], "sc": [r1(x) for x in d["score"].iloc[-10:]]}
    OUT.write_text(json.dumps({"generated": datetime.now(timezone.utc).isoformat(timespec="seconds"), "season": season, "day0": str(day0)[:10], "through": str(g["date"].max())[:10],
                               "up": MODEL["up"], "down": MODEL["down"], "players": out}, separators=(",", ":"), ensure_ascii=False), encoding="utf-8")
    last = {p: v["sc"][-1] for p, v in out.items() if v["sc"][-1] is not None}
    n = lambda f: sum(1 for x in last.values() if f(x))
    print(f"wrote watch_signs.json: {len(out)} players, {OUT.stat().st_size / 1024:.0f} KB; up {n(lambda x: x >= MODEL['up'][1])} strong, {n(lambda x: x >= MODEL['up'][0])} early+; "
          f"down {n(lambda x: x <= MODEL['down'][1])} strong, {n(lambda x: x <= MODEL['down'][0])} early+")
