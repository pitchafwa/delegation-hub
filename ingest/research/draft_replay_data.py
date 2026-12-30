"""Inputs for draft_replay_study.py -> data/draft_replay.pkl: for the drafts of seasons 2022-2026, what was knowable on draft day (ESPN's preseason projection, DELCO as it stood at the end
of the season before, games missed before, the NBA schedule, who was kept, the real pick order) and what then happened (every game).  From ingest/:  python research/draft_replay_data.py"""
import json
import pickle
import re
import sys
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

R = Path(__file__).resolve().parent
sys.path[:0] = [str(R), str(R.parent)]
import config
from espn_api.basketball import League
from form_common import fp

D = R / "data"
SLOT = {0: "PG", 1: "SG", 2: "SF", 3: "PF", 4: "C", 5: "G", 6: "F"}


def key(n):
    n = unicodedata.normalize("NFKD", str(n)).encode("ascii", "ignore").decode().lower()
    return re.sub(r"\s+", " ", re.sub(r"[^a-z ]", "", re.sub(r"\b(jr|sr|ii|iii|iv)\b\.?", "", n))).strip()


def main():
    g = pd.read_csv(D / "game_logs_unified.csv")
    g = g[g.SEASON >= "2019-20"].copy()
    g["fp"] = fp(g.rename(columns={c: c.lower() for c in ("PTS", "REB", "AST", "STL", "BLK", "TOV", "FG3M", "FTM", "FTA")}))
    g["k"] = g.PLAYER_NAME.map(key)
    k = pd.read_csv(D / "delco_pregame_all.csv.gz", usecols=["PLAYER_NAME", "GAME_DATE", "SEASON", "after"])
    k["k"] = k.PLAYER_NAME.map(key)
    h = pd.read_csv(D / "draft_history_2021_2026.csv")
    out = {}
    for y in range(2022, 2027):
        s = f"{y-1}-{str(y)[2:]}"
        lg = League(league_id=config.LEAGUE_ID, year=y, espn_s2=config.ESPN_S2, swid=config.SWID, fetch_league=False)
        f = {"players": {"limit": 600, "sortPercOwned": {"sortPriority": 1, "sortAsc": False}}}
        ps = lg.espn_request.league_get(params={"view": "kona_player_info"}, headers={"x-fantasy-filter": json.dumps(f)})["players"]
        E = {}
        for p in ps:
            p = p["player"]
            st = next((x for x in p.get("stats", []) if x.get("id") == f"10{y}"), None)
            E[key(p["fullName"])] = dict(adp=(p.get("ownership") or {}).get("averageDraftPosition"), espn=(st or {}).get("appliedAverage"), gp=((st or {}).get("stats") or {}).get("42"), slots=[SLOT[i] for i in p.get("eligibleSlots", []) if i in SLOT])
        gs = g[g.SEASON == s].sort_values("GAME_DATE")
        end = pd.Timestamp(gs.GAME_DATE.max())
        fin = end - pd.Timedelta(days=14)
        fin = fin + pd.Timedelta(days=(6 - fin.dayofweek) % 7 if (6 - fin.dayofweek) % 7 <= 3 else (6 - fin.dayofweek) % 7 - 7)      # the title week ends on the Sunday two weeks before the NBA season does
        wk = lambda d: 22 - int((fin - pd.Timestamp(d)).days // 7)                                                                   # 20, 21, 22 = the fantasy playoffs; 1-19 regular; above = after the season
        gs["w"] = gs.GAME_DATE.map({d: wk(d) for d in gs.GAME_DATE.unique()})
        tg = {t: x.drop_duplicates("GAME_DATE").groupby("w").size().to_dict() for t, x in gs.groupby("TEAM")}
        prev = g[g.SEASON < s]
        lastd = k[k.SEASON < s].sort_values("GAME_DATE").groupby("k").agg(after=("after", "last"), ls=("SEASON", "last"))
        pg = prev[prev.SEASON == f"{y-2}-{str(y-1)[2:]}"].groupby("k").size()
        pp = prev[prev.SEASON == f"{y-3}-{str(y-2)[2:]}"].groupby("k").size()
        hy = h[h.year == y].sort_values("n")
        P = {}
        for nm in set(E) | set(hy.key):
            q = gs[gs.k == nm]
            e = E.get(nm, {})
            P[nm] = dict(adp=e.get("adp"), espn=e.get("espn"), egp=e.get("gp"), slots=e.get("slots") or [], delco=lastd.after.get(nm, np.nan), dseason=lastd.ls.get(nm), g1=int(pg.get(nm, 0)), g2=int(pp.get(nm, 0)),
                         team=q.TEAM.iloc[0] if len(q) else None, games=[(d, int(w), float(v)) for d, w, v in zip(q.GAME_DATE, q.w, q.fp)])
        age = dict(zip(hy.key, hy.age))
        for nm, a in age.items():
            P[nm]["age"] = a
        out[y] = dict(players=P, team_games=tg, final=str(fin.date()), adp=dict(zip(hy.key, hy.adp)),
                      picks=[(int(t), nm, bool(kp), bool(rk)) for t, nm, kp, rk in zip(hy.team, hy.key, hy.keeper, hy.rookie)])
        dr = [P[nm] for _, nm, _, _ in out[y]["picks"]]
        print(y, "final week ends", fin.date(), "| players", len(P), "| drafted with ESPN proj", np.mean([d["espn"] is not None for d in dr]).round(2), "DELCO", np.mean([d["delco"] == d["delco"] for d in dr]).round(2),
              "played", np.mean([len(d["games"]) > 0 for d in dr]).round(2), "| playoff games per team", sorted(sum(v.get(w, 0) for w in (20, 21, 22)) for v in tg.values()))
    pickle.dump(out, open(D / "draft_replay.pkl", "wb"))


if __name__ == "__main__":
    main()
