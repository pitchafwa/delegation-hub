"""In-season trade adjustment for this season's projection (2026-12-23, Tommy; trade_adjust_study.py, trade_adjust_model.json).

A player who joins a much better team scores less than season DELCO expects, on a much worse team more, and the bigger the player the more he loses.
build_hub_data.py adds this to the final season_ppg (not this season's rookies), so every rest-of-season number follows; keeper values do not use it.
  adj = (const + d_wr * (new team's win rate - old team's, up to the move) + lv * (level - 30) / 10), capped, halved every half_life games with the new team
Only with 20+ games this season before the move (no gain below that) and a level of 18+. The move shows up as soon as ESPN lists the new team, before he has
played there. An unsigned player (waived) gets nothing until he has a team. TRADE_ADJ=0 turns it off.
  python research/trade_adjust.py      prints who is adjusted now (from ingest/)
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

R = Path(__file__).resolve().parent
D = R / "data"
MIN_PRE, MIN_TEAM_GAMES = 20, 10


def win_rate(tg, team, day):
    x = tg[(tg.TEAM == team) & (tg.GAME_DATE < day)]
    return float(x.win.mean()) if len(x) >= MIN_TEAM_GAMES else None


def compute(logs, delco, espn_team, today, M):
    """{player id: {adj, from, to, games, d_wr}}. logs: this season's played games; delco: PLAYER_ID, GAME_DATE, after; espn_team: {id: team now}"""
    logs = logs.sort_values(["PLAYER_ID", "GAME_DATE"])
    tg = logs.groupby(["GAME_ID", "GAME_DATE", "TEAM"]).PTS.sum().reset_index()
    tg["win"] = (tg.PTS == tg.groupby("GAME_ID").PTS.transform("max")).astype(float)
    after = {(p, d): a for p, d, a in zip(delco.PLAYER_ID, delco.GAME_DATE, delco.after)}
    out = {}
    for pid, x in logs.groupby("PLAYER_ID"):
        now = espn_team.get(int(pid))
        if not now or pd.isna(now):
            continue
        tm, days = x.TEAM.to_numpy(), x.GAME_DATE.tolist()
        if now != tm[-1]:                                  # moved, has not played there yet
            i, day = len(tm), today
        else:
            sw = np.flatnonzero(tm[1:] != tm[:-1]) + 1
            if not len(sw):
                continue
            i = int(sw[-1])
            day = days[i]
        lvl = after.get((pid, days[i - 1])) if i else None
        if i < MIN_PRE or lvl is None or not np.isfinite(lvl) or lvl < M["min_level"]:
            continue
        a, b = win_rate(tg, tm[i - 1], day), win_rate(tg, now, day)
        if a is None or b is None:
            continue
        dw = float(np.clip(b - a, -M["d_wr_max"], M["d_wr_max"]))
        k = len(tm) - i
        v = (M["const"] + M["d_wr"] * dw + M["lv"] * (lvl - 30) / 10) * 0.5 ** (k / M["half_life"])
        out[int(pid)] = {"adj": round(float(np.clip(v, -M["cap"], M["cap"])), 2), "from": tm[i - 1], "to": now, "games": k, "d_wr": round(b - a, 3), "lvl": float(lvl)}
    return out


def load():
    """today's adjustments from the stored data; {} on any problem, so the hub never depends on it"""
    if os.environ.get("TRADE_ADJ", "1") == "0":
        return {}
    try:
        from season import current_season_str
        S = current_season_str()
        M = json.load(open(R / "trade_adjust_model.json", encoding="utf-8"))
        g = pd.read_csv(D / "game_logs_unified.csv", usecols=["PLAYER_ID", "SEASON", "GAME_ID", "GAME_DATE", "TEAM", "MIN", "PTS"], dtype={"GAME_ID": str})
        g = g[(g.SEASON == S) & (g.MIN > 0)]
        d = pd.read_csv(D / "delco_pregame_all.csv.gz", usecols=["PLAYER_ID", "SEASON", "GAME_DATE", "after"])
        d = d[d.SEASON == S]
        g, d = g.assign(GAME_DATE=g.GAME_DATE.str[:10]), d.assign(GAME_DATE=d.GAME_DATE.str[:10])
        e = pd.read_csv(D / "espn_positions.csv")
        return compute(g, d, dict(zip(e.PLAYER_ID.astype(int), e.pro_team)), "9999", M)
    except Exception as ex:
        print("trade adjustment skipped:", repr(ex)[:160])
        return {}


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    names = pd.read_csv(D / "espn_positions.csv").set_index("PLAYER_ID").espn_name.to_dict()
    for p, v in sorted(load().items(), key=lambda t: t[1]["adj"]):
        print(f"{names.get(p, p):24} {v}")
