"""The finished season's totals and rates, from the game logs we already keep -> new rows in data/player_season_base.csv and player_season_advanced.csv (2026-12-30).
They used to be pulled from stats.nba.com by hand once a year (pull_historical.py), which blocks GitHub. Everything the career models know about a finished season starts here.
Runs with every daily refresh and does nothing until the season label moves on (July 1, season.py) and the season is missing. Then rebuilds the breakout panel too.
Checked on 2024-25 and 2025-26 against the official numbers: python research/roll_season.py --check
From ingest/:  python research/roll_season.py [--check]"""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from season import last_done_year

sys.stdout.reconfigure(encoding="utf-8")
R = Path(__file__).resolve().parent
D = R / "data"
CNT = ["FGM", "FGA", "FG3M", "FG3A", "FTM", "FTA", "OREB", "DREB", "REB", "AST", "TOV", "STL", "BLK", "PF", "PTS"]
MIN_GAMES = 1150          # a full NBA season is 1,230 games; fewer in the log = pulled while incomplete


def rows(season):
    g = pd.read_csv(D / "game_logs" / f"nba_api_{season}.csv").sort_values("GAME_DATE")
    pie = g["PTS"] + g["FGM"] + g["FTM"] - g["FGA"] - g["FTA"] + g["DREB"] + .5 * g["OREB"] + g["AST"] + g["STL"] + .5 * g["BLK"] - g["PF"] - g["TOV"]
    g = g.assign(pie=pie, use=g["FGA"] + .44 * g["FTA"] + g["TOV"])
    t = g.groupby(["GAME_ID", "TEAM_ID"])[["MIN", "use"]].transform("sum")
    g["share"] = g["MIN"] / (t["MIN"] / 5)
    g["use_d"], g["pie_d"] = t["use"] * g["share"], g.groupby("GAME_ID")["pie"].transform("sum") * g["share"]
    cats = sum((g[c] >= 10).astype(int) for c in ("PTS", "REB", "AST", "STL", "BLK"))
    g["TD3"], g["DD2"] = (cats >= 3).astype(int), (cats >= 2).astype(int)
    s = g.groupby("PLAYER_ID").agg(PLAYER_NAME=("PLAYER_NAME", "last"), TEAM_ID=("TEAM_ID", "last"), TEAM_ABBREVIATION=("TEAM_ABBREVIATION", "last"), GP=("GAME_ID", "size"), MIN=("MIN", "sum"),
                                   TEAM_COUNT=("TEAM_ID", "nunique"), use=("use", "sum"), use_d=("use_d", "sum"), pie=("pie", "sum"), pie_d=("pie_d", "sum"),
                                   **{c: (c, "sum") for c in CNT + ["TD3", "DD2"]}).reset_index()
    yr = int(season[:4])
    bd = pd.read_csv(D / "birthdates_all.csv").drop_duplicates("PERSON_ID").set_index("PERSON_ID")["BIRTHDATE"]
    s["AGE"] = np.floor((pd.Timestamp(yr + 1, 6, 30) - pd.to_datetime(s["PLAYER_ID"].map(bd), errors="coerce")).dt.days / 365.25)      # the NBA's own rule: age at the end of June
    k = pd.read_csv(D / "kalman_input.csv", usecols=["PLAYER_ID", "SEASON", "AGE_AT_GAME"])
    k = k[k["SEASON"] == season].groupby("PLAYER_ID")["AGE_AT_GAME"].max()                                                              # no birthdate on file: the age the engine uses
    s["AGE"] = s["AGE"].fillna(np.floor(s["PLAYER_ID"].map(k) + .2))
    s["SEASON"] = season
    a = s[["PLAYER_ID", "PLAYER_NAME", "TEAM_ID", "TEAM_ABBREVIATION", "AGE", "GP", "TEAM_COUNT", "SEASON"]].copy()
    a["MIN"], a["USG_PCT"], a["PIE"], a["TS_PCT"] = s["MIN"] / s["GP"], s["use"] / s["use_d"], s["pie"] / s["pie_d"], s["PTS"] / (2 * (s["FGA"] + .44 * s["FTA"]))
    return s.drop(columns=["use", "use_d", "pie", "pie_d"]), a, g["GAME_ID"].nunique()


def check():
    base, adv = pd.read_csv(D / "player_season_base.csv"), pd.read_csv(D / "player_season_advanced.csv")
    for season in ("2024-25", "2025-26"):
        s, a, n = rows(season)
        for nm, mine, off, cols in (("totals", s, base, ["GP", "MIN", "PTS", "REB", "AST", "TD3", "AGE"]), ("rates", a, adv, ["USG_PCT", "PIE", "TS_PCT"])):
            j = mine.merge(off[off["SEASON"] == season], on="PLAYER_ID", suffixes=("", "_o"))
            j = j[j["GP"] >= 20]
            print(season, nm, f"{n} games, {len(j)} players:", ", ".join(f"{c} r={j[c].corr(j[c + '_o']):.4f} off by {(j[c] - j[c + '_o']).abs().mean():.4f} ({(j[c] - j[c + '_o']).mean():+.4f})" for c in cols))


def main():
    season = f"{last_done_year()}-{str(last_done_year() + 1)[2:]}"
    bp, ap = D / "player_season_base.csv", D / "player_season_advanced.csv"
    base = pd.read_csv(bp)
    if season not in set(base["SEASON"]):
        s, a, n = rows(season)
        if n < MIN_GAMES:
            sys.exit(f"{season}: only {n} games in the log, a full season has about 1,230. Nothing added.")
        adv = pd.read_csv(ap)
        out_b, out_a = pd.concat([base, s], ignore_index=True), pd.concat([adv[adv["SEASON"] != season], a], ignore_index=True)
        for df, p in ((out_a, ap), (out_b, bp)):              # base last: it is what says the season is in
            df.to_csv(p.with_suffix(".tmp"), index=False)
            p.with_suffix(".tmp").replace(p)
        print(f"added {season}: {len(s)} players, {n} games")
    pp = D / "breakout_panel_ctx2.csv"
    if not pp.exists() or pd.read_csv(pp, usecols=["yr"])["yr"].max() < last_done_year():
        for f in ("build_breakout_panel.py", "build_breakout_context.py"):
            subprocess.run([sys.executable, str(R / f)], check=True, cwd=R.parent)
    else:
        print(f"{season} is already in")


if __name__ == "__main__":
    check() if "--check" in sys.argv else main()
