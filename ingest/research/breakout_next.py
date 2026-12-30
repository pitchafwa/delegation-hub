"""NEXT season's breakout and bust chance, from this season so far -> dashboard/breakout_next.json (Draft tab and Dynasty > Breakouts, 2026-12-30).

breakout_model.py grades a whole finished season and is frozen in the preseason ledger. This one can be run any day in season: every past season is cut off after the same
number of team games as this one has had, the models learn on those cut-off seasons, and what they predict is the FULL season after. Same definitions as breakout_model.py:
  breakout  +6 points a game or more next season (30+ games); a player under 32.4 now must also reach 31.4
  bust      -6 points a game or worse next season (30+ games), only for players at 32.4 or better now
Usage plays no part (the game logs carry no shot attempts) and next season's teams are unknown, so summer moves are not in it: breakout_model.py takes over before the season.
Run from ingest/:  python research/breakout_next.py [--grade]
"""
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parent
D = ROOT / "data"
OUT = ROOT.parent.parent / "dashboard" / "breakout_next.json"
Q, TOL, MIN_TEAM_GAMES = 32.4, 1.0, 20
BASE = ["fpg", "AGE", "young"]
FULL = BASE + ["mpg", "fp36", "pts36", "late_mpg", "late_min_delta", "late_fpg", "late_fpg_delta", "d_mpg", "d_fpg", "gp_frac", "draft_pick", "exp"]

g = pd.read_csv(D / "game_logs_unified.csv", dtype={c: "float32" for c in ["MIN", "PTS", "REB", "AST", "STL", "BLK", "TOV", "FG3M", "FTM", "FTA", "TD3"]})
g = g[g["MIN"] > 0]
g["yr"] = g["SEASON"].str[:4].astype(int)
g["fp"] = (g["PTS"] + 1.5 * g["REB"] + 2 * g["AST"] + 3 * g["STL"] + 3 * g["BLK"] + g["FG3M"] + 2 * g["FTM"] - g["FTA"] - g["TOV"] + 3 * g["TD3"])
NAMES = g.sort_values("GAME_DATE").groupby("PLAYER_ID")["PLAYER_NAME"].last()
tg = g[["yr", "TEAM", "GAME_ID", "GAME_DATE"]].drop_duplicates(["yr", "TEAM", "GAME_ID"]).sort_values("GAME_DATE")
tg["tn"] = tg.groupby(["yr", "TEAM"]).cumcount() + 1
g = g.merge(tg[["yr", "TEAM", "GAME_ID", "tn"]], on=["yr", "TEAM", "GAME_ID"]).sort_values(["PLAYER_ID", "yr", "GAME_DATE"])
LIVE = int(g["yr"].max())
CUT = int(tg[tg["yr"] == LIVE].groupby("TEAM")["tn"].max().median())
if CUT < MIN_TEAM_GAMES:
    print(f"only {CUT} team games so far: too early for next season's odds, keeping the old file")
    sys.exit(0)

full = g.groupby(["PLAYER_ID", "yr"]).agg(f_fpg=("fp", "mean"), f_mpg=("MIN", "mean"), f_gp=("fp", "size")).reset_index()
s = g[g["tn"] <= CUT]
s = s.assign(k=s.groupby(["PLAYER_ID", "yr"]).cumcount(ascending=False), n=s.groupby(["PLAYER_ID", "yr"])["fp"].transform("size"))
s["late"] = s["k"] < np.maximum(5, s["n"] // 3)
key = ["PLAYER_ID", "yr"]
p = s.groupby(key).agg(GP=("fp", "size"), fpg=("fp", "mean"), mpg=("MIN", "mean"), pts=("PTS", "sum"), mins=("MIN", "sum"), fps=("fp", "sum")).reset_index()
p["fp36"], p["pts36"] = p["fps"] / p["mins"] * 36, p["pts"] / p["mins"] * 36
for flag, nm in ((True, "late"), (False, "early")):
    p = p.merge(s[s["late"] == flag].groupby(key).agg(**{f"{nm}_mpg": ("MIN", "mean"), f"{nm}_fpg": ("fp", "mean")}).reset_index(), on=key, how="left")
p["late_min_delta"], p["late_fpg_delta"] = p["late_mpg"] - p["early_mpg"], p["late_fpg"] - p["early_fpg"]
p["gp_frac"] = p["GP"] / CUT
prev, nxt = full.assign(yr=full["yr"] + 1), full.assign(yr=full["yr"] - 1)
p = p.merge(prev.rename(columns={"f_fpg": "p_fpg", "f_mpg": "p_mpg"})[key + ["p_fpg", "p_mpg"]], on=key, how="left")
p = p.merge(nxt.rename(columns={"f_fpg": "fpg_next", "f_gp": "GP_next"})[key + ["fpg_next", "GP_next"]], on=key, how="left")
p["d_fpg"], p["d_mpg"] = p["fpg"] - p["p_fpg"], p["mpg"] - p["p_mpg"]
age = pd.read_csv(D / "kalman_input.csv", usecols=["PLAYER_ID", "SEASON", "AGE"]).dropna().drop_duplicates(["PLAYER_ID", "SEASON"])
age["yr"] = age["SEASON"].str[:4].astype(int)
p = p.merge(age[key + ["AGE"]], on=key, how="left")
bio = pd.read_csv(D / "player_bio.csv")[["PERSON_ID", "DRAFT_YEAR", "DRAFT_NUMBER"]].rename(columns={"PERSON_ID": "PLAYER_ID"})
p = p.merge(bio, on="PLAYER_ID", how="left")
p["draft_pick"] = p["DRAFT_NUMBER"].fillna(61)
p["exp"] = np.where(p["DRAFT_YEAR"].notna(), p["yr"] - p["DRAFT_YEAR"], p["yr"] - p.groupby("PLAYER_ID")["yr"].transform("min"))
p["young"] = (p["AGE"] <= 24) * (24 - p["AGE"])
p = p[(p["GP"] >= max(8, 0.25 * CUT)) & (p["mpg"] >= 10) & p["AGE"].notna()].copy()
d = p["fpg_next"] - p["fpg"]
p["bust"] = (d <= -6).astype(int)
p["brk"] = ((d >= 6) & ((p["fpg"] >= Q) | (p["fpg_next"] >= Q - TOL))).astype(int)
lab = p[(p["yr"] <= LIVE - 2) & (p["GP_next"] >= 30)]        # the season after must be finished
POOLS = {"break_low": ("brk", lambda x: x["fpg"] < Q), "break_high": ("brk", lambda x: x["fpg"] >= Q), "bust": ("bust", lambda x: x["fpg"] >= Q)}


def lr():
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=0.3, max_iter=3000))


def grade():
    res = {}
    for nm, (y, m) in POOLS.items():
        c = lab[m(lab)]
        for fn, feats in (("age and level only", BASE), ("full", FULL)):
            pr, yt = [], []
            for ty in range(2015, LIVE - 1):
                tr, te = c[c["yr"] <= ty - 2], c[c["yr"] == ty]          # on that date the season ty was still being played
                if len(te) and tr[y].sum() >= 10:
                    pr += list(lr().fit(tr[feats], tr[y]).predict_proba(te[feats])[:, 1]); yt += list(te[y])
            pr, yt = np.array(pr), np.array(yt); o = np.argsort(-pr); top = max(1, len(yt) // 10)
            res[nm] = dict(auc=round(float(roc_auc_score(yt, pr)), 3), top10=round(float(yt[o[:top]].mean()), 3), base=round(float(yt.mean()), 3), n=len(yt))
            print(f"{nm:10s} {fn:18s} {res[nm]}")
        print("   said -> happened:", [(f"{pr[i].mean():.2f}", f"{yt[i].mean():.2f}", len(i)) for i in np.array_split(o, 6)])
    return res


if "--grade" in sys.argv:
    print(f"cut after {CUT} team games; {len(lab)} graded player-seasons")
    grade()
live = p[p["yr"] == LIVE].copy()


def nth(n):
    return f"{n}{'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


def reasons(r, parts):
    """the model's biggest pushes toward its answer for this player, as plain facts about him (at most three)"""
    say = {
        "age": f"age {int(r.AGE)}",
        "level": f"averaging {r.fpg:.0f} a game",
        "rate": f"{r.fp36:.0f} points per 36 minutes",
        "min": f"{r.mpg:.0f} minutes a game",
        "late_min": f"minutes {'up' if r.late_min_delta > 0 else 'down'} lately ({r.early_mpg:.0f} to {r.late_mpg:.0f})" if abs(r.late_min_delta) >= 1.5 else None,
        "late_fp": f"scoring {'up' if r.late_fpg_delta > 0 else 'down'} lately ({r.early_fpg:.0f} to {r.late_fpg:.0f})" if abs(r.late_fpg_delta) >= 2 else None,
        "yoy": f"{'up' if r.d_fpg > 0 else 'down'} {abs(r.d_fpg):.0f} a game on last season" if pd.notna(r.d_fpg) and abs(r.d_fpg) >= 2 else None,
        "games": f"played {int(r.GP)} of {CUT} games",
        "pick": f"No. {int(r.draft_pick)} pick" if r.draft_pick <= 60 else "undrafted",
        "exp": f"{nth(int(r.exp) + 1)} season",
    }
    return "; ".join([say[k] for k, v in sorted(parts.items(), key=lambda z: -z[1]) if v >= 0.12 and say[k]][:3])


GROUP = {"AGE": "age", "young": "age", "fpg": "level", "fp36": "rate", "pts36": "rate", "mpg": "min", "late_mpg": "min", "late_min_delta": "late_min",
         "late_fpg": "level", "late_fpg_delta": "late_fp", "d_mpg": "yoy", "d_fpg": "yoy", "gp_frac": "games", "draft_pick": "pick", "exp": "exp"}
why = {}
for nm, (y, m) in POOLS.items():
    c, sel = lab[m(lab)], m(live)
    mdl, isb = lr().fit(c[FULL], c[y]), nm == "bust"
    live.loc[sel, "bust_p" if isb else "brk_p"] = mdl.predict_proba(live.loc[sel, FULL])[:, 1]
    push = pd.DataFrame(mdl[:-1].transform(live.loc[sel, FULL]) * mdl[-1].coef_[0], columns=FULL).T.groupby(GROUP).sum().T
    for r, parts in zip(live[sel].itertuples(), push.to_dict("records")):
        why.setdefault(str(int(r.PLAYER_ID)), ["", ""])[int(isb)] = reasons(r, parts)
out = {str(int(r.PLAYER_ID)): [round(float(r.brk_p), 3), None if pd.isna(r.bust_p) else round(float(r.bust_p), 3)] for r in live.itertuples()}
# s: every player's real average and games this season, which also grades the frozen preseason picks on the page
sofar = {str(int(r.PLAYER_ID)): [round(float(r.f_fpg), 1), int(r.f_gp)] for r in full[full["yr"] == LIVE].itertuples()}
OUT.write_text(json.dumps({"generated": datetime.now(timezone.utc).isoformat(), "season": LIVE + 2, "played": LIVE + 1, "team_games": CUT, "p": out, "why": why, "s": sofar}, separators=(",", ":")), encoding="utf-8")
print(f"wrote {OUT.name}: {len(out)} players, after {CUT} team games")
live["nm"] = live["PLAYER_ID"].map(NAMES)
for c in ("brk_p", "bust_p"):
    print(c, [(r.nm, round(r.AGE), round(float(r.fpg), 1), round(float(getattr(r, c)), 2)) for r in live.sort_values(c, ascending=False).head(14).itertuples()])
