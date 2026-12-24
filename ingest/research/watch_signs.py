"""The recent-change numbers behind the watch list's early signs, shared by the study and the nightly build."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

LG = dict(p3=0.355, p2=0.535, pft=0.775)
K = dict(p3=250.0, p2=300.0, pft=120.0)                    # as in form_common.py


def riser(P):
    """the correction the site already adds to season DELCO for players above or below it so far this season (kalman_vor.py RISER, data/delco_riser_model.json)"""
    m = json.load(open(Path(__file__).resolve().parent / "data" / "delco_riser_model.json", encoding="utf-8"))
    g = P.groupby(["pid", "season"], sort=False)
    n = g.cumcount() + 1
    ex = lambda c: g[c].transform(lambda s: s.expanding().mean())
    ro = lambda c, k: g[c].transform(lambda s: s.rolling(k, min_periods=1).mean())
    fa, ma = ex("fp"), ex("min")
    co = np.array([m["models"]["F3"][k] for k in ("3-5", "8-12", "16-20", "25-50")])[np.digitize(n, [lo for lo, _ in m["stages"]][1:])]
    r = co[:, 0] + co[:, 1] * (fa - P["delco"]) + co[:, 2] * (ro("fp", 10) - fa) + co[:, 3] * (ma - P["delco_min"]) + co[:, 4] * (ro("min", 5) - ma)
    return r.where(n >= 3, 0.0)


def features(P):
    """P: games played, sorted by player and date, with box columns, delco and delco_min (after that game). Adds site, rise, min3, minp3, use5, play5, luck5, job."""
    g = P.groupby("pid", sort=False)
    roll = lambda c, n, m=1: g[c].transform(lambda s: s.rolling(n, min_periods=m).sum())
    prev = lambda s, k: s.groupby(P["pid"], sort=False).shift(k)
    P["site"] = P["delco"] + riser(P)                                          # season DELCO as the site shows it
    P["rise"] = P["site"] - P["delco"]
    P["min3"] = roll("min", 3, 3) / 3 - P["delco_min"]
    rate = P["delco"] / P["delco_min"].clip(lower=8)
    P["minp3"] = P["min3"] * rate                                              # minutes change in points a game
    P["_a2"], P["_m2"] = P["fga"] - P["fg3a"], P["fgm"] - P["fg3m"]
    b = {c: prev(roll(c, 60, 10), 5) for c in ("min", "fg3m", "fg3a", "_m2", "_a2", "ftm", "fta", "fp", "tov")}       # his 60 games before the last 5
    w = {c: roll(c, 5, 5) for c in ("min", "fg3m", "fg3a", "_m2", "_a2", "ftm", "fta", "fp", "tov")}
    p3 = (b["fg3m"] + K["p3"] * LG["p3"]) / (b["fg3a"] + K["p3"])
    p2 = (b["_m2"] + K["p2"] * LG["p2"]) / (b["_a2"] + K["p2"])
    pf = (b["ftm"] + K["pft"] * LG["pft"]) / (b["fta"] + K["pft"])
    luck = lambda x: 4 * (x["fg3m"] - p3 * x["fg3a"]) + 2 * (x["_m2"] - p2 * x["_a2"]) + 3 * (x["ftm"] - pf * x["fta"])
    vol = lambda x: 4 * p3 * x["fg3a"] + 2 * p2 * x["_a2"] + (3 * pf - 1) * x["fta"]
    m = P["delco_min"]
    P["luck5"] = luck(w) / w["min"] * m
    P["use5"] = (vol(w) / w["min"] - vol(b) / b["min"]) * m                     # more or fewer shots per minute, at his usual percentages
    P["play5"] = ((w["fp"] - luck(w)) / w["min"] - (b["fp"] - luck(b)) / b["min"]) * m - P["use5"]      # rebounds, assists, steals, blocks, turnovers
    if "started" in P:
        s = P["started"].astype(float)
        s2 = s.groupby(P["pid"], sort=False).transform(lambda x: x.rolling(2, min_periods=2).mean())
        s10 = prev(s.groupby(P["pid"], sort=False).transform(lambda x: x.rolling(10, min_periods=5).mean()), 2)
        P["job"] = s2 - s10
    return P.drop(columns=["_a2", "_m2"])


def score(P, model):
    """expected points a game beyond (or short of) the DELCO the site shows, from what has changed lately; None until he has 3 games with a DELCO number"""
    return sum(w * P[c].fillna(0.0) for c, w in model["weights"].items()).where(P["min3"].notna())
