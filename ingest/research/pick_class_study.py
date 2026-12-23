"""Should next year's league picks be worth less when the NBA draft class looks weak? (outside-analytics idea 5, 2026-12-23, Tommy approved testing.)
A league pick can take ANY unrostered player, so a class only moves a pick's value through the rookies who would have gone ahead of it: with fewer good rookies in the pool,
pick s gets the player pick s + shift(s) would have got, shift(s) = how many rookies usually go by pick s (this league's keeper drafts).
  1  do pre-draft labels come true? classes called weak at the time vs the rest: points a game of the class's five best (best of first three seasons, 20+ games)
  2  this league's five keeper drafts (2022-2026 classes): what picks 1-24 really gave, against the live pick curve, with and without the class shift
Run from ingest/:  .venv/Scripts/python research/pick_class_study.py"""
import itertools
import json
import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

D = Path(__file__).resolve().parent / "data"
# called weak before the draft (RESEARCH_outside_analytics.md, idea 5 sources); 2012 is left out of both groups: sources disagree
WEAK, SKIP = [2010, 2011, 2013, 2016, 2020, 2024], [2012]
RATING = {2022: 0, 2023: 1, 2024: -1, 2025: 1, 2026: 1}          # the league's keeper drafts, by how that class was seen before it
CURVE = dict(a=48.444, kr=-1.835, top=15.756, tau=1.584, slide=0.143)        # trade_value.pick_mu


def nk(n):
    n = unicodedata.normalize("NFKD", str(n)).encode("ascii", "ignore").decode().lower()
    return re.sub(r"\s+", " ", re.sub(r"[^a-z ]", "", re.sub(r"\b(jr|sr|ii|iii|iv)\b\.?", "", n))).strip()


def pts(d, c):
    return d[c["PTS"]] + 1.5 * d[c["REB"]] + 2 * d[c["AST"]] + 3 * d[c["STL"]] + 3 * d[c["BLK"]] + d[c["FG3M"]] + 2 * d[c["FTM"]] - d[c["FTA"]] - d[c["TOV"]]


same = {k: k for k in ("PTS", "REB", "AST", "STL", "BLK", "FG3M", "FTM", "FTA", "TOV")}
b = pd.read_csv(D / "player_season_base.csv")
b["fp"] = (pts(b, same) + 3 * b["TD3"]) / b["GP"]
b["y"] = b["SEASON"].str[:4].astype(int)
g = pd.read_csv(D / "game_logs" / "nba_api_2026-27.csv")
dbl = sum((g[c] >= 10).astype(int) for c in ("PTS", "REB", "AST", "STL", "BLK"))
g["fp"] = pts(g, same) + 3 * (dbl >= 3)
now = g.groupby(["PLAYER_ID", "PLAYER_NAME"]).agg(fp=("fp", "mean"), GP=("fp", "size")).reset_index().assign(y=2026)
b = pd.concat([b[["PLAYER_ID", "PLAYER_NAME", "fp", "GP", "y"]], now[["PLAYER_ID", "PLAYER_NAME", "fp", "GP", "y"]]], ignore_index=True)
b["k"] = b["PLAYER_NAME"].map(nk)

bio = pd.read_csv(D / "player_bio.csv").drop_duplicates("PERSON_ID")
m = b.merge(bio[["PERSON_ID", "DRAFT_YEAR"]], left_on="PLAYER_ID", right_on="PERSON_ID")
m["yr"] = m["y"] - pd.to_numeric(m["DRAFT_YEAR"], errors="coerce")
z = m[(m["GP"] >= 20) & m["yr"].between(0, 2)]
top5 = z.groupby(["DRAFT_YEAR", "PLAYER_ID"])["fp"].max().groupby("DRAFT_YEAR").apply(lambda s: s.nlargest(5).mean())
top5.index = top5.index.astype(int)
top5 = top5[(top5.index >= 2010) & (top5.index <= 2024) & ~top5.index.isin(SKIP)]
w = top5[top5.index.isin(WEAK)]
o = top5[~top5.index.isin(WEAK)]
d0 = w.mean() - o.mean()
perm = [top5.iloc[list(c)].mean() - top5.drop(top5.index[list(c)]).mean() for c in itertools.combinations(range(len(top5)), len(w))]
print("1. five best players of each class, best of first three seasons:", top5.round(1).to_dict())
print(f"   called weak {w.mean():.1f}, others {o.mean():.1f}: {d0:+.1f}, chance of a gap this big from random labels {np.mean(np.array(perm) <= d0):.3f}; weak classes below the others' average: {(w < o.mean()).sum()} of {len(w)}")

h = pd.read_csv(D / "draft_history_2021_2026.csv")
rows = []
for yr in (2023, 2024, 2025, 2026):
    a = h[h["year"] == yr]
    x = a[~a["keeper"]].sort_values("n").head(36)
    rows += [(yr - 1, i + 1, nk(n), bool(r), a["keeper"].sum() / 12) for i, (n, r) in enumerate(zip(x["name"], x["rookie"]))]
j = json.load(open(D / "draft_2027.json", encoding="utf-8"))
new = set(m[(m["y"] == 2026) & (m["yr"] == 0)]["k"])
x = [i for i in j if not i["keeper"]][:36]
rows += [(2026, i + 1, nk(p["name"]), nk(p["name"]) in new, 3) for i, p in enumerate(x)]
q = pd.DataFrame(rows, columns=["cls", "pick", "k", "rookie", "kr"])
q = q.merge(b[["k", "y", "fp", "GP"]].sort_values("GP").drop_duplicates(["k", "y"], keep="last"), left_on=["k", "cls"], right_on=["k", "y"], how="left")
print("\n2. rookies taken by pick 1 / 3 / 6 / 12 / 24:", {c: [int(d[d.pick <= n].rookie.sum()) for n in (1, 3, 6, 12, 24)] for c, d in q.groupby("cls")}, "| no games found:", int(q.fp.isna().sum()))
rk = {c: d.sort_values("pick")["rookie"].cumsum().to_numpy() for c, d in q.groupby("cls")}


def curve(s, kr):
    c = CURVE
    return c["a"] + c["kr"] * kr + c["top"] * np.exp(-(s - 1) / c["tau"]) - c["slide"] * (s - 1)


q["shift"] = [np.mean([rk[c][p - 1] for c in rk if c != cl]) for cl, p in zip(q["cls"], q["pick"])]        # the other drafts only
q["base"] = curve(q["pick"], q["kr"])
q = q[q["fp"].notna()]
print("   average result minus the live curve, picks 1-12 / 13-24:", {c: (round((d.fp - d.base)[d.pick <= 12].mean(), 1), round((d.fp - d.base)[d.pick.between(13, 24)].mean(), 1)) for c, d in q.groupby("cls")})
for n in (3, 12, 24):
    d = q[q.pick <= n]
    out = {}
    for s in (0, .25, .5, 1):
        eff = np.maximum(0.3, d["pick"] - s * d["cls"].map(RATING) * d["shift"])
        out[s] = round(float(np.sqrt(np.mean((d.fp - curve(eff, d.kr)) ** 2))), 2)
    print(f"   picks 1-{n}: typical miss by size of the class shift {out}")
sh = {n: round(float(np.mean([r[n - 1] for r in rk.values()])), 1) for n in (1, 2, 3, 6, 12, 24, 36)}
print("   average rookies gone by pick:", sh)
print("\n3. next year's pick curve (5 keepers), as is -> weak class at 40% / 100%:")
for n in (1, 2, 3, 4, 6, 8, 12, 18, 24, 36):
    k = np.mean([r[n - 1] for r in rk.values()])
    print(f"   pick {n:2}: {curve(n, 5):.1f} -> {curve(n + .4 * k, 5):.1f} / {curve(n + k, 5):.1f}")
