"""Should next year's league picks be worth less when the NBA draft class looks weak? (outside-analytics idea 5, 2026-12-23, Tommy approved testing.)
A league pick can take ANY unrostered player, so a class only moves a pick's value through the rookies who would have gone ahead of it: with fewer good rookies in the pool,
pick s gets the player pick s + shift(s) would have got, shift(s) = how many rookies usually go by pick s (this league's keeper drafts).
  1  do pre-draft labels come true? classes called weak at the time vs the rest: what their top 5 / top 10 PICKS gave, rookie season and first three seasons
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
# by DRAFT POSITION, not by who turned out best (Tommy, 2026-12-23: on draft day he only knows how early a player went). Busts and lost seasons count:
# a season under 20 games is worth a free agent (FREE points a game). MISSED=False leaves those seasons out instead.
FREE = 22.0
bio["dy"], bio["dn"] = pd.to_numeric(bio["DRAFT_YEAR"], errors="coerce"), pd.to_numeric(bio["DRAFT_NUMBER"], errors="coerce")
top = bio[bio["dy"].between(2010, 2026) & bio["dn"].between(1, 10)][["PERSON_ID", "dy", "dn"]]
assert (top.groupby("dy").size() == 10).all(), top.groupby("dy").size().to_dict()
val = {(p, y): (f if g_ >= 20 else np.nan) for p, y, f, g_ in zip(b["PLAYER_ID"], b["y"], b["fp"], b["GP"])}


def classes(npick, years, missed=True):
    """class -> average points a game of its first npick picks over their first `years` seasons"""
    out = {}
    for y, d in top[top["dn"] <= npick].groupby("dy"):
        if y + years - 1 > 2026:
            continue
        v = np.array([[val.get((p, y + k), np.nan) for k in range(years)] for p in d["PERSON_ID"]], float)
        out[int(y)] = float(np.nanmean(np.where(np.isnan(v), FREE, v) if missed else v))
    return pd.Series(out)


LEAGUE = b[b["GP"] >= 20].sort_values("fp", ascending=False).groupby("y")["fp"].apply(lambda v: v.head(200).mean()).to_dict()       # the 200 best scorers of each season
print("1. top NBA picks by draft order: average points a game, classes called weak beforehand", WEAK, "vs the others (2012 left out, sources disagree)")
for npick, years, missed in ((5, 1, True), (10, 1, True), (5, 3, True), (10, 3, True), (5, 1, False), (10, 3, False)):
    c = classes(npick, years, missed)
    c = c[~c.index.isin(SKIP)]
    w, o = c[c.index.isin(WEAK)], c[~c.index.isin(WEAK)]
    d0 = w.mean() - o.mean()
    perm = np.array([c.iloc[list(i)].mean() - c.drop(c.index[list(i)]).mean() for i in itertools.combinations(range(len(c)), len(w))])
    print(f"   top {npick:2}, {'rookie season' if years == 1 else 'first 3 seasons'}{'' if missed else ' (lost seasons left out)'}: weak {w.mean():.1f}, others {o.mean():.1f}, gap {d0:+.1f} (random labels do this {np.mean(perm <= d0):.0%} of the time)")
    if missed:
        print("     ", c.round(1).to_dict())
        # scoring has risen since 2010 and most weak classes are old: compare each class with the regulars of its own seasons too
        r_ = c - pd.Series({y: np.mean([LEAGUE[y + k] for k in range(years)]) for y in c.index})
        w, o = r_[r_.index.isin(WEAK)], r_[~r_.index.isin(WEAK)]
        perm = np.array([r_.iloc[list(i)].mean() - r_.drop(r_.index[list(i)]).mean() for i in itertools.combinations(range(len(r_)), len(w))])
        print(f"      against that season's top 200 players: weak {w.mean():+.1f}, others {o.mean():+.1f}, gap {w.mean() - o.mean():+.1f} (random labels {np.mean(perm <= w.mean() - o.mean()):.1%}); weak classes below the others' average: {(w < o.mean()).sum()} of {len(w)}; each class: {r_.round(1).to_dict()}")

h = pd.read_csv(D / "draft_history_2021_2026.csv")
rows = []
for yr in (2023, 2024, 2025, 2026):
    a = h[h["year"] == yr]
    x = a[~a["keeper"]].sort_values("n").head(36)
    rows += [(yr - 1, i + 1, nk(n), bool(r), a["keeper"].sum() / 12) for i, (n, r) in enumerate(zip(x["name"], x["rookie"]))]
j = json.load(open(D / "draft_2027.json", encoding="utf-8"))
new = set(m[(m["y"] == 2026) & (m["yr"] == 0)]["k"])        # this season's rookies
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

# 4. the same question put as a flat discount: every league pick of a weak-class draft down (a strong one up) by d points; and how much a weak class can cost at most:
#    the share of league picks spent on rookies x the rookies' own gap (the rest of the picks are veterans, whom the class does not touch)
print("\n4. league drafts, flat change by class rating, typical miss picks 1-24:", {dd: round(float(np.sqrt(np.mean((q[q.pick <= 24].fp - q[q.pick <= 24].base - dd * q[q.pick <= 24].cls.map(RATING)) ** 2))), 2) for dd in (0, .5, 1, 2)})
for lo, hi in ((1, 12), (13, 24), (25, 36)):
    share = q[q.pick.between(lo, hi)]["rookie"].mean()
    print(f"   picks {lo}-{hi}: {share:.0%} spent on rookies")
r = q[(q.pick <= 24)]
print("   rookies vs veterans taken in picks 1-24, result minus the pick curve:", {bool(k): (round(float((v.fp - v.base).mean()), 1), len(v)) for k, v in r.groupby("rookie")})

# 5. seventeen classes instead of five: replay this league's draft for every class since 2010 with ONLY what was known on draft day. Veterans are ranked by last season,
#    rookies by where the NBA drafted them (and, in 5b, by the label); 60 best veterans are kept; what did picks 1-24 then give, weak classes vs the others?
lag = b[b["GP"] >= 20][["PLAYER_ID", "y", "fp"]]
fpv = {(p, y): f for p, y, f in zip(lag["PLAYER_ID"], lag["y"], lag["fp"])}


def outcome(p, y, yrs):
    return float(np.mean([fpv.get((p, y + k), FREE) for k in range(yrs)]))


def replay(yrs, use_label, need=60):
    ys = [y for y in range(2010, 2027) if y + yrs - 1 <= 2026 and y not in SKIP]
    ro = {y: {int(n_): outcome(p, y, yrs) - LEAGUE[y] for p, n_ in top[top["dy"] == y][["PERSON_ID", "dn"]].itertuples(index=False)} for y in ys}
    ve = {y: [(p, f - LEAGUE[y - 1], outcome(p, y, yrs) - LEAGUE[y]) for (p, yy), f in fpv.items() if yy == y - 1] for y in ys}
    rows = []
    for y in ys:                                    # everything the drafter knows is fitted on the OTHER classes
        oth = [z for z in ys if z != y]
        a = np.array([(1, f, r_) for z in oth for _, f, r_ in ve[z]])
        cv = np.linalg.lstsq(a[:, :2], a[:, 2], rcond=None)[0]
        same_l = [z for z in oth if (z in WEAK) == (y in WEAK)] if use_label else oth
        x = np.array([(1, np.log(n_), v) for z in same_l for n_, v in ro[z].items()])
        cr = np.linalg.lstsq(x[:, :2], x[:, 2], rcond=None)[0]
        vets = sorted(((cv[0] + cv[1] * f, r_, 0) for _, f, r_ in ve[y]), reverse=True)[need:]
        pool = sorted(vets + [(cr[0] + cr[1] * np.log(n_), v, 1) for n_, v in ro[y].items()], reverse=True)[:24]
        rows += [(y, s + 1, e, r_, k) for s, (e, r_, k) in enumerate(pool)]
    return pd.DataFrame(rows, columns=["y", "pick", "exp", "got", "rookie"])


print("\n5. replayed drafts, points a game against the season's top 200, picks grouped; weak classes minus the others")
for yrs in (1, 3):
    for use in (False, True):
        r = replay(yrs, use)
        line = []
        for lo, hi in ((1, 1), (2, 3), (4, 6), (7, 12), (13, 24)):
            c = r[r["pick"].between(lo, hi)].groupby("y")["got"].mean()
            w, o = c[c.index.isin(WEAK)], c[~c.index.isin(WEAK)]
            d0 = w.mean() - o.mean()
            perm = np.array([c.iloc[list(i)].mean() - c.drop(c.index[list(i)]).mean() for i in itertools.combinations(range(len(c)), len(w))])
            # left-out check: predict each class from the others with one average, or with separate weak / other averages
            e0 = np.mean([(c[y] - c.drop(y).mean()) ** 2 for y in c.index]) ** .5
            e1 = np.mean([(c[y] - c.drop(y)[[(z in WEAK) == (y in WEAK) for z in c.drop(y).index]].mean()) ** 2 for y in c.index]) ** .5
            line.append(f"{lo}-{hi}: {d0:+.1f} (chance {np.mean(perm <= d0):.0%}; miss {e0:.1f} -> {e1:.1f})")
        print(f"   {'first season' if yrs == 1 else 'first 3 seasons'}, drafter {'knows' if use else 'ignores'} the label: " + " | ".join(line))
        print("      rookies in picks 1-12, weak / others:", round(r[(r.pick <= 12) & r.y.isin(WEAK)].groupby("y").rookie.sum().mean(), 1), "/", round(r[(r.pick <= 12) & ~r.y.isin(WEAK)].groupby("y").rookie.sum().mean(), 1), "| first pick a rookie:", {int(y): int(v) for y, v in r[r.pick == 1].set_index("y").rookie.items()})

# 6. one flat change for a weak class over picks 1-12, sized on the other classes only, then shrunk (1 = as measured, .5 = half): does it predict the left-out class better?
print("\n6. replay, picks 1-12 pooled")
for yrs in (1, 3):
    for use in (False, True):
        r = replay(yrs, use)
        for lo, hi in ((1, 12), (1, 6), (7, 12), (13, 24)):
            c = r[r["pick"].between(lo, hi)].groupby("y")["got"].mean()
            wk = pd.Series(c.index.isin(WEAK), index=c.index)
            d0 = c[wk].mean() - c[~wk].mean()
            perm = np.array([c.iloc[list(i)].mean() - c.drop(c.index[list(i)]).mean() for i in itertools.combinations(range(len(c)), int(wk.sum()))])
            res = {}
            for sh in (0, .25, .5, .75, 1):
                e = []
                for y in c.index:
                    o, k = c.drop(y), wk.drop(y)
                    gap = sh * (o[k].mean() - o[~k].mean())
                    e.append(c[y] - ((o - gap * (k - k.mean())).mean() + gap * (wk[y] - k.mean())))
                res[sh] = round(float(np.sqrt(np.mean(np.square(e)))), 2)
            boot = np.random.default_rng(0); W_, O_ = c[wk].to_numpy(), c[~wk].to_numpy()
            ci = np.percentile([boot.choice(W_, len(W_)).mean() - boot.choice(O_, len(O_)).mean() for _ in range(2000)], [10, 90]).round(1)
            print(f"   {'season 1' if yrs == 1 else 'seasons 1-3'}, drafter {'knows' if use else 'ignores'} the label, picks {lo}-{hi}: weak minus others {d0:+.1f} (80% range {ci[0]} to {ci[1]}, chance {np.mean(perm <= d0):.1%}); left-out miss by size {res}")

# 7. the shape that would go live: d points off through pick 6, fading to nothing by pick 24. Fixed sizes, judged on every class of the replay and on this league's own drafts;
#    then the same with each weak class dropped in turn (labels were collected afterwards), and hyped classes against ordinary ones
def fade(pick):
    return float(np.clip((24 - pick) / 18, 0, 1))


print("\n7. d points off for a weak class (full to pick 6, gone by 24)")
r = replay(3, True)
r["wk"], r["fd"] = r["y"].isin(WEAK), r["pick"].map(fade)
mix = r.groupby("y")["wk"].first().mean()
line = {}
for dd in (0, 1, 2, 3, 4):
    e = r.assign(a=r["got"] + dd * r["fd"] * (r["wk"].astype(float) - mix))
    top12 = e[e["pick"] <= 12]
    cm = top12.groupby("y")["a"].mean()
    line[dd] = (round(float(np.sqrt(np.mean([(cm[y] - cm.drop(y).mean()) ** 2 for y in cm.index]))), 2), round(float(np.sqrt(np.mean((q[q.pick <= 24].fp - q[q.pick <= 24].base + dd * q[q.pick <= 24].pick.map(fade) * (q[q.pick <= 24].cls.map(RATING) == -1)) ** 2))), 2))
print("   size: (replay, class average of picks 1-12, left-out miss | league drafts, picks 1-24):", line)
c = r[r["pick"] <= 12].groupby("y")["got"].mean()
o = c[~c.index.isin(WEAK)]
print("   weak minus others with one weak class dropped:", {y: round(float(c[c.index.isin(set(WEAK) - {y})].mean() - o.mean()), 1) for y in WEAK})
for yrs, hyped in ((1, [2014, 2023, 2025, 2026]), (3, [2014, 2023])):
    c = replay(yrs, False); c = c[c["pick"] <= 12].groupby("y")["got"].mean()
    print(f"   hyped beforehand {hyped} minus ordinary, seasons 1-{yrs}: {c[hyped].mean() - c[~c.index.isin(WEAK + hyped)].mean():+.1f}", c.round(1).to_dict())
