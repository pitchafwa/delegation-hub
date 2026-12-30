"""Keepers page, phase 1 (2026-12-30).  A: which rule best names the players each owner really kept (keepers of seasons 2025, 2026, 2027; rosters = last day of the season before)?
B: which way of choosing keepers gave the better team, everyone else unchanged, the seat's draft redone with the draft score (drafts of seasons 2025 and 2026: a small sample)?
Only facts known before each season.  From ingest/ (after draft_replay_data.py):  python research/keeper_choice_study.py [A|B]"""
import json
import pickle
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd

import draft_replay_study as R
import keeper_price_study as S
from keeper_price_study import D, KV, feats, forecast, key

AL = [0, .15, .25, .35, .5, .65, .75, .85, 1]


def rosters(y):
    days = json.load(open(D / f"league_days_{y - 1}.json", encoding="utf8"))
    recs = days[max((d for d in days if sum(len(r["e"]) for r in days[d]) > 120), key=int)]
    return pd.DataFrame([(r["team"], key(e[1])) for r in recs for e in r["e"]], columns=["t", "k"]).drop_duplicates("k")


def load():
    h = pd.read_csv(D / "draft_history_2021_2026.csv")
    kept = {y: {key(n) for n in g.name[g.keeper]} for y, g in h.groupby("year")}
    kept[2027] = {key(p["name"]) for p in json.load(open(D / "draft_2027.json", encoding="utf8")) if p["keeper"]}
    dl = pd.read_csv(D / "delco_pregame_all.csv.gz", usecols=["PLAYER_NAME", "GAME_DATE", "SEASON", "after"])
    dl["k"] = dl.PLAYER_NAME.map(key)
    out = []
    for y in (2025, 2026, 2027):
        X = rosters(y)
        X = pd.concat([X.reset_index(drop=True), pd.DataFrame([feats(k, y) or {} for k in X.k])], axis=1)
        X = X[X.fpg.notna()].copy()
        X["fc"] = forecast(X, y)
        last = dl[dl.SEASON < f"{y-1}-{str(y)[2:]}"].sort_values("GAME_DATE").groupby("k").after.last()
        X["delco"] = X.k.map(last).fillna(X.fpg)
        X["kept"], X["y"] = X.k.isin(kept[y]), y
        for c in ("fc", "fpg", "delco"):
            X["r_" + c] = np.log(X[c].rank(ascending=False, method="first") + 3)
        out.append(X)
    return pd.concat(out, ignore_index=True)


def hits(X, s):
    """share of real keepers named, each team given as many names as it kept"""
    X = X.assign(s=s)
    r = {}
    for (y, t), g in X.groupby(["y", "t"]):
        n = int(g.kept.sum())
        if 0 < n < len(g):
            r[y, t] = (int(g.nlargest(n, "s").kept.sum()), n)
    return r


def rate(r, ys):
    a = [v for (y, _), v in r.items() if y in ys]
    return sum(x for x, _ in a) / sum(n for _, n in a)


def part_a(X):
    Y = (2025, 2026, 2027)
    print("A. players", len(X), "| kept and still on the roster", X.groupby("y").kept.sum().to_dict())
    rule = {("later value", 0): -X.r_fc}
    for c in ("fpg", "delco"):
        for a in AL[1:]:
            rule[c, a] = -(1 - a) * X.r_fc - a * X["r_" + c]
    res = {k: hits(X, s) for k, s in rule.items()}
    for k, r in res.items():
        print(f"  {k[0]:12s} weight {k[1]:.2f}: {rate(r, Y):.1%}   " + " ".join(f"{y} {rate(r, (y,)):.0%}" for y in Y))
    tot = [0, 0]
    for y in Y:                                                    # weight picked on the other two years
        o = [q for q in Y if q != y]
        b = max(res, key=lambda k: rate(res[k], o))
        v = [x for (q, _), x in res[b].items() if q == y]
        tot[0] += sum(x for x, _ in v); tot[1] += sum(n for _, n in v)
        print(f"  {y} named by the rule best on the other years {b}: {rate(res[b], (y,)):.0%} (later value alone {rate(res['later value', 0], (y,)):.0%})")
    print(f"  held out in all: {tot[0]}/{tot[1]} = {tot[0]/tot[1]:.1%}")
    b = max(res, key=lambda k: rate(res[k], Y))
    X["s"] = rule[b]; X["s0"] = rule["later value", 0]
    for l, c in (("later value alone", "s0"), (f"best {b}", "s")):
        w = []
        for _, g in X.groupby(["y", "t"]):
            n = int(g.kept.sum())
            if 0 < n < len(g):
                top = g.nlargest(n, c)
                w.append((top[~top.kept].age.mean(), g[g.kept & ~g.index.isin(top.index)].age.mean()))
        w = np.array(w); print(f"  {l}: wrongly named players average {np.nanmean(w[:,0]):.1f} years old, the ones really kept instead {np.nanmean(w[:,1]):.1f}")


RULES = ["real", "next season", "later", "both 0.15", "both 0.25", "both 0.5", "both 1"]


def run(a):
    y, X = a
    yd = pickle.load(open(D / "draft_replay.pkl", "rb"))[y]
    P, avg = R.prep(yd)
    kept0 = {q: t for t, q, k, _ in yd["picks"] if k}
    order = [(t, q) for t, q, k, _ in yd["picks"] if not k]
    adp = {q: (yd["adp"].get(q) if (yd["adp"].get(q) or 999) < 135 else 200 - P[q]["espn"]) for q in P}
    byadp = sorted((q for q in P if P[q]["espn"] or P[q]["blend"]), key=lambda q: adp[q])
    out = []
    for t in sorted({t for t, _ in order}):
        mine0 = [q for q, s in kept0.items() if s == t]
        g = X[(X.t == t) & X.k.isin(P)].copy()
        g = g[g.k.isin(mine0) | ~g.k.isin(kept0)]                  # traded away and kept elsewhere: not his to keep
        extra = [q for q in mine0 if q not in set(g.k)]            # came by trade after the season: stays
        n = len(mine0) - len(extra)
        g["now"] = [max(0, P[k]["blend"] - 25) * P[k]["av"] for k in g.k]
        for rule in RULES:
            if rule == "real":
                ks = mine0
            else:
                s = g.now if rule == "next season" else g.fc if rule == "later" else g.now + 3 * float(rule.split()[1]) * g.fc
                ks = extra + list(g.assign(s=s).nlargest(n, "s").k)
            mine, gone = list(ks), ({q for q, s in kept0.items() if s != t} | set(ks))
            rng = np.random.default_rng(int(t))
            for i, (tm, q) in enumerate(order, 1):
                if tm == t:
                    q = R.choose("new+po", P, avg, mine, [x for x in byadp if x not in gone], i, rng)
                    mine.append(q)
                elif q in gone:
                    q = next(x for x in byadp if x not in gone)
                gone.add(q)
            v = R.grade(P, mine)
            fut = sum(sorted((np.mean([KV.get((k, z), 0.) for z in range(y + 1, S.LAST + 1)]) for k in mine), reverse=True)[:5]) if y < S.LAST else np.nan
            out.append(dict(y=y, t=t, rule=rule, season=v[0], title=float(np.dot(v, [1, 5, 17, 25])), later=fut, diff=len(set(ks) - set(mine0))))
    return out


def part_b(X):
    with Pool(2) as p:
        r = pd.DataFrame(sum(p.map(run, [(y, X[X.y == y]) for y in (2025, 2026)]), []))
    b = r[r.rule == "real"].set_index(["y", "t"])
    print("\nB. same draft, other keepers, against the owner's real keepers (24 teams)")
    for k in RULES[1:]:
        q = r[r.rule == k].set_index(["y", "t"])
        d, e = q.season - b.season, q.title - b.title
        ch = q["diff"] > 0
        print(f"  {k:12s} changes {q['diff'].mean():.1f} keepers | season {100*d.sum()/b.season.sum():+.1f}% ({' '.join(f'{100*d[y].sum()/b.season[y].sum():+.1f}' for y in (2025, 2026))}) | title value {100*e.sum()/b.title.sum():+.1f}% | better for {(d[ch] > 0).mean():.0%} of {ch.sum()} | top five a year later (2025 only) {(q.later - b.later).mean():+.1f} on {b.later.mean():.0f}")


if __name__ == "__main__":
    X = load()
    w = sys.argv[1] if len(sys.argv) > 1 else "AB"
    if "A" in w:
        part_a(X)
    if "B" in w:
        part_b(X)
