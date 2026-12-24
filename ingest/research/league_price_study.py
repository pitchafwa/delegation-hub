"""Should the league price come from the price range? (2026-12-24, Tommy: rebuild "league price" on the "priced like" numbers.) Every past offer with a known answer
(price_evidence_study.py), priced three ways on what was known that day: the old formula, the middle of the range minus replacement, and the range's ORDER of players on the
old formula's scale. Past ESPN projections are not saved, so the past range has five views (old formula, average, last 10, ESPN draft position, our draft cost).
Run from ingest/:  .venv/Scripts/python research/league_price_study.py"""
import contextlib
import io
import sys

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
import price_range as PR  # noqa: E402

with contextlib.redirect_stdout(io.StringIO()):
    sys.stdout.reconfigure = lambda **k: None
    import price_evidence_study as E

SW = [1, .5, .3, .2]
side = lambda v: sum(x * SW[min(i, 3)] for i, x in enumerate(sorted(v, reverse=True)))
rows = []
for y in (2024, 2025, 2026, 2027):
    T = E.json.load(open(E.D / f"league_transactions_{y}.json"))
    days = E.json.load(open(E.D / f"league_days_{y}.json"))
    name, pts = {}, E.defaultdict(list)
    for d, recs in days.items():
        for r in recs:
            for e in r["e"]:
                name[e[0]] = e[1]
                if e[3] and e[4] is not None:
                    pts[e[0]].append((int(d), e[4]))
    pick = {i["playerId"]: 1 if i.get("isKeeper") else (i.get("overallPickNumber") or 0) for t in T if t["type"] == "DRAFT" for i in t["items"] if i.get("playerId", 0) > 0}
    ids = list(name)
    k = {p: E.key(name[p]) for p in ids}
    cache = {}

    def prices(day):
        if day in cache:
            return cache[day]
        f = []
        for p in ids:
            s = [v for d, v in pts[p] if d < day]
            pr = E.prior.get((k[p], y - 1))
            if len(s) < 5 and pr is None:
                continue
            a = E.age.get((k[p], y), E.age.get((k[p], y - 1), 26) + 1 if (k[p], y - 1) in E.age else None)
            avg = float(np.mean(s)) if len(s) >= 5 else pr
            f.append((p, avg, float(np.mean(s[-10:])) if len(s) >= 5 else pr, E.adp.get((k[p], y)), pick.get(p), a is not None and a <= 25, .5 * avg + .5 * (pr if pr is not None else avg)))
        F = pd.DataFrame(f, columns=["p", "avg", "l10", "adp", "pick", "yng", "true"])
        dr = F.pick.map(lambda n: max(0, 150 - n) / 150 * 35 if n and n == n else 0.0)
        F["old"] = (.5 * (F.avg - 25).clip(lower=0) + .5 * dr) * (1 + .25 * F.yng)
        s = PR.signals(F.old, F.avg, F.avg, F.l10, F.adp, F.pick.fillna(0).astype(int))
        V = np.sort(np.column_stack([PR.curve(s[c], F.true) for c in ("league", "avg", "l10", "adp", "draft")]), axis=1)
        F["mid"] = V[:, 1:4].mean(1)
        for lab, yb in (("range", 0), ("range+youth", .25)):
            F[lab] = (F.mid - 25).clip(lower=0) * (1 + yb * F.yng)
            o = ((F.mid - 10).clip(lower=0) * (1 + yb * F.yng)).rank(method="first").astype(int) - 1
            F[lab + ", old scale"] = np.sort(F.old.to_numpy())[o]
        cache[day] = F.set_index("p")
        return cache[day]
    for o in [o for o in E.OFF if o["y"] == y]:
        F = prices(o["day"])
        r = {"y": y, "fate": o["fate"], "by": o["by"], "n": (len(o["recv"]), len(o["sent"]))}
        for c in COLS if (COLS := ["old", "range", "range+youth", "range, old scale", "range+youth, old scale"]) else ():
            g = lambda l: side([F[c].get(p, 0.0) for p in l])
            r[c] = np.log((g(o["recv"]) + 2) / (g(o["sent"]) + 2))
        rows.append(r)
X = pd.DataFrame(rows)
yes, no, oth = X.fate == "yes", X.fate == "no", X.by != 12
print(f"offers {len(X)}, yes {yes.sum()}, no {no.sum()}")
rng = np.random.default_rng(1)
auc = lambda a, c: np.mean((a[:, None] > c) + .5 * (a[:, None] == c))
base = X["old"].to_numpy()
for c in COLS:
    v = X[c].to_numpy(); a, n = v[yes], v[no]
    bs = []
    for _ in range(2000):
        i, j = rng.integers(0, len(a), len(a)), rng.integers(0, len(n), len(n))
        bs.append(auc(a[i], n[j]) - auc(base[yes][i], base[no][j]))
    print(f"{c:24} yes over no {auc(a, n):.2f} (vs old {np.mean(bs):+.2f} [{np.percentile(bs, 5):+.2f}, {np.percentile(bs, 95):+.2f}]) | accepted: mismatch {np.median(np.abs(a)):.2f} | called short (<1.0): yes {np.mean(a < 0):.0%}, no {np.mean(n < 0):.0%} | "
          f"called likely (1.15+): yes {np.mean(a >= np.log(1.15)):.0%}, no {np.mean(n >= np.log(1.15)):.0%} | others ask for more than they give {np.mean(v[oth] < 0):.0%}")
