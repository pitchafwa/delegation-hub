"""Does the rebuilt draft score pick better teams than the old one? Replays the drafts of seasons 2022-2026: one seat at a time (12 seats x 5 drafts) is drafted by a score that knows only
draft-day facts, everyone else picks as they really did (or the next man by ESPN order when he is gone). The teams are then graded on the real games: daily lineups by slot, the 40-start cap,
points over a streamer, playoff weeks separately.  This season only: the keeper half of the score is the same for all and left out.
From ingest/ (after draft_replay_data.py):  python research/draft_replay_study.py [--check]"""
import pickle
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
D = Path(__file__).resolve().parent / "data"
SL = ["PG", "SG", "SF", "PF", "C", "G", "F", "UT", "UT", "UT"]
R0 = 25.0                                  # a streamer's points a game
W = {20: 5.0, 21: 17.0, 22: 25.0}          # a playoff-week point vs a regular-season point in title odds (this season's preseason-to-November readings)
KEEP = lambda n: .78 if n <= 24 else (.65 if n <= 48 else (.53 if n <= 72 else .34))    # share of players drafted there still on that team in the fantasy playoffs (2024-26)
NIGHTS = 48
LEAK = {2023}                              # ESPN's stored projection for 2022-23 misses by 2.9 when every other year misses by 5-6: updated during that season, so it is left out of the averages


def slotset(p):
    return frozenset(i for i, s in enumerate(SL) if s == "UT" or s in p["slots"])


def prep(yd):
    P = yd["players"]
    tg = yd["team_games"]
    avg = {w: np.mean([v.get(w, 0) for v in tg.values()]) for w in range(-3, 23)}
    for n, p in P.items():
        e, d = p["espn"] or np.nan, p["delco"]
        p["ss"] = slotset(p)
        p["egp"] = p["egp"] or 65
        p["blend"] = float(np.nanmean([e, d])) if (e == e or d == d) else 0.0
        p["espn"] = e if e == e else 0.0
        p["g"] = tg.get(p["team"]) or avg
        a_e = min(1, p["egp"] / 82)
        hist = [x / 82 for x, ok in ((p["g1"], p["g1"] > 0), (p["g2"], p["g2"] > 0)) if ok]
        p["av"] = min(.95, .5 * a_e + .5 * np.mean(hist)) if hist else a_e
        p["av_e"] = a_e
        f = [v for _, w, v in p["games"] if w <= 22]
        p["real"] = float(np.mean(f)) if f else 0.0
    return P, avg


def sched(p, avg, scale, r):
    """his team's title-weighted games against an average team's (playoff weeks count as far as he is still likely to be here)"""
    t = lambda g: sum(g.get(w, 0) for w in range(1, 20)) + scale * r * sum(W[w] * g.get(w, 0) for w in W)
    return t(p["g"]) / t(avg)


def match(items):
    """items: [(value, slotset)] best first -> slot -> item (max value matching)"""
    m = {}

    def go(i, seen):
        for s in items[i][1]:
            if s in seen:
                continue
            seen.add(s)
            if s not in m or go(m[s], seen):
                m[s] = i
                return True
        return False

    for i in range(len(items)):
        go(i, set())
    return m


def bar(m, items, ss):
    """value a newcomer with slots ss has to beat in this lineup (0 = an open slot)"""
    seen, todo, lo = set(), list(ss), 1e9
    while todo:
        s = todo.pop()
        if s in seen:
            continue
        seen.add(s)
        if s not in m:
            return 0.0
        v, z = items[m[s]]
        lo = min(lo, v)
        todo += [x for x in z if x not in seen]
    return lo


def old_value(pl):
    pl = sorted(pl + [(21.0, frozenset(range(10)))] * (13 - len(pl)), key=lambda x: -x[0])
    m = match(pl)
    on = set(m.values())
    return sum(pl[i][0] for i in on) + .2 * sum([x[0] for i, x in enumerate(pl) if i not in on][:3])


def choose(kind, P, avg, mine, pool, n, rng):
    if kind.startswith("old"):
        lv = "blend" if "blend" in kind else "espn"
        f = lambda q: (P[q][lv] * P[q]["av_e"], P[q]["ss"])
        base = [f(q) for q in mine]
        c = sorted(pool, key=lambda q: -f(q)[0])[:45]
        return max(c, key=lambda q: old_value(base + [f(q)]))
    scale = 0 if "+po" not in kind else (.5 if "half" in kind else 1)
    lv, av = ("espn" if "ESPN level" in kind else "blend"), ("av_e" if "ESPN games" in kind else "av")
    r = 1 if "no disc" in kind else KEEP(n)
    v = lambda q: max(0, P[q][lv] - R0) * sched(P[q], avg, scale, r)
    vm = [(v(q), P[q]["ss"], P[q][av]) for q in mine]
    nights = []
    for u in rng.random((NIGHTS, len(vm))):
        it = sorted([(a, s) for (a, s, pl), x in zip(vm, u) if x < .5 * pl], key=lambda z: -z[0])
        nights.append((match(it), it))
    c = sorted(pool, key=lambda q: -v(q) * P[q][av])[:45]
    bars, best, bv = {}, None, -1
    for q in c:
        ss, x = P[q]["ss"], v(q)
        if ss not in bars:
            bars[ss] = [bar(m, it, ss) for m, it in nights]
        s = P[q][av] * np.mean([max(0, x - b) for b in bars[ss]])
        if s > bv:
            best, bv = q, s
    return best


def grade(P, roster):
    """real points over a streamer: regular season, week 20, 21, 22"""
    days = {}
    for q in roster:
        p = P[q]
        if p["real"] <= R0:
            continue
        for d, w, f in p["games"]:
            if 1 <= w <= 22:
                days.setdefault((w, d), []).append((p["real"], p["ss"], f))
    wk = {}
    for (w, d), l in days.items():
        l.sort(key=lambda z: -z[0])
        wk.setdefault(w, []).extend(l[i][2] - R0 for i in match([(a, s) for a, s, _ in l]).values())
    t = {w: sum(v) * min(1, 40 / len(v)) for w, v in wk.items()}
    return [sum(v for w, v in t.items() if w < 20)] + [t.get(w, 0.0) for w in (20, 21, 22)]


KINDS = ["real", "old", "old, blend", "new", "new+po half", "new+po", "new+po, no discount", "new+po, ESPN level", "new+po, ESPN games"]


def run(y):
    yd = pickle.load(open(D / "draft_replay.pkl", "rb"))[y]
    P, avg = prep(yd)
    kept = [(t, q) for t, q, k, _ in yd["picks"] if k]
    order = [(t, q) for t, q, k, _ in yd["picks"] if not k]
    adp = {q: (yd["adp"].get(q) if (yd["adp"].get(q) or 999) < 135 else 200 - P[q]["espn"]) for q in P}
    byadp = sorted((q for q in P if P[q]["espn"] or P[q]["blend"]), key=lambda q: adp[q])
    out = {}
    for kind in KINDS:
        rows = []
        for seat in sorted({t for t, _ in order}):
            rng = np.random.default_rng(seat)
            mine, gone = [q for t, q in kept if t == seat], {q for _, q in kept}
            for n, (t, q) in enumerate(order, 1):
                if t == seat and kind != "real":
                    q = choose(kind, P, avg, mine, [x for x in byadp if x not in gone], n, rng)
                elif q in gone:
                    q = next(x for x in byadp if x not in gone)
                gone.add(q)
                if t == seat:
                    mine.append(q)
            rows.append(grade(P, mine))
        out[kind] = np.array(rows)
    return y, out


def check():
    """which preseason number and which games estimate was closest, for players drafted here"""
    yds = pickle.load(open(D / "draft_replay.pkl", "rb"))
    X = []
    for y, yd in yds.items():
        P, _ = prep(yd)
        for _, q, _, rk in yd["picks"]:
            p = P[q]
            n = sum(1 for _, w, _ in p["games"] if w <= 22)
            if p["espn"] and p["delco"] == p["delco"] and n >= 15 and not rk:
                X.append((y, p["espn"], p["delco"], p["real"], p["av_e"], p["av"], n / max(1, sum(v for w, v in p["g"].items() if 1 <= w <= 22))))
    X = np.array(X, float)
    print(f"{len(X)} drafted players, average miss in points a game:")
    for a in (0, .25, .5, .75, 1):
        z = a * X[:, 2] + (1 - a) * X[:, 1]
        print(f"  DELCO {a:.0%} / ESPN {1-a:.0%}: {np.abs(z - X[:, 3]).mean():.2f}  by draft " + " ".join(f"{np.abs(z - X[:, 3])[X[:, 0] == y].mean():.2f}" for y in yds) + f"  (runs {np.mean(z - X[:, 3]):+.1f} high)")
    print(f"share of games played, average miss: ESPN {np.abs(X[:,4]-X[:,6]).mean():.3f}, with his last two seasons {np.abs(X[:,5]-X[:,6]).mean():.3f}")


if __name__ == "__main__":
    check()
    if "--check" not in sys.argv:
        with Pool(5) as p:
            res = dict(p.map(run, range(2022, 2027)))
        w = np.array([1, 5, 17, 25])
        ys = [y for y in res if y not in LEAK]
        print("\nreal points over a streamer per redrafted team, against the old score; 'title value' weighs weeks 20 / 21 / 22 at 5 / 17 / 25.  Average of drafts " + " ".join(str(y) for y in ys) + " (then each draft, 2023 last)")
        for k in KINDS:
            d = {y: res[y][k] - res[y]["old"] for y in res}
            f = lambda v: [100 * (d[y] @ v).mean() / (res[y]["old"] @ v).mean() for y in ys + sorted(LEAK)]
            a, b, c = f(np.array([1, 0, 0, 0])), f(w), f(np.array([0, 1, 1, 1]))
            n = len(ys)
            win = np.mean(np.concatenate([d[y] @ w for y in ys]) > 0)
            print(f"{k:22s} season {np.mean(a[:n]):+5.1f}% ({' '.join(f'{x:+.0f}' for x in a)})   playoff weeks {np.mean(c[:n]):+5.1f}%   title value {np.mean(b[:n]):+5.1f}% ({' '.join(f'{x:+.0f}' for x in b)})   better title value for {win:.0%} of seats")
