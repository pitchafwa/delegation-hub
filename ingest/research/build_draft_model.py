"""The "will he last" model for the Draft tab -> dashboard/draft_model.json: appeal weights (draft_pick_model.py) plus each owner's taste for young players, from every draft we have.
The drafts sit in data/draft_tables.json (private, R2): one table per draft of who could be picked, what was known that morning and who went when, plus every owner's past picks.
archive_draft.py adds each new draft by itself and reruns this. --export = rebuild the file from the older sources (2021-2026).
From ingest/:  python research/build_draft_model.py [--grade]     --grade = leave-one-draft-out odds, and the replay of waiting (12 seats x drafts 2022, 2024, 2025)"""
import json
import pickle
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import draft_pick_model as M
import draft_replay_study as DR

sys.stdout.reconfigure(encoding="utf-8")
M.FEATS["deep"] = lambda d: -np.maximum(0, np.log((d.rk + 3) / 60))       # past about 60th in ESPN's projected totals a player falls off the radar faster than the log says
BASE = ["adp", "noadp", "tot", "rook", "deep"]
NB = len(BASE)
NAMES = BASE + ["young", "young_owner"]


def yg(d):
    return np.clip((26 - d.age.fillna(26)) / 6, -1, 1).to_numpy()


TABLES = M.D / "draft_tables.json"
COLS = ["k", "espn", "gp", "adp", "rook", "nba", "age", "slots", "pick", "rk", "apx"]


def load():
    j = json.loads(TABLES.read_text(encoding="utf-8"))
    T = {int(y): pd.DataFrame(t["players"], columns=COLS) for y, t in j["drafts"].items()}
    for d in T.values():
        for c in ("espn", "gp", "adp", "nba", "age", "pick", "rk", "apx"):
            d[c] = pd.to_numeric(d[c])
        d["rook"] = d["rook"].astype(bool)
    seat = {int(y): t["seat"] for y, t in j["drafts"].items()}
    old = pd.DataFrame(j["history"], columns=["year", "team", "rel", "keeper"])
    new = []
    for y, d in T.items():
        if y > old.year.max():
            x = d[d.pick.notna()]
            new.append(pd.DataFrame({"year": y, "team": [seat[y][int(p) - 1] for p in x.pick], "rel": x.age - x.age.mean(), "keeper": False}))
    return T, seat, pd.concat([old, *new])


def export():
    T, seat, h = load_old()
    old = h[h.year <= 2026]
    num = lambda v: None if isinstance(v, float) and v != v else (v.item() if hasattr(v, "item") else v)
    TABLES.write_text(json.dumps({"history": [[num(v) for v in r] for r in old[["year", "team", "rel", "keeper"]].astype(object).values.tolist()],
                                  "drafts": {str(y): {"seat": [int(t) for t in seat[y]], "players": [[num(v) for v in r] for r in d[COLS].astype(object).values.tolist()]} for y, d in T.items()}}), encoding="utf-8")
    print("wrote", TABLES.name, {y: len(d) for y, d in T.items()}, len(old), "past picks")


def load_old():
    T, seat = M.load()
    h = pd.read_csv(M.D / "draft_history_2021_2026.csv")
    ids = {t["abbrev"]: t["id"] for t in M.snap("draft_data")["teams"]}
    ids.update({t["abbrev"]: t["id"] for t in json.load(open(M.R.parent.parent / "dashboard" / "draft_data.json", encoding="utf-8"))["teams"]})
    seat[2027] = [int(ids[t]) for t in seat[2027]]
    h["rel"] = h.age - h.groupby("year").age.transform("mean")
    x = T[2027]
    x = x[x.pick.notna()]
    now = pd.DataFrame({"year": 2027, "team": [seat[2027][int(p) - 1] for p in x.pick], "rel": x.age - x.age.mean(), "keeper": False})
    return T, seat, pd.concat([h[["year", "team", "rel", "keeper"]], now])


def taste(h, before):
    t = h[(h.year < before) & ~h.keeper.astype(bool) & h.rel.notna()].groupby("team").rel.agg(["mean", "size"])
    return ((t["mean"] - t["mean"].mean()) * t["size"] / (t["size"] + 10) / -2).to_dict()       # + = drafts younger than the other owners; short records pulled in


def steps(d, order, ts):
    X, pk, y = M.mat(d, BASE), d.pick.to_numpy(float), yg(d)
    left, S = np.ones(len(d), bool), []
    for n, t in enumerate(order[:110], 1):
        w = np.where(pk == n)[0]
        if len(w):
            S.append((np.c_[X, y, y * ts.get(t, 0.0)][left], int(left[: w[0]].sum())))
            left[w[0]] = False
    return S


def fit(data):
    from scipy.optimize import minimize

    def nll(b):
        L, G = .5 * b @ b, b.copy()
        for S in data:
            for X, j in S:
                u = X @ b
                e = np.exp(u - u.max())
                p = e / e.sum()
                L -= np.log(p[j])
                G -= X[j] - p @ X
        return L, G
    return minimize(nll, np.zeros(len(NAMES)), jac=True, method="L-BFGS-B").x


def simulate(u, y, by, teams, ts, rng, S=300):
    """gone[s, player] after the given teams have picked in turn"""
    gone = np.zeros((S, len(u)), bool)
    a = np.arange(S)
    for t in teams:
        w = u + by * ts.get(t, 0.0) * y - np.log(-np.log(rng.random((S, len(u))) + 1e-12) + 1e-12)
        w[gone] = -1e9
        gone[a, w.argmax(1)] = True
    return gone


def replay(a):
    """phase 1's score with and without planning for the next pick, against real opponents"""
    y, b, ts, d = a
    yd = pickle.load(open(M.D / "draft_replay.pkl", "rb"))[y]
    P, avg = DR.prep(yd)
    kept = [(t, q) for t, q, k, _ in yd["picks"] if k]
    order = [(t, q) for t, q, k, _ in yd["picks"] if not k]
    u, yy, ix = M.mat(d, BASE) @ b[:NB] + b[NB] * yg(d), yg(d), {q: i for i, q in enumerate(d.k)}
    by = sorted(ix, key=lambda q: -u[ix[q]])
    out = {}
    for kind in ("take the best", "plan ahead"):
        rows = []
        for seat in sorted({t for t, _ in order}):
            rng = np.random.default_rng(seat)
            mine, gone = [q for t, q in kept if t == seat], {q for _, q in kept}
            got = 0.0
            for n, (t, q) in enumerate(order, 1):
                if t == seat:
                    sc = scores(P, avg, mine, [x for x in by if x not in gone], n, rng)
                    q = max(sc, key=sc.get)
                    if kind == "plan ahead":
                        nxt = [z for z, _ in order[n:]]
                        i = 0
                        while i < len(nxt) and nxt[i] == seat:
                            i += 1
                        j = i
                        while j < len(nxt) and nxt[j] != seat:
                            j += 1
                        if j < len(nxt):
                            c = np.array([ix[x] for x in by if x not in gone])
                            g = simulate(u[c], yy[c], b[NB + 1], nxt[i:j], ts, rng, 150)
                            names = [by_ for by_ in d.k.to_numpy()[c]]
                            v = np.array([sc.get(x, 0.0) for x in names])
                            q = plan(names, v, g)
                    got += sc[q]
                elif q in gone:
                    q = next(x for x in by if x not in gone)
                gone.add(q)
                if t == seat:
                    mine.append(q)
            rows.append([got] + DR.grade(P, mine))
        out[kind] = np.array(rows)
    return y, out


def plan(names, v, gone):
    """best of: his value now + the best of the rest still there at the next pick"""
    o = np.argsort(-v)[:60]
    w = np.where(gone[:, o], 0.0, v[o])                       # sorted best first
    first = (w > 0).argmax(1)
    s = np.arange(len(w))
    top = w[s, first]
    w2 = w.copy()
    w2[s, first] = 0
    second = w2.max(1)
    tot = [v[k] + np.where(first == i, second, top).mean() for i, k in enumerate(o[:40])]
    return names[o[int(np.argmax(tot))]]


def scores(P, avg, mine, pool, n, rng):
    v = lambda q: max(0, P[q]["blend"] - DR.R0) * DR.sched(P[q], avg, 1, DR.KEEP(n))
    vm = [(v(q), P[q]["ss"], P[q]["av_e"]) for q in mine]
    nights = []
    for u in rng.random((DR.NIGHTS, len(vm))):
        it = sorted([(a, s) for (a, s, pl), x in zip(vm, u) if x < .5 * pl], key=lambda z: -z[0])
        nights.append((DR.match(it), it))
    bars, out = {}, {}
    for q in sorted(pool, key=lambda q: -v(q) * P[q]["av_e"])[:70]:
        ss = P[q]["ss"]
        if ss not in bars:
            bars[ss] = np.array([DR.bar(m, it, ss) for m, it in nights])
        out[q] = 73 * P[q]["av_e"] * float(np.maximum(0, v(q) - bars[ss]).mean())
    return out


if __name__ == "__main__":
    T, seat, h = load()
    data = {y: steps(T[y], seat[y], taste(h, y)) for y in T}
    if "--grade" in sys.argv:
        B = {y: fit([data[z] for z in data if z != y]) for y in data}
        br = lambda r: np.mean((r[:, 0] - r[:, 1]) ** 2)
        R = {}
        for y, d in T.items():
            u, z, ts, rng = M.mat(d, BASE) @ B[y][:NB] + B[y][NB] * yg(d), yg(d), taste(h, y), np.random.default_rng(1)
            r = []
            for t, g, left, show, pk in M.points(d):
                p = dict(zip(left, 1 - simulate(u[left], z[left], B[y][NB + 1], seat[y][t: t + g], ts, rng).mean(0)))
                r += [(p[j], float(pk[j] > t + g), g, d.rook[j]) for j in show]
            R[y] = np.array(r, float)
        a = np.concatenate(list(R.values()))
        print(f"final odds, drafts left out {list(T)}: squared error {np.mean([br(r) for r in R.values()]):.4f}  " + " ".join(f"{br(r):.3f}" for r in R.values()) + "  by gap " + " ".join(f"{br(a[a[:,2]==g]):.3f}" for g in (5, 11, 17, 23)))
        print("said -> really there:", "  ".join(f"{a[m,0].mean()*100:.0f}->{a[m,1].mean()*100:.0f} ({m.sum()})" for lo in np.arange(0, 1, .1) for m in [(a[:, 0] >= lo) & (a[:, 0] < lo + .1 + (lo > .89))]))
        for y, d in T.items():
            u = M.mat(d, BASE) @ B[y][:NB] + B[y][NB] * yg(d)
            m = d.pick <= 60
            print("  expected order", y, "median miss, picks 1-60:", float(np.median(np.abs(pd.Series(-u).rank()[m] - d.pick[m]))), "| page", float(np.median(np.abs(d.page.rank()[m] - d.pick[m]))))
        w = np.array([0, 1, 5, 17, 25])
        with Pool(3) as p:
            for y, o in p.map(replay, [(y, B[y], taste(h, y), T[y]) for y in (2022, 2024, 2025)]):
                x, z = o["take the best"], o["plan ahead"]
                print(f"  planning ahead, draft {y}: our own estimate {100*(z[:,0].mean()/x[:,0].mean()-1):+.1f}% (better for {np.mean(z[:,0]>x[:,0]):.0%}) | real season {100*(z[:,1].mean()/x[:,1].mean()-1):+.1f}%, title value {100*((z@w).mean()/(x@w).mean()-1):+.1f}% (better for {np.mean(z@w>x@w):.0%})")
    b = fit(list(data.values()))
    ts = taste(h, max(T) + 1)
    print("weights", dict(zip(NAMES, b.round(3))), "\nowners, + = drafts younger:", {k: round(v, 2) for k, v in sorted(ts.items(), key=lambda z: -z[1])})
    (M.R.parent.parent / "dashboard" / "draft_model.json").write_text(json.dumps({"w": dict(zip(NAMES, [round(float(x), 4) for x in b])), "young": {str(int(k)): round(float(v), 3) for k, v in ts.items()}, "drafts": [int(y) - 1 for y in T]}), encoding="utf-8")
