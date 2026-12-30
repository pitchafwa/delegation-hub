"""How this league picks: chance of each remaining player going next = exp(his appeal) over everyone left (Plackett-Luce), fitted on real picks. Because appeal does not depend on who is
picking, a whole stretch of picks can be simulated by adding one random number to each player and sorting. Graded leave-one-draft-out on seasons 2022-2027 (2027 = October 2026; the October 2025
draft is out: ESPN kept no draft positions for it, and so is October 2022: its projections were redone mid-season) against the page's method of 2026-10-04.   From ingest/ (after draft_replay_data.py):  python research/draft_pick_model.py"""
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

R = Path(__file__).resolve().parent
sys.path.insert(0, str(R))
from draft_replay_data import key

D = R / "data"
sys.stdout.reconfigure(encoding="utf-8")
SNAP = "a973012c6"                         # draft morning, October 2026


def snap(f):
    import subprocess
    return json.loads(subprocess.run(["git", "show", f"{SNAP}:dashboard/{f}.json"], capture_output=True, cwd=R).stdout)


def load():
    """season -> table of players who could be drafted (not kept): what was known, and his real pick (nan = undrafted); plus who picked"""
    old = pickle.load(open(D / "draft_replay.pkl", "rb"))
    ln = pd.read_csv(D / "college_to_nba_links.csv", encoding="latin1")
    nba = {(key(n), int(y)): p for n, y, p in zip(ln.college_player, ln.real_draft_year, ln.real_draft_number) if y == y and p == p}
    h = pd.read_csv(D / "draft_history_2021_2026.csv")
    out, seat = {}, {}
    a = pd.read_csv(D / "kalman_input.csv", usecols=["PLAYER_NAME", "SEASON", "AGE"]).drop_duplicates(["PLAYER_NAME", "SEASON"])      # ages for everyone, not just the drafted
    a["b"] = a.SEASON.str[:4].astype(int) - a.AGE
    born = a.assign(k=a.PLAYER_NAME.map(key)).groupby("k").b.median()
    cost = {(int(y), k): n for y, k, n in zip(h.year, h.key, h.n)}
    for y, yd in old.items():
        pk = {q: i for i, q in enumerate([q for _, q, k, _ in yd["picks"] if not k], 1)}
        kept = {q for _, q, k, _ in yd["picks"] if k}
        rk = {q for _, q, _, r in yd["picks"] if r}
        rows = [dict(k=q, espn=p["espn"], gp=p["egp"], adp=yd["adp"].get(q) if (p.get("adp") or 999) >= 135 else p["adp"], last=None, rook=(q, y - 1) in nba and p["g1"] == 0 or q in rk, nba=nba.get((q, y - 1)), g1=p["g1"], pick=pk.get(q), cost=cost.get((y - 1, q)),
                     age=y - 1 - born.get(q, np.nan), slots=p["slots"]) for q, p in yd["players"].items() if q not in kept]
        out[y], seat[y] = pd.DataFrame(rows), [t for t, _, k, _ in yd["picks"] if not k]
    hub = {key(p["player"]): p for p in snap("hub_data")["players"]}
    dd = snap("draft_data")
    real = json.load(open(D / "draft_2027.json", encoding="utf-8"))
    kept = {p["pid"] for p in real if p["keeper"]}
    pk = {p["pid"]: i for i, p in enumerate([p for p in real if not p["keeper"]], 1)}
    rows = []
    for i, e in dd["players"].items():
        if int(i) in kept:
            continue
        q = hub.get(key(e["name"])) or {}
        rows.append(dict(k=key(e["name"]), espn=e.get("avg"), gp=e.get("gp"), adp=q.get("adp"), rook=q.get("kind") == "prospect" and q.get("pick") is not None, nba=q.get("pick"), g1=0, pick=pk.get(int(i)), cost=cost.get((2026, key(e["name"]))),
                         age=2026 - born.get(key(e["name"]), 2026 - (q.get("age") or np.nan)), slots=e.get("slots") or []))
    out[2027], seat[2027] = pd.DataFrame(rows), [p["team"] for p in real if not p["keeper"]]
    del out[2026], out[2023]               # October 2025: ESPN kept no draft positions. 2022-23: its stored projections were redone mid-season (about 40 games each)
    return {y: finish(d) for y, d in out.items()}, seat


def finish(d):
    """the columns the features read, and only players who could go; d = the players not kept"""
    if True:
        d["espn"] = pd.to_numeric(d.espn).fillna(0.0)
        d["tot"] = d.espn * pd.to_numeric(d.gp).fillna(60)
        d["rk"] = d.tot.rank(ascending=False)
        d["rk0"] = d.espn.rank(ascending=False)
        d["adp"] = pd.to_numeric(d.adp).where(lambda s: s < 135)
        d["nba"] = pd.to_numeric(d.nba)
        d["cost"] = pd.to_numeric(d.cost)
        d["age"] = pd.to_numeric(d.age)
        d = d[(d.rk <= 260) | d.pick.notna() | (d.rook & (d.nba <= 40))].reset_index(drop=True)
        # the page's price (leagueKeys)
        f = d[d.adp.notna() & ~d.rook]
        b, a = np.polyfit(np.log(f.rk), np.log(f.adp), 1)
        px = d.adp.fillna(np.exp(a + b * np.log(d.rk))).where(~(d.rook & d.nba.notna()))
        v = px.rank()
        rc = np.exp(1.215 + 1.157 * np.log(d.nba)).where(d.rook)
        d["page"] = rc.fillna(v + [np.sum(rc <= i) for i in v])
        d["apx"] = d.adp.fillna(np.exp(a + b * np.log(d.rk)))
        return d


FEATS = {
    "adp": lambda d: -np.log(d.apx + 3), "noadp": lambda d: d.adp.isna() * 1.0, "tot": lambda d: -np.log(d.rk + 3), "ppg": lambda d: -np.log(d.rk0 + 3), "rook": lambda d: d.rook * 1.0,
    "nba": lambda d: np.where(d.rook, -np.log(d.nba.fillna(25) + 1), 0.0), "nocost": lambda d: d.cost.isna() * 1.0, "cost": lambda d: np.where(d.cost.notna(), -np.log(d.cost.fillna(150) + 6), -np.log(130.0)),
    "young": lambda d: ((d.age <= 23) & ~d.rook) * 1.0, "old": lambda d: (d.age >= 33) * 1.0, "page": lambda d: -np.log(d.page + 3)}


def mat(d, fs):
    return np.column_stack([np.asarray(FEATS[f](d), float) for f in fs])


def fit(ds, fs, ridge=1.0, upto=110):
    P = []
    for d in ds:
        X, pk = mat(d, fs), d.pick.to_numpy(float)
        o = np.argsort(np.where(np.isnan(pk), 1e9, pk), kind="stable")
        P.append((X[o], int(min(upto, np.nansum(pk > 0)))))

    def nll(b):
        L, G = ridge * .5 * b @ b, ridge * b
        for X, n in P:
            u = X @ b
            m = u.max()
            e = np.exp(u - m)
            S = np.cumsum(e[::-1])[::-1]
            SX = np.cumsum((e[:, None] * X)[::-1], 0)[::-1]
            L -= np.sum(u[:n] - m - np.log(S[:n]))
            G = G - np.sum(X[:n] - SX[:n] / S[:n, None], 0)
        return L, G
    return minimize(nll, np.zeros(len(fs)), jac=True, method="L-BFGS-B").x


def points(d, step=3, gaps=(5, 11, 17, 23)):
    """moments to grade: after pick t, the players a reader would look at (by the page's own order), with whether each was really there g picks later"""
    pk = np.where(d.pick.isna(), 1e9, d.pick)
    n = int(np.isfinite(d.pick).sum())
    base = d.page.to_numpy()
    for t in range(0, min(n, 110) - 5, step):
        left = np.where(pk > t)[0]
        left = left[np.argsort(base[left], kind="stable")]
        for g in gaps:
            if t + g <= n:
                yield t, g, left, left[: g + 20], pk


def grade(d, fn, rng):
    r = []
    for t, g, left, show, pk in points(d):
        p = fn(d, left, g, rng)
        r += [(p[j], float(pk[j] > t + g), g, d.rook[j]) for j in show]
    return np.array(r, float)


def pl_avail(u, S=400):
    def f(d, left, g, rng):
        w = u[left] - np.log(-np.log(rng.random((S, len(left))) + 1e-12) + 1e-12)
        gone = np.zeros(len(left))
        np.add.at(gone, np.argpartition(-w, g - 1, 1)[:, :g].ravel(), 1)
        return dict(zip(left, 1 - gone / S))
    return f


def page_avail(d, left, g, rng, S=150):
    idx = left[: g + 60]
    gone = np.zeros((S, len(idx)), bool)
    for _ in range(g):
        seen = np.cumsum(~gone, 1)
        u = np.where(gone | (seen > 40), -1e9, -seen - np.log(-np.log(rng.random(gone.shape) + 1e-12) + 1e-12) * (4 + .25 * seen))
        gone[np.arange(S), u.argmax(1)] = True
    p = dict.fromkeys(left, 1.0)
    p.update(zip(idx, 1 - gone.mean(0)))
    return p


SETS = {"page order, new noise": ["page"], "ADP": ["adp", "noadp", "rook", "nba"], "ADP + ESPN total": ["adp", "noadp", "tot", "rook", "nba"], "ADP + ESPN total + average": ["adp", "noadp", "tot", "ppg", "rook", "nba"],
        "+ his cost here last year": ["adp", "noadp", "tot", "ppg", "rook", "nba", "cost", "nocost"], "+ young / old": ["adp", "noadp", "tot", "ppg", "rook", "nba", "cost", "nocost", "young", "old"]}
if __name__ == "__main__":
    T, _ = load()
    ys = sorted(T)
    br = lambda r: np.mean((r[:, 0] - r[:, 1]) ** 2)
    ll = lambda r: -np.mean(np.log(np.clip(np.where(r[:, 1] == 1, r[:, 0], 1 - r[:, 0]), .005, 1)))
    res = {"page today": {y: grade(T[y], page_avail, np.random.default_rng(1)) for y in ys}}
    for nm, fs in SETS.items():
        res[nm] = {}
        for y in ys:
            b = fit([T[z] for z in ys if z != y], fs)
            res[nm][y] = grade(T[y], pl_avail(mat(T[y], fs) @ b), np.random.default_rng(1))
    print(f"graded leave-one-draft-out, drafts {ys}; squared error (lower is better), then each draft")
    for nm, r in res.items():
        a = np.concatenate(list(r.values()))
        print(f"{nm:30s} {np.mean([br(x) for x in r.values()]):.4f}  log loss {ll(a):.3f}  " + " ".join(f"{br(x):.3f}" for x in r.values()) + "  by gap " + " ".join(f"{br(a[a[:,2]==g]):.3f}" for g in (5, 11, 17, 23)) + f"  rookies {br(a[a[:,3]==1]):.3f}")
    for nm in ("page today", list(SETS)[3], list(SETS)[4]):
        a = np.concatenate(list(res[nm].values()))
        print(nm, "said -> really there:", "  ".join(f"{a[m,0].mean()*100:.0f}->{a[m,1].mean()*100:.0f} ({m.sum()})" for lo in np.arange(0, 1, .1) for m in [(a[:, 0] >= lo) & (a[:, 0] < lo + .1 + (lo > .89))] if m.sum() > 20))
    for nm in list(SETS)[2:]:
        print(nm, dict(zip(SETS[nm], fit(list(T.values()), SETS[nm]).round(2))))
