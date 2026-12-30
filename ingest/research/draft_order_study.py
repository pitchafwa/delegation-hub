"""How well did the Draft tab's expected pick order / "still available" odds do in the real October 2026 draft (never used to fit it), and do the "priced like"
views (ESPN projection, last season's average, last 10, ESPN ADP, our own past draft cost) order this league's drafts better?  Report only.

A: Oct 2026 draft, out of sample. Inputs are the files as committed the morning of the draft (commit a973012c6).
B: drafts 2022-2026 (season ids), leave one draft out: ESPN ADP alone vs ADP + last season's average + what he cost here last time + age.
  python research/draft_order_study.py     (from ingest/)
"""
import json
import re
import subprocess
import sys
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
R = Path(__file__).resolve().parent
rng = np.random.default_rng(5)
SNAP = "a973012c6"


def nn(s):
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode()
    s = re.sub(r"\b(jr|sr|ii|iii|iv)\b\.?", "", s, flags=re.I).lower()
    return re.sub(r"\s+", " ", re.sub(r"[^a-z ]", "", s)).strip()


def snap(f):
    return json.loads(subprocess.run(["git", "show", f"{SNAP}:dashboard/{f}.json"], capture_output=True, cwd=R).stdout)


def avail(price, order, gaps=(6, 12, 22), step=3, c0=4.0, c1=0.25, S=200):
    """price: smaller = earlier; order: real pick position. Returns arrays (said, was there, price rank among those left)."""
    out = []
    n = len(price)
    for t in range(0, n - 25, step):
        left = np.where(order > t)[0]
        left = left[np.argsort(price[left], kind="stable")]
        for gap in gaps:
            if t + gap >= n:
                continue
            idx = left[: gap + 60]
            gone = np.zeros((S, len(idx)), bool)
            for _ in range(gap):
                seen = np.cumsum(~gone, 1)
                g = -np.log(-np.log(rng.random(gone.shape) + 1e-12) + 1e-12)
                u = np.where(gone | (seen > 40), -1e9, -seen + g * (c0 + c1 * seen))
                gone[np.arange(S), u.argmax(1)] = True
            p = 1 - gone.mean(0)
            for r, (j, q) in enumerate(zip(idx, p)):
                if r < gap + 25:                                      # players who could plausibly go
                    out.append((q, float(order[j] > t + gap), r, gap))
    return np.array(out)


def report(name, price, order, **kw):
    ok = np.isfinite(price)
    price = np.where(ok, price, 1e6 + np.arange(len(price)))
    a = avail(price, order, **kw)
    top = order <= 60
    rk = pd.Series(price).rank().to_numpy()
    sp = pd.Series(price[top]).corr(pd.Series(order[top]), method="spearman")
    miss = np.median(np.abs(rk[top] - order[top]))
    b = [np.mean((a[a[:, 3] == g, 0] - a[a[:, 3] == g, 1]) ** 2) for g in (6, 12, 22)]
    print(f"{name:52s} rank match (top 60) {sp:.2f}  median miss {miss:4.1f} picks  odds error {np.mean((a[:,0]-a[:,1])**2):.4f}  by gap " + " ".join(f"{x:.3f}" for x in b))
    return a, np.mean((a[:, 0] - a[:, 1]) ** 2)


# ---------------------------------------------------------------- A
hub = {nn(p["player"]): p for p in snap("hub_data")["players"]}
dd = snap("draft_data")
red = {p["id"]: p for p in snap("redraft_data")["players"]}
real = json.load(open(R / "data" / "draft_2027.json", encoding="utf-8"))
kept = {p["pid"] for p in real if p["keeper"]}
picks = [p for p in real if not p["keeper"]]
rows = []
for i, p in enumerate(picks, 1):
    e = dd["players"].get(str(p["pid"])) or {}
    h = hub.get(nn(p["name"])) or {}
    r = red.get(p["pid"]) or {}
    rows.append(dict(name=p["name"], pick=i, team=p["team"], espn=e.get("avg"), rk=e.get("redraft_rank"), adp=h.get("adp"), rook=h.get("kind") == "prospect" and h.get("pick") is not None,
                     nba=h.get("pick"), ours=h.get("year0_ppg"), last=r.get("s_avg") or h.get("fpg_last"), l10=r.get("l10"), age=h.get("age"),
                     asset=(h.get("asset_k") or [0] * 6)[5], slots=e.get("slots") or []))
x = pd.DataFrame(rows)


def page_price(x):
    """leagueKeys() of index.html"""
    allp = [(v["redraft_rank"], (hub.get(nn(v["name"])) or {}).get("adp")) for k, v in dd["players"].items() if int(k) not in kept and v.get("redraft_rank")]
    f = np.array([(a, b) for a, b in allp if b and b < 135], float)
    b, a = np.polyfit(np.log(f[:, 0]), np.log(f[:, 1]), 1)
    px = np.where(x.adp.notna() & (x.adp < 135), x.adp, np.exp(a + b * np.log(x.rk.astype(float))))
    vet = pd.Series(np.where(x.rook, np.nan, px))
    rc = pd.Series(np.where(x.rook, np.exp(1.215 + 1.157 * np.log(x.nba.astype(float).clip(lower=1))), np.nan))
    v = vet.rank()
    return np.where(x.rook, rc, v + v.map(lambda i: (rc <= i).sum() if i == i else np.nan)).astype(float)


o = x.pick.to_numpy(float)
page = page_price(x)
rank = lambda s, asc=False: pd.Series(s).astype(float).rank(ascending=asc, na_option="keep").to_numpy()
V = {"adp": page, "espn": rank(x.espn), "last": rank(x["last"]), "l10": rank(x.l10), "delco": rank(x.ours), "total": rank(x.rk, True)}
geo = lambda ks: np.exp(np.nanmean(np.log(np.array([V[k] for k in ks])), 0))
print(f"A. OCTOBER 2026 DRAFT, {len(x)} picks ({int(x.rook.sum())} rookies; ESPN ADP under 135 for {int((x.adp < 135).sum())})")
base, _ = report("page on draft night", page, o)
report("page, tighter noise (2.5 + .15)", page, o, c0=2.5, c1=.15)
report("page, tighter noise (1.5 + .12, the first version)", page, o, c0=1.5, c1=.12)
report("ESPN projected points a game", V["espn"], o)
report("last season's average", V["last"], o)
report("DELCO preseason", V["delco"], o)
report("page + ESPN projection", geo(["adp", "espn"]), o)
report("page + ESPN projection + last season", geo(["adp", "espn", "last"]), o)
report("page + ESPN projection, tighter noise (2.5 + .15)", geo(["adp", "espn"]), o, c0=2.5, c1=.15)
report("four views: page, ESPN, last season, last 10", geo(["adp", "espn", "last", "l10"]), o)
for lo, hi in ((0, .1), (.1, .3), (.3, .5), (.5, .7), (.7, .9), (.9, 1.01)):
    m = (base[:, 0] >= lo) & (base[:, 0] < hi)
    if m.any():
        print(f"   page said {base[m,0].mean()*100:3.0f}% -> really there {base[m,1].mean()*100:3.0f}%  (n={int(m.sum())})")
x["page"] = page.round(0)
x["gap"] = np.log(x.page / x.pick)                        # + = went earlier than we expected
print("\nwent earlier (+) or later (-) than expected, log scale, picks 1-100:")
z = x[x.pick <= 100]
print("  rookies", round(z[z.rook].gap.mean(), 2), "n", int(z.rook.sum()), "| by age", {k: (round(g.gap.mean(), 2), len(g)) for k, g in z[~z.rook].groupby(pd.cut(z[~z.rook].age, [0, 23, 26, 30, 45]).astype(str))})
print("  keeper value vs gap corr", round(z.asset.corr(z.gap, method="spearman"), 2))
print(z.assign(d=z.page - z.pick).sort_values("gap")[["name", "team", "pick", "page", "adp", "espn", "last", "age"]].iloc[np.r_[0:9, -9:0]].round(1).to_string(index=False))

# ---------------------------------------------------------------- B
d = pd.read_csv(R / "data" / "draft_history_2021_2026.csv").sort_values(["year", "n"])
prev = d[["year", "key", "n"]].assign(year=lambda t: t.year + 1).rename(columns={"n": "cost"})
d = d[~d.keeper].copy()
d["pick"] = d.groupby("year").cumcount() + 1
d = d.merge(prev.drop_duplicates(["year", "key"]), on=["year", "key"], how="left")
d["adpl"] = np.log(d.adp.where(d.adp < 135).fillna(135))
d["noadp"] = (~(d.adp < 135)).astype(float)
d["fpg"] = d.prior_fpg.fillna(0)
d["nofpg"] = d.prior_fpg.isna().astype(float)
d["cl"] = np.log(d.cost.fillna(150))
d["nocost"] = d.cost.isna().astype(float)
d["rk"] = d.rookie.astype(float)
d["agev"] = d.age.fillna(d.age.median()) if d.age.notna().any() else 0.0
print(f"\nB. PAST DRAFTS, leave one out (age known for {d.age.notna().mean():.0%})")
SETS = {"ESPN ADP + rookie": ["adpl", "noadp", "rk"], "+ last season's average": ["adpl", "noadp", "rk", "fpg", "nofpg"],
        "+ what he cost here last time": ["adpl", "noadp", "rk", "fpg", "nofpg", "cl", "nocost"], "+ age": ["adpl", "noadp", "rk", "fpg", "nofpg", "cl", "nocost", "agev"]}
for nm, fs in SETS.items():
    er, sp = [], []
    for y in sorted(d.year.unique())[1:]:
        tr, te = d[d.year != y], d[d.year == y].reset_index(drop=True)
        w = 1 / np.sqrt(tr["pick"])
        X = np.c_[np.ones(len(tr)), tr[fs]]
        c = np.linalg.lstsq(X * w.to_numpy()[:, None], np.log(tr["pick"]) * w, rcond=None)[0]
        pr = np.c_[np.ones(len(te)), te[fs]] @ c
        a = avail(pr, te["pick"].to_numpy(float), S=100, step=6)
        er.append(np.mean((a[:, 0] - a[:, 1]) ** 2))
        t = te["pick"] <= 60
        sp.append(pd.Series(pr)[t].corr(te["pick"][t], method="spearman"))
    print(f"{nm:34s} odds error {np.mean(er):.4f}  " + " ".join(f"{e:.3f}" for e in er) + f"   rank match top 60 {np.mean(sp):.2f}  " + " ".join(f"{e:.2f}" for e in sp))
