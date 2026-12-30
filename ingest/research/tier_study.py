"""Draft tiers (2026-12-30, Tommy): how big does a gap in projected value have to be before it means anything, and do tiers cut at the big gaps mark real drops?
Uses the replay data of draft_replay_study.py (draft-day projections, real games). From ingest/:  python research/tier_study.py"""
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from draft_replay_study import D, LEAK, R0, prep  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")


def tiers(v, pen, top=120):
    """v best first -> tier number of each: least squared spread inside tiers + pen^2 for every tier (dynamic program, so the cuts fall in the biggest real gaps)"""
    v = np.asarray(v[:top], float); n = len(v); c1, c2 = np.r_[0, v.cumsum()], np.r_[0, (v * v).cumsum()]
    best, cut = np.r_[0, np.full(n, 1e18)], np.zeros(n + 1, int)
    for j in range(1, n + 1):
        for i in range(j):
            m = j - i; c = best[i] + (c2[j] - c2[i]) - (c1[j] - c1[i]) ** 2 / m + pen ** 2
            if c < best[j]:
                best[j], cut[j] = c, i
    out, j, b = np.zeros(n, int), n, []
    while j > 0:
        b.append((cut[j], j)); j = cut[j]
    for t, (i, j) in enumerate(reversed(b), 1):
        out[i:j] = t
    return out


yrs = []
data = pickle.load(open(D / "draft_replay.pkl", "rb"))
for y, yd in data.items():
    if y in LEAK:
        continue
    P, _ = prep(yd); kept = {q for _, q, k, _ in yd["picks"] if k}
    r = [(max(0, p["blend"] - R0) * 82 * p["av"], sum(f - R0 for _, w, f in p["games"] if w <= 22) if p["real"] > R0 else 0.0) for q, p in P.items() if q not in kept and p["blend"] > R0]
    r.sort(key=lambda x: -x[0]); yrs.append((y, np.array(r[:120])))
print("drafts", [y for y, _ in yrs], "players each", [len(a) for _, a in yrs])
gap, win, real = [], [], []
for _, a in yrs:
    for i in range(len(a)):
        for j in range(i + 1, len(a)):
            gap.append(a[i, 0] - a[j, 0]); win.append((a[i, 1] > a[j, 1]) + .5 * (a[i, 1] == a[j, 1])); real.append(a[i, 1] - a[j, 1])
gap, win, real = map(np.array, (gap, win, real))
for lo, hi in ((0, 50), (50, 100), (100, 150), (150, 200), (200, 300), (300, 400), (400, 600), (600, 900), (900, 2000)):
    m = (gap >= lo) & (gap < hi); print(f"projected gap {lo:4d}-{hi:<4d} higher one really better {win[m].mean():.2f}  real gap {real[m].mean():5.0f}  pairs {m.sum()}")
for pen in (60, 90, 120, 160, 200, 260):
    ins, nxt, sizes = [], [], []
    for _, a in yrs:
        t = tiers(a[:, 0], pen); sizes.append(np.bincount(t)[1:].tolist())
        for i in range(len(t)):
            for j in range(i + 1, len(t)):
                (ins if t[i] == t[j] else nxt if t[j] == t[i] + 1 else []).append((a[i, 1] > a[j, 1]) + .5 * (a[i, 1] == a[j, 1]))
    near = [[], []]                          # the fair test: same distance in rank (1-4 places), with and without a line between them
    for _, a in yrs:
        t = tiers(a[:, 0], pen)
        for d in range(1, 5):
            for i in range(len(t) - d):
                near[int(t[i] != t[i + d])].append(a[i, 1] - a[i + d, 1])
    print(f"pen {pen}: same tier {np.mean(ins):.2f}, next tier {np.mean(nxt):.2f} | 1-4 places apart, real gap: no line {np.mean(near[0]):.0f}, line {np.mean(near[1]):.0f} | sizes {sizes[-1]}")
