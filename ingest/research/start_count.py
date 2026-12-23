"""Starts near the games cap, counted as uncertain (2026-12-23, Tommy: the plan's gains ran too high near the cap).
The old rule added up chances to play, rounded each day to a whole number and took that count as certain, so one more body could flip the rounding and seem to unlock a whole
extra day. Here a day's starts are a spread of outcomes, and the choice of how many to start looks ahead over all of them. Tested on this season's plans: start_count_study.py. The plan uses `cover` and `solve`; the plain Python versions are for the study."""
from functools import lru_cache

import numpy as np


def spread(ps):
    """chance of 0, 1, 2, ... of these players being available"""
    out = [1.0]
    for p in ps:
        nx = [0.0] * (len(out) + 1)
        for k, w in enumerate(out):
            nx[k] += w * (1 - p)
            nx[k + 1] += w * p
        out = nx
    return out


def day_plain(order):
    """order: [(points if he plays, chance)], best first. Starting the first m, nobody covering an absence -> [(expected points, spread of starts)] for m = 0.."""
    out, v = [(0.0, [1.0])], 0.0
    for i, (x, p) in enumerate(order):
        v += x * p
        out.append((v, spread([q for _, q in order[:i + 1]])))
    return out


def day_cover(order, bench=(), slots=10):
    """the same, but a bench player steps in for anyone out (seen before tip-off): starts = min(m, available)"""
    allp = list(order) + list(bench)
    full = spread([p for _, p in allp])
    pre, cur = [], [1.0]
    for _, p in allp:
        pre.append(cur)
        nx = [0.0] * (len(cur) + 1)
        for k, w in enumerate(cur):
            nx[k] += w * (1 - p)
            nx[k + 1] += w * p
        cur = nx
    out = [(0.0, [1.0])]
    for m in range(1, min(len(order), slots) + 1):
        v = sum(x * p * sum(pre[i][:m]) for i, (x, p) in enumerate(allp))
        out.append((v, full[:m] + [sum(full[m:])]))
    return out


def best_total(days, room):
    """expected points of the rest of the matchup. days: day_plain / day_cover lists in date order; room: starts left before the cap (every start on the day it is crossed
    counts). Returns (total, table): table[day][starts used] = how many to start that day"""
    room = int(room)
    if room <= 0:
        return 0.0, []
    nxt, tab = [0.0] * room, []
    for opts in reversed(days):
        cur, pick = [0.0] * room, [0] * room
        for c in range(room):
            b, bm = -1.0, 0
            for m, (v, dist) in enumerate(opts):
                t = v
                for k, w in enumerate(dist):
                    if c + k >= room:
                        break
                    t += w * nxt[c + k]
                if t > b + 1e-9:
                    b, bm = t, m
            cur[c], pick[c] = b, bm
        nxt = cur
        tab.append(pick)
    return nxt[0], tab[::-1]


@lru_cache(maxsize=200000)
def cover(order, bench=()):
    """day_cover as arrays, remembered between calls: (points for m = 0.., spread of starts [m][k])"""
    o = day_cover(order, bench)
    D = np.zeros((len(o), len(o)))
    for m, (_, dist) in enumerate(o):
        D[m, :len(dist)] = dist
    return np.array([v for v, _ in o]), D


def solve(days, room):
    """best_total on `cover` arrays: (expected total, picks[day][starts used])"""
    room = int(room)
    if room <= 0:
        return 0.0, []
    nxt, picks = np.zeros(room), []
    for v, D in reversed(days):
        K = D.shape[1]
        pad = np.concatenate([nxt, np.zeros(K)])
        T = v + pad[np.arange(room)[:, None] + np.arange(K)] @ D.T
        m = (T > T.max(1, keepdims=True) - 1e-9).argmax(1)          # ties: start fewer
        nxt = T[np.arange(room), m]
        picks.append(m)
    return float(nxt[0]), picks[::-1]
