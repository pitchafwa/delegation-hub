"""How sure is a suggested move? (outside-analytics idea 6, 2026-12-23.) Replays the rest of the matchup many times with and without the move, each time with every player's
number off by as much as our numbers really are, and counts how often the move comes out ahead.
  LEVEL_SD  how far off a player's number is for the whole week (3-4 points of it survive every game he plays); GAME_SD  normal game-to-game swing around it.
Both measured on the live next-few-days numbers in 2015-26 (starter_signal_study rows, 750,000 player-games). Tested on this season's plans: move_odds_study.py."""
import numpy as np

LEVEL_SD = 4.5
GAME_SD = (6.5, 0.15)              # game swing = 6.5 + 0.15 x his number
SLOTS = ("PG", "SG", "SF", "PF", "C", "G", "F", "UT", "UT", "UT")


CLEAR, COIN = 0.85, 0.60          # "Clear win" from 85%, "Coin flip" under 60%, "Likely win" between


def label(p):
    return "clear" if p >= CLEAR else ("coin" if p < COIN else "likely")


def _fits(chosen, cand):
    """can `cand` join the players already in the lineup? (chosen: slot -> player, changed in place)"""
    def go(p, seen):
        for si, s in enumerate(SLOTS):
            if s in p["slots"] and si not in seen:
                seen.add(si)
                if si not in chosen or go(chosen[si], seen):
                    chosen[si] = p
                    return True
        return False
    return go(cand, set())


def _lineup(cands, mask):
    """who starts, best projection first, among the day's available players (cands: (projection, index, player), best first)"""
    chosen, out = {}, []
    for (v, i, p), ok in zip(cands, mask):
        if ok and len(out) < len(SLOTS) and _fits(chosen, p):
            out.append(i)
    return out


def week_points(side, val, played, pts, days, room):
    """points per replay from the week's best lineup choices. Same rule as build_week_plan.plan_team: starts add up to the games cap, and every start counts on the day
    the cap is crossed, so the plan may sit players early to load the last day. val: projections; played, pts: replays x player-games"""
    n, M = len(played), len(SLOTS)
    F = np.full((n, room + 1), -1e9)
    F[:, 0] = 0.0
    G = np.zeros((n, room + 1))
    for d in days:
        cands = sorted(((val[i], i, p) for p, dd, i in side if dd == d), key=lambda x: -x[0])
        if not cands:
            continue
        ix = [c[1] for c in cands]
        P, Q, memo = np.full((n, M + 1), -1e9), np.zeros((n, M + 1)), {}
        P[:, 0] = 0.0
        for r in range(n):
            mask = tuple(played[r, ix])
            if mask not in memo:
                memo[mask] = _lineup(cands, mask)
            o = memo[mask]
            P[r, 1:len(o) + 1], Q[r, 1:len(o) + 1] = np.cumsum(val[o]), np.cumsum(pts[r, o])
        F2, G2 = np.full_like(F, -1e9), np.zeros_like(G)
        F2[:, room], G2[:, room] = F[:, room], G[:, room]                  # locked: nothing more counts
        for m in range(M + 1):
            for c in range(room):
                t = min(c + m, room)
                f = F[:, c] + P[:, m]
                up = f > F2[:, t]
                F2[up, t], G2[up, t] = f[up], (G[:, c] + Q[:, m])[up]
        F, G = F2, G2
    return G[np.arange(n), F.argmax(1)]


def index(before, after):
    """both rosters as (player, day, player-game index) rows sharing one index, plus the projections, chances to play and player numbers behind it"""
    keys, val, pr, own, ids, out = {}, [], [], [], {}, []
    for side in (before, after):
        e = []
        for p in side:
            for d, (v, q) in p["days"].items():
                k = (p["id"], d)
                if k not in keys:
                    keys[k] = len(val)
                    val.append(v)
                    pr.append(q)
                    own.append(ids.setdefault(p["id"], len(ids)))
                e.append((p, d, keys[k]))
        out.append(e)
    return keys, np.array(val, float), np.array(pr, float), np.array(own, int), out


def swings(before, after, room, n=300, seed=0, level_sd=LEVEL_SD):
    """n replays of (points with the move) - (points without it).
    before / after: lists of {"id", "slots", "days": {iso date: (projected points if he plays, chance he plays)}}"""
    keys, val, pr, own, sides = index(before, after)
    if not len(val) or room <= 0:
        return np.zeros(n)
    rng = np.random.default_rng(seed)
    lev = rng.normal(0, level_sd, (n, own.max() + 1))[:, own]
    pts = np.maximum(0.0, val + lev + rng.normal(0, 1, (n, len(val))) * (GAME_SD[0] + GAME_SD[1] * val))
    played = rng.random((n, len(val))) < pr
    days = sorted({k[1] for k in keys})
    a, b = (week_points(s, val, played, pts, days, int(room)) for s in sides)
    return b - a
