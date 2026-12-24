"""A player's price as a RANGE, in points a game (2026-12-24, Tommy: a trade target is someone worth more than owners think). Six views of what owners see: the league price
(LeaguePerception), ESPN's projection, season average, last 10, ESPN draft position, our draft cost. Each view says: players who look like this are usually worth X (their
DELCO, a line through the 25 nearest). The range drops the lowest and highest view. "Underpriced" = DELCO at least 1 point above the range, so 5 of 6 views agree.
price_range_study.py (this season): with 0 to 3 views agreeing there is no edge; the label's players beat same-priced ones about 7 times in 10."""
import numpy as np

VIEWS = ("league", "espn", "avg", "l10", "adp", "draft")
MARGIN, MIN_DELCO = 1.0, 28.0        # points a game above the range; below 28 he is waiver level, not a trade target


def curve(x, y):
    """usual y for players who look like x: a line through the 25 nearest (not counting himself)"""
    x, y = np.asarray(x, float), np.asarray(y, float)
    out = []
    for i, v in enumerate(x):
        d = np.abs(x - v); d[i] = np.inf
        j = np.argsort(d, kind="stable")[:25]
        out.append(np.polyval(np.polyfit(x[j], y[j], 1), v) if np.ptp(x[j]) > 1 else y[j].mean())
    return np.array(out)


def signals(league, espn, avg, l10, adp, pick):
    """one row per player, higher = looks better; undrafted players sit just past the end of each draft"""
    return {"league": np.asarray(league, float), "espn": np.asarray(espn, float), "avg": np.asarray(avg, float), "l10": np.asarray(l10, float),
            "adp": -np.array([160.0 if a is None or a != a else float(a) for a in adp]), "draft": -np.array([181.0 if not k else float(k) for k in pick])}


def views(sig, delco):
    return np.column_stack([curve(sig[k], delco) for k in VIEWS])


def add(players, rd, pick, down=()):
    """trade_board players: sets pr (the range) and the Underpriced tag. rd: redraft rows by id; pick: draft slot by player id; down: names trending down (watch signs)"""
    ok = [p for p in players if p.get("delco") and p.get("avg") is not None and (p.get("gp") or 0) >= 5 and (p.get("espn") or 0) > 0 and p["pv"] > 0 and (rd.get(p["id"]) or {}).get("l10") is not None]
    for p in players:
        p["pr"] = None
        p["tags"] = [t for t in p["tags"] if t[0] not in ("Buy low", "Underpriced")]
    if len(ok) < 60:
        return 0
    delco, keep = np.array([p["delco"] for p in ok], float), np.array([p["af"] for p in ok], float)
    s = signals([p["pv"] for p in ok], [p["espn"] for p in ok], [p["avg"] for p in ok], [rd[p["id"]]["l10"] for p in ok], [rd[p["id"]].get("adp") for p in ok], [pick.get(int(p["id"])) for p in ok])
    V, K = np.sort(views(s, delco), axis=1), np.sort(views(s, keep), axis=1)
    n = 0
    for i, p in enumerate(ok):
        lo, hi = V[i, 1], V[i, 4]
        p["pr"] = [round(lo, 1), round(hi, 1)]
        if delco[i] >= hi + MARGIN and delco[i] >= MIN_DELCO and not p["out"]:
            why = f"DELCO {delco[i]:.1f}, priced like a {lo:.0f} to {hi:.0f} point player." if round(lo) != round(hi) else f"DELCO {delco[i]:.1f}, priced like a {hi:.0f} point player."
            if keep[i] > K[i, 4] * 1.1 + 1:
                why += " Worth more than his price as a keeper too."
            if p["n"] in down:
                why += " Trending down lately."
            p["tags"].insert(0, ["Underpriced", why])
            n += 1
    return n
