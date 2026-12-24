"""A player's price as a RANGE, in points a game (2026-12-24, Tommy: a trade target is someone worth more than owners think). Six views of what owners see: the old league-price
formula (LeaguePerception.old), ESPN's projection, season average, last 10, ESPN draft position, our draft cost. Each view says: players who look like this are usually worth X (their
DELCO, a line through the 25 nearest). The range drops the lowest and highest view. "Underpriced" = DELCO at least 1 point above the range, so 5 of 6 views agree.
"Overpriced" is the mirror image (1 point below the range, priced at 28 or more). Since 2026-12-24 the league price itself is the middle of this range (LeaguePerception.pv).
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


def curve_at(q, x, y):
    """the same line for looks that are not in the fit (injured or barely played); never outside what the fit saw"""
    x, y, out = np.asarray(x, float), np.asarray(y, float), []
    for v in np.atleast_1d(np.asarray(q, float)):
        j = np.argsort(np.abs(x - v), kind="stable")[:25]
        out.append(np.clip(np.polyval(np.polyfit(x[j], y[j], 1), v) if np.ptp(x[j]) > 1 else y[j].mean(), y.min(), y.max()))
    return np.array(out)


def price(rows):
    """rows: id, delco, espn, avg, gp, l10, adp, pick, old (the old formula). Sets lo, hi, mid (points a game) and V (the views, sorted; None unless all six exist).
    Players without all six views (injured, few games, no ESPN projection) are read off everyone else's lines. Returns the draft-cost line for pricing picks."""
    ok = [r for r in rows if r["delco"] and r["avg"] is not None and (r["gp"] or 0) >= 5 and (r["espn"] or 0) > 0 and r["old"] > 0 and r["l10"] is not None]
    for r in rows:
        r.update(lo=None, hi=None, mid=None, V=None)
    if len(ok) < 60:
        return None
    col = lambda l, k: [r[k] for r in l]
    delco = np.array(col(ok, "delco"), float)
    s = signals(*(col(ok, k) for k in ("old", "espn", "avg", "l10", "adp", "pick")))
    V = np.sort(views(s, delco), axis=1)
    for r, v in zip(ok, V):
        r.update(V=v, lo=v[1], hi=v[4], mid=float(v[1:5].mean()))
    for r in rows:
        if r["V"] is not None:
            continue
        q = signals([r["old"]], [r["espn"] or 0], [r["avg"] or 0], [r["l10"] or 0], [r["adp"]], [r["pick"]])
        played = (r["gp"] or 0) >= 5
        use = ["adp", "draft"] + (["league"] if r["old"] > 0 else []) + (["espn"] if (r["espn"] or 0) > 0 else []) + (["avg"] if played and r["avg"] is not None else []) + (["l10"] if played and r["l10"] is not None else [])
        v = sorted(float(curve_at(q[k], s[k], delco)[0]) for k in use)
        v = v[1:-1] if len(v) >= 3 else v
        r.update(lo=v[0], hi=v[-1], mid=float(np.mean(v)))
    return lambda n: float(curve_at(-float(n), s["draft"], delco)[0])


def add(players, rows, keep, down=()):
    """trade_board players: sets pr (the range) and the Underpriced / Overpriced tags. rows: price()'s rows by id; keep: keeper asset by id; down: names trending down (watch signs)"""
    ok = [p for p in players if (rows.get(p["id"]) or {}).get("V") is not None]
    for p in players:
        r = rows.get(p["id"]) or {}
        p["pr"] = None if r.get("lo") is None else [round(r["lo"], 1), round(r["hi"], 1)]
        p["tags"] = [t for t in p["tags"] if t[0] not in ("Underpriced", "Overpriced")]
    if len(ok) < 60:
        return 0, 0
    R = [rows[p["id"]] for p in ok]
    af = np.array([keep[p["id"]] for p in ok], float)
    K = np.sort(views(signals(*([r[k] for r in R] for k in ("old", "espn", "avg", "l10", "adp", "pick"))), af), axis=1)
    n = m = 0
    for i, (p, r) in enumerate(zip(ok, R)):
        lo, hi, d = r["lo"], r["hi"], r["delco"]
        if p["out"]:
            continue
        like = f"priced like a {lo:.0f} to {hi:.0f} point player." if round(lo) != round(hi) else f"priced like a {hi:.0f} point player."
        if d >= hi + MARGIN and d >= MIN_DELCO:
            why = f"DELCO {d:.1f}, {like}"
            if af[i] > K[i, 4] * 1.1 + 1:
                why += " Worth more than his price as a keeper too."
            if p["n"] in down:
                why += " Trending down lately."
            p["tags"].insert(0, ["Underpriced", why]); n += 1
        elif d <= lo - MARGIN and hi >= MIN_DELCO:
            p["tags"].insert(0, ["Overpriced", f"DELCO {d:.1f}, {like}" + (" Worth more than his price as a keeper, though." if af[i] > K[i, 4] * 1.1 + 1 else "")]); m += 1
    return n, m
