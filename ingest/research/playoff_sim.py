"""Monte Carlo of the rest of the season: playoff odds, seeds, byes, title odds (this league: 12 teams, 6 make the playoffs, seeded by record with no reseeding; seeds 1-2 get a bye;
round 1 is 3v6 and 4v5, semi-finals 1 v winner(4/5) and 2 v winner(3/6), each round one week; 19 regular-season weeks, playoff weeks 20-22).

Team-week score = mu[team, week] - bias + u[team] * len/7 + e * sqrt(len/7)
    mu   forecast points for that matchup (the cap-aware plan blended with real scoring in season)
    u    a team-level shock shared by all remaining weeks (roster changes, management): SD tau  (the forecast error in 2025-26 was 54% team-persistent)
    e    week-level noise: SD sigma_e
Ties in the standings are broken by points for (ESPN's head-to-head tiebreaker is not modelled).  Parameters were chosen on last season's checkpoints (playoff_odds_backtest.py).
"""
import numpy as np

import season_calendar as SCAL

N_DEFAULT = 20000
BYE = 2                   # seeds 1-2
QUAL = 6
PO_WEEKS = tuple(SCAL.load()["playoff_weeks"])         # from ESPN's settings; three one-week rounds


def season_tau(params, week):
    """season-long drift (SD per 7 days) for odds computed in this matchup week: larger early, when more of the season is left to change a team
    (title_odds_study.py, 2026-11-07: 165 from weeks 2-6, 105 from week 7 on; eased in linearly between early_until and late_from)"""
    if "tau_early" not in params:
        return params["tau"]
    a, b = params["early_until"], params["late_from"]
    if week <= a:
        return params["tau_early"]
    if week >= b:
        return params["tau_late"]
    return params["tau_early"] + (params["tau_late"] - params["tau_early"]) * (week - a) / (b - a)


def bracket_state(raw, reg_weeks, upto=None):
    """the real playoffs so far, from ESPN's league data (views mMatchupScore + mTeam): {"seeds": every team id in seed order, "winners": {week: set of ids that won
    a title-bracket game}}. None until every regular-season matchup is final. upto: ignore results after that matchup week (history rebuilds)."""
    ms = [m for m in raw["schedule"] if "away" in m]
    reg = [m for m in ms if m["matchupPeriodId"] <= reg_weeks]
    if not reg or any(m.get("winner") not in ("HOME", "AWAY", "TIE") for m in reg) or (upto is not None and upto < reg_weeks):
        return None
    seeds = [t["id"] for t in sorted(raw["teams"], key=lambda t: t.get("playoffSeed") or 99)]
    winners = {}
    for m in ms:
        w = m["matchupPeriodId"]
        if w <= reg_weeks or (upto is not None and w > upto) or m.get("playoffTierType") != "WINNERS_BRACKET" or m.get("winner") not in ("HOME", "AWAY", "TIE"):
            continue
        a, h = m["away"]["teamId"], m["home"]["teamId"]
        winners.setdefault(w, set()).add(a if m["winner"] == "AWAY" else h if m["winner"] == "HOME" else min(a, h, key=seeds.index))      # a tie goes to the better seed
    return {"seeds": seeds, "winners": winners}


def simulate(team_ids, wins, pf, pairs, mu, lens, reg_weeks, playoff_weeks=PO_WEEKS, tau=150.0, sigma_e=175.0, bias=25.0, n=N_DEFAULT, seed=7, focus=None, focus_week=None, shift=None, walk=None, bracket=None, left=None):
    """team_ids: list; wins, pf: dicts id -> current wins / points for; pairs: list of (week, a, b) still to play in the regular season;
       mu: dict (id, week) -> forecast points; lens: dict week -> days in the matchup; reg_weeks: last regular-season week.
       focus / focus_week: return the focus team's result in that week so odds can be conditioned on winning or losing it.
       bracket: bracket_state() once the regular season is over: ESPN's seeds, and rounds already played keep their real winner.
       left: dict week -> share of that matchup still to play (its mu is then the projected final score, and only the rest of it is uncertain).
       shift: dict id -> extra points per 7 days added to mu (what-if)."""
    rng = np.random.default_rng(seed)
    idx = {t: i for i, t in enumerate(team_ids)}
    T = len(team_ids)
    weeks = sorted({w for w, _, _ in pairs} | set(playoff_weeks))
    U = rng.normal(0, tau, (n, T))
    S = {}
    # playoff-accuracy study item 7 (2026-11-16; both off unless passed): walk_step = drift that builds up week by week on top of the season-long shock
    # (a team's misses in weeks far ahead share more than in near weeks: ~160 -> 240 per 7 days on the 2025-26 replay); h_decay = forecasts fall
    # short by this fraction per week ahead (held rosters lose players faster than moves replace them: ~0.6%/week)
    walk_step, h_decay = (walk or {}).get("step", 0.0), (walk or {}).get("decay", 0.0)
    w0 = weeks[0] if weeks else 0
    Ucum = U.copy()
    for w in weeks:
        L = lens.get(w, 7)
        if walk_step and w > w0:
            Ucum = Ucum + rng.normal(0, walk_step, (n, T))
        m = np.array([mu.get((t, w), 0.0) * (1 - h_decay * (w - w0)) + (shift or {}).get(t, 0.0) * L / 7.0 for t in team_ids])
        S[w] = m[None, :] - bias * L / 7.0 + (Ucum * (L / 7.0) + rng.normal(0, sigma_e, (n, T)) * np.sqrt(L / 7.0)) * np.sqrt((left or {}).get(w, 1.0))
    W = np.tile(np.array([wins.get(t, 0) for t in team_ids], float), (n, 1))
    PF = np.tile(np.array([pf.get(t, 0.0) for t in team_ids], float), (n, 1))
    focus_won = None
    for w, a, b in pairs:
        ia, ib = idx[a], idx[b]
        sa, sb = S[w][:, ia], S[w][:, ib]
        PF[:, ia] += sa
        PF[:, ib] += sb
        W[:, ia] += (sa > sb)
        W[:, ib] += (sb > sa)
        if focus is not None and w == focus_week and focus in (a, b):
            focus_won = (sa > sb) if focus == a else (sb > sa)
    key = W + PF / 1e6
    order = np.argsort(-key, axis=1)                    # order[:, s] = team index holding seed s+1
    if bracket:
        order = np.tile(np.array([idx[t] for t in bracket["seeds"]]), (n, 1))
    seed_of = np.empty_like(order)
    rows = np.arange(n)[:, None]
    seed_of[rows, order] = np.arange(T)[None, :]
    made = seed_of < QUAL
    seed_counts = np.zeros((T, T))
    for s in range(T):
        seed_counts[:, s] = (seed_of == s).mean(axis=0)
    # playoffs
    p1, p2, p3, p4, p5, p6 = (order[:, k] for k in range(6))
    w20, w21, w22 = playoff_weeks
    won = {w: np.isin(np.arange(T), [idx[t] for t in ids]) for w, ids in ((bracket or {}).get("winners") or {}).items()}

    def win(x, y, wk):
        xw = S[wk][rows[:, 0], x] >= S[wk][rows[:, 0], y]
        if wk in won:                                       # played: the real winner (a pairing with no result yet is still simulated)
            xw = np.where(won[wk][x] | won[wk][y], won[wk][x], xw)
        return np.where(xw, x, y)
    a36 = win(p3, p6, w20)
    a45 = win(p4, p5, w20)
    f1 = win(p1, a45, w21)
    f2 = win(p2, a36, w21)
    champ = win(f1, f2, w22)
    title = np.zeros(T)
    finalists = np.zeros(T)
    for t in range(T):
        title[t] = (champ == t).mean()
        finalists[t] = ((f1 == t) | (f2 == t)).mean()
    wins_final = W
    # next draft's order: reverse of finish. Non-playoff teams by regular-season rank (worst first = pick 1), playoff teams by how far they got (first-round losers, semifinal losers, runner-up, champion), ties random
    tie = rng.random((n, T))
    r1_losers_mask = np.zeros((n, T), bool)
    r1_losers_mask[rows[:, 0], np.where(a36 == p3, p6, p3)] = True
    r1_losers_mask[rows[:, 0], np.where(a45 == p4, p5, p4)] = True
    sf_losers_mask = np.zeros((n, T), bool)
    sf_losers_mask[rows[:, 0], np.where(f1 == p1, a45, p1)] = True
    sf_losers_mask[rows[:, 0], np.where(f2 == p2, a36, p2)] = True
    runner = np.where(champ == f1, f2, f1)
    ru_mask = np.zeros((n, T), bool)
    ru_mask[rows[:, 0], runner] = True
    ch_mask = np.zeros((n, T), bool)
    ch_mask[rows[:, 0], champ] = True
    lvl = r1_losers_mask * 1 + sf_losers_mask * 2 + ru_mask * 3 + ch_mask * 4
    sortkey = np.where(seed_of >= QUAL, -1000 + (T - seed_of), lvl * 100 + tie)       # non-playoff teams first, worst seed first (largest seed number -> smallest T - seed)
    dorder = np.argsort(sortkey, axis=1)
    dpos = np.empty_like(dorder)
    dpos[rows, dorder] = np.arange(T)[None, :]
    draft_pos = np.zeros((T, T))
    for k in range(T):
        draft_pos[:, k] = (dpos == k).mean(axis=0)
    out = {"draft_pos": draft_pos, "made": made.mean(axis=0), "seed": seed_counts, "bye": (seed_of < BYE).mean(axis=0), "title": title, "final": finalists, "wins": wins_final.mean(axis=0),
           "team_ids": team_ids}
    if focus is not None and focus_won is not None:
        fi = idx[focus]
        out["focus_made_win"] = float(made[focus_won, fi].mean()) if focus_won.any() else None
        out["focus_made_loss"] = float(made[~focus_won, fi].mean()) if (~focus_won).any() else None
        out["focus_bye_win"] = float((seed_of[focus_won, fi] < BYE).mean()) if focus_won.any() else None
        out["focus_bye_loss"] = float((seed_of[~focus_won, fi] < BYE).mean()) if (~focus_won).any() else None
        out["focus_title_win"] = float((champ[focus_won] == fi).mean()) if focus_won.any() else None
        out["focus_title_loss"] = float((champ[~focus_won] == fi).mean()) if (~focus_won).any() else None
        out["focus_p_win"] = float(focus_won.mean())
    out["focus_wins_dist"] = None
    if focus is not None:
        fi = idx[focus]
        dist = {}
        for k in np.unique(W[:, fi]):
            m_ = W[:, fi] == k
            dist[int(k)] = {"p": float(m_.mean()), "made": float(made[m_, fi].mean())}
        out["focus_wins_dist"] = dist
    return out
