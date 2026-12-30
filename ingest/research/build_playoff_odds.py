"""Playoff odds: standings from ESPN + forecast strength of every team for every remaining week (schedule_plan.json) -> playoff_sim.py -> dashboard/playoff_odds.json.

  uv run python research/build_playoff_odds.py                       live (2026-27 season)
  uv run python research/build_playoff_odds.py --backtest            check the model on last season's real checkpoints (weeks 3, 6, 9, 12, 15) and print calibration
"""
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config
from espn_api.basketball import League
import season_calendar as SCAL
from playoff_sim import PO_WEEKS, bracket_state, season_tau, simulate

sys.stdout.reconfigure(encoding="utf-8")
DASH = Path(__file__).resolve().parent.parent.parent / "dashboard"
import os
if os.environ.get("SP_HUB"):                       # a what-if copy of the dashboard folder (same switch as build_schedule_plan.py): read and write there
    DASH = Path(os.environ["SP_HUB"])
REG_LAST = SCAL.load()["regular_weeks"]
SEASON = SCAL.season()
PARAMS = json.load(open(Path(__file__).resolve().parent / "playoff_odds_params.json")) if (Path(__file__).resolve().parent / "playoff_odds_params.json").exists() else {"tau": 100.0, "sigma_e": 175.0, "bias_preseason": 25.0, "bias_blend": 0.0}


def pull(year):
    lg = League(league_id=config.LEAGUE_ID, year=year, espn_s2=config.ESPN_S2, swid=config.SWID)
    raw = lg.espn_request.league_get(params={"view": ["mMatchupScore", "mTeam"]})
    pull.raw = raw                                    # the playoff results are read from it (bracket_state)
    teams = {t["id"]: t.get("abbrev") or str(t["id"]) for t in raw["teams"]}
    games = []
    for m in raw["schedule"]:
        if m["matchupPeriodId"] > REG_LAST or "away" not in m:
            continue
        a, h = m["away"], m["home"]
        done = m.get("winner") in ("HOME", "AWAY", "TIE")
        n = len(h.get("pointsByScoringPeriod") or {}) or None
        games.append(dict(week=m["matchupPeriodId"], a=a["teamId"], b=h["teamId"], done=done, sa=float(a.get("totalPoints") or 0), sb=float(h.get("totalPoints") or 0), n=n))
    return teams, games


def standings(games, upto=None):
    wins, pf = {}, {}
    for g in games:
        if not g["done"] or (upto is not None and g["week"] > upto):
            continue
        for t in (g["a"], g["b"]):
            wins.setdefault(t, 0)
            pf.setdefault(t, 0.0)
        pf[g["a"]] += g["sa"]
        pf[g["b"]] += g["sb"]
        if g["sa"] > g["sb"]:
            wins[g["a"]] += 1
        elif g["sb"] > g["sa"]:
            wins[g["b"]] += 1
    return wins, pf


def season_table(ids, games):
    """per-team season record for the Standings tab: losses/ties, points against, results by week, streak, and the all-play record
    (how the team would have done that week against every other team: separates a strong team from a lucky one)."""
    out = {t: {"l": 0, "t": 0, "pa": 0.0, "res": [], "ap_w": 0.0, "ap_l": 0.0} for t in ids}
    weeks = {}
    for g in games:
        if not g["done"]:
            continue
        for me, op, sm, so in ((g["a"], g["b"], g["sa"], g["sb"]), (g["b"], g["a"], g["sb"], g["sa"])):
            o = out[me]
            o["pa"] += so
            r = "W" if sm > so else ("L" if sm < so else "T")
            o["l"] += r == "L"
            o["t"] += r == "T"
            o["res"].append({"w": g["week"], "pf": round(sm, 1), "pa": round(so, 1), "opp": op, "r": r, "days": g["n"]})
            weeks.setdefault(g["week"], {})[me] = sm
    for wk, sc in weeks.items():
        for t, v in sc.items():
            others = [x for u, x in sc.items() if u != t]
            out[t]["ap_w"] += sum(1 for x in others if v > x) + 0.5 * sum(1 for x in others if v == x)
            out[t]["ap_l"] += sum(1 for x in others if v < x) + 0.5 * sum(1 for x in others if v == x)
    for t, o in out.items():
        o["res"].sort(key=lambda x: x["w"])
        st = ""
        for x in reversed(o["res"]):
            if not st or x["r"] == st[0]:
                st = x["r"] + str(int(st[1:] or 0) + 1)
            else:
                break
        o["streak"] = st
        o["pa"] = round(o["pa"])
    return out


def knocked_out(t, br):
    """lost a title-bracket game: the round is decided (or a later one has a result) and he is not among its winners. Seeds 1-2 skip round 1; pairs are fixed"""
    s = br["seeds"][:6]
    if t not in s:
        return True
    W1, W2, W3 = (br["winners"].get(w, set()) for w in PO_WEEKS)
    r1 = {s[2]: s[5], s[5]: s[2], s[3]: s[4], s[4]: s[3]}
    half = {s[0], s[3], s[4]} if t in (s[0], s[3], s[4]) else {s[1], s[2], s[5]}
    return r1.get(t) in W1 or bool((half - {t}) & W2) or bool(W3 - {t})


def write_history(out):
    """one snapshot per day (the latest run of the day wins) of every team's playoff and title odds, for the Standings tab's trend lines"""
    hp = DASH / "odds_history.json"
    h = json.load(open(hp, encoding="utf-8")) if hp.exists() else {"days": {}}
    day = datetime.now(timezone.utc).astimezone(__import__("zoneinfo").ZoneInfo("America/New_York")).date().isoformat()
    h["days"][day] = {t["abbrev"]: [t["made"], t["title"]] for t in out["teams"]}
    hp.write_text(json.dumps(h, separators=(",", ":"), sort_keys=True), encoding="utf-8")


def live():
    old = json.load(open(DASH / "playoff_odds.json", encoding="utf-8")) if (DASH / "playoff_odds.json").exists() else {}
    if SCAL.over() and any(t["title"] == 1 for t in old.get("teams", [])):        # keep going until ESPN has settled the final
        return print("our season is over: the final odds stay")
    teams, games = pull(SEASON)
    BR = bracket_state(pull.raw, REG_LAST)
    sp = json.load(open(DASH / "schedule_plan.json", encoding="utf-8"))
    ids = sorted(teams)
    wins, pf = standings(games)
    for t in ids:
        wins.setdefault(t, 0)
        pf.setdefault(t, 0.0)
    lens = {w["id"]: w["days"] for w in sp["calendar"]}
    mu = {}
    for t in sp["teams"]:
        for w, v in t["proj"].items():
            mu[(t["id"], int(w))] = float(v)
    pairs = [(g["week"], g["a"], g["b"]) for g in games if not g["done"]]
    cur = min((w for w, _, _ in pairs), default=REG_LAST + 1)
    if BR:                                            # playoffs: the first round without all its winners (2 games, 2 games, 1 game)
        cur = next((w for w, k in zip(PO_WEEKS, (2, 2, 1)) if len(BR["winners"].get(w, ())) < k), PO_WEEKS[-1])
    left = {}
    if BR:                                            # the round being played: start from the score so far (weekly plan), only the days left are uncertain
        try:
            wp_ = json.load(open(DASH / "week_plan.json", encoding="utf-8"))
            if wp_["matchup"]["id"] == cur:
                left[cur] = len(wp_["matchup"]["planned_days"]) / len(wp_["matchup"]["days"])
                mu.update({(t["id"], cur): float(t["proj_final"]) for t in wp_["teams"] if t.get("proj_final") is not None})
        except Exception as ex:
            print("no score so far for this round:", repr(ex)[:100])
    my = next(t["id"] for t in sp["teams"] if t["abbrev"] == sp["my_abbrev"])
    basis = sp["teams"][0].get("proj_basis")
    PR = {"tau": season_tau(PARAMS, cur), "sigma_e": PARAMS["sigma_e"], "bias": PARAMS["bias_blend"] if basis == "blend" else PARAMS["bias_preseason"], "bracket": BR, "left": left}
    res = simulate(ids, wins, pf, pairs, mu, lens, REG_LAST, focus=my, focus_week=cur, **PR)
    # what-if: +25 points a week for my team from now on
    up = simulate(ids, wins, pf, pairs, mu, lens, REG_LAST, shift={my: 25.0}, **PR)
    mi = ids.index(my)
    out = {"generated": datetime.now(timezone.utc).isoformat(), "current_week": cur, "weeks_left": len({w for w, _, _ in pairs}), "basis": basis, "params": {k: PR[k] for k in ("tau", "sigma_e", "bias")},
           "my_id": my, "my_abbrev": sp["my_abbrev"],
           "teams": [{"id": t, "abbrev": teams[t], "wins": wins[t], "pf": round(pf[t]), "exp_wins": round(float(res["wins"][i]), 1), "made": round(float(res["made"][i]), 3),
                      "bye": round(float(res["bye"][i]), 3), "final": round(float(res["final"][i]), 3), "title": round(float(res["title"][i]), 3),
                      "seed": [round(float(x), 3) for x in res["seed"][i][:6]]} for i, t in enumerate(ids)],
           "me": {k: (round(v, 3) if isinstance(v, float) else v) for k, v in res.items() if k.startswith("focus_") and k != "focus_wins_dist"},
           "me_wins_dist": {str(k): {"p": round(v["p"], 3), "made": round(v["made"], 3)} for k, v in (res["focus_wins_dist"] or {}).items()},
           "me_plus25": {"made": round(float(up["made"][mi]), 3), "title": round(float(up["title"][mi]), 3)}}
    # every regular-season pairing (League > Matchups): final scores for weeks played, projected totals and win chance for the rest
    # (win chance from the live tracker's calibrated model, win_prob_model.json: Phi(0.72 x projected margin / spread for the week's length))
    wpm = json.load(open(Path(__file__).resolve().parent / "win_prob_model.json"))
    sig7 = wpm["sigma"]["7"]
    out["schedule"] = []
    for g in games:
        r = {"week": g["week"], "a": g["a"], "b": g["b"], "done": g["done"], "sa": g["sa"], "sb": g["sb"]}
        pa, pb = mu.get((g["a"], g["week"])), mu.get((g["b"], g["week"]))
        if not g["done"] and pa is not None and pb is not None:
            d = lens.get(g["week"], 7)
            sig = wpm["sigma"].get(str(d)) or sig7 * (d / 7.0) ** 0.5
            r.update(pa=round(pa), pb=round(pb), p_a=round(0.5 * (1 + math.erf(wpm["beta"] * (pa - pb) / sig / math.sqrt(2))), 3))
        out["schedule"].append(r)
    # ROAD AHEAD (2026-11-25, Tommy: "this matchup is 90% won, so prioritize next week since that looks like a toss-up"): my remaining regular-season matchups with
    # win chance (the same model as above) and LEVERAGE = what one more point is worth to my win chance in that week, relative to a toss-up 7-day week, the same
    # scale the weekly plan uses for this week (build_week_plan.this_week_value). The plan weights next week's points by it.
    road = []
    # weeks whose NBA schedule is not out yet (NBA Cup dates TBD) project only the known games: scale both teams up to a typical week's games for the win chance
    _ag = sp.get("avg_games") or []
    _typ = float(np.median([x for x in _ag if x > 0])) if _ag else 0.0
    for g in games:
        if g["done"] or my not in (g["a"], g["b"]) or g["week"] > REG_LAST:
            continue
        o = g["b"] if g["a"] == my else g["a"]
        pm, po = mu.get((my, g["week"])), mu.get((o, g["week"]))
        if pm is None or po is None:
            continue
        d = lens.get(g["week"], 7)
        ag = _ag[g["week"] - 1] if len(_ag) >= g["week"] else _typ
        partial = bool(_typ and ag < 0.8 * _typ * d / 7.0)
        if partial and ag > 0:
            k_ = _typ * d / 7.0 / ag
            pm, po = pm * k_, po * k_
        sig = wpm["sigma"].get(str(d)) or sig7 * (d / 7.0) ** 0.5
        x = wpm["beta"] * (pm - po) / sig
        road.append({"week": g["week"], "opp": o, "opp_abbrev": teams[o], "days": d, "me": round(pm), "them": round(po), "partial": partial,
                     "wp": round(0.5 * (1 + math.erf(x / math.sqrt(2))), 3), "lev": round(math.exp(-x * x / 2) * sig7 / sig, 2)})
    out["road"] = sorted(road, key=lambda r: r["week"])
    st = season_table(ids, games)
    for t in out["teams"]:
        t.update(st[t["id"]])
    # clinched / eliminated: certain, not simulated. Ties in wins are treated as going against the team (the points-for tiebreak is not settled yet),
    # and games between two rivals are ignored (both may still win them), so a tag can come a little late but is never wrong.
    rem = {t: sum(1 for _, a, b in pairs if t in (a, b)) for t in ids}
    tie = {t: st[t]["t"] for t in ids}
    for t in out["teams"]:
        me = t["id"]
        floor, ceil = wins[me], wins[me] + tie[me] + rem[me]
        can_reach = sum(1 for u in ids if u != me and wins[u] + tie[u] + rem[u] >= floor)
        beyond = sum(1 for u in ids if u != me and wins[u] > ceil)
        t["clinch"] = "bye" if can_reach <= 1 else ("playoffs" if can_reach <= 5 else None)
        t["elim"] = beyond >= 6
        t["games_left"] = rem[me]
        if BR:                                        # seeds are settled: in or out is known, and a team that lost its playoff game is out
            s_ = BR["seeds"].index(me)
            t["clinch"] = "bye" if s_ < 2 else ("playoffs" if s_ < 6 else None)
            t["elim"] = s_ >= 6 or knocked_out(me, BR)
            if t["elim"]:
                t["clinch"] = None
    out["teams"].sort(key=lambda x: -x["made"])
    # TITLE WEIGHTS (study #6, playoff_schedule_study.py): how much a point in each playoff week is worth to MY title odds compared with a regular-season point,
    # measured the same way (+20 points in one week, common random numbers). The weekly plan uses them in playoff-prep mode (the last 6 weeks).
    try:
        reg_all = sorted({w for w, _, _ in pairs})
        reg_ws = reg_all[::max(1, len(reg_all) // 6)][:6]           # up to 6 regular-season weeks spread over what is left
        def _dt(w, bump=20.0):
            m2 = dict(mu)
            m2[(my, w)] = m2.get((my, w), 0.0) + bump
            return (float(simulate(ids, wins, pf, pairs, m2, lens, REG_LAST, n=30000, seed=5, **PR)["title"][mi]) - t_base) * 20.0 / bump
        t_base = float(simulate(ids, wins, pf, pairs, mu, lens, REG_LAST, n=30000, seed=5, **PR)["title"][mi])
        reg_d = float(np.mean([_dt(w, 80.0) for w in reg_ws])) if reg_ws else 0.0     # a regular-season week moves the title only a little: measure with a bigger bump (less noise), per 20 points
        po_d = {w: _dt(w) for w in PO_WEEKS}
        out["title_weights"] = {str(w): round(min(40.0, max(1.0, po_d[w] / reg_d)), 1) if reg_d > 1e-5 else 1.0 for w in PO_WEEKS}
        # title odds per point (absolute): the site shows Season value as "+x% title" (study #6 part 2)
        out["title_per_pt"] = {"reg": round(max(reg_d, 0.0) / 20.0, 7), **{str(w): round(max(po_d[w], 0.0) / 20.0, 7) for w in PO_WEEKS}}
        print("title weights (playoff week vs a regular-season week):", out["title_weights"])
    except Exception as ex:
        print("title weights skipped:", repr(ex)[:100])
    write_history(out)
    (DASH / "playoff_odds.json").write_text(json.dumps(out, separators=(",", ":")), encoding="utf-8")
    print("wrote playoff_odds.json; me:", out["me"], "+25/wk:", out["me_plus25"])
    for t in out["teams"]:
        print(f"{t['abbrev']:5s} {t['wins']:2d}w  exp {t['exp_wins']:5.1f}  playoffs {t['made']:.0%}  bye {t['bye']:.0%}  title {t['title']:.1%}")


def backtest():
    teams, games = pull(2026)
    ids = sorted(teams)
    real_w, real_pf = standings(games)
    order = sorted(ids, key=lambda t: (-real_w[t], -real_pf[t]))
    made_real = {t: order.index(t) < 6 for t in ids}
    weeks = {g["week"] for g in games}
    lens = {w: next((g["n"] for g in games if g["week"] == w and g["n"]), 7) for w in weeks}
    # week-level score history per team
    hist = {t: {} for t in ids}
    for g in games:
        hist[g["a"]][g["week"]] = g["sa"]
        hist[g["b"]][g["week"]] = g["sb"]
    grid = [(150.0, 175.0), (100.0, 175.0), (200.0, 175.0), (150.0, 220.0), (100.0, 220.0), (60.0, 220.0)]
    for tau, se in grid:
        rows = []
        for c in (3, 6, 9, 12, 15):
            wins, pf = standings(games, upto=c)
            for t in ids:
                wins.setdefault(t, 0)
                pf.setdefault(t, 0.0)
            pairs = [(g["week"], g["a"], g["b"]) for g in games if g["week"] > c]
            # forecast: shrink each team's mean per-7-days score halfway to the league mean (a crude stand-in for the plan forecast)
            per7 = {t: np.mean([hist[t][w] / lens[w] * 7 for w in range(1, c + 1)]) for t in ids}
            lg = np.mean(list(per7.values()))
            mu = {(t, w): (0.5 * per7[t] + 0.5 * lg) * lens[w] / 7 for t in ids for w in weeks}
            r = simulate(ids, wins, pf, pairs, mu, lens, REG_LAST, tau=tau, sigma_e=se, bias=0.0, n=8000)
            for i, t in enumerate(ids):
                rows.append((c, float(r["made"][i]), made_real[t]))
        p = np.array([x[1] for x in rows])
        y = np.array([x[2] for x in rows], float)
        brier = np.mean((p - y) ** 2)
        bins = [(0, .2), (.2, .5), (.5, .8), (.8, 1.01)]
        cal = " ".join(f"[{lo:.1f}-{min(hi,1):.1f}: pred {p[(p>=lo)&(p<hi)].mean():.2f} act {y[(p>=lo)&(p<hi)].mean():.2f} n{((p>=lo)&(p<hi)).sum()}]" for lo, hi in bins if ((p >= lo) & (p < hi)).any())
        print(f"tau {tau:5.0f} sigma_e {se:4.0f}  Brier {brier:.4f}  {cal}")


if __name__ == "__main__":
    backtest() if "--backtest" in sys.argv else live()
