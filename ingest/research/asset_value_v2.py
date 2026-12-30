"""Keeper-count-aware ASSET VALUE, v2: empirical forecast + survival + real outcome spread.

For a player x and horizon h (seasons out):
   A_h(c) = P(still a rotation player | x) * E[ (pts/g_h - c)+ | present ]
 P(present)   logistic on age / production / minutes / pedigree (from real career outcomes, incl. retirements)
 pts/g | present   ridge forecast + the EMPIRICAL residual spread for that age group (keeps the skew, so
                   young high-ceiling players carry real upside instead of a symmetric bell)
   V(K) = sum_{h=1..6} delta^(h-1) * A_h(c_h(K))
   c_1 = replacement level (you always play next season)
   c_h(K), h>=2 = keep cutoff = pts/g of the (K x 12 teams)-th best player; K=0 -> no future value.
   Keepers cost nothing in this league (12 teams), only a roster slot.
Incoming prospects: same structure keyed on draft slot, draft age and pre-NBA talent percentile (small but consistent held-out gain), outcomes = past draftees.

UNIFIED PROJECTION (one path per player, feeding BOTH VOR and Asset value; see engine_blend_test.py and
prospect_engine_test.py for the held-out tests behind the weights):
  veterans:  E_h = w*ridge_h + (1-w)*Kalman_h,  w = 0.75 for next season, 0.5 after
  prospects: E_h = (1-L)*empirical_h + L*(Output B trajectory + ceiling calibration),  L = 0.4 for picks <=10, tapering to 0 at 16+
Optional transparent scouting lever: ingest/research/prospect_overrides.json {"Name": {"equivalent_pick": n}}.

Out-of-sample test vs "current output persists", then compared with the two anchors.
Usage: python asset_value_v2.py -> data/asset_value.csv
"""
import json
import os
import re
import sys
import unicodedata
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parent
D = ROOT / "data"
NTEAMS, H, REPL, LAST_YR, DELTA = 12, 10, 22.0, int(pd.read_csv(Path(__file__).resolve().parent / "data" / "breakout_panel_ctx2.csv", usecols=["yr"])["yr"].max()), 0.95  # 10-season horizon (dynasty standard; was 6), 5%/yr discount
# how the rookie team-situation boost is used: "decay" = years 1-3 with the measured fade (default); "carry" = year 1 only, and that
# boosted year-1 level becomes the baseline every later season builds on (level shift for all years). Variant files get a _carry suffix.
CTX_MODE = os.environ.get("CTX_MODE", "decay")
SFX = "_carry" if CTX_MODE == "carry" else ""
H_VAL = int(os.environ.get("H_VAL", H))   # seasons summed into ASSET VALUE (the paths themselves, and the career graph, still run H = 10 seasons)
if H_VAL != H:
    SFX += f"_h{H_VAL}"

# ------------------------------------------------------------------ vet panel with outcomes at +1..+6
panel = pd.read_csv(D / "breakout_panel_ctx2.csv")
panel["logpick"] = np.log(panel["draft_pick"].clip(1, 61))
panel["young"] = (panel["AGE"] <= 24) * (24 - panel["AGE"])
fp = panel.set_index(["PLAYER_ID", "yr"])
for h in range(1, H + 1):
    idx = pd.MultiIndex.from_arrays([panel["PLAYER_ID"], panel["yr"] + h])
    f, g, m = (fp[c].reindex(idx).to_numpy() for c in ("fpg", "GP", "mpg"))
    present = ((g >= 10) & (m >= 8)).astype(float)
    obs = panel["yr"].to_numpy() + h <= LAST_YR
    panel[f"pres{h}"] = np.where(obs, present, np.nan)
    panel[f"v{h}"] = np.where(obs & (present == 1), f, np.nan)  # pts/g given present

F = ["fpg", "AGE", "young", "mpg", "late_mpg", "late_fpg", "late_fp_per36", "USG_PCT", "PIE", "logpick", "exp", "d_fpg", "d_mpg"]
# TEAM SITUATION (held-out tests: vets +2% next-season accuracy, +4% for players who changed teams; fades after year 1):
# did he move, and how much production/minutes are vacated at his team net of arrivals
S = ["moved", "dest_net_usg", "dest_vac_min"]
FH = lambda h: F + S if h == 1 else F
POOL = panel[(panel["GP"] >= 20) & (panel["mpg"] >= 10)].copy()
AGEB = lambda a: np.digitize(a, [22.5, 25.5, 29.5])  # 4 age groups


def rg():
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=10))


def lg():
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=0.5, max_iter=2000))


class Forecaster:
    """fit on vet rows; predict A_h(c) for any rows. `asof` masks outcomes not yet observable."""

    def __init__(self, train, asof=None, hmax=H):
        self.m, self.s, self.res = {}, {}, {}
        for h in range(1, hmax + 1):
            t = train.copy()
            if asof is not None:
                ok = t["yr"] + h <= asof
                t = t[ok]
            pres = t[t[f"pres{h}"].notna()]
            if len(pres) < 200:
                continue
            self.s[h] = lg().fit(pres[F], pres[f"pres{h}"].astype(int))
            pv = pres[pres[f"pres{h}"] == 1]
            self.m[h] = rg().fit(pv[FH(h)], pv[f"v{h}"])
            r = pv[f"v{h}"].to_numpy() - self.m[h].predict(pv[FH(h)])
            b = AGEB(pv["AGE"].to_numpy())
            self.res[h] = {g: r[b == g] for g in range(4)}

    def value(self, X, age, h, c, mu=None):
        """A_h(c) per row; c scalar; mu optionally overrides the ridge mean (used for the unified path)"""
        if h not in self.m:
            return np.zeros(len(X))
        mu = self.m[h].predict(X[FH(h)]) if mu is None else mu
        ps = self.s[h].predict_proba(X[F])[:, 1]
        b = AGEB(age)
        out = np.zeros(len(X))
        for g in range(4):
            sel = b == g
            if not sel.any():
                continue
            rr = self.res[h][g] if len(self.res[h][g]) > 30 else np.concatenate(list(self.res[h].values()))
            rr = rr[:: max(1, len(rr) // 300)]
            out[sel] = ps[sel] * np.maximum(mu[sel, None] + rr[None, :] - c, 0).mean(axis=1)
        return out


# ------------------------------------------------------------------ out-of-sample test
print("== analog-free empirical forecast vs 'current output persists'  (test base years 2015-2019, trained only on outcomes observable then)")
rows = []
for ty in (2015, 2016, 2017, 2018, 2019):
    test = POOL[POOL["yr"] == ty]
    fc = Forecaster(POOL[POOL["yr"] < ty], asof=ty, hmax=4)
    for h in (1, 2, 3, 4):
        real = np.where(np.isnan(test[f"pres{h}"]), np.nan, np.where(test[f"pres{h}"] == 1, test[f"v{h}"], 0.0))
        ok = ~np.isnan(real)
        for c in (22.0, 35.0, 45.0):
            pa = fc.value(test, test["AGE"].to_numpy(), h, c)
            pn = np.maximum(test["fpg"].to_numpy() - c, 0)
            rr = np.maximum(real - c, 0)
            rows.append(dict(h=h, c=c, rho_model=spearmanr(pa[ok], rr[ok])[0], rho_naive=spearmanr(pn[ok], rr[ok])[0],
                             rmse_model=float(np.sqrt(np.mean((pa[ok] - rr[ok]) ** 2))), rmse_naive=float(np.sqrt(np.mean((pn[ok] - rr[ok]) ** 2)))))
print(pd.DataFrame(rows).groupby(["h", "c"]).mean().round(3).to_string())

# ------------------------------------------------------------------ live vets
fc = Forecaster(POOL[POOL["yr"] < LAST_YR])
live = POOL[POOL["yr"] == LAST_YR].reset_index(drop=True)
# Players who missed (most of) last season have no qualifying LAST_YR row and used to get no valuation at all. Re-anchor them on their most recent
# qualifying season (up to 3 back): same features, age and experience advanced by the seasons missed. (Their injury history is not penalised beyond
# what the age/level features already carry.)
_stale = []
for _gap in (1, 2, 3):
    _r = POOL[(POOL["yr"] == LAST_YR - _gap) & ~POOL["PLAYER_ID"].isin(live["PLAYER_ID"]) & ~POOL["PLAYER_ID"].isin([x["PLAYER_ID"].iloc[0] for x in _stale] if _stale else [])].copy()
    if len(_r):
        _r["AGE"] = _r["AGE"] + _gap
        if "exp" in _r.columns:
            _r["exp"] = _r["exp"] + _gap
        _r["yr"] = LAST_YR
        _r["stale_gap"] = _gap
        _stale.extend([g for _, g in _r.groupby("PLAYER_ID")])
if _stale:
    _st = pd.concat(_stale)
    _cur = set(pd.read_csv(D / "espn_adp.csv").query("season_id == @LAST_YR + 2")["PLAYER_ID"].dropna().astype(int))
    _st = _st[_st["PLAYER_ID"].isin(_cur)]        # only players still in the current ESPN pool (drops retired / out of the league)
    print(f"re-anchored {len(_st)} players who missed last season on an earlier qualifying season")
    live = pd.concat([live, _st], ignore_index=True)
live_age_next = live["AGE"].to_numpy() + 1

from build_breakout_context import situation_features  # noqa: E402
from team_abbr import FIX as _ABBR_FIX  # noqa: E402
from team_context import prep_panel, team_context  # noqa: E402

_espn = pd.read_csv(D / "espn_adp.csv")
_espn = _espn[(_espn["season_id"] == LAST_YR + 2) & _espn["PLAYER_ID"].notna()].copy()
_espn["PLAYER_ID"] = _espn["PLAYER_ID"].astype(int)
_espn["abbr"] = _espn["pro_team"].replace(_ABBR_FIX)
_a2id = panel.dropna(subset=["team_id"]).drop_duplicates("team").set_index("team")["team_id"].to_dict()
_espn["team_id_now"] = _espn["abbr"].map(_a2id)
_espn = _espn.sort_values("adp").drop_duplicates("PLAYER_ID")
_lp = panel[panel["yr"] == LAST_YR].drop(columns=["team_id_next", "team_next", "moved", "dest_net_usg", "dest_vac_min", "coach_change"], errors="ignore")
_lp = _lp.merge(_espn[["PLAYER_ID", "team_id_now"]].rename(columns={"team_id_now": "team_id_next"}), on="PLAYER_ID", how="left")
_lp["totmin"] = _lp["totmin"].fillna(0)
_lp = situation_features(_lp, None)
live = live.drop(columns=S, errors="ignore").merge(_lp[["PLAYER_ID"] + S], on="PLAYER_ID", how="left")
_pp = prep_panel(panel)
_lpp = _pp[_pp["yr"] == LAST_YR].merge(_espn[["PLAYER_ID", "team_id_now"]], on="PLAYER_ID", how="left")
LIVE_CTX = team_context(_lpp, LAST_YR, "team_id_now")  # 2026-27 team situation for every team

# ------------------------------------------------------------------ prospects: draft-slot model
u = pd.read_csv(D / "rookie_model_dataset_unified.csv")[["PLAYER_ID", "player", "real_draft_year", "real_draft_number", "draft_age", "talent_pctile"]].drop_duplicates("PLAYER_ID")
sb = pd.read_csv(D / "player_season_base.csv")
sb["yr"] = sb["SEASON"].str[:4].astype(int)
sb = sb.sort_values("GP", ascending=False).drop_duplicates(["PLAYER_ID", "yr"])
sb["fpg"] = (sb["PTS"] + 1.5 * sb["REB"] + 2 * sb["AST"] + 3 * sb["STL"] + 3 * sb["BLK"] + sb["FG3M"] + 2 * sb["FTM"]
             - sb["FTA"] - sb["TOV"] + 3 * sb["TD3"]) / sb["GP"].replace(0, np.nan)
sb["mpg"] = sb["MIN"] / sb["GP"].replace(0, np.nan)
sf = sb.set_index(["PLAYER_ID", "yr"])
hd = u[(u["real_draft_year"] >= 2010)].copy()
hd["logpick"] = np.log(hd["real_draft_number"].fillna(61).clip(1, 61))
hd["dage"] = hd["draft_age"].fillna(hd["draft_age"].median())
hd["talent"] = hd["talent_pctile"].fillna(hd["talent_pctile"].median())
hd["is1"] = (hd["real_draft_number"] == 1).astype(float)  # #1 overall pick = its own tier (held-out validated)
for h in range(1, H + 1):  # h=1 is the rookie season
    idx = pd.MultiIndex.from_arrays([hd["PLAYER_ID"], hd["real_draft_year"].astype(int) + h - 1])
    f, g, m = (sf[c].reindex(idx).to_numpy() for c in ("fpg", "GP", "mpg"))
    present = ((g >= 10) & (m >= 8)).astype(float)
    obs = hd["real_draft_year"].to_numpy() + h - 1 <= LAST_YR
    hd[f"pres{h}"] = np.where(obs, present, np.nan)
    hd[f"v{h}"] = np.where(obs & (present == 1), f, np.nan)
_gl = pd.read_csv(D / "kalman_input.csv", usecols=["PLAYER_ID", "SEASON", "GAME_DATE", "TEAM"])
_gl["sy"] = _gl["SEASON"].str[:4].astype(int)
_first = _gl.sort_values("GAME_DATE").groupby(["PLAYER_ID", "sy"]).first().reset_index()
_abbr_id = panel.dropna(subset=["team_id"]).drop_duplicates(["team", "yr"]).set_index(["team", "yr"])["team_id"].to_dict()
_open = {}
_open_all = []
for _cls in sorted(hd["real_draft_year"].unique()):
    _cls = int(_cls)
    if _cls - 1 < panel["yr"].min() or _cls > LAST_YR:
        continue
    _ctx = team_context(_pp, _cls - 1)
    for _r in _first[_first["sy"] == _cls].itertuples():
        _tid = _abbr_id.get((_r.TEAM, _cls))
        if _tid is not None and int(_tid) in _ctx.index:
            _open[(_r.PLAYER_ID, _cls)] = float(_ctx.loc[int(_tid), "open_fp"])
    _open_all.extend(_ctx["open_fp"].tolist())
_omu, _osd = float(np.mean(_open_all)), float(np.std(_open_all))
OPEN_CLIP = lambda x: np.clip(x, _omu - 2 * _osd, _omu + 2 * _osd)  # cap at +/-2 sd: no extrapolating past the historical range
hd["open"] = OPEN_CLIP(np.array([_open.get((pid, int(c)), np.nan) for pid, c in zip(hd["PLAYER_ID"], hd["real_draft_year"])], dtype=float))
hd["open_top"] = hd["open"] * (hd["real_draft_number"].fillna(61) <= 15)  # lottery picks get the minutes: their effect is larger
PF = ["logpick", "dage", "talent", "is1"]
PFH = lambda h: PF + ["open", "open_top"] if (h == 1 if CTX_MODE == "carry" else h <= 3) else PF  # rookie-team opportunity: +3.8/+2.5/+1.9 pts/g per sd in yrs 1/2/3, fading after (held-out gain in yrs 1-2)
pm, ps_, pres_res = {}, {}, {}
for h in range(1, H + 1):
    t = hd[hd[f"pres{h}"].notna()]
    ps_[h] = lg().fit(t[PF], t[f"pres{h}"].astype(int))
    pv = t[t[f"pres{h}"] == 1]
    pm[h] = rg().fit(pv[PFH(h)], pv[f"v{h}"])
    r = pv[f"v{h}"].to_numpy() - pm[h].predict(pv[PFH(h)])
    tier = np.digitize(np.exp(pv["logpick"].to_numpy()), [4, 11, 31])
    pres_res[h] = {g_: r[tier == g_] for g_ in range(4)}


def prospect_value(picks, ages, h, c, mu=None):
    X = pd.DataFrame({"logpick": np.log(np.clip(picks, 1, 61)), "dage": ages, "talent": pr_talent, "is1": (np.asarray(picks) == 1).astype(float), "open": pr_open, "open_top": pr_open * (np.asarray(picks) <= 15)})
    p = ps_[h].predict_proba(X[PF])[:, 1]
    mu = pm[h].predict(X[PFH(h)]) if mu is None else mu
    tier = np.digitize(picks, [4, 11, 31])
    out = np.zeros(len(X))
    for g_ in range(4):
        sel = tier == g_
        if sel.any():
            rr = pres_res[h][g_] if len(pres_res[h][g_]) > 20 else np.concatenate(list(pres_res[h].values()))
            out[sel] = p[sel] * np.maximum(mu[sel, None] + rr[None, :] - c, 0).mean(axis=1)
    return out


# bring in the hub's prospects
hub = json.loads((ROOT.parent.parent / "dashboard" / "hub_data.json").read_text(encoding="utf-8"))["players"]
pros = [q for q in hub if q["kind"] == "prospect"]
# ROOKIES WHO HAVE DEBUTED (rookie_inseason_study.py, 2026-10-25): a first-year player has no NBA season for the veteran model to anchor on, so he stays on the prospect
# engine for his whole rookie season and his games so far update it (below, after the paths are built). Before this, a rookie's first game moved him to the veteran
# side, where he fell back to a weak start plus 2-3 games (Peterson 37.2 -> 22.9, Lendeborg 23.0 -> 42.8).
ROOKIE_CLASS = LAST_YR + 1
_rk = u[u["real_draft_year"] == ROOKIE_CLASS].dropna(subset=["PLAYER_ID"]).assign(PLAYER_ID=lambda x: x["PLAYER_ID"].astype(int)).set_index("PLAYER_ID")
_have = {int(q["id"][1:]) for q in pros} | set(live["PLAYER_ID"].astype(int))
for q in hub:
    _pid = int(q["id"][1:])
    if q["kind"] == "current" and _pid in _rk.index and _pid not in _have:
        _r = _rk.loc[_pid]
        pros.append({"player": q["player"], "id": f"p{_pid}", "age": q.get("age"), "debuted": True,
                     "pick": int(_r["real_draft_number"]) if pd.notna(_r["real_draft_number"]) and _r["real_draft_number"] < 61 else None,
                     "talent_pctile": float(_r["talent_pctile"]) if pd.notna(_r["talent_pctile"]) else None})
print(f"rookies who have debuted, kept on the prospect engine: {sum(1 for q in pros if q.get('debuted'))}")
_ovr_path = ROOT / "prospect_overrides.json"
OVR = json.loads(_ovr_path.read_text(encoding="utf-8")) if _ovr_path.exists() else {}
pr_pick_actual = np.array([q["pick"] if q.get("pick") else 61 for q in pros], dtype=float)
pr_pick = np.array([float(OVR.get(q["player"], {}).get("equivalent_pick", a)) for q, a in zip(pros, pr_pick_actual)], dtype=float)
for q, a, e in zip(pros, pr_pick_actual, pr_pick):
    if a != e:
        print(f"  OVERRIDE: {q['player']} valued as pick #{e:.0f} instead of #{a:.0f} ({OVR[q['player']].get('note', '')})")
pr_age = np.array([q["age"] if q.get("age") else 20.5 for q in pros], dtype=float)
_teams = pd.concat([pd.read_csv(f) for f in sorted(ROOT.glob("prospect_teams_*.csv"))]).drop_duplicates("player", keep="last").set_index("player")["team"].to_dict()
pr_team = [_teams.get(q["player"]) for q in pros]
pr_open_raw = np.array([float(LIVE_CTX.loc[int(_a2id[t]), "open_fp"]) if (t in _a2id and int(_a2id[t]) in LIVE_CTX.index) else np.nan for t in pr_team], dtype=float)
pr_open = OPEN_CLIP(pr_open_raw)
pr_talent = np.array([q["talent_pctile"] if q.get("talent_pctile") is not None else hd["talent"].median() for q in pros], dtype=float)


# ------------------------------------------------------------------ UNIFIED projection paths
import ast

kt = pd.read_csv(D / "current_player_trajectories.csv")
ktm = dict(zip(kt["PLAYER_ID"], kt["trajectory"].apply(ast.literal_eval)))
kal_v = np.full((len(live), H), np.nan)
for i, pid in enumerate(live["PLAYER_ID"]):
    t = ktm.get(pid)
    if t:
        kal_v[i, : min(H, len(t))] = t[:H]
W_VET = lambda h: 0.75 if h == 1 else 0.5
E_v = np.full((len(live), H), np.nan)
for h in range(1, H + 1):
    ridge_mu = fc.m[h].predict(live[FH(h)])
    a = kal_v[:, h - 1]
    E_v[:, h - 1] = np.where(np.isnan(a), ridge_mu, W_VET(h) * ridge_mu + (1 - W_VET(h)) * a)

# SCOUTING-INFORMATION UPLIFT for young elite-pedigree players (top-5 pick, age <= 21). Calibrated, NOT a validated production effect:
# after the 10-season horizon these players still sat below BOTH independent expert sources (mean rank 44 vs Hashtag 32, RotoWire 40 at
# full dynasty); +3 pts/g every season puts the group between the two outlets at 5 keepers and at full dynasty (39 / 35; see
# elite_talent_shift_test.py). The market's own later re-ranking also moved young players up ~25 spots relative to established ones.
def smooth_tail(E, start=5):
    """each season beyond the 5th has its own fitted model, which adds a few points of season-to-season noise to the far path;
    a light 1-2-1 smoothing over seasons 6+ removes it without touching the first five seasons"""
    S = E.copy()
    for j in range(start, E.shape[1] - 1):
        S[:, j] = 0.25 * E[:, j - 1] + 0.5 * E[:, j] + 0.25 * E[:, j + 1]
    return S


E_v = smooth_tail(E_v)
ELITE_UPLIFT = float(os.environ.get("ELITE_UPLIFT", "3.0"))
elite_v = (np.round(np.exp(live["logpick"].to_numpy())) <= 5) & (live_age_next <= 21.5)
# NOTE: the scouting prior is applied ONLY when pricing (asset value / ceiling asset value), never to the projected pts/g paths,
# peaks or VOR shown on the site -- those stay the unadjusted model output.

pt = pd.read_csv(D / "prospect_trajectories.csv")
ptm = dict(zip(pt["PLAYER_ID"], pt["trajectory"].apply(ast.literal_eval)))
_cal = json.loads((D / "prospect_calibration.json").read_text(encoding="utf-8"))


def cal_traj(traj, pick):
    if pick > 15:
        return list(traj)
    taper = float(np.clip((16 - pick) / 6.0, 0.0, 1.0))
    out = []
    for k, v in enumerate(traj):
        a, b, c = _cal["coef"][str(min(k, _cal["max_k"]))]
        out.append(max(v + taper * (a + b * float(np.log(pick)) + c * float(pick == 1)), 0.0))
    return out


A_p = np.full((len(pros), H), np.nan)
for i, (q, pk) in enumerate(zip(pros, pr_pick)):
    t = ptm.get(int(q["id"][1:]))
    if t:
        A_p[i, : min(H, len(t))] = cal_traj(t[:H], pk)
Xp = pd.DataFrame({"logpick": np.log(np.clip(pr_pick, 1, 61)), "dage": pr_age, "talent": pr_talent, "is1": (pr_pick == 1).astype(float), "open": pr_open, "open_top": pr_open * (pr_pick <= 15)})
lam = 0.4 * np.clip((16 - pr_pick) / 6.0, 0.0, 1.0)
E_p = np.full((len(pros), H), np.nan)
for h in range(1, H + 1):
    Bh = pm[h].predict(Xp[PFH(h)])
    Bh0 = pm[h].predict(Xp.assign(open=np.nan, open_top=np.nan)[PFH(h)])  # same model with a league-average team (median fill)
    a = A_p[:, h - 1] + (Bh - Bh0)                        # the team-situation effect applies to both engines
    E_p[:, h - 1] = np.where(np.isnan(A_p[:, h - 1]), Bh, (1 - lam) * Bh + lam * a)
E_p = smooth_tail(E_p)
# IN-SEASON UPDATE FOR ROOKIES (rookie_inseason_study.py: 542 rookies, draft classes 2010-2025, each class predicted by a model fit without it).
# Rest of the rookie season = a + b x prospect projection + c x his points per game so far, with a/b/c by games played (interpolated between the fitted checkpoints).
# Early games carry real information about role and minutes (after 2 games they already get about half the weight; held-out error 6.2 vs 7.7 for the projection
# alone), and the intercept carries the acclimation: rookies score about +5 pts/g more over the rest of the season than in their first games.
# Later seasons move by a share of the surprise so far (early pts/g - projection): 0.28 after 1 game, 0.47 after 5, 0.70 after 41, fitted on season two.
RK_N = [1, 2, 3, 5, 8, 12, 20, 30, 41]
RK_A = [4.041, 4.624, 5.768, 5.47, 4.804, 4.43, 4.327, 4.735, 4.826]
RK_B = [0.572, 0.427, 0.305, 0.263, 0.24, 0.226, 0.194, 0.153, 0.118]
RK_C = [0.34, 0.477, 0.54, 0.608, 0.673, 0.699, 0.751, 0.793, 0.841]
RK_CARRY_N, RK_CARRY = [1, 2, 3, 5, 12, 20, 41], [0.28, 0.376, 0.425, 0.47, 0.537, 0.581, 0.697]
_kg = pd.read_csv(D / "kalman_input.csv", usecols=["PLAYER_ID", "SEASON", "MIN", "PTS", "REB", "AST", "STL", "BLK", "TOV", "FG3M", "FTM", "FTA", "TD3"])
_kg = _kg[(_kg["SEASON"] == f"{ROOKIE_CLASS}-{str(ROOKIE_CLASS + 1)[2:]}") & (_kg["MIN"] > 0)]
_kg["fp"] = _kg["PTS"] + 1.5 * _kg["REB"] + 2 * _kg["AST"] + 3 * _kg["STL"] + 3 * _kg["BLK"] + _kg["FG3M"] + 2 * _kg["FTM"] - _kg["FTA"] - _kg["TOV"] + 3 * _kg["TD3"]
_rk_g = _kg.groupby("PLAYER_ID")["fp"].agg(["count", "mean"])
for i, q in enumerate(pros):
    _pid = int(q["id"][1:])
    if _pid not in _rk_g.index or np.isnan(E_p[i, 0]):
        continue
    n, e = int(_rk_g.loc[_pid, "count"]), float(_rk_g.loc[_pid, "mean"])
    p0 = float(E_p[i, 0])
    a, b, c = (float(np.interp(n, RK_N, v)) for v in (RK_A, RK_B, RK_C))
    carry = float(np.interp(n, RK_CARRY_N, RK_CARRY))
    E_p[i, 0] = max(a + b * p0 + c * e, 0.0)
    E_p[i, 1:] = np.maximum(E_p[i, 1:] + carry * (e - p0), 0.0)
    print(f"  rookie update: {q['player']:24s} {n:2d} games at {e:5.1f}  projection {p0:5.1f} -> {E_p[i, 0]:5.1f} this season, later seasons {carry * (e - p0):+5.1f}")
# IN-SEASON UPDATE FOR VETERANS (season_gap_test.py, 2026-10-29, Tommy approved; Ty Jerome: path 27 this season while season DELCO was 43 after 4 games at 58).
# The path above is built before the season and barely moved with this season's games. Held out on 2016-24, from a veteran's 2nd game (the weights are the same after 2, 3, 4, 5 and 20 games): move the path toward
# season-mode DELCO by w x (season DELCO - path). This season w = 0.7 (1.0 when DELCO is 5+ above the path, 0.6 when 5+ below): rest-of-season error 6.4 -> 5.6.
# Next season 0.4 after 5 games -> 0.5 after 20 (8.0 -> 7.7 / 7.4); the season after 0.3 -> 0.4 (9.2 -> 9.1 / 8.8). Further out untested: fades by 0.7 a season.
VET_IN_N = 2
vet_in = np.zeros(len(live), dtype=bool)          # flagged so build_hub_data does not scale this season's number up to season mode a second time
_dl = pd.read_csv(D / "delco_pregame_all.csv.gz", usecols=["PLAYER_ID", "GAME_DATE", "SEASON", "after"])
_dl = _dl[_dl["SEASON"] == f"{ROOKIE_CLASS}-{str(ROOKIE_CLASS + 1)[2:]}"].sort_values("GAME_DATE").groupby("PLAYER_ID")["after"].agg(["count", "last"])
# 2026-11-25 (Tommy; delco_riser_study.py + riser_path_test.py): THIS season now moves toward season DELCO + the riser correction (kalman_vor.py RISER) with a flat
# w 0.7. Held out on 2021-25 (correction fit on 2011-21 only), rest-of-season error: after 5 games 5.56 -> 5.41, 10: 5.49 -> 5.28, 20: 5.41 -> 5.18, 30: 5.39 -> 5.16;
# risers' miss +1.9 -> +0.3. The old rule's extra push (w 1.0 when DELCO is 5+ above the path) overshoots on corrected DELCO (-1.0 to -1.3), so it is dropped.
# Next seasons (h 2+) keep the uncorrected DELCO and their weights (untested with the correction). RISER=0 restores the old rule.
try:
    _RA = pd.read_csv(D / "current_player_trajectories.csv", usecols=["PLAYER_ID", "riser_adj"]).set_index("PLAYER_ID")["riser_adj"].dropna().to_dict()
except Exception:
    _RA = {}
_RISER_ON = os.environ.get("RISER", "1") != "0" and bool(_RA)
# AGE-AWARE UPDATE (2026-12-27, Tommy re Cooper Flagg; next_season_path_validate.py / _validate2.py, forward-only 2014-26). This season and next move toward CORRECTED DELCO
# plus an age term (up under 25, down past 29); the season after is half this, half the old rule; four seasons on and later keep the old rule (the fix failed there).
# The target includes his triple-double bonus this season; productive stars 35+ keep the old rule for later seasons (the age term cut them ~3 too far, _validate3.py).
# Not used for players re-anchored after a missed season or for deep-bench levels (both untested). YOUNG_FIX=0 turns it off.
_YF = {}
if os.environ.get("YOUNG_FIX", "1") != "0" and _RISER_ON:
    _YF = {int(h): v for h, v in json.loads((D / "career_age_fix.json").read_text(encoding="utf-8"))["h"].items()}
    _tq = pd.read_csv(D / "kalman_input.csv", usecols=["PLAYER_ID", "SEASON", "MIN", "TD3"])
    _TD = (3 * _tq[(_tq["MIN"] > 0) & (_tq["SEASON"] == f"{ROOKIE_CLASS}-{str(ROOKIE_CLASS + 1)[2:]}")].groupby("PLAYER_ID")["TD3"].mean()).to_dict()
_stale_gap = live["stale_gap"].fillna(0).to_numpy() if "stale_gap" in live.columns else np.zeros(len(live))
for i, pid in enumerate(live["PLAYER_ID"]):
    pid = int(pid)
    if pid not in _dl.index or int(_dl.loc[pid, "count"]) < VET_IN_N or np.isnan(E_v[i, 0]):
        continue
    n, s_ = int(_dl.loc[pid, "count"]), float(_dl.loc[pid, "last"])
    d0 = s_ - E_v[i, 0]
    vet_in[i] = True
    before = E_v[i, :3].round(1).tolist()
    w = {1: 1.0 if d0 >= 5 else (0.6 if d0 <= -5 else 0.7), 2: float(np.interp(n, [2, 5, 20], [0.4, 0.4, 0.5])), 3: float(np.interp(n, [2, 3, 20], [0.2, 0.3, 0.4]))}
    for h in range(1, H + 1):
        wh = w[h] if h <= 3 else w[3] * 0.7 ** (h - 3)
        tgt_ = s_
        if h == 1 and _RISER_ON:
            wh, tgt_ = 0.7, max(0.0, s_ + float(_RA.get(pid, 0.0)))
        if not np.isnan(E_v[i, h - 1]):
            _p = float(E_v[i, h - 1])
            _new = _p + wh * (tgt_ - _p)
            _sc = max(0.0, s_ + float(_RA.get(pid, 0.0)))
            if h in _YF and not _stale_gap[i] and max(_p, _sc) >= 18:
                _sc += float(_TD.get(pid, 0.0))
                _c, _st, _ag = _YF[h]["coef"], _YF[h]["strength"], float(live_age_next[i])
                _alt = _p + (_sc - _p) * (_c[0] + _c[1] * n / (n + 25)) + _c[2] * min(max(25 - _ag, 0), 6) + _c[3] * min(max(_ag - 29, 0), 8)
                if h > 1:
                    _st *= 1 - min(max((_sc - 34) / 4, 0.0), 1.0) * min(max(_ag - 34, 0.0), 1.0)
                _new = _st * _alt + (1 - _st) * _new
            E_v[i, h - 1] = max(_new, 0.0)
    if abs(d0) >= 8:
        print(f"  vet in-season: {live.loc[i, 'player'] if 'player' in live.columns else pid} {n} games, season DELCO {s_:5.1f}: path {before} -> {E_v[i, :3].round(1).tolist()}")
elite_p = (pr_pick <= 5) & (pr_age <= 21.5)
# price-side copies of the paths: the same projection plus the scouting prior for young top-5 picks
EA_v = E_v + ELITE_UPLIFT * elite_v[:, None]
EA_p = E_p + ELITE_UPLIFT * elite_p[:, None]
ADJ1 = pm[1].predict(Xp[PFH(1)]) - pm[1].predict(Xp.assign(open=np.nan, open_top=np.nan)[PFH(1)])
if CTX_MODE == "carry":
    for _h in range(2, H + 1):
        E_p[:, _h - 1] += ADJ1  # the boosted year-1 level is the baseline: every later season is shifted by the same amount
_pc = pd.DataFrame({"PLAYER_ID": [int(q["id"][1:]) for q in pros], "team": pr_team, "open_fp": pr_open_raw, "open_z": (pr_open_raw - _omu) / _osd})
for _h in (1, 2, 3):
    _pc[f"adj{_h}"] = ADJ1 if CTX_MODE == "carry" else pm[_h].predict(Xp[PFH(_h)]) - pm[_h].predict(Xp.assign(open=np.nan, open_top=np.nan)[PFH(_h)])
_pc.to_csv(D / f"prospect_context{SFX}.csv", index=False)


# expected next-season value per player (for keep cutoffs): E[pts/g_1] incl. absent as 0
def mean_y1_vet():
    p = fc.s[1].predict_proba(live[F])[:, 1]
    return EA_v[:, 0] * p


def mean_y1_pro():
    X = pd.DataFrame({"logpick": np.log(np.clip(pr_pick, 1, 61)), "dage": pr_age, "talent": pr_talent, "is1": (pr_pick == 1).astype(float)})
    return EA_p[:, 0] * ps_[1].predict_proba(X[PF])[:, 1]


y1 = np.concatenate([mean_y1_vet(), mean_y1_pro()])
y1s = np.sort(y1)[::-1]
cut = lambda k: np.inf if k <= 0 else float(y1s[min(int(k * NTEAMS) - 1, len(y1s) - 1)])

# ------------------------------------------------------------------ 90th-PERCENTILE CAREER ("ceiling outcome")
# The typical career whose TOTAL value (discounted pts/g above replacement, independent of keeper count) is at the 90th
# percentile of the range of real outcomes for players like him. Real analogs supply the spread by age group / draft tier and
# the year-to-year persistence of deviations (if he hits, he hits for years).
CEIL_PCT = 90


def analog_vectors_vet():
    pool = POOL[POOL["yr"] <= LAST_YR - 6].copy()
    R, PRES = np.full((len(pool), H), np.nan), np.zeros((len(pool), H))
    for h in range(1, H + 1):
        ok = pool[f"pres{h}"].notna().to_numpy()
        mu = fc.m[h].predict(pool[FH(h)])
        PRES[:, h - 1] = np.where(ok, pool[f"pres{h}"].fillna(0).to_numpy(), 0)
        R[:, h - 1] = np.where(ok & (pool[f"pres{h}"].to_numpy() == 1), pool[f"v{h}"].to_numpy() - mu, np.nan)
    return AGEB(pool["AGE"].to_numpy() + 1), R, PRES


def analog_vectors_pro():
    pool = hd[hd["real_draft_year"] <= LAST_YR - 5].copy()
    R, PRES = np.full((len(pool), H), np.nan), np.zeros((len(pool), H))
    for h in range(1, H + 1):
        ok = pool[f"pres{h}"].notna().to_numpy()
        mu = pm[h].predict(pool[PFH(h)])
        PRES[:, h - 1] = np.where(ok, pool[f"pres{h}"].fillna(0).to_numpy(), 0)
        R[:, h - 1] = np.where(ok & (pool[f"pres{h}"].to_numpy() == 1), pool[f"v{h}"].to_numpy() - mu, np.nan)
    return np.digitize(np.exp(pool["logpick"].to_numpy()), [4, 11, 31]), R, PRES


def ceiling_paths(E, groups, pool_groups, R, PRES):
    """Expected career shape GIVEN total career value lands at the CEIL_PCT-th percentile.
    Deviations from projection are jointly normal across years with (a) each group's own spread and (b) the real,
    pooled year-to-year correlation of deviations (persistent: a hit tends to stay a hit). For score = sum_h w_h * dev_h
    (w = discount weights), E[dev | score at its z-quantile] = z * Cov w / sqrt(w' Cov w). Smooth, no injury-year artifacts;
    it is the 90th-percentile career for a player who stays in the league (retirement risk is priced separately)."""
    from scipy.stats import norm as _norm
    z = float(_norm.ppf(CEIL_PCT / 100.0))
    Rdf = pd.DataFrame(R)
    corr = Rdf.corr(min_periods=20).fillna(0.0).to_numpy().copy()
    np.fill_diagonal(corr, 1.0)
    ev, evec = np.linalg.eigh(corr)
    corr = (evec * np.clip(ev, 1e-3, None)) @ evec.T  # nearest PSD
    d = np.sqrt(np.diag(corr))
    corr = corr / np.outer(d, d)
    pooled_sd = Rdf.std().fillna(Rdf.std().mean()).to_numpy()
    w = DELTA ** np.arange(H)
    dev = {}
    for g in np.unique(groups):
        rows = pool_groups == g
        sd = Rdf[rows].std().to_numpy() if rows.sum() >= 8 else pooled_sd
        sd = np.where(np.isnan(sd), pooled_sd, sd)
        cov = np.outer(sd, sd) * corr
        dev[g] = z * (cov @ w) / np.sqrt(w @ cov @ w)
    n = len(E)
    out = np.zeros((n, H))
    for i in range(n):
        out[i, :] = np.maximum(E[i, :H] + dev[groups[i]], 0.0)
    return out


gv, Rv, Pv = analog_vectors_vet()
C_v = ceiling_paths(E_v, AGEB(live_age_next), gv, Rv, Pv)
gp_, Rp, Pp = analog_vectors_pro()
C_p = ceiling_paths(E_p, np.digitize(pr_pick, [4, 11, 31]), gp_, Rp, Pp)


def total_value(k, delta=DELTA, by_h=False):
    """asset value at k keepers summed over H_VAL seasons; by_h=True returns the running sum after every season 1..H (one column per value horizon)"""
    c_future = max(cut(k), REPL)
    v_vet = np.zeros(len(live)); v_pro = np.zeros(len(pros))
    cums = []
    for h in range(1, (H if by_h else H_VAL) + 1):
        c = REPL if h == 1 else c_future
        if not (not np.isfinite(cut(k)) and h > 1):
            wgt = delta ** (h - 1)
            v_vet += wgt * fc.value(live, live_age_next, h, c, mu=EA_v[:, h - 1])
            v_pro += wgt * prospect_value(pr_pick, pr_age, h, c, mu=EA_p[:, h - 1])
        cums.append(np.concatenate([v_vet, v_pro]))
    return cums if by_h else np.concatenate([v_vet, v_pro])


res = pd.DataFrame({"player": list(live["PLAYER_NAME"]) + [q["player"] for q in pros],
                    "PLAYER_ID": list(live["PLAYER_ID"]) + [int(q["id"][1:]) for q in pros],
                    "age": np.concatenate([live_age_next, pr_age]),
                    "kind": ["current"] * len(live) + ["prospect"] * len(pros)})
Ks = (0, 1, 3, 5, 8, 19)  # shown in the printed diagnostics
for k in range(20):       # all keeper counts the dashboard slider can pick
    res[f"av{k}"] = total_value(k)
res["exp_y1"] = y1
res.to_csv(D / f"asset_value{SFX}.csv", index=False)
# VALUE HORIZON (2026-11-12, Tommy): the site picks how many seasons count (site_settings.json "horizon", 1-10); every horizon x keeper count, for the slider and the nightly pick
_byh = res[["PLAYER_ID"]].copy()
for k in range(20):
    for h, v in enumerate(total_value(k, by_h=True), start=1):
        _byh[f"h{h}_{k}"] = np.round(v, 2)
_byh.to_csv(D / f"asset_value_byh{SFX}.csv", index=False)


def ceiling_asset(C, k, by_h=False):
    """asset value of the 90th-percentile career treated as the realized path (no extra spread): sum of discounted
    surplus over the keep cutoff in each year he clears it -- same rules as total_value (by_h: running sum after each season)"""
    out = np.zeros(len(C))
    cums = []
    c_future = max(cut(k), REPL)
    for h in range(1, (H if by_h else H_VAL) + 1):
        if not (not np.isfinite(cut(k)) and h > 1):
            c = REPL if h == 1 else c_future
            out = out + DELTA ** (h - 1) * np.maximum(C[:, h - 1] - c, 0.0)
        cums.append(out.copy())
    return cums if by_h else out


C_all = np.vstack([C_v, C_p])
C_price = C_all + ELITE_UPLIFT * np.concatenate([elite_v, elite_p])[:, None]  # ceiling asset value is priced with the same prior; the path itself is not shifted
cp = pd.DataFrame(C_all, columns=[f"C{h}" for h in range(1, H + 1)])
cp["PLAYER_ID"] = list(live["PLAYER_ID"]) + [int(q["id"][1:]) for q in pros]
for k in range(20):
    cp[f"CA{k}"] = ceiling_asset(C_price, k)
cp.to_csv(D / f"ceiling_paths{SFX}.csv", index=False)
_cbyh = cp[["PLAYER_ID"]].copy()
for k in range(20):
    for h, v in enumerate(ceiling_asset(C_price, k, by_h=True), start=1):
        _cbyh[f"h{h}_{k}"] = np.round(v, 2)
_cbyh.to_csv(D / f"ceiling_byh{SFX}.csv", index=False)
up = pd.DataFrame(np.vstack([E_v, E_p]), columns=[f"E{h}" for h in range(1, H + 1)])
up["PLAYER_ID"] = list(live["PLAYER_ID"]) + [int(q["id"][1:]) for q in pros]
up["kind"] = ["current"] * len(live) + ["prospect"] * len(pros)
up["inseason"] = list(vet_in) + [False] * len(pros)        # this season's number already updated with this season's games (veterans, in-season update above)
for h in range(1, H + 1):
    up[f"K{h}"] = np.concatenate([kal_v[:, h - 1], A_p[:, h - 1]])
up.to_csv(D / f"unified_paths{SFX}.csv", index=False)


def nn_(n):
    n = unicodedata.normalize("NFKD", str(n)).encode("ascii", "ignore").decode()
    n = re.sub(r"\b(jr|sr|ii|iii|iv)\b\.?", "", n, flags=re.I)
    return re.sub(r"\s+", " ", re.sub(r"[^a-z ]", "", n.lower())).strip()


res["norm"] = res["player"].apply(nn_)
dyn = pd.read_csv(D / "hashtag_dynasty_latest.csv"); dyn["norm"] = dyn["player"].apply(nn_)
adp = pd.read_csv(D / "espn_adp.csv"); adp = adp[(adp["season_id"] == __import__("season").current_season_id()) & adp["adp"].notna() & adp["PLAYER_ID"].notna()]
adp["PLAYER_ID"] = adp["PLAYER_ID"].astype(int)
res = res.drop_duplicates("norm").merge(dyn[["norm", "rank"]].rename(columns={"rank": "dyn"}), on="norm", how="left")
res = res.merge(adp.sort_values("adp").drop_duplicates("PLAYER_ID")[["PLAYER_ID", "adp"]], on="PLAYER_ID", how="left")
dm, am = res[res["dyn"].notna()], res[res["adp"].notna()]
print(f"\n== agreement with anchors (Spearman); dynasty n={len(dm)}, ESPN ADP n={len(am)}   [old approach: VOR@K=19 0.786 / y1 0.853]")
for k in Ks:
    print(f"  K={k:2d} (keep cutoff {cut(k):5.1f} pts/g): vs dynasty {-spearmanr(dm[f'av{k}'], dm['dyn'])[0]:.3f} | vs ESPN ADP {-spearmanr(am[f'av{k}'], am['adp'])[0]:.3f}")
young, old = dm[dm["age"] <= 22], dm[dm["age"] >= 31]
for k in (0, 5, 19):
    print(f"  K={k:2d}: within young(<=22, n={len(young)}) vs dynasty {-spearmanr(young[f'av{k}'], young['dyn'])[0]:.3f} | within old(>=31, n={len(old)}) {-spearmanr(old[f'av{k}'], old['dyn'])[0]:.3f}")
print(f"\n  {'':20s}" + "".join(f"K={k:<4d}" for k in Ks) + "  | real: ADP  dynasty")
for w in ["Cameron Boozer", "Cooper Flagg", "Dylan Harper", "AJ Dybantsa", "Jalen Johnson", "Victor Wembanyama", "Nikola Jokić", "Kevin Durant", "Stephen Curry", "LeBron James"]:
    r = res[res["player"] == w]
    if r.empty:
        continue
    ranks = [int((res[f"av{k}"] > r[f"av{k}"].iloc[0]).sum() + 1) for k in Ks]
    print(f"  {w:20s}" + "".join(f"{x:<6d}" for x in ranks) + f"  | {r['adp'].iloc[0] if pd.notna(r['adp'].iloc[0]) else float('nan'):6.0f} {r['dyn'].iloc[0] if pd.notna(r['dyn'].iloc[0]) else float('nan'):7.0f}")
print("\n== top 20 by asset value at K=0 / K=5 / K=19")
tops = {k: res.sort_values(f"av{k}", ascending=False).head(20)["player"].tolist() for k in (0, 5, 19)}
for i in range(20):
    print(f"  {i+1:2d}  " + " | ".join(f"{tops[k][i]:24s}" for k in (0, 5, 19)))
