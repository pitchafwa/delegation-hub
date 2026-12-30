"""Build the unified Fantasy Hub dashboard data: current NBA players +
incoming prospects, on the SAME trajectory/VOR scale (the validated
Kalman engine + opportunity-cost framework), replacing the old prospect-only
"beat draft order" ranking view. Trajectories are shipped raw so the
dashboard can recompute VOR live for any keeper-count assumption, not just
the K=3 default baked in here.

Real data-quality fixes in this pass (from Tommy's review of v1):
- Current players filtered to ROSTER_STATUS==1 (real active roster flag) --
  v1 included retired players (Shaquille O'Neal at 1.9 PPG) with no filter.
- Prospects filtered to (a) not already a current player -- v1 had 963 of
  1042 "prospects" duplicating an already-active player with a stale,
  lower pre-debut projection instead of their real current numbers -- and
  (b) a real recency cutoff (draft year >= 2025), since a decade-old
  draftee who never reached the NBA has no real fantasy relevance today.
- Real ESPN multi-position eligibility (pull_espn_positions.py) instead of
  NBA Stats' single-position field, which undersells real flexibility.
- Team logos (ESPN's public CDN) + real, standing injury-risk tier
  (generalized from injury_risk_flag.py's single-team version).
- Calendar-year trajectory labels instead of unlabeled "Y1..Y7".
"""
import sys

sys.stdout.reconfigure(encoding="utf-8")

import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
import os as _os
CTX_MODE = _os.environ.get("CTX_MODE", "decay")
SFX = "_carry" if CTX_MODE == "carry" else ""
OUT_PATH = ROOT.parent.parent / "dashboard" / f"hub_data{SFX}.json"

OPP_FLOOR, OPP_AMP, OPP_TAU = 14.84, 20.37, 19.96
HORIZON_YEARS = 10
from season import current_season_id, current_season_str
CURRENT_SEASON_END_YEAR = current_season_id()  # 2027 for the 2026-27 season; follows the calendar
PATH_SEASON = int(pd.read_csv(ROOT / "data" / "breakout_panel_ctx2.csv", usecols=["yr"])["yr"].max()) + 2      # the season the paths start in: the one after the newest finished season in the models
PROSPECT_RECENCY_CUTOFF = CURRENT_SEASON_END_YEAR - 2  # drop draft classes older than this that never became a current player

# ESPN's team-logo CDN slug differs from the NBA API's own abbreviation for
# a handful of teams -- explicit map rather than guessing.
ESPN_LOGO_SLUG = {
    "GSW": "gs", "NOP": "no", "NYK": "ny", "SAS": "sa", "UTA": "utah", "WAS": "wsh",
}


def logo_url(abbr):
    if not abbr or pd.isna(abbr):
        return None
    slug = ESPN_LOGO_SLUG.get(abbr, abbr.lower())
    return f"https://a.espncdn.com/i/teamlogos/nba/500/{slug}.png"


def round_or_none(v, nd=4):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return None
    return round(float(v), nd)


bio = pd.read_csv(ROOT / "data" / "player_bio.csv")


def parse_height(h):
    if not isinstance(h, str) or "-" not in h:
        return None
    try:
        ft, inch = h.split("-")
        return int(ft) * 12 + int(inch)
    except ValueError:
        return None


bio["height_in"] = bio["HEIGHT"].apply(parse_height)

espn_pos = pd.read_csv(ROOT / "data" / "espn_positions.csv")
# ESPN's CURRENT NBA team per player (pull_espn_positions.py; blank for unsigned free agents). Current players' `team` used to come only from their last box-score game, which is
# stale after every offseason trade/signing (2026-10-10: 190 of 360 matched players differed from ESPN, e.g. Giannis MIL vs MIA), so ESPN wins and the old value is kept as team_last.
ESPN_TEAM = {int(r.PLAYER_ID): r.pro_team for r in espn_pos.itertuples() if pd.notna(r.pro_team)}
import trade_adjust
TRADE_ADJ = trade_adjust.load()              # changed NBA teams in season: his this-season number moves with how good the new team is; keeper values are untouched
ESPN_UNSIGNED = {int(r.PLAYER_ID) for r in espn_pos.itertuples() if pd.isna(r.pro_team)}      # ESPN lists them with no NBA team (unsigned free agents): the hub keeps their last team

# --- real, standing injury-risk tier for EVERY player (generalized from
# injury_risk_flag.py, which only computed this for Tommy's own roster) ---
season_base = pd.read_csv(ROOT / "data" / "player_season_base.csv")
season_base["SEASON_YEAR"] = season_base["SEASON"].apply(lambda s: int(s.split("-")[0]))
season_len = {y: (72 if y in (2020, 2021) else 82) for y in range(2010, CURRENT_SEASON_END_YEAR + 1)}
season_base["season_len"] = season_base["SEASON_YEAR"].map(season_len)
season_base["missed_frac"] = 1 - (season_base["GP"] / season_base["season_len"]).clip(upper=1.0)
MAX_YEAR = season_base["SEASON_YEAR"].max()
TRAILING_YEARS = [MAX_YEAR - 3, MAX_YEAR - 2, MAX_YEAR - 1, MAX_YEAR]
trailing = season_base[season_base["SEASON_YEAR"].isin(TRAILING_YEARS)].copy()
trailing["significant_miss"] = trailing["missed_frac"] > 0.25
sig_count = trailing.groupby("PLAYER_ID")["significant_miss"].sum()


# five-tier injury risk + material-injury tags (build_injury_risk.py); falls back to nothing if that file has not been built
_INJ4 = {}
_p4 = ROOT / "data" / "injury_risk_v4.csv"
INJ_META = json.load(open(ROOT / "data" / "injury_risk_meta.json")) if (ROOT / "data" / "injury_risk_meta.json").exists() else None
if _p4.exists():
    for _r in pd.read_csv(_p4).itertuples():
        _INJ4[int(_r.PLAYER_ID)] = dict(tier=int(_r.injury_tier), p=float(_r.injury_p), missed=int(_r.injury_missed), hmissed=int(_r.injury_health_missed), tags=json.loads(_r.tags))


def risk_tier(pid):
    n = sig_count.get(pid, 0)
    if n == 0:
        return "none"
    if n == 1:
        return "watch"
    return "chronic"


# ---------------------------------------------------------------------------
# real season-by-season history (up to the last 5 real completed seasons),
# same league scoring formula as the projection side, so a viewer can see
# the actual trailing trend a projection continues from -- catches cases
# like a smooth aging curve implying a "future peak" for a player whose
# real recent seasons already show clear decline.
# ---------------------------------------------------------------------------
HISTORY_YEARS = 5
season_base["fantasy_pg"] = (
    season_base["PTS"] + 1.5 * season_base["REB"] + 2 * season_base["AST"] + 3 * season_base["STL"]
    + 3 * season_base["BLK"] + season_base["FG3M"] + 2 * season_base["FTM"] - season_base["FTA"]
    - season_base["TOV"] + 3 * season_base["TD3"]
) / season_base["GP"].replace(0, np.nan)
season_base["season_end_year"] = season_base["SEASON_YEAR"] + 1
history_by_player = {}
for pid, g in season_base.sort_values("SEASON_YEAR").groupby("PLAYER_ID"):
    tail = g.tail(HISTORY_YEARS)
    history_by_player[pid] = {
        "years": tail["season_end_year"].tolist(),
        "values": [round_or_none(v, 1) for v in tail["fantasy_pg"]],
    }
print(f"Real season history built for {len(history_by_player)} players (up to {HISTORY_YEARS} seasons each).", flush=True)

# ---------------------------------------------------------------------------
# current NBA players -- filtered to real, active roster status
# ---------------------------------------------------------------------------
current = pd.read_csv(ROOT / "data" / "current_player_trajectories.csv")
current["trajectory"] = current["trajectory"].apply(ast.literal_eval)
current["next_season_proj"] = current["next_season_proj"].apply(ast.literal_eval)
n_before = len(current)
current = current.merge(
    bio[["PERSON_ID", "POSITION", "TEAM_ABBREVIATION", "ROSTER_STATUS", "TO_YEAR"]].rename(columns={"PERSON_ID": "PLAYER_ID"}),
    on="PLAYER_ID", how="left",
)
_espn_now = set(pd.read_csv(ROOT / "data" / "espn_adp.csv").query(f"season_id == {CURRENT_SEASON_END_YEAR}")["PLAYER_ID"].dropna().astype(int))
# keep unsigned free agents (Cam Thomas, Jaden Ivey...) when ESPN still lists them for this season: the league can roster them
# ESPN's player database lists thousands of long-retired players (Sullinger, Bhullar...) for any season, so 'ESPN lists him' alone is not enough: he must also have played in the NBA in
# the last three seasons (TO_YEAR = start year of his last season), otherwise he is projected from a decade-old line as if he were active and tops the free-agent board.
_recent = current["TO_YEAR"].fillna(0) >= CURRENT_SEASON_END_YEAR - 3
current = current[(current["ROSTER_STATUS"] == 1.0) | (current["PLAYER_ID"].isin(_espn_now) & _recent)].copy()
print(f"Current players: {n_before} -> {len(current)} after filtering to real active roster status "
      f"(drops retired/inactive players like Shaquille O'Neal)", flush=True)
current = current.merge(espn_pos[["PLAYER_ID", "espn_position", "injury_status"]], on="PLAYER_ID", how="left")
# breakout-candidate probabilities (breakout_model.py) -- only players below the
# quality line last season are scored, everyone else stays null
import datetime as _dt
import season_calendar as SCAL
LEDGER_CSV = ROOT / "data" / "breakout_ledger" / f"{current_season_str()}.csv"
LEDGER_META = ROOT / "data" / "breakout_ledger" / f"{current_season_str()}.json"
OPENER = SCAL.opener()
frozen = LEDGER_CSV.exists()
breakouts = pd.read_csv(LEDGER_CSV if frozen else ROOT / "data" / "breakout_candidates.csv")[
    ["PLAYER_ID", "tier", "p_break", "p_baseline", "p_bust", "fpg_last", "proj_fpg", "proj_lo", "proj_hi", "proj_gp", "adp",
     "edge_fpg", "edge_total", "team_next", "why"]]
_bval = json.loads((ROOT / "data" / "breakout_validation.json").read_text(encoding="utf-8"))
DELTA_PATH = _bval["delta_path"]  # pts/g a breakout adds vs non-breakers at years +1..+4


def brk_shift(tier, k):
    """persistence of a breakout k years after next season; held at the year+4 level and decayed 15%/yr after"""
    path = DELTA_PATH[tier]
    return path[k] if k < len(path) else path[-1] * (0.85 ** (k - len(path) + 1))
current = current.merge(breakouts, on="PLAYER_ID", how="left")

# keeper-count-aware asset value (asset_value_v2.py): one value per keeper count 0..19, picked live by the slider
_av = pd.read_csv(ROOT / "data" / f"asset_value{SFX}.csv")
_avcols = [f"av{k}" for k in range(20)]
# ONE projection path per player, shared by VOR / trajectory and Asset value (asset_value_v2.py):
# veterans blend the Kalman path with an empirical forecast; prospects blend an empirical draft-slot model with the
# calibrated Output B path. Tested out-of-sample (engine_blend_test.py, prospect_engine_test.py).
_up = pd.read_csv(ROOT / "data" / f"unified_paths{SFX}.csv")
UNIFIED = {int(r.PLAYER_ID): [round(float(getattr(r, f"E{h}")), 1) for h in range(1, 11)] for r in _up.itertuples()}
# rookies who have played are on the prospect engine with their games folded in (asset_value_v2.py): that path's first season IS the rest-of-season number
ROOKIE_LIVE = {int(r.PLAYER_ID) for r in _up.itertuples() if r.kind == "prospect"}
ROOKIES_NOW = set(ROOKIE_LIVE)               # this season's rookies: no in-season trade adjustment (trade_adjust.py was not tested on their engine)
# veterans whose this-season number already includes this season's games (asset_value_v2.py in-season update, 2026-10-29): season mode = that number.
# Scaling it by season/Kalman again counted the hot start twice (Ty Jerome 43.5 -> 68).
ROOKIE_LIVE |= {int(r.PLAYER_ID) for r in _up.itertuples() if str(getattr(r, "inseason", False)) == "True"}
# 90th-percentile career ("ceiling outcome") per player: path + asset value at each keeper count (asset_value_v2.py)
_cp = pd.read_csv(ROOT / "data" / f"ceiling_paths{SFX}.csv")
CEIL = {int(r.PLAYER_ID): {"path": [round(float(getattr(r, f"C{h}")), 1) for h in range(1, 11)],
                           "asset": [round(float(getattr(r, f"CA{k}")), 1) for k in range(20)]} for r in _cp.itertuples()}
# MARKET RANK: Hashtag Basketball crowdsourced dynasty rankings (205k votes), as last pulled (see market_meta.asof). Shown next to our asset rank so the gap
# between our production-based value and the market's price is visible.
import re as _re
import unicodedata as _ud


def _nk(n):
    n = _ud.normalize("NFKD", str(n)).encode("ascii", "ignore").decode()
    n = _re.sub(r"\b(jr|sr|ii|iii|iv)\b\.?", "", n, flags=_re.I)
    return _re.sub(r"\s+", " ", _re.sub(r"[^a-z ]", "", n.lower())).strip()


_hk = pd.read_csv(ROOT / "data" / "hashtag_dynasty_latest.csv")
MARKET = {_nk(r.player): int(r.rank) for r in _hk.itertuples()}
ASSET_BY_PID = {int(r.PLAYER_ID): [round(float(getattr(r, c)), 1) for c in _avcols] for r in _av.itertuples()}
# VALUE HORIZON (2026-11-12, Tommy): how many seasons count in asset value is a site setting (dashboard/site_settings.json, 1-10; the career chart still shows 10).
# asset_k / ceil_asset_k = the values at the saved horizon (what the plan, trade engine and keeper tools read); asset_kh / ceil_asset_kh = every horizon, for the page's slider.
try:
    VALUE_H = int(json.loads((ROOT.parent.parent / "dashboard" / "site_settings.json").read_text(encoding="utf-8")).get("horizon", 10))
except Exception:
    VALUE_H = 10
VALUE_H = max(1, min(10, VALUE_H))
ASSET_KH, CEIL_KH = {}, {}
for _f, _dst in (("asset_value_byh", ASSET_KH), ("ceiling_byh", CEIL_KH)):
    try:
        _b = pd.read_csv(ROOT / "data" / f"{_f}{SFX}.csv")
        for r in _b.itertuples(index=False):
            _dst[int(r.PLAYER_ID)] = [[round(float(getattr(r, f"h{h}_{k}")), 1) for k in range(20)] for h in range(1, 11)]
    except FileNotFoundError:
        print(f"{_f}: missing, value horizon fixed at 10")
if ASSET_KH:
    ASSET_BY_PID = {pid: v[VALUE_H - 1] for pid, v in ASSET_KH.items()}
print("value horizon:", VALUE_H, "seasons")
# THIN-SAMPLE SHRINKAGE. The Kalman path trusts a short NBA record almost as much as a long one, so a player who got 13 games of big minutes (Julian Reese: 13 games, 31 mpg, 35.8 points
# per game) was projected at 35.9 for a full season. Fitted on 2010-2024 player-seasons (390 players with <=30 games and little earlier NBA time, who then played 15+ games the next year):
# next-year points per game = 14.6 + (this year - 14.6) x G / (G + 30.5). Rows error 6.7 vs 8.8 unshrunk. Applied to players with <=40 career games in our box scores and no draft-based
# prior (rookies with a draft prior and the unified projection keep their own information).
THIN_MU, THIN_K, THIN_MAX_GP = 14.6, 30.5, 40
_sb = pd.read_csv(ROOT / "data" / "player_season_base.csv")
CAREER_GP = _sb.groupby("PLAYER_ID")["GP"].sum().to_dict()
current_out = []
for _, r in current.iterrows():
    pos = r["espn_position"] if pd.notna(r.get("espn_position")) else r.get("POSITION")
    hist = history_by_player.get(r["PLAYER_ID"], {"years": [], "values": []})
    _uni = UNIFIED.get(int(r["PLAYER_ID"]))
    _traj_c = [max(0.0, v) for v in (_uni if _uni else [round(float(v), 1) for v in r["trajectory"]])]      # the far years of a 40-year-old can go below zero: no player scores less than nothing
    _fc = float(np.clip(_traj_c[0] / r["trajectory"][0], 0.6, 1.6)) if (_uni and r["trajectory"][0] > 0) else 1.0
    _kal = [max(0.0, round(float(v), 1)) for v in r["trajectory"]]
    _thin = None
    _g = CAREER_GP.get(int(r["PLAYER_ID"]), 0)
    if not _uni and not bool(r["had_output_b_prior"]) and 0 < _g <= THIN_MAX_GP and _traj_c[0] > THIN_MU:
        _w = _g / (_g + THIN_K)
        _f = (THIN_MU + _w * (_traj_c[0] - THIN_MU)) / _traj_c[0]
        _thin = {"games": int(_g), "factor": round(_f, 3), "before": _traj_c[0]}
        _traj_c = [round(v * _f, 1) for v in _traj_c]
        _kal = [round(v * _f, 1) for v in _kal]
    current_out.append({
        "kind": "current",
        "id": f"c{int(r['PLAYER_ID'])}",
        "asset_k": ASSET_BY_PID.get(int(r["PLAYER_ID"])),
        "market_rank": MARKET.get(_nk(r["player"])),
        "ceil_path": (CEIL.get(int(r["PLAYER_ID"])) or {}).get("path"),
        "ceil_asset_k": (CEIL_KH[int(r["PLAYER_ID"])][VALUE_H - 1] if int(r["PLAYER_ID"]) in CEIL_KH else (CEIL.get(int(r["PLAYER_ID"])) or {}).get("asset")),
        "asset_kh": ASSET_KH.get(int(r["PLAYER_ID"])), "ceil_asset_kh": CEIL_KH.get(int(r["PLAYER_ID"])),
        "player": r["player"],
        "pos": pos if pd.notna(pos) else None,
        "team": ESPN_TEAM.get(int(r["PLAYER_ID"])) or (r["TEAM_ABBREVIATION"] if pd.notna(r.get("TEAM_ABBREVIATION")) else None),
        "team_last": r["TEAM_ABBREVIATION"] if pd.notna(r.get("TEAM_ABBREVIATION")) else None,
        "unsigned": int(r["PLAYER_ID"]) in ESPN_UNSIGNED,
        "team_logo": logo_url(ESPN_TEAM.get(int(r["PLAYER_ID"])) or r.get("TEAM_ABBREVIATION")),
        "age": round_or_none(r["age"], 1),
        "data_source": None,
        "anchor_year": PATH_SEASON,
        "history_years": hist["years"],
        "history_values": hist["values"],
        "year0_ppg": _traj_c[0],
        # season mode: the same projection, re-weighted by how much faster season-mode DELCO reacts to this season's games (ratio of the two raw filter outputs)
        "season_ppg": _traj_c[0] if int(r["PLAYER_ID"]) in ROOKIE_LIVE else round(max(0.0, _traj_c[0] * float(np.clip((r["season_ppg"] / r["trajectory"][0]) if ("season_ppg" in r and pd.notna(r["season_ppg"]) and r["trajectory"][0] > 0) else 1.0, 0.6, 1.6))
                                                                                  + (float(r["riser_adj"]) if "riser_adj" in r and pd.notna(r["riser_adj"]) else 0.0)), 1),      # + riser correction (kalman_vor.py RISER, 2026-11-25)
        "riser_adj": None if int(r["PLAYER_ID"]) in ROOKIE_LIVE else (float(r["riser_adj"]) if "riser_adj" in r and pd.notna(r["riser_adj"]) else None),
        "peak_ppg": max(_traj_c),
        "peak_year_index": int(np.argmax(_traj_c)),
        "trajectory": _traj_c,
        "trajectory_kalman": _kal,
        "thin_sample": _thin,
        "unified_projection": bool(_uni),
        "had_output_b_prior": bool(r["had_output_b_prior"]),
        "injury_risk": risk_tier(r["PLAYER_ID"]),
        "injury_tier": (_INJ4.get(int(r["PLAYER_ID"])) or {}).get("tier"),
        "injury_p": (_INJ4.get(int(r["PLAYER_ID"])) or {}).get("p"),
        "injury_missed": (_INJ4.get(int(r["PLAYER_ID"])) or {}).get("missed"),
        "injury_health_missed": (_INJ4.get(int(r["PLAYER_ID"])) or {}).get("hmissed"),
        "injury_tags": (_INJ4.get(int(r["PLAYER_ID"])) or {}).get("tags") or [],
        "espn_injury_status": r["injury_status"] if pd.notna(r.get("injury_status")) else None,
        "next_season_proj": {k: round_or_none(v * (_fc if k != "MIN" else 1.0), 4) for k, v in r["next_season_proj"].items()},
        "p_break": round_or_none(r["p_break"], 3),
        "p_break_base": round_or_none(r["p_baseline"], 3),
        "fpg_last": round_or_none(r["fpg_last"], 1),
        "brk_tier": r["tier"] if pd.notna(r.get("tier")) else None,
        "p_bust": round_or_none(r["p_bust"], 3),
        "proj_fpg": round_or_none(r["proj_fpg"], 1), "proj_lo": round_or_none(r["proj_lo"], 1), "proj_hi": round_or_none(r["proj_hi"], 1),
        "proj_gp": round_or_none(r["proj_gp"], 0), "edge_total": round_or_none(r["edge_total"], 0),
        # expected trajectory once breakout odds BEYOND what age+output already imply are folded in
        # (excess odds x how much a breakout persists); dashboard computes a separate "VOR + breakout" from it
        "trajectory_brk": (
            [round(v + (r["p_break"] - r["p_baseline"]) * brk_shift(r["tier"], i), 2) for i, v in enumerate(_traj_c)]
            if pd.notna(r.get("p_break")) else None),
        "adp": round_or_none(r["adp"], 1),
        "edge_fpg": round_or_none(r["edge_fpg"], 1),
        "break_why": r["why"] if pd.notna(r.get("why")) else None,
    })
    # in-season trade (trade_adjust.py, 2026-12-23): last, on top of whichever engine set the this-season number; year0_ppg / trajectory / asset values stay as they were
    _ta = None if int(r["PLAYER_ID"]) in ROOKIES_NOW else TRADE_ADJ.get(int(r["PLAYER_ID"]))
    current_out[-1]["trade_adj"] = _ta["adj"] if _ta else None
    if _ta and current_out[-1]["season_ppg"] is not None:
        current_out[-1]["season_ppg"] = round(max(0.0, current_out[-1]["season_ppg"] + _ta["adj"]), 1)
print(f"Current players in hub: {len(current_out)}", flush=True)

# ---------------------------------------------------------------------------
# prospects -- only players who (a) haven't already debuted (would show up
# as a duplicate "current" entry otherwise) and (b) are recent enough to
# still be real, actionable fantasy prospects
# ---------------------------------------------------------------------------
prospects = pd.read_csv(ROOT / "data" / "prospect_trajectories.csv")
prospects["trajectory"] = prospects["trajectory"].apply(ast.literal_eval)
prospects["rookie_proj"] = prospects["rookie_proj"].apply(ast.literal_eval)

n_before = len(prospects)
current_ids = set(pd.read_csv(ROOT / "data" / "current_player_trajectories.csv")["PLAYER_ID"])
prospects = prospects[~prospects["PLAYER_ID"].isin(current_ids)]
n_after_dedup = len(prospects)
prospects = prospects[prospects["real_draft_year"] >= PROSPECT_RECENCY_CUTOFF]
print(f"Prospects: {n_before} -> {n_after_dedup} after removing players who already have real "
      f"current-season data (was showing stale pre-debut duplicates) -> {len(prospects)} after "
      f"restricting to draft year >= {PROSPECT_RECENCY_CUTOFF} (older non-debuts have no real "
      f"fantasy relevance today)", flush=True)

profile = pd.read_csv(ROOT / "data" / "rookie_model_dataset_unified.csv")
profile = profile.merge(
    bio[["PERSON_ID", "height_in", "WEIGHT", "POSITION"]].rename(
        columns={"PERSON_ID": "PLAYER_ID", "WEIGHT": "bio_weight", "POSITION": "bio_position"}
    ), on="PLAYER_ID", how="left",
)
profile["pos_display"] = profile["pos"].fillna(profile["bio_position"])
profile["pick_filled"] = profile["real_draft_number"].fillna(61.0)
profile["draft_age_filled"] = profile["draft_age"].fillna(profile["draft_age"].median())
profile["rec_filled"] = profile["rec"].fillna(0)
profile["talent_pctile"] = profile["talent_pctile"].fillna(profile["talent_pctile"].median())

prospects = prospects.merge(
    profile[["PLAYER_ID", "pos_display", "pick_filled", "draft_age_filled", "rec_filled",
             "talent_pctile", "bpm", "game_score", "breakout_age", "exp", "LANE_AGILITY_TIME_PCTILE"]],
    on="PLAYER_ID", how="left",
)
prospects = prospects.merge(espn_pos[["PLAYER_ID", "espn_position", "pro_team"]], on="PLAYER_ID", how="left")
n_with_team = prospects["pro_team"].notna().sum()
print(f"Prospects with a real ESPN team assignment (already drafted, not yet debuted): "
      f"{n_with_team} of {len(prospects)}", flush=True)

# rookie breakout odds (rookie_breakout_model.py) -- separate model on pre-NBA data
rk_cands = pd.read_csv(ROOT / "data" / "rookie_breakout_candidates.csv")[
    ["PLAYER_ID", "p_break", "p_baseline", "proj_fpg", "proj_lo", "proj_hi", "adp", "adp_implied_fpg", "why"]]
rk_cands = rk_cands.rename(columns={"p_break": "rk_p", "p_baseline": "rk_pbase", "proj_fpg": "rk_proj", "proj_lo": "rk_lo",
                                    "proj_hi": "rk_hi", "adp": "rk_adp", "adp_implied_fpg": "rk_adp_fpg", "why": "rk_why"})
prospects = prospects.merge(rk_cands, on="PLAYER_ID", how="left")

# ceiling calibration for top picks (prospect_calibration.py): past top-15 picks outproduced their
# Output-B-based trajectories by a pick-dependent amount that grows over the first ~3 years
_pc = json.loads((ROOT / "data" / "prospect_calibration.json").read_text(encoding="utf-8"))


def calibrate_prospect(traj, pick):
    if pick is None or pick > 15:
        return list(traj)
    taper = float(np.clip((16 - pick) / 6.0, 0.0, 1.0))  # full strength through pick 10, zero at 16+
    out = []
    for k, v in enumerate(traj):
        a, b, c = _pc["coef"][str(min(k, _pc["max_k"]))]
        out.append(round(max(v + taper * (a + b * float(np.log(pick)) + c * float(pick == 1)), 0.0), 1))
    return out


# incoming-class team assignments (ESPN doesn't list them yet) and the team-situation adjustment used in the projection
_pt = pd.concat([pd.read_csv(f) for f in sorted(ROOT.glob("prospect_teams_*.csv"))]).drop_duplicates("player", keep="last").set_index("player")["team"].to_dict()
_pctx = {int(r.PLAYER_ID): r for r in pd.read_csv(ROOT / "data" / f"prospect_context{SFX}.csv").itertuples()}
prospect_out = []
for _, r in prospects.iterrows():
    _tm = r["pro_team"] if pd.notna(r.get("pro_team")) else _pt.get(r["player"])
    _cx = _pctx.get(int(r["PLAYER_ID"]))
    _pick = int(r["pick_filled"]) if r["pick_filled"] < 61 else None
    _cal_traj = calibrate_prospect(r["trajectory"], _pick)
    _uni_p = UNIFIED.get(int(r["PLAYER_ID"]))
    _traj = _uni_p if _uni_p else _cal_traj
    _f = (_traj[0] / r["trajectory"][0]) if r["trajectory"][0] > 0 else 1.0
    _proj = {k: (round_or_none(v * _f, 4) if k != "MIN" else round_or_none(v, 4)) for k, v in r["rookie_proj"].items()}
    pos = r["espn_position"] if pd.notna(r.get("espn_position")) else r["pos_display"]
    prospect_out.append({
        "kind": "prospect",
        "id": f"p{int(r['PLAYER_ID'])}",
        "asset_k": ASSET_BY_PID.get(int(r["PLAYER_ID"])),
        "market_rank": MARKET.get(_nk(r["player"])),
        "ceil_path": (CEIL.get(int(r["PLAYER_ID"])) or {}).get("path"),
        "ceil_asset_k": (CEIL_KH[int(r["PLAYER_ID"])][VALUE_H - 1] if int(r["PLAYER_ID"]) in CEIL_KH else (CEIL.get(int(r["PLAYER_ID"])) or {}).get("asset")),
        "asset_kh": ASSET_KH.get(int(r["PLAYER_ID"])), "ceil_asset_kh": CEIL_KH.get(int(r["PLAYER_ID"])),
        "brk_tier": "rookie" if pd.notna(r.get("rk_p")) else None,
        "p_break": round_or_none(r.get("rk_p"), 3), "p_break_base": round_or_none(r.get("rk_pbase"), 3),
        "proj_fpg": round_or_none(r.get("rk_proj"), 1), "proj_lo": round_or_none(r.get("rk_lo"), 1), "proj_hi": round_or_none(r.get("rk_hi"), 1),
        "adp": round_or_none(r.get("rk_adp"), 1), "adp_implied_fpg": round_or_none(r.get("rk_adp_fpg"), 1),
        "break_why": r["rk_why"] if pd.notna(r.get("rk_why")) else None,
        "player": r["player"],
        "pos": pos if pd.notna(pos) else None,
        "team": _tm if _tm else None,
        "team_logo": logo_url(_tm) if _tm else None,
        "team_context": ({"open_fp": round(float(_cx.open_fp), 1), "open_z": round(float(_cx.open_z), 2), "adj": [round(float(_cx.adj1), 1), round(float(_cx.adj2), 1), round(float(_cx.adj3), 1)]}
                         if (_cx is not None and pd.notna(_cx.open_fp)) else None),
        "age": round_or_none(r["draft_age_filled"], 1),
        "year": int(r["real_draft_year"]) if pd.notna(r["real_draft_year"]) else None,
        "anchor_year": int(r["real_draft_year"]) + 1 if pd.notna(r["real_draft_year"]) else CURRENT_SEASON_END_YEAR,
        "pick": int(r["pick_filled"]) if r["pick_filled"] < 61 else None,
        "data_source": r["data_source"],
        "year0_ppg": _traj[0],
        "season_ppg": _traj[0],
        "peak_ppg": max(_traj),
        "peak_year_index": int(np.argmax(_traj)),
        "trajectory": _traj,
        "trajectory_uncalibrated": [round(float(v), 1) for v in r["trajectory"]],
        "trajectory_kalman": _cal_traj,
        "unified_projection": bool(_uni_p),
        "rookie_proj": _proj,
        "talent_pctile": round_or_none(r["talent_pctile"], 3),
        "bpm": round_or_none(r["bpm"], 2) if r["data_source"] == "college" else None,
        "game_score": round_or_none(r.get("game_score"), 2) if r["data_source"] == "international" else None,
        "draft_age": round_or_none(r["draft_age_filled"], 2),
        "breakout_age": round_or_none(r["breakout_age"], 2) if pd.notna(r["breakout_age"]) else None,
        "rec": round_or_none(r["rec_filled"], 1) if r["rec_filled"] else None,
        "exp": r["exp"] if pd.notna(r["exp"]) else None,
        "agility_pctile": round_or_none(r["LANE_AGILITY_TIME_PCTILE"]) if pd.notna(r["LANE_AGILITY_TIME_PCTILE"]) else None,
        "low_conf": int(r["data_source"] == "international"),
        "low_conf_reason": (
            "international prospect -- rookie projection uses a separate, smaller-sample model "
            "(n=52) trained on real box-score rates rather than the richer college feature set"
            if r["data_source"] == "international" else ""
        ),
    })
print(f"Prospects in hub: {len(prospect_out)} (college: {sum(1 for p in prospect_out if p['data_source']=='college')}, "
      f"international: {sum(1 for p in prospect_out if p['data_source']=='international')})", flush=True)

# --- carry over the existing prospect-profile + stylistic comps ---
try:
    old = json.loads((ROOT.parent.parent / "dashboard" / "rookie_scores.json").read_text(encoding="utf-8"))
    comps_by_name = {row["Player"]: (row.get("similar"), row.get("style_similar"), row.get("style_low_conf"))
                      for row in old["scored"]}
    for p in prospect_out:
        c = comps_by_name.get(p["player"])
        if c:
            p["similar"], p["style_similar"], p["style_low_conf"] = c[0], c[1], c[2]
    print("Merged in existing prospect-profile + stylistic comps.", flush=True)
except FileNotFoundError:
    print("No existing rookie_scores.json found -- comps left empty.", flush=True)

out = {
    "generated": pd.Timestamp.now().isoformat(),
    "opportunity_cost": {"floor": OPP_FLOOR, "amp": OPP_AMP, "tau": OPP_TAU},
    "injury_meta": INJ_META,
    "horizon_years": HORIZON_YEARS,
    "value_horizon": VALUE_H,
    "default_keepers": 3,
    "note": "VOR is computed live in the browser from each player's raw trajectory + the "
            "opportunity-cost curve (same real formula fit from this league's own draft "
            "history) -- adjust the keeper-count slider to see value shift.",
    "breakout_meta": {**_bval, "rookie": json.loads((ROOT / "data" / "rookie_breakout_validation.json").read_text(encoding="utf-8")), "opener": str(OPENER), "frozen": frozen,
                      "frozen_at": json.loads(LEDGER_META.read_text())["frozen_at"] if frozen else None},
    "ctx_mode": CTX_MODE,
    "season": PATH_SEASON,          # the season year0_ppg and trajectory[0] are about
    "market_meta": {"source": "Hashtag Basketball crowdsourced dynasty rankings", "asof": str(_hk["asof"].iloc[0]) if "asof" in _hk.columns else "2026-09-24", "url": "https://hashtagbasketball.com/keeper"},
    "players": current_out + prospect_out,
}
OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
OUT_PATH.write_text(json.dumps(out, indent=None, allow_nan=False), encoding="utf-8")

# keeper-value trend for the dynasty board's sparkline: today's value at 5 keepers per team, one point per day (backfilled from git 2026-11-02)
_kh_p = OUT_PATH.parent / "keeper_history.json"
_kh = json.loads(_kh_p.read_text(encoding="utf-8")) if _kh_p.exists() else {"k": 5, "dates": [], "v": {}}
_day = _dt.datetime.now(__import__("zoneinfo").ZoneInfo("America/New_York")).date().isoformat()
_kh.setdefault("hz", [10] * len(_kh["dates"]))          # value horizon each day's numbers used (the page only compares days with the same horizon)
if _kh["dates"] and _kh["dates"][-1] == _day:
    for _v in _kh["v"].values():
        _v.pop()
    _kh["hz"][-1] = VALUE_H
else:
    _kh["dates"].append(_day)
    _kh["hz"].append(VALUE_H)
_n = len(_kh["dates"])
for _pl in out["players"]:
    _a = _pl.get("asset_k")
    if _a and len(_a) > _kh["k"]:
        _kh["v"].setdefault(str(_pl["id"]), [None] * (_n - 1)).append(round(_a[_kh["k"]], 1))
for _v in _kh["v"].values():
    _v.extend([None] * (_n - len(_v)))
_kh_p.write_text(json.dumps(_kh, separators=(",", ":")), encoding="utf-8")
print(f"\nWrote {len(out['players'])} total players to {OUT_PATH}")

# ---------------------------------------------------------------------------
# breakout history (walk-forward predictions + what actually happened), loaded
# lazily by the dashboard's year selector
# ---------------------------------------------------------------------------
hist = pd.concat([pd.read_csv(ROOT / "data" / "breakout_history.csv"), pd.read_csv(ROOT / "data" / "rookie_breakout_history.csv")],
                 ignore_index=True)
# a finished season we froze real preseason picks for shows those picks, not today's model re-run on that season (2026-12-30)
for _led in sorted((ROOT / "data" / "breakout_ledger").glob("[0-9][0-9][0-9][0-9]-[0-9][0-9].csv")):
    _l = pd.read_csv(_led).drop_duplicates("PLAYER_ID").set_index("PLAYER_ID")
    _vet = (hist["yr"] == int(_led.stem[:4]) - 1) & (hist["tier"] != "rookie")
    if _vet.any():
        for _c in ("p_break", "p_bust", "proj_fpg", "proj_lo", "proj_hi", "adp", "edge_fpg", "why"):
            hist.loc[_vet, _c] = hist.loc[_vet, "PLAYER_ID"].map(_l[_c])
        hist = hist[~_vet | hist["PLAYER_ID"].isin(_l.index)]
hist_years = {}
for yr, g in hist.groupby("yr"):
    g = g.sort_values("p_break", ascending=False)
    hist_years[str(int(yr))] = [{
        "id": f"h{int(yr)}_{int(r.PLAYER_ID)}", "player": r.player, "age": round_or_none(r.age, 1) if pd.notna(r.age) else None,
        "team": r.team if pd.notna(r.team) else None, "team_logo": logo_url(r.team) if pd.notna(r.team) else None,
        "brk_tier": r.tier, "fpg_last": round_or_none(r.fpg_last, 1), "p_break": round_or_none(r.p_break, 3),
        "p_bust": round_or_none(r.p_bust, 3), "proj_fpg": round_or_none(r.proj_fpg, 1), "proj_lo": round_or_none(r.proj_lo, 1),
        "proj_hi": round_or_none(r.proj_hi, 1), "bust_hit": None if pd.isna(r.bust_hit) else int(r.bust_hit),
        "adp": round_or_none(r.adp, 1), "edge_fpg": round_or_none(r.edge_fpg, 1), "break_why": r.why if pd.notna(r.why) else None,
        "fpg_next": round_or_none(r.fpg_next, 1), "gp_next": int(r.GP_next) if pd.notna(r.GP_next) else None,
        "d_next": round_or_none(r.d_next, 1), "hit": None if pd.isna(r.hit) else int(r.hit),
    } for r in g.itertuples()]
(OUT_PATH.parent / "breakout_history.json").write_text(json.dumps(hist_years, allow_nan=False), encoding="utf-8")
print(f"Wrote breakout_history.json: {len(hist_years)} seasons, {len(hist)} rows")
