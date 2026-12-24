"""Early signs for tagged players (2026-12-24, Tommy: "notice when they are trending up EARLY before DELCO necessarily catches up").
For every player-game since 2015-16 (st_panel.parquet): when a recent change shows up, does he beat (or fall short of) the season DELCO he had that morning over his
next 10 games? Thresholds are picked on 2015-22 and checked on 2022-26 and 2026-27. Changes looked at, all known that morning:
  min   minutes, last 3 games vs DELCO's minutes          use   shots + free throws + turnovers per minute, last 5 vs last 40, in points of his level
  play  points per minute with shooting at his own usual percentages, last 5 vs before, in points a game      job   started now vs before
Outcome: average of the next 10 games he plays this season (at least 6) minus that DELCO, as the site shows it: with the correction for players on the rise.
FOUND: against raw season DELCO a strong sign looked like 71% vs 42% for everyone (2022-26, beats it by 2+), but the site's riser correction already has most of a
minutes jump. Against the number on the site: 52% vs 33% going up, 52% vs 39% going down; this season 41% vs 28% and 69% vs 45%. A small edge, so the page says "signs".
Run from ingest/:  .venv/Scripts/python research/watch_signs_study.py      (about half a minute)"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import watch_signs as WS                                    # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
D = Path(__file__).resolve().parent / "data"
C = ["pid", "gid", "season", "date", "team", "min", "fp", "fg3m", "fg3a", "fgm", "fga", "ftm", "fta", "tov", "reb", "ast", "stl", "blk", "started", "delco", "delco_min", "gp_season", "out_fp", "days_since_prev"]
P = pd.read_parquet(D / "st_panel.parquet", columns=C).sort_values(["pid", "date", "gid"]).reset_index(drop=True)
P = P[P["min"] > 0].reset_index(drop=True)
P = WS.features(P)
g = P.groupby(["pid", "season"])
f = np.column_stack([g["fp"].shift(-k) for k in range(1, 11)])
n = np.isfinite(f).sum(1)
P["left"] = np.where(n >= 6, np.nansum(f, 1) / np.maximum(n, 1), np.nan) - P["site"]
P["caught"] = g["site"].shift(-10) - P["site"]            # how far DELCO itself moved 10 games later
P["last"] = g["fp"].transform(lambda s: s.rolling(5, min_periods=5).mean()) - P["site"]
Q = P[(P.gp_season >= 5) & (P.delco >= 8) & (P.delco_min >= 8) & P.left.notna() & (P.season != "2019-20")].copy()
Q["set"] = np.where(Q.season <= "2021-22", "fit", np.where(Q.season < "2026-27", "later", "new"))


W0 = ["minp3", "use5", "play5", "luck5", "job", "rise"]


def line(q, lab, up=True):
    s = 1 if up else -1
    out = []
    for st in ("fit", "later", "new"):
        d = q[q.set == st]
        out.append(f"{st}: n {len(d):6} avg {d.left.mean():+5.2f} by2+ {(s * d.left >= 2).mean():4.0%} wrong2+ {(s * d.left <= -2).mean():4.0%} delco10 {d.caught.mean():+4.1f}" if len(d) > 15 else f"{st}: n {len(d)}")
    print(f"{lab:38}", " | ".join(out))


if __name__ == "__main__":
    print("coverage", {c: round(float(Q[c].notna().mean()), 2) for c in ("min3", "use5", "play5", "job")})
    line(Q, "everyone (up)"); line(Q, "everyone (down)", False)
    for c, ths in (("min3", (3, 4, 5, 6, 8)), ("use5", (1, 2, 3, 4, 6)), ("play5", (2, 3, 4, 6, 8)), ("job", (.5, .8)), ("last", (4, 6, 8, 10))):
        for up in (True, False):
            for t in ths:
                line(Q[(Q[c] >= t) if up else (Q[c] <= -t)], f"{c} {'>=' if up else '<=-'}{t}", up)
    print("\nminutes up 5+, by teammates' missing points that night")
    for a, b in ((-1, 10), (10, 30), (30, 60), (60, 999)):
        line(Q[(Q.min3 >= 5) & (Q.out_fp > a) & (Q.out_fp <= b)], f"  out {a}..{b}")
    print("\nweights on the fit seasons")
    F = Q[Q.set == "fit"].fillna({"use5": 0, "play5": 0, "job": 0, "min3": 0})
    X = F[W0].fillna(0).to_numpy(float)
    co = np.linalg.lstsq(np.column_stack([np.ones(len(X)), X]), F.left.to_numpy(float), rcond=None)[0]
    print(dict(zip(["const"] + W0, co.round(3).tolist())))
    Q["sc"] = np.column_stack([np.ones(len(Q)), Q[W0].fillna(0)]) @ co
    for t in (1, 1.5, 2, 2.5, 3, 4):
        line(Q[Q.sc - co[0] >= t], f"score >= {t}")
    for t in (-1, -1.5, -2, -2.5, -3, -4):
        line(Q[Q.sc - co[0] <= t], f"score <= {t}", False)
    import json
    M = json.load(open(Path(__file__).resolve().parent / "watch_signs_model.json", encoding="utf-8"))
    print("\nTHE LIVE SCORE (watch_signs_model.json)")
    Q["live"] = WS.score(Q, M)
    for t in M["up"]:
        line(Q[Q.live >= t], f"live >= {t}")
    for t in M["down"]:
        line(Q[Q.live <= t], f"live <= {t}", False)
    if "--check" in sys.argv:                               # the nightly build must give the same scores
        import build_watch_signs as BW
        b, s = BW.build()
        P["live"] = WS.score(P, M)
        j = P[P.season == s][["pid", "date", "live"]].merge(b[b.season == s][["pid", "date", "score"]], on=["pid", "date"]).dropna()
        print(f"nightly vs study, {s}: {len(j)} games, identical within 0.05 on {((j.live - j.score).abs() < .05).mean():.1%}, biggest gap {(j.live - j.score).abs().max():.2f}")
