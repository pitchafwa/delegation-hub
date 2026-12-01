"""Vegas grade (set up 2026-12-01, Tommy: "shave the 3% but continue to monitor it to see if that was the wrong call").

dashboard/vegas_log.csv holds each player's last pre-tip Vegas number per game day, RAW (before props_projection.VEGAS_TRIM). Graded against this league's
fantasy points from the box scores, players who played. Reports raw vs trimmed vs DELCO and DFF, before and after the trim went live (2026-12-02),
and the trim the data would pick now. If the trimmed number shows a lean below about -0.5 over 600+ games, the trim was too much.
Run from ingest/:  .venv/Scripts/python research/grade_vegas.py   (also run monthly by calibration_check.py)
"""
import re
import sys
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.stdout.reconfigure(encoding="utf-8")
R = Path(__file__).resolve().parent
HUB = R.parent.parent / "dashboard"
import form_common as F
from props_projection import VEGAS_TRIM
TRIM_FROM = "2026-12-02"


def norm(n):
    n = unicodedata.normalize("NFKD", str(n)).encode("ascii", "ignore").decode()
    n = re.sub(r"\b(jr|sr|ii|iii|iv)\b\.?", "", n, flags=re.I)
    return re.sub(r"\s+", " ", re.sub(r"[^a-z ]", "", n.lower())).strip()


games = F.load_all(cache=False)
games["key"] = games["name"].map(norm)
games["day"] = games["date"].dt.strftime("%Y-%m-%d")
act = games.sort_values("date").drop_duplicates(["day", "key"]).set_index(["day", "key"])["fp"]

log = pd.read_csv(HUB / "projection_log.csv", usecols=lambda c: c in ("date", "espn_id", "name", "st", "model"))
for c in ("st", "model"):
    log[c] = pd.to_numeric(log[c], errors="coerce")
log["delco"] = log["st"].fillna(log["model"])
log = log.drop_duplicates(["date", "espn_id"])
vl = pd.read_csv(HUB / "vegas_log.csv")
m = vl.merge(log[["date", "espn_id", "name", "delco"]], on=["date", "espn_id"], how="inner")
m["actual"] = [float(act.loc[(d, norm(n))]) if (d, norm(n)) in act.index else np.nan for d, n in zip(m.date, m.name)]
m = m.dropna(subset=["actual"])
m["trimmed"] = m.vegas * VEGAS_TRIM

# DFF at tip-off, where the PC's DFF log exists
try:
    from grade_dfs import tips_for
    dl = pd.read_csv(R / "data" / "dfs" / "log.csv")
    dl = dl[dl.game_date >= m.date.min()]
    dl["t"] = pd.to_datetime(dl["fetched_utc"], utc=True)
    dl["key"] = dl["name"].map(norm)
    dff = {}
    for day, g in dl.groupby("game_date"):
        tips = tips_for(day)
        for (key, team), h in g.groupby(["key", "team"]):
            tip = tips.get(team)
            b = h[h.t < tip] if tip is not None else h.iloc[0:0]
            if len(b):
                dff[(day, key)] = float(b.sort_values("t").iloc[-1]["league_proj"])
    m["dff"] = [dff.get((d, norm(n)), np.nan) for d, n in zip(m.date, m.name)]
except Exception as ex:
    print("DFF log not read:", repr(ex)[:120])
    m["dff"] = np.nan


def line(d, c):
    e = d[c] - d.actual
    return f"{c:8s} miss {e.abs().mean():5.2f}  lean {e.mean():+5.2f} (se {e.std() / np.sqrt(len(d)):.2f})"


print(f"VEGAS GRADE: trim x{VEGAS_TRIM} live from {TRIM_FROM}; {len(m)} player-games, {m.date.min()} .. {m.date.max()}")
for label, d in (("before the trim", m[m.date < TRIM_FROM]), ("since the trim", m[m.date >= TRIM_FROM])):
    if not len(d):
        print(f"  {label}: no games yet")
        continue
    print(f"  {label}: {len(d)} player-games over {d.date.nunique()} days")
    for c in ("vegas", "trimmed", "delco"):
        dd = d.dropna(subset=[c])
        print("    " + line(dd, c))
    nd = d[d.dff.isna()]                                   # where the plan uses Vegas (DFF wins where it posts)
    if len(nd):
        print(f"    without a DFF number ({len(nd)}): " + " | ".join(line(nd, c) for c in ("vegas", "trimmed")))
    wd = d.dropna(subset=["dff"])
    if len(wd):
        print(f"    with a DFF number ({len(wd)}): " + " | ".join(line(wd, c) for c in ("trimmed", "dff")))
best = (m.actual * m.vegas).sum() / (m.vegas ** 2).sum()
since = m[m.date >= TRIM_FROM]
print(f"  trim the whole log would pick now: x{best:.3f} (live x{VEGAS_TRIM})")
for lo, hi in ((0, 30), (30, 40), (40, 99)):
    h = m[(m.vegas >= lo) & (m.vegas < hi)]
    print(f"    raw {lo}-{hi}: n={len(h)} lean raw {(h.vegas - h.actual).mean():+.2f}, trimmed {(h.trimmed - h.actual).mean():+.2f}")
if len(since) >= 600:
    lean = (since.trimmed - since.actual).mean()
    verdict = "trim too much" if lean < -0.5 else ("trim too little" if lean > 0.5 else "trim about right")
    print(f"  VERDICT since the trim: {verdict} (lean {lean:+.2f})")
else:
    print(f"  VERDICT: wait ({len(since)} games since the trim; want 600+)")
