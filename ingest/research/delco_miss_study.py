"""Where does DELCO miss? (2026-12-14, Tommy). Compares the next-game DELCO number (projection_log.csv `st`) with the closing Vegas number
(vegas_log.csv, 3+ stat lines) and DailyFantasyFuel's last pre-tip number, scores them on real results (games played), sorts the big misses
into causes, and tests fixes (fit on the earlier 60% of dates, judged on the later 40%).
Run from ingest/ after `research/cloud_data.py pull`:  .venv/Scripts/python research/delco_miss_study.py
Writes data/delco_miss_report.txt."""
import re
import sys
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

R = Path(__file__).resolve().parent
sys.path.insert(0, str(R))
sys.stdout.reconfigure(encoding="utf-8")
import form_common as F
from grade_dfs import tips_for

HUB = R.parent.parent / "dashboard"
out = []
P = lambda s="": (out.append(s), print(s))


def norm(n):
    n = unicodedata.normalize("NFKD", str(n)).encode("ascii", "ignore").decode()
    n = re.sub(r"\b(jr|sr|ii|iii|iv)\b\.?", "", n, flags=re.I)
    return re.sub(r"\s+", " ", re.sub(r"[^a-z ]", "", n.lower())).strip()


# ---------------- game logs: actual results and what was true going into each game
g = F.load_all(cache=False)
g["key"] = g["name"].map(norm)
g = g[g.date >= "2025-10-01"].sort_values("date").drop_duplicates(["date", "key"]).copy()
g["day"] = g.date.dt.strftime("%Y-%m-%d")
team_days = {(s, t): sorted(x.day.unique()) for (s, t), x in g.groupby(["season", "team"])}
hist = {k: x.reset_index(drop=True) for k, x in g.groupby("key")}
season_now = g.season.iloc[-1]
rosters = {}          # (team, day) -> players who were regulars going into that day
cur = g[g.season == season_now]
for t, x in cur.groupby("team"):
    for d in team_days[(season_now, t)]:
        before = x[x.day < d]
        reg = []
        for k, y in before.groupby("key"):
            last = y.tail(10)
            if len(last) >= 3 and last["min"].mean() >= 22:
                # he still belongs to this team (his latest game anywhere before d was for it) and played one of its last 8 games
                h = hist[k]
                if h[h.day < d].team.iloc[-1] == t and last.day.iloc[-1] >= team_days[(season_now, t)][max(0, team_days[(season_now, t)].index(d) - 8)]:
                    reg.append(k)
        rosters[(t, d)] = reg
played = {(t, d): set(x.key) for (t, d), x in cur.groupby(["team", "day"])}
# fantasy points each defence allowed per game before each date, and who was at home
pts = cur.groupby(["gid", "day", "team"], as_index=False).fp.sum()
pts = pts.merge(pts, on=["gid", "day"], suffixes=("", "_o"))
pts = pts[pts.team != pts.team_o]
opp_of = {(r.team, r.day): r.team_o for r in pts.itertuples()}
allowed = {t: x[["day", "fp_o"]] for t, x in pts.groupby("team")}
league = pts[["day", "fp"]]
nba = pd.read_csv(R / "data" / "game_logs" / f"nba_api_{season_now}.csv", usecols=["TEAM_ABBREVIATION", "GAME_DATE", "MATCHUP"]) if (R / "data" / "game_logs").exists() else None
home_of = {} if nba is None else {(t, str(d)[:10]): int("@" not in mu) for t, d, mu in nba.itertuples(index=False)}


def defence(team, day):
    """points the opponent has been allowing, minus the league average, over games before this date (5+ games)"""
    o = opp_of.get((team, day))
    if o is None:
        return np.nan
    x, y = allowed[o][allowed[o].day < day], league[league.day < day]
    return float(x.fp_o.mean() - y.fp.mean()) if len(x) >= 5 else np.nan


def context(key, day):
    h = hist.get(key)
    if h is None:
        return {}
    now = h[h.day == day]
    if not len(now):
        return {}
    now = now.iloc[0]
    b = h[h.day < day]
    team, td = now.team, team_days[(season_now, now.team)]
    i = td.index(day)
    cb = b[b.season == season_now]
    missed = 0
    for d in reversed(td[:i]):
        if len(cb) and d > cb.day.iloc[-1]:
            missed += 1
    # games since returning from a 3+ game absence
    since_ret = 99
    mine = [d in set(cb.day) for d in td[:i]]
    gap = 0
    run = None
    for j, was in enumerate(mine):
        if not was:
            gap += 1
        else:
            if gap >= 3:
                run = 0
            gap = 0
            if run is not None:
                run += 1
    if missed >= 3:
        since_ret = 0
    elif run is not None:
        since_ret = run
    out_tm = [k for k in rosters.get((team, day), []) if k != key and k not in played.get((team, day), set())]
    back_tm = 0
    for k in rosters.get((team, day), []):
        if k != key and k in played.get((team, day), set()) and i >= 2 and all(k not in played.get((team, d), set()) for d in td[max(0, i - 2):i]):
            back_tm += 1
    last10, last3 = b.tail(10), b.tail(3)
    return {
        "team": team, "amin": float(now["min"]), "oppd": defence(team, day), "home": home_of.get((team, day), np.nan),
        "m10": float(last10["min"].mean()) if len(last10) else np.nan,
        "m3": float(last3["min"].mean()) if len(last3) else np.nan,
        "since_ret": since_ret,
        "tm_out": len(out_tm),
        "tm_out_new": sum(1 for k in out_tm if i >= 1 and k in played.get((team, td[i - 1]), set())),
        "tm_back": back_tm,
        "new_team": int(len(b) > 0 and (b.team.tail(5) != team).any() or (len(cb) < 5 and len(b) > 0 and b.team.iloc[-1] != team)),
        "rookie": int(not (b.season != season_now).any()),
        "b2b": int(i >= 1 and (pd.Timestamp(day) - pd.Timestamp(td[i - 1])).days == 1),
        "rest3": int(i >= 1 and (pd.Timestamp(day) - pd.Timestamp(td[i - 1])).days >= 3),
    }


# ---------------- projections
log = pd.read_csv(HUB / "projection_log.csv")
log["key"] = log["name"].map(norm)
log = log.drop_duplicates(["date", "key"])
for c in ("st", "model", "level"):
    log[c] = pd.to_numeric(log[c], errors="coerce")
vl = pd.read_csv(HUB / "vegas_log.csv")
vm = {(d, int(e)): (float(v), float(m), int(n)) for d, e, v, m, n in zip(vl.date, vl.espn_id, vl.vegas, vl["min"], vl.n_lines)}
V = [vm.get((d, int(e)), (np.nan, np.nan, 0)) for d, e in zip(log.date, log.espn_id)]
log["vegas"] = [v if n >= 3 else np.nan for v, m, n in V]
log["vmin"] = [m if n >= 3 else np.nan for v, m, n in V]
dl = pd.read_csv(R / "data" / "dfs" / "log.csv")
dl["t"] = pd.to_datetime(dl.fetched_utc, utc=True)
dl["key"] = dl["name"].map(norm)
dff, tips = {}, {}
for (day, key, team), h in dl.groupby(["game_date", "key", "team"]):
    if day not in tips:
        tips[day] = tips_for(day)
    tip = tips[day].get(team)
    if tip is not None:
        b = h[h.t < tip]
        if len(b):
            v = float(b.sort_values("t").iloc[-1].league_proj)
            if v > 0:
                dff[(day, key)] = v
log["dff"] = [dff.get((d, k), np.nan) for d, k in zip(log.date, log.key)]

act = g.set_index(["day", "key"])["fp"]
log["actual"] = [float(act.loc[(d, k)]) if (d, k) in act.index else np.nan for d, k in zip(log.date, log.key)]
game_days = set(g.day)
base = log.dropna(subset=["st"]).copy()
base = base[base.date <= g.day.max()]
dnp = base[base.actual.isna()]
base = base.dropna(subset=["actual"])
ctx = pd.DataFrame([context(k, d) for d, k in zip(base.date, base.key)], index=base.index)
base = base.join(ctx.drop(columns=["team"]))
base["mkt"] = base.vegas.fillna(base.dff)          # the market: Vegas when 3+ lines, else DFF
base["short"] = (base.amin < 0.6 * base.m10).astype(int)
base["err"] = base.st - base.actual

# game spread (blowout risk)
base["spread"] = np.nan
op = R / "data" / "game_odds.csv"
if op.exists():
    o = pd.read_csv(op)
    fix = {"GS": "GSW", "NY": "NYK", "NO": "NOP", "SA": "SAS", "UTAH": "UTA", "WSH": "WAS"}
    sp = {}
    for d, h, a, s in zip(o.date, o.home, o.away, o.spread_home):
        sp[(d, fix.get(h, h))] = sp[(d, fix.get(a, a))] = abs(s) if pd.notna(s) else np.nan
    base["spread"] = [sp.get((d, fix.get(t, t)), np.nan) for d, t in zip(base.date, base.team)]


def m(x):
    return float(np.mean(np.abs(x))) if len(x) else np.nan


P(f"WHERE DOES DELCO MISS  ({base.date.min()} .. {base.date.max()}, games played)")
P(f"player-games with a next-game DELCO number: {len(base)}; with Vegas {base.vegas.notna().sum()}; with DFF {base.dff.notna().sum()}")
P("\n(a) HOW BIG ARE THE DISAGREEMENTS, AND WHO WAS RIGHT")
for mk, lab in (("vegas", "Vegas"), ("dff", "DailyFantasyFuel")):
    d = base.dropna(subset=[mk])
    gap = d.st - d[mk]
    P(f"  {lab}: n={len(d)}  DELCO minus {lab}: mean {gap.mean():+.1f}, middle gap {gap.abs().median():.1f}, 90th pct {gap.abs().quantile(.9):.1f};  5+ apart {float((gap.abs() >= 5).mean()):.0%}, 8+ {float((gap.abs() >= 8).mean()):.0%}")
    P(f"    miss on the same games: DELCO {m(d.st - d.actual):.2f}  {lab} {m(d[mk] - d.actual):.2f}  half-and-half {m((d.st + d[mk]) / 2 - d.actual):.2f}")
    for t in (5, 8):
        for side, sel in (("DELCO higher", gap >= t), ("DELCO lower", gap <= -t)):
            x = d[sel]
            if len(x):
                win = float((np.abs(x[mk] - x.actual) < np.abs(x.st - x.actual)).mean())
                P(f"    {side} by {t}+: n={len(x)}  {lab} closer {win:.0%}  miss DELCO {m(x.st - x.actual):.1f} vs {lab} {m(x[mk] - x.actual):.1f}  actual minus DELCO {float((x.actual - x.st).mean()):+.1f}")
bt = base.dropna(subset=["vegas", "dff"])
P(f"  all three on the same games (n={len(bt)}): DELCO {m(bt.st - bt.actual):.2f}  Vegas {m(bt.vegas - bt.actual):.2f}  DFF {m(bt.dff - bt.actual):.2f}  "
  f"Vegas+DFF half {m((bt.vegas + bt.dff) / 2 - bt.actual):.2f}  thirds {m((bt.vegas + bt.dff + bt.st) / 3 - bt.actual):.2f}")
big = base.dropna(subset=["mkt"])
big = big[(big.st - big.mkt).abs() >= 5]
P(f"  did a big gap come with a no-show or an early exit?  DNP (no points logged): {dnp.assign(mk=dnp.vegas.fillna(dnp.dff)).pipe(lambda x: int(((x.st - x.mk).abs() >= 5).sum()))} big-gap games on top of the {len(big)} played;"
  f" short night (under 60% of usual minutes): {big.short.mean():.0%} of big-gap games vs {base.short.mean():.0%} of all")

# ---------------- (b)+(c) segments
P("\n(b) WHICH SITUATIONS SEPARATE DELCO'S MISSES (games with a market number)")
P("    bias = DELCO minus actual (+ = DELCO too high).  extra = how much further off DELCO was than the market, per game; total = points lost")
d = base.dropna(subset=["mkt"]).copy()
d["dm"] = d.vmin - d.m10
segs = [("all games", d.st > -1),
        ("teammate newly out (played last game)", d.tm_out_new >= 1), ("a regular teammate out", d.tm_out >= 1), ("2+ regular teammates out", d.tm_out >= 2),
        ("a teammate just back", d.tm_back >= 1), ("minutes up 4+ (last 3 v last 10)", d.m3 - d.m10 >= 4), ("minutes down 4+", d.m3 - d.m10 <= -4),
        ("Vegas minutes 3+ above his last 10", d.dm >= 3), ("Vegas minutes 3+ below", d.dm <= -3), ("first 3 games back from 3+ out", d.since_ret <= 2),
        ("new team", d.new_team == 1), ("rookie", d.rookie == 1), ("second night of back-to-back", d.b2b == 1), ("3+ days rest", d.rest3 == 1),
        ("spread 10+ (blowout risk)", d.spread >= 10), ("weak defence opposite (allows 8+ over average)", d.oppd >= 8),
        ("strong defence opposite (8+ under)", d.oppd <= -8), ("home", d.home == 1), ("away", d.home == 0), ("free agent", d.is_fa == 1), ("rostered", d.is_fa == 0),
        ("deep bench (under 20 min)", d.m10 < 20), ("starters' minutes (30+)", d.m10 >= 30), ("questionable / day-to-day", d.status == "DAY_TO_DAY")]
for lab, sel in segs:
    x = d[sel.fillna(False) if hasattr(sel, "fillna") else sel]
    if len(x) < 40:
        P(f"  {lab:40s} n={len(x)} (too few)")
        continue
    ex = np.abs(x.err) - np.abs(x.mkt - x.actual)
    se = float(ex.std() / np.sqrt(len(x)))
    P(f"  {lab:40s} n={len(x):5d}  bias DELCO {x.err.mean():+.1f} market {(x.mkt - x.actual).mean():+.1f}  extra {ex.mean():+.2f} (se {se:.2f})  total {ex.sum():+.0f}")

P("\n(c) THE BIG MISSES GROUPED (market 3+ points closer and at least 5 apart); one main cause each, first that applies")
lost = d[(np.abs(d.err) - np.abs(d.mkt - d.actual) >= 3) & ((d.st - d.mkt).abs() >= 5)].copy()


def cause(r):
    hi = r.st > r.mkt
    if r.short and hi:
        return "played far under his usual minutes; the market saw it coming"
    if r.since_ret <= 2:
        return "coming back from injury"
    if r.new_team:
        return "new team"
    if hi and r.tm_back >= 1:
        return "DELCO too high: teammate came back"
    if not hi and r.tm_out >= 1:
        return "DELCO too low: teammate out"
    if (hi and (r.m3 - r.m10 <= -4 or r.dm <= -3)) or (not hi and (r.m3 - r.m10 >= 4 or r.dm >= 3)):
        return "minutes role changed (benched or promoted)"
    if r.rookie:
        return "rookie"
    return "DELCO too high, no clear reason" if hi else "DELCO too low, no clear reason"


lost["cause"] = lost.apply(cause, axis=1)
lost["extra"] = np.abs(lost.err) - np.abs(lost.mkt - lost.actual)
for c, x in sorted(lost.groupby("cause"), key=lambda kv: -kv[1].extra.sum()):
    P(f"  {c}: {len(x)} games, typical DELCO-vs-market gap {(x.st - x.mkt).abs().median():.0f}, points lost {x.extra.sum():.0f}, DELCO too high in {float((x.st > x.mkt).mean()):.0%}")
    for r in x.sort_values("extra", ascending=False).head(3).itertuples():
        P(f"      {r.name} {r.date}: DELCO {r.st:.0f}, market {r.mkt:.0f}, actual {r.actual:.0f} (minutes {r.amin:.0f}, usual {r.m10:.0f})")
P(f"  total big misses {len(lost)}; the reverse (DELCO 3+ closer, 5+ apart): {int(((np.abs(d.mkt - d.actual) - np.abs(d.err) >= 3) & ((d.st - d.mkt).abs() >= 5)).sum())}")

# ---------------- (d) fixes, held out
P("\n(d) FIXES, fit on the earlier 60% of dates and judged on the later 40%")
rate = lambda x: (x.st / x.m10.clip(lower=10)).clip(0.3, 1.8)


def test(label, frame, fn, grid):
    x = frame.copy()
    dates = sorted(x.date.unique())
    if len(dates) < 8 or len(x) < 200:
        P(f"  {label}: not enough data ({len(x)})")
        return
    cut = dates[int(len(dates) * 0.6)]
    f, t = x[x.date < cut], x[x.date >= cut]
    best = min(grid, key=lambda c: m(fn(f, c) - f.actual))
    new, old = fn(t, best), t.st
    diff = np.abs(new - t.actual) - np.abs(old - t.actual)
    by_day = pd.DataFrame({"d": diff, "k": t.key}).groupby("k").d.sum()
    se = float(by_day.std() * np.sqrt(len(by_day)) / len(t))
    moved = (np.abs(new - old) > 0.01)
    P(f"  {label}: best setting {best}; later dates miss {m(old - t.actual):.2f} -> {m(new - t.actual):.2f} (change {diff.mean():+.2f}, se {se:.2f}; n={len(t)}, moves {moved.mean():.0%} of games"
      + (f", on those {diff[moved].mean():+.2f}" if moved.any() else "") + ")")


W = [round(i / 10, 1) for i in range(11)]
pass
mk_all = base.dropna(subset=["mkt"]).copy()
mk_all["dm"] = mk_all.vmin - mk_all.m10
test("lean toward the market (share of market)", mk_all, lambda x, w: (1 - w) * x.st + w * x.mkt, W)
test("lean toward the market only when 5+ apart", mk_all, lambda x, w: np.where((x.st - x.mkt).abs() >= 5, (1 - w) * x.st + w * x.mkt, x.st), W)
v = base.dropna(subset=["vmin", "m10"]).copy()
test("use Vegas minutes (share of the minutes difference)", v, lambda x, c: x.st + c * (x.vmin - x.m10) * rate(x), W)
a = base.dropna(subset=["m10", "m3"]).copy()
test("extra weight on the last-3 minutes change", a, lambda x, c: x.st + c * (x.m3 - x.m10) * rate(x), [-0.2, -0.1, 0, 0.1, 0.2, 0.3, 0.4])
S = [-4, -3, -2, -1, 0, 1, 2, 3, 4]
test("teammate newly out: add points", a, lambda x, c: x.st + c * (x.tm_out_new >= 1), S)
test("any regular teammate out: add points", a, lambda x, c: x.st + c * (x.tm_out >= 1), S)
test("teammate just back: add points", a, lambda x, c: x.st + c * (x.tm_back >= 1), S)
test("first 3 games back from injury: add points", a, lambda x, c: x.st + c * (x.since_ret <= 2), [-8, -6] + S)
test("react harder to minutes DROPS only", a, lambda x, c: x.st + c * np.minimum(x.m3 - x.m10, 0) * rate(x), [0, 0.2, 0.4, 0.6, 0.8, 1.0])
test("backups (under 22 min) with a teammate newly out: add points", a, lambda x, c: x.st + c * ((x.tm_out_new >= 1) & (x.m10 < 22)), S)
test("use Vegas minutes only when 3+ under usual", v, lambda x, c: x.st + c * np.where(x.vmin - x.m10 <= -3, x.vmin - x.m10, 0) * rate(x), W)
test("new team: add points", a, lambda x, c: x.st + c * (x.new_team == 1), S)
test("free agent: add points", a, lambda x, c: x.st + c * (x.is_fa == 1), [-6, -5] + S)
test("bench (under 20 min): add points", a, lambda x, c: x.st + c * (x.m10 < 20), [-6, -5] + S)
test("one flat correction for everyone", a, lambda x, c: x.st + c, S)
dk = {}
for f_ in sorted((R / "data" / "darko_daily").glob("*.csv")):
    t_ = pd.read_csv(f_)
    for nm_, val in zip(t_["name"], t_["fp_full"]):
        dk[(f_.stem, norm(nm_))] = float(val)
a["darko"] = [dk.get((d_, k), np.nan) for d_, k in zip(a.date, a.key)]
test("mix in DARKO (share)", a.dropna(subset=["darko"]), lambda x, w: (1 - w) * x.st + w * x.darko, W)

(R / "data" / "delco_miss_report.txt").write_text("\n".join(out), encoding="utf-8")

P("\n  STACKED (each step on top of the one before, same held-out dates, games with DARKO)")
s = a.dropna(subset=["darko"]).copy()
dates = sorted(s.date.unique())
cut = dates[int(len(dates) * 0.6)]
f, t = s[s.date < cut], s[s.date >= cut]
drop = lambda x: np.minimum(x.m3 - x.m10, 0) * rate(x)
w = min(W, key=lambda w: m((1 - w) * f.st + w * f.darko - f.actual))
mix = lambda x: (1 - w) * x.st + w * x.darko
c = min([0, 0.2, 0.4, 0.6, 0.8, 1.0], key=lambda c: m(mix(f) + c * drop(f) - f.actual))
step2 = lambda x: mix(x) + c * drop(x)
k = min(S, key=lambda k: m(step2(f) + k * (f.is_fa == 1) - f.actual))
step3 = lambda x: step2(x) + k * (x.is_fa == 1)
for lab, fn in (("DELCO as it is", lambda x: x.st), (f"+ DARKO mix {w}", mix), (f"+ minutes drops {c}", step2), (f"+ free agents {k}", step3)):
    P(f"    {lab:28s} miss {m(fn(t) - t.actual):.2f}  bias {float((fn(t) - t.actual).mean()):+.1f}   free agents only {m((fn(t) - t.actual)[t.is_fa == 1]):.2f}  (n={len(t)})")
(R / "data" / "delco_miss_report.txt").write_text("\n".join(out), encoding="utf-8")
