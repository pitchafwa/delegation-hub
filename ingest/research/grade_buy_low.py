"""How have the site's own "Buy low" labels done? (2026-12-24, Tommy: "I worry that we're just tagging players as trade targets that are actually trending down".)
Every day's labels are in the git history of dashboard/trade_board.json (since 2026-11-09), so nothing is reconstructed: for each player's FIRST label (and each later one
after 14+ days without it), his games from that date on against the DELCO and the average printed on the label. Same for "Sell high", and for everyone unlabelled (weekly
snapshots) as the yardstick. Games come from watch_signs.json.
Run from ingest/:  .venv/Scripts/python research/grade_buy_low.py"""
import json
import subprocess
import sys
import unicodedata
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
REPO = Path(__file__).resolve().parents[2]
nm = lambda s: "".join(c for c in unicodedata.normalize("NFKD", s).lower().replace(" jr.", "").replace(" iii", "").replace(" ii", "") if c.isalpha())
W = json.load(open(REPO / "dashboard/watch_signs.json", encoding="utf-8"))
day0 = date.fromisoformat(W["day0"])
G = {nm(p["n"]): [(day0 + timedelta(days=d), f) for d, f in zip(p["d"], p["f"])] for p in W["players"].values()}
git = lambda *a: subprocess.run(["git", *a], cwd=REPO, capture_output=True, text=True, encoding="utf-8").stdout
last = {}
for ln in git("log", "--reverse", "--format=%H %ad", "--date=format-local:%Y-%m-%d", "--", "dashboard/trade_board.json").split("\n"):
    if ln:
        h, d = ln.split()
        last.setdefault(d, h)                  # the first version of the day: before that night's games
rows = []
for d, h in last.items():
    try:
        b = json.loads(git("show", f"{h}:dashboard/trade_board.json"))
    except ValueError:
        continue
    for p in b["players"]:
        t = {x[0] for x in p.get("tags") or []}
        if p.get("delco") and p.get("avg") is not None and (p.get("gp") or 0) >= 5:
            rows.append(dict(day=date.fromisoformat(d), n=p["n"], tid=p["tid"], me=p["tid"] == b["me_id"], delco=p["delco"], avg=p["avg"], lvl=p["lvl"], buy="Buy low" in t, sell="Sell high" in t))
R = pd.DataFrame(rows).sort_values(["n", "day"])
print(f"{len(last)} days of labels, {R.day.min()} to {R.day.max()}; games through {W['through']}")


def after(r, k=99):
    g = G.get(nm(r.n), [])
    x = [f for d, f in g if d >= r.day][:k]
    b = [f for d, f in g if d < r.day][-5:]
    now = R[R.n == r.n].iloc[-1]
    return pd.Series({"g": len(x), "since": np.mean(x) if x else np.nan, "last5": np.mean(b) if b else np.nan, "delco_now": now.delco})


def calls(col):
    x = R[R[col]].copy()
    gap = x.groupby("n").day.diff().map(lambda t: t.days if pd.notna(t) else 99)
    x = x[gap > 14]
    x["days"] = [int((R[(R.n == r.n) & (R.day >= r.day)][col]).sum()) for r in x.itertuples()]
    return pd.concat([x, x.apply(after, axis=1)], axis=1)


def summ(x, lab):
    x = x[x.g >= 5]
    a, d = x.since - x.avg, x.since - x.delco
    print(f"{lab:34} n {len(x):4} | label avg {x.avg.mean():5.1f} DELCO {x.delco.mean():5.1f} since {x.since.mean():5.1f} | vs his avg {a.mean():+5.1f} (better {(a > 0).mean():4.0%}) | vs DELCO {d.mean():+5.1f}, reached it {(d >= 0).mean():4.0%}, 2+ short {(d <= -2).mean():4.0%} | DELCO since {(x.delco_now - x.delco).mean():+5.1f}")


if __name__ == "__main__":
    B, S = calls("buy"), calls("sell")
    print(B[["day", "n", "me", "avg", "delco", "last5", "g", "since", "delco_now", "days"]].sort_values("day").round(1).to_string(index=False))
    summ(B, "Buy low")
    summ(B[B.delco >= 25], "  DELCO 25+")
    for lab, q in (("  last 5 at or above his average", B[B.last5 >= B.avg]), ("  last 5 below his average", B[B.last5 < B.avg])):
        summ(q, lab)
    summ(S, "Sell high")
    days = sorted(R.day.unique())[::7]
    U = R[R.day.isin(days) & ~R.buy & ~R.sell]
    U = pd.concat([U, U.apply(after, axis=1)], axis=1)
    summ(U, "no label (weekly)")
    summ(U[(U.avg - U.delco).between(-5, -2)], "  2 to 5 under DELCO, no label")
    # the real labels by the recent-change score known that morning (watch_signs.py)
    import contextlib
    import io
    with contextlib.redirect_stdout(io.TextIOWrapper(io.BytesIO(), encoding="utf-8")):
        import buy_low_study as BL
    Z = BL.P[BL.P.season == W["season"]][["pid", "date", "sign", "m5", "mavg"]].assign(day=lambda z: pd.to_datetime(z.date).dt.date)
    ids = {nm(p["n"]): int(k) for k, p in W["players"].items()}

    def sign(r):
        z = Z[(Z.pid == ids.get(nm(r.n), -1)) & (Z.day < r.day)]
        return z.sign.iloc[-1] if len(z) else np.nan
    B["sign"] = [sign(r) for r in B.itertuples()]
    print()
    summ(B[B.sign <= -.5], "down sign that morning"); summ(B[B.sign > -.5], "no down sign")
    summ(B[B.day == B.day.min()], "launch day (Nov 9)"); summ(B[B.day > B.day.min()], "labels since")
    x = B[B.g >= 5]; d = x.since - x.delco
    rng = np.random.default_rng(1); q = [rng.choice(d, len(d)).mean() for _ in range(4000)]
    q2 = [rng.choice(x.since - x.avg, len(d)).mean() for _ in range(4000)]
    print(f"vs DELCO median {d.median():+.1f}, 90% range {np.percentile(q, 5):+.1f} to {np.percentile(q, 95):+.1f}; vs his average 90% range {np.percentile(q2, 5):+.1f} to {np.percentile(q2, 95):+.1f}; the label promised {(0.83 * (x.delco - x.avg)).mean():+.1f}")
    T = R[(R.day == R.day.max()) & R.buy].copy(); T["sign"] = [sign(r) for r in T.itertuples()]
    print("\nlabelled today\n" + T[["n", "me", "avg", "delco", "sign"]].sort_values("sign").round(1).to_string(index=False))
