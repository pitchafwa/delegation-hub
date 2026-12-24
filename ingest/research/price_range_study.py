"""Does it help when several prices agree? (2026-12-24, before "Underpriced" replaced "Buy low" on the Trades page.) Weekly snapshots of the saved trade board and redraft
board since 2026-11-09. For each player: how many of the six views in price_range.py put his price at least 1 point under DELCO, then his games after that day against other
players who looked the same by the league price, and averaged over all six views. Start and roster % (pull_espn_crowd.py, saved since 2026-12-24) can join once there are
weeks of them. Run from ingest/:  .venv/Scripts/python research/price_range_study.py"""
import json
from datetime import date

import numpy as np
import pandas as pd

import price_gap_study as G
import price_range as PR

if __name__ == "__main__":
    pick = {int(x["player"]): (1 if x.get("keeper") else x["n"]) for x in json.load(open(G.REPO / "dashboard/draft_data.json", encoding="utf-8"))["draft"]["picks"] if x.get("player")}
    B = {}
    for ln in G.git("log", "--reverse", "--format=%H %ad", "--date=format-local:%Y-%m-%d", "--", "dashboard/trade_board.json").split("\n"):
        if ln:
            B.setdefault(ln.split()[1], ln.split()[0])
    out = []
    for d in sorted(B)[:-7:7]:
        x = G.snap(B[d], date.fromisoformat(d))
        r = {p["name"]: p for p in json.loads(G.git("show", f"{B[d]}:dashboard/redraft_data.json"))["players"]}
        x["l10"] = [(r.get(n) or {}).get("l10") for n in x.n]
        x = x[(x.gp >= 5) & (x.espn.fillna(0) > 0) & x.l10.notna()].copy()
        s = PR.signals(x.price, x.espn, x.avg, x.l10, [(r.get(n) or {}).get("adp") for n in x.n], [pick.get(int((r.get(n) or {}).get("id") or 0)) for n in x.n])
        V = PR.views(s, x.delco)
        x["agree"], x["under"] = (x.delco.to_numpy()[:, None] - V >= PR.MARGIN).sum(1), (x.delco.to_numpy()[:, None] - V <= -PR.MARGIN).sum(1)
        x["hi"] = np.sort(V, axis=1)[:, 4]
        fut = [[f for q, f in G.G.get(G.nm(n), []) if q >= dd] for n, dd in zip(x.n, x.day)]
        ok = np.array([len(f) >= 5 for f in fut])
        x["fut"] = [np.mean(f) if f else np.nan for f in fut]
        y = x[ok].copy()
        F = y.fut.to_numpy()[:, None] - PR.views({k: v[ok] for k, v in s.items()}, y.fut)
        y["b_league"], y["b_all"] = F[:, 0], F.mean(1)
        out.append(y)
    X = pd.concat(out, ignore_index=True)
    rng = np.random.default_rng(1)

    def show(q, l):
        if len(q) < 10:
            print(f"{l:44} n {len(q)}"); return
        by = [v.to_numpy() for _, v in q.groupby("n").b_all]
        bs = [np.concatenate([by[i] for i in rng.integers(0, len(by), len(by))]).mean() for _ in range(1000)]
        print(f"{l:44} n {len(q):4} ({q.n.nunique():3} players) | vs same league price {q.b_league.mean():+5.1f}, better {(q.b_league > 0).mean():4.0%} | over all six {q.b_all.mean():+5.1f} [{np.percentile(bs, 5):+.1f}, {np.percentile(bs, 95):+.1f}], better {(q.b_all > 0).mean():4.0%} | vs DELCO {(q.fut - q.delco).mean():+.1f}")
    print(f"{X.day.nunique()} snapshots, {len(X)} player-snapshots")
    for a, b in ((0, 1), (2, 3), (4, 4), (5, 6)):
        show(X[X.agree.between(a, b)], f"{a}-{b} of 6 views say underpriced")
    T = X[(X.agree >= 5) & (X.delco >= PR.MIN_DELCO) & ~X.out]
    show(T, "THE LABEL (5+, DELCO 28+, healthy)"); show(T.sort_values("day").drop_duplicates("n"), "  first time only"); show(T[T.price < 28], "  without stars")
    show(X[X.tag.str.contains("Buy low")], "the old Buy low label"); show(X[X.under >= 5], "5+ of 6 say overpriced")
    O = X[(X.under >= 5) & (X.hi >= PR.MIN_DELCO) & ~X.out]
    show(O, "OVERPRICED (5+, priced 28+, healthy)"); show(O.sort_values("day").drop_duplicates("n"), "  first time only"); show(O[O.price < 28], "  without stars"); show(O[O.delco >= 25], "  DELCO 25+")
    show(X[X.tag.str.contains("Sell high")], "the old Sell high label")
