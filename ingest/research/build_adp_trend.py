"""How ESPN draft position moved over the last two weeks -> dashboard/adp_trend.json (Draft tab, 2026-12-30, Tommy). Reads the daily files of pull_espn_crowd.py; writes only
{espn id: [now, then]}. Only days of the same ESPN season are compared (it turns over on July 1). Run from ingest/:  python research/build_adp_trend.py"""
import json
import sys
from datetime import date
from pathlib import Path

import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parent
OUT = ROOT.parent.parent / "dashboard" / "adp_trend.json"
SPAN, UNDRAFTED = 14, 135

season = lambda d: d.year + (d.month >= 7)
days = sorted((date.fromisoformat(f.stem), f) for f in (ROOT / "data" / "espn_crowd").glob("????-??-??.csv"))
if not days:
    sys.exit("no ESPN crowd files yet")
last, f1 = days[-1]
old, f0 = min(((d, f) for d, f in days if season(d) == season(last)), key=lambda x: abs((last - x[0]).days - SPAN))
a, b = (pd.read_csv(f).dropna(subset=["adp"]).set_index("id")["adp"] for f in (f1, f0))
x = pd.concat([a, b], axis=1, keys=["now", "then"]).dropna()
x = x[(x.min(axis=1) > 0) & (x.min(axis=1) < UNDRAFTED)]
OUT.write_text(json.dumps({"season": season(last), "to": str(last), "days": (last - old).days, "p": {str(i): [round(float(r.now), 1), round(float(r.then), 1)] for i, r in x.iterrows()}}, separators=(",", ":")), encoding="utf-8")
print(f"wrote {OUT.name}: {len(x)} players, {old} to {last}")
