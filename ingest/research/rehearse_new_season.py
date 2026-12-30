"""Rehearse another date on a scratch copy: do the scheduled jobs run, and what do they write, after our season ends, over the summer, or on next opening day? (2026-12-30)
Copies the committed + edited working files (no data folder, no secrets) to a temp folder and runs each job there with the clock moved. ESPN is read for real (so next season's league
really does not exist yet); nothing is sent, written to the live folder or pushed: posts are blocked.
From ingest/:  python research/rehearse_new_season.py 2027-07-15 [--next] [job.py ...]
--next also pretends the NBA schedule is out and ESPN has opened the new league (this season's league and schedule, a year later), to watch the switch.   (default jobs: the morning league refresh and one alerts check)
--data copies the model data too (about 0.8 GB), for the daily model jobs; an argument goes after a colon: pull_espn_adp.py:2028"""
import datetime as _dt
import json
import os
import runpy
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

R = Path(__file__).resolve().parent
REPO = R.parent.parent
CHAIN = ["pull_league_rosters.py", "build_draft_data.py", "late_season.py", "build_week_plan.py", "build_schedule_plan.py", "build_playoff_odds.py", "build_scoreboard.py", "build_lineup_fit.py",
         "build_team_usage.py"]
AFTER = [["alerts.py", "check", "--dry-run"], ["alerts.py", "daily", "--dry-run"], ["alerts.py", "weekly", "--dry-run"], ["live_matchup.py", "--dry"], ["set_lineup.py", "--mode", "today", "--out", "live_out"]]


def child(when, script, args):
    """inside the copy: move the clock, block anything that posts, run the script"""
    import numpy, pandas, requests                     # noqa: E401  before the clock moves: their C code needs the real classes
    try:
        import scipy.optimize, scipy.stats             # noqa: E401
    except ImportError:
        pass
    shift = _dt.datetime.fromisoformat(when) - _dt.datetime.now()
    real_dt, real_d = _dt.datetime, _dt.date

    class FakeDT(real_dt):
        @classmethod
        def now(cls, tz=None):
            t = real_dt.now(tz) + shift
            return cls(t.year, t.month, t.day, t.hour, t.minute, t.second, t.microsecond, tzinfo=t.tzinfo, fold=t.fold)

        @classmethod
        def today(cls):
            return cls.now()

    class FakeD(real_d):
        @classmethod
        def today(cls):
            t = real_dt.now() + shift
            return cls(t.year, t.month, t.day)
    _dt.datetime, _dt.date = FakeDT, FakeD
    nxt = os.environ.get("REH_NEXT")
    send = requests.sessions.Session.request

    def guarded(self, method, url, **k):
        if method.upper() != "GET":
            print(f"BLOCKED {method} {url.split('?')[0][:60]}")
            raise requests.ConnectionError("rehearsal: nothing is sent")
        if nxt:
            url = url.replace(f"/seasons/{nxt}", f"/seasons/{int(nxt) - 1}")
        return send(self, method, url, **k)
    requests.sessions.Session.request = guarded
    here = Path(script).resolve()
    sys.path[:0] = [str(here.parent), str(here.parent.parent)]
    sys.argv = [str(here), *args]
    runpy.run_path(str(here), run_name="__main__")


def copy(dst):
    files = subprocess.run(["git", "ls-files"], cwd=REPO, capture_output=True, text=True, encoding="utf-8").stdout.splitlines()
    files += ["ingest/research/" + p.name for p in R.glob("*.py")]
    for f in set(files):
        if f.split("/")[0] in ("dashboard", "ingest", "alerts") and (REPO / f).is_file():
            (dst / f).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(REPO / f, dst / f)


def main():
    day, nxt, jobs = sys.argv[1], "--next" in sys.argv, [j.split(":") for j in sys.argv[2:] if j[:2] != "--"]
    sys.path.insert(0, str(R.parent))
    import config                                      # reads .env into the environment, which the copy's scripts then use
    env = {k: v for k, v in os.environ.items() if k not in ("NTFY_TOPIC", "VAPID_PRIVATE_KEY", "GITHUB_TOKEN", "GH_TOKEN", "ODDS_API_KEY")}
    env.update(LEAGUE_ID=str(config.LEAGUE_ID), HUB_TODAY=day, PYTHONIOENCODING="utf-8")
    dst = Path(tempfile.mkdtemp(prefix=f"hub_{day}_"))
    copy(dst)
    if nxt:
        f = dst / "dashboard" / "nba_schedule.json"
        j = json.loads(f.read_text(encoding="utf-8"))
        j["games"] = {(_dt.date.fromisoformat(d) + _dt.timedelta(days=364)).isoformat(): g for d, g in j["games"].items()}      # 52 weeks: the same weekdays
        f.write_text(json.dumps(j), encoding="utf-8")
        env["REH_NEXT"] = str(int(day[:4]) + 1)
    if "--data" in sys.argv:
        shutil.copytree(R / "data", dst / "ingest" / "research" / "data", dirs_exist_ok=True, ignore=shutil.ignore_patterns("usage_flow_*", "gamelevel", "pbp", "st_*", "*_cache"))
    before = {p.name: p.read_bytes() for p in (dst / "dashboard").glob("*.json")}

    def go(j):
        when = f"{day}T{'16:00' if j[0] == 'alerts.py' and j[1] == 'check' else '09:00'}"
        try:
            p = subprocess.run([sys.executable, str(R / "rehearse_new_season.py"), "--child", when, str(dst / "ingest" / "research" / j[0]), *j[1:]], cwd=dst / "ingest", env=env, capture_output=True,
                               text=True, encoding="utf-8", errors="replace", timeout=400)
            err = [f"exit {p.returncode}"] + (p.stderr or "").strip().splitlines()[-1:] if p.returncode else []
            (dst / f"{j[0]}.log").write_text((p.stdout or "") + (p.stderr or ""), encoding="utf-8")
            return f"{'ok  ' if p.returncode == 0 else 'FAIL'} {' '.join(j)}: " + " | ".join((p.stdout or "").strip().splitlines()[-3:] + err)[:420]
        except subprocess.TimeoutExpired:
            return f"SLOW {j[0]}: over 400s"
    for j in jobs or [[c] for c in CHAIN]:
        print(day, go(j), flush=True)
    changed = sorted(p.name for p in (dst / "dashboard").glob("*.json") if before.get(p.name) != p.read_bytes())
    print(day, "changed:", ", ".join(changed) or "nothing", flush=True)
    if not jobs:
        with ThreadPoolExecutor(2) as ex:
            for r in ex.map(go, AFTER):
                print(day, r, flush=True)
    print(day, "copy left in", dst)


if __name__ == "__main__":
    if sys.argv[1] == "--child":
        child(sys.argv[2], sys.argv[3], sys.argv[4:])
    else:
        sys.stdout.reconfigure(encoding="utf-8")
        main()
