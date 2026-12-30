"""Phone alerts through ntfy (free push notifications; the topic name is the secret).

  python research/alerts.py check     every 15-20 min while games are near: status changes on your roster, new dynasty free agents, lineup problems before tip-off
  python research/alerts.py daily     ~8:30 ET: headline moves for today
  python research/alerts.py weekly    ~9:30 ET on the first day of a matchup (Monday): the week's plan
  python research/alerts.py lineup    every ~5 min on game days (cheap; exits at once if no game of yours tips within 4h): LATE-SCRATCH watch. When a player in
                                      your lineup is ruled out before his game, it names the swap (bench player or free agent) and re-sends a reminder 35 min before tip.
  python research/alerts.py test      one test notification
Flags: --dry-run (print, do not send), --force (ignore time windows and the offseason gate), --now 2026-10-20T09:30 (pretend it is this ET time),
       --pretend-out "Player Name" (test: treat him as ruled out)
Needs NTFY_TOPIC (env).  `check` also needs ESPN_S2 / SWID.  State lives in alerts/state.json so overlapping or duplicate runs never send the same alert twice.
Design rules: alert only on CHANGES; never alert on a suggested add unless the weekly plan actually recommends it; quiet hours 11pm-8am ET (early-tip lineup checks excepted).
"""
import hashlib
import json
import os
import re
import sys
import unicodedata
from datetime import date, datetime, timedelta
from pathlib import Path
from urllib.parse import quote
from zoneinfo import ZoneInfo

import requests
from team_abbr import canon

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.stdout.reconfigure(encoding="utf-8")
ET = ZoneInfo("America/New_York")
ROOT = Path(__file__).resolve().parent.parent.parent
DASH = ROOT / "dashboard"
STATE_PATH = ROOT / "alerts" / "state.json"
SITE = "https://delegation-hub.tommy-valtin.workers.dev/"
try:
    import season_calendar as _SCAL
    ACTIVE_FROM = _SCAL.opener() - timedelta(days=1)   # the day before the opener (derived): nothing is sent before this except `test` and --force
    ACTIVE_TO = date.fromisoformat(_SCAL.load()["periods"][-1]["end"])      # our title week's last day; the NBA plays on for two weeks
except Exception:
    ACTIVE_FROM, ACTIVE_TO = date.min, date.max      # no calendar: better a stray alert than silence
QUIET = (23, 8)                           # no status/FA alerts from 11pm to 8am ET
ARGS = [a for a in sys.argv[1:] if not a.startswith("--")]
DRY = "--dry-run" in sys.argv
FORCE = "--force" in sys.argv
NOW = datetime.now(ET)
for i, a in enumerate(sys.argv):
    if a == "--now":
        NOW = datetime.fromisoformat(sys.argv[i + 1]).replace(tzinfo=ET)
TODAY = NOW.date()
PRETEND_OUT = set()
for i, a in enumerate(sys.argv):
    if a == "--pretend-out":
        PRETEND_OUT.add(sys.argv[i + 1].lower())
TOPIC = os.environ.get("NTFY_TOPIC")
P_STATUS = {"ACTIVE": 0.94, "DAY_TO_DAY": 0.55, "Available": 0.94, "Probable": 0.9, "Questionable": 0.55, "Doubtful": 0.03, "OUT": 0.0, "Out": 0.0,
            "INJURY_RESERVE": 0.0, "SUSPENSION": 0.0}


def norm(n):
    n = unicodedata.normalize("NFKD", n).encode("ascii", "ignore").decode()
    n = re.sub(r"\b(jr|sr|ii|iii|iv)\b\.?", "", n, flags=re.I)
    return re.sub(r"\s+", " ", re.sub(r"[^a-z ]", "", n.lower())).strip()


def load(name):
    global PLAN_URL
    p = DASH / name
    d = json.load(open(p, encoding="utf-8")) if p.exists() else None
    if name == "week_plan.json" and d and d.get("generated"):
        # every alert link names the plan it was built from; the site loads that plan (or newer) before showing it (2026-10-28: an alert said start
        # Wiggins, the page Tommy opened still showed an older plan starting DeRozan)
        PLAN_URL = SITE + "?plan=" + quote(d["generated"], safe="") + "#week"
    return d


def state():
    return json.load(open(STATE_PATH, encoding="utf-8")) if STATE_PATH.exists() else {}


def save_state(s):
    if DRY:
        return
    STATE_PATH.parent.mkdir(exist_ok=True)
    STATE_PATH.write_text(json.dumps(s, indent=1, sort_keys=True), encoding="utf-8")


def _ledger(kind, **kw):
    """append-only record of what we sent (ledger/alerts-YYYY-MM.jsonl), graded later"""
    if DRY:
        return
    try:
        d = ROOT / "ledger"
        d.mkdir(exist_ok=True)
        with open(d / f"alerts-{TODAY.strftime('%Y-%m')}.jsonl", "a", encoding="utf-8") as fh:
            fh.write(json.dumps({"kind": kind, "ts": datetime.now(ET).isoformat(timespec="seconds"), **kw}, ensure_ascii=False, separators=(",", ":")) + chr(10))
    except Exception:
        pass


LEAGUE_ID = 600271905
MY_TEAM_ID = 12
PLAN_URL = SITE + "#week"
ESPN_TEAM = f"https://fantasy.espn.com/basketball/team?leagueId={LEAGUE_ID}&teamId={MY_TEAM_ID}"


def espn_add(pid):
    """ESPN's Add Players page for this player (where the add / claim button is)"""
    return f"https://fantasy.espn.com/basketball/players/add?leagueId={LEAGUE_ID}&playerId={pid}"


def btn(label, url):
    return {"action": "view", "label": label, "url": url, "clear": True}


def app_push(title, body, priority, actions):
    """the same alert as a notification from the home screen app (web push). Devices: ingest/push_subs.json, fetched from R2 by alerts.yml.
    Never print a device address: the repo's run logs are public."""
    key, f = os.environ.get("VAPID_PRIVATE_KEY"), ROOT / "ingest" / "push_subs.json"
    if not key or not f.exists():
        return False
    sent = False
    try:
        from pywebpush import webpush
        data = json.dumps({"title": title, "body": body[:900], "actions": [{"label": a["label"], "url": a["url"]} for a in (actions or [])[:3]]})
        for sub in json.loads(f.read_text(encoding="utf-8")):
            try:
                webpush(sub, data, vapid_private_key=key, vapid_claims={"sub": SITE.rstrip("/")}, ttl=6 * 3600, headers={"Urgency": "high" if priority >= 4 else "normal"}, timeout=30)
                sent = True
            except Exception as ex:
                print("app notification failed:", type(ex).__name__, getattr(getattr(ex, "response", None), "status_code", ""))
    except Exception as ex:
        print("app notifications unavailable:", type(ex).__name__)
    return sent


def push(title, body, priority=3, tags=None, actions=None):
    """phone alert. Keep the title under ~35 characters and the body to 2-3 short lines: iPhone shows about that much without expanding.
    actions: ntfy buttons. Only point at ESPN when there is something to do there NOW; a heads-up for later gets 'Open plan' only."""
    print(f"--- {title} (priority {priority})\n{body}" + (f"\n[buttons: {', '.join(a['label'] for a in actions)}]" if actions else "") + "\n")
    if DRY:
        return True
    app_ok = app_push(title, body, priority, actions)
    if not TOPIC:
        print("NTFY_TOPIC is not set: cannot send")
        ok = False
    else:
        payload = {"topic": TOPIC, "title": title, "message": body[:3800], "priority": priority, "tags": tags or [], "click": PLAN_URL}
        if actions:
            payload["actions"] = actions[:3]
        try:
            ok = requests.post("https://ntfy.sh/", json=payload, timeout=30).status_code == 200
        except Exception as ex:
            print("ntfy send failed:", repr(ex)[:120])
            ok = False
    if title != "Fantasy Hub test":
        _ledger("alert", title=title, body=body[:600], priority=priority, ok=ok)       # ok: ntfy took it (More > Alerts shows the ones that did not)
    return ok or app_ok


STATUS_WORD = {"ACTIVE": "healthy", "DAY_TO_DAY": "day-to-day", "OUT": "out", "INJURY_RESERVE": "on injured reserve", "SUSPENSION": "suspended"}


def ruled_out(espn_status, official):
    """out for today's game: the official report when it lists him (2026-11-02: ESPN kept Curry's one-night rest flagged OUT the next morning), else ESPN"""
    if official in ("Out", "Doubtful"):
        return True
    if official in ("Available", "Probable", "Questionable"):
        return False
    return espn_status in ("OUT", "INJURY_RESERVE", "SUSPENSION")


def roster_lock():
    """ESPN locks ROSTER moves (adds, drops, IR moves) at the day's first NBA tip in this league (FIRSTGAME_SCORINGPERIOD); lineups lock game by game.
    Returns the first tip today (ET) or None when there are no games."""
    t = team_tips()
    return min(t.values()) if t else None


def locked_now():
    lk = roster_lock()
    return lk is not None and NOW >= lk - timedelta(minutes=5)


def et_hm(dt):
    return dt.astimezone(ET).strftime("%-I:%M%p").lower() if os.name != "nt" else dt.astimezone(ET).strftime("%I:%M%p").lstrip("0").lower()


def my_team(W):
    return next((t for t in W["teams"] if t["abbrev"] == W["my_abbrev"]), W["teams"][0])


def in_quiet():
    return NOW.hour >= QUIET[0] or NOW.hour < QUIET[1]


def active():
    return FORCE or ACTIVE_FROM <= TODAY <= ACTIVE_TO


# ============================================================ digests
def best_moves(T, n=3):
    out = []
    for m in (T.get("sequence") or [])[:n]:
        day = _day(m["on"]).capitalize() if m.get("on") else "Now"
        dr = (m.get("drop") or {}).get("name")
        kind = "long-term" if m.get("keep") else "rental"
        out.append(f"{day}: add {m['add']['name']}, drop {dr} ({kind}, {m['gain']:+.0f} pts)" if dr else f"{day}: add {m['add']['name']} ({kind}, {m['gain']:+.0f} pts)")
    return out


def last_week_review(W):
    """Monday brief: how last matchup went against the plan. Expected total at its first plan run vs the final score (live ledger), and the moves you made (players that came onto / left
    your roster across the plan runs), including whether players you dropped came back (the re-add rate the streaming math assumes is about 85%)."""
    led = ROOT / "ledger"
    prev = W["matchup"]["id"] - 1
    if prev < 1 or not led.exists():
        return []
    plans, lives = [], []
    for f in sorted(led.glob("plan-*.jsonl")):
        for l in open(f, encoding="utf-8"):
            try:
                j = json.loads(l)
            except Exception:
                continue
            if j.get("matchup") == prev and j.get("team") == W["my_abbrev"]:
                plans.append(j)
    for f in sorted(led.glob("live-*.jsonl")):
        for l in open(f, encoding="utf-8"):
            try:
                j = json.loads(l)
            except Exception:
                continue
            if j.get("matchup") == prev:
                lives.append(j)
    out = []
    if plans and lives:
        p0, lv = plans[0], lives[-1]
        res = "won" if lv["me"] > lv["opp"] else ("lost" if lv["me"] < lv["opp"] else "tied")
        out.append(f"Last week (matchup {prev} vs {lv.get('opp_abbrev', '?')}): the plan expected {p0['expected_total']:.0f} at the start; you scored {lv['me']:.0f} and {res} {lv['me']:.0f}-{lv['opp']:.0f}"
                   + (f" (it gave you {p0['win_prob'] * 100:.0f}%)" if p0.get("win_prob") is not None else "") + ".")
    if len(plans) >= 2:
        names = {}
        rosters = []
        for j in plans:
            ids = set()
            for pl in j.get("players", []):
                ids.add(pl["id"])
                names[pl["id"]] = pl["name"]
            rosters.append(ids)
        added = set().union(*rosters[1:]) - rosters[0]
        dropped = rosters[0] - rosters[-1]
        gone_then_back = {i for i in rosters[0] if any(i not in r for r in rosters[1:]) and i in rosters[-1]}
        if added or dropped or gone_then_back:
            out.append(f"Moves: {len(added)} add(s)" + (f" ({', '.join(names[i] for i in list(added)[:5])})" if added else "")
                       + (f"; dropped and not back: {', '.join(names[i] for i in list(dropped)[:5])}" if dropped else "")
                       + (f"; dropped and re-added: {', '.join(names[i] for i in list(gone_then_back)[:5])}" if gone_then_back else "") + ".")
        else:
            out.append("Moves: none.")
    return out


def digest(kind):
    W = load("week_plan.json")
    if not W:
        return None
    T = my_team(W)
    M = W["matchup"]
    O = next((t for t in W["teams"] if t["id"] == T.get("opp")), None)
    gen = datetime.fromisoformat(W["generated"].replace("Z", "+00:00")).astimezone(ET)
    lines = []
    wp = T.get("win_prob")
    lines.append(f"Matchup {M['id']} vs {O['abbrev'] if O else '?'}: projected {T.get('proj_final', T['expected_total']):.0f}" + (f" to {T.get('opp_expected', O['expected_total']):.0f}" if O else "") + (f", {wp * 100:.0f}% chance to win." if wp is not None else "."))
    if T.get("ir_moves"):
        for m in T["ir_moves"][:3]:
            lines.append({"to_ir": f"IR: move {m['name']} ({STATUS_WORD.get(m['status'], m['status'].lower())}) to an open IR slot", "activate": f"IR: {m['name']} is healthy but stuck in IR, activate him",
                          "activate_swap": f"IR: activate {m['name']} and drop {m.get('drop', {}).get('name', '?')}" + (f" on {date.fromisoformat(m['on']).strftime('%a')}" if m.get("on") and m["on"] > TODAY.isoformat() else "") + (" (unlocks adds)" if m.get("unlock") else ""),
                          "release_ir": f"IR: drop {m['name']} straight from IR" + (f" on {date.fromisoformat(m['on']).strftime('%a')}" if m.get("on") and m["on"] > TODAY.isoformat() else "") + (" (unlocks adds)" if m.get("unlock") else ""),
                          "stay_ir": f"IR: keep {m['name']} on IR (healthy, so adds stay locked; freeing them is not worth it this week)",
                          "return": f"IR: {m['name']} back {date.fromisoformat(m['on']).strftime('%a') if m.get('on') else 'soon'} ({'NBA report: ' + m['official'].lower() if m.get('src') == 'nba' else "ESPN's date"})" + ((", not worth a spot: drop him then" if m["drop"]["id"] == m["id"] else f", drop {m['drop']['name']} then") if m.get("drop") else "")}.get(m["action"], f"IR: {m['name']}: {m['action']}"))
    mv = best_moves(T, 5 if kind == "weekly" else 3)
    adds_left = M["adds_limit"] - T.get("adds_used", 0)
    lines.append(f"Planned moves ({adds_left} of {M['adds_limit']} adds left):" if mv else "No moves planned this week.")
    lines += ["  " + x for x in mv]
    if kind == "weekly":                                  # trimmed 2026-11-02 (alert audit): matchup, IR moves, planned moves
        return ("Week ahead: " + (f"{len(T.get('sequence') or [])} planned move{'s' if len(T.get('sequence') or []) != 1 else ''}" if mv else "no moves planned")), chr(10).join(lines)
    d = next((x for x in T["days"] if x["date"] == TODAY.isoformat()), None)
    if d:
        if d.get("locked"):
            lines.append("Today: cap reached, nothing counts.")
        elif d.get("sat"):
            lines.append(f"Today: sit {d['sat']} playing player(s) to protect the cap.")
        else:
            lines.append(f"Today: start {len(d['start'])} ({', '.join(x['name'].split()[-1] for x in d['start'][:6])}{'...' if len(d['start']) > 6 else ''}).")
    if kind == "weekly":
        try:
            lines += last_week_review(W)
        except Exception as ex:
            print("last-week review skipped:", repr(ex)[:90])
        SP = load("schedule_plan.json")
        if SP:
            me = next((t for t in SP["teams"] if t["abbrev"] == W["my_abbrev"]), None)
            if me:
                flags = [f"{p['name']} ({p['games'][SP['current_week'] - 1]} games)" for p in me["players"] if "light week soon" in p["flags"] and not p["ir"]][:4]
                if flags:
                    lines.append("Light weeks ahead: " + ", ".join(flags))
    dy = [x for x in (T.get("dynasty_adds") or []) if x.get("new") and x["would_rank"] <= 5][:1]
    if dy:
        lines.append(f"Keeper-level free agent: {dy[0]['name']} (age {dy[0]['age']:.0f}) would be your #{dy[0]['would_rank']} keeper.")
    lines.append(f"Plan as of {gen.strftime('%a')} {_fmt_t(gen)} ET.")
    title = ("Week ahead: " if kind == "weekly" else "Today: ") + (f"{len(T.get('sequence') or [])} planned move{'s' if len(T.get('sequence') or []) != 1 else ''}" if mv else "no moves planned")
    return title, "\n".join(lines)


def heartbeat_problem():
    """the daily model refresh (on GitHub since 2026-12-01, refresh-model.yml; on Tommy's PC before, where it failed silently for 12 days in October 2026): a one-line problem, or None"""
    hb = load("local_refresh_status.json")
    try:
        hb_t = datetime.fromisoformat(hb["finished"]) if hb else None
    except Exception:
        hb_t = None
    if hb_t is None:
        rd = load("redraft_data.json") or {}
        try:
            hb_t = datetime.fromisoformat(rd["generated"]).astimezone(ET)    # before the first heartbeat file: the redraft build is part of the same refresh
        except Exception:
            return None
    if (NOW - hb_t).total_seconds() > 36 * 3600:
        return ("Daily refresh stopped", "The daily model refresh last finished " + hb_t.strftime("%a %b %d") +
                ". Ask Claude to check the \"Daily model refresh\" run on GitHub. Until then the Redraft list, player news and season projections go stale.")
    if hb and hb.get("failed"):
        return ("Daily refresh had errors", "These steps failed this morning: " + ", ".join(hb["failed"][:4]) + ". The rest of the site still updates.")
    return None


def run_heartbeat():
    """runs in the daily-brief slot (8:30am ET): an alert only when the PC refresh is stale or failed, at most once a day"""
    s = state()
    if not (TODAY >= ACTIVE_FROM or FORCE):                # all summer too: the refresh rebuilds the career models on July 1
        return
    if not FORCE and s.get("sent", {}).get("heartbeat") == TODAY.isoformat():
        return
    msg = heartbeat_problem()
    if msg and push(msg[0], msg[1], priority=3, tags=["warning"]) and not DRY:
        s.setdefault("sent", {})["heartbeat"] = TODAY.isoformat()
        save_state(s)


def run_digest(kind):
    s = state()
    sent = s.setdefault("sent", {})
    W = load("week_plan.json")
    if not FORCE:
        if not active():
            print("before the season: nothing sent")
            return
        if kind == "daily" and not (8 * 60 + 25 <= NOW.hour * 60 + NOW.minute < 12 * 60):
            print("outside the daily-brief window")
            return
        if kind == "weekly":
            if not (9 * 60 + 25 <= NOW.hour * 60 + NOW.minute < 13 * 60):
                print("outside the weekly-brief window")
                return
            if not (NOW.weekday() == 0 or (W and W["matchup"]["start"] == TODAY.isoformat())):
                print("not the first day of a matchup")
                return
        key = TODAY.isoformat() if kind == "daily" else str(W["matchup"]["id"] if W else TODAY)
        if sent.get(kind) == key:
            print(f"{kind} brief already sent ({key})")
            return
    r = digest(kind)
    if not r:
        print("no plan available")
        return
    if push(r[0], r[1], priority=3 if kind == "weekly" else 2, tags=["basketball"]) and not DRY:
        sent[kind] = TODAY.isoformat() if kind == "daily" else str(W["matchup"]["id"])
        save_state(s)


# ============================================================ live checks
def official_today(keys):
    try:
        import nba_injury_reports as NIR
        st, at = NIR.latest_statuses(NOW)
        return {k: v for (g, k), v in st.items() if g == TODAY.isoformat() and k in keys}
    except Exception as ex:
        print("official report unavailable:", ex)
        return {}


def first_tip(W, T):
    sched = load("nba_schedule.json") or {}
    teams = {p["team"] for p in T["roster"] if not p["ir"]}
    tips = []
    for a, h, t in sched.get("games", {}).get(TODAY.isoformat(), []):
        if a in teams or h in teams:
            hh, mm = int(t[:2]), int(t[3:5])
            dt = datetime(TODAY.year, TODAY.month, TODAY.day, hh, mm, tzinfo=ZoneInfo("UTC"))
            if hh < 10:
                dt += timedelta(days=1)                        # 00:00-09:59Z is the evening of the same ET date
            tips.append(dt.astimezone(ET))
    return min(tips) if tips else None


PLAN_RUNS_UTC = [(1, 7), (5, 7), (9, 37), (19, 7), (22, 7)]   # scheduled plan builds: refresh-gameday x4 and the morning refresh-league


def league_refresh_check(s):
    """GitHub starts the scheduled morning refresh (rosters, schedule, plan, odds, team usage) 3-7 hours late. This job is started on time by cron-job.org,
    so from 6am ET it starts that refresh itself when today's has not run yet (the workflow step after this script dispatches refresh-league), once a day."""
    if NOW.hour < 6 or s.get("league_req") == TODAY.isoformat():
        return
    LR = load("nba_schedule.json") or {}            # written only by the morning refresh (the game-day runs also rewrite the rosters, so those cannot tell)
    try:
        gen = datetime.fromisoformat(LR["generated"]).astimezone(ET)
    except Exception:
        return
    if gen.date() >= TODAY:
        return
    print(f"morning league refresh has not run today (last run {gen:%a %H:%M} ET): starting it")
    s["league_req"] = TODAY.isoformat()
    if not DRY:
        (Path(__file__).resolve().parent.parent / "league_request.txt").write_text("morning refresh missing", encoding="utf-8")


def report_change_rebuild(T, mine, off, s):
    """2026-11-21 (Tommy, after Jerome): before today's roster lock, a new NBA injury report designation for one of my players, or for a free agent the plan
    weighed, asks for a fresh plan, so morning news reaches the plan before moves lock (early-tip days have no scheduled build between ~4:30am and 2pm ET).
    Baseline: what the plan was built with (my players) or the first status seen today (free agents). One request per set of changes."""
    if locked_now():
        return
    t0 = TODAY.isoformat()
    plan_off = {int(p["id"]): p.get("official") for p in T["roster"]}
    changes = []
    for p in mine.roster:
        o = off.get(norm(p.name).replace(" ", ""))
        if o is not None and int(p.playerId) in plan_off and o != plan_off[int(p.playerId)]:
            changes.append(f"{p.name} {plan_off[int(p.playerId)] or 'not listed'} to {o}")
    fa = {norm(v["name"]).replace(" ", ""): v["name"] for v in (T.get("pickup_checks") or {}).values() if v.get("name")}
    if fa:
        fo = official_today(set(fa))
        base = s.get("fa_official") or {}
        if base.get("date") != t0:
            base = {"date": t0, "st": {}}
        for k, o in fo.items():
            b0 = base["st"].get(k)
            if b0 is None:
                base["st"][k] = o
            elif b0 != o:
                changes.append(f"{fa[k]} {b0} to {o}")
                base["st"][k] = o
        s["fa_official"] = base
    if not changes:
        return
    sig = t0 + ":" + "|".join(sorted(changes))
    if s.get("report_rebuild_sig") == sig:
        return
    s["report_rebuild_sig"] = sig
    request_rebuild(s, "NBA injury report: " + ", ".join(changes[:4]))


def plan_rebuild_check(W, T, mine, s):
    """Ask for a fresh plan (the workflow step after this script dispatches refresh-gameday when rebuild_request.txt exists) when
    (a) Tommy's ESPN roster no longer matches the roster the plan was built from (he made a move), or (b) a scheduled plan build was skipped.
    At most one request every 10 minutes; a skipped run is retried once."""
    now = datetime.now(ZoneInfo("UTC")) if "--now" not in sys.argv else NOW.astimezone(ZoneInfo("UTC"))
    last = s.get("plan_rebuild") or {}
    last_at = datetime.fromisoformat(last["at"]) if last.get("at") else None
    if last_at and (now - last_at) < timedelta(minutes=10):
        return
    gen = datetime.fromisoformat(W["generated"]).astimezone(ZoneInfo("UTC"))
    plan_ids = T.get("espn_ids") or sorted(int(p["id"]) for p in T["roster"])     # espn_ids: today's ESPN roster the plan was built from (the plan's own roster may include tomorrow's players: roster bridge)
    espn_ids = sorted(int(p.playerId) for p in mine.roster)
    why = None
    if plan_ids != espn_ids:
        added = [p.name for p in mine.roster if int(p.playerId) not in set(plan_ids)]
        gone = [p["name"] for p in T["roster"] if int(p["id"]) not in set(espn_ids)]
        sig = ",".join(map(str, espn_ids))
        if last.get("sig") == sig and last_at and gen > last_at:
            return                                             # already rebuilt for this roster (e.g. ESPN's roster read lags); do not loop
        why = "roster changed: " + ", ".join([f"+{n}" for n in added] + [f"-{n}" for n in gone])
    else:
        sig = last.get("sig")
        # most recent scheduled build that should have finished by now (30 min grace for GitHub's delays)
        cands = []
        for d in (0, 1):
            day = (now - timedelta(days=d)).date()
            for hh, mm in PLAN_RUNS_UTC:
                t = datetime(day.year, day.month, day.day, hh, mm, tzinfo=ZoneInfo("UTC"))
                if t <= now - timedelta(minutes=30):
                    cands.append(t)
        exp = max(cands) if cands else None
        if exp and gen < exp - timedelta(minutes=10) and not (last_at and last_at >= exp):
            why = f"scheduled build at {exp.strftime('%H:%MZ')} did not run (plan from {gen.strftime('%H:%MZ')})"
    if not why:
        return
    request_rebuild(s, why, sig, now)


def request_rebuild(s, why, sig=None, now=None):
    now = now or datetime.now(ZoneInfo("UTC"))
    print("plan rebuild requested:", why)
    s["plan_rebuild"] = {"at": now.isoformat(timespec="seconds"), "sig": sig if sig is not None else (s.get("plan_rebuild") or {}).get("sig"), "why": why}
    if not DRY:
        (Path(__file__).resolve().parent.parent / "rebuild_request.txt").write_text(why, encoding="utf-8")


def run_check():
    from espn_api.basketball import League
    import config
    s = state()
    W = load("week_plan.json")
    if not W:
        print("no plan file")
        return
    T = my_team(W)
    lg = League(league_id=config.LEAGUE_ID, year=W["season"], espn_s2=config.ESPN_S2, swid=config.SWID)
    mine = next(t for t in lg.teams if t.team_abbrev == W["my_abbrev"])
    plan_by_id = {p["id"]: p for p in T["roster"]}
    keys = {norm(p.name).replace(" ", ""): p for p in mine.roster}
    off = official_today(set(keys))
    can_send = active() or FORCE
    first_run = "last_status" not in s
    prev = s.get("last_status", {})
    cur, msgs = {}, []
    for p in mine.roster:
        pk = str(p.playerId)
        e = (p.injuryStatus or "ACTIVE")
        o = off.get(norm(p.name).replace(" ", ""))
        cur[pk] = {"espn": e, "official": o, "date": TODAY.isoformat()}
        old = prev.get(pk)
        pl = plan_by_id.get(p.playerId, {})
        relevant = (pl.get("level", 0) >= 20) or (p.lineupSlot not in ("BE", "IR"))
        if old is None or not relevant or p.lineupSlot == "IR":
            continue
        changed_e = old["espn"] != e
        changed_o = old.get("official") != o and o is not None and old.get("date") == TODAY.isoformat()
        if not (changed_e or changed_o):
            continue
        p_before = P_STATUS.get(old.get("official") if old.get("date") == TODAY.isoformat() and old.get("official") else old["espn"], 0.94)
        p_after = P_STATUS.get(o or e, 0.94)
        left = len([g for g in pl.get("games", []) if g >= TODAY.isoformat()])
        impact = pl.get("level", 0) * left * (p_after - p_before)
        what = f"{old['espn']} to {e}" if changed_e else f"official report now {o}"
        adv = next((a for a in (T.get("injury_advice") or []) if a["id"] == p.playerId), None)
        if adv and e in ("OUT", "INJURY_RESERVE"):
            what += f". Expected out about {adv['plan_games']:.0f} more games; {adv['verdict'].lower()}"
        msgs.append((abs(impact), f"{p.name}: {what}" + (f" (official: {o})" if o and changed_e else "") + (f". About {impact:+.0f} pts over {left} game(s) left this week." if left and abs(impact) >= 5 else ".")
                     + (" He is in your lineup." if p.lineupSlot not in ("BE", "IR") else "")))
    s["last_status"] = cur
    drops = s.setdefault("my_drops", {})
    for pk in prev:
        if pk not in cur:
            drops[pk] = TODAY.isoformat()
    for k in [k for k, d in drops.items() if (TODAY - date.fromisoformat(d)).days > 4 or k in cur]:
        drops.pop(k)
    if active() or FORCE:
        try:
            plan_rebuild_check(W, T, mine, s)
        except Exception as ex:
            print("plan rebuild check failed:", repr(ex)[:120])
        try:
            report_change_rebuild(T, mine, off, s)
        except Exception as ex:
            print("report change check failed:", repr(ex)[:120])
        try:
            league_refresh_check(s)
        except Exception as ex:
            print("league refresh check failed:", repr(ex)[:120])
    # ---- status alerts
    if msgs:
        print("status changes (no alert; late-scratch and the plan handle them):", "; ".join(m for _, m in msgs)[:300])
    # ---- pickup alert: a player who should almost certainly be picked up just became available (free agent now, or dropped onto waivers)
    try:
        pickup_alert(lg, W, T, s, mine, can_send)
    except Exception as ex:
        print("pickup check failed:", ex)
    try:
        roster_fix_alert(T, s, mine, can_send)
    except Exception as ex:
        print("roster fix check skipped:", repr(ex)[:90])
    try:
        plan_move_alert(lg, T, s, mine, can_send)
        lock_in_alert(lg, T, s, mine, can_send)
        stash_alert(T, s, mine, can_send)
        plan_target_watch(lg, T, s, mine, can_send)
    except Exception as ex:
        print("plan target watch skipped:", repr(ex)[:90])
    # (injury-opportunity adds are announced by plan_move_alert, which names the injury news as the reason: one message per move)
    # ---- lineup checks: planned starter benched / OUT player in the lineup before the first tip, and the per-game late-scratch watch with a named swap
    ir_back_alert(T, s, mine, off, can_send)
    first_tip_check(W, T, mine, off, s, can_send)
    late_scratch_watch(W, T, mine, off, s, can_send, plan_by_id)
    save_state(s)


def p_taken(ll):
    """chance another team takes a just-available player within about two days (2024-26, players dropped after 4+ recent games, by his points per game before the drop): 34+ = 25%, 27-34 = 16%, lower = 12%"""
    return 0.25 if (ll or 0) >= 33 else (0.16 if (ll or 0) >= 27 else 0.12)


def _backup_text(bk, n=2):
    """backups that still gain points; a backup that loses points is not a backup"""
    return ", then ".join(f"{b['name']} ({b['net']:+.0f})" for b in [b for b in bk if b.get("net", 0) > 0][:n])


def _day(d):
    """'today', 'tomorrow' or the weekday, for an ISO date"""
    d = date.fromisoformat(d) if isinstance(d, str) else d
    return "today" if d == TODAY else ("tomorrow" if (d - TODAY).days == 1 else d.strftime("%a"))


def _move_kind(m):
    """what the add is, in words: a long-term pickup or a short rental (and when to let him go)"""
    a = m["add"]["name"]
    dr = (m.get("drop") or {}).get("name")
    if m.get("keep"):
        return f"Long-term pickup: {a} replaces {dr} for the rest of the season." if dr else f"Long-term pickup: {a} stays for the rest of the season."
    if m.get("release"):
        return f"Short-term rental: drop {a} again after {_after(m['release'])}."
    if m.get("hold_through") and m["hold_through"] > m["on"]:
        return f"Short-term rental: drop {a} again after {_after(m['hold_through'])}."
    return f"One-game rental: drop {a} again after {_after(m['on'])}."


def _gain_text(m):
    """the gain in plain parts: this week's points (and how much they count, given how close the matchup is), next week's points, the rest of the season"""
    tr, tv, nx, fc = m.get("this_raw"), m.get("this_val"), m.get("next_gain", 0.0) or 0.0, m.get("future_cost", 0.0) or 0.0
    if tr is None:
        return f"Gain: about {m['gain']:+.0f}."
    parts = []
    if abs(tr) >= 1:
        lev = (tv / tr) if tr else 1.0
        note = " (counts about double: the matchup is close)" if lev >= 1.6 else (" (counts extra: the matchup is close)" if lev >= 1.25 else (" (counts little: this matchup looks decided)" if lev <= 0.5 else ""))
        parts.append(f"{tr:+.0f} this week{note}")
    if abs(nx) >= 1:
        parts.append(f"{nx:+.0f} next week")
    if fc >= 1:
        parts.append(f"{-fc:+.0f} expected later (the chance you lose {(m.get('drop') or {}).get('name', 'the dropped player')} for good)")
    elif fc <= -1:
        parts.append(f"{-fc:+.0f} over the rest of the season")
    return "Points: " + "; ".join(parts) + "." if parts else f"Gain: about {m['gain']:+.0f}."


def _after(d):
    w = _day(d)
    return "tonight's game" if w == "today" else ("tomorrow's game" if w == "tomorrow" else f"his {w} game")


def plan_guidance(T, pid):
    """one plain sentence (or two) on what the plan does with this player this season, so the keeper-level alert and the plan agree. Returns (text, tag)."""
    sq = next((m for m in (T.get("sequence") or []) if str(m["add"]["id"]) == str(pid)), None)
    pc = (T.get("pickup_checks") or {}).get(str(pid))
    now = (pc or {}).get("now")
    if sq:
        day = _day(sq["on"])
        drop = (sq.get("drop") or {}).get("name") or "an open roster spot"
        P = p_taken(sq["add"].get("ll") or sq["add"].get("level"))
        bk = sq.get("backups") or []
        alt = ""
        what = f"Plan: add {day}, drop {drop} ({sq['gain']:+.0f} pts)."
        if now and sq["on"] > TODAY.isoformat():
            ev_wait = (1 - P) * sq["gain"] + P * max(0.0, bk[0]["net"] if bk else 0.0)
            if now["net"] > ev_wait:
                return what + " Better to add him now.", "add now"
            return what + " Waiting is still better.", f"add {day}"
        return what + alt, f"add {day}"
    if pc:
        keep = {"kind": "keep", **{k: pc.get(k) for k in ("net", "adj", "wk", "fut", "drop", "on")}} if pc.get("drop") and pc.get("net", -1e9) > -1e8 else None
        rent = dict(pc["rent"], kind="rent") if pc.get("rent") else None
        best = rent if rent and (not keep or (rent.get("adj", rent["net"]) >= (keep.get("adj") if keep.get("adj") is not None else keep["net"]))) else keep
        if best and best["net"] >= 6:
            how = "a long-term pickup" if best["kind"] == "keep" else "a short rental"
            return f"Plan: not this week (the planned moves beat him).", "not in plan"
        return "Plan: no help this season.", "no help this season"
    return "", ""


def _mark_announced(T, pid, s):
    """the pickup alert already told you about this plan move (today's or tomorrow's): do not send the plan-move alert for it as well"""
    ann = s.setdefault("plan_announced", {})
    for m in (T.get("sequence") or []):
        if str(m["add"]["id"]) == str(pid) and 0 <= (date.fromisoformat(m["on"]) - TODAY).days <= 1:
            base = f"{m['add']['id']}:{m['on']}:{norm((m.get('drop') or {}).get('name') or '')}"
            ann[base + (":today" if m["on"] == TODAY.isoformat() else ":eve")] = TODAY.isoformat()
            ann.setdefault(base, TODAY.isoformat())


def roster_fix_alert(T, s, mine, can_send):
    """free IR moves the plan wants (move an injured player into an open IR slot, activate a healthy one): checked against ESPN right now so a move you already made is not repeated"""
    if not can_send or (in_quiet() and not FORCE):
        return
    sent = s.setdefault("rosterfix_sent", {})
    for k in [k for k, d in sent.items() if (TODAY - date.fromisoformat(d)).days > 3]:
        sent.pop(k)
    if locked_now():
        return                                                   # after today's roster lock an IR move only counts tomorrow: tomorrow's check says it
    slot = {int(p.playerId): p.lineupSlot for p in mine.roster}
    for m in (T.get("ir_moves") or []):
        pid = int(m["id"]) if m.get("id") is not None else None
        if pid is None or pid not in slot:
            continue
        in_ir = slot[pid] == "IR"
        if (m["action"] == "to_ir" and in_ir) or (m["action"] != "to_ir" and not in_ir):
            continue                                             # already done in ESPN
        if m["action"] != "to_ir":
            continue                                             # activations: ir_back_alert checks ESPN live and says it once
        key = f"{pid}:{m['action']}"
        if key in sent:
            continue
        st = {"OUT": "out", "INJURY_RESERVE": "on injured reserve", "SUSPENSION": "suspended"}.get(m.get("status"), "injured")
        if m["action"] == "to_ir":
            title, body = f"Move {m['name']} to IR", f"He's {st}. Free move; it opens a roster spot."
        elif m["action"] == "activate_swap":
            title, body = f"Activate {m['name']} from IR", f"He's no longer listed out but stuck on IR. Activate him, drop {(m.get('drop') or {}).get('name', 'your lowest-value player')}."
        else:
            title, body = f"Activate {m['name']} from IR", ("He's no longer listed out but stuck on IR. Your roster is full: drop someone to activate him." if m["action"] == "activate_needs_spot" else "He's no longer listed out but stuck on IR. Move him to your bench or lineup.")
        if m.get("unlocks") and m["unlocks"] > 0.5:
            body += f" +{m['unlocks']:.0f} pts this week."
        if push(title, body, priority=4, tags=["hospital"], actions=[btn("Open my team", ESPN_TEAM)]):
            sent[key] = TODAY.isoformat()


def ir_back_alert(T, s, mine, off, can_send):
    """A player in an IR slot whom ESPN no longer lists as out. Follows the plan (2026-11-02 alert audit: Murray and Jerome got three alerts each over two days,
    two after midnight, and Jerome was stashed on purpose):
      * the plan does not know yet (no IR move for him) -> no message, ask for a rebuild; the rebuilt plan decides activate or keep;
      * the plan keeps him on IR (stay_ir, or activation on a later day) -> no message;
      * the plan activates him today -> one message per player per day, before today's roster lock (after it an activation only counts tomorrow: tomorrow's alert),
        overnight only if his game is within 2 hours."""
    if not can_send:
        return
    sent = s.setdefault("irback_sent", {})
    for k in [k for k, d in sent.items() if (TODAY - date.fromisoformat(d)).days > 3]:
        sent.pop(k)
    if off is None:
        off = official_today({norm(p.name).replace(" ", "") for p in mine.roster})
    tips = team_tips()
    lock = roster_lock()
    for p in mine.roster:
        e = p.injuryStatus or "ACTIVE"
        if p.lineupSlot != "IR":
            continue
        if e in ("OUT", "INJURY_RESERVE", "SUSPENSION"):
            # 2026-11-21 (Jerome): ESPN can keep a player OUT for hours after the NBA report lists him Probable, past the first tip, when IR moves lock.
            # The plan brings him back on the report's word; this says so before the lock.
            o = off.get(norm(p.name).replace(" ", "")) if off is not None else None
            pm = next((m for m in (T.get("ir_moves") or []) if int(m.get("id") or 0) == int(p.playerId)), None)
            if e != "OUT" or o not in ("Probable", "Available", "Questionable"):
                continue
            if not pm or pm["action"] != "return" or pm.get("on") != TODAY.isoformat():
                if f"irq:{p.playerId}:{TODAY.isoformat()}" not in sent and not locked_now():
                    sent[f"irq:{p.playerId}:{TODAY.isoformat()}"] = TODAY.isoformat()
                    request_rebuild(s, f"{p.name} listed {o} on the NBA injury report")
                continue
            if locked_now() or (in_quiet() and not FORCE):
                continue
            key = f"{p.playerId}:{TODAY.isoformat()}"
            if key in sent:
                continue
            lock = roster_lock()
            body = (f"NBA injury report: {o.lower()} tonight. ESPN still lists him out and may not update before IR moves lock"
                    + (f" at {_fmt_t(lock)}" if lock else "") + ". Once he's on your bench you can start or sit him right up to his tip.")
            if pm.get("drop") and int(pm["drop"]["id"]) != int(p.playerId):
                body += f" Drop {pm['drop']['name']} to make room."
            if push(f"Activate {p.name} from IR now", body, priority=4, tags=["hospital"], actions=[btn("Open my team", ESPN_TEAM)]):
                sent[key] = TODAY.isoformat()
            continue
        if f"{p.name} off IR from tomorrow" in (T.get("bridge") or []):
            continue                                             # already activated in ESPN for tomorrow
        pm = next((m for m in (T.get("ir_moves") or []) if int(m.get("id") or 0) == int(p.playerId)), None)
        if pm is None:
            if f"irq:{p.playerId}:{TODAY.isoformat()}" not in sent:
                sent[f"irq:{p.playerId}:{TODAY.isoformat()}"] = TODAY.isoformat()
                request_rebuild(s, f"{p.name} back from IR ({e})")
            continue
        if pm["action"] not in ("activate", "activate_swap", "release_ir") or (pm.get("on") or TODAY.isoformat()) > TODAY.isoformat():
            continue
        if lock is not None and NOW >= lock - timedelta(minutes=5):
            continue
        tip = tips.get(canon(p.proTeam or ""))
        if in_quiet() and not FORCE and not (tip and NOW < tip <= NOW + timedelta(hours=2)):
            continue
        key = f"{p.playerId}:{TODAY.isoformat()}"
        if key in sent:
            continue
        o = off.get(norm(p.name).replace(" ", ""))
        body = f"ESPN lists him {STATUS_WORD.get(e, e.lower())}" + (f" (injury report: {o})" if o else "") + ". He can't score from IR."
        if pm["action"] == "activate_swap" and pm.get("drop"):
            body += f" Activate him and drop {pm['drop']['name']}."
        elif pm["action"] == "release_ir":
            body += " Drop him straight from IR: that unlocks your adds."
        if lock is not None:
            body += f" Do it before {_fmt_t(lock)}, when roster moves lock for today."
        if pm.get("unlocks") and pm["unlocks"] > 0.5:
            body += f" +{pm['unlocks']:.0f} pts this week."
        if push(f"{'Drop' if pm['action'] == 'release_ir' else 'Activate'} {p.name} from IR", body, priority=4, tags=["hospital"], actions=[btn("Open my team", ESPN_TEAM)]):
            sent[key] = TODAY.isoformat()


def plan_move_alert(lg, T, s, mine, can_send):
    """Tells you when the weekly plan wants a pickup, so you never have to open the page to find out:
      * TODAY'S move, the first time the plan has it (one message per player, day and drop; if the plan changes the drop you get the new version);
      * TOMORROW'S move, as an evening heads-up (6pm ET on) so the add can be made first thing, or a waiver claim placed in time;
      * a REMINDER about two hours before his game if today's add still has not been made;
      * a player on waivers: the claim has to be in before the 3am run, and the message says so.
    plan_target_watch only reports a player as 'taken' after he was announced here."""
    import waivers as WV
    if not can_send:
        return
    _pool = WV.available_pool(lg, 300)
    pool = {int(p["id"]) for p in _pool}
    on_waivers = {int(p["id"]) for p in _pool if p.get("status") == "WAIVERS"}
    mine_ids = {int(p.playerId) for p in mine.roster}
    ann = s.setdefault("plan_announced", {})
    for k in [k for k, d in ann.items() if (TODAY - date.fromisoformat(d)).days > 3]:
        ann.pop(k)
    tips = team_tips()
    lock = roster_lock()
    for m in (T.get("sequence") or []):
        on = date.fromisoformat(m["on"])
        days_to = (on - TODAY).days
        pid = int(m["add"]["id"])
        if days_to != 0 or pid in mine_ids:
            continue                                             # tomorrow's moves: no heads-up (not actionable); the lock-in alert tonight or this alert tomorrow covers them
        w = m["add"].get("waiver")
        if pid not in pool and not w:
            continue
        drop = (m.get("drop") or {})
        a = m["add"]["name"]
        dr = drop.get("name")
        if drop.get("id") is not None and int(drop["id"]) not in mine_ids and m.get("chain"):
            dr = m["chain"]                                      # the earlier add in this chain was not made: the player it would have replaced is the drop
        base = f"{pid}:{m['on']}:{norm(dr or '')}"               # keyed on what the message says (2026-10-31: two plan versions, same text, two alerts)
        claim = bool(w) and (pid in on_waivers or pid not in pool)   # on waivers: the claim has to be in BEFORE the 3am run, i.e. tonight
        if not claim and lock is not None and NOW >= lock - timedelta(minutes=5):
            # roster moves locked at the day's first tip: an add now only counts from tomorrow, so today's move is gone. Say nothing; get a plan that knows it
            if base + ":late" not in ann:
                ann[base + ":late"] = TODAY.isoformat()
                request_rebuild(s, f"{a}: today's roster lock passed before the add")
            continue
        bkl = [b for b in (m.get("backups") or []) if b.get("net", 0) > 0]
        tail = f" If he's gone: {bkl[0]['name']}." if bkl else ""
        drop_txt = f"Drop {dr}" if dr else "Open roster spot"
        if claim:
            title = f"Tonight: claim {a}"
            body = f"{drop_txt} in the claim. Waivers run {WV.when(w)}. {_kind_text(m)} +{m['gain']:.0f} pts.{tail}"
            acts = [btn("Claim in ESPN", espn_add(pid)), btn("Open plan", PLAN_URL)]
        else:
            title = f"Now: add {a}"
            body = f"{drop_txt}" + (f" before {_fmt_t(lock)}, when today's first game locks roster moves" if lock is not None else "") + f". {_kind_text(m)} +{m['gain']:.0f} pts.{tail}"
            acts = [btn("Add in ESPN", espn_add(pid)), btn("Open plan", PLAN_URL)]
        if (FORCE or not in_quiet()) and base + ":today" not in ann and base + ":lock" not in ann:
            if push(title, body, priority=4, tags=["arrows_counterclockwise"], actions=acts):
                ann[base + ":today"] = TODAY.isoformat()
                ann.setdefault(base, TODAY.isoformat())
        # reminder: today's add still not made and the day's roster lock is about two hours away
        if not claim and pid in pool and lock is not None and base + ":rem" not in ann:
            mins = (lock - NOW).total_seconds() / 60
            if 5 < mins <= 120:
                if push(f"Still to do: add {a}", f"{drop_txt} before {_fmt_t(lock)} ({int(mins)} min), when roster moves lock for today.", priority=5, tags=["alarm_clock"], actions=[btn("Add in ESPN", espn_add(pid))]):
                    ann[base + ":rem"] = TODAY.isoformat()


def _kind_text(m):
    """long-term, or a rental with the day to let him go"""
    if m.get("keep"):
        return "Long-term pickup,"
    end = m.get("release") or m.get("hold_through") or m["on"]
    return f"Rental: drop him after {_after(end)}," if end else "Rental,"


# ---------- LOCK IN TONIGHT (2026-10-27, Tommy): ESPN locks roster moves at the day's first NBA tip (league setting rosterLocktimeType FIRSTGAME_SCORINGPERIOD; lineups
# lock game by game). After that an add/drop takes effect TOMORROW and the dropped player still counts tonight, so tomorrow's pickup can be made tonight and nobody can
# take him overnight. Only on DailyFantasyFuel's number, never ours: lock_early_study.py found DFF's night-before number moves little by tip (90% within ~10 pts) while
# ours misses DFF by up to ~15 for free agents and runs ~6 high. So the 5-minute job watches for DFF posting tomorrow's slate (usually 10pm-midnight), asks for a plan
# rebuild at once, and the rebuilt plan's moves for tomorrow that rest on DFF and still clear LOCK_MIN_GAIN get one alert, even late at night.
LOCK_MIN_GAIN = 10.0          # the move's gain must survive a typical DFF night-before-to-tip swing (90th percentile about 10)
LOCK_UNTIL_H = 2              # lock-in alerts run until 2am ET; later, the morning alerts take over
DFF_WATCH_MIN = 15            # minutes between DFF page checks while waiting for tomorrow's slate (one request each)
DFF_POSTED_ROWS = 40          # rows for a date before the slate counts as posted


def lock_target():
    """the date a move made right now first counts for, when that is a lock-in-tonight situation: tomorrow after today's first tip, or today between midnight
    and LOCK_UNTIL_H (the overnight slate). None otherwise. Monday is skipped: whether a Sunday-night move counts against the old week's adds is not verified."""
    if NOW.hour < LOCK_UNTIL_H:
        t = TODAY
    elif NOW.hour >= 12:
        tips = team_tips()
        if not tips or NOW < min(tips.values()):
            return None
        t = TODAY + timedelta(days=1)
    else:
        return None
    return None if t.weekday() == 0 else t


def dff_watch(W, T, s):
    """tonight, while a move is planned for tomorrow and the plan has no DFF numbers for tomorrow yet: check DFF every DFF_WATCH_MIN minutes and ask for a plan
    rebuild as soon as tomorrow's slate is posted (the rebuilt plan's moves then come through lock_in_alert)"""
    tgt = lock_target()
    if tgt is None:
        return
    iso = tgt.isoformat()
    if iso in (((W.get("matchup") or {}).get("dfs") or {}).get("dates") or []):
        return
    if not any(m.get("on") == iso for m in (T.get("sequence") or [])):
        return
    w = s.setdefault("dff_watch", {})
    if w.get("req") == iso:
        return
    if w.get("at") and NOW - datetime.fromisoformat(w["at"]) < timedelta(minutes=DFF_WATCH_MIN) and not FORCE:
        return
    w["at"] = NOW.isoformat(timespec="seconds")
    import dfs_proj
    n = sum(1 for byd in dfs_proj.fetch().values() if iso in byd)
    print(f"DFF watch: {n} rows for {iso}")
    if n >= DFF_POSTED_ROWS:
        w["req"] = iso
        request_rebuild(s, f"DFF posted {iso} numbers ({n} players)")


def lock_in_alert(lg, T, s, mine, can_send):
    """one alert per planned move for the lock_target date whose add is a free agent (no waiver wait) priced by DFF for that day, not tagged questionable,
    with a gain of at least LOCK_MIN_GAIN. Sent through quiet hours (until LOCK_UNTIL_H): this is the moment to make the move."""
    tgt = lock_target()
    if not can_send or tgt is None:
        return
    import waivers as WV
    iso = tgt.isoformat()
    moves = [m for m in (T.get("sequence") or []) if m.get("on") == iso]
    if not moves:
        return
    pool = {int(p["id"]) for p in WV.available_pool(lg, 300) if p.get("status") != "WAIVERS"}
    mine_ids = {int(p.playerId) for p in mine.roster}
    ann = s.setdefault("plan_announced", {})
    tonight = tgt != TODAY
    for m in moves:
        a = m["add"]
        pid = int(a["id"])
        drop = m.get("drop") or {}
        dr = drop.get("name")
        if drop.get("id") is not None and int(drop["id"]) not in mine_ids and m.get("chain"):
            dr = m["chain"]
        base = f"{pid}:{m['on']}:{norm(dr or '')}"
        if base + ":lock" in ann or pid in mine_ids or pid not in pool or a.get("waiver"):
            continue
        if not a.get("dff_on") or (a.get("dff_tag") or "").upper() in ("Q", "GTD", "D", "O") or (a.get("status") or "ACTIVE") != "ACTIVE" or m["gain"] < LOCK_MIN_GAIN:
            print(f"lock-in: {a['name']} not sent (DFF {'yes' if a.get('dff_on') else 'not posted'}, tag {a.get('dff_tag')}, {a.get('status')}, gain {m['gain']:+.0f})")
            continue
        if tonight:
            title = f"Lock in tonight: add {a['name']}"
            body = (f"Drop {dr} now. It takes effect tomorrow; tonight's lineup is unchanged." if dr else "Add him now. It takes effect tomorrow.")
        else:
            title = f"Add {a['name']} now"
            body = f"Drop {dr}." if dr else "Open roster spot."
        pts = a.get("pts_on")
        body += (f" {a.get('pts_src') or 'DFF'}: {pts:.0f} pts {'tomorrow' if tonight else 'today'}." if pts else "") + f" {_kind_text(m)} +{m['gain']:.0f} pts."
        if push(title, body, priority=4, tags=["lock"], actions=[btn("Add in ESPN", espn_add(pid)), btn("Open plan", PLAN_URL)]):
            ann[base + ":lock"] = TODAY.isoformat()
            ann.setdefault(base, TODAY.isoformat())


def stash_alert(T, s, mine, can_send):
    """study #7: the plan suggests stashing an injured free agent on IR only when it costs nothing (open IR slot, an add that would go unused, clearly high value)"""
    st = T.get("stash_suggest")
    if not st or not can_send or (in_quiet() and not FORCE) or int(st["id"]) in {int(p.playerId) for p in mine.roster}:
        return
    sent = s.setdefault("stash_sent", {})
    key = f"{st['id']}:{TODAY.isoformat()}"
    if key in sent:
        return
    back = f" Expected back about {datetime.fromisoformat(st['back_date']).strftime('%b %d').replace(' 0', ' ')}." if st.get("back_date") else ""
    dr = (st.get("drop") or {}).get("name")
    pr = st.get("pair")
    how = (f" Add him, drop {dr}, move him to IR." if dr else " Add him, move him to IR.") + (f" Then {'add' if pr['kind'] == 'add' else 'activate'} {pr['name']} with no drop." if pr else "")
    if push(f"Stash {st['name']} on IR",
            f"Injured{(', ' + st['injury']) if st.get('injury') else ''}.{back}{how} +{st['gain']} rest of season.",
            priority=3, tags=["hospital"], actions=[btn("Add in ESPN", espn_add(st["id"]))]):
        sent[key] = TODAY.isoformat()


def plan_target_watch(lg, T, s, mine, can_send):
    """a player the weekly plan is counting on (an add in the next two days) has been taken by another team: say so right away with the plan's backups. The plan itself re-optimizes at its next
    refresh (5:37am, 3:07pm, 6:07pm ET), or when you run it by hand."""
    import waivers as WV
    if not can_send:
        return
    pool = {int(p["id"]) for p in WV.available_pool(lg, 300)}
    mine_ids = {int(p.playerId) for p in mine.roster}
    seen = s.setdefault("target_gone", {})
    for k in [k for k, d in seen.items() if (TODAY - date.fromisoformat(d)).days > 3]:
        seen.pop(k)
    for m in (T.get("sequence") or []):
        on = date.fromisoformat(m["on"])
        pid = int(m["add"]["id"])
        if not (0 <= (on - TODAY).days <= 2) or pid in pool or pid in mine_ids:
            continue
        key = f"{pid}:{m['on']}"
        if key in seen:
            continue
        request_rebuild(s, f"plan target taken: {m['add']['name']}")     # no message: the rebuilt plan's next move comes as a plan-move alert
        seen[key] = TODAY.isoformat()


def pickup_alert(lg, W, T, s, mine, can_send):
    """Phone alert when a player you should almost certainly pick up becomes available, and whether that means ADD NOW (free agent) or CLAIM BEFORE ~3AM ET (just dropped onto
    waivers, 24h+). "Almost certainly" = either a keeper asset that would crack your top 5 (the old dynasty alert), or a player ranked in the top 150 for the rest of this season
    who projects at least 3 points per game above your cheapest droppable player. Each player alerts once per availability (a second, shorter alert only if a player we flagged on
    waivers clears with nobody claiming him). State in alerts/state.json: avail_prev (who was available last run) and pickup_sent."""
    import waivers as WV
    from espn_api.basketball.constant import PRO_TEAM_MAP
    pool = WV.available_pool(lg, 300)
    wm = WV.waiver_map(lg)
    T["_adds_limit"] = (W.get("matchup") or {}).get("adds_limit")
    hub = load("hub_data.json")
    by_hub = {p["id"]: p for p in hub["players"]}
    e2n = {int(k): int(v) for k, v in json.load(open(Path(__file__).resolve().parent / "espn_id_map.json")).items()}
    rd = {str(p["id"]): p for p in (load("redraft_data.json") or {"players": []})["players"]}

    def a5(espn_id, name):
        nba = e2n.get(int(espn_id))
        hp = by_hub.get(f"c{nba}") or by_hub.get(f"p{nba}") if nba else None
        if hp is None:
            hp = next((q for q in hub["players"] if norm(q["player"]) == norm(name)), None)
        return (hp["asset_k"][5] if hp and hp.get("asset_k") and len(hp["asset_k"]) > 5 else 0.0) or 0.0
    my_assets = sorted([a5(p.playerId, p.name) for p in mine.roster], reverse=True)
    bar = my_assets[4] if len(my_assets) >= 5 else 25.0
    droppable = sorted((p["level"], p["name"]) for p in T["roster"] if not p.get("protected") and not p.get("ir"))
    worst = droppable[0] if droppable else None
    cur = {}
    for p in pool:
        pid = str(p["id"])
        v = a5(p["id"], p["name"])
        r = rd.get(pid)
        dyn = v >= max(bar, 10)
        good = bool(r and r.get("rank") and r["rank"] <= 150 and worst and r["ppg"] >= worst[0] + 3)
        if dyn or good:
            cur[pid] = {"name": p["name"], "status": p["status"], "asset": round(v, 1), "ppg": (r or {}).get("ppg"), "rank": (r or {}).get("rank"),
                        "team": canon(PRO_TEAM_MAP.get(p["pro_team_id"]) or ""), "dyn": dyn, "good": good}
    prev = s.get("avail_prev")
    sent = s.setdefault("pickup_sent", {})
    for k in [k for k, d in sent.items() if (TODAY - date.fromisoformat(d)).days > 7]:
        sent.pop(k)
    new_prev = {k: v["status"] for k, v in cur.items()}
    if prev is None:
        s["avail_prev"] = new_prev                               # first run: remember who is available, alert on nothing
        return
    can = can_send and (FORCE or not in_quiet())
    events = []
    my_drops = s.get("my_drops") or {}
    unseen = [v["name"] for pid, v in cur.items() if prev.get(pid) is None and pid not in my_drops and str(pid) not in (T.get("pickup_checks") or {})
              and str(pid) not in {str(m["add"]["id"]) for m in (T.get("sequence") or [])}]
    if unseen and can_send:
        request_rebuild(s, "new free agent(s) to evaluate: " + ", ".join(unseen[:4]))       # the plan decides; a worthwhile one comes back as a plan-move alert
    in_plan = {str(m["add"]["id"]) for m in (T.get("sequence") or [])}
    for pid, v in cur.items():
        was = prev.get(pid)
        if pid in my_drops and pid not in in_plan:
            continue                                             # the player you just dropped: the plan decides if and when he comes back (plan move alert)
        if not v["dyn"]:
            continue                                             # only keeper-level players (would be one of your top 5 keepers) get their own message
        if was is None:
            events.append((pid, v, "new"))
        elif was == "WAIVERS" and v["status"] == "FREEAGENT" and f"{pid}:WAIVERS" in sent:
            events.append((pid, v, "cleared"))
    if events and not can:
        for pid, v, _ in events:
            new_prev.pop(pid, None)                              # keep them 'new' so they alert when alerts are allowed again
    s["avail_prev"] = new_prev
    if not events or not can:
        return
    events.sort(key=lambda e: -((e[1]["ppg"] or 0) + e[1]["asset"]))
    pri, n = WV.my_priority(lg, T["id"])
    lines, recheck = [], []
    for pid, v, kind in events[:3]:
        val = f"Keeper value {v['asset']:.0f} (your #5: {bar:.0f})."
        extra = ""
        if v["status"] == "FREEAGENT":
            head = f"{v['team']}, free agent now."
            pg, ptag = plan_guidance(T, pid)
            _mark_announced(T, pid, s)
            if not pg:
                recheck.append(v["name"])
                pg = "Plan: re-checking with him now."
            lines.append((ptag, v["name"], f"{head} {val}\n{pg}", pid))
        else:
            w = wm.get(int(pid))
            when = WV.when(w) if w else "the next 3am ET run"
            prio = ""
            try:
                intel = load("waiver_intel.json")
                ranks = WV.all_priorities(lg)
                pw, ahead = WV.win_chance(intel, v["ppg"] or (35.0 if v["dyn"] else 28.0), T["id"], ranks)
                if pw is not None:
                    names = {t.team_id: t.team_abbrev for t in lg.teams}
                    top = ", ".join(f"{names.get(t, t)} {q:.0%}" for t, q in ahead[:2] if q >= 0.03)
                    prio = f" Claim odds ~{pw:.0%}."
            except Exception as ex:
                print("claim-odds estimate failed:", repr(ex)[:80])
            pg, ptag = plan_guidance(T, pid)
            _mark_announced(T, pid, s)
            if not pg:
                recheck.append(v["name"])
                pg = "Plan: re-checking with him now."
            lines.append((ptag, v["name"], f"{v['team']}, on waivers until {when}.{prio} {val}\n{pg}", pid))
        sent[f"{pid}:{v['status']}"] = TODAY.isoformat()
    if recheck and not (s.get("plan_rebuild") or {}).get("why", "").startswith("new free agent"):
        request_rebuild(s, "new free agent(s) to evaluate: " + ", ".join(recheck))
    first = lines[0]
    title = f"Keeper-level FA: {first[1]}" + (f" +{len(lines) - 1}" if len(lines) > 1 else "")
    push(title, "\n".join(x[2] for x in lines[:2]), priority=4, tags=["star"], actions=[btn("Open in ESPN", espn_add(first[3])), btn("Open plan", PLAN_URL)])
    _ledger("pickup", names=[e[1]["name"] for e in events[:3]], kinds=[e[2] for e in events[:3]])


def autopilot_first(s, key, mins_left):
    """autopilot (autopilot.py) is on: start it on this lineup problem (the workflow step after this script dispatches it) and hold the phone alert for 10 minutes, so
    Tommy hears about it only when the autopilot did not fix it. No holding in the last 15 minutes before a tip."""
    if (load("autopilot.json") or {}).get("on") is not True:
        return False
    since = s.setdefault("lu", {}).setdefault(f"{TODAY.isoformat()}:{key}:ap", NOW.isoformat())
    if not DRY:
        (ROOT / "ingest" / "lineup_request.txt").write_text(key, encoding="utf-8")
    return mins_left > 15 and NOW - datetime.fromisoformat(since) < timedelta(minutes=10)


def autopilot_failed():
    """set-lineup.yml calls this when the autopilot could not set today's lineup: one alert a day, none overnight (the morning run tries again)"""
    s = state()
    if in_quiet() or s.get("ap_failed") == TODAY.isoformat():
        return
    if push("Autopilot couldn't set lineup", "Check today's lineup in ESPN. Autopilot tries again at the next plan update.", priority=4, tags=["rotating_light"], actions=[btn("Open my team", ESPN_TEAM)]):
        s["ap_failed"] = TODAY.isoformat()
        save_state(s)


def first_tip_check(W, T, mine, off, s, can_send):
    """lineup check in the 90 minutes before the first tip of the day: an OUT player in the lineup, or a planned starter left on the bench"""
    tip = first_tip(W, T)
    if tip and can_send and tip - timedelta(minutes=90) <= NOW < tip:
        made = {int(m["add"]["id"]) for m in (T.get("sequence") or [])} & {int(p.playerId) for p in mine.roster}
        days_src = T.get("days_after") if (made and T.get("days_after")) else T["days"]      # you have made the plan's moves: check against the lineup that assumes them
        today_plan = next((d for d in days_src if d["date"] == TODAY.isoformat()), None)
        probs = []
        tips = team_tips()
        # (a ruled-out starter is not listed here: the late-scratch alert covers him, with the swap; 2026-11-02 alert audit: one problem, one alert)
        if today_plan and not today_plan.get("locked") and today_plan.get("nba_teams"):     # a plan built without today's games (a failed schedule fetch, 2026-10-27) says nothing about today's lineup
            benched ={p.playerId: p for p in mine.roster if p.lineupSlot in ("BE", "IR")}
            for x in today_plan["start"]:
                q = benched.get(x["id"])
                if q is not None and not ruled_out(q.injuryStatus, off.get(norm(q.name).replace(" ", ""))):
                    probs.append(f"Start {x['name']}: he's on your {'IR' if q.lineupSlot == 'IR' else 'bench'}.")
            # the other direction (2026-10-25): a player in your ESPN lineup whom the plan rests today to save a start under the games cap. Only players the plan knows
            # (someone you just added is not in the plan yet) and only if his game has not started.
            plan_ids = {int(x["id"]) for x in today_plan["start"]}
            known = {int(x["id"]) for x in T.get("roster", [])} | {int(m["add"]["id"]) for m in (T.get("sequence") or [])}
            for p in ([] if (load("autopilot.json") or {}).get("on") is True else mine.roster):      # autopilot: he may be its cover for a late scratch
                t_ = tips.get(canon(p.proTeam or ""))
                if (p.lineupSlot not in ("BE", "IR") and int(p.playerId) in known and int(p.playerId) not in plan_ids and t_ is not None and t_ > NOW
                        and not ruled_out(p.injuryStatus, off.get(norm(p.name).replace(" ", "")))):
                    probs.append(f"Bench {p.name} today: saving the start for a bigger day this week (games cap).")
        if probs:
            h = hashlib.md5("|".join(sorted(probs)).encode()).hexdigest()[:10]
            key = f"{TODAY.isoformat()}:{h}"
            if s.get("sent", {}).get("lineup") != key and not autopilot_first(s, "tip" + h, (tip - NOW).total_seconds() / 60):
                push(f"Fix lineup by {_fmt_t(tip)}", "\n".join(probs[:4]), priority=4, tags=["rotating_light"], actions=[btn("Open my team", ESPN_TEAM), btn("Open plan", PLAN_URL)])
                s.setdefault("sent", {})["lineup"] = key


# ============================================================ late-scratch watch (per game, names the swap)
TIPS_CACHE = {}


def team_tips():
    """canon NBA team -> tip-off datetime (ET) of today's game"""
    sched = load("nba_schedule.json") or {}
    out = {}
    for a, h, t in sched.get("games", {}).get(TODAY.isoformat(), []):
        try:
            hh, mm = int(t[:2]), int(t[3:5])
        except (TypeError, ValueError):
            continue
        dt = datetime(TODAY.year, TODAY.month, TODAY.day, hh, mm, tzinfo=ZoneInfo("UTC"))
        if hh < 10:
            dt += timedelta(days=1)                            # 00:00-09:59Z is the evening of the same ET date
        dt = dt.astimezone(ET)
        out[canon(a)] = dt
        out[canon(h)] = dt
    return out


def swap_options(out_p, roster, tips, now):
    """ways to cover a starter who is out, best first. roster: dicts with id, name, slot, elig (slots he may fill), team, out, p (chance he plays), level.
    A bench player must have a game that has not tipped off yet. Direct: he is eligible for the open slot. Chain: another unlocked starter slides into the
    open slot and the bench player takes that starter's slot. Returns [(expected pts, bench player, slot he takes, starter who slides or None)]."""
    S = out_p["slot"]
    starters = [q for q in roster if q["slot"] not in ("BE", "IR")]
    bench = [q for q in roster if q["slot"] == "BE" and not q["out"] and tips.get(q["team"]) is not None and tips[q["team"]] > now]
    opts = []
    for b in bench:
        val = b["level"] * b["p"]
        if S in b["elig"]:
            opts.append((val, b, S, None))
            continue
        for y in starters:
            if y is out_p or y["out"]:
                continue
            ty = tips.get(y["team"])
            if ty is not None and ty <= now:                      # already locked: cannot be moved
                continue
            if S in y["elig"] and y["slot"] in b["elig"]:
                opts.append((val - 0.01, b, y["slot"], y))
                break
    opts.sort(key=lambda o: -o[0])
    return opts


def fa_options(out_p, fa_pool, tips, now, n=2):
    """best free agents who can fill the slot and whose game has not started (from the weekly plan's free-agent pool)"""
    S = out_p["slot"]
    res = []
    for f in fa_pool or []:
        t = tips.get(canon(f.get("team") or ""))
        if f.get("waiver"):
            continue                                              # on waivers: can only be claimed (about 3am ET), so he cannot fill a slot tonight
        if t is None or t <= now or f.get("status") in ("OUT", "INJURY_RESERVE", "SUSPENSION"):
            continue
        sl = f.get("slots") or []
        if S in sl:
            res.append((f.get("tonight") or f.get("level", 0), f, t))
    res.sort(key=lambda r: -r[0])
    return res[:n]


def _fmt_t(dt):
    """7pm, 7:30pm"""
    return dt.strftime("%I:%M%p").lstrip("0").lower().replace(":00", "")


def scratch_message(out_p, tip, now, opts, fas, reason, tips):
    mins = int((tip - now).total_seconds() // 60)
    S = out_p["slot"]
    lines = [f"{out_p['name']} ({S}) is {reason}."]
    if opts:
        val, b, slot, y = opts[0]
        if y is None:
            lines.append(f"Start {b['name']} at {S} (~{val:.0f} pts).")
        else:
            lines.append(f"Move {y['name']} to {S}, start {b['name']} at {slot} (~{val:.0f} pts).")
        more = [b2["name"] for v2, b2, s2, y2 in opts[1:3]]
        if more:
            lines.append("Or: " + ", ".join(more) + ".")
    else:
        if fas:
            f = fas[0]
            lines.append(f"No bench fit. Free agent: {f[1]['name']} (~{(f[1].get('tonight') or f[1]['level']):.0f} pts), costs an add. Add him before {_fmt_t(roster_lock())}, when roster moves lock." if roster_lock() else f"No bench fit. Free agent: {f[1]['name']} (~{(f[1].get('tonight') or f[1]['level']):.0f} pts), costs an add.")
        else:
            lines.append("No bench fit" + (" (adds now only count from tomorrow)" if locked_now() else " and no free agent who fits") + ": leave it empty.")
    return "\n".join(lines)


def late_scratch_watch(W, T, mine, off, s, can_send, plan_by_id):
    """for every starter whose game has not tipped off and who is ruled out (official report Out/Doubtful or ESPN OUT/IR/suspended): send the swap now, and once
    more 35 minutes before his tip if the lineup still has him in. One alert per (player, day, stage); state in alerts/state.json under `lu`."""
    if not can_send:
        return
    tips = team_tips()
    roster = []
    for p in mine.roster:
        k = norm(p.name).replace(" ", "")
        o = off.get(k)
        status = o or p.injuryStatus or "ACTIVE"
        pretend = p.name.lower() in PRETEND_OUT
        out = pretend or ruled_out(p.injuryStatus, o)
        reason = "out (test)" if pretend else (f"{o.lower()} (injury report)" if o in ("Out", "Doubtful") else {"OUT": "out", "INJURY_RESERVE": "on IR", "SUSPENSION": "suspended"}.get(p.injuryStatus, "out"))
        roster.append({"id": p.playerId, "name": p.name, "slot": p.lineupSlot, "elig": list(getattr(p, "eligibleSlots", []) or []), "team": canon(p.proTeam or ""),
                       "out": out, "reason": reason if out else "", "p": 0.0 if out else P_STATUS.get(status, 0.94), "level": plan_by_id.get(p.playerId, {}).get("tonight") or plan_by_id.get(p.playerId, {}).get("level", 20.0)})
    lu = s.setdefault("lu", {})
    for k in [k for k in lu if not k.startswith(TODAY.isoformat())]:
        lu.pop(k)
    today_plan = next((d for d in (T.get("days") or []) if d["date"] == TODAY.isoformat()), None)
    if today_plan and today_plan.get("locked"):
        return                                                    # cap already reached: nothing started today counts, so no swap is needed
    for q in roster:
        if q["slot"] in ("BE", "IR") or not q["out"]:
            continue
        tip = tips.get(q["team"])
        if tip is None or tip <= NOW:
            continue                                              # no game today, or his game has started (locked)
        mins = (tip - NOW).total_seconds() / 60
        if in_quiet() and not FORCE and mins > 120:
            continue
        key = f"{TODAY.isoformat()}:{q['id']}"
        stage = lu.get(key, 0)
        want = 1 if stage < 1 else (2 if (stage < 2 and mins <= 35) else 0)
        if not want:
            continue
        opts = swap_options(q, roster, tips, NOW)
        if opts and autopilot_first(s, str(q["id"]), mins):
            continue
        fas = [] if (opts or locked_now()) else fa_options(q, W.get("fa_pool"), tips, NOW)      # after today's roster lock an add only counts tomorrow
        body = scratch_message(q, tip, NOW, opts, fas, q["reason"], tips)
        title = (f"Still starting {q['name']} (out)" if want == 2 else f"Swap out {q['name']} by {_fmt_t(tip)}")
        if push(title, body, priority=5 if mins <= 60 else 4, tags=["rotating_light"], actions=[btn("Open my team", ESPN_TEAM)]):
            lu[key] = 2 if mins <= 35 else want                  # first told inside 35 minutes: no second "still starting" right behind it
            _ledger("late_scratch", player=q["name"], stage=want, mins_to_tip=round(mins), swap=(opts[0][1]["name"] if opts else None))


def run_lineup():
    """fast path for the 5-minute timer: exits at once unless one of your teams tips off within 4 hours"""
    W = load("week_plan.json")
    if not W:
        print("no plan file")
        return
    T = my_team(W)
    tips = team_tips()
    mine_teams = {canon(p["team"]) for p in T["roster"] if not p["ir"] or p.get("status") not in ("OUT", "INJURY_RESERVE", "SUSPENSION")}
    soon = [t for tm, t in tips.items() if tm in mine_teams and NOW < t <= NOW + timedelta(hours=4)]
    from espn_api.basketball import League
    import config
    s = state()
    lg = League(league_id=config.LEAGUE_ID, year=W["season"], espn_s2=config.ESPN_S2, swid=config.SWID)
    mine = next(t for t in lg.teams if t.team_abbrev == W["my_abbrev"])
    if active() or FORCE:                     # every 5 minutes: a roster move (or a skipped scheduled build) starts a plan rebuild
        before_rb = json.dumps([s.get("plan_rebuild"), s.get("dff_watch")], sort_keys=True)
        try:
            plan_rebuild_check(W, T, mine, s)
        except Exception as ex:
            print("plan rebuild check failed:", repr(ex)[:120])
        try:
            league_refresh_check(s)
        except Exception as ex:
            print("league refresh check failed:", repr(ex)[:120])
        try:
            dff_watch(W, T, s)
        except Exception as ex:
            print("DFF watch failed:", repr(ex)[:120])
        if json.dumps([s.get("plan_rebuild"), s.get("dff_watch")], sort_keys=True) != before_rb:
            save_state(s)
    if active() or FORCE:                     # every 5 minutes: a playable player stuck on IR, and the plan's moves (2026-10-26: a 7:12pm plan's add for an 8pm game
        before_mv = json.dumps([s.get("irback_sent"), s.get("plan_announced"), s.get("plan_rebuild")], sort_keys=True)     # was only sent by the 8:01 check)
        try:
            ir_back_alert(T, s, mine, None, active() or FORCE)
        except Exception as ex:
            print("IR check failed:", repr(ex)[:120])
        try:
            plan_move_alert(lg, T, s, mine, active() or FORCE)
        except Exception as ex:
            print("plan move check failed:", repr(ex)[:120])
        try:
            lock_in_alert(lg, T, s, mine, active() or FORCE)
        except Exception as ex:
            print("lock-in check failed:", repr(ex)[:120])
        if json.dumps([s.get("irback_sent"), s.get("plan_announced"), s.get("plan_rebuild")], sort_keys=True) != before_mv:
            save_state(s)
    if not soon and not FORCE:
        print("no game of yours tips within 4 hours")
        return
    plan_by_id = {p["id"]: p for p in T["roster"]}
    off = official_today({norm(p.name).replace(" ", "") for p in mine.roster})
    before = json.dumps(s, sort_keys=True)
    can_send = active() or FORCE
    first_tip_check(W, T, mine, off, s, can_send)
    late_scratch_watch(W, T, mine, off, s, can_send, plan_by_id)
    if json.dumps(s, sort_keys=True) != before:
        save_state(s)


if __name__ == "__main__":
    mode = ARGS[0] if ARGS else "check"
    if mode == "test":
        push("Fantasy Hub test", "If you can read this on your phone, alerts are working.", priority=3, tags=["white_check_mark"])
    elif mode == "lineup":
        run_lineup()
    elif mode == "autopilot_failed":
        autopilot_failed()
    elif mode == "daily":
        run_heartbeat()                                     # the daily brief is retired (only actionable alerts); this slot keeps the PC-refresh check
    elif mode == "weekly":
        run_digest(mode)
    else:
        run_check()
