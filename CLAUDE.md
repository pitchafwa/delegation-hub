# Delegation Hub (fantasy basketball)

Tommy's personal dynasty/keeper hub for the Delegation League (12-team ESPN points league): DELCO projections (Delegation League Composite, a DARKO-style Kalman engine), daily plan, keeper values, breakouts, trades, forecast and odds.

**Read first:** `README.md`, `DECISIONS.md` (rules and why) and the CURRENT STATUS section at the top of `BACKLOG.md`, which is the source of truth. Before calling an item open or offering a study, check the code, git log, `ingest/research/*study*`/`st_*` scripts and `RESEARCH_*.md`; update CURRENT STATUS in the same session as any change.

**Never print or publish the phone-alert (ntfy) topic.** The GitHub key for the site buttons lives only in Tommy's browser. Secrets stay in `.env` / GitHub secrets, never in commits.

- Live: https://delegation-hub.tommy-valtin.workers.dev (Worker `delegation-hub`; the old GitHub Pages copy still deploys as a backup). Site deploys through `pages.yml` on push.
- Everything refreshes in the cloud (GitHub Actions + R2 bucket `delegation-hub-data`); laptop tasks are disabled. **Before any local study or rebuild, run `.venv/Scripts/python research/cloud_data.py pull` from `ingest/`, then `git pull`.** Every new nightly step must also run in the cloud (`refresh_all.py`).
- After a forecast or playoff-sim change, rerun `research/rebuild_odds_history.py` (`--dry` first) in the same session.
- Phone alerts only when Tommy must act; info events trigger a silent plan rebuild.
- Start/sit uses points-if-plays (don't discount by chance of playing). Healthy players may be parked on IR on purpose. Asset value looks 5 seasons ahead (site setting; never hard-code 10).
- DailyFantasyFuel: free table only, fetched politely; don't republish a raw log of their numbers.
- Design system rules are in `README.md` (no `alert`/`confirm`/`prompt`; use `hubConfirm`).
- Local preview: launch.json entry `rookie-board` (port 4178).
- Uncommitted on purpose: `ingest/research/fa_bias_study.py` is edited, waiting on Tommy's decision. Don't commit or revert it unasked.
- Repo: `pitchafwa/delegation-hub` is PUBLIC (see DECISIONS.md: raw, private and third-party data stay out of git); the bots commit too, so pull before pushing (see README).
