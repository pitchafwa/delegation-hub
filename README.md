# Delegation League Fantasy Hub

Dynasty/keeper valuation for a 12-team ESPN points league (keepers cost nothing, only a roster slot):
Kalman-filter player trajectories, rookie/prospect projections, keeper VOR, a keeper-count-aware
asset value, and a breakout / bust / ADP-edge model with walk-forward backtests and a frozen
preseason prediction ledger.

**Live board:** https://delegation-hub.tommy-valtin.workers.dev (Cloudflare Worker delegation-hub; the old https://pitchafwa.github.io/delegation-hub/ still deploys as a backup)

## Layout
- `dashboard/` - the static site (`index.html` plus the JSON it reads).
- `src/worker.js` + `wrangler.jsonc` - the Cloudflare Worker (static files, `/api/ask`, `/api/talks`, `/api/watch`, `/api/trade-odds`). `wrangler.dev.jsonc` runs it locally (launch.json `hub-worker`, port 8791) with a local copy of the notes storage.
- Trade talks (what owners told Tommy) live only in R2 `private/talks.json`, behind the site login: never copy them into the repo, logs or a public page.
- The watch list (players Tommy tagged, notes, graded calls) lives only in R2 `private/watch.json`: same rule. `dashboard/watch_signs.json` is public and covers every player, so it never shows who is tagged; the two meet only in the browser (`WL`/`wl*` code in `index.html`).
- NBA trade odds (Kalshi) follow the same rule: `pull_trade_odds.py` -> R2 `private/trade_odds.json` -> `/api/trade-odds`. The GitHub Pages backup shows none.
- ESPN trade marks too: `pull_trade_marks.py` -> R2 `private/trade_marks.json` -> `/api/trade-marks`; other owners' offers: `pull_trade_offers.py` -> `private/trade_offers.json` -> `/api/trade-offers`, which adds the open ones and how they ended, seen by the Worker's own 2-minute timer (`src/offer_watch.js`; test: `node ingest/research/test_offer_watch.mjs [live]`); their lost and canceled waiver claims: `pull_claims.py` -> `private/claims.json` -> `/api/claims`; watch list counts: `pull_watch_counts.py` -> `private/watch_counts.json` -> `/api/watch-counts`.
- `cloudflare/timer/` - the timer Worker that starts the GitHub workflows (schedule in `index.js`).
- `ingest/research/` - all model and pipeline code. `ledger/` - what the plan projected and suggested.
- `.github/workflows/` - refreshes, alerts, site buttons, deploy.
- `BACKLOG.md` (status and to-do, top section is the source of truth), `DECISIONS.md` (rules and why), `RESEARCH_*.md`, `PLAN_trade_deadline.md`.

## Not in this repo (by design)
Raw and third-party data (`ingest/research/data/*`, apart from a few model files listed in `.gitignore`) and secrets (`.env` with `LEAGUE_ID`, `ESPN_S2`, `SWID`; see `ingest/config.py`).
`pages.yml` copies `ESPN_S2` and `SWID` into the `delegation-hub` Worker at each deploy, so after changing them run that workflow.
GitHub Actions secrets: `ESPN_S2`, `SWID`, `NTFY_TOPIC`, `CLOUDFLARE_API_TOKEN`, `R2_ACCESS_KEY_ID`, `R2_SECRET_ACCESS_KEY` (`ODDS_API_KEY` is referenced but unused). Alerts setup: `alerts/SETUP.md`.

## What refreshes itself (all in the cloud; times New York)
- `refresh-league.yml` 5:35am: rosters, NBA schedule, plan, forecast, odds.
- `refresh-model.yml` 5:50am: the daily model refresh (`refresh_all.py` with `HUB_CLOUD=1`); model data is kept in the R2 bucket `delegation-hub-data`.
- `refresh-gameday.yml`: plan rebuilds through the afternoon, evening and just after midnight.
- Lineup fit (`build_lineup_fit.py`, after the scoreboard in both plan workflows) writes `dashboard/lineup_fit.json` for the Today "Lineup fit" card and League > Roster fit. Positions for past lineups are saved in `ingest/scoreboard_days.json` (`pos`) by `build_scoreboard.py`.
- `alerts.yml`: phone alerts, the live scores and projections for all six matchups (`live_matchup.py`) and the iPhone widget feed (`build_widget_feed.py` -> R2 `widget/feed.json`, served publicly by the `delegation-widget` Worker in `widget-feed/`, that one file only), as often as every 5 minutes.
- iPhone widget: source in `widget/` (Claude artifact "Delegation Hub"; change it with the iphone-widget-builder skill and its checker).
- Lineup autopilot (off unless switched on from Today > Set lineup in ESPN): `autopilot.yml` saves `dashboard/autopilot.json`; `set-lineup.yml` mode `autopilot` runs `autopilot.py` after each plan build and when `alerts.py` sees a starter ruled out. Tests: `research/test_autopilot.py`.
- `cloud-test-dff.yml` ("DFF monitor", name kept from the trial): every 10 minutes.
- `pages.yml` deploys every `dashboard/` push to Cloudflare and the old GitHub Pages backup.

## Local work
Before ANY local study or rebuild that reads `ingest/research/data` (from `ingest/`), then `git pull`:
```
.venv/Scripts/python research/cloud_data.py pull
```
It needs `npx wrangler login` once. Don't run `pull_recent_gamelogs.py` (it mixes NBA-site files into the cloud's ESPN-built ones).

- Preview the site: launch.json entry `rookie-board` (port 4178).
- Code changes take effect in the cloud once pushed to `main`. The `cloud/data.tar.zst` data is written by the cloud only.
- Push when the bots are committing: `git stash -q && git pull -q --rebase && git push -q; git stash pop -q`. On an `odds_history.json` conflict after a rebuild, keep the rebuilt file.
- Forecast what-ifs (`build_schedule_plan.py`): `SP_HUB` (run on a copy of the dashboard folder), `SPOT_CAP`, `SPOT_DAY`, `SPOT_SCHED`, `HEALTHY_IR`.
- After a forecast or playoff-sim change (from `ingest/`; `--dry` first, about 13 minutes or more):
```
.venv/Scripts/python research/rebuild_odds_history.py
```
- Deploy the timer after editing it: `npx wrangler deploy` in `cloudflare/timer/`. The site itself deploys through `pages.yml`.
- Claude check-ins (blend study, calibration, free-agent check, tanking review) run on Tommy's PC; schedules are listed in the workspace's `_restore/backup/scheduled-tasks/`.

## Live draft

Works in Edge or Chrome. A restarted draft needs only a reload of the ESPN room. `/api/injuries` (Worker) gives the Draft tab ESPN's injury list, kept 5 minutes.

Install and use: `draft-addon/README.md`. Test after any change to it, to the live-picks code in the page or to `/api/draft-live`: `node draft-addon-test/rehearse.mjs <temp folder>` from the repo root.

## Rebuild the board data by hand
Normally the daily refresh does this. After a data pull (from `ingest/`):
```
uv run python research/build_hub_data.py
```
then commit and push `dashboard/`.

## Preseason ledger
`ingest/research/freeze_breakout_ledger.py` locks the breakout predictions at the 2026-10-20 season opener into
`ingest/research/data/breakout_ledger/`. Git history is the proof they weren't edited afterwards.


## Design system (2026-11-19, following the Backlog design review)

All look-and-feel lives in the `<style>` block of `dashboard/index.html`; the last block ("Design system") holds the tokens and wins over older rules. Keep new UI inside these rules:

- **Type:** five sizes only: .75rem (labels, captions), .875rem (secondary), 1rem (body), 1.125rem (emphasis), 1.375rem (section titles, key numbers), plus large display numbers (scores, win chance). Secondary text uses `--ink-soft` / `--ink-faint` rather than smaller sizes.
- **Spacing:** a 4px scale (`--sp1`..`--sp6` = 4, 8, 12, 16, 24, 32px). Group with space and background shades, not borders.
- **Buttons, three levels:** `.btn.primary` / `.tcGo` (one main action per view), `.btn` / `.dbtn` tonal (secondary), `.btn.ghost` (low-stakes). Destructive confirms use `.btn.primary.danger`.
- **Chips are filters and toggles only** (`.seg` outside the nav, `.tcF`, `.chBtn`): separate pills, tonal accent when on. A selected filter never looks like a main button.
- **Page switchers are underline tabs:** the group's sub-tabs (`#navSub`) and the Trades tabs (`.tcTabs`), one row that scrolls sideways. The bottom bar (phones) / top bar keeps the 5 destinations.
- **More is a list page** (`renderMore`): rarely used pages live there; each sub-page shows a "More" back link instead of tabs.
- **Icons:** the outline SVG set in `ICONS`; use `ic('name')`. Old text glyphs (↓ ↑ ◀ ▶ ⓘ ×) in buttons are swapped for icons automatically (`hydrateIcons`), but new code should call `ic()`. No emoji as icons.
- **Header:** the data time plus a small refresh icon button (Refresh everything).
- **Confirms:** `await hubConfirm(title, body, okLabel, danger)`. Never `alert`, `confirm` or `prompt`.
- **Touch:** controls are at least 44px tall on phones (chips 40-44px).
- **Shared look (2026-12-18):** the "Shared look" block at the end of the `<style>` wins over older rules. **Tags:** `.tag` plus a tone (`t-good`, `t-warn`, `t-info`, `t-acc`, `t-intl`, `t-caution`, none = neutral): a small tinted rounded rectangle, never outlined and never an inline colour (older names like `.liveStatus`, `.tcTag`, `.raTag`, `.lfPill`, `.owPost` are mapped onto it). **Filter bar:** `.controls` (Players, Dynasty) and `.tcCtl` (Trades) share one look: search first on phones, every box 44px with one radius, chip rows scroll sideways. **Headers, three levels:** page/section title (`.todayH`, `.pgT`), sub-section title (`.secT`, `.tcH3`), group label (`.lfLbl`, `.tcFH`, `.owH`). **Buttons:** a button repeated on every card is `.btn.tonal`, never the main accent button. `--ink-faint` meets 4.5:1 on every surface. My team (`.mt*`) keeps its own styles on purpose.
- **Filter bar (2026-12-18):** list pages build it with `fbHtml()` + `fbWire()` (search, optional chip row, Filters button + sort, removable active chips, filter panel with one primary "Show N players"). Trades Targets is the same model. Each Trades tab has its own address (`#trades/<tab>`).
- **Points numbers (2026-12-18):** a one-game projection names its source and game ("DELCO tonight", "DARKO Sat", "Vegas tonight"); "Season DELCO" = DELCO's rest-of-season points a game; "Proj PPG" = DELCO averaged with ESPN for the rest of the season; "Season avg" / "Last 10 avg" = real averages. DELCO, DARKO and Vegas stay separate on purpose. This week's win chance goes through `wpOf()` (the live tracker when it covers DRNK's matchup); trade odds go through `rbOdds()` (latest title odds as the base). Injury tags use `stTxt()`.
- **Copy:** no explainer or method text on pages (`.legend` is hidden unless it is `.legend.keep`, used for live status or advice); the Glossary covers what numbers mean.
