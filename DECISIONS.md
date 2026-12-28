# Fantasy Hub: decisions and the reasons behind them

Standing rules. BACKLOG.md has the build history and study results; add to this file when Tommy settles something. Recorded 2026-12-05 from chat and notes.

## How to work
- The hub is a tool for Tommy alone, to win the league (11-19). Not a league website. Staying public is fine.
- Tommy approves significant model changes. Research first, recommend, then build one approved item at a time. Check-ins and studies report only.
- Before calling something open, check the code, git log, the `*study*` / `st_*` scripts and RESEARCH_*.md, and update BACKLOG.md "CURRENT STATUS" in the same session. (11-05: five "open" items turned out to be done.)
- Progress updates in plain English, short, no file or function names. Tommy mostly reads on his phone.
- No explainer or method text on pages; the Glossary covers what numbers mean.
- Long model fits: don't promise tight finish times. Keep local jobs under about 3 GB with a free-memory guard (a heavy job once crashed the PC).
- After any change to the season forecast or playoff simulation, run rebuild_odds_history.py so the title-odds trend lines stay comparable (11-07).
- The projection engine is called DELCO (Delegation League Composite).

## Where it runs
- The cloud has been the live refresh since 12-01: the 30-day side-by-side trial matched, and the laptop was often late, early or missing. Laptop tasks are disabled, kept as a fallback.
- Every new nightly step goes in refresh_all.py and must only use inputs the cloud checkout or R2 has.
- A Cloudflare timer starts the workflows because GitHub's own scheduler ran hours late.
- The repo is public: raw and third-party data stay out of git.

## Data sources
- FantasyPros is not scraped (terms allow personal single copy only; repo is public). Its free API needs a key Tommy would request himself.
- optimal-bet.com is not scraped (terms ban it). DailyFantasyFuel Premium and The Odds API props were declined on price.
- DailyFantasyFuel: free table only, fetched politely; don't republish a raw log of their numbers.
- Kalshi is used for NBA trade odds (2026-12-23): Kalshi confirmed to Tommy by email that using its API for a personal tool like this is fine. Its developer agreement still bars sharing the data with third parties, so prices live only in private storage behind the site login: never in this public repo, workflow logs, `dashboard/` files or the backup site. Polymarket is not used (its terms ban automated collection). Read a source's terms before calling its feed.
- Free player props come from ESPN's public DraftKings feed. Since 2026-12-23 (Tommy) Vegas comes first for any day it covers and DailyFantasyFuel fills in where Vegas has no number (same 1,055 player-games: miss 10.08 vs 10.27); DailyFantasyFuel's out and injury tags still count. Vegas numbers are trimmed 3% (graded 12-01), raw values kept for monitoring.
- DARKO is half of the plan's number for any day without a DailyFantasyFuel or Vegas number (2026-12-22, after the blend study); rest-of-season numbers stay DELCO alone. DELCO and DARKO are still shown as separate named numbers.
- Free agents' flat markdown is 3 on DELCO alone but 1 once DARKO is mixed in (2026-12-22): Tommy approved both fixes, and tested together 3 on top of DARKO made free-agent numbers worse (darko_mix_study.py).

## Model and plan
- Choosing who to start uses a player's points if he plays, not discounted by his chance of playing: by tip-off we know and can swap. Chance of playing matters for the games cap and for cover (10-17).
- Healthy players are sometimes parked on IR on purpose (it holds an extra player). Never assume an automatic activate-and-drop; activate only if the adds it unlocks beat staying (11-01).
- A healthy player in an IR spot counts as available in the forecast and odds (12-02): any IR spot used to mean a long injury, which badly understated a rival.
- Over 15 players, the forecast cuts whoever the team would miss least given the schedule, the same way the trade analyzer does (12-02): rating-only cuts made the analyzer and the forecast disagree on the same trade. If two parts of the site disagree, look for different roster rules first.
- Accepted trades still in league review count from their execution day (12-02).
- Pickups are valued over about two weeks with a trend-aware level, because pickups rarely last longer (11-12).
- Asset value looks 5 seasons ahead (a site setting, 11-12): 10 was too long for scarce keepers in a league whose keeper rules change. Never hard-code 10. League draft picks can take any unrostered player, so pick values come from league draft history, not the horizon.
- Playoff study (11-16): don't apply Tommy's team's 2025-26 manager habits (he only started managing it this season). Treat past late-season tank resting as an upper bound under the new lottery.
- Waivers: standard, 24 hours, only on dropped players; everyone else unrostered is added instantly (10-10).
- Minimum net gain for a move stays at 6 until Tommy's own results say otherwise.
- Tommy decides tanking himself.
- A player who just lost his starting job is lowered in DELCO's own next-few-days number, not in the plan's half-DARKO number, which already has him right (12-23). Winning a job gets no extra: minutes and the teammate boost already cover it.
- Next year's league picks are marked down a little when the NBA class is widely called weak (12-23; 2027 is). A class is judged by how its top PICKS did, never by who turned out best: on draft day only the pick order is known (Tommy). No boost for hyped classes: they did no better than ordinary ones.
- The teammate-out boost shrinks with every game the absent player misses and is gone after about eight (12-23): by then his teammates' own numbers show it.

## Trades
- Owners here don't give up stars for quantity; acceptance is modelled on how this league values players.
- Traded draft picks aren't visible on ESPN: when Tommy reports one, add it to ingest/research/draft_trades.json (the trade context rebuilds weekly).
- Daily-plan Keep/Pass choices don't carry into trades; the trade sheet has its own never/must toggles.
- "Why they'd say yes" bullets are not AI-written; Tommy writes his own pitch.
- **Deal tweaks (2026-12-22, Tommy).** The analyzer says how far apart the sides are and suggests changes one or two pieces away from the deal on screen (`dlFind`). Instant numbers are estimates; Run full analysis checks the deal plus up to 24 changes and offers in one run (`trade_value.py --alts`, ~1s each) and from then on only checked deals that still help are shown. "Ask for more" may be a long shot on purpose: it shows the smallest ask that makes the deal worth it. Players below free-agent level are never offered as add-ons (the quick estimate over-credits them through the streaming spot).
- **Talks (2026-12-22, Tommy).** What owners say is tagged and changes the suggestions: "won't move" and "can't spare" a position rule a deal out (forward-for-forward is still fine). **"Not now" is a price, not a no (Tommy, 12-22):** the player costs 1.5x league price, and always 10% more than any offer already turned down for him; only flat words ("untouchable", "not trading him") count as "won't move". A declined offer rules out the same or a lower one, their own offer counts as acceptable. A player they asked about counts 15% more to them, a position they want 5% more, a player they weren't interested in 30% less: judgment calls, not fitted (so are the 1.5x and 10%). Tags fade (not now 21 days, won't move 60, offers 30, asked about 45) and turn into "Ask again" windows from day 14 or when the player's average drops 1.5+.
- **Offer sets (2026-12-23, Tommy).** Offers sent together must be close in value to him, takeable for that owner (never a long shot, never far above their price), and different: with one player asked for, mostly different pieces going out; with nothing picked, nobody in common on at least one side. An offer already logged is not suggested again. The quick estimate can be well off (one offer was +5.7 quick, +12.5 checked), so checked numbers replace it as soon as they exist.
- The AI only sorts a pasted conversation into tags, which Tommy confirms before saving; it gives no numbers or advice. The page finds the player names and the owner itself first. Model: gpt-oss-120b on Workers AI (free tier), because Ask's llama-3.3-70b mixed up who said what.
- The morning board, Target scores and Ideas are still built without talks; the page marks ideas an owner has ruled out. Since 2026-12-25 the page also lowers or raises a player's Target score for what his owner has said.
- **One owner's prices (2026-12-28, Tommy).** What an owner does says how HE sees a player, so it changes only his version of the price, used in trade likelihood and the Target score, never the league price. His own player: on the block 10% lower, or up to 10% lower the more he has offered him (the lower of the two, not both); up to 8% higher when two or more teams tried to get the player from him and failed. Tommy's player: up to 15% higher the harder he has chased him. His own words in Talks replace all of it. Sizes are judgment calls.
- **Other owners' offers (2026-12-28, Tommy).** No score means nothing was seen, not that nothing happened: ESPN hides declined and open offers, and few owners' offers show. More owners asking counts for more than one owner asking again; tries fade by half every 45 days (judgment calls). Private like the marks: no names or offers in the repo, page files or logs.
- Target score (2026-12-25) is about the player himself: the best one-for-him deal, times how likely it is. Trade math uses season DELCO with recent form fading over the coming weeks, never today's level through March.
- **ESPN trade marks (2026-12-28, Tommy).** On the block lowers that owner's price a little; untouchable is a higher price, never a no, because owners do offer players they marked. Anything the owner told Tommy about the player replaces the mark. No mark means nothing (most owners never use them), and a mark stops counting when the player changes teams (ESPN leaves it behind). Private like the trade odds: never in the repo, page files or logs. No phone alert.

## Alerts, controls, UI
- Phone alerts only when there is something to do; everything else quietly rebuilds the plan (10-23). One alert per problem, units "pts", deadlines are the day's first tip for adds, drops and IR.
- Tommy keeps control of lineups and moves: buttons, no daily auto-setter.
- Ask box: the AI only picks the question and settings; it never produces numbers or advice.
- GitHub key for the site buttons lives only in Tommy's browser. Never print or publish the phone-alert topic.
- Design rules are in README.md "Design system".

- **NBA Cup final does not count (2026-12-09).** ESPN shows no game for its players (Tatum, Fri 12/11) and the 2025-26 final (12/16/2025) scored 0 for all 12 teams; the season calendar (ESPN pro schedule) already had no game day there. Scoreboard reads skip events noted "NBA Cup Championship" (`team_abbr.is_cup_final`: plan, schedule pull, live tracker).

- **Lineup fit (2026-12-18, Tommy).** Position strength is measured by slot matching, not by counting positions: a night's 10 slots (PG SG SF PF C G F + 3 UTIL) are filled by the same matching the plan uses, so a lost start = players in action the slots cannot hold. Season tally uses the real lineups of completed days (players who played, not on IR); points lost = best 10 by points minus the best lineup the slots allow, on nights a start was lost. Squeeze = simulated starts lost per 10 nights with 9+ in action (each active player plays 55% of nights) so schedule luck does not move it; "short on" = the group (guard/forward/center) left open most, shown only at 0.5+; "heavy at" = the position furthest above the league average (1.3x+). "Who would add the most" = the best free agent per group by lineup points over the plan's remaining days, ignoring the games cap and the drop (the plan's adds still decide moves). Shapes count active (non-IR) players.

- **Points-number names (2026-12-18, Tommy approved step 2).** The player card's wording became the site's: one-game numbers carry source + game ("DELCO tonight"), "Season DELCO", "Proj PPG" (DELCO+ESPN blend), "avg" for real averages. One win chance (live tracker wins when it covers the week) and one title-odds base (latest playoff_odds.json; trade sims keep only their change). ESPN positions come from single-position lineup slots, not the compound "PF/C"-style slots.
- **Design review follow-up (2026-12-18, Tommy).** Review saved in `.impeccable/critique/` (24/40, consistency weakest). Start with a shared look (one tag, filter bar, section header and button style across pages), then align numbers. DELCO, DARKO and Vegas stay separate named numbers on purpose (Vegas trusted most, posted least often): align by labelling each with its source and time frame, not by merging. Real mismatches (win chance 75 vs 78, title odds 42 vs 47.6, Tatum position) get fixed. Today was refreshed the same day: before changing it, review the Today usage-review thread for what Tommy uses; My team is off-limits; the matchup card can be rearranged or added to. Other tabs are open to bigger changes.

- **Career path reacts to this season by age (2026-12-27, Tommy re Cooper Flagg).** This season and next move toward corrected DELCO plus an age term (up under 25, down past 29); the season after at half strength; year 4 on keeps the old rule because the change made it worse there. Productive stars 35+ keep the old rule for later seasons. Judge any change to it with forward-only tests (`next_season_path_validate*.py`).
- **In-season trades (2026-12-23, Tommy).** Trade odds alone never change a value: before a trade the direction is not predictable. After one, the rest-of-season number moves with the new team's record and fades as he plays there (`trade_adjust.py`); keeper values do not, because team changes did not help predict the next season.

- **How sure is a move (2026-12-23, Tommy).** Words, never a percentage: Clear win, Likely win, Coin flip. Measured as points this week minus the later cost, against leaving the roster alone, with every start counted on the day the cap is crossed. The label does not change which moves are suggested or their order. Moves made mostly for later weeks carry no label.
- **Games missed (2026-12-23, Tommy).** One count everywhere: team games since he last played, from ESPN's game logs and the schedule. An IR spot says nothing about how long he has been out.
- **Starts near the cap (2026-12-23, Tommy).** Expected starts are never rounded and treated as certain: gains, start/sit and the week's total all use the spread of how many will play, with bench players covering absences.

- **Watch list (2026-12-24, Tommy).** A tag (up or down, why, note, who said it) is his opinion: it never changes a projection, the plan, a trade value or win odds, and sends no phone alert. Signs use recent minutes, starting job and shots per minute, not hot shooting (it fades), and are measured against the DELCO the site shows, riser correction included: a strong sign up beat it by 2+ points 51% of the time against 33% for everyone (2022-26), down 52% against 39%; this season 41% vs 28% and 68% vs 45%. A small edge, so no odds on the page. Each call is graded on the player's first 10 games against DELCO on the day of the tag (2+ points his way = right); stopping early does not erase it, except the same day.

- **Underpriced and Overpriced (2026-12-24, Tommy).** A trade target is someone worth more than owners think, not someone cold. His price is a range from six views (the old league-price formula, ESPN projection, season average, last 10, ESPN draft position, our draft cost), in points a game; the label needs five of six to agree. No single price is trusted: only 24 past offers here have a known answer. Overpriced is the mirror image; being above DELCO (the old Sell high) is not enough. **League price is the middle of that range** in points a game above replacement (25), plus the youth premium, so the price shown, the labels, what an owner would accept and draft picks all use one scale. Never feed the new league price back in as a view. **Keeper bargain / trap** compare keeper value with what that price usually buys; they say nothing about this season, and never overrule owners' keeper picks (the forecast did worse than they did). **Free agents for next month** are picked by season DELCO and age under 25 only: recent form and watch-list signs did worse. "Worth more as a keeper" is noted but cannot be graded within a season.
