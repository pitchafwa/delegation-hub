# Outside basketball analytics: what could help the hub (2026-12-23)

Tommy's request: survey the wider basketball analytics world for things that would improve team management. Report only; nothing built or changed.
Method: about 30 web searches plus primary pages where they opened, checked against what the hub already does, then quick tests on our own data.
Limits: many sources were only seen as search summaries. Dunks & Threes (EPM), The Analyst (DRIP), JQAS and the DraftKings Kalman article blocked access. Not a complete literature review.

## Ideas, in recommended order (each needs Tommy's go-ahead)
| # | Idea | Evidence | Catch |
|---|---|---|---|
| 1 | BUILT 2026-12-23: NBA trade odds on player cards and trade sheets (not on the keeper page) | Kalshi's public feed has 45 players priced (series KXNBATRADE, "before Feb 12, 2027") plus next-team markets. Our own study: team-changers' next-season rate is ~27% less predictable | Thin markets, median bid-ask gap 8 points: show a range. Kalshi OK'd it (below) |
| 2 | Log prediction-market props as another tonight number | 12-23: 153 players had points, rebounds and assists all priced, median gap 1-2 points; full ladders also give a range | Accuracy unknown: log and grade against DFF and Vegas before use. Kalshi OK'd personal-tool use (below) |
| 3 | DONE 2026-12-23 (field fixed; only the lost-job part passed, see BACKLOG): Fix the blank starter field, then add the starter signal to next-few-days DELCO | October test 2: a new starting job = +2.0 pts next game, +1.4 games 2-3, +1.1 games 4-9; overall miss only -0.013. It was shelved because no live starter feed existed; there is one now | Small on average; helps players whose role just changed |
| 4 | Late-season shutdown risk by who gains from losing | New 3-2-1 lottery penalises the bottom three. Market win totals + who owns each 2027 first. Fills the pick-ownership gap in RESEARCH_tanking.md | Fold into the Feb 15 tanking review. Pick file has no license: private use only |
| 5 | BUILT 2026-12-23 at half size (`pick_class_study.py`, see BACKLOG): Price next year's league picks for a weak class | ESPN (12-10): executives liken 2027 to 2013 and 2024, and expect it to be thinned by college money | Labels were collected afterwards; this league's own five drafts neither confirm nor contradict it |
| 6 | BUILT 2026-12-23 (words-only label, see BACKLOG): "How sure is this move": rerun the plan with projections nudged | Optimizer's curse (Smith and Winkler 2006): the best-looking of many estimates is overstated on average. Our 6-12 point moves have no verdict yet | More compute; try on saved plans first |
| 7 | BUILT 2026-12-23 (trade analyzer, see BACKLOG): Offer sets: 2-3 deals about equal to us, sent together | Leonardelli et al. 2019, six experiments: better outcomes and a more cooperative tone than one offer | General negotiation research, not fantasy trades |

## Prediction markets: what is allowed (2026-12-23)
- Kalshi: allowed. Tommy emailed them and they confirmed that using the API for a personal tool like this hub is fine. Their developer agreement (v1.1, 2023 PDF) still bars sharing the data with third parties, so prices stay out of this public repo, the workflow logs and the backup site.
- Polymarket: not used. Its terms ban robots and data-gathering tools, and the US is a restricted jurisdiction.

## Bug found (fixed 2026-12-23)
`pull_espn_box.py` line 176 reads `a.get("position")`; ESPN keeps the position under the athlete (`ath`). So `position` (the starter flag) is blank in box_v3_2026-27.csv for all 435 games. The raw cache is fine: 5 starters in 870 of 870 team-games, so the season can be refilled.

## Tests on our own data
- **Changed starting job, 2026-27** (12+ minute players, vs their last-10 average, same night): usual bench player starts +7.5 pts, +7.0 min (n=293); usual starter comes off the bench -3.5 pts, -3.7 min (n=119); no change -0.3 (n=5,878). Happens in 43% of team-games. Overlaps with teammate absences, so not all new information.
- **Finishing close games as a sign of future minutes: NO.** 290 close games of 2025-26, next 5 games: minutes miss 4.376 with and without it; points 7.295 vs 7.296.
- **Potential assists (tracking data) for next season's assists: NO.** Miss 0.745 per 30 min with and without it (fit through 2021, judged 1,009 player-seasons after). Within-season use and rebound chances not tested.
- **Draft classes 2008-2022**, lottery picks' best of first three seasons (20+ games): class average 31.8 pts/g. 2013 averaged 28.3, similar to 2010, 2012 and 2020, but its best player reached only 40.6, the lowest top player of the 15 classes (next lowest 46.5).

## Looked at and not worth building
- Impact ratings (EPM, LEBRON, RAPM, Net Points): they measure winning, not box-score points. DARKO, the most fantasy-relevant one, is already half of the next-few-days number.
- Workload injury models: a 2026 paper shows game logs make heavy minutes look protective, because only healthy players log them. An NBA study found no link between rest and fewer injuries for stars.
- Aging curves, shooting luck, injury type, rest, blowouts, opponent and pace: already tested or built here.
- Fantasy basketball papers (G-score, H-scoring): category leagues.
- Fantasy soccer (OpenFPL): public data matched a paid service except on who won't play, where expected-minutes information wins. Supports putting effort into minutes and roles.

## Idea 5: how strong is the 2027 class, and do such predictions come true? (2026-12-23)
- Current views agree it is thin at the top with no clear No. 1: ESPN (12-10, executives and scouts: like 2013 and 2024), Sports Now (12-10, same comparison), earlier ESPN reporting (2025: maybe no All-Star). Milder: Ball Exclusives (12-10, deeper than it looked in August); The Draft Model gives Caleb Holt a 65% chance of an All-NBA season. No source rates it against an average class.
- Track record: Neil Paine (2009-23 classes) found a 0.40 correlation between pre-draft grades and three-year value, "vague"; 2015 was graded 6th and came last, 2011 was graded near the bottom and came 8th. Ours: `pick_class_study.py`. The weak labels were collected afterwards, so they may lean toward classes that did turn out weak.

## Sources
- 2027 class: https://www.sports-now.com/nba/nba-draft-2027-scouting-uncertainty-nil-impact-article-156649361 ; https://ballexclusives.com/the-2027-nba-draft-class-so-far-our-tiers-the-risers-and-the-questions-scouts-still-have/ ; https://thedraftmodel.com/board/2027 ; https://clutchpoints.com/nba/nba-stories/nba-rumors-why-2027-draft-looks-like-a-dud-after-star-studded-2026-class ; track record: https://neilpaine.substack.com/p/do-we-know-a-weak-nba-draft-when
- Injury and workload: https://arxiv.org/html/2603.26935v1 ; rest: https://fansided.com/nba/the-nba-says-load-management-doesnt-work-and-theyre-right
- OpenFPL: https://arxiv.org/html/2508.09992v1 ; fantasy basketball: https://arxiv.org/abs/2307.02188
- Optimizer's curse: https://scholars.duke.edu/publication/798952 ; offer sets: https://econpapers.repec.org/RePEc:eee:jobhdp:v:152:y:2019:i:c:p:64-83
- Lottery: https://www.espn.com/nba/story/_/id/48903380/sources-nba-bog-votes-expand-lottery-disincentivizes-tanking ; 2027 class: https://abc11.com/post/2027-nba-draft-answering-big-questions-month-college-basketball-season/20141382/
- Kalshi agreement: https://kalshi-public-docs.s3.amazonaws.com/Kalshi-Developer-Agreement.pdf ; Polymarket terms: https://polymarket.com/tos ; picks and tracking: https://github.com/gabriel1200/site_Data
