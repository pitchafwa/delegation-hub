# Laptop-free trial: decision write-up (Nov 2 to Dec 1, 2026)

**Recommendation: switch to the cloud.** First fix two small things: how new players get matched, and moving the morning run earlier. Keep the laptop job switched off but still installed for two weeks as a backup.

## How the month went (30 days)

**Did it run?**
- Cloud: finished **30 of 30 days**, nothing broke. It took 2 to 15 minutes (usually about 9).
- Laptop: finished every day except **Nov 3**, when it didn't run at all. On **12 days** it ran late, between 9:30am and 12:45pm (Nov 5 to 13, 15, 19, 25). On **5 nights** it ran just after midnight, before the last games had finished. On Nov 26 that meant it saw only part of Wembanyama's game (64.5 points instead of 87).
- Only about 12 of the 30 days had the laptop run on time.

**Box scores (ESPN vs the NBA site)**
- Fantasy points matched exactly for **99.0% to 99.98%** of player-games every day. Over the month the cloud got closer as the fixes landed: from mid-November it was 99.4–99.98%.
- The biggest gap in any single game was 3 points. The cause was the NBA and ESPN crediting a rebound or steal differently.

**Model numbers (within half a point)**
- Keeper values: 100% on 28 days, 98% on Nov 26 and 91% on Nov 3 (both laptop problems, see below).
- DELCO season: 99.7–100% every day except those same two days (98% and 83%).
- Next-few-days: early November 96–98%, then 99–100% once the Nov 9 name-spelling fix landed. The low days were Nov 3 (44%) and Nov 26 (93%).
- Every bad day traces back to the laptop: on Nov 3 it was comparing against a day-old laptop run, and on Nov 26 the laptop ran before the late game ended.

**Weekly plan**
- Starters for every day of the week matched exactly on **26 of 30 days**. Each of the other 4 had one player different on one day.
- Pickups matched on **23 of 30 days**. The other 7 (Nov 3, 11, 19, 26, 27, Dec 1) were close calls: expected points were within 0.5% of each other. Nov 26/27 was McConnell vs Toppin. On Dec 1 the plans dropped different players (Murray vs Melton), with expected totals of 1466 vs 1464.
- IR moves matched on 29 of 30 days. Nov 11 was a recheck day, and the laptop ran 4 hours later, after news broke.
- Tonight's pickup picks matched on 26 of 30 days.
- Biggest win-chance gaps: **Nov 23: 54% laptop vs 59% cloud**, **Nov 24: 57% vs 61%**. Both had the same starters and moves, so the gap comes from the two runs seeing slightly different numbers 2 hours apart. Every other day was within 2 points.

**DFF monitor**
- The cloud logged **7,662** DFF entries vs the laptop's **5,723**. It caught 94% of what the laptop caught, plus about 1,900 the laptop missed (Nov 15–16 the laptop monitor didn't run at all).
- Injury entries: cloud 1,851 vs laptop 1,717, matching 96% of the laptop's.
- Lag: the median difference was under 1 minute. Only 67 entries all month arrived 15+ minutes later on the cloud, 60 of them on one day (Nov 12).

**Things that broke or needed fixing (all fixed during the trial)**
- Nov 9: ESPN spells names without accents (Vucevic), which split players from their own history. Fixed.
- Nov 9 and 16: late official stat corrections were missed. The cloud now re-pulls each game for 14 days. Fixed.
- Nov 30: ESPN's injury-scratch wording was making stars look benched. Fixed.

## What's still not identical (fine to live with)
- **"Out of the rotation" counts**: the cloud lists about 98 players and the laptop about 56. The extra players are almost all deep-bench and two-way guys, and starters still matched. The NBA site itself labels some star injury scratches "coach's decision", so neither source is perfect.
- **New players**: their NBA ids are still learned on the laptop. With the laptop off, a brand-new call-up would get a stand-in id until he's added by hand. This is low impact, but it should be handled before switching.

## Why switch
- The cloud ran every single day. The laptop was late, early, or missing on more than half the days.
- When both ran properly, the numbers agree to within rounding. The plan only differed on coin-flip pickups.
- The cloud's DFF log is more complete than the laptop's.

## What switching involves (not done yet: waiting for your go)
1. Point the live refresh at the cloud workflow: the cloud run writes to the real site data instead of the test branch, and the Cloudflare timer moves earlier (around 6:45am instead of 8:15).
2. Make the DFF cloud monitor the official log, and stop the laptop's.
3. Handle new players without the laptop: look them up from the injury report or rosters, and flag any that can't be matched.
4. Turn off the laptop's daily refresh and DFF tasks. Keep them installed but switched off for ~2 weeks as a fallback.
5. Update `_restore/RESTORE.md` (and `restore.ps1` and the backed-up schedule list) so a new laptop no longer needs these tasks.
6. Optional, needs your approval since it touches the live site: the small name-spelling fix in `build_redraft.py` noted on Nov 9.
7. Later: move the Claude check-ins to cloud routines (step 4 of the original plan).

Source: daily scorecard `cloud_test/history.json` on the `cloud-test` branch, 30 entries, Nov 2 to Dec 1.
