"""Trades both teams have agreed to that ESPN has not executed yet (2026-12-28). Used by build_week_plan.py PENDING TRADES.

An open offer and an accepted trade look the same on the proposal itself: status PENDING, teamActions listing only the team that made it. The difference is a
separate TRADE_ACCEPT record (status None, relatedTransactionId = the offer), filed under the scoring period it was accepted in, so the last days are read too.
The trade executes at the acceptance + tradeSettings.revisionHours (seen 2025-10-14 and 2026-12-04), not at the offer's expirationDate.
A TRADE_VETO is one owner's vote, not the end of the trade; a CANCELED proposal is.
"""
import json
from datetime import datetime, timedelta, timezone

TYPES = ["TRADE_PROPOSAL", "TRADE_ACCEPT", "TRADE_DECLINE"]


def accepted(transactions, hours):
    """[(proposal, execution time in UTC)] for accepted trades not yet executed, declined or canceled."""
    offers, yes, over = {}, {}, set()
    for t in transactions:
        k, done = t.get("relatedTransactionId"), t.get("status") in ("EXECUTED", "CANCELED")
        if t["type"] == "TRADE_PROPOSAL" and not k and t.get("status") == "PENDING":
            offers[t["id"]] = t
        elif t["type"] == "TRADE_ACCEPT" and not done:
            yes[k] = t["proposedDate"]
        elif done and t["type"] in TYPES:
            over.add(k)
    return [(offers[k], datetime.fromtimestamp(ms / 1000, timezone.utc) + timedelta(hours=hours)) for k, ms in sorted(yes.items(), key=lambda x: x[1]) if k in offers and k not in over]


def fetch(lg):
    hours = lg.espn_request.league_get(params={"view": "mSettings"})["settings"]["tradeSettings"]["revisionHours"]
    flt = {"x-fantasy-filter": json.dumps({"transactions": {"filterType": {"value": TYPES}}})}
    sp, seen = lg.scoringPeriodId, {}
    # an offer can wait 2 days for its yes and then sit in review: look back over both, plus a day's slack
    for d in [None, *range(max(0, sp - 3 - -(-2 * hours // 24)), sp + 2)]:
        p = {"view": ["mPendingTransactions", "mTransactions2"], **({} if d is None else {"scoringPeriodId": d})}
        for t in lg.espn_request.league_get(params=p, headers=flt).get("transactions") or []:
            seen[t["id"]] = t
    return accepted(seen.values(), hours)
