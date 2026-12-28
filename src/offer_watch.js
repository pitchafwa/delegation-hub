// Declined trade offers between other teams (2026-12-28, Tommy), copied from the football hub's worker/offers.js. Private: ids and players stay in R2 and
// behind the login (/api/trade-offers); logs carry counts only.
//
// ESPN's transaction list names only the team that declined and the hidden offer's id. While an offer is open, its id sits on every player in it
// (view=mRoster, pendingTransactionIds). So this looks at the rosters every 2 minutes until the trade deadline, saves each id with its teams and players, and
// matches it to a later TRADE_DECLINE: the team that didn't decline made the offer. Offers opened and declined between two looks are missed.
// Waiver claims carry ids too: they sit on one team only, are never matched and never leave this file's R2 record. Offers with Tommy in them are skipped here:
// pull_trade_offers.py reads the ones made to him in full.
//
// R2 private/open_offers.json     {season, me, started, at, deadline, read, retry?, sig, open: {id: {first, teams: {team: [player ids]}, gone?, tried?}},
//                                  proof: {open?, caught?: first times (ms) seen between two other teams, one_sided: n}, missed: {id: ms}, was: {id: ms}}      never served
// R2 private/declined_offers.json {offers: [{id, season, d, by, to, give, get, how: 'declined'}], names: {id: name}}                          merged into /api/trade-offers
const HOST = 'https://lm-api-reads.fantasy.espn.com/apis/v3/games/fba/seasons', LEAGUE = 600271905;
export const OPEN_KEY = 'private/open_offers.json', DECLINED_KEY = 'private/declined_offers.json', DAILY_KEY = 'private/trade_offers.json';
export const MIN = 6e4, HOUR = 60 * MIN, DAY = 24 * HOUR;
const TYPES = ['TRADE_PROPOSAL', 'TRADE_DECLINE', 'TRADE_ACCEPT', 'TRADE_UPHOLD'];
const FILTER = { 'x-fantasy-filter': JSON.stringify({ transactions: { filterType: { value: TYPES } } }) };

const read = (env, k) => env.DATA.get(k).then(o => (o ? o.json() : null));
const save = (env, k, v) => env.DATA.put(k, JSON.stringify(v), { httpMetadata: { contentType: 'application/json' } });
const nyDay = ms => new Date(ms).toLocaleDateString('en-CA', { timeZone: 'America/New_York' });
const num = (a, b) => a - b;
// ESPN's season id is the year the season ends; the new one counts from July (same rule as ingest/config.py)
export const seasonOf = ms => { const [y, m] = nyDay(ms).split('-').map(Number); return m >= 7 ? y + 1 : y; };

async function espn(env, season, params, headers = {}) {
  const r = await fetch(`${HOST}/${season}/segments/0/leagues/${LEAGUE}?${params}`, { headers: { Cookie: `espn_s2=${env.ESPN_S2}; SWID=${env.SWID}`, ...headers } });
  if (!r.ok) throw new Error(`ESPN answered ${r.status}`);
  return r.text();
}

// The filled id lists in ESPN's roster answer, found in the text (2.4 MB): parsing it all is needed only when they change
export const idsIn = text => (text.match(/"pendingTransactionIds":\s*\[\s*"[^\]]*\]/g) || []).map(x => x.replace(/^[^[]*/, '').replace(/\s/g, '')).sort().join('');

// {open: {offer id: {team: [player ids]}}, names: {player id: name}}
export function openOn(text) {
  const open = {}, names = {};
  for (const t of JSON.parse(text).teams || []) for (const e of t.roster?.entries || []) for (const id of e.pendingTransactionIds || []) {
    ((open[id] ??= {})[t.id] ??= []).push(e.playerId);
    const n = e.playerPoolEntry?.player?.fullName; if (n) names[e.playerId] = n;
  }
  for (const o of Object.values(open)) for (const l of Object.values(o)) l.sort(num);
  return { open, names };
}

// An offer never changes under one id, so a player once seen in it stays, on the team he was first seen on
export function mergeTeams(a, b) {
  const out = structuredClone(a), has = new Set(Object.values(a).flat());
  for (const [t, l] of Object.entries(b)) for (const p of l) if (!has.has(p)) { has.add(p); (out[t] ??= []).push(p); }
  for (const l of Object.values(out)) l.sort(num);
  return out;
}

const twoTeams = o => Object.keys(o.teams).length === 2;

// Declined offers whose players were seen. Went through, or Tommy's: left out.
export function caughtIn(tx, open, me, season) {
  const done = new Set(tx.filter(t => t.type === 'TRADE_ACCEPT' || t.type === 'TRADE_UPHOLD').map(t => t.relatedTransactionId)), out = [];
  for (const t of tx) {
    const id = t.relatedTransactionId, o = t.type === 'TRADE_DECLINE' && !done.has(id) && open[id];
    if (!o || !twoTeams(o)) continue;
    const teams = Object.keys(o.teams).map(Number), by = teams.find(x => x !== t.teamId);
    if (!teams.includes(t.teamId) || teams.includes(me)) continue;
    out.push({ id, season, d: nyDay(o.first), by, to: t.teamId, give: o.teams[by], get: o.teams[t.teamId], how: 'declined' });
  }
  return out;
}

// ESPN's list by day: today, tomorrow and `back` days before. Without a day it answers for today and says which one that is.
async function transactions(env, season, back) {
  const now = JSON.parse(await espn(env, season, 'view=mTransactions2', FILTER)), sp = now.scoringPeriodId, days = [];
  if (!Number.isInteger(sp)) throw new Error('ESPN sent no day number');
  for (let d = Math.max(0, sp - back); d <= sp + 1; d++) days.push(d);
  const l = await Promise.all(days.map(d => espn(env, season, `view=mTransactions2&scoringPeriodId=${d}`, FILTER).then(JSON.parse)));
  const seen = {};
  for (const d of [now, ...l]) for (const t of d.transactions || []) seen[t.id] = t;
  return Object.values(seen);
}

// Read how things ended; true when the record changed
async function settle(env, w, back, now) {
  const tx = await transactions(env, w.season, back), got = caughtIn(tx, w.open, w.me, w.season);
  if (got.length) {
    const kept = (await read(env, DECLINED_KEY)) || { offers: [], names: {} }, by = Object.fromEntries(kept.offers.map(o => [o.id, o]));
    for (const o of got) { by[o.id] = o; for (const p of [...o.give, ...o.get]) if (w.names?.[p]) kept.names[p] = w.names[p]; }
    await save(env, DECLINED_KEY, { offers: Object.values(by).sort((a, b) => b.d.localeCompare(a.d)), names: kept.names });
    console.log(`declined offers caught: ${got.length}`);
    if (!w.proof.caught) { w.proof.caught = now; console.log('FIRST DECLINED OFFER BETWEEN TWO OTHER TEAMS CAUGHT: the method works in basketball'); }
  }
  const caught = new Set(got.map(o => o.id)), visible = new Set(tx.filter(t => t.type === 'TRADE_PROPOSAL').flatMap(t => [t.id, t.relatedTransactionId]));
  let change = false;
  for (const t of tx) {      // declines whose players were not seen: the check on whether the method works
    const id = t.relatedTransactionId;
    if (t.type !== 'TRADE_DECLINE' || caught.has(id) || visible.has(id) || w.missed[id] || w.was?.[id] || t.proposedDate < w.started || t.teamId === w.me) continue;
    if (w.open[id]) { if (Object.keys(w.open[id].teams).map(Number).includes(w.me)) continue; w.proof.one_sided++; console.log('a declined offer had its id on one team only'); }
    w.missed[id] = t.proposedDate; change = true;
  }
  const ended = new Set(tx.filter(t => t.type !== 'TRADE_PROPOSAL' || t.status === 'CANCELED').map(t => t.relatedTransactionId));
  for (const id of Object.keys(w.open)) if (ended.has(id)) { const mine = w.open[id].teams[w.me]; delete w.open[id]; if (caught.has(id) || mine) (w.was ??= {})[id] = now; change = true; }
  return change;
}

// One look. Returns counts for the log.
export async function watchOffers(env, now = Date.now()) {
  const season = seasonOf(now), old = await read(env, OPEN_KEY);
  const w = old?.season === season ? old : { season, started: now, at: 0, open: {}, names: {}, missed: {}, proof: { ...(old?.proof || { one_sided: 0 }) } };
  if (w.retry > now) return { waiting: true };
  let change = w !== old;
  if (now - w.at >= DAY) {      // once a day: the deadline (the commissioner can move it), which team is Tommy's, and declines nobody saw open
    try {
      const s = JSON.parse(await espn(env, season, 'view=mSettings&view=mTeam')), me = (s.teams || []).find(t => t.primaryOwner === env.SWID || (t.owners || []).includes(env.SWID))?.id;
      if (!me) throw new Error("Tommy's ESPN team not found");
      w.me = me; w.deadline = s.settings?.tradeSettings?.deadlineDate || now + 2 * DAY; w.at = now; delete w.retry;
    } catch (e) {      // ask again in an hour. Known deadline: keep looking meanwhile; none: the new season's league may not exist yet
      if (!w.deadline) { w.retry = now + HOUR; await save(env, OPEN_KEY, w); throw e; }
      w.at = now - DAY + HOUR; console.log('league settings failed:', e.message);
    }
    if (now < w.deadline + 2 * DAY) try { await settle(env, w, Math.min(10, Math.ceil((now - (w.read || now)) / DAY)), now); w.read = now; } catch (e) { console.log('daily read of the list failed:', e.message); }
    for (const [id, t] of Object.entries(w.was || {})) if (now - t > 20 * DAY) delete w.was[id];
    change = true;
  }
  const waiting = Object.values(w.open).some(o => o.gone);
  if (now < w.deadline || waiting) {
    const text = await espn(env, season, 'view=mRoster');
    if (text.includes('"playerId"') && !text.includes('"pendingTransactionIds"')) throw new Error("ESPN's roster answer has no pendingTransactionIds: the format changed");
    const sig = idsIn(text);
    if (sig !== (w.sig || '')) {
      const { open, names } = sig ? openOn(text) : { open: {}, names: {} };
      for (const [id, teams] of Object.entries(open)) {
        const o = w.open[id], n = { first: o?.first || now, teams: o ? mergeTeams(o.teams, teams) : teams };
        w.open[id] = n;
        if (twoTeams(n) && !n.teams[w.me]) {
          for (const p of Object.values(n.teams).flat()) if (names[p]) (w.names ??= {})[p] = names[p];
          if (!w.proof.open) { w.proof.open = now; console.log('FIRST OPEN OFFER BETWEEN TWO OTHER TEAMS SEEN: ESPN does put its id on their players'); }
        }
      }
      for (const [id, o] of Object.entries(w.open)) if (!open[id] && !o.gone) o.gone = now;
      w.sig = sig; change = true;
    }
    // gone: how did it end? Asked at every look for half an hour, then every half hour, and let go after a day. One-team ids (claims) and Tommy's own wait for the daily read.
    const left = Object.values(w.open).filter(o => o.gone && twoTeams(o) && !o.teams[w.me]);
    if (left.some(o => now - o.gone < 30 * MIN || now - (o.tried || 0) >= 30 * MIN)) {
      if (change) await save(env, OPEN_KEY, w);
      for (const o of left) o.tried = now;
      await settle(env, w, 1 + Math.min(9, Math.floor((now - Math.min(...left.map(o => o.gone))) / DAY)), now); change = true;
    }
    for (const [id, o] of Object.entries(w.open)) if (o.gone && now - o.gone > (twoTeams(o) && !o.teams[w.me] ? DAY : 2 * DAY)) { delete w.open[id]; change = true; }
    const live = new Set(Object.values(w.open).flatMap(o => Object.values(o.teams).flat()).map(String));
    for (const p of Object.keys(w.names || {})) if (!live.has(p)) { delete w.names[p]; change = true; }
  }
  if (change) await save(env, OPEN_KEY, w);
  return { open: Object.keys(w.open).length, missed: Object.keys(w.missed).length };
}

// What the page reads: the daily list plus this season's caught ones, newest first, and when the method was first proven. Open offers and claims never leave.
export async function tradeOffers(env, now = Date.now()) {
  const [day, no, w] = await Promise.all([DAILY_KEY, DECLINED_KEY, OPEN_KEY].map(k => read(env, k).catch(() => null)));
  if (!day && !no) return null;
  const key = o => JSON.stringify([o.d, o.by, o.to, o.give, o.get]), offers = [...(day?.offers || [])], have = new Set(offers.map(key));
  for (const { id, season, ...o } of no?.offers || []) if (season === seasonOf(now) && !have.has(key(o))) { have.add(key(o)); offers.push(o); }
  return { generated: day?.generated || new Date(now).toISOString(), offers: offers.sort((a, b) => b.d.localeCompare(a.d)), names: { ...no?.names, ...day?.names },
    proof: { open: w?.proof?.open ? nyDay(w.proof.open) : null, caught: w?.proof?.caught ? nyDay(w.proof.caught) : null } };
}
