// node ingest/research/test_offer_watch.mjs [live] : src/offer_watch.js. Invented offers and players; with "live", one real look at ESPN (read only, counts only).
import A from 'node:assert';
import fs from 'node:fs';
import { idsIn, openOn, mergeTeams, caughtIn, watchOffers, tradeOffers, seasonOf, OPEN_KEY, DECLINED_KEY, DAILY_KEY, MIN, HOUR, DAY } from '../../src/offer_watch.js';
const ok = n => console.log('ok', n), real = globalThis.fetch, T0 = Date.parse('2027-01-05T17:00:00Z'), quiet = console.log;
const act = (type, rel, teamId, x = {}) => ({ id: type + rel, type, status: 'EXECUTED', teamId, relatedTransactionId: rel, proposedDate: T0 + 6 * MIN, ...x });
const ros = m => JSON.stringify({ teams: [2, 3, 4, 8, 12].map(id => ({ id, roster: { entries: [{ playerId: id * 100, pendingTransactionIds: null },
  ...(m[id] || []).map(([p, ...q]) => ({ playerId: p, pendingTransactionIds: q, playerPoolEntry: { player: { fullName: 'Player ' + p } } }))] } })) });

A.equal(seasonOf(T0), 2027); A.equal(seasonOf(Date.parse('2027-07-02T12:00:00Z')), 2028); A.equal(seasonOf(Date.parse('2027-07-01T02:00:00Z')), 2027); ok('season');
A.equal(idsIn(ros({})), ''); A.equal(idsIn(JSON.stringify({ a: [{ pendingTransactionIds: [] }] }, null, 1)), ''); A.equal(idsIn('{"pendingTransactionIds" : 1,"pendingTransactionIds": [ "x" , "y" ]}'), '["x","y"]');
const two = openOn(ros({ 8: [[21, 'zz'], [20, 'zz', 'q']], 3: [[30, 'zz']] }));
A.deepEqual(two.open, { zz: { 8: [20, 21], 3: [30] }, q: { 8: [20] } }); A.equal(two.names[30], 'Player 30');
A.deepEqual(mergeTeams({ 8: [20], 3: [30] }, { 3: [30, 31], 4: [20] }), { 8: [20], 3: [30, 31] }); ok('open offers read off the rosters');
const o = (a, x) => ({ first: T0, teams: a, ...x });
const open = { zz: o({ 8: [20, 21], 3: [30] }), one: o({ 2: [9] }), mine: o({ 12: [1], 3: [30] }), tri: o({ 2: [1], 3: [2], 4: [3] }), went: o({ 2: [1], 4: [3] }) };
A.deepEqual(caughtIn([act('TRADE_DECLINE', 'zz', 8), act('TRADE_DECLINE', 'one', 2), act('TRADE_DECLINE', 'mine', 3), act('TRADE_DECLINE', 'tri', 2), act('TRADE_DECLINE', 'went', 2), act('TRADE_ACCEPT', 'went', 2)], open, 12, 2027),
  [{ id: 'zz', season: 2027, d: '2027-01-05', by: 3, to: 8, give: [30], get: [20, 21], how: 'declined' }]);
A.deepEqual(caughtIn([act('TRADE_DECLINE', 'zz', 4)], open, 12, 2027), []); ok('the team that did not decline made the offer; claims, his own and done deals left out');

function world() {
  const store = {}, s = { roster: ros({}), tx: {}, deadline: T0 + 40 * DAY, day: 78, asked: [], down: '' , log: [] };
  const env = { SWID: '{ME}', ESPN_S2: 's2', DATA: { get: async k => (store[k] ? { json: async () => JSON.parse(store[k]) } : null), put: async (k, v) => { store[k] = v; } } };
  globalThis.fetch = async (u, i) => { u = String(u); s.asked.push(u); A(i.headers.Cookie.includes('s2')); if (s.down && u.includes(s.down)) return new Response('x', { status: 503 });
    if (u.includes('mSettings')) return new Response(JSON.stringify({ settings: { tradeSettings: { deadlineDate: s.deadline } }, teams: [{ id: 12, primaryOwner: '{ME}' }, { id: 3, primaryOwner: 'x' }] }));
    if (u.includes('mTransactions2')) { const d = new URL(u).searchParams.get('scoringPeriodId') ?? s.day; return new Response(JSON.stringify({ scoringPeriodId: +d, transactions: s.tx[d] || [] })); }
    A(!u.includes('scoringPeriodId')); return new Response(s.roster); };
  console.log = (...a) => s.log.push(a.join(' '));
  return { store, s, env, get: k => JSON.parse(store[k] || 'null'), look: t => watchOffers(env, t) };
}
{ // an offer 3 -> 8 opens beside a claim by 2 and Tommy's own offer; it is declined, ESPN's list lagging one look behind
  const { store, s, env, get, look } = world();
  await look(T0); A.equal(get(OPEN_KEY).me, 12);
  s.roster = ros({ 8: [[21, 'zz']], 3: [[30, 'zz'], [31, 'own']], 2: [[9, 'claim']], 12: [[1, 'own']] });
  await look(T0 + 2 * MIN); const w = get(OPEN_KEY); A.equal(Object.keys(w.open).length, 3); A.equal(w.proof.open, T0 + 2 * MIN); A.deepEqual(w.names, { 21: 'Player 21', 30: 'Player 30' }); A(!store[DECLINED_KEY]);
  const before = store[OPEN_KEY], n = s.asked.length; await look(T0 + 4 * MIN); A.equal(store[OPEN_KEY], before); A.equal(s.asked.length, n + 1);      // nothing new: one request, nothing written
  s.roster = ros({}); await look(T0 + 6 * MIN); A(!store[DECLINED_KEY]);
  s.tx[78] = [act('TRADE_DECLINE', 'zz', 8), act('TRADE_DECLINE', 'own', 3), act('TRADE_DECLINE', 'ghost', 4)]; await look(T0 + 8 * MIN);
  A.deepEqual(get(DECLINED_KEY), { offers: [{ id: 'zz', season: 2027, d: '2027-01-05', by: 3, to: 8, give: [30], get: [21], how: 'declined' }], names: { 21: 'Player 21', 30: 'Player 30' } });
  A.equal(get(OPEN_KEY).proof.caught, T0 + 8 * MIN); A.deepEqual(Object.keys(get(OPEN_KEY).missed), ['ghost']); A.deepEqual(get(OPEN_KEY).names, {});
  await look(T0 + DAY + HOUR); await look(T0 + 3 * DAY); A.deepEqual(Object.keys(get(OPEN_KEY).missed), ['ghost']); A.deepEqual(get(OPEN_KEY).open, {}); A.equal(get(DECLINED_KEY).offers.length, 1);
  store[DAILY_KEY] = JSON.stringify({ generated: 'g', offers: [{ d: '2027-01-06', by: 4, to: 12, give: [7], get: [8] }, { d: '2026-12-01', by: 2, to: 4, give: [7], get: [8] }], names: { 7: 'Player 7' } });
  const p = await tradeOffers(env, T0 + 3 * DAY); A.deepEqual(p.offers.map(x => [x.d, x.how, x.id]), [['2027-01-06', undefined, undefined], ['2027-01-05', 'declined', undefined], ['2026-12-01', undefined, undefined]]);
  A.equal(p.generated, 'g'); A.deepEqual(p.names, { 7: 'Player 7', 21: 'Player 21', 30: 'Player 30' }); A.deepEqual(p.proof, { open: '2027-01-05', caught: '2027-01-05' });
  A(!JSON.stringify(p).match(/claim|ghost|own/)); A.equal((await tradeOffers(env, T0 + 200 * DAY)).offers.length, 2);
  const logs = s.log.join('\n'); console.log = quiet; A(/FIRST OPEN OFFER/.test(logs) && /FIRST DECLINED OFFER/.test(logs)); A(!/Player|zz|claim|\b(21|30)\b/.test(logs)); ok('caught end to end; first times logged; no names or ids in the log'); }
{ // withdrawn: dropped at once; nothing matches: dropped after a day; ESPN down; a claim's id on a decline; the deadline
  const { store, s, get, look } = world();
  s.roster = ros({ 8: [[21, 'a'], [22, 'b']], 3: [[30, 'a'], [31, 'b']], 2: [[9, 'c']] }); await look(T0);
  s.roster = ros({}); s.tx[78] = [{ id: 'x', type: 'TRADE_PROPOSAL', status: 'CANCELED', teamId: 3, relatedTransactionId: 'a', proposedDate: T0, items: [] }]; await look(T0 + 2 * MIN);
  A.deepEqual(Object.keys(get(OPEN_KEY).open).sort(), ['b', 'c']);
  s.down = 'mTransactions2'; await A.rejects(look(T0 + 4 * MIN)); s.down = ''; await look(T0 + 6 * MIN); await look(T0 + 37 * MIN); let n = s.asked.length; await look(T0 + 40 * MIN); A.equal(s.asked.length, n + 1); await look(T0 + 68 * MIN); A(s.asked.length > n + 2);
  await look(T0 + DAY + 4 * MIN); A.deepEqual(Object.keys(get(OPEN_KEY).open), ['c']);
  s.tx[78].push(act('TRADE_DECLINE', 'c', 2)); await look(T0 + 2 * DAY + 5 * MIN); A.equal(get(OPEN_KEY).proof.one_sided, 1); A(!store[DECLINED_KEY]);
  s.down = 'mSettings'; n = s.asked.length; await look(T0 + 4 * DAY); A(s.asked.slice(n).some(u => u.includes('mRoster'))); s.down = '';
  s.deadline = T0 + 5 * DAY; await look(T0 + 5 * DAY + HOUR); n = s.asked.length; await look(T0 + 5 * DAY + 2 * HOUR); A.equal(s.asked.length, n); console.log = quiet; ok('withdrawn, unmatched, ESPN down, one-sided, nothing asked after the deadline'); }
{ // July: the new league is not there yet
  const { s, look } = world(); s.down = 'mSettings'; const t = Date.parse('2027-07-02T12:00:00Z'); await A.rejects(look(t)); const n = s.asked.length; A.deepEqual(await look(t + 2 * MIN), { waiting: true }); A.equal(s.asked.length, n);
  s.down = ''; await look(t + HOUR + MIN); A(s.asked.some(u => u.includes('/2028/'))); console.log = quiet; ok('a new season starts by itself'); }
globalThis.fetch = real;

if (process.argv[2] === 'live') {
  const f = process.argv[3] || new URL('../../.env', import.meta.url), E = Object.fromEntries(fs.readFileSync(f, 'utf8').split(/\r?\n/).filter(l => l.includes('=')).map(l => [l.slice(0, l.indexOf('=')).trim(), l.slice(l.indexOf('=') + 1).trim().replace(/^["']|["']$/g, '')]));
  const store = {}, env = { ESPN_S2: E.ESPN_S2, SWID: E.SWID, DATA: { get: async k => (store[k] ? { json: async () => JSON.parse(store[k]) } : null), put: async (k, v) => { store[k] = v; } } };
  const t = performance.now(), r = await watchOffers(env), w = JSON.parse(store[OPEN_KEY]);
  console.log('real look:', r, 'deadline', new Date(w.deadline).toISOString(), 'team found', w.me === 12, 'teams per open id', Object.values(w.open).map(x => Object.keys(x.teams).length), Math.round(performance.now() - t) + ' ms');
  const text = JSON.stringify({ x: 'y'.repeat(100) }).repeat(20000), c = process.cpuUsage(); idsIn(text); console.log('text scan', process.cpuUsage(c).user / 1000, 'ms for', text.length); ok('real league read');
}
