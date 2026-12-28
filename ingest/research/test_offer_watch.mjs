// node ingest/research/test_offer_watch.mjs [live] : src/offer_watch.js. Invented offers and players; with "live", one real look at ESPN (read only, counts only).
import A from 'node:assert';
import fs from 'node:fs';
import { idsIn, openOn, mergeTeams, outcome, watchOffers, tradeOffers, seasonOf, OPEN_KEY, ENDED_KEY, DAILY_KEY, MIN, HOUR, DAY } from '../../src/offer_watch.js';
const ok = n => console.log('ok', n), real = globalThis.fetch, T0 = Date.parse('2027-01-05T17:00:00Z'), quiet = console.log;
const act = (type, rel, teamId, x = {}) => ({ id: type + rel, type, status: 'EXECUTED', teamId, relatedTransactionId: rel, proposedDate: T0 + 6 * MIN, ...x });
const ros = m => JSON.stringify({ teams: [2, 3, 4, 8, 12].map(id => ({ id, roster: { entries: [{ playerId: id * 100, pendingTransactionIds: null },
  ...(m[id] || []).map(([p, ...q]) => ({ playerId: p, pendingTransactionIds: q, playerPoolEntry: { player: { fullName: 'Player ' + p } } }))] } })) });

A.equal(seasonOf(T0), 2027); A.equal(seasonOf(Date.parse('2027-07-02T12:00:00Z')), 2028); A.equal(seasonOf(Date.parse('2027-07-01T02:00:00Z')), 2027); ok('season');
A.equal(idsIn(ros({})), ''); A.equal(idsIn(JSON.stringify({ a: [{ pendingTransactionIds: [] }] }, null, 1)), ''); A.equal(idsIn('{"pendingTransactionIds" : 1,"pendingTransactionIds": [ "x" , "y" ]}'), '["x","y"]');
const two = openOn(ros({ 8: [[21, 'zz'], [20, 'zz', 'q']], 3: [[30, 'zz']] }));
A.deepEqual(two.open, { zz: { 8: [20, 21], 3: [30] }, q: { 8: [20] } }); A.equal(two.names[30], 'Player 30');
A.deepEqual(mergeTeams({ 8: [20], 3: [30] }, { 3: [30, 31], 4: [20] }), { 8: [20], 3: [30, 31] }); ok('open offers read off the rosters');
const wd = (id, by, member, x = {}) => ({ id: 'c' + id, type: 'TRADE_PROPOSAL', status: 'CANCELED', teamId: by, memberId: member, relatedTransactionId: id, proposedDate: T0 + 6 * MIN, items: [{}], ...x });
const how = (tx, t = [3, 8]) => outcome(tx, 'z', t)?.slice(0, 2) ?? null;
A.deepEqual(how([act('TRADE_DECLINE', 'z', 8)]), ['declined', 3]); A.deepEqual(how([act('TRADE_DECLINE', 'z', 8), wd('z', 3, '{8}')]), ['declined', 3]);
A.deepEqual(how([wd('z', 3, '{3}')]), ['withdrawn', 3]); A.deepEqual(how([wd('z', 3, 'TradeTask-1')]), ['expired', 3]);
A.deepEqual(how([act('TRADE_ACCEPT', 'z', 8, { items: [] }), act('TRADE_UPHOLD', 'z', 4), act('TRADE_ACCEPT', 'z', 3, { items: [{}], proposedDate: T0 + DAY })]), ['accepted', 3]);
A.deepEqual(how([act('TRADE_UPHOLD', 'z', 4)]), ['accepted', null]); A.equal(how([act('TRADE_DECLINE', 'y', 8)]), null); ok('how an offer ended, and who made it');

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
  await look(T0 + 2 * MIN); const w = get(OPEN_KEY); A.equal(Object.keys(w.open).length, 3); A.equal(w.proof.open, T0 + 2 * MIN); A.deepEqual(w.names, { 1: 'Player 1', 21: 'Player 21', 30: 'Player 30', 31: 'Player 31' }); const v = await tradeOffers({ DATA: { get: async k => (k === DAILY_KEY ? { json: async () => ({ generated: 'g', offers: [], names: {} }) } : env.DATA.get(k)) } }, T0); A.deepEqual(v.list.map(x => [x.how, x.unk, x.by]), [['open', 1, 3], ['open', 1, 3]]); A(!JSON.stringify(v).includes('claim')); A(!v.list.some(x => [...x.give, ...x.get].includes(9))); A(!store[ENDED_KEY]);
  const before = store[OPEN_KEY], n = s.asked.length; await look(T0 + 4 * MIN); A.equal(store[OPEN_KEY], before); A.equal(s.asked.length, n + 1);      // nothing new: one request, nothing written
  s.roster = ros({}); await look(T0 + 6 * MIN); A(!store[ENDED_KEY]);
  s.tx[78] = [act('TRADE_DECLINE', 'zz', 8), act('TRADE_DECLINE', 'own', 3), act('TRADE_DECLINE', 'ghost', 4)]; await look(T0 + 8 * MIN);
  const e = get(ENDED_KEY); A.deepEqual(e.offers.find(x => x.id === 'zz'), { id: 'zz', season: 2027, d: '2027-01-05', end: '2027-01-05', by: 3, to: 8, give: [30], get: [21], how: 'declined' });
  A.deepEqual(e.offers.find(x => x.id === 'own'), { id: 'own', season: 2027, d: '2027-01-05', end: '2027-01-05', by: 12, to: 3, give: [1], get: [31], how: 'declined' }); A.equal(e.names[21], 'Player 21');
  A.equal(get(OPEN_KEY).proof.caught, T0 + 8 * MIN); A.deepEqual(Object.keys(get(OPEN_KEY).missed), ['ghost']); A.deepEqual(get(OPEN_KEY).names, {});
  await look(T0 + DAY + HOUR); await look(T0 + 3 * DAY); A.deepEqual(Object.keys(get(OPEN_KEY).missed), ['ghost']); A.deepEqual(get(OPEN_KEY).open, {}); A.equal(get(ENDED_KEY).offers.length, 2);
  store[DAILY_KEY] = JSON.stringify({ generated: 'g', offers: [{ d: '2027-01-06', by: 4, to: 12, give: [7], get: [8] }, { d: '2026-12-01', by: 2, to: 4, give: [7], get: [8] }], names: { 7: 'Player 7' }, all: [{ id: 'zz', d: null, end: 'x', by: 3, to: 8, give: [30], get: [21], how: 'open' }, { id: 'stale', d: '2027-01-01', by: 3, to: 12, give: [7], get: [8], how: 'open' }, { id: 'old', d: null, end: '2026-12-01', by: 2, to: 4, give: [7], get: [8], how: 'withdrawn' }] });
  const p = await tradeOffers(env, T0 + 3 * DAY); A.deepEqual(p.offers.map(x => [x.d, x.how, x.id]), [['2027-01-06', undefined, undefined], ['2027-01-05', 'declined', undefined], ['2026-12-01', undefined, undefined]]);
  A.equal(p.generated, 'g'); A.equal(p.names[7], 'Player 7'); A.deepEqual(p.list.map(x => [x.how, x.end]), [['declined', '2027-01-05'], ['declined', '2027-01-05'], ['withdrawn', '2026-12-01']]); A.deepEqual(p.proof, { open: '2027-01-05', caught: '2027-01-05' });
  A(!JSON.stringify(p).match(/claim|ghost|"own"/)); A.equal((await tradeOffers(env, T0 + 200 * DAY)).offers.length, 2);
  const logs = s.log.join('\n'); console.log = quiet; A(/FIRST OPEN OFFER/.test(logs) && /FIRST DECLINED OFFER/.test(logs)); A(!/Player|zz|claim|\b(21|30)\b/.test(logs)); ok('caught end to end; first times logged; no names or ids in the log'); }
{ // withdrawn; ran out (no trace); accepted while its id stays on the players; ESPN down; a claim's id on a decline; the deadline
  const { store, s, get, look, env } = world(), st = id => get(ENDED_KEY)?.offers.find(x => x.id === id);
  const R = { 8: [[21, 'a'], [22, 'b']], 3: [[30, 'a'], [31, 'b']], 2: [[9, 'c'], [10, 'd']], 4: [[40, 'd']] }; s.roster = ros(R); await look(T0); let n = s.asked.length;
  await look(T0 + 10 * MIN); A.equal(s.asked.length, n + 1);
  s.tx[78] = [act('TRADE_ACCEPT', 'd', 4, { items: [] })]; await look(T0 + 30 * MIN); A.equal(st('d').how, 'accepted'); A.equal(st('d').by, 2);
  s.roster = ros({ 8: [[22, 'b']], 3: [[31, 'b']], 2: [[9, 'c'], [10, 'd']], 4: [[40, 'd']] }); s.tx[78].push(wd('a', 3, '{3}')); await look(T0 + 32 * MIN);
  A.deepEqual([st('a').how, st('a').by, st('a').unk], ['withdrawn', 3, undefined]); A.deepEqual(Object.keys(get(OPEN_KEY).open).sort(), ['b', 'c']);
  s.roster = ros({}); s.down = 'mTransactions2'; await A.rejects(look(T0 + 40 * MIN)); s.down = ''; await look(T0 + 42 * MIN); await look(T0 + 75 * MIN); A(!st('b')); A.equal((await tradeOffers(env, T0 + 75 * MIN)).list.length, 2);
  await look(T0 + DAY + HOUR); A.deepEqual([st('b').how, st('b').unk], ['expired', 1]); A.deepEqual(Object.keys(get(OPEN_KEY).open), ['c']); A(!get(OPEN_KEY).proof.caught);
  A.deepEqual((await tradeOffers(env, T0 + DAY)).offers, []);      // only declines between others join the scores
  s.tx[78].push(act('TRADE_DECLINE', 'c', 2)); await look(T0 + 2 * DAY + 2 * HOUR); A.equal(get(OPEN_KEY).proof.one_sided, 1); A(!st('c'));
  s.down = 'mSettings'; n = s.asked.length; await look(T0 + 4 * DAY); A(s.asked.slice(n).some(u => u.includes('mRoster'))); s.down = '';
  s.deadline = T0 + 5 * DAY; await look(T0 + 5 * DAY + HOUR); n = s.asked.length; await look(T0 + 5 * DAY + 2 * HOUR); A.equal(s.asked.length, n); console.log = quiet; ok('withdrawn, ran out, accepted, ESPN down, one-sided, nothing asked after the deadline'); }
{ // 48 hours up: called expired after half an hour
  const { s, get, look } = world(); s.roster = ros({ 8: [[21, 'a']], 3: [[30, 'a']] }); await look(T0); s.roster = ros({}); await look(T0 + 48 * HOUR); A(!get(ENDED_KEY)); await look(T0 + 48 * HOUR + 31 * MIN); console.log = quiet; A.equal(get(ENDED_KEY).offers[0].how, 'expired'); ok('expired'); }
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
