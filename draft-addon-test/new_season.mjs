// Rehearsal of ESPN's new season for the Keepers and Draft tabs: the real page in a throwaway Edge with the clock moved, fed with draft files shaped like the ones ESPN really gave in autumn 2026
// (board without keepers, then rosters cut to the keepers but not flagged, then the finished draft). Run from the repo root:  node draft-addon-test/new_season.mjs <temp folder> [git revision of the page]
import { spawn, execFileSync } from 'node:child_process';
import fs from 'node:fs';
import http from 'node:http';
import path from 'node:path';
const TMP = path.resolve(process.argv[2]), REV = process.argv[3], DASH = 'dashboard';
fs.mkdirSync(TMP, { recursive: true });
const page = REV ? execFileSync('git', ['show', `${REV}:dashboard/index.html`], { maxBuffer: 1e8 }) : fs.readFileSync(`${DASH}/index.html`);
const read = (f) => JSON.parse(fs.readFileSync(`${DASH}/${f}`, 'utf8')), base = read('draft_data.json'), hub = read('hub_data.json');
const Y = base.season, S = Y + 1, day = (s) => Date.parse(s), mid = base.my_id;
const val = new Map(hub.players.map((p) => [p.player, (p.asset_k || [])[5] || 0]));
const D0 = day(`${Y}-10-05T00:30:00Z`), DL = day(`${Y}-10-01T21:00:00Z`), RATE = { ...base.draft, keepers_now: 5, keepers_future: 5, date_ms: D0, keeper_deadline_ms: DL, drafted: false, in_progress: false, trades: [], trades_next: [] };
const ids = base.teams.map((t) => t.id), order = base.draft.picks.filter((p) => p.r === 1).map((p) => p.team).reverse();
const board = Array.from({ length: 180 }, (_, i) => { const r = Math.floor(i / 12); return { n: i + 1, r: r + 1, team: order[r % 2 ? 11 - i % 12 : i % 12], keeperSlot: false, keeper: false, player: null }; });
const five = new Map(base.teams.map((t) => [t.id, t.roster.slice().sort((a, b) => (val.get(b.name) || 0) - (val.get(a.name) || 0)).slice(0, 5)]));
const cut = base.teams.map((t) => ({ ...t, roster: five.get(t.id) }));
const done = structuredClone(board); { const kept = new Set([...five.values()].flat().map((p) => p.id)), pool = Object.values(base.players).filter((p) => !kept.has(p.espn_id) && p.total).sort((a, b) => b.total - a.total); let i = 0; const k = {}; done.forEach((p) => { if (p.r > 10) { p.keeper = p.keeperSlot = true; k[p.team] = (k[p.team] ?? -1) + 1; p.player = five.get(p.team)[k[p.team]].id; } else p.player = pool[i++].espn_id; }); }
const full = base.teams.map((t) => ({ ...t, roster: done.filter((p) => p.team === t.id).map((p) => ({ id: p.player, name: base.players[p.player]?.name || five.get(t.id).find((x) => x.id === p.player)?.name, slot: 'BE' })) }));
const noG1 = Object.fromEntries(Object.entries(base.players).map(([k, p]) => [k, { ...p, g1: null }]));
const mk = (o, d = {}) => ({ ...base, season: S, players: noG1, g1_window: null, generated: new Date(o.at).toISOString(), teams: o.teams || base.teams, draft: { ...RATE, picks: o.picks, ...d } });
const stale = { ...hub, season: Y }, rolled = { ...hub, season: S };
const STAGES = [
  { name: 'July: no new season on ESPN yet', at: day(`${Y}-07-15T16:00:00Z`), dd: base, hub: stale, title: Y, year: S, real: false },
  { name: 'July, player numbers already moved on a year', at: day(`${Y}-08-15T16:00:00Z`), dd: base, hub: rolled, title: Y, year: S, real: false, now: 1 },
  { name: 'September: new season, no draft board', at: day(`${Y}-09-05T16:00:00Z`), hub: stale, picks: board, d: { board_projected: true }, title: Y, year: S, real: false },
  { name: 'September: board up, keepers not in', at: day(`${Y}-09-20T16:00:00Z`), hub: stale, picks: board, title: Y, year: S, real: false },
  { name: 'Same, player numbers moved on', at: day(`${Y}-09-20T16:00:00Z`), hub: rolled, picks: board, title: Y, year: S, real: false, now: 1 },
  { name: 'October: keepers in, draft tomorrow', at: day(`${Y}-10-03T16:00:00Z`), hub: rolled, picks: board, teams: cut, d: { keepers_set: true }, title: Y, year: S, real: true, now: 1 },
  { name: 'Draft over, same week', at: D0 + 864e5, hub: rolled, picks: done, teams: full, d: { drafted: true }, title: Y, year: S, real: true, now: 1 },
  { name: 'Four days after the draft', at: D0 + 5 * 864e5, hub: rolled, picks: done, teams: full, d: { drafted: true }, title: S, year: S + 1, real: false }];
let cur; const srv = http.createServer((q, a) => {
  const f = decodeURIComponent(q.url.split('?')[0]).replace(/^\/$/, '/index.html'), send = (b, t) => { a.writeHead(200, { 'content-type': t }); a.end(b); };
  if (f === '/index.html') return send(page, 'text/html');
  if (f === '/draft_data.json') return send(JSON.stringify(cur.dd || mk(cur, cur.d)), 'application/json');
  if (f === '/hub_data.json') return send(JSON.stringify(cur.hub), 'application/json');
  const p = path.join(DASH, f); if (f.startsWith('/api/') || !fs.existsSync(p) || fs.statSync(p).isDirectory()) { a.writeHead(404); return a.end(); }
  send(fs.readFileSync(p), { '.json': 'application/json', '.js': 'text/javascript', '.css': 'text/css' }[path.extname(p)] || 'application/octet-stream');
});
await new Promise((r) => srv.listen(0, '127.0.0.1', r)); const url = `http://127.0.0.1:${srv.address().port}/`;
const sleep = (ms) => new Promise((r) => setTimeout(r, ms)), edge = ['C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe', 'C:/Program Files/Google/Chrome/Application/chrome.exe'].find((p) => fs.existsSync(p)), prof = path.join(TMP, 'ns' + Date.now());
spawn(edge, ['--headless=new', '--remote-debugging-port=0', '--no-first-run', `--user-data-dir=${prof}`], { stdio: 'ignore' });
let port; for (let i = 0; i < 75 && !port; i++) { await sleep(200); try { port = fs.readFileSync(path.join(prof, 'DevToolsActivePort'), 'utf8').split('\n'); } catch { /* starting */ } }
const ws = new WebSocket(`ws://127.0.0.1:${port[0]}${port[1]}`); await new Promise((r) => { ws.onopen = r; });
let id = 0, errs = []; const wait = new Map();
ws.onmessage = (e) => { const m = JSON.parse(e.data); if (m.id) { const w = wait.get(m.id); wait.delete(m.id); m.error ? w[1](new Error(m.error.message)) : w[0](m.result); } else if (m.method === 'Runtime.exceptionThrown') errs.push((m.params.exceptionDetails.exception?.description || m.params.exceptionDetails.text).split('\n').slice(0, 2).join(' ')); };
const cdp = (method, params = {}, sessionId) => new Promise((r, j) => { const n = ++id; wait.set(n, [r, j]); ws.send(JSON.stringify({ id: n, method, params, sessionId })); });
let failed = 0; const check = (n, ok, x = '') => { if (!ok) failed++; console.log(ok ? '  PASS' : '  FAIL', n, ok ? '' : x); };
const first = hub.players.find((p) => p.player === 'Cooper Flagg') || hub.players[0], bye = setTimeout(() => { console.log('FAIL: took too long'); process.exit(1); }, 110000);
for (const st of STAGES) {
  cur = st; errs = []; console.log(st.name);
  const { browserContextId } = await cdp('Target.createBrowserContext'), { targetId } = await cdp('Target.createTarget', { url: 'about:blank', browserContextId }), { sessionId: s } = await cdp('Target.attachToTarget', { targetId, flatten: true });
  await cdp('Page.enable', {}, s); await cdp('Runtime.enable', {}, s);
  await cdp('Page.addScriptToEvaluateOnNewDocument', { source: `{const R=Date,o=${st.at}-R.now();Date=class extends R{constructor(...a){a.length?super(...a):super(R.now()+o)}static now(){return R.now()+o}};}` }, s);
  const ev = async (e) => { const r = await cdp('Runtime.evaluate', { expression: e, returnByValue: true, awaitPromise: true }, s); return r.exceptionDetails ? 'ERR ' + (r.exceptionDetails.exception?.description || '').split('\n')[0] : r.result.value; };
  const until = async (e, ms) => { const t = Date.now(); let v; while (Date.now() - t < ms) { v = await ev(e); if (v === true) return true; await sleep(200); } return v; };
  await cdp('Page.navigate', { url: url + '#keepers' }, s);
  const K = "document.getElementById('keepersPane').innerText", up = await until(`!!document.querySelector('#keepersPane .kList')&&!!(D&&DR&&W&&SP&&RD)`, 9000);
  check('Keepers tab opens', up === true, String(up)); await sleep(700);
  const txt = String(await ev(K));
  check(`it is the ${st.title} draft`, new RegExp(`^${st.title} keepers`, 'i').test(txt.trim()), txt.slice(0, 60));
  check(st.real ? 'keepers shown as final' : 'keepers shown as projected', st.real ? /Kept 5/i.test(txt) && !/keepers projected/i.test(txt) : /Keeping 5/i.test(txt) && /projected/i.test(txt), txt.slice(0, 200).replace(/\n/g, ' | '));
  const m = JSON.parse(String(await ev(`(()=>{try{const real=DR;DR=nextDraft()||DR;try{const M=draftModel(),p=[...M.all.values()].find(x=>x.name===${JSON.stringify(first.player)}),s=draftSchedule();return JSON.stringify({season:DR.season,lv:p.lv,espn:p.espn,v:p.asset5,kept:M.kept.size,picks:s.length,teams:new Set(s.map(x=>x.team)).size,po:[...M.all.values()].some(x=>x.po!=null&&!spReady()),g1:[...M.all.values()].some(x=>x.g1>0)&&!spReady(),nan:[...M.all.values()].filter(x=>!isFinite(x.lv)).length})}finally{DR=real}}catch(e){return JSON.stringify({err:e.message})}})()`)).replace(/^ERR.*/, '{"err":"page"}'));
  check(`numbers are for season ${st.year}`, m.season === st.year, JSON.stringify(m));
  const t = first.trajectory[st.now ? 0 : 1], own = st.dd || st.title === S; if (st.name.startsWith('Draft over') === false) check(`${first.player}: ${m.lv && m.lv.toFixed(1)} a game`, Math.abs(m.lv - (own ? t : (t + m.espn) / 2)) < 0.3, `expected ${(own ? t : (t + m.espn) / 2).toFixed(1)}`);
  check('60 keepers, 120 picks, 12 teams', m.kept === 60 && m.picks === 120 && m.teams === 12, JSON.stringify(m));
  check("last season's schedule not used", !m.po && !m.g1, JSON.stringify(m));
  await ev("setView('draft');1"); await sleep(900); const d = String(await ev("document.getElementById('draftPane').innerText"));
  check('Draft tab opens', new RegExp(`^${st.title} draft`, 'i').test(d.trim()) && /YOUR TEAM/i.test(d), d.slice(0, 80)); check('no page errors', !errs.length, errs.slice(0, 2).join(' || '));
  await cdp('Target.disposeBrowserContext', { browserContextId });
}
clearTimeout(bye); console.log(failed ? `${failed} FAILED` : 'ALL PASSED'); try { ws.send(JSON.stringify({ id: 0, method: 'Browser.close' })); } catch { /* closing */ } await sleep(300); process.exit(failed ? 1 : 0);
