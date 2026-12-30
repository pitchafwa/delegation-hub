// Rehearsal of the live draft link without ESPN: Edge (throwaway profile) with the real add-on, the real page and the real Worker code, against a stand-in for ESPN's draft server
// that speaks the same lines. Replays the league's last real draft, then a practice room. Run from the repo root:  node draft-addon-test/rehearse.mjs <temp folder>
import { spawn, execFileSync } from 'node:child_process';
import crypto from 'node:crypto';
import fs from 'node:fs';
import https from 'node:https';
import path from 'node:path';
import { pathToFileURL } from 'node:url';

const TMP = path.resolve(process.argv[2]), ROOT = process.cwd(), DASH = path.join(ROOT, 'dashboard'), PORT = 8443;
const HUB = 'delegation-hub.tommy-valtin.workers.dev';
fs.mkdirSync(TMP, { recursive: true });
fs.copyFileSync('src/worker.js', path.join(TMP, 'worker.mjs'));
fs.copyFileSync('src/offer_watch.js', path.join(TMP, 'offer_watch.js'));
fs.writeFileSync(path.join(TMP, 'package.json'), '{"type":"module"}');
const worker = (await import(pathToFileURL(path.join(TMP, 'worker.mjs')))).default;
execFileSync('openssl', ['req', '-x509', '-newkey', 'rsa:2048', '-nodes', '-keyout', 'k.pem', '-out', 'c.pem', '-days', '2', '-subj', '/CN=test'], { cwd: TMP, stdio: 'ignore', env: { ...process.env, MSYS_NO_PATHCONV: '1' } });
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
let failed = 0;
const check = (name, ok, extra = '') => { if (!ok) failed++; console.log(ok ? 'PASS' : 'FAIL', name, extra); };

// --- league data: the real last draft, wound back to draft morning
const now = JSON.parse(fs.readFileSync(path.join(DASH, 'draft_data.json'), 'utf8'));
const real = now.draft.picks.slice().sort((a, b) => a.n - b.n);
const before = structuredClone(now);
Object.assign(before.draft, { drafted: false, in_progress: false, date_ms: Date.now() + 6e5 });
before.draft.picks.forEach((p) => { if (!p.keeper) p.player = null; });
let draftFile = before;

// --- stand-in ESPN room
let room, sockets = new Set(), joins = 0;
const init = (r) => { const b = Buffer.alloc(13 + r.board.length * 45 + 7); r.board.forEach((x, i) => { const o = 13 + i * 45; b.writeInt32BE(1, o); b.writeInt32BE(x.team, o + 12); b.writeInt32BE(i + 1, o + 16); b.writeInt32BE(x.player ?? -1, o + 20); }); return b.toString('base64'); };
const send = (s, t) => { const p = Buffer.from(t), h = p.length < 126 ? Buffer.from([0x81, p.length]) : p.length < 65536 ? Buffer.from([0x81, 126, p.length >> 8, p.length & 255]) : null; s.write(Buffer.concat([h, p])); };
const all = (t) => sockets.forEach((s) => send(s, t));
const pick = (i) => { const x = room.board[i]; x.player = room.plan[i]; all(`SELECTED ${x.team} ${x.player} 1 {FAKE-MEMBER-ID}`); const nx = room.board.find((y) => !y.player); all(nx ? `SELECTING ${nx.team} 90000` : 'STATE 2'); };
const env = { store: new Map(), DATA: null, ASSETS: null };
env.DATA = { get: async (k) => env.store.has(k) ? { json: async () => JSON.parse(env.store.get(k)) } : null, put: async (k, v) => { env.store.set(k, v); } };
env.ASSETS = { fetch: async (req) => { const f = decodeURIComponent(new URL(req.url).pathname).replace(/\/$/, '/index.html'), p = path.join(DASH, f); if (f === '/draft_data.json') return Response.json(draftFile); if (!p.startsWith(DASH) || !fs.existsSync(p)) return new Response('no', { status: 404 });
  return new Response(fs.readFileSync(p), { headers: { 'content-type': { '.html': 'text/html', '.json': 'application/json', '.js': 'text/javascript', '.css': 'text/css' }[path.extname(p)] || 'application/octet-stream' } }); } };
const srv = https.createServer({ key: fs.readFileSync(path.join(TMP, 'k.pem')), cert: fs.readFileSync(path.join(TMP, 'c.pem')) }, async (q, a) => {
  if (q.headers.host.startsWith('fantasy.espn.com')) { a.setHeader('content-type', 'text/html'); const how = q.url.includes('early') ? 'ws.addEventListener("message",e=>{window.got.push(e.data.slice(0,30))})' : 'ws.onmessage=e=>{window.got.push(e.data.slice(0,30))}';
    return a.end(`<script>window.got=[];const ws=new WebSocket("wss://fantasydraft.espn.com/game-3/league-${room.league}/JOIN?1=1&2=${room.league}&3=${room.me}&4={FAKE-MEMBER-ID}&8=KONA");${how}</script>draft room`); }
  const body = []; for await (const c of q) body.push(c);
  const r = await worker.fetch(new Request(`https://${HUB}${q.url}`, { method: q.method, headers: { 'content-type': 'application/json' }, body: ['GET', 'HEAD'].includes(q.method) ? undefined : Buffer.concat(body) }), env);
  a.writeHead(r.status, Object.fromEntries(r.headers)); a.end(Buffer.from(await r.arrayBuffer()));
});
srv.on('upgrade', (q, s) => { joins++; s.write('HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: ' + crypto.createHash('sha1').update(q.headers['sec-websocket-key'] + '258EAFA5-E914-47DA-95CA-C5AB0DC85B11').digest('base64') + '\r\n\r\n');
  sockets.forEach((o) => o.destroy()); sockets = new Set([s]); s.on('error', () => {}); s.on('close', () => sockets.delete(s)); send(s, 'INIT ' + init(room)); send(s, 'TOKEN 1:x:{FAKE-MEMBER-ID}'); send(s, 'STATE 1'); });
await new Promise((r) => srv.listen(PORT, '127.0.0.1', r));

// --- browser
const edge = ['C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe', 'C:/Program Files/Google/Chrome/Application/chrome.exe'].find((p) => fs.existsSync(p));
const profile = path.join(TMP, 'profile' + Date.now());
spawn(edge, ['--headless=new', '--remote-debugging-port=0', '--enable-unsafe-extension-debugging', '--no-first-run', '--ignore-certificate-errors', `--user-data-dir=${profile}`,
  `--host-resolver-rules=${['fantasy.espn.com', 'fantasydraft.espn.com', HUB].map((h) => `MAP ${h}:443 127.0.0.1:${PORT}`).join(',')}`], { stdio: 'ignore' });
let port; for (let i = 0; i < 75 && !port; i++) { await sleep(200); try { port = fs.readFileSync(path.join(profile, 'DevToolsActivePort'), 'utf8').split('\n'); } catch { /* starting */ } }
const link = new WebSocket(`ws://127.0.0.1:${port[0]}${port[1]}`); await new Promise((r) => { link.onopen = r; });
let id = 0; const wait = new Map(), errs = [];
link.onmessage = (e) => { const m = JSON.parse(e.data); if (m.id) { const w = wait.get(m.id); wait.delete(m.id); m.error ? w[1](new Error(m.error.message)) : w[0](m.result); } else if (m.method === 'Runtime.exceptionThrown') errs.push(m.params.exceptionDetails.exception?.description?.slice(0, 200) || m.params.exceptionDetails.text); };
const cdp = (method, params = {}, sessionId) => new Promise((r, j) => { const n = ++id; wait.set(n, [r, j]); link.send(JSON.stringify({ id: n, method, params, sessionId })); setTimeout(() => j(new Error(method + ' timed out')), 20000); });
setTimeout(async () => { console.log('FAIL: took too long'); link.send(JSON.stringify({ id: 0, method: 'Browser.close' })); await sleep(500); process.exit(1); }, 100000);
const open = async (url, ctx) => { const { targetId } = await cdp('Target.createTarget', { url: 'about:blank', browserContextId: ctx }); const { sessionId } = await cdp('Target.attachToTarget', { targetId, flatten: true }); await cdp('Runtime.enable', {}, sessionId); await cdp('Page.enable', {}, sessionId);
  await cdp('Page.navigate', { url }, sessionId); return { go: (u) => cdp('Page.navigate', { url: u }, sessionId), size: (w, h) => cdp('Emulation.setDeviceMetricsOverride', { width: w, height: h, deviceScaleFactor: 1, mobile: w < 700 }, sessionId),
    shot: async (f) => { await cdp('Page.bringToFront', {}, sessionId); fs.writeFileSync(path.join(TMP, f), Buffer.from((await cdp('Page.captureScreenshot', { format: 'png' }, sessionId)).data, 'base64')); },
    ev: async (e) => { const r = await cdp('Runtime.evaluate', { expression: e, returnByValue: true, awaitPromise: true }, sessionId); if (r.exceptionDetails) throw new Error(r.exceptionDetails.exception?.description || 'eval'); return r.result.value; } }; };
const until = async (p, e, ms = 15000) => { const t = Date.now(); let v; while (Date.now() - t < ms) { try { v = await p.ev(e); if (v) return v; } catch (x) { v = x.message; } await sleep(150); } return false; };
const stat = "(document.getElementById('dLiveStat')?.innerText||'').replace(/\\s+/g,' ')";
const made = "(ROOM?ROOM.doc.picks.filter(x=>!x[3]).length:-1)";
const board = 'JSON.stringify(DR.draft.picks.slice().sort((a,b)=>a.n-b.n).map(x=>[x.n,x.player,!!x.keeper]))';
try {
  await cdp('Extensions.loadUnpacked', { path: path.join(ROOT, 'draft-addon') });
  room = { league: '600271905', me: now.my_id, board: real.map((p) => ({ team: p.team, player: p.keeper ? p.player : null })), plan: real.map((p) => p.player) };
  await 0; const live = real.map((p, i) => i).filter((i) => !real[i].keeper);
  const hub = await open(`https://${HUB}/#draft`); await hub.size(1280, 900);
  check('board loads, link noticed', await until(hub, `DR&&D&&activeView()==='draft'&&/draft link on/i.test(${stat})`), await hub.ev(stat));
  await hub.ev(`manualSave({'${real[live[3]].player}':'other'}),renderDraft(),1`);
  const espn = await open('https://fantasy.espn.com/basketball/draft?early');
  check('real room recognised, 0 picks, keepers kept', await until(hub, `ROOM&&!ROOM.doc.practice&&${made}===0&&draftModel().kept.size===36`), await hub.ev(stat));
  const { browserContextId } = await cdp('Target.createBrowserContext'); const phone = await open(`https://${HUB}/#draft`, browserContextId); await phone.size(390, 844);
  // --- the commissioner restarts: 3 picks in, new order and a keeper changed, everyone's room reloads
  const good = room, others = [...new Set(real.map((p) => p.team))];
  live.slice(0, 3).forEach(pick); await until(hub, `${made}===3`);
  const flip = Object.fromEntries(others.map((t, i) => [t, others[others.length - 1 - i]])), oldK = real.find((p) => p.keeper), newK = real[live[60]].player;
  const fresh = (rounds) => { const b = Array.from({ length: 12 * rounds }, (_, i) => ({ team: flip[real[i % 12 + (Math.floor(i / 12) % 2) * 12].team], player: null }));
    real.filter((p) => p.keeper).forEach((k) => { const id = k === oldK ? newK : k.player; for (let i = b.length - 1; i >= 0; i--) if (b[i].team === k.team && !b[i].player) { b[i].player = id; break; } }); return b; };
  const free = real.filter((p) => !p.keeper && p.player !== newK).map((p) => p.player);
  room = { league: '600271905', me: now.my_id, board: fresh(15), plan: [...free] };
  await espn.go('https://fantasy.espn.com/basketball/draft?early');
  const asRoom = () => `JSON.stringify(DR.draft.picks.map(x=>[x.team,x.player]))===${JSON.stringify(JSON.stringify(room.board.map((x) => [x.team, x.player])))}`;
  check('restart 1: old picks gone, new order and keepers in', await until(hub, `${made}===0&&${asRoom()}&&/live from espn/i.test(${stat})`), await hub.ev(stat));
  check('restart 1: changed keeper is off the list, the old one is back', await hub.ev(`(()=>{const M=draftModel();return M.kept.has('${newK}')&&!M.kept.has('${oldK.player}')&&M.kept.size===36})()`));
  pick(0); pick(1); check('restart 1: picks land', await until(hub, `${made}===2&&${asRoom()}`));
  // second restart, 16 rounds, and this time nobody reloads: ESPN just puts the first team back on the clock
  room = { league: '600271905', me: now.my_id, board: fresh(16), plan: [...free].reverse() }; all(`SELECTING ${room.board[0].team} 90000`);
  check('restart 2 without a reload is flagged', await until(hub, `/out of step/i.test(${stat})`), await hub.ev(stat));
  await espn.go('https://fantasy.espn.com/basketball/draft'); check('restart 2: one reload fixes it, 16 rounds', await until(hub, `${made}===0&&DR.draft.picks.length===192&&${asRoom()}&&/live from espn/i.test(${stat})`), await hub.ev(stat));
  pick(0); check('restart 2: same player as before can be picked again', await until(hub, `${made}===1&&${asRoom()}`));
  // third time: a full board is sent on the open connection, then the real draft runs to the end
  room = good; room.board = real.map((p) => ({ team: p.team, player: p.keeper ? p.player : null })); all('INIT ' + init(room)); all('STATE 1');
  check('restart 3: back to the real board', await until(hub, `${made}===0&&${asRoom()}`));
  let slow = 0;
  for (const i of live.slice(0, 20)) { const t = Date.now(); pick(i); await until(hub, `(DR.draft.picks.find(x=>x.n===${real[i].n})||{}).player===${real[i].player}`, 5000); slow = Math.max(slow, Date.now() - t); }
  check('20 picks arrive one by one', await hub.ev(made) === 20, `slowest ${slow} ms`);
  check('clock moved to pick 21', await hub.ev(`(()=>{const M=draftModel();const c=draftPicksInfo(M).cur;return c.n===${real[live[20]].n}})()`));
  check('drafted players left the list', await hub.ev(`(()=>{const M=draftModel();const s=new Set(M.pool.map(p=>p.id));return ![${live.slice(0, 20).map((i) => real[i].player)}].some(p=>s.has(String(p)))})()`));
  check('phone (no add-on) shows the same 20', await until(phone, `${made}===20&&/live from espn/i.test(${stat})`, 70000), await phone.ev(stat));
  await hub.shot('hub.png'); await phone.shot('phone.png');
  // dropped tab: 5 picks happen while the ESPN tab is gone, then it reloads
  await espn.go('about:blank'); await sleep(300); live.slice(20, 25).forEach((i) => { room.board[i].player = room.plan[i]; }); await espn.go('https://fantasy.espn.com/basketball/draft');
  check('reload brings back the 5 missed picks', await until(hub, `${made}===25&&/live from espn/i.test(${stat})`), await hub.ev(stat));
  // a missed message: one pick never heard, the next ones still land in their own places
  room.board[live[25]].player = room.plan[live[25]]; for (const i of live.slice(26, 40)) pick(i);
  await until(hub, `${made}===39`); check('one lost message leaves one gap only', await hub.ev(`${live.slice(26, 40).every(() => true)}&&[${live.slice(26, 40).map((i) => `[${real[i].n},${real[i].player}]`)}].every(([n,p])=>DR.draft.picks.find(x=>x.n===n).player===p)`));
  await espn.go('https://fantasy.espn.com/basketball/draft?early'); check('reload fills the gap', await until(hub, `${made}===40`));
  // silence
  await hub.ev('ROOM.seen=Date.now()-60000,roomStat(),1'); check('silence is flagged', /not hearing espn/i.test(await hub.ev(stat)), await hub.ev(stat)); all('PONG PING%201'); check('and clears by itself', await until(hub, `/live from espn/i.test(${stat})`));
  for (const i of live.slice(40)) pick(i);
  await until(hub, `ROOM.doc.done`, 20000);
  check('whole draft matches ESPN\'s final board', await hub.ev(board) === JSON.stringify(real.map((p) => [p.n, p.player, !!p.keeper])), await hub.ev(stat));
  check('page never opened a second connection', joins === 5, `joins ${joins}`);
  check('no member id reached the hub', !JSON.stringify([...env.store.values()]).includes('FAKE-MEMBER') && !(await hub.ev('JSON.stringify(ROOM)')).includes('FAKE-MEMBER'));

  // practice room: today's data, 10 teams, 13 rounds
  draftFile = now; env.store.clear(); const ids = Object.values(now.players).filter((p) => p.redraft_rank).sort((x, y) => x.redraft_rank - y.redraft_rank).map((p) => p.espn_id);
  const N = 10, R = 13; room = { league: '777001', me: 4, board: Array.from({ length: N * R }, (_, i) => { const r = Math.floor(i / N), k = i % N; return { team: (r % 2 ? N - k : k + 1), player: null }; }), plan: ids.slice(0, N * R) }; room.plan[5] = 999999999;
  await espn.go('about:blank'); await hub.go(`https://${HUB}/?p=1#draft`); await until(hub, 'DR&&D');
  const own = await hub.ev('JSON.stringify(DR.draft.picks)');
  await espn.go('https://fantasy.espn.com/basketball/draft'); check('practice room opens its own board', await until(hub, `roomPractice()&&ROOM.doc.league==='777001'&&/practice draft/i.test(${stat})`), await hub.ev(stat));
  for (let i = 0; i < 23; i++) pick(i); await until(hub, `${made}===23`);
  const side = await hub.ev("document.querySelector('#draftPane').innerText"); check('your practice team and clock are right', /On the clock\s+You\s+Round 3, pick 4/.test(side) && !/NaN|undefined/.test(side), side.match(/On the clock[^]{0,40}/)?.[0].replace(/\n+/g, ' '));
  check('practice picks: 2 on your team', await hub.ev(`(()=>{const d=DR;DR=ROOM.dr;const n=draftModel().mine.length;DR=d;return n})()`) === 2);
  await hub.shot('practice.png');
  await hub.ev("document.getElementById('dLeave').click(),1"); check('leaving brings your league back untouched', await hub.ev('JSON.stringify(DR.draft.picks)') === own && await hub.ev('!roomPractice()'), await hub.ev(stat));
  check('Keepers page fine during it', await hub.ev("roomOff=null,setView('keepers'),new Promise(r=>setTimeout(()=>r(DR.teams.length===12&&!/NaN/.test(document.body.innerText)),1500))"));
  check('no page errors', errs.length === 0, errs.slice(0, 3).join(' || '));
} catch (e) { failed++; console.log('FAIL', e.stack); }
console.log(failed ? `${failed} FAILED` : 'ALL PASSED');
await cdp('Browser.close').catch(() => {}); srv.close(); process.exit(failed ? 1 : 0);
