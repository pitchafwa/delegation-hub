// Keeps the draft room's lines in the add-on's own storage, where hub.js picks them up. The hub page does all the reading, so fixes there need no new add-on.
//   init = latest full board (sent on every join or reload), lines = every SELECTED line heard, initAt = how many of them came before that board
(() => {
  let state;
  let queue = Promise.resolve();
  const handle = async ({ game, league, team, lines }) => {
    if (state === undefined) state = (await chrome.storage.local.get('room')).room || null;
    if (!state || state.league !== league || state.game !== game) state = { game, league, team: null, init: null, initAt: 0, lines: [], clock: null, done: false, started: Date.now(), seen: 0 };
    if (team) state.team = team;
    for (const line of lines) {
      const [kind, a, b] = line.split(' ');
      if (kind === 'INIT' && a) { state.init = a; state.initAt = state.lines.length; }
      else if (kind === 'SELECTED') { state.lines.push(line); state.clock = null; }
      else if (kind === 'SELECTING') state.clock = { team: Number(a), ends: Date.now() + Number(b) };
      else if (kind === 'STATE') state.done = a === '2';
    }
    state.seen = Date.now();
    await chrome.storage.local.set({ room: state });
  };
  window.addEventListener('message', (e) => {
    if (e.source === window && e.data && e.data.__hubDraft) queue = queue.then(() => handle(e.data)).catch(() => {});
  });
})();
