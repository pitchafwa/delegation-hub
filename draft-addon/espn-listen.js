// Runs inside the ESPN page. The draft room gets its picks as plain text lines over a WebSocket to fantasydraft.espn.com; this copies the pick and clock lines to
// espn-save.js and nothing else. It never sends on the socket and never opens one: a second connection throws the user out of his own draft.
// Two ways to hear each message (approach learned from ritvik-v/espn-draft-helper, MIT): where the page reads a message, and where it opens the socket.
(() => {
  if (window.__hubDraftLink) return;
  window.__hubDraftLink = true;
  const KEEP = /^(INIT|SELECTED|SELECTING|CLOCK|STATE|PONG)( |$)/;
  const ROOM = /^wss?:\/\/fantasydraft\.espn\.com(?::\d+)?\/game-(\d+)\/league-(\d+)/;
  const Native = window.WebSocket;
  const desc = Object.getOwnPropertyDescriptor(MessageEvent.prototype, 'data');
  if (!Native || !desc || !desc.get) return;
  const done = new WeakSet();
  const hear = (event) => {
    try {
      if (done.has(event) || !(event.target instanceof Native)) return;
      const room = event.target.url.match(ROOM);
      if (!room) return;
      done.add(event);
      const text = desc.get.call(event);
      if (typeof text !== 'string') return;
      // only the first four words: the fifth is the picking person's ESPN id
      const lines = text.split('\n').map((l) => l.trim()).filter((l) => KEEP.test(l)).map((l) => l.split(/\s+/).slice(0, 4).join(' '));
      const team = event.target.url.match(/[?&]3=(\d+)/);
      if (lines.length) window.postMessage({ __hubDraft: true, game: room[1], league: room[2], team: team ? Number(team[1]) : null, lines }, location.origin);
    } catch (e) { /* never get in the draft room's way */ }
  };
  Object.defineProperty(MessageEvent.prototype, 'data', { ...desc, get() { hear(this); return desc.get.call(this); } });
  window.WebSocket = new Proxy(Native, {
    construct(target, args, newTarget) {
      const ws = Reflect.construct(target, args, newTarget);
      try { if (ROOM.test(ws.url)) ws.addEventListener('message', hear); } catch (e) { /* same */ }
      return ws;
    },
  });
})();
