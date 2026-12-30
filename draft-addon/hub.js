// Hands the saved draft room to the hub page: when the page asks, and on every change.
(() => {
  const send = (room) => window.postMessage({ __hubRoom: true, version: chrome.runtime.getManifest().version, room: room || null }, location.origin);
  const now = () => chrome.storage.local.get('room').then((x) => send(x.room)).catch(() => {});
  chrome.storage.onChanged.addListener((c, area) => { if (area === 'local' && c.room) send(c.room.newValue); });
  window.addEventListener('message', (e) => { if (e.source === window && e.data && e.data.__hubRoomAsk) now(); });
  now();
})();
