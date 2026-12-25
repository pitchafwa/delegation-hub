/* In-app phone alerts (web push). The sign-up is stored privately by /api/push; alerts.py sends to it. ntfy keeps running alongside. */
(function(){
  const PUBLIC_KEY = 'BNQaPoJO49Sl2CmLWlSLYX3lYJyKv945Lj4y-yjWEMPRIctUXUIrSg3EF8szzX5Xkb3DvAGChmK3bKfSnO7PGFw';
  const CACHE = 'delegation-push';
  const supported = 'serviceWorker' in navigator && 'PushManager' in window && 'Notification' in window;
  const ios = /iphone|ipad|ipod/i.test(navigator.userAgent);
  const esc = s => String(s == null ? '' : s).replace(/[&<>"']/g, c => ({ '&':'&amp;', '<':'&lt;', '>':'&gt;', '"':'&quot;', "'":'&#39;' }[c]));
  const keyBytes = s => Uint8Array.from(atob((s + '='.repeat((4 - s.length % 4) % 4)).replace(/-/g, '+').replace(/_/g, '/')), c => c.charCodeAt(0));
  const api = (method, body) => fetch('/api/push', { method, headers: { 'content-type': 'application/json' }, body: JSON.stringify(body) }).then(r => { if (!r.ok) throw new Error('save failed'); });
  const current = async () => (await navigator.serviceWorker.ready).pushManager.getSubscription();

  window.pushUI = async function(box){
    if (!box || /github\.io$/.test(location.hostname)) return;        // the backup copy of the site has no /api
    const card = (title, sub, btn) => { box.innerHTML = `<div class="alChk ${btn ? '' : 'ok'}"><div><b>${title}</b><small>${sub}</small></div>${btn ? `<button type="button" class="btn ${btn[2]}" data-push="${btn[0]}" style="margin-left:auto">${btn[1]}</button>` : ''}</div>`; };
    if (!supported) { if (ios) card('Notifications from this app', 'Add Delegation to your Home Screen and open it from there.'); return; }
    const sub = await current().catch(() => null);
    if (Notification.permission === 'denied') card('Notifications are blocked', 'Allow them for Delegation in your phone settings.');
    else if (sub) card('Notifications are on', 'This device gets alerts from Delegation.', ['off', 'Turn off', 'ghost']);
    else card('Notifications from this app', 'Get alerts on this device.', ['on', 'Turn on', 'primary']);
    const b = box.querySelector('[data-push]');
    if (b) b.addEventListener('click', async () => {
      b.disabled = true;
      try {
        if (b.dataset.push === 'on') {
          if (await Notification.requestPermission() === 'granted') {
            const s = await (await navigator.serviceWorker.ready).pushManager.subscribe({ userVisibleOnly: true, applicationServerKey: keyBytes(PUBLIC_KEY) });
            await api('POST', { sub: s.toJSON() });
          }
        } else {
          const s = await current();
          if (s) { await api('DELETE', { endpoint: s.endpoint }); await s.unsubscribe(); }
        }
        window.pushUI(box);
      } catch (e) {
        const s = await current().catch(() => null); if (s && b.dataset.push === 'on') await s.unsubscribe().catch(() => {});
        card('That didn’t work', 'Close the app, open it again and retry.');
      }
    });
  };

  // a tapped notification: show it with its buttons
  async function showTapped(){
    if (!('caches' in window)) return;
    const cache = await caches.open(CACHE), hit = await cache.match('/push-tapped');
    if (!hit) return;
    await cache.delete('/push-tapped');
    const m = await hit.json();
    document.querySelectorAll('.pushSheet').forEach(x => x.remove());
    const el = document.createElement('div'); el.className = 'hcBox pushSheet';
    const links = (m.actions || []).filter(a => /^https:\/\//.test(a.url || ''));
    el.innerHTML = `<div class="hcScrim"></div><div class="hcPanel" role="dialog" aria-modal="true" aria-label="${esc(m.title)}"><div class="hcT">${esc(m.title)}</div><div class="hcB" style="white-space:pre-line">${esc(m.body)}</div>
      <div class="hcBtns" style="flex-wrap:wrap"><button type="button" class="btn ghost" data-r="close">Close</button>${links.map(a => new URL(a.url).hostname === location.hostname
        ? `<button type="button" class="btn ghost" data-r="plan">${esc(a.label)}</button>`
        : `<a class="btn primary" style="text-decoration:none" href="${esc(a.url)}" target="_blank" rel="noopener">${esc(a.label)}</a>`).join('')}</div></div>`;
    el.addEventListener('click', e => {
      const b = e.target.closest('[data-r]');
      if (b && b.dataset.r === 'plan') { el.remove(); location.hash = '#week'; }
      else if (b || e.target.closest('a') || e.target.classList.contains('hcScrim')) el.remove();
    });
    document.body.appendChild(el);
  }

  if (supported) {
    navigator.serviceWorker.addEventListener('message', e => { if (e.data === 'push-tapped') showTapped(); });
    // phones can replace a sign-up on their own: re-save the current one each time the app opens
    if (Notification.permission === 'granted' && !/github\.io$/.test(location.hostname)) current().then(s => s && api('POST', { sub: s.toJSON() })).catch(() => {});
  }
  document.addEventListener('visibilitychange', () => { if (!document.hidden) showTapped(); });
  window.addEventListener('load', showTapped);
})();
