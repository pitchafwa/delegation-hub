// Public feed for the iPhone widget (2026-12-19). The hub itself sits behind Cloudflare Access, which a widget cannot pass, so this Worker
// serves ONE file from R2: widget/feed.json, written every few minutes by the alerts workflow (ingest/research/build_widget_feed.py).
// It holds only team abbreviations, NBA player names and the hub's own numbers. Everything else in the bucket stays private.
export default {
  async fetch(request, env) {
    const url = new URL(request.url);
    if (request.method !== 'GET' || url.pathname !== '/feed.json') return new Response('Not found', { status: 404 });
    const obj = await env.DATA.get('widget/feed.json');
    if (!obj) return new Response('{"error":"no feed yet"}', { status: 503, headers: { 'content-type': 'application/json' } });
    return new Response(obj.body, { headers: { 'content-type': 'application/json', 'cache-control': 'max-age=60', 'access-control-allow-origin': '*' } });
  },
};
