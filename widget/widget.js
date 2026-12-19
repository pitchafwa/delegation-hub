// Delegation Hub widget: this week's win chance, the score, today's to-dos, title odds and my top scorer tonight.
// Data: the public feed (widget-feed/ Worker), written every few minutes on game days by the alerts workflow (build_widget_feed.py).
const FEED = "https://delegation-widget.tommy-valtin.workers.dev/feed.json";
const HUB = "https://delegation-hub.tommy-valtin.workers.dev/";
const FULL = { maxWidth: "infinity", maxHeight: "infinity" };
const system = ({ ground = { light: "#FFFFFF", dark: "#1F1F1F" }, well = { light: "#F4F4F4", dark: "#2C2C2C" }, ink = { light: "#1A1A1A", dark: "#EFEFEF" }, gray = { light: "#1A1A1AB3", dark: "#EFEFEFB3" }, accent = ink, muted = { light: "#1A1A1A9E", dark: "#EFEFEF8C" } } = {}) => {
  const t = (s, font, weight, o = {}) => Text(String(s), { font, weight, color: ink, lineLimit: 1, ...o }), pill = (label, color, { icon, font = 15, ...o }) => HStack({ spacing: 6, clip: "capsule", ...o }, icon ? Icon(icon, { font: 17, weight: "semibold", color }) : null, t(label, font, "semibold", { color, padding: { trailing: icon ? 4 : 0 } }));
  return { ground, well, ink, gray, accent, muted, t, second: (s, font = 15, o = {}) => t(s, font, "regular", { color: gray, ...o }),
    main: (label, action, args, o = {}) => Button({ action, args }, pill(label, ground, { height: 40, padding: { horizontal: 16 }, background: ink, ...o })),
    quiet: (label, action, args, o = {}) => Button({ action, args }, pill(label, ink, { height: 32, padding: { horizontal: 12 }, border: { color: { color: ink, opacity: 0.2 }, width: 1 }, ...o })),
    round: (icon, label, action, args, o = {}) => Button({ action, args }, Icon(icon, { label, font: 17, color: gray, width: 32, height: 32, ...o })),
    tile: (name, o = {}) => Icon(name, { font: 20, color: accent, width: 36, height: 36, background: well, cornerRadius: 12, ...o }),
    hero: (label, value, font = 34, o = {}) => VStack({ align: "leading", spacing: 2 }, t(label, 15, "regular", { color: gray }), t(value, font, "bold", { contentTransition: "numericText", accentable: true, ...o })),
    pair: (title, line, font = 15, o = {}) => VStack({ align: "leading", spacing: font > 13 ? 6 : 4, maxWidth: "infinity", frameAlign: "leading" }, t(title, font, "semibold", o), line ? t(line, font, "regular", { color: gray, ...o }) : null),
    chip: (value, font = 15, o = {}) => t(value, font, "bold", { color: ground, background: accent, cornerRadius: 10, height: 36, padding: { horizontal: 8 }, ...o }),
    box: (o, ...kids) => VStack({ align: "leading", spacing: 6, padding: 12, background: well, cornerRadius: 16, ...o }, kids),
    root: { containerBackground: { linear: [ground, ground] }, tint: accent, color: ink, lineGap: 3, padding: 4, ...FULL } }; };

const P = (light, dark) => ({ light, dark });
const ORANGE = "#FF7A29", UP = "#5FD39A", DOWN = "#FF8F8F";
const { t, second, round, box, muted, root: base } = system({ ground: P("#0B1624", "#0B1624"), well: P("#172840", "#14243A"), ink: "#FFFFFF", gray: "#FFFFFFB8", accent: ORANGE, muted: "#FFFFFF9E" });
const LEFT = { maxWidth: "infinity", frameAlign: "leading" };

// words from the feed
const pct = v => (v == null ? "–" : v > 0 && v < 0.005 ? "<1%" : v < 1 && v >= 0.995 ? "99%" : Math.round(v * 100) + "%");   // 99.6% playoff odds is not a lock
const last = n => String(n || "").split(" ").slice(-1)[0];
const diff = (a, b) => (a == null || b == null ? null : Math.round(a * 100) - Math.round(b * 100));
const moved = (d, since) => (d == null ? null : d === 0 ? "Same as " + since : (d > 0 ? "Up " : "Down ") + Math.abs(d) + " " + since);
const score = m => (m.opp_pts == null ? "0–0" : m.pts + "–" + m.opp_pts);
const topShort = f => { const p = f.top; if (!p) return "No game tonight"; return last(p.name) + " " + (p.pts != null ? Math.round(p.pts) + (p.final ? " final" : " now") : p.proj + " tonight"); };
const titleShort = f => (f.title ? "Title " + pct(f.title.title) : "Title –");
// how full the week's win chance is: a bar on its track
const winBar = (f, w) => ZStack({ align: "leading", width: w, height: 8 }, Capsule({ fill: { color: "#FFFFFF", opacity: 0.16 }, width: w, height: 8 }),
  Capsule({ fill: ORANGE, width: Math.max(8, w * (f && f.matchup.win != null ? f.matchup.win : 0)), height: 8, hidden: !f }));
const top = f => { const p = f.top; if (!p) return "No game"; return last(p.name) + " " + (p.pts != null ? Math.round(p.pts) + (p.final ? " final" : " pts") : p.proj + " proj"); };
const titleWords = f => (f.title ? pct(f.title.title) + (diff(f.title.title, f.title.prev) ? ", " + moved(diff(f.title.title, f.title.prev), "").trim().toLowerCase() : "") : "–");
const todoHead = f => (f.todo.length ? f.todo.length + " to do today" : "All set today");
const trend = (d, font = 17) => (d ? Icon(d > 0 ? "caret-up" : "caret-down", { font, weight: "bold", color: d > 0 ? UP : DOWN }) : null);

const ball = (font = 17) => Icon("basketball", { font, style: "fill", color: ORANGE, label: "Basketball" });
const refresh = o => round("arrow-clockwise", "Refresh", "refresh", {}, o);
// the hero: the win chance in scoreboard orange, a link to the hub
const winHero = (f, font = 48) => Link(HUB, t(f ? pct(f.matchup.win) : "–", font, "bold", { color: ORANGE, accentable: true, contentTransition: "numericText", minScale: 0.7, ...LEFT }));
const winMove = f => { const d = f ? diff(f.matchup.win, f.matchup.win_morning) : null; return HStack({ spacing: 4, height: 20, ...LEFT }, second(f ? moved(d, "today") || "This week's chance" : "Waiting for the hub", 15), trend(d)); };
const statRow = (label, value, d) => HStack({ spacing: 6, height: 20, maxWidth: "infinity" }, second(label, 13), Spacer({ minLength: 4 }), t(value, 13, "semibold", { minScale: 0.8 }), trend(d));

// the week's win chance as a line, with the 50% line dashed
const winLine = (f, h) => (f && f.matchup.line && f.matchup.line.length > 1
  ? Chart({ type: "line", data: f.matchup.line, color: ORANGE, lineWidth: 2.5, smooth: true, fill: { from: 0.35, to: 0 }, domain: [0, 1], goal: 0.5, mark: { at: -1, dot: 8 }, xAxis: false, yAxis: false, height: h, maxWidth: "infinity" })
  : VStack({ height: h, maxWidth: "infinity", align: "leading" }, Spacer({ minLength: 0 }), Capsule({ fill: { color: ORANGE, opacity: 0.25 }, height: 4, maxWidth: "infinity" }), Spacer({ minLength: 0 })));

// to-dos: today's first, then the rest of the week
const items = f => [...f.todo, ...(f.later || [])];
const todoList = (f, rowH) => items(f).length
  ? List({ id: "todo", spacing: 0 }, Header({ height: 32 }, t(todoHead(f), 17, "semibold", { minScale: 0.8, ...LEFT })),
      items(f).map(x => HStack({ spacing: 10, height: rowH, maxWidth: "infinity" },
        Circle({ fill: x.when === "Today" ? ORANGE : { color: "#FFFFFF", opacity: 0.3 }, width: 8, height: 8 }),
        t(x.text, 15, x.when === "Today" ? "semibold" : "regular", { minScale: 0.8, ...LEFT }), second(x.when, 13, { fixedSize: true }))))
  : VStack({ align: "leading", spacing: 4, ...FULL, frameAlign: "topLeading" }, t("All set today", 17, "semibold", { height: 32 }),
      HStack({ spacing: 8 }, Icon("check-circle", { font: 20, style: "fill", color: UP, label: "Done" }), second("Nothing to do this week", 15)));

const header = (ctx, f, withRefresh = true) => HStack({ spacing: 8, height: 32, maxWidth: "infinity" }, ball(17),
  t(f ? "Week " + f.matchup.week + " vs " + f.matchup.opp : "This week", 17, "semibold", { minScale: 0.8, ...LEFT }),
  ctx.state.at && ctx.now - ctx.state.at > 1800000 ? Text({ date: ctx.state.at, style: "relative" }, { font: 13, color: muted, fixedSize: true }) : null,
  withRefresh ? refresh({ frameAlign: "trailing" }) : null);

// the top of large and the iPad size: win chance at the left, score and title odds at the right, the week's line under it
const topBlock = (ctx, f, w, chartH, withRefresh = true) => VStack({ spacing: 8, width: w },
  header(ctx, f, withRefresh),
  HStack({ align: "top", spacing: 12, height: 102 },
    VStack({ align: "leading", spacing: 2, maxWidth: "infinity" }, second("Win chance", 15), winHero(f), winMove(f)),
    VStack({ align: "trailing", spacing: 0, maxHeight: "infinity" },
      VStack({ align: "trailing", spacing: 6 }, t(f ? score(f.matchup) : "0–0", 17, "semibold", { monospacedDigit: true }),
        second(f ? "Proj " + f.matchup.proj + "–" + f.matchup.opp_proj : "Proj –", 15, { monospacedDigit: true })),
      Spacer({ minLength: 0 }),
      VStack({ align: "trailing", spacing: 6 }, t(f && f.title ? "Title odds " + pct(f.title.title) : "Title odds –", 15, "semibold"),
        HStack({ spacing: 4, height: 20 }, second(f && f.title ? moved(diff(f.title.title, f.title.prev), "in a day") || "Same as yesterday" : "Waiting", 15), trend(f && f.title ? diff(f.title.title, f.title.prev) : null))))),
  winLine(f, chartH),
  HStack({ height: 16 }, second("This week", 13, LEFT), second("Top tonight", 13), t(f ? top(f) : "–", 13, "semibold", { padding: { leading: 6 } })));

// a block that large does not have: the season
const season = (f, o = {}, titled = true) => box({ spacing: 8, maxWidth: "infinity", margin: { horizontal: -4 }, ...o },
  titled ? t("Season", 15, "semibold") : null,
  ...[[["Record", f && f.title ? f.title.record : "–"], ["Playoffs", f && f.title ? pct(f.title.playoffs) : "–"]],
    [["Adds left", f ? f.adds_left + " of " + f.adds_limit : "–"], ["Starts", f && f.matchup.starts != null ? f.matchup.starts + " of " + Math.round(f.matchup.cap || 0) : "–"]]]
    .map(r => HStack({ spacing: 8 }, r.map(([k, v]) => HStack({ spacing: 6, maxWidth: "infinity" }, second(k, 13), t(v, 13, "semibold", LEFT))))));

const waiting = () => VStack({ ...FULL, frameAlign: "topLeading", align: "leading", spacing: 4 }, t("To do", 17, "semibold", { height: 32 }), second("Waiting for the hub", 15));

widget = {
  layout: 2,
  initialState: { f: null, at: null },
  refreshMinutes: 15,
  async load(ctx) {
    const r = await fetch(FEED);
    if (!r.ok) throw new Error("HTTP " + r.status + " for the hub feed: " + (await r.text()).slice(0, 200));
    const f = await r.json();
    if (!f || !f.matchup || !Array.isArray(f.todo)) throw new Error("The hub feed has no matchup");
    ctx.state.f = f;
    ctx.state.at = ctx.now;
  },
  actions: {
    async refresh(ctx) { await widget.load(ctx); },
  },
  leftOut: { small: ["refresh"] },
  render(ctx) {
    const f = ctx.state.f, fam = ctx.family, W = ctx.width - 40, H = ctx.height - 40;
    const root = { ...base, design: "rounded" };
    if (fam === "small") return VStack({ ...root, align: "leading", spacing: 2 },
      HStack({ height: 20, spacing: 4 }, second(f ? "Win vs " + f.matchup.opp : "Win chance", 15, { minScale: 0.85, ...LEFT }), ball()),
      winHero(f), Spacer({ minLength: 0 }),
      VStack({ align: "leading", spacing: 6 },
        t(f ? score(f.matchup) : "0–0", 15, "semibold", { monospacedDigit: true, height: 18, ...LEFT }),
        second(!f ? "Waiting for the hub" : f.todo.length ? todoHead(f) : "Title odds " + pct(f.title && f.title.title), 13, { height: 16, ...LEFT })));
    if (fam === "medium") {
      const first = f && f.todo[0];
      return HStack({ ...root, spacing: 16, align: "top" },
        VStack({ align: "leading", spacing: 2, width: 140, maxHeight: "infinity" },
          HStack({ height: 20, spacing: 4 }, second(f ? "Win vs " + f.matchup.opp : "Win chance", 15, { minScale: 0.85, ...LEFT }), ball()),
          winHero(f), Spacer({ minLength: 0 }), winBar(f, 140), Spacer({ minLength: 0 }),
          t(f ? score(f.matchup) : "0–0", 15, "semibold", { monospacedDigit: true, height: 20, ...LEFT })),
        VStack({ align: "leading", spacing: 0, maxWidth: "infinity", maxHeight: "infinity" },
          HStack({ height: 32, spacing: 4 }, t(f ? todoHead(f) : "To do", 13, "semibold", LEFT), refresh({ frameAlign: "topTrailing" })),
          second(!f ? "Waiting for the hub" : first ? first.text : f.later && f.later[0] ? "Next: " + f.later[0].when + ", " + f.later[0].text : "Nothing this week", 13, { lineLimit: 2, height: 34, frameAlign: "topLeading", maxWidth: "infinity" }),
          Spacer({ minLength: 0 }),
          t(f && f.title ? "Title odds " + pct(f.title.title) : "Title odds –", 13, "semibold", { height: 20, ...LEFT }),
          t(f ? topShort(f) : "–", 13, "semibold", { height: 20, ...LEFT })));
    }
    if (fam === "extraWide") {
      const half = (W - 32) / 2;
      return HStack({ ...root, spacing: 32, align: "top" }, topBlock(ctx, f, half, H - 182, false),
        VStack({ spacing: 8, width: half, maxHeight: "infinity" },
          HStack({ height: 32 }, t("Season", 17, "semibold", LEFT), refresh({ frameAlign: "trailing" })),
          season(f, { margin: 0 }, false), f ? todoList(f, 32) : waiting()));
    }
    const xl = fam === "extraLarge";
    return VStack({ ...root, spacing: 12, padding: { horizontal: 4, bottom: 4 } },
      topBlock(ctx, f, W, (xl ? 110 : 44) + (f && items(f).length ? 0 : xl ? 60 : 30)),
      xl ? season(f) : null,
      f ? todoList(f, 34) : waiting());
  },
  extraWide: ctx => widget.render(ctx),
  lockScreen: {
    circular: ctx => { const f = ctx.state.f; return Gauge({ value: f && f.matchup.win != null ? Math.round(f.matchup.win * 100) : 0, min: 0, max: 100, label: "Win", valueLabel: f ? String(Math.round((f.matchup.win || 0) * 100)) : "–", style: "circularCapacity" }); },
    rectangular: ctx => { const f = ctx.state.f; return VStack({ align: "leading", spacing: 0, maxWidth: "infinity", frameAlign: "leading" },
      Text(f ? "Win vs " + f.matchup.opp : "Delegation Hub", { font: 15, weight: "semibold", lineLimit: 1 }),
      Text(f ? pct(f.matchup.win) + " · " + score(f.matchup) : "Waiting for the hub", { font: 15, lineLimit: 1, minScale: 0.6 }),
      Text(!f ? "" : f.todo.length ? todoHead(f) : "Title odds " + pct(f.title && f.title.title), { font: 15, color: "secondary", lineLimit: 1 })); },
    inline: ctx => { const f = ctx.state.f; return Text(f ? pct(f.matchup.win) + " to win vs " + f.matchup.opp : "Delegation Hub"); },
  },
};
