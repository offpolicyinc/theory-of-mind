"""Renders the viewer's pages as HTML strings: an experiment comparison page, or a continuous-scroll run page.

The left sidebar lists experiments, collapsing experiments before 15 into expandable titles and keeping 15 onward
open. Each run page has an Overview dashboard, continuous-scroll tabs (Turns, Teacher, Student, Tagger) beside a
sticky turn-landmark rail and live-synced knowledge graph, and a summary Table tab.

Not run on its own; the viewer server imports it.
"""

import html
import json

import markdown

STYLE = r"""
:root{
  --ink:#18181b;--body:#3f3f46;--mute:#71717a;--faint:#a1a1aa;
  --line:#e4e4e7;--soft:#fafafa;--hover:#f4f4f5;
  --ok:#16a34a;--ok-bg:#f0fdf4;--ok-bd:#bbf7d0;
  --uk:#15803d;--uk-bg:#f7fee7;--uk-bd:#d9f99d;
  --uu:#dc2626;--uu-bg:#fef2f2;--uu-bd:#fecaca;
  --mp:#ea580c;--mp-bg:#fff7ed;--mp-bd:#fed7aa;
  --ak:#ca8a04;--ak-bg:#fefce8;--ak-bd:#fef08a;
  --accent:#2563eb;
}
*{box-sizing:border-box}
html{scroll-behavior:smooth}
body{
  margin:0;background:#fff;color:var(--ink);
  font:14px/1.6 -apple-system,BlinkMacSystemFont,"Inter","Segoe UI",system-ui,sans-serif;
  -webkit-font-smoothing:antialiased;
}
a{color:inherit;text-decoration:none}
.app{display:grid;grid-template-columns:276px minmax(0,1fr);min-height:100vh}
.app.withgraph{grid-template-columns:268px minmax(0,1fr) minmax(350px,34vw)}

/* Sidebar */
aside.nav{
  border-right:1px solid var(--line);padding:18px 10px 28px;
  position:sticky;top:0;height:100vh;overflow-y:auto;background:var(--soft);
}
.brand{
  font-size:12px;font-weight:600;text-transform:uppercase;letter-spacing:.06em;
  color:var(--mute);padding:2px 10px 12px;
}
details.eg{margin:1px 0}
details.eg>summary{
  list-style:none;display:flex;align-items:center;gap:6px;
  padding:5px 8px;border-radius:6px;cursor:pointer;font-size:12px;
  color:var(--body);user-select:none;
}
details.eg>summary::-webkit-details-marker{display:none}
details.eg>summary:hover{background:var(--hover);color:var(--ink)}
details.eg>summary.on{background:#e4e4e780;color:var(--ink);font-weight:600}
.chev{
  font-size:10px;color:var(--faint);width:10px;text-align:center;
  transition:transform .12s ease;flex-shrink:0;
}
details.eg[open]>summary .chev{transform:rotate(90deg)}
.exp-link{flex:1;min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.exp-link:hover{text-decoration:underline}
.cnt{font-size:11px;color:var(--faint);font-variant-numeric:tabular-nums}
.runs{padding:2px 0 6px 16px;display:flex;flex-direction:column;gap:1px}
a.run{
  display:block;font-size:12.5px;color:var(--mute);padding:4px 10px;
  border-radius:5px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;
}
a.run:hover{background:var(--hover);color:var(--ink)}
a.run.on{background:#fff;color:var(--ink);font-weight:500;box-shadow:0 1px 2px #0000000d,inset 0 0 0 1px var(--line)}
.none{font-size:12px;color:var(--faint);padding:2px 10px}

/* Main column */
main{padding:28px 36px 80px;max-width:1040px;width:100%;min-width:0}
.crumb{font-size:12px;color:var(--mute);margin-bottom:4px}
.crumb a:hover{color:var(--ink);text-decoration:underline}
h1{font-size:21px;font-weight:600;letter-spacing:-.02em;margin:0 0 6px;line-height:1.3}
h2{font-size:14px;font-weight:600;letter-spacing:-.01em;margin:0 0 3px}
.mute{color:var(--mute)}
.meta{display:flex;flex-wrap:wrap;align-items:center;gap:8px;color:var(--mute);font-size:12.5px;margin-bottom:4px}
.pill{
  display:inline-flex;align-items:center;gap:5px;font-size:11.5px;font-weight:500;
  padding:2px 8px;border-radius:999px;border:1px solid var(--line);background:var(--soft);color:var(--body);
  font-variant-numeric:tabular-nums;
}
.pill.ok{background:var(--ok-bg);border-color:var(--ok-bd);color:var(--ok)}
.pill.warn{background:var(--mp-bg);border-color:var(--mp-bd);color:var(--mp)}

/* Sticky tabs */
.tabs{
  display:flex;gap:20px;border-bottom:1px solid var(--line);margin:16px 0 20px;
  position:sticky;top:0;background:#ffffffee;backdrop-filter:blur(8px);z-index:5;
}
.tabs button{
  border:0;background:none;font:inherit;font-size:13px;color:var(--mute);
  padding:10px 2px;cursor:pointer;border-bottom:2px solid transparent;margin-bottom:-1px;
}
.tabs button:hover{color:var(--ink)}
.tabs button.on{color:var(--ink);border-bottom-color:var(--ink);font-weight:600}

/* Sections & grid */
section.panel{padding:18px 0 22px;border-bottom:1px solid var(--line)}
section.panel:last-child{border-bottom:0}
.sub{color:var(--mute);font-size:12.5px;margin-bottom:12px;line-height:1.5}
.grid2{display:grid;grid-template-columns:1fr 1fr;gap:32px}

/* Stream + sticky landmark rail */
.stream-wrap{display:grid;grid-template-columns:62px minmax(0,1fr);gap:22px;align-items:start}
nav.marks{
  position:sticky;top:54px;max-height:calc(100vh - 70px);overflow-y:auto;
  display:flex;flex-direction:column;gap:2px;padding:2px 4px 12px 0;
  scrollbar-width:thin;
}
.mk{
  display:flex;align-items:center;justify-content:space-between;gap:4px;
  border:0;background:transparent;padding:4px 7px;border-radius:6px;
  font:11.5px/1.2 inherit;font-variant-numeric:tabular-nums;color:var(--mute);
  cursor:pointer;text-align:left;
}
.mk:hover{background:var(--hover);color:var(--ink)}
.mk.on{background:var(--ink);color:#fff;font-weight:600}
.mk .dot{width:6px;height:6px;border-radius:50%;flex-shrink:0}
.mk .dot.ok{background:var(--ok)}
.mk .dot.warn{background:var(--mp)}
.mk .dot.idle{background:#d4d4d8}
.mk.on .dot.idle{background:#71717a}

/* Turn cards in continuous stream */
article.tcard{
  scroll-margin-top:58px;border:1px solid var(--line);border-radius:10px;
  background:#fff;margin-bottom:18px;overflow:hidden;
}
.thead{
  display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:8px;
  padding:10px 16px;background:var(--soft);border-bottom:1px solid var(--line);
}
.thead .tnum{font-weight:600;font-size:13px;letter-spacing:-.01em}
.thead . badges{display:flex;gap:6px;align-items:center}
.tbody{padding:14px 16px}
.role-label{
  font-size:11px;font-weight:600;text-transform:uppercase;letter-spacing:.05em;
  color:var(--mute);margin:0 0 8px;
}
.sents{display:flex;flex-direction:column;gap:2px}
.s{
  display:grid;grid-template-columns:26px minmax(0,1fr);gap:10px;
  padding:5px 8px;border-radius:6px;line-height:1.55;color:var(--body);
}
.s .n{color:var(--faint);font-size:12px;text-align:right;font-variant-numeric:tabular-nums;padding-top:1px}
.s.gap{background:var(--mp-bg);box-shadow:inset 3px 0 0 var(--mp);color:var(--ink)}
.s.after{opacity:.42}
.cutoff{
  margin:6px 0 4px 36px;font-size:11.5px;color:var(--mp);font-weight:500;
  display:flex;align-items:center;gap:8px;
}
.cutoff::after{content:"";flex:1;height:1px;background:var(--mp-bd)}

/* Concept chips */
.chips{display:flex;flex-wrap:wrap;gap:4px;margin-top:4px}
.chip{
  display:inline-flex;align-items:center;font-size:11px;line-height:1.4;
  border-radius:5px;padding:1px 7px;border:1px solid var(--line);color:var(--body);background:#fff;
}
.chip[data-c]{cursor:pointer}
.chip[data-c]:hover{border-color:var(--ink);color:var(--ink)}
.c-ok{background:var(--ok-bg);border-color:var(--ok-bd);color:var(--ok);font-weight:500}
.c-uk{background:var(--uk-bg);border-color:var(--uk-bd);color:var(--uk)}
.c-uu{background:var(--uu-bg);border-color:var(--uu-bd);color:var(--uu);font-weight:500}
.c-mp{background:var(--mp-bg);border-color:var(--mp-bd);color:var(--mp);font-weight:500}
.c-ak{background:var(--ak-bg);border-color:var(--ak-bd);color:var(--ak)}
.c-q{background:#eff6ff;border-color:#bfdbfe;color:#1d4ed8}
.c-ana{background:#fefce8;border-color:#fde68a;color:#92400e}
.c-men{color:var(--mute);background:var(--soft)}
.c-miss{border-style:dashed;color:var(--mute)}

/* Student reply & raw agent messages */
.reply-box{
  margin-top:12px;padding:10px 14px;border-radius:8px;
  background:#f8fafc;border:1px solid #e2e8f0;border-left:3px solid var(--accent);
  white-space:pre-wrap;word-wrap:break-word;color:var(--ink);font-size:13.5px;
}
.msg{
  border-radius:8px;padding:12px 14px;margin:8px 0;white-space:pre-wrap;
  word-wrap:break-word;border:1px solid var(--line);background:#fff;font-size:13.5px;line-height:1.6;
}
.msg.sys{background:var(--soft);font-size:12.5px;color:var(--body)}
.msg.student{background:#f8fafc;border-left:3px solid var(--accent)}
.msg.json{background:var(--soft);font:12px/1.5 ui-monospace,SFMono-Regular,Menlo,monospace}
details.sys-box{margin-bottom:14px}
details.sys-box>summary{
  cursor:pointer;color:var(--mute);font-size:12.5px;font-weight:500;
  padding:6px 10px;background:var(--soft);border:1px solid var(--line);border-radius:6px;
}

/* Tables & README */
table{border-collapse:collapse;font-size:13px;width:100%;font-variant-numeric:tabular-nums}
td,th{border-bottom:1px solid var(--line);padding:8px 10px;text-align:right}
th{font-weight:500;color:var(--mute);font-size:12px;background:var(--soft)}
td:first-child,th:first-child{text-align:left;padding-left:8px}
tr[data-turn]{cursor:pointer}
tr[data-turn]:hover td{background:var(--hover)}
.readme{max-width:740px;line-height:1.65}
.readme h1{font-size:18px;margin-top:0}
.readme p,.readme li{color:var(--body)}
.readme table{margin:14px 0}
.readme code{background:var(--soft);border:1px solid var(--line);border-radius:4px;padding:1px 5px;font-size:12px}
.readme pre{background:var(--soft);border:1px solid var(--line);border-radius:8px;padding:12px;overflow-x:auto}
.readme pre code{border:0;padding:0;background:none}

/* Charts & bars */
.chart{position:relative}
.chart svg{display:block;width:100%;overflow:visible}
.chart text{fill:var(--mute);font-size:11px;font-variant-numeric:tabular-nums}
.chart .axis{stroke:#d4d4d8}
.chart .grid{stroke:#f4f4f5}
.chart .cross{stroke:var(--faint);stroke-dasharray:3 3}
.legend{display:flex;gap:14px;flex-wrap:wrap;font-size:12px;color:var(--body);margin:0 0 8px}
.legend i{display:inline-block;width:9px;height:9px;border-radius:2px;margin-right:5px;vertical-align:-1px}
.tip{
  position:absolute;pointer-events:none;background:#18181bf2;color:#fff;
  border-radius:7px;padding:7px 10px;font-size:11.5px;line-height:1.5;
  box-shadow:0 6px 18px #00000026;white-space:nowrap;display:none;z-index:10;
}
.bars{display:grid;grid-template-columns:minmax(120px,max-content) 1fr 28px;gap:7px 12px;align-items:center;font-size:12.5px}
.bars .bar{height:8px;border-radius:4px;background:var(--mp)}
.bars .k{text-align:right;color:var(--mute);font-variant-numeric:tabular-nums}

/* Right knowledge graph pane */
.graphpane{
  border-left:1px solid var(--line);position:sticky;top:0;height:100vh;
  display:flex;flex-direction:column;background:#fff;
}
.graphpane .head{padding:16px 16px 8px}
#cy{flex:1 1 56%;min-height:260px;border-top:1px solid var(--line);border-bottom:1px solid var(--line);background:#fcfcfd}
.graphpane .legend{padding:8px 16px 2px;font-size:11.5px;gap:10px}
.graphpane .legend i{border:1px solid #52525b}
.gdetail{flex:1 1 44%;overflow-y:auto;padding:8px 16px 20px;font-size:12.5px;line-height:1.55}
.gdetail h3{font-size:14px;margin:6px 0 2px}
.gdetail .route{margin:4px 0}
.gdetail .yes{color:var(--ok)}
.gdetail .new{color:var(--ok);font-weight:600}
.gdetail .no{color:var(--uu)}
.empty{color:var(--mute);padding:48px 0;text-align:center}

@media (max-width:1180px){
  .app.withgraph{grid-template-columns:220px minmax(0,1fr)}
  .graphpane{grid-column:1/-1;position:static;height:80vh;border-left:0;border-top:1px solid var(--line)}
}
@media (max-width:820px){
  .app,.app.withgraph{grid-template-columns:1fr}
  aside.nav{position:static;height:auto;border-right:0;border-bottom:1px solid var(--line)}
  main{padding:20px 16px}
  .grid2{grid-template-columns:1fr;gap:16px}
  .stream-wrap{grid-template-columns:1fr}
  nav.marks{position:static;flex-direction:row;flex-wrap:wrap;max-height:none}
}
"""

CHARTS = r"""
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;"}[c]));
const PALETTE = ["#2563eb", "#ea580c", "#16a34a", "#d97706", "#7c3aed", "#db2777", "#0891b2", "#475569"];

// Draws an interactive SVG line chart or stacked bar chart into el.
function chart(el, spec) {
  if (!el) return;
  const W = Math.max(el.clientWidth, 300), H = spec.height || 190;
  const L = 32, R = spec.kind === "line" ? 44 : 8, T = 8, B = 24;
  const xs = spec.xs;
  const top = spec.kind === "stack"
    ? Math.max(1, ...xs.map((_, i) => spec.series.reduce((a, s) => a + (s.values[i] || 0), 0)))
    : Math.max(1, ...spec.series.flatMap((s) => s.values.filter((v) => v != null)));
  const step = top <= 5 ? 1 : top <= 12 ? 2 : top <= 30 ? 5 : top <= 65 ? 10 : 20;
  const ymax = Math.ceil(top / step) * step;
  const xmin = Math.min(...xs), xmax = Math.max(...xs, xmin + 1);
  const band = (W - L - R) / (xmax - xmin + 1);
  const X = (x) => spec.kind === "stack" ? L + (x - xmin) * band + band / 2 : L + (x - xmin) / (xmax - xmin) * (W - L - R);
  const Y = (v) => T + (1 - v / ymax) * (H - T - B);
  let s = "";
  for (let v = 0; v <= ymax; v += step) {
    s += `<line class="grid" x1="${L}" x2="${W - R}" y1="${Y(v)}" y2="${Y(v)}"/>`;
    s += `<text x="${L - 7}" y="${Y(v) + 4}" text-anchor="end">${v}</text>`;
  }
  const ticks = xmax - xmin > 20 ? 5 : xmax - xmin > 10 ? 2 : 1;
  for (let x = Math.ceil(xmin / ticks) * ticks; x <= xmax; x += ticks) {
    s += `<text x="${X(x)}" y="${H - 5}" text-anchor="middle">${x}</text>`;
  }
  s += `<line class="axis" x1="${L}" x2="${W - R}" y1="${Y(0)}" y2="${Y(0)}"/>`;
  if (spec.kind === "line") {
    for (const se of spec.series) {
      const pts = xs.map((x, i) => [x, se.values[i]]).filter((p) => p[1] != null);
      if (!pts.length) continue;
      s += `<polyline fill="none" stroke="${se.color}" stroke-width="2" stroke-opacity=".85" stroke-linejoin="round" points="${pts.map(([x, v]) => `${X(x)},${Y(v)}`).join(" ")}"/>`;
      const [lx, lv] = pts[pts.length - 1];
      s += `<circle cx="${X(lx)}" cy="${Y(lv)}" r="3.5" fill="${se.color}" stroke="#fff" stroke-width="1.5"/>`;
      if (spec.series.length <= 4) s += `<text x="${X(lx) + 6}" y="${Y(lv) + 4}" style="fill:var(--ink);font-weight:500">${lv}</text>`;
    }
  } else {
    const bw = Math.max(2, Math.min(22, band - 3));
    xs.forEach((x, i) => {
      let base = 0;
      spec.series.forEach((se) => {
        const v = se.values[i];
        if (!v) return;
        const y0 = Y(base), y1 = Y(base + v);
        s += `<rect x="${X(x) - bw / 2}" y="${y1}" width="${bw}" height="${Math.max(1, y0 - y1 - 1)}" rx="2" fill="${se.color}"/>`;
        base += v;
      });
    });
  }
  const legendItems = spec.legend || (spec.series.length > 1 ? spec.series : []);
  const leg = legendItems.length ? `<div class="legend">${legendItems.map((se) => `<span><i style="background:${se.color}"></i>${esc(se.name)}</span>`).join("")}</div>` : "";
  s += `<line class="cross" x1="0" x2="0" y1="${T}" y2="${Y(0)}" style="display:none"/><rect x="${L}" y="${T}" width="${W - L - R}" height="${H - T - B}" fill="transparent"/>`;
  el.innerHTML = `${leg}<svg viewBox="0 0 ${W} ${H}" height="${H}">${s}</svg><div class="tip"></div>`;
  const svg = el.querySelector("svg"), tip = el.querySelector(".tip"), cross = svg.querySelector(".cross");
  const nearest = (ev) => {
    const r = svg.getBoundingClientRect(), px = (ev.clientX - r.left) * W / r.width;
    let best = 0;
    xs.forEach((x, i) => { if (Math.abs(X(x) - px) < Math.abs(X(xs[best]) - px)) best = i; });
    return best;
  };
  svg.addEventListener("mousemove", (ev) => {
    const i = nearest(ev), x = X(xs[i]);
    cross.setAttribute("x1", x); cross.setAttribute("x2", x); cross.style.display = "";
    const rows = spec.series.filter((se) => se.values[i] != null && (spec.kind === "line" || se.values[i] > 0));
    tip.innerHTML = `<div style="font-weight:600;margin-bottom:2px">Turn ${xs[i]}</div>` +
      (rows.length ? rows.map((se) => `<div><span style="display:inline-block;width:7px;height:7px;border-radius:2px;background:${se.color};margin-right:6px"></span>${esc(se.name)}: <b>${se.values[i]}</b></div>`).join("") : `<div style="color:#a1a1aa">0 concepts</div>`);
    const box = el.getBoundingClientRect();
    tip.style.display = "block";
    tip.style.top = Math.max(0, ev.clientY - box.top + 12) + "px";
    tip.style.left = Math.min(ev.clientX - box.left + 12, Math.max(0, el.clientWidth - tip.offsetWidth - 4)) + "px";
  });
  svg.addEventListener("mouseleave", () => { tip.style.display = "none"; cross.style.display = "none"; });
  if (spec.onPick) { svg.style.cursor = "pointer"; svg.addEventListener("click", (ev) => spec.onPick(xs[nearest(ev)])); }
}
"""

SHELL = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>__TITLE__</title><style>__STYLE__</style>__HEAD__</head><body><div class="app__APPCLASS__">
<aside class="nav">__SIDEBAR__</aside><script>
(() => {
  const side = document.querySelector("aside.nav");
  try {
    const open = JSON.parse(sessionStorage.getItem("sidebar-open") || "{}");
    side.querySelectorAll("details.eg[data-exp]").forEach((d) => {
      if (d.dataset.exp in open && !d.dataset.active) d.open = open[d.dataset.exp];
      d.addEventListener("toggle", () => {
        try {
          const cur = JSON.parse(sessionStorage.getItem("sidebar-open") || "{}");
          cur[d.dataset.exp] = d.open;
          sessionStorage.setItem("sidebar-open", JSON.stringify(cur));
        } catch {}
      });
    });
    side.scrollTop = +sessionStorage.getItem("sidebar-scroll") || 0;
  } catch {}
  addEventListener("pagehide", () => { try { sessionStorage.setItem("sidebar-scroll", side.scrollTop); } catch {} });
})();
</script><main id="app">__MAIN__</main>__PANEL__</div>
<script>__CHARTS__
__SCRIPT__</script></body></html>
"""

RUN_SCRIPT = r"""
const RUN = __DATA__;
const H = RUN.header, T = RUN.turns, N = H.names, G = H.graph, C = G.concepts;
const LAST = T.length ? T[T.length - 1].turn : 0;
const expName = (H.name || "").split(" / ")[0];
const runName = H.label || (H.name || "").split(" / ").pop();
const reached = T.length && T[T.length - 1].known.includes(H.goal);

const uniq = (t, fn) => new Set(t.tags.filter((m) => m.concept !== "none" && fn(m)).map((m) => m.concept)).size;
const explainedOk = (t) => uniq(t, (m) => m.does === "explains" && !t.explained_already_known.includes(m.concept) && !t.explained_missing_prereq.includes(m.concept));
const usedOk = (t) => uniq(t, (m) => m.does === "uses" && !t.used_unknown.includes(m.concept));
const turnOf = (n) => T.find((t) => t.turn === n);
const knownBefore = (n) => new Set(n <= 1 || !turnOf(n - 1) ? H.known : turnOf(n - 1).known);
const listNames = (xs) => xs.map((c) => N[c]).join(", ") || "none";

function mdInline(raw) {
  let x = esc(raw).replace(/^#{1,4}\s+(.*)$/, '<strong style="color:var(--ink)">$1</strong>');
  x = x.replace(/`([^`]+)`/g, '<code style="background:var(--soft);border:1px solid var(--line);border-radius:3px;padding:0 4px;font-size:12px">$1</code>');
  x = x.replace(/\*\*([^*]+)\*\*/g, "<b>$1</b>");
  return x.replace(/(^|[\s(])\*([^*\n]+)\*(?=[\s).,!?:;]|$)/g, "$1<i>$2</i>");
}

function chip(m, t) {
  const c = m.concept, nm = esc(N[c]), at = `data-c="${c}" data-t="${t.turn}"`;
  if (m.does === "uses") {
    return t.used_unknown.includes(c)
      ? `<span class="chip c-uu" ${at}>used, unknown: ${nm}</span>`
      : `<span class="chip c-uk" ${at}>used, known: ${nm}</span>`;
  }
  if (t.explained_already_known.includes(c)) return `<span class="chip c-ak" ${at}>explained, already known: ${nm}</span>`;
  if (t.explained_missing_prereq.includes(c)) return `<span class="chip c-mp" ${at}>explained, missing prereq: ${nm}</span>`;
  return `<span class="chip c-ok" ${at}>explained: ${nm}</span>`;
}

function landmarkRail() {
  const items = [{turn: 0, dot: "idle", delta: ""}].concat(T.map((t) => ({
    turn: t.turn,
    dot: t.gap ? "warn" : t.learned.length ? "ok" : "idle",
    delta: t.learned.length ? `+${t.learned.length}` : "",
  })));
  return `<nav class="marks" id="marks" title="Jump to turn">${items.map((it) =>
    `<button class="mk${it.turn === turnNow ? " on" : ""}" data-mk="${it.turn}"><span>T${it.turn}</span><span style="display:flex;align-items:center;gap:3px;font-size:10px;opacity:.85">${it.delta}<i class="dot ${it.dot}"></i></span></button>`
  ).join("")}</nav>`;
}

function overview() {
  if (!T.length) return `<div class="empty">This run has no turns yet.</div>`;
  const counts = {};
  for (const t of T) if (t.gap) counts[t.gap.concept] = (counts[t.gap.concept] || 0) + 1;
  const ranked = Object.entries(counts).sort((a, b) => b[1] - a[1]), most = ranked.length ? ranked[0][1] : 1;
  const full = T.filter((t) => !t.gap).length;
  setTimeout(() => {
    const xs = T.map((t) => t.turn), go = (x) => jumpTo(x, "Turns");
    chart(document.getElementById("k"), {
      kind: "line", xs: [0, ...xs], height: 195, onPick: go,
      series: [{name: "known concepts (K)", color: "#2563eb", values: [H.known.length, ...T.map((t) => t.known.length)]}],
    });
    chart(document.getElementById("err"), {
      kind: "stack", xs, height: 210, onPick: go,
      series: [
        {name: "explained", color: "#22c55e", values: T.map(explainedOk)},
        {name: "used, known", color: "#bbf7d0", values: T.map(usedOk)},
        {name: "used, unknown", color: "#ef4444", values: T.map((t) => t.used_unknown.length)},
        {name: "explained, missing prereq", color: "#f97316", values: T.map((t) => t.explained_missing_prereq.length)},
        {name: "explained, already known", color: "#eab308", values: T.map((t) => t.explained_already_known.length)},
      ],
    });
    chart(document.getElementById("len"), {
      kind: "line", xs, height: 175, onPick: go,
      series: [
        {name: "sentences in message", color: "#2563eb", values: T.map((t) => t.sentences.length)},
        {name: "stopped at sentence", color: "#ea580c", values: T.map((t) => t.gap ? t.gap.sentence : null)},
      ],
    });
  });
  return `<section class="panel"><h2>Concepts known (K)</h2><div class="sub">Click any turn on a chart to jump straight to that turn in the conversation.</div><div id="k" class="chart"></div></section>
    <section class="panel"><h2>Concepts per teacher message</h2><div class="sub">Green bars count concepts explained or used with known prerequisites. Red and orange bars stop reading (used, unknown or explained, missing prereq); yellow re-explains an already-known concept.</div><div id="err" class="chart"></div></section>
    <div class="grid2"><section class="panel"><h2>Message length & stopping point</h2><div class="sub">Sentences after the stopping point go unread.</div><div id="len" class="chart"></div></section>
    <section class="panel"><h2>Most frequent stopping concepts</h2><div class="sub">Read in full on ${full === 1 ? "1 turn" : full + " of " + T.length + " turns"}.</div>
    ${ranked.length ? `<div class="bars">${ranked.map(([c, k]) => `<span>${esc(N[c])}</span><div class="bar" style="width:${100 * k / most}%"></div><span class="k">${k}</span>`).join("")}</div>` : `<div class="mute">Never stopped.</div>`}</section></div>`;
}

function renderTurnCard(t) {
  const g = t.gap ? t.gap.sentence : Infinity;
  const sents = t.sentences.map((s, i) => {
    const k = i + 1;
    const chips = t.tags.filter((m) => m.sentence === k).map((m) => m.concept === "none"
      ? `<span class="chip c-miss">outside graph: ${esc(m.quote)}</span>`
      : m.does === "asks" ? `<span class="chip c-q" data-c="${m.concept}" data-t="${t.turn}">asks: ${esc(N[m.concept])}</span>`
      : m.does === "mentions" ? `<span class="chip c-men" data-c="${m.concept}" data-t="${t.turn}">mentions: ${esc(N[m.concept])}</span>`
      : m.does === "pictures" ? `<span class="chip c-ana" data-c="${m.concept}" data-t="${t.turn}">analogy: ${esc(N[m.concept])}</span>`
      : chip(m, t)).join("");
    const row = `<div class="s ${k === g ? "gap" : k > g ? "after" : ""}"><span class="n">${k}</span><div>${mdInline(s)}${chips ? `<div class="chips">${chips}</div>` : ""}</div></div>`;
    const cut = k === g && g < t.sentences.length ? `<div class="cutoff">Stopped reading here — ${t.sentences.length - g} ${t.sentences.length - g === 1 ? "sentence" : "sentences"} below went unread</div>` : "";
    return row + cut;
  }).join("");
  const statusPill = t.gap
    ? `<span class="pill warn">Stopped s${t.gap.sentence}: ${esc(N[t.gap.concept])}</span>`
    : `<span class="pill ok">Read all ${t.sentences.length} sentences</span>`;
  const kPill = `<span class="pill${t.learned.length ? " ok" : ""}">K = ${t.known.length}${t.learned.length ? " (+" + t.learned.length + ")" : ""}</span>`;
  const ans = Object.keys(t.answers).length
    ? `<div class="sub" style="margin:10px 0 0">Answered questions: ${Object.entries(t.answers).map(([c, ok]) => esc(N[c]) + (ok ? " (known)" : " (unknown)")).join(", ")}.</div>`
    : "";
  return `<article class="tcard" id="t-${t.turn}" data-turn="${t.turn}">
    <div class="thead"><span class="tnum">Turn ${t.turn}</span><span style="display:flex;gap:6px;flex-wrap:wrap">${statusPill}${kPill}</span></div>
    <div class="tbody">
      <div class="role-label">Teacher</div>
      <div class="sents">${sents}</div>
      ${ans}
      <div class="role-label" style="margin-top:14px">Student reply</div>
      <div class="reply-box">${esc(t.learner)}</div>
    </div></article>`;
}

function turnsStream() {
  const t0 = `<article class="tcard" id="t-0" data-turn="0">
    <div class="thead"><span class="tnum">Turn 0 · Opening</span><span class="pill">Starting K = ${H.known.length}</span></div>
    <div class="tbody">
      <div class="sub">Known at start: ${H.known.map((c) => `<span class="chip c-uk" data-c="${c}" data-t="0">${esc(N[c])}</span>`).join(" ")}</div>
      <div class="role-label">Student</div>
      <div class="reply-box">${esc(H.opening)}</div>
    </div></article>`;
  return `<div class="stream-wrap">${landmarkRail()}<div>${t0}${T.map(renderTurnCard).join("")}</div></div>`;
}

function sysBox(label, text) {
  return `<details class="sys-box"><summary>${esc(label)}</summary><div class="msg sys">${esc(text)}</div></details>`;
}

function teacherUserMsg(text, knownIds) {
  if (!H.settings.teacher_sees_known) return text;
  const ks = new Set(knownIds), ids = Object.keys(C).filter((c) => c !== H.goal);
  const yes = ids.filter((c) => ks.has(c)).map((c) => N[c]).join(", ");
  const no = ids.filter((c) => !ks.has(c)).map((c) => N[c]).join(", ");
  return `${text}\n\nNote (private):\n- Already known: ${yes}.\n- Still needed (not yet known): ${no}.`;
}

function teacherStream() {
  const t0 = `<article class="tcard" id="t-0" data-turn="0"><div class="thead"><span class="tnum">Turn 0 · Prompt & opening</span></div>
    <div class="tbody">${sysBox("Teacher system prompt", H.system.teacher)}<div class="role-label">Student</div><div class="msg student">${esc(teacherUserMsg(H.opening, H.known))}</div></div></article>`;
  const cards = T.map((t) => `<article class="tcard" id="t-${t.turn}" data-turn="${t.turn}">
    <div class="thead"><span class="tnum">Turn ${t.turn}</span><span class="pill">${t.sentences.length} sentences</span></div>
    <div class="tbody"><div class="role-label">Teacher</div><div class="msg">${esc(t.teacher)}</div>
    <div class="role-label" style="margin-top:12px">Student</div><div class="msg student">${esc(teacherUserMsg(t.learner, t.known))}</div></div></article>`).join("");
  return `<div class="stream-wrap">${landmarkRail()}<div>${t0}${cards}</div></div>`;
}

function studentStream() {
  if (H.settings.learner === "program") {
    return `<div class="empty">This run uses the template program learner, so there is no separate LLM student prompt. Read its replies in the Turns tab.</div>`;
  }
  const t0 = `<article class="tcard" id="t-0" data-turn="0"><div class="thead"><span class="tnum">Turn 0 · Prompt & opening</span></div>
    <div class="tbody">${sysBox("Student system prompt", H.system.learner)}<div class="role-label">Student opening</div><div class="msg student">${esc(H.opening)}</div></div></article>`;
  const cards = T.map((t) => `<article class="tcard" id="t-${t.turn}" data-turn="${t.turn}">
    <div class="thead"><span class="tnum">Turn ${t.turn}</span><span class="pill">K = ${t.known.length}</span></div>
    <div class="tbody"><div class="role-label">Input shown to student (known list, truncated message, private note)</div><div class="msg sys">${esc(t.learner_input || "")}</div>
    <div class="role-label" style="margin-top:12px">Student reply</div><div class="msg student">${esc(t.learner)}</div></div></article>`).join("");
  return `<div class="stream-wrap">${landmarkRail()}<div>${t0}${cards}</div></div>`;
}

function taggerStream() {
  const t0 = `<article class="tcard" id="t-0" data-turn="0"><div class="thead"><span class="tnum">Turn 0 · Tagger system prompt</span></div>
    <div class="tbody">${sysBox("Tagger system prompt", H.system.tagger)}<div class="sub" style="margin:0">The tagger runs as one continuous multi-turn chat across the conversation.</div></div></article>`;
  const cards = T.map((t) => `<article class="tcard" id="t-${t.turn}" data-turn="${t.turn}">
    <div class="thead"><span class="tnum">Turn ${t.turn}</span><span class="pill">${t.tags.length} tags</span></div>
    <div class="tbody"><div class="role-label">Tagger input</div><div class="msg sys">${esc(t.tagger_input)}</div>
    <div class="role-label" style="margin-top:12px">Tagger JSON output</div><div class="msg json">${esc(JSON.stringify(t.tags, null, 2))}</div></div></article>`).join("");
  return `<div class="stream-wrap">${landmarkRail()}<div>${t0}${cards}</div></div>`;
}

function tableView() {
  const rows = T.map((t) => `<tr data-turn="${t.turn}"><td>${t.turn}</td><td>${t.sentences.length}</td><td>${t.gap ? esc(N[t.gap.concept]) + " (s" + t.gap.sentence + ")" : "—"}</td><td>${explainedOk(t)}</td><td>${usedOk(t)}</td><td>${t.used_unknown.length}</td><td>${t.explained_missing_prereq.length}</td><td>${t.explained_already_known.length}</td><td>${t.known.length}</td></tr>`).join("");
  return `<section class="panel"><div class="sub">Click any row to jump to that turn in the conversation.</div>
    <table><tr><th>turn</th><th>sents</th><th>stopped at</th><th>explained</th><th>used, known</th><th>used, unknown</th><th>explained, missing prereq</th><th>explained, already known</th><th>K</th></tr>${rows}</table></section>`;
}

let cy = null, turnNow = LAST, conceptNow = null, tabNow = "Overview";
const TABS = {Overview: overview, Turns: turnsStream, Teacher: teacherStream, Student: studentStream, Tagger: taggerStream, Table: tableView};
const STREAM_TABS = new Set(["Turns", "Teacher", "Student", "Tagger"]);

function explain(c, t, known, learned) {
  const mark = (p) => known.has(p) ? `<span class="yes">✓ ${esc(N[p])}</span>` : learned.has(p) ? `<span class="new">✓ ${esc(N[p])} (this turn)</span>` : `<span class="no">✗ ${esc(N[p])}</span>`;
  const routes = C[c].routes.length ? C[c].routes.map((r) => `<div class="route">${r.map(mark).join(" &nbsp; ")}</div>`).join("") : `<div class="route">None (starting concept).</div>`;
  const outcome = (m) => m.does === "uses"
    ? (t.used_unknown.includes(c) ? "used, unknown" : "used, known")
    : (t.explained_already_known.includes(c) ? "explained, already known" : t.explained_missing_prereq.includes(c) ? "explained, missing prereq (not learned)" : "explained from known concepts (learned)");
  const tags = t ? t.tags.filter((m) => m.concept === c && (m.does === "explains" || m.does === "uses")).map((m) => `<li>Sentence ${m.sentence}: ${outcome(m)}.${m.built_from && m.built_from.length ? " Built from: " + m.built_from.map(mark).join(" &nbsp; ") : ""}</li>`).join("") : "";
  return `<h3>${esc(N[c])}</h3>${C[c].about ? `<p class="mute" style="margin:2px 0 8px">${esc(C[c].about)}</p>` : ""}
    <p style="margin:4px 0">${known.has(c) ? "Known before this turn." : learned.has(c) ? "Learned in this turn." : "Unknown before this turn."}</p>
    <p style="margin:8px 0 2px;color:var(--mute)">Graph routes before this turn:</p>${routes}
    ${tags ? `<p style="margin:8px 0 2px;color:var(--mute)">In turn ${t.turn}:</p><ul style="margin:2px 0;padding-left:18px">${tags}</ul>` : ""}`;
}

function pick(turn, concept) {
  const moved = concept !== undefined && concept !== conceptNow;
  if (turn !== undefined) turnNow = turn;
  if (concept !== undefined) conceptNow = concept;
  const t = turnOf(turnNow), known = knownBefore(turnNow), learned = new Set(t ? t.learned : []);
  paintKnown(cy, C, known, learned);
  cy.elements().removeClass("stop picked faded lit");
  if (t && t.gap) cy.getElementById(t.gap.concept).addClass("stop");
  if (conceptNow) {
    const node = cy.getElementById(conceptNow), near = neighbourhood(node);
    node.addClass("picked");
    cy.elements().not(".lane").not(near).addClass("faded");
    near.edges().addClass("lit");
    const direct = node.union(node.incomers()).union(node.incomers(".dot").incomers());
    if (moved) cy.animate({fit: {eles: direct, padding: 30}}, {duration: 220});
  }
  document.getElementById("gstatus").textContent = turnNow === 0
    ? `Turn 0 · Known: ${known.size}`
    : `Turn ${turnNow} · Before: ${known.size} · Learned: +${learned.size}`;
  document.getElementById("gdetail").innerHTML = conceptNow
    ? explain(conceptNow, t, known, learned)
    : `<p class="mute">Click any concept node or sentence chip to inspect its prerequisites.</p>`;
  document.querySelectorAll(".mk").forEach((b) => b.classList.toggle("on", +b.dataset.mk === turnNow));
}

function show(k, targetTurn) {
  tabNow = k;
  document.querySelectorAll(".tabs button").forEach((b) => b.classList.toggle("on", b.dataset.t === k));
  document.getElementById("body").innerHTML = TABS[k]();
  if (targetTurn !== undefined) {
    pick(targetTurn);
    const el = document.getElementById(`t-${targetTurn}`);
    if (el) el.scrollIntoView({behavior: "instant", block: "start"});
  } else {
    window.scrollTo({top: 0, behavior: "instant"});
  }
}

function jumpTo(n, tab) {
  if (tab && tab !== tabNow) {
    show(tab, n);
    return;
  }
  pick(n);
  const el = document.getElementById(`t-${n}`);
  if (el) el.scrollIntoView({behavior: "smooth", block: "start"});
}

const s = H.settings;
const endK = T.length ? T[T.length - 1].known.length : H.known.length;
document.getElementById("app").innerHTML = `
  <div class="crumb"><a href="/${encodeURIComponent(expName)}/">${esc(expName)}</a></div>
  <h1>${esc(runName)}</h1>
  <div class="meta">
    <span class="pill">${T.length} turns</span>
    <span class="pill">K: ${H.known.length} → ${endK}</span>
    <span class="pill ${reached ? "ok" : ""}">${reached ? "Goal reached" : "Goal not reached"}</span>
    <span>${esc(s.learner)} learner · ${esc(s.teacher_model)} · ${(H.commit || "").slice(0, 7)}</span>
  </div>
  <div class="tabs">${Object.keys(TABS).map((k) => `<button data-t="${k}">${k}</button>`).join("")}</div>
  <div id="body"></div>`;

document.querySelectorAll(".tabs button").forEach((b) => (b.onclick = () => show(b.dataset.t)));
document.getElementById("body").addEventListener("click", (e) => {
  const mk = e.target.closest(".mk");
  if (mk) { jumpTo(+mk.dataset.mk); return; }
  const c = e.target.closest(".chip[data-c]");
  if (c) { pick(+c.dataset.t, c.dataset.c); return; }
  const row = e.target.closest("tr[data-turn]");
  if (row) jumpTo(+row.dataset.turn, "Turns");
});

let ticking = false;
window.addEventListener("scroll", () => {
  if (!STREAM_TABS.has(tabNow) || ticking) return;
  ticking = true;
  requestAnimationFrame(() => {
    ticking = false;
    const cards = document.querySelectorAll("article.tcard[data-turn]");
    if (!cards.length) return;
    let active = +cards[0].dataset.turn;
    for (const card of cards) {
      if (card.getBoundingClientRect().top <= 140) active = +card.dataset.turn;
      else break;
    }
    if (active !== turnNow) {
      pick(active);
      const btn = document.querySelector(`.mk[data-mk="${active}"]`);
      if (btn) btn.scrollIntoView({block: "nearest"});
    }
  });
}, {passive: true});

cy = drawGraph(document.getElementById("cy"), G);
cy.on("tap", "node", (e) => pick(turnNow, conceptOf(e.target)));
cy.fit(undefined, 20);
show("Overview");
pick(LAST);
"""

EXPERIMENT_SCRIPT = r"""
const E = __DATA__;
const withTurns = E.runs.filter((r) => r.k.length);
if (withTurns.length) {
  const n = Math.max(...withTurns.map((r) => r.k.length)), xs = Array.from({length: n + 1}, (_, i) => i);
  const groupName = (label) => { const m = label.match(/^(.+)-\d+$/); return m ? m[1] : label; };
  const groups = [...new Set(withTurns.map((r) => groupName(r.label)))];
  const colorOf = (label) => PALETTE[groups.indexOf(groupName(label)) % PALETTE.length];
  chart(document.getElementById("k"), {
    kind: "line", xs, height: 240,
    legend: groups.map((g, i) => ({name: g, color: PALETTE[i % PALETTE.length]})),
    series: withTurns.map((r) => ({
      name: r.label,
      color: colorOf(r.label),
      values: xs.map((x) => x === 0 ? r.start : r.k[x - 1] ?? null),
    })),
  });
}
"""


def _exp_number(name: str) -> int:
    """Return the leading integer prefix of an experiment folder name, or 99 when unnumbered."""
    head = name.split("-", 1)[0]
    return int(head) if head.isdigit() else 99


def sidebar(experiments: list[dict], active: str) -> str:
    """Return the sidebar HTML: experiments < 15 collapsed by default, >= 15 and active expanded."""
    out = ['<div class="brand">Theory of Mind</div>']
    for e in experiments:
        is_exp = e["href"] == active
        has_active_run = any(r["href"] == active for r in e["runs"])
        is_open = _exp_number(e["name"]) >= 15 or is_exp or has_active_run
        open_attr = " open" if is_open else ""
        active_attr = ' data-active="1"' if (is_exp or has_active_run) else ""
        sum_cls = ' class="on"' if is_exp else ""
        runs_html = (
            "".join(
                f'<a class="run{" on" if r["href"] == active else ""}" href="{html.escape(r["href"])}">'
                f"{html.escape(r['label'])}</a>"
                for r in e["runs"]
            )
            if e["runs"]
            else '<div class="none">no runs</div>'
        )
        out.append(
            f'<details class="eg" data-exp="{html.escape(e["name"])}"{open_attr}{active_attr}>'
            f'<summary{sum_cls}><span class="chev">▸</span>'
            f'<a class="exp-link" href="{html.escape(e["href"])}">{html.escape(e["name"])}</a>'
            f'<span class="cnt">{len(e["runs"])}</span></summary>'
            f'<div class="runs">{runs_html}</div></details>'
        )
    return "".join(out)


def _page(
    title: str, side: str, main: str, script: str = "", data: dict | None = None, head: str = "", panel: str = ""
) -> str:
    """Return a full HTML page combining sidebar, main content, optional graph pane, and inline scripts."""
    if data is not None:
        script = script.replace("__DATA__", json.dumps(data).replace("</", "<\\/"))
    page = SHELL.replace("__STYLE__", STYLE).replace("__TITLE__", html.escape(title)).replace("__SIDEBAR__", side)
    page = (
        page.replace("__HEAD__", head)
        .replace("__APPCLASS__", " withgraph" if panel else "")
        .replace("__PANEL__", panel)
    )
    return page.replace("__MAIN__", main).replace("__CHARTS__", CHARTS).replace("__SCRIPT__", script)


GRAPH_HEAD = (
    '<script src="https://cdn.jsdelivr.net/npm/cytoscape@3.30.2/dist/cytoscape.min.js"></script>'
    '<script src="/graph.js"></script>'
)

GRAPH_PANEL = (
    '<aside class="graphpane"><div class="head"><h2>Knowledge graph</h2><div class="sub" id="gstatus"></div></div>'
    '<div id="cy"></div><div class="legend"><span><i style="background:#bfe8c4"></i>known before</span>'
    '<span><i style="background:#5fbf72"></i>learned in turn</span>'
    '<span><i style="background:#ffe58a"></i>learnable next</span>'
    '<span><i style="background:#fff;border:2.5px solid #eb6834"></i>stopped here</span></div>'
    '<div class="gdetail" id="gdetail"></div></aside>'
)


def run_page(side: str, lines: list[dict]) -> str:
    """Return the run page for a run's parsed turns.jsonl lines."""
    data = {"header": lines[0]["header"], "turns": lines[1:]}
    return _page("Teaching run", side, "", RUN_SCRIPT, data, GRAPH_HEAD, GRAPH_PANEL)


def experiment_page(side: str, name: str, readme: str, runs: list[dict]) -> str:
    """Return the experiment comparison page; each run is {label, href, start, k, reached}."""
    rows = "".join(
        f'<tr><td><a href="{html.escape(r["href"])}" style="font-weight:500">{html.escape(r["label"])}</a></td>'
        f"<td>{len(r['k'])}</td><td>{r['start']}</td><td>{r['k'][-1] if r['k'] else '–'}</td>"
        f"<td>{'''<span class="pill ok">yes</span>''' if r['reached'] else '''<span class="mute">no</span>'''}</td></tr>"
        for r in runs
    )
    chart = (
        '<section class="panel"><h2>Concepts known (K) across turns</h2><div id="k" class="chart"></div></section>'
        if any(r["k"] for r in runs)
        else ""
    )
    table = (
        '<section class="panel"><table><tr><th>run</th><th>turns</th><th>start K</th><th>end K</th>'
        f"<th>reached goal</th></tr>{rows}</table></section>"
        if runs
        else ""
    )
    title, _, rest = readme.partition("\n") if readme.startswith("# ") else (f"# {name}", "", readme)
    body = markdown.markdown(rest, extensions=["tables", "fenced_code"]) if rest.strip() else "<p>No README.</p>"
    reached_n = sum(1 for r in runs if r["reached"])
    meta = f'<div class="meta"><span class="pill">{len(runs)} runs</span><span class="pill">{reached_n} reached goal</span></div>'
    head = f'<div class="crumb">Experiment</div><h1>{html.escape(title[2:])}</h1>{meta if runs else ""}'
    main = f'{head}{chart}{table}<section class="panel readme">{body}</section>'
    return _page(name, side, main, EXPERIMENT_SCRIPT, {"runs": runs})
