"""Renders the viewer's pages as HTML strings: one experiment, or one run, beside a sidebar of all experiments.

The sidebar lists each experiment as a heading with its runs under it. The experiment page plots the size of K
against the turn for every run of the experiment, lists the runs, and shows the experiment's README. The run page
opens on a dashboard of that run (K, the errors and the length of the teacher's messages per turn, and which
concepts were the first gap most often), and has tabs for each turn as the scorer saw it and for each agent's
exact chain of messages. Those tabs show one turn at a time, picked on a vertical rail of turns.

Not run on its own; the viewer server imports it.
"""

import html
import json

import markdown

STYLE = r"""
:root{--ink:#111827;--mute:#6b7280;--faint:#9ca3af;--line:#e5e7eb;--soft:#f9fafb;--hover:#f3f4f6;
--teacher:#fffbeb;--learner:#eff6ff;--tagger:#f5f3ff;
--s1:#2a78d6;--s2:#eb6834;--s3:#1baf7a;--s4:#eda100;--t1:#e8f1fc;--t2:#fdece4;--t3:#e3f6ef;--ok:#ecfdf3}
*{box-sizing:border-box}
body{margin:0;background:#fff;color:var(--ink);font:14px/1.55 -apple-system,BlinkMacSystemFont,"Segoe UI",Inter,system-ui,sans-serif}
a{color:inherit;text-decoration:none}
.app{display:grid;grid-template-columns:260px 1fr;min-height:100vh}
aside{border-right:1px solid var(--line);padding:20px 12px;position:sticky;top:0;height:100vh;overflow-y:auto;background:#fff}
aside .brand{font-size:13px;font-weight:600;padding:0 8px 14px;letter-spacing:-.01em}
aside .exp{display:block;font-size:13px;font-weight:600;padding:6px 8px;border-radius:6px;margin-top:8px}
aside .run{display:block;font-size:13px;color:var(--mute);padding:4px 8px 4px 20px;border-radius:6px}
aside a:hover{background:var(--hover)}aside a.on{background:var(--hover);color:var(--ink)}
aside .none{font-size:12px;color:var(--faint);padding:2px 8px 2px 20px}
main{padding:28px 40px;max-width:1080px;min-width:0}
.crumb{font-size:12px;color:var(--mute);margin-bottom:4px}
h1{font-size:22px;font-weight:600;letter-spacing:-.02em;margin:0 0 6px}
h2{font-size:14px;font-weight:600;margin:0 0 2px}
.mute{color:var(--mute)}.meta{color:var(--mute);font-size:13px}
.tabs{display:flex;gap:22px;border-bottom:1px solid var(--line);margin:20px 0 4px;position:sticky;top:0;background:#fff;z-index:2}
.tabs button{border:0;background:none;font:inherit;color:var(--mute);padding:10px 0;cursor:pointer;border-bottom:2px solid transparent;margin-bottom:-1px}
.tabs button.on{color:var(--ink);border-bottom-color:var(--ink);font-weight:500}
main.fixed{height:100vh;display:flex;flex-direction:column;overflow:hidden}main.fixed .turnview{flex:1;min-height:0}
.turnview.one{display:grid;grid-template-columns:44px minmax(0,1fr);grid-template-rows:minmax(0,1fr);gap:12px}.one #body{overflow-y:auto;padding-right:8px}
.rail{display:none}.one .rail{display:flex;flex-direction:column;align-items:center;gap:8px;padding:16px 0 8px}
.rail b{font-size:12px;font-weight:600;font-variant-numeric:tabular-nums}.track{position:relative;flex:1;width:28px;cursor:pointer;touch-action:none}
.track::before{content:"";position:absolute;left:13px;top:0;bottom:0;width:2px;background:var(--line);border-radius:1px}
.track span{position:absolute;left:9px;width:10px;height:1px;background:#d1d5db}.track span.ten{left:5px;width:18px;background:var(--faint)}
.track i{position:absolute;left:4px;width:20px;height:6px;margin-top:-3px;border-radius:3px;background:var(--ink);pointer-events:none}
tr[data-turn]{cursor:pointer}tr[data-turn]:hover td{background:var(--hover)}
section{padding:20px 0;border-bottom:1px solid var(--line);scroll-margin-top:50px}section:last-child{border-bottom:0}
.sub{color:var(--mute);font-size:13px;margin-bottom:10px}
.msg{border-radius:8px;padding:10px 12px;margin:8px 0;white-space:pre-wrap;word-wrap:break-word;border:1px solid var(--line)}
.who{font-size:11px;font-weight:600;text-transform:uppercase;letter-spacing:.05em;color:var(--mute);margin-bottom:4px}
.teacher{background:var(--teacher)}.learner{background:var(--learner)}.tagger{background:var(--tagger)}.sys{background:var(--soft)}
.user{margin-right:80px}.assistant{margin-left:80px}
table{border-collapse:collapse;font-size:13px;width:100%}td,th{border-bottom:1px solid var(--line);padding:7px 10px;text-align:right}
th{font-weight:500;color:var(--mute)}td:first-child,th:first-child{text-align:left;padding-left:0}
.s{display:flex;gap:10px;padding:4px 6px;border-radius:6px}.s .n{color:var(--faint);min-width:22px;text-align:right;font-variant-numeric:tabular-nums}
.s.after{opacity:.4}.s.gap{box-shadow:inset 3px 0 0 var(--s2);background:var(--t2)}
.chip{display:inline-block;font-size:11.5px;border-radius:4px;padding:0 6px;margin:3px 4px 0 0;border:1px solid var(--line);color:#374151}
.c-ok{background:var(--ok)}.c-used{background:var(--soft)}.c-q{background:var(--learner)}.c-miss{border-style:dashed}.c-ana{border-color:var(--s4)}.c-men{color:var(--mute)}
.c-over{background:var(--t1);border-color:var(--s1)}.c-order{background:var(--t2);border-color:var(--s2)}.c-under{background:var(--t3);border-color:var(--s3)}
.scorer{font-size:13px;color:#374151;background:var(--soft);border-radius:8px;padding:10px 12px;margin:8px 0;white-space:pre-wrap}
details>summary{cursor:pointer;color:var(--mute);font-size:13px}
.readme{max-width:760px}.readme h1{font-size:18px;margin-top:0}.readme p,.readme li{color:#374151}
.readme table{margin:10px 0}.readme code{background:var(--soft);border:1px solid var(--line);border-radius:4px;padding:0 4px;font-size:12.5px}
.readme pre{background:var(--soft);border:1px solid var(--line);border-radius:8px;padding:10px 12px;overflow-x:auto}.readme pre code{border:0;padding:0}
.chart{position:relative}.chart svg{display:block;width:100%;overflow:visible}
.chart text{fill:var(--mute);font-size:11px}.chart .axis{stroke:#d1d5db}.chart .grid{stroke:#f0f1f3}
.chart .cross{stroke:var(--faint);stroke-dasharray:3 3}
.legend{display:flex;gap:16px;flex-wrap:wrap;font-size:12px;color:var(--mute);margin:0 0 8px}.legend i{display:inline-block;width:10px;height:10px;border-radius:3px;margin-right:6px;vertical-align:-1px}
.tip{position:absolute;pointer-events:none;background:#fff;border:1px solid var(--line);border-radius:8px;padding:7px 10px;font-size:12px;box-shadow:0 4px 14px #0000001a;white-space:nowrap;display:none;z-index:3}
.bars{display:grid;grid-template-columns:max-content 1fr 28px;gap:6px 12px;align-items:center;font-size:13px}
.bars .bar{height:10px;border-radius:0 4px 4px 0;background:var(--s1)}.bars span:last-child,.bars .k{text-align:right;color:var(--mute);font-variant-numeric:tabular-nums}
.grid2{display:grid;grid-template-columns:1fr 1fr;gap:40px}
.app.withgraph{grid-template-columns:240px minmax(0,1fr) minmax(380px,38vw)}
.graphpane{border-left:1px solid var(--line);position:sticky;top:0;height:100vh;display:flex;flex-direction:column;background:#fff}
.graphpane .head{padding:20px 16px 8px}#cy{flex:1 1 55%;min-height:260px;border-top:1px solid var(--line);border-bottom:1px solid var(--line)}
.graphpane .legend{padding:8px 16px 0}.graphpane .legend i{border:1px solid #444}
.gdetail{flex:1 1 45%;overflow-y:auto;padding:8px 16px 20px;font-size:13px}.gdetail h3{font-size:15px;margin:6px 0 2px}
.gdetail .route{margin:4px 0}.gdetail .yes{color:#15803d}.gdetail .new{color:#15803d;font-weight:600}.gdetail .no{color:#b91c1c}
.chip[data-c]{cursor:pointer}.chip[data-c]:hover{border-color:var(--ink)}
.empty{color:var(--mute);padding:60px 0}
@media (max-width:1100px){.app.withgraph{grid-template-columns:220px minmax(0,1fr)}.graphpane{grid-column:1/-1;position:static;height:90vh;border-left:0;border-top:1px solid var(--line)}}
@media (max-width:860px){.app,.app.withgraph{grid-template-columns:1fr}aside{position:static;height:auto;border-right:0;border-bottom:1px solid var(--line)}main{padding:20px 16px}.grid2{grid-template-columns:1fr;gap:0}.user{margin-right:20px}.assistant{margin-left:20px}}
"""

CHARTS = r"""
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;"}[c]));

// Draws a line chart or a stacked bar chart into el, with a crosshair and a tooltip per turn.
// spec: {kind: "line" | "stack", xs: [turn numbers], series: [{name, color, values}], height, onPick(x)}
function chart(el, spec) {
  const W = Math.max(el.clientWidth, 280), H = spec.height || 180, L = 30, R = spec.kind === "line" ? 96 : 4, T = 6, B = 22;
  const xs = spec.xs, top = (spec.kind === "stack"
    ? Math.max(1, ...xs.map((_, i) => spec.series.reduce((a, s) => a + s.values[i], 0)))
    : Math.max(1, ...spec.series.flatMap((s) => s.values.filter((v) => v != null))));
  const step = top <= 5 ? 1 : top <= 12 ? 2 : top <= 30 ? 5 : top <= 60 ? 10 : 20, ymax = Math.ceil(top / step) * step;
  const xmin = Math.min(...xs), xmax = Math.max(...xs, xmin + 1);
  const band = (W - L - R) / (xmax - xmin + 1);
  const X = (x) => spec.kind === "stack" ? L + (x - xmin) * band + band / 2 : L + (x - xmin) / (xmax - xmin) * (W - L - R);
  const Y = (v) => T + (1 - v / ymax) * (H - T - B);
  let s = "";
  for (let v = 0; v <= ymax; v += step) s += `<line class="grid" x1="${L}" x2="${W - R}" y1="${Y(v)}" y2="${Y(v)}"/><text x="${L - 8}" y="${Y(v) + 4}" text-anchor="end">${v}</text>`;
  const ticks = xmax - xmin > 20 ? 10 : 5;
  for (let x = Math.ceil(xmin / ticks) * ticks; x <= xmax; x += ticks) s += `<text x="${X(x)}" y="${H - 5}" text-anchor="middle">${x}</text>`;
  s += `<line class="axis" x1="${L}" x2="${W - R}" y1="${Y(0)}" y2="${Y(0)}"/>`;
  if (spec.kind === "line") {
    for (const se of spec.series) {
      const pts = xs.map((x, i) => [x, se.values[i]]).filter((p) => p[1] != null);
      s += `<polyline fill="none" stroke="${se.color}" stroke-width="2" stroke-linejoin="round" points="${pts.map(([x, v]) => `${X(x)},${Y(v)}`).join(" ")}"/>`;
      if (pts.length) { const [x, v] = pts[pts.length - 1]; s += `<circle cx="${X(x)}" cy="${Y(v)}" r="4" fill="${se.color}" stroke="#fff" stroke-width="2"/><text x="${X(x) + 8}" y="${Y(v) + 4}" style="fill:var(--ink)">${spec.series.length > 1 ? v : esc(se.name) + " " + v}</text>`; }
    }
  } else {
    const bw = Math.max(1, band - 2);
    xs.forEach((x, i) => {
      let base = 0;
      spec.series.forEach((se) => {
        const v = se.values[i]; if (!v) return;
        const y0 = Y(base), y1 = Y(base + v);
        s += `<rect x="${X(x) - bw / 2}" y="${y1}" width="${bw}" height="${Math.max(0, y0 - y1 - 2)}" rx="${Math.min(3, bw / 3)}" fill="${se.color}"/>`;
        base += v;
      });
    });
  }
  s += `<line class="cross" x1="0" x2="0" y1="${T}" y2="${Y(0)}" style="display:none"/><rect x="${L}" y="${T}" width="${W - L - R}" height="${H - T - B}" fill="transparent"/>`;
  el.innerHTML = `${spec.series.length > 1 ? `<div class="legend">${spec.series.map((se) => `<span><i style="background:${se.color}"></i>${esc(se.name)}</span>`).join("")}</div>` : ""}<svg viewBox="0 0 ${W} ${H}" height="${H}">${s}</svg><div class="tip"></div>`;
  const svg = el.querySelector("svg"), tip = el.querySelector(".tip"), cross = svg.querySelector(".cross");
  const pick = (ev) => {
    const r = svg.getBoundingClientRect(), px = (ev.clientX - r.left) * W / r.width;
    let best = 0; xs.forEach((x, i) => { if (Math.abs(X(x) - px) < Math.abs(X(xs[best]) - px)) best = i; });
    return best;
  };
  svg.addEventListener("mousemove", (ev) => {
    const i = pick(ev), x = X(xs[i]);
    cross.setAttribute("x1", x); cross.setAttribute("x2", x); cross.style.display = "";
    tip.innerHTML = `<b>Turn ${xs[i]}</b>` + spec.series.map((se) => `<div><i style="display:inline-block;width:8px;height:8px;border-radius:2px;background:${se.color};margin-right:6px"></i>${esc(se.name)}: ${se.values[i] ?? "–"}</div>`).join("");
    const box = el.getBoundingClientRect();
    tip.style.display = "block"; tip.style.top = (ev.clientY - box.top + 14) + "px";
    tip.style.left = Math.min(ev.clientX - box.left + 14, el.clientWidth - tip.offsetWidth) + "px";
  });
  svg.addEventListener("mouseleave", () => { tip.style.display = "none"; cross.style.display = "none"; });
  if (spec.onPick) { svg.style.cursor = "pointer"; svg.addEventListener("click", (ev) => spec.onPick(xs[pick(ev)])); }
}
const SERIES = ["var(--s1)", "var(--s2)", "var(--s3)", "var(--s4)"];
"""

SHELL = r"""<!doctype html>
<html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>__TITLE__</title><style>__STYLE__</style>__HEAD__</head><body><div class="app__APPCLASS__">
<aside>__SIDEBAR__</aside><script>
// Keeps the sidebar scrolled where it was when a click loads another page.
(() => {
  const side = document.querySelector("aside");
  try { side.scrollTop = +sessionStorage.getItem("sidebar-scroll") || 0; } catch {}
  addEventListener("pagehide", () => { try { sessionStorage.setItem("sidebar-scroll", side.scrollTop); } catch {} });
})();
</script><main id="app">__MAIN__</main>__PANEL__</div>
<script>__CHARTS__
__SCRIPT__</script></body></html>
"""

RUN_SCRIPT = r"""
const RUN = __DATA__;
const H = RUN.header, T = RUN.turns, N = H.names;
const msg = (cls, side, who, text) => `<div class="msg ${cls} ${side}"><div class="who">${who}</div>${esc(text)}</div>`;
const sys = (text) => `<section><details><summary>System prompt</summary><div class="msg sys">${esc(text)}</div></details></section>`;

function chip(m, t) {
  const c = m.concept, nm = N[c], at = `data-c="${c}" data-t="${t.turn}"`;
  if (m.does === "uses") return t.overestimates.includes(c) ? `<span class="chip c-over" ${at}>overestimate: ${nm}</span>` : `<span class="chip c-used" ${at}>used, known: ${nm}</span>`;
  if (t.underestimates.includes(c)) return `<span class="chip c-under" ${at}>underestimate: ${nm}</span>`;
  if (t.order_errors.includes(c)) return `<span class="chip c-order" ${at}>order error: ${nm}</span>`;
  return `<span class="chip c-ok" ${at}>explained: ${nm}</span>`;
}

const uniq = (t, fn) => new Set(t.tags.filter((m) => m.concept !== "none" && fn(m)).map((m) => m.concept)).size;
const explainedOk = (t) => uniq(t, (m) => m.does === "explains" && !t.underestimates.includes(m.concept) && !t.order_errors.includes(m.concept));
const usedOk = (t) => uniq(t, (m) => m.does === "uses" && !t.overestimates.includes(m.concept));

function dashboard() {
  if (!T.length) return `<div class="empty">This run has no turns yet.</div>`;
  const counts = {};
  for (const t of T) if (t.gap) counts[t.gap.concept] = (counts[t.gap.concept] || 0) + 1;
  const ranked = Object.entries(counts).sort((a, b) => b[1] - a[1]), most = ranked.length ? ranked[0][1] : 1;
  const none = T.filter((t) => !t.gap).length;
  setTimeout(() => {
    const xs = T.map((t) => t.turn), go = (x) => { show("Turns"); turn(x); };
    chart(document.getElementById("k"), {kind: "line", xs: [0, ...xs], height: 200, onPick: go, series: [{name: "known", color: SERIES[0], values: [H.known.length, ...T.map((t) => t.known.length)]}]});
    chart(document.getElementById("err"), {kind: "stack", xs, onPick: go, series: [
      {name: "explained", color: "#5fbf72", values: T.map(explainedOk)},
      {name: "used, known", color: "#bfe8c4", values: T.map(usedOk)},
      {name: "overestimates", color: SERIES[0], values: T.map((t) => t.overestimates.length)},
      {name: "order errors", color: SERIES[1], values: T.map((t) => t.order_errors.length)},
      {name: "underestimates", color: SERIES[3], values: T.map((t) => t.underestimates.length)}]});
    chart(document.getElementById("len"), {kind: "line", xs, height: 170, onPick: go, series: [
      {name: "sentences in the message", color: SERIES[0], values: T.map((t) => t.sentences.length)},
      {name: "sentence where the learner stopped", color: SERIES[1], values: T.map((t) => t.gap ? t.gap.sentence : null)}]});
  });
  return `<section><h2>Concepts the learner knows</h2><div class="sub">Turn 0 is the learner's opening question. Click a turn to read it.</div><div id="k" class="chart"></div></section>
    <section><h2>Concepts in each teacher message</h2><div class="sub">Explained and used-known are concepts the learner had the prerequisites for. Overestimates use an unknown concept, order errors explain from an unknown concept (both stop reading), and underestimates re-explain a known concept.</div><div id="err" class="chart"></div></section>
    <div class="grid2"><section><h2>Length of each teacher message</h2><div class="sub">The learner stops reading at the first overestimate or order error.</div><div id="len" class="chart"></div></section>
    <section><h2>Where the learner stopped</h2><div class="sub">Each bar counts the turns on which the learner stopped at that concept. The learner read the whole message on ${none === 1 ? "1 turn" : none + " turns"}.</div>
    <div class="bars">${ranked.map(([c, k]) => `<span>${esc(N[c])}</span><div class="bar" style="width:${100 * k / most}%"></div><span class="k">${k}</span>`).join("")}</div></section></div>`;
}

function turns(n) {
  if (n === 0) return `<section><h2>Turn 0</h2><div class="sub">The learner opens the chat knowing ${H.known.length} concepts: ${H.known.map((c) => N[c]).join(", ")}.</div>${msg("learner", "user", "Learner", H.opening)}</section>`;
  const t = turnOf(n), g = t.gap ? t.gap.sentence : Infinity;
  const sents = t.sentences.map((s, i) => {
    const k = i + 1, chips = t.tags.filter((m) => m.sentence === k).map((m) => m.concept === "none"
      ? `<span class="chip c-miss">not in the graph: ${esc(m.quote)}</span>`
      : m.does === "asks" ? `<span class="chip c-q" data-c="${m.concept}" data-t="${t.turn}">asks if known: ${N[m.concept]}</span>`
      : m.does === "mentions" ? `<span class="chip c-men" data-c="${m.concept}" data-t="${t.turn}">mentions: ${N[m.concept]}</span>`
      : m.does === "pictures" ? `<span class="chip c-ana" data-c="${m.concept}" data-t="${t.turn}">analogy for ${N[m.concept]}</span>`
      : chip(m, t)).join("");
    return `<div class="s ${k === g ? "gap" : k > g ? "after" : ""}"><span class="n">${k}</span><div>${esc(s)}<div>${chips}</div></div></div>`;
  }).join("");
  const L = (xs) => xs.map((c) => N[c]).join(", ") || "none";
  const gap = t.gap ? `The learner stopped at sentence ${t.gap.sentence}, at ${N[t.gap.concept]}${t.gap.missing ? ", lacking " + L(t.gap.missing) : ""}.` : "The learner read the whole message.";
  return `<section><h2>Turn ${t.turn}</h2>
    <div class="who" style="margin-top:10px">Teacher, with the tagger's tags</div>${sents}
    <div class="scorer">${gap}
Overestimates: ${L(t.overestimates)}.
Order errors: ${L(t.order_errors)}.
Underestimates: ${L(t.underestimates)}.
Learned: ${L(t.learned)}. The learner now knows ${t.known.length} concepts.${Object.keys(t.answers).length ? "\nAnswers to the teacher's questions: " + Object.entries(t.answers).map(([c, k]) => N[c] + (k ? " known" : " not known")).join(", ") + "." : ""}</div>
    ${msg("learner", "user", "Learner", t.learner)}</section>`;
}

// The agent tabs show turn 0 as the system prompt and the opening, and each later turn as that agent's input and output.
function teacher(n) {
  if (n === 0) return sys(H.system.teacher) + msg("learner", "user", "user: the learner", H.opening);
  const t = turnOf(n);
  return msg("teacher", "assistant", `assistant: the teacher, turn ${n}`, t.teacher) + msg("learner", "user", "user: the learner", t.learner);
}

function learner(n) {
  if (H.settings.learner === "program") return `<div class="empty">This learner is a program that replies from templates, so it has no messages of its own. Its replies are in the Turns tab.</div>`;
  if (n === 0) return sys(H.system.learner) + msg("sys", "user", "user", "(You open the chat.)") + msg("learner", "assistant", "assistant: the learner", H.opening);
  const t = turnOf(n);
  return msg("sys", "user", `user: what the learner knows, the teacher's message and the note, turn ${n}`, t.learner_input) + msg("learner", "assistant", "assistant: the learner", t.learner);
}

function tagger(n) {
  if (n === 0) return sys(H.system.tagger) + `<div class="sub">The tagger is one chat: each turn adds the student's words and the teacher's message, and the tagger answers with its tags.</div>`;
  const t = turnOf(n);
  return `${t.tagger_context ? `<details><summary>user: the conversation so far, for context only</summary>${msg("sys", "user", "", t.tagger_context)}</details>` : ""}${msg("sys", "user", `user, turn ${n}`, t.tagger_input)}${msg("tagger", "assistant", "assistant: the tagger", JSON.stringify(t.tags, null, 2))}`;
}

function table() {
  const rows = T.map((t) => `<tr data-turn="${t.turn}"><td>${t.turn}</td><td>${t.sentences.length}</td><td>${t.gap ? N[t.gap.concept] : "read it all"}</td><td>${explainedOk(t)}</td><td>${usedOk(t)}</td><td>${t.overestimates.length}</td><td>${t.order_errors.length}</td><td>${t.underestimates.length}</td><td>${t.known.length}</td></tr>`).join("");
  return `<section><div class="sub">Click a turn to read it.</div><table><tr><th>turn</th><th>sentences</th><th>stopped at</th><th>explained</th><th>used, known</th><th>overestimates</th><th>order errors</th><th>underestimates</th><th>concepts known</th></tr>${rows}</table></section>`;
}

// The graph panel shows what the learner knew before the chosen turn, and why a chosen concept was learnable or not.
const G = H.graph, C = G.concepts;
let cy = null, turnNow = 0, conceptNow = null;
const turnOf = (n) => T.find((t) => t.turn === n);
const knownBefore = (n) => new Set(n <= 1 || !turnOf(n - 1) ? H.known : turnOf(n - 1).known);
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
    if (moved) cy.animate({fit: {eles: direct, padding: 30}}, {duration: 250});
  }
  document.getElementById("gstatus").textContent = turnNow === 0
    ? `Turn 0. The learner knows ${known.size} concepts.`
    : `Turn ${turnNow}. Before it, the learner knew ${known.size} concepts; it learned ${learned.size} in this turn.`;
  document.getElementById("gdetail").innerHTML = conceptNow ? explain(conceptNow, t, known, learned) : `<p class="mute">Click a concept, here or in a turn, to see whether the learner could learn it.</p>`;
}

function explain(c, t, known, learned) {
  const mark = (p) => known.has(p) ? `<span class="yes">✓ ${esc(N[p])}</span>` : learned.has(p) ? `<span class="new">✓ ${esc(N[p])} (this turn)</span>` : `<span class="no">✗ ${esc(N[p])}</span>`;
  const routes = C[c].routes.length ? C[c].routes.map((r) => `<div class="route">${r.map(mark).join(" &nbsp; ")}</div>`).join("") : `<div class="route">None: it is a starting concept.</div>`;
  const outcome = (m) => m.does === "uses"
    ? (t.overestimates.includes(c) ? "used without being explained, and not known: an overestimate" : "used, and already known or explained earlier in the message")
    : (t.underestimates.includes(c) ? "explained, but already known: an underestimate" : t.order_errors.includes(c) ? "explained, but from concepts the learner did not know yet: an order error, so the learner did not learn it" : "explained from concepts the learner knew, so learned");
  const tags = t ? t.tags.filter((m) => m.concept === c && (m.does === "explains" || m.does === "uses")).map((m) => `<li>Sentence ${m.sentence}: ${outcome(m)}.${m.built_from && m.built_from.length ? " Built from: " + m.built_from.map(mark).join(" &nbsp; ") : ""}</li>`).join("") : "";
  return `<h3>${esc(N[c])}</h3><p class="mute">${esc(C[c].about)}</p>
    <p>${known.has(c) ? "The learner knew it before this turn." : learned.has(c) ? "The learner learned it in this turn." : "The learner did not know it before this turn."}</p>
    <p>The graph's usual ingredients, before this turn:</p>${routes}
    ${tags ? `<p>In this turn:</p><ul>${tags}</ul>` : ""}`;
}

const TABS = {Dashboard: dashboard, Turns: turns, Teacher: teacher, Learner: learner, Tagger: tagger, Table: table};
const ONE_TURN = new Set(["Turns", "Teacher", "Learner", "Tagger"]), LAST = T.length ? T[T.length - 1].turn : 0;
const s = H.settings, reached = T.length && T[T.length - 1].known.includes(H.goal);
let tabNow = "Dashboard";
document.getElementById("app").innerHTML = `<div class="crumb">${esc((H.name || "").split(" / ")[0])}</div><h1>${esc(H.label || (H.name || "").split(" / ").pop())}</h1>
  <div class="meta">${T.length} turns. The learner ${reached ? "reached" : "did not reach"} the goal. The teacher is ${s.teacher_model}${s.learner === "llm" ? ", and the learner and tagger are " : ", and the tagger is "}${s.model}. Code: ${esc((H.commit || "not recorded").slice(0, 7))}${(H.commit || "").includes("+") ? ", with uncommitted changes" : ""}.</div>
  <div class="tabs">${Object.keys(TABS).map((k) => `<button data-t="${k}">${k}</button>`).join("")}</div>
  <div class="turnview"><div class="rail"><b id="jumpn">0</b><div class="track" id="track">${Array.from({length: LAST + 1}, (_, i) => `<span class="${i % 10 ? "" : "ten"}" style="top:${100 * i / Math.max(LAST, 1)}%"></span>`).join("")}<i id="thumb"></i></div></div><div id="body"></div></div>`;
// Shows a tab. A one-turn tab fills the window and scrolls only its text, so the rail stays still.
function show(k) {
  tabNow = k;
  document.querySelectorAll(".tabs button").forEach((b) => b.classList.toggle("on", b.dataset.t === k));
  document.getElementById("app").classList.toggle("fixed", ONE_TURN.has(k));
  document.querySelector(".turnview").classList.toggle("one", ONE_TURN.has(k));
  const body = document.getElementById("body");
  body.innerHTML = TABS[k](turnNow);
  body.scrollTop = 0;
}
// Moves to turn n: the rail, the graph panel and the open tab all show it.
function turn(n) {
  n = Math.max(0, Math.min(LAST, n));
  document.getElementById("thumb").style.top = 100 * n / Math.max(LAST, 1) + "%";
  document.getElementById("jumpn").textContent = n;
  pick(n);
  if (ONE_TURN.has(tabNow)) show(tabNow);
}
// The rail picks a turn by click, drag, wheel (one turn per step) or the up and down keys.
const track = document.getElementById("track");
const fromY = (e) => { const r = track.getBoundingClientRect(); return Math.round((e.clientY - r.top) / r.height * LAST); };
track.addEventListener("pointerdown", (e) => { track.setPointerCapture(e.pointerId); turn(fromY(e)); });
let lastStep = 0;
document.querySelector(".rail").addEventListener("wheel", (e) => {
  e.preventDefault();
  if (!e.deltaY || e.timeStamp - lastStep < 100) return;
  lastStep = e.timeStamp;
  turn(turnNow + Math.sign(e.deltaY));
}, {passive: false});
track.addEventListener("pointermove", (e) => { if (track.hasPointerCapture(e.pointerId) && fromY(e) !== turnNow) turn(fromY(e)); });
document.addEventListener("keydown", (e) => {
  if (!ONE_TURN.has(tabNow)) return;
  if (e.key === "ArrowUp") { e.preventDefault(); turn(turnNow - 1); }
  if (e.key === "ArrowDown") { e.preventDefault(); turn(turnNow + 1); }
});
document.querySelectorAll(".tabs button").forEach((b) => (b.onclick = () => show(b.dataset.t)));
document.getElementById("body").addEventListener("click", (e) => {
  const c = e.target.closest(".chip[data-c]"), row = e.target.closest("tr[data-turn]");
  if (c) pick(+c.dataset.t, c.dataset.c);
  if (row) { show("Turns"); turn(+row.dataset.turn); }
});
cy = drawGraph(document.getElementById("cy"), G);
cy.on("tap", "node", (e) => pick(turnNow, conceptOf(e.target)));
cy.fit(undefined, 20);
show("Dashboard");
turn(LAST);
"""

EXPERIMENT_SCRIPT = r"""
const E = __DATA__;
const withTurns = E.runs.filter((r) => r.k.length);
if (withTurns.length) {
  const n = Math.max(...withTurns.map((r) => r.k.length)), xs = Array.from({length: n + 1}, (_, i) => i);
  chart(document.getElementById("k"), {kind: "line", xs, height: 260, series: withTurns.slice(0, 4).map((r, i) => ({name: r.label, color: SERIES[i], values: xs.map((x) => x === 0 ? r.start : r.k[x - 1] ?? null)}))});
}
"""


def sidebar(experiments: list[dict], active: str) -> str:
    """Return the sidebar: each experiment as a heading with its runs under it, the active path highlighted.

    Each experiment is {name, href, runs: [{label, href}]}.
    """
    out = ['<div class="brand">Teaching experiments</div>']
    for e in experiments:
        on = " on" if e["href"] == active else ""
        out.append(f'<a class="exp{on}" href="{html.escape(e["href"])}">{html.escape(e["name"])}</a>')
        for r in e["runs"]:
            on = " on" if r["href"] == active else ""
            out.append(f'<a class="run{on}" href="{html.escape(r["href"])}">{html.escape(r["label"])}</a>')
        if not e["runs"]:
            out.append('<div class="none">no runs</div>')
    return "".join(out)


def _page(
    title: str, side: str, main: str, script: str = "", data: dict | None = None, head: str = "", panel: str = ""
) -> str:
    """Return a full page: the sidebar, the main content, an optional right panel, and the page's scripts and data."""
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

GRAPH_PANEL = """<aside class="graphpane"><div class="head"><h2>Knowledge graph</h2><div class="sub" id="gstatus"></div></div>
<div id="cy"></div><div class="legend"><span><i style="background:#bfe8c4"></i>known before the turn</span>
<span><i style="background:#5fbf72"></i>learned in the turn</span><span><i style="background:#ffe58a"></i>learnable in the turn</span>
<span><i style="background:#fff;border:3px solid #eb6834"></i>where the learner stopped</span></div><div class="gdetail" id="gdetail"></div></aside>"""


def run_page(side: str, lines: list[dict]) -> str:
    """Return the run page for a run's parsed turns.jsonl lines, whose header must hold the run's concept graph."""
    data = {"header": lines[0]["header"], "turns": lines[1:]}
    return _page("Teaching run", side, "", RUN_SCRIPT, data, GRAPH_HEAD, GRAPH_PANEL)


def experiment_page(side: str, name: str, readme: str, runs: list[dict]) -> str:
    """Return the experiment page; each run is {label, href, start, k: [concepts known after each turn], reached}."""
    rows = "".join(
        f'<tr><td><a href="{html.escape(r["href"])}">{html.escape(r["label"])}</a></td>'
        f"<td>{len(r['k'])}</td><td>{r['start']}</td><td>{r['k'][-1] if r['k'] else '–'}</td>"
        f"<td>{'yes' if r['reached'] else 'no'}</td></tr>"
        for r in runs
    )
    chart = (
        '<section><h2>Concepts the learner knows</h2><div id="k" class="chart"></div></section>'
        if any(r["k"] for r in runs)
        else ""
    )
    table = (
        "<section><table><tr><th>run</th><th>turns</th><th>known at the start</th><th>known at the end</th>"
        f"<th>reached the goal</th></tr>{rows}</table></section>"
        if runs
        else ""
    )
    title, _, rest = readme.partition("\n") if readme.startswith("# ") else (f"# {name}", "", readme)
    body = markdown.markdown(rest, extensions=["tables", "fenced_code"]) if rest.strip() else "<p>No README.</p>"
    head = f'<div class="crumb">{html.escape(name)}</div><h1>{html.escape(title[2:])}</h1>'
    main = f'{head}{chart}{table}<section class="readme">{body}</section>'
    return _page(name, side, main, EXPERIMENT_SCRIPT, {"runs": runs})
