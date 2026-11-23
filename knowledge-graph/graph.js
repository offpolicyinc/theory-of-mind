/*
Draws a concept graph with Cytoscape, for the concept-graph viewer and the teaching-run viewer.

Each topic is drawn as a row, and each concept sits as far right as its depth: the number of steps of prerequisites
before it. A concept with one route gets arrows straight from its prerequisites. A concept with several routes gets
one small dot per route, so that the arrows into each dot are the ingredients needed together. Load Cytoscape before
this file, then call drawGraph.
*/

const COLOURS = { known: "#bfe8c4", learned: "#5fbf72", frontier: "#ffe58a", unknown: "#ffffff" };
const DEPTH_W = 215, CELL_H = 62, BOX_W = 155, BOX_H = 46;

/** Returns true when every concept in the route is in the known set. */
function routeOpen(route, known) {
  return route.every((id) => known.has(id));
}

/** Returns "known", "frontier" (some route is fully known) or "unknown" for one concept. */
function stateOf(id, concepts, known) {
  if (known.has(id)) return "known";
  return concepts[id].routes.some((r) => routeOpen(r, known)) ? "frontier" : "unknown";
}

/** Returns each concept's depth: 0 for a concept that needs nothing, else 1 more than its shallowest route. */
function depths(concepts) {
  const d = {};
  const depth = (id) => {
    if (!(id in d)) {
      const routes = concepts[id].routes.map((r) => (r.length ? Math.max(...r.map(depth)) + 1 : 0));
      d[id] = routes.length ? Math.min(...routes) : 0;
    }
    return d[id];
  };
  Object.keys(concepts).forEach(depth);
  return d;
}

/** Returns the position of every concept, and one band per topic, laid out as topic rows and depth columns. */
function layout(concepts, topics) {
  const d = depths(concepts);
  const maxDepth = Math.max(...Object.values(d));
  const pos = {}, lanes = [];
  let top = 0;
  for (const [topic, title] of Object.entries(topics)) {
    const cols = {};
    for (const id of Object.keys(concepts)) if (concepts[id].topic === topic) (cols[d[id]] ||= []).push(id);
    if (!Object.keys(cols).length) continue;
    const height = Math.max(...Object.values(cols).map((c) => c.length)) * CELL_H + 20;
    for (const [depth, ids] of Object.entries(cols)) {
      const start = top + (height - ids.length * CELL_H) / 2;
      ids.forEach((id, i) => (pos[id] = { x: depth * DEPTH_W, y: start + (i + 0.5) * CELL_H }));
    }
    lanes.push({ topic, title, y: top + height / 2, height: height - 8 });
    top += height;
  }
  const left = -BOX_W / 2 - 60, right = maxDepth * DEPTH_W + BOX_W / 2 + 20;
  for (const l of lanes) Object.assign(l, { x: (left + right) / 2, width: right - left });
  return { pos, lanes };
}

/** Returns the Cytoscape elements: topic rows, concept nodes, one dot per route of a concept with several, and arrows. */
function elementsOf(concepts, topics) {
  const { pos, lanes } = layout(concepts, topics);
  const els = lanes.map((l, i) => ({
    data: { id: `lane:${l.topic}`, label: l.title, w: l.width, h: l.height },
    position: { x: l.x, y: l.y },
    classes: i % 2 ? "lane odd" : "lane",
  }));
  for (const [id, c] of Object.entries(concepts)) {
    els.push({ data: { id, label: c.name }, position: pos[id], classes: "concept" });
    const many = c.routes.length > 1;
    c.routes.forEach((route, i) => {
      const target = many ? `${id}#${i}` : id;
      if (many) {
        const y = pos[id].y + (i - (c.routes.length - 1) / 2) * 20;
        els.push({ data: { id: target, route, concept: id }, position: { x: pos[id].x - BOX_W / 2 - 28, y }, classes: "dot" });
        els.push({ data: { id: `${target}>`, source: target, target: id }, classes: "short" });
      }
      for (const p of route) els.push({ data: { id: `${p}>${target}`, source: p, target } });
    });
  }
  return els;
}

/** Returns a concept with everything it builds on: all its prerequisites, theirs, and the arrows between them. */
function neighbourhood(node) {
  return node.union(node.predecessors());
}

/** Returns the concept a node stands for: the node itself, or the concept a route dot belongs to. */
function conceptOf(node) {
  return node.hasClass("dot") ? node.data("concept") : node.id();
}

/** Colours every concept and route dot from a known set; concepts in `learned` get the darker green. */
function paintKnown(cy, concepts, known, learned = new Set()) {
  cy.batch(() => {
    cy.nodes(".dot").forEach((n) => n.data("colour", routeOpen(n.data("route"), known) ? "#2e9e48" : "#ffffff"));
    cy.nodes(".concept").forEach((n) => {
      const id = n.id();
      n.data("colour", learned.has(id) ? COLOURS.learned : COLOURS[stateOf(id, concepts, known)]);
    });
  });
}

/** Draws the graph into the container and returns the Cytoscape instance. */
function drawGraph(container, graph) {
  return cytoscape({
    container,
    elements: elementsOf(graph.concepts, graph.topics),
    layout: { name: "preset", padding: 20 },
    autoungrabify: true,
    wheelSensitivity: 0.15,
    style: [
      { selector: "*", style: { "z-index-compare": "manual" } },
      {
        selector: "node.lane",
        style: {
          shape: "rectangle", width: "data(w)", height: "data(h)", "background-color": "#f4f6fa",
          "border-width": 0, label: "data(label)", "text-valign": "center", "text-halign": "left", "text-margin-x": -12,
          "font-size": 20, "font-weight": "bold", color: "#667", events: "no", "z-index": 0,
        },
      },
      { selector: "node.lane.odd", style: { "background-color": "#fafbfd" } },
      {
        selector: "node.concept",
        style: {
          shape: "round-rectangle", label: "data(label)", "text-wrap": "wrap", "text-max-width": BOX_W - 12,
          "text-valign": "center", "font-size": 14, width: BOX_W, height: BOX_H,
          "background-color": "data(colour)", "border-width": 1.5, "border-color": "#444", "z-index": 2,
        },
      },
      {
        selector: "node.dot",
        style: { shape: "ellipse", width: 12, height: 12, "background-color": "data(colour)", "border-width": 1.5, "border-color": "#444", "z-index": 2 },
      },
      {
        selector: "edge",
        style: {
          width: 1, "line-color": "#b4b8c1", "target-arrow-color": "#b4b8c1", "target-arrow-shape": "triangle",
          "arrow-scale": 0.6, "curve-style": "taxi", "taxi-direction": "rightward", "taxi-turn": 24, "z-index": 1,
        },
      },
      { selector: "edge.short", style: { "curve-style": "straight" } },
      { selector: "node.concept.stop", style: { "border-width": 5, "border-color": "#eb6834" } },
      { selector: "node.concept.picked", style: { "border-width": 5, "border-color": "#111" } },
      { selector: ".faded", style: { opacity: 0.2 } },
      { selector: "edge.lit", style: { width: 2.2, "line-color": "#333", "target-arrow-color": "#333", "z-index": 3 } },
    ],
  });
}
