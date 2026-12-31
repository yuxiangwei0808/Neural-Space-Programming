(() => {
const $ = id => document.getElementById(id), INK = "#17222f", SOFT = "#667483", ORIG = "#2a55a0", EDIT = "#0d9373", RED = "#b8412b";
const {HOLD, END, HEAD, radiusAt} = NSP, FRAMES = 1280, FONT = "Inter, system-ui, sans-serif";
const el = (tag, props = {}, ...kids) => { const e = Object.assign(document.createElement(tag), props); e.append(...kids); return e; };
const calm = matchMedia("(prefers-reduced-motion: reduce)").matches;

/* ---------- results ---------- */
const RESULTS = [
  ["Odor learning", [["NSP, GPT", "gpt", 89.0, "14 of 16", "none"], ["NSP, Gemini", "gem", 100, "16 of 16", "none"], ["Trained network", "base", 42.4, "0 of 16", "34.6M"]]],
  ["2D navigation", [["NSP, GPT", "gpt", 97.3, "19 of 30", "1,013"], ["NSP, Gemini", "gem", 97.0, "6 of 10", "600"], ["Trained network", "base", 0, "0 of 30", "1.4M"]]],
  ["Six-legged walking", [["NSP, GPT", "gpt", 75.3, "8 of 20", "624"], ["NSP, Gemini", "gem", 30.0, "2 of 10", "680"], ["Trained network", "base", 11.0, "0 of 15", "468M control steps"]]]];
$("table").append(el("tr", {}, ...["Task", "Network", "Task accuracy", "Passed every test", "Simulations used to build it"].map(t => el("th", {textContent: t}))));
for (const [task, rows] of RESULTS) {
  const bars = el("div");
  for (const [who, cls, acc, full, sims] of rows) {
    const bar = el("i", {className: cls}); bar.style.width = `calc((100% - 62px) * ${acc / 100})`;
    bars.append(el("div", {className: "bar", tabIndex: 0}, bar, el("span", {textContent: acc.toFixed(1) + "%"}),
      el("span", {className: "tip"}, who, el("br"), `Passed every test: ${full}`, el("br"), `Simulations per network: ${sims}`)));
    $("table").append(el("tr", {}, ...[task, who, acc.toFixed(1) + "%", full, sims].map(t => el("td", {textContent: t}))));
  }
  $("bars").append(el("div", {className: "group"}, el("h4", {textContent: task}), bars));
}
for (const b of document.querySelectorAll(".copy")) b.onclick = async () => {
  await navigator.clipboard.writeText(b.nextElementSibling.textContent); b.textContent = "Copied"; setTimeout(() => b.textContent = "Copy", 1400);
};
for (const v of document.querySelectorAll("video")) {
  if (calm) { v.removeAttribute("autoplay"); v.pause(); continue; }
  if ("auto" in v.dataset) new IntersectionObserver(([e]) => e.isIntersecting ? v.play().catch(() => {}) : v.pause(), {threshold: .35}).observe(v);
}

/* ---------- drawing helpers ---------- */
function canvas(id, draw) {
  const c = $(id), g = c.getContext("2d"), o = {w: 0, h: 0, g};
  new ResizeObserver(() => {
    const r = devicePixelRatio || 1; o.w = c.clientWidth; o.h = c.clientHeight; c.width = o.w * r; c.height = o.h * r; g.setTransform(r, 0, 0, r, 0, 0);
    o.cache = null; draw(o);
  }).observe(c);
  return o;
}
const line = (g, pts, color, width, dash = []) => {
  g.beginPath(); pts.forEach(([x, y], i) => i ? g.lineTo(x, y) : g.moveTo(x, y));
  g.strokeStyle = color; g.lineWidth = width; g.setLineDash(dash); g.stroke(); g.setLineDash([]);
};
const text = (g, s, x, y, color = SOFT, align = "left", font = "500 13px") => {
  g.font = `${font} ${FONT}`; g.textAlign = align; g.textBaseline = "middle";
  g.lineJoin = "round"; g.lineWidth = 4; g.strokeStyle = "rgba(255,255,255,.85)"; g.strokeText(s, x, y); g.fillStyle = color; g.fillText(s, x, y);
};
const mix = (a, b, t) => { const h = (s, i) => parseInt(s.slice(i, i + 2), 16); return `rgb(${[1, 3, 5].map(i => Math.round(h(a, i) + (h(b, i) - h(a, i)) * t))})`; };

/* ---------- network layout: sensors, interneurons by distance from them, muscles ---------- */
const SENSES = [["Cue", ["cue"]], ["Front touch", ["ant_touch"]], ["Back touch", ["post_touch"]], ["Nose", ["salt"]]];
const MUSCLES = [["Forward", ["motor_fwd"]], ["Backward", ["motor_bwd"]], ["Turn", ["motor_dorsal", "motor_ventral"]]];
function layout(pack, D) {
  const out = {}, near = {}, link = (a, b) => ((near[a] ||= []).push(b), (out[a] ||= []));
  for (const [a, b] of pack.chem) { link(a, b); link(b, a); out[a].push(b); }
  for (const [a, b] of pack.gap) { link(a, b); link(b, a); out[a].push(b); out[b].push(a); }
  const pos = {}, labels = [], col = {};
  const stack = (sets, c) => {
    const all = sets.map(([name, keys]) => [name, keys.flatMap(k => D.groups[k]).filter(i => near[i])]).filter(s => s[1].length);
    const total = all.reduce((s, [, ids]) => s + Math.min(ids.length, 9) + 2.2, 0); let y = 0;
    for (const [name, ids] of all) {
      const rows = Math.min(ids.length, 9); labels.push([name, c, (y + .55) / total]); y += 1.5;
      ids.forEach((id, i) => { const k = Math.floor(i / rows); pos[id] = [c, (y + i % rows + .3) / total, k]; col[id] = c; });
      y += rows + .7;
    }
  };
  stack(SENSES, 0);
  let edge = Object.keys(pos).map(Number); const depth = {}; edge.forEach(i => depth[i] = 0);
  const motors = new Set(MUSCLES.flatMap(m => m[1]).flatMap(k => D.groups[k]));
  for (let d = 1; edge.length; d++) { const next = []; for (const a of edge) for (const b of out[a] || []) if (!(b in depth) && !motors.has(b)) { depth[b] = d; next.push(b); } edge = next; }
  const inner = pack.cells.map(c => c[0]).filter(i => near[i] && !(i in pos) && !motors.has(i)), deep = Math.max(...Object.values(depth));
  const order = inner.slice().sort((a, b) => (depth[a] ?? deep) - (depth[b] ?? deep) || a - b), COLS = 9, per = Math.ceil(inner.length / COLS);
  order.forEach((id, i) => col[id] = 1 + Math.floor(i / per));
  stack(MUSCLES, COLS + 1);
  const y = {}; for (const id in pos) y[id] = pos[id][1];
  order.forEach((id, i) => y[id] = (i % per + .5) / per);
  for (let sweep = 0; sweep < 12; sweep++) for (let c = 1; c <= COLS; c++) {
    const ids = order.filter(i => col[i] === c), want = Object.fromEntries(ids.map(i => [i, near[i].reduce((s, j) => s + y[j], 0) / near[i].length]));
    ids.sort((a, b) => want[a] - want[b]).forEach((id, i) => y[id] = (i + .5) / ids.length);
  }
  for (const id of order) pos[id] = [col[id], .04 + .92 * y[id], 0];
  return {pos, labels, cols: COLS + 1, pack};
}
function place(L, o) {
  const pad = 20, right = 30, at = {};
  for (const id in L.pos) { const [c, y, k] = L.pos[id], u = c === 0 ? 0 : c === L.cols ? 1 : .15 + .7 * (c - 1) / (L.cols - 2); at[id] = [pad + (o.w - pad - right) * u + k * 10 - (c === L.cols ? 10 : 0), 8 + (o.h - 16) * y]; }
  return at;
}
const curve = (g, [ax, ay], [bx, by]) => { const m = (bx - ax) * .45; g.moveTo(ax, ay); g.bezierCurveTo(ax + m, ay, bx - m, by, bx, by); };
function drawNetwork(o, L, value, marks = {}) {
  const {g, w, h} = o; if (!w || !L) return;
  g.clearRect(0, 0, w, h);
  const at = place(L, o), gone = new Set((marks.cut || []).map(String)), r = w < 420 ? 2.6 : 3.7;
  g.lineWidth = .8;
  for (const [a, b, s] of L.pack.chem) {
    const v = value ? value(a) : .25; g.beginPath(); curve(g, at[a], at[b]);
    g.strokeStyle = s < 0 ? RED : ORIG; g.globalAlpha = .07 + .5 * v; g.stroke();
  }
  g.globalAlpha = 1;
  const ring = new Set(marks.ring || []);
  for (const id in at) {
    const v = value ? value(id) : .45, [x, y] = at[id];
    g.beginPath(); g.arc(x, y, r + (value ? 1.6 * v : 0), 0, 7); g.fillStyle = mix("#dbe2e8", INK, v); g.fill();
    if (ring.has(+id)) { g.beginPath(); g.arc(x, y, r + 4, 0, 7); g.strokeStyle = EDIT; g.lineWidth = 2; g.stroke(); }
  }
  for (const [a, b] of marks.cut || []) {
    const p = at[a], q = at[b], x = (p[0] + q[0]) / 2, y = (p[1] + q[1]) / 2;
    g.beginPath(); curve(g, p, q); g.strokeStyle = EDIT; g.lineWidth = 2; g.setLineDash([4, 4]); g.stroke(); g.setLineDash([]);
    line(g, [[x - 5, y - 5], [x + 5, y + 5]], EDIT, 3); line(g, [[x - 5, y + 5], [x + 5, y - 5]], EDIT, 3);
  }
  if (marks.labels !== false) for (const [name, c, y] of L.labels) text(g, name, c ? w - 4 : 6, 8 + (h - 16) * y, INK, c ? "right" : "left", "600 12px");
}

/* ---------- the demo ---------- */
const TABS = {
  run: {story: () => `A cue names the high or the low target for two seconds. After 20 more seconds the navigator is released, and it has to find that target from memory. Touch it along the way.`,
    a: "base", names: ["Navigator"], cue: "high", touches: []},
  cut: {story: D => `From the weights alone, a language model picked out the synapse behind one reflex, ${D.names[D.cut[0][0]]} → ${D.names[D.cut[0][1]]}. We cut it. The navigator no longer backs away from a front touch, and it still reaches its target.`,
    zoom: 3.2, speed: true, a: "base", b: "cut", names: ["Original", "Synapse cut"], cue: "high", touches: [[27, "anterior", 1, .5]]},
  rule: {story: () => `This navigator switched targets at any new cue. A language model adjusted two cue neurons and left all 349 connections alone. Now it ignores a brief cue and still follows a long one.`,
    a: "rule_before", b: "rule_after", names: ["Original", "With the new rule"], cue: "high", touches: [], second: "brief"},
  reuse: {story: () => `We took the memory out of this navigator and put in one from a different network, with no retraining. Without a memory, it goes to the high target whatever the cue says.`,
    a: "removed", b: "from", names: ["Memory removed", "Memory transplanted"], cue: "low", touches: [], donor: "gemini-4-neon_09"}};
const nice = d => d.replace(/^gemini-4-neon_0?/, "Gemini 4 Neon, network ").replace(/^gpt-6-astra_0?/, "GPT-6 Astra, network ").replace(/^gpt-6.1-sol_0?/, "GPT-6.1 Sol, network ");
const S = {tab: "run", t: 0, playing: !calm, seen: false, runs: [], key: 0, angle: 2.28, turn: 2.23, seed: 30, extra: []};
let D, worker, layouts = {}, last = 0;
const other = c => c === "high" ? "low" : "high";
const cues = () => { const T = TABS[S.tab], first = [[0, 2, T.cue]]; return T.second ? [...first, [9, T.second === "brief" ? 9.3 : 12, other(T.cue)]] : first; };
const touches = () => [...TABS[S.tab].touches, ...S.extra];
const slots = () => { const T = TABS[S.tab]; return [T.a, T.b === "from" ? "from_" + T.donor : T.b].filter(Boolean); };

function simulate(restart = true) {
  if (!D) return;
  const key = ++S.key, episode = {...NSP.start(S.angle, S.turn), cues: cues(), touches: touches()};
  S.pending = []; S.restart = restart;
  slots().forEach((net, slot) => worker.postMessage({key, slot, net, episode, seed: S.seed}));
}
function received({data: m}) {
  if (m.key !== S.key) return;
  S.pending[m.slot] = Object.assign(m.run, {body: body(m.run)});
  if (S.pending.filter(Boolean).length < slots().length) return;
  S.runs = S.pending; S.shown = slots(); if (S.restart) S.t = calm ? END - .1 : 0;
  render();
}
// The body follows the nose as a chain of points at fixed distances.
function body(run) {
  const N = 12, gap = .13, B = new Float32Array(run.frames * N * 2), p = [];
  for (let i = 0; i < N; i++) p.push([run.x[0] - i * gap * Math.cos(run.th[0]), run.y[0] - i * gap * Math.sin(run.th[0])]);
  for (let f = 0; f < run.frames; f++) {
    p[0] = [run.x[f] + HEAD * Math.cos(run.th[f] + run.phi[f]), run.y[f] + HEAD * Math.sin(run.th[f] + run.phi[f])];
    p[1] = [run.x[f] + .16 * Math.cos(run.th[f]), run.y[f] + .16 * Math.sin(run.th[f])];
    for (let i = 2; i < N; i++) { const dx = p[i][0] - p[i - 1][0], dy = p[i][1] - p[i - 1][1], d = Math.hypot(dx, dy) || 1; p[i] = [p[i - 1][0] + dx / d * gap, p[i - 1][1] + dy / d * gap]; }
    p.forEach((q, i) => B.set(q, (f * N + i) * 2));
  }
  return {B, N};
}
const frame = () => Math.min(FRAMES - 1, Math.floor(S.t / END * FRAMES));
const colors = () => S.runs.length > 1 ? [ORIG, EDIT] : [ORIG];

function drawArena(o) {
  const {g, w, h} = o; if (!w) return;
  const zoom = S.runs.length && TABS[S.tab].zoom || 1, k = Math.min(w, h) / 20.6 * zoom, F = frame(), mid = a => S.runs.reduce((q, u) => q + u[a][F], 0) / S.runs.length;
  const cx = zoom > 1 ? mid("x") : 0, cy = zoom > 1 ? mid("y") : 0, X = x => w / 2 + (x - cx) * k, Y = y => h / 2 - (y - cy) * k, goal = TABS[S.tab].second === "long" ? other(TABS[S.tab].cue) : TABS[S.tab].cue;
  g.clearRect(0, 0, w, h);
  const f = g.createRadialGradient(X(0), Y(0), 0, X(0), Y(0), 14 * k);
  for (let i = 0; i <= 12; i++) { const r = i / 12 * 14; f.addColorStop(i / 12, mix("#eef3fa", "#8fd0bc", Math.exp(-r * r / 50))); }
  g.fillStyle = f; g.fillRect(0, 0, w, h);
  const near = r => { const a = Math.atan2(cy, cx) - .55; const x = X(0) + (r - 40) * Math.cos(a), y = Y(0) - (r - 40) * Math.sin(a); return x > -40 && x < w + 40 && y > 0 && y < h ? [Math.max(44, Math.min(w - 44, x)), y] : [-200, 0]; };
  for (const [name, c] of [["high", .8], ["low", .2]]) {
    const r = radiusAt(c) * k, on = name === goal; g.beginPath(); g.arc(X(0), Y(0), r, 0, 7);
    g.strokeStyle = on ? INK : "#7d8f98"; g.lineWidth = on ? 2.2 : 1.2; g.setLineDash(on ? [] : [4, 5]); g.stroke(); g.setLineDash([]);
    text(g, name === "high" ? "High target" : "Low target", ...(zoom > 1 ? near(r) : [X(0), Y(0) + r - 13]), on ? INK : SOFT, "center", on ? "600 13px" : "500 13px");
  }
  S.runs.forEach((run, i) => {
    const color = colors()[i], pts = []; for (let j = 0; j <= F; j += 3) if (run.t[j] >= HOLD) pts.push([X(run.x[j]), Y(run.y[j])]);
    g.globalAlpha = .55; line(g, pts, color, S.runs.length > 1 && !i ? 5 : 2); g.globalAlpha = 1;
  });
  S.runs.forEach((run, i) => {
    const {B, N} = run.body; g.lineCap = "round";
    const fat = (zoom > 1 ? 1.9 : 1) * (S.runs.length > 1 && !i ? 1.35 : 1);
    for (const [grow, color] of [[3, "#fff"], [0, colors()[i]]]) for (let j = N - 2; j >= 0; j--) {
      const q = (F * N + j) * 2; line(g, [[X(B[q]), Y(B[q + 1])], [X(B[q + 2]), Y(B[q + 3])]], color, grow + fat * (w < 420 ? 6 : 7.5) * Math.sin(Math.PI * (.2 + .74 * (j + 1) / N)) ** .7);
    }
    g.lineCap = "butt";
    for (const [at, site] of touches()) if (S.t >= at && S.t < at + 1.6) {
      const q = (F * N + (site === "anterior" ? 0 : N - 1)) * 2; g.beginPath(); g.arc(X(B[q]), Y(B[q + 1]), 6 + 12 * (S.t - at), 0, 7); g.globalAlpha = 1 - (S.t - at) / 1.6; g.strokeStyle = RED; g.lineWidth = 3; g.stroke(); g.globalAlpha = 1;
    }
  });
}
function drawTrace(o) {
  const {g, w, h} = o; if (!w) return;
  const L = 60, R = 16, X = t => L + (w - L - R) * t / END, speed = TABS[S.tab].speed, Y = speed ? v => h - 34 - (h - 66) * (v + .5) / .95 : c => h - 20 - (h - 46) * c;
  g.clearRect(0, 0, w, h);
  g.fillStyle = "#f1f3f2"; g.fillRect(X(0), 20, X(HOLD) - X(0), h - 40); text(g, "Waiting", X(13), h - 32, SOFT, "center", "400 12px");
  for (const [c, name] of speed ? [[.35, "Forward"], [0, "Still"], [-.45, "Back"]] : [[.8, "High"], [.2, "Low"]]) { line(g, [[L, Y(c)], [w - R, Y(c)]], "#9fb0b3", 1, [4, 4]); text(g, name, L - 8, Y(c), SOFT, "right", "500 12px"); }
  line(g, [[L, h - 20], [w - R, h - 20]], "#c6cfce", 1);
  for (let t = 0; t <= 60; t += 10) text(g, t + (t ? "" : " s"), X(t), h - 9, SOFT, "center", "400 12px");
  for (const [a, b, name] of cues()) { g.fillStyle = INK; g.fillRect(X(a), 20, Math.max(3, X(b) - X(a)), h - 40); text(g, (a ? "New cue: " : "Cue: ") + name, X(a), 9, INK, "left", "600 12px"); }
  for (const [t, site] of touches()) { g.fillStyle = RED; g.fillRect(X(t), 20, 3, h - 40); if (w > 560) text(g, site === "anterior" ? "Front touch" : "Back touch", X(t), 9, RED, "left", "600 12px"); }
  const F = frame();
  S.runs.forEach((run, i) => { const pts = []; for (let j = 0; j <= F; j += speed ? 1 : 4) pts.push([X(run.t[j]), Y((speed ? run.vel : run.c)[j])]); line(g, pts, colors()[i], S.runs.length > 1 && !i ? 4 : 2); });
  line(g, [[X(S.t), 18], [X(S.t), h - 20]], INK, 1);
  S.runs.forEach((run, i) => { g.beginPath(); g.arc(X(S.t), Y((speed ? run.vel : run.c)[F]), 4.5, 0, 7); g.fillStyle = colors()[i]; g.fill(); g.strokeStyle = "#fff"; g.lineWidth = 2; g.stroke(); });
}
function drawGraph(o) {
  if (!S.runs.length) return;
  const name = S.shown.at(-1), run = S.runs.at(-1), F = frame(), L = layouts[name] ||= layout(D.nets[name], D), at = L.index ||= Object.fromEntries(D.nets[name].cells.map((c, i) => [c[0], i]));
  const marks = S.tab === "cut" ? {cut: D.cut} : S.tab === "rule" ? {ring: D.edited} : S.tab === "reuse" ? {ring: D.borrowed[TABS.reuse.donor]} : {ring: D.memory};
  drawNetwork(o, L, id => run.s[F * run.n + at[id]], marks);
}
function status() {
  if (!S.runs.length) return "Loading";
  const t = S.t, F = frame(), T = TABS[S.tab], hit = touches().find(([a]) => t >= a && t < a + 3), cue = cues().find(([a, b]) => t >= a && t < Math.max(b, a + 1.2));
  if (cue) return cue[0] ? `A new cue says “${cue[2]}”` : `The cue says “${cue[2]}”`;
  if (t < HOLD) return "The cue is gone, and the body is held still";
  if (hit && S.runs.length > 1) return S.runs.map((q, i) => { const from = Math.floor(hit[0] / END * FRAMES), v = q.vel.slice(from, F + 1); return `${T.names[i]}: ${Math.min(...v) < -.08 ? "backs away" : "keeps going"}`; }).join(" · ");
  if (hit) return hit[1] === "anterior" ? "Touched on the front" : "Touched on the back";
  if (t < 50) return "Free to move";
  const where = c => c > .65 ? "at the high target" : c < .35 ? "at the low target" : "in between";
  return S.runs.map((r, i) => `${T.names[i]}: ${where(r.c[F])}`).join(" · ");
}
let arena, trace, graph;
function render() {
  drawArena(arena); drawTrace(trace); drawGraph(graph); $("seek").value = S.t; const s = status(); if ($("status").value !== s) $("status").value = s;
  $("play").textContent = S.t >= END - .06 ? "Replay" : S.playing ? "Pause" : "Play";
  for (const b of document.querySelectorAll("[data-touch]")) b.disabled = S.t < HOLD || S.t > 56;
}
function tick(now) {
  const dt = Math.min(.05, (now - last) / 1000); last = now;
  if (S.playing && S.seen && S.runs.length && S.t < END - .06) { S.t = Math.min(END - .05, S.t + dt * (S.t < HOLD ? 5.5 : touches().some(([a]) => S.t > a - .6 && S.t < a + 2) ? .9 : 3.6)); render(); }
  requestAnimationFrame(tick);
}
function choice(label, options, get, set) {
  const box = el("span", {}, label);
  for (const [value, name] of options) { const b = el("button", {className: "b", textContent: name}); b.setAttribute("aria-pressed", get() === value); b.onclick = () => { set(value); open(S.tab); }; box.append(b); }
  return box;
}
function open(tab) {
  S.tab = tab; S.extra = []; const T = TABS[tab], C = $("controls"); C.replaceChildren();
  for (const b of document.querySelectorAll("[data-tab]")) { b.setAttribute("aria-selected", b.dataset.tab === tab); b.tabIndex = b.dataset.tab === tab ? 0 : -1; }
  $("story").textContent = T.story(D);
  C.append(choice(T.second ? "First cue" : "Cue", [["high", "High"], ["low", "Low"]], () => T.cue, v => T.cue = v));
  if (T.second) C.append(choice("New cue while waiting", [["brief", "Brief, 0.3 s"], ["long", "Long, 3 s"]], () => T.second, v => T.second = v));
  if (T.donor) { const s = el("select", {}, ...D.donors.map(d => el("option", {value: d, textContent: nice(d), selected: d === T.donor}))); s.onchange = () => { T.donor = s.value; open(tab); $("controls").querySelector("select").focus(); }; C.append(el("label", {}, "Memory from", s)); }
  if (tab === "run" || tab === "cut") {
    const box = el("span", {}, "Touch");
    for (const [site, name] of [["anterior", "Front"], ["posterior", "Back"]]) { const b = el("button", {className: "b", textContent: name, title: "Available once the navigator is moving"}); b.dataset.touch = site; b.onclick = () => { S.extra.push([+(S.t + 1.2).toFixed(2), site, 1, .5]); if (!S.playing) S.playing = true; simulate(false); }; box.append(b); }
    C.append(box);
  }
  $("key").replaceChildren(...T.names.map((n, i) => { const d = el("i", {className: "dot"}); d.style.background = [ORIG, EDIT][i]; return el("span", {}, d, n); }));
  const mark = el("i", {className: "dot"}); mark.style.cssText = `background:none;border:2px solid ${EDIT}`;
  $("graphkey").replaceChildren(el("span", {textContent: "Darker neurons are more active. Blue lines excite, red lines inhibit."}), el("span", {}, tab === "cut" ? "" : mark, {run: "Memory", cut: "", rule: "Adjusted neurons", reuse: "Transplanted memory"}[tab]));
  S.playing = !calm; simulate();
}
Promise.all([fetch("nets.json").then(r => r.json())]).then(([d]) => {
  D = d; worker = new Worker("worker.js"); worker.onmessage = received; worker.postMessage({data: D});
  arena = canvas("arena", drawArena); trace = canvas("trace", drawTrace); graph = canvas("graph", drawGraph);
  const L = layouts.base = layout(D.nets.base, D); canvas("still", o => drawNetwork(o, L, null, {labels: false}));
  const tabs = [...document.querySelectorAll("[data-tab]")];
  tabs.forEach((b, i) => { b.onclick = () => open(b.dataset.tab); b.onkeydown = e => { const k = {ArrowRight: 1, ArrowLeft: -1}[e.key]; if (k) { const n = tabs[(i + k + tabs.length) % tabs.length]; n.focus(); n.click(); } }; });
  $("play").onclick = () => { if (S.t >= END - .06) { S.t = 0; S.playing = true; } else S.playing = !S.playing; render(); };
  $("again").onclick = () => { S.angle = Math.random() * 6.283; S.turn = (Math.random() - .5) * 6; S.seed = 1 + Math.floor(Math.random() * 1e6); S.extra = []; S.playing = !calm; simulate(); };
  $("seek").oninput = e => { S.t = Math.min(END - .05, +e.target.value); S.playing = false; render(); };
  new IntersectionObserver(([e]) => S.seen = e.isIntersecting, {threshold: .25}).observe($("demo"));
  const [tab, at] = location.hash.replace("#try-", "").split("@");
  open(TABS[tab] ? tab : "run"); if (TABS[tab]) $("try").scrollIntoView(); if (at) { const w = setInterval(() => { if (S.runs.length) { clearInterval(w); S.t = +at; S.playing = false; render(); } }, 50); }
  requestAnimationFrame(tick);
}).catch(() => { $("story").textContent = "The demo could not load. Please reload the page."; });
})();
