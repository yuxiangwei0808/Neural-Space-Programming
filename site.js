(() => {
const $ = id => document.getElementById(id), INK = "#17222f", SOFT = "#667483", ORIG = "#2a55a0", EDIT = "#0d9373", RED = "#b8412b";
const {HOLD, END, HEAD, radiusAt} = NSP, FRAMES = 1280, FONT = "Inter, system-ui, sans-serif";
const el = (tag, props = {}, ...kids) => { const e = Object.assign(document.createElement(tag), props); e.append(...kids); return e; };
const calm = matchMedia("(prefers-reduced-motion: reduce)").matches;

function canvas(id, draw) {
  const c = $(id), g = c.getContext("2d"), o = {w: 0, h: 0, g};
  new ResizeObserver(() => {
    const r = Math.min(devicePixelRatio || 1, 2); o.w = c.clientWidth; o.h = c.clientHeight; c.width = o.w * r; c.height = o.h * r; g.setTransform(r, 0, 0, r, 0, 0);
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
  const at = marks.at || place(L, o), r = w < 420 ? 2.6 : 3.7;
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
    const p = at[a], q = at[b]; if (!p || !q) continue;
    const x = (p[0] + q[0]) / 2, y = (p[1] + q[1]) / 2;
    g.beginPath(); curve(g, p, q); g.strokeStyle = EDIT; g.lineWidth = 2; g.setLineDash([4, 4]); g.stroke(); g.setLineDash([]);
    line(g, [[x - 5, y - 5], [x + 5, y + 5]], EDIT, 3); line(g, [[x - 5, y + 5], [x + 5, y - 5]], EDIT, 3);
  }
  if (marks.labels !== false) for (const [name, c, y] of L.labels) text(g, name, c ? w - 4 : 6, 8 + (h - 16) * y, INK, c ? "right" : "left", "600 12px");
}

/* ---------- the demo ---------- */
const TABS = {
  run: {a: "base", names: ["Navigator"], cue: "high", touches: []},
  cut: {zoom: 3.2, speed: true, a: "base", b: "cut", names: ["Original", "Synapse cut"], cue: "high", touches: [[27, "anterior", 1, .5]]},
  rule: {a: "rule_before", b: "rule_after", names: ["Original", "With the new rule"], cue: "high", touches: [], second: "brief"},
  reuse: {a: "removed", b: "from", names: ["Memory removed", "Memory transplanted"], cue: "low", touches: [], donor: "gemini-4-neon_09"}};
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
  S.runs = S.pending; S.shown = slots(); if (S.restart) S.t = pendingStart ?? (calm ? END - .1 : 0);
  if (pendingStart!==null) { S.playing=false; pendingStart=null; }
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
  if (S.playing && S.seen && S.runs===S.pending && S.runs.length && S.t < END - .06) { S.t = Math.min(END - .05, S.t + dt * (S.t < HOLD ? 5.5 : touches().some(([a]) => S.t > a - .6 && S.t < a + 2) ? .9 : 3.6)); render(); }
  requestAnimationFrame(tick);
}
function choice(label, options, get, set) {
  const box = el("span", {}, label);
  for (const [value, name] of options) { const b = el("button", {className: "b", textContent: name}); b.setAttribute("aria-pressed", get() === value); b.onclick = () => { set(value); open(S.tab); }; box.append(b); }
  return box;
}
function open(tab) {
  const adjusting=tab==="cut"&&S.tab===tab&&!$("instruments").hidden;
  S.tab = tab; S.extra = []; const T = TABS[tab], C = $("controls"); C.replaceChildren();
  for (const b of document.querySelectorAll("[data-tab]")) { b.setAttribute("aria-pressed", b.dataset.tab === tab); }
  showExplanation(tab);
  setInstruments(tab !== "cut" || pendingStart !== null || adjusting);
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


/* The Edit experiment compares two simulated trials. Noise and stimuli are identical. */
const H = {cut:false, t:calm ? 27.52 : 24.7, full:false, playing:!calm, wide:false, visible:false};
const trials = {};
let reflex, swimmer, assembly, circuit, behavior, styleTime = 0;
const limit = t => Math.max(0, Math.min(1, t));
const ease = t => limit(t)**2 * (3 - 2*limit(t));
const blend = (a,b,t) => a+(b-a)*t;
const atFrame = t => Math.max(0,Math.min(1279,Math.round(t*20)));
const stateAt = (key,t,id) => {
  const run = trials[key], idx=layouts[key].index[id];
  return run.s[atFrame(t)*run.n+idx] || 0;
};
function disk(g,x,y,r,color,edge,width=1) {
  g.beginPath(); g.arc(x,y,r,0,2*Math.PI);
  if (color) {g.fillStyle=color; g.fill();}
  if (edge) {g.strokeStyle=edge;g.lineWidth=width;g.stroke();}
}
function label(g,msg,x,y,color=INK,size=14,align="center",weight=500) {
  g.font=weight+" "+size+"px "+FONT; g.textAlign=align; g.textBaseline="middle";
  g.fillStyle=color; g.fillText(msg,x,y);
}
function cell(g,x,y,r,v,palette=ORIG) {
  disk(g,x,y,r*(1.45+.31*v),palette+"1b");
  disk(g,x,y,r,mix("#e9f1f7",palette,.18+.8*v),palette,1.7);
  disk(g,x,y,r*.42,mix(palette,"#ffffff",v*.84));
}
function arrow(g,x,y,color,k=1){
  g.fillStyle=color;g.beginPath();g.moveTo(x,y);g.lineTo(x-10*k,y-4.5*k);g.lineTo(x-10*k,y+4.5*k);g.fill();
}
function paintReflex(o){
  if(!o.w || !trials.cut) return;
  const {w,h,g}=o, key=H.cut?"cut":"base";
  g.clearRect(0,0,w,h);
  const active=id=>stateAt(key,H.t,id);
  if(H.full){
    drawNetwork(o,layouts[key],active,H.cut?{cut:D.cut}:{ring:D.cut[0]});
    return;
  }
  const y=h*.48, x=w*.345, b=w-x, k=Math.min(w/495,h/180,1.22), p=w*.13;
  const r=17*k, tint="#7494b3", red="#c44531";
  const font=Math.min(14,Math.max(12,w/36));
  g.lineCap="round";
  for(let j=0;j<3;j++){
    const pos=y+(j-1)*h*.265, id=D.groups.ant_touch[j];
    for(const side of [0,1]){
      g.beginPath();curve(g,...(side?[[b,y],[w-p,pos]]:[[p,pos],[x,y]]));
      g.strokeStyle=side?"#91a9bb":tint;g.lineWidth=1.65;g.stroke();
    }
    cell(g,p,pos,7.8*k,active(id));
    cell(g,w-p,pos,7.8*k,active(36),EDIT);
  }
  label(g,"Touch",p,y+h*.4,INK,font);
  label(g,"Reverse",w-p,y+h*.4,INK,font);
  line(g,[[x,y],[w/2-(H.cut?15:0),y]],red,3.3);
  line(g,[[w/2+(H.cut?15:0),y],[b-r-6,y]],red,3.3);
  arrow(g,b-r-3,y,red,1.3);
  if(H.cut){
    for(const p of [-4,4])line(g,[[w/2+p-4,y+9],[w/2+p+4,y-9]],red,2.6);
  }else{
    const animated=H.playing&&!calm;
    disk(g,w/2,y,13+(animated?2*Math.cos(5*H.t):0),"#c4453122");
    disk(g,w/2,y,5.8,red,"#fff",1.8);
  }
  line(g,[[w/2, y-17],[w/2,y-36*k]],red,1.1);
  label(g,H.cut?"Cut":"Synapse",w/2,y-50*k,red,font, "center",600);
  for(const [X,id] of [[x,34],[b,36]]){
    cell(g,X,y,r,active(id));
    label(g,D.names[id],X,y+42*k,INK,font,"center",600);
  }
}
// A close-up in a fixed frame aligned to the navigator's heading at contact.
function paintSwim(o){
  if(!o.w||!trials.cut)return;
  const {w,h,g}=o, t=H.t, f=atFrame(t), base=trials.base;
  const zoom=H.wide?1:0, contact=atFrame(27);
  const a=base.th[contact], c=Math.cos(a), s=Math.sin(a);
  const centre=base.body.B, pivot=contact*base.body.N*2;
  const x0=centre[pivot], y0=centre[pivot+1];
  const k= Math.min(w*.252,h*.43);
  const mapScale=Math.min(h/18,w/24);
  const mapXY=(x,y)=>[w/2+mapScale*x,h*.51-mapScale*y];
  const focusXY=(x,y)=>[w*.54+k*(c*(x-x0)+s*(y-y0)),h*.515-k*(-s*(x-x0)+c*(y-y0))];
  const pos=zoom?mapXY:focusXY;
  const [cx,cy]=pos(0,0), scale=zoom?mapScale:k;
  const grad=g.createRadialGradient(cx,cy,0,cx,cy,scale*11);
  for (const [f,col] of [[0,"#70c6b6"],[.28,"#9bd8c7"],[.45,"#c9e8dd"],[.6,"#dfefea"],[1,"#e5edf3"]])grad.addColorStop(f,col);
  g.fillStyle=grad;g.fillRect(0,0,w,h);
  for(let i=1;i<29;i++){
    disk(g,cx,cy,scale*i*(zoom?.55:.31),null,i%5===0?"#70a69b55":"#ffffff95",1.05);
  }
  if(zoom){
    disk(g,cx,cy,radiusAt(.8)*scale,null,"#286658",1.6);
    label(g,"Target",cx,cy,"#144736",12);
  }
  const bodyPoint=(run,j,i=0)=>{
    const idx=2*(j*run.body.N+i);
    const [x,y]=pos(run.body.B[idx],run.body.B[idx+1]);
    const offset=!zoom&&H.cut?(run===base?-1:1)*Math.min(30,h*.099):0;
    return [x,y+offset];
  };
  const crossed=t>=27 && t<28.95;
  const delta=t-27;
  const list=H.cut?[base,trials.cut]:[base];
  if(!zoom){
    const [px,py]=focusXY(x0,y0);
    const v=limit((t-26.9)*6)*limit((29-t)*1.5);
    g.save();
    g.globalAlpha=.4+.55*v;
    line(g,[[px,py+(H.cut?29:-13)],[px,py-(H.cut?54:37)]],RED,1.2,[2,3]);
    label(g,"Touch",px,py-(H.cut?65:48),RED,13,"center",600);
    g.restore();
    if(crossed){
      for(let i=0;i<2;i++){
        let m=(delta*1.15+i*.5)%1;
        g.globalAlpha=1-m;
        disk(g,px,py,10+40*m,"#db563319",RED,1.4);
      }
      g.globalAlpha=1;
    }
    disk(g,px,py,5.5,"#ca4732","#fff",1.6);
  }
  list.forEach((run,i)=>{
    const col=i?"#037563":"#234e85";
    const path=[];
    for(let j=H.wide?440:495;j<=f;j+=2)path.push(bodyPoint(run,j));
    if(path.length>1)line(g,path,col,zoom?1.7:2.3,zoom?[]:[5,5]);
  });
  list.forEach((run,i)=>{
    const col=i?"#037563":"#234e85";
    // The close-up follows the measured nose and heading. The taper and body wave are illustrative.
    const pts=[];
    if(zoom){
      for(let n=0;n<run.body.N;n++)pts.push(bodyPoint(run,f,n));
    }else{
      const start=Math.floor(t*20), sub=t*20-start;
      const p=bodyPoint(run,start), q=bodyPoint(run,start+1);
      const angle=blend(run.th[start],run.th[start+1],sub)-a;
      let x=blend(p[0],q[0],sub), y=blend(p[1],q[1],sub);
      pts.push([x,y]);
      for(let j=0;j<55;j++){
        const u=j/55;
        const lag=Math.round(u*13);
        const past=blend(run.th[start-lag],run.th[start-lag+1],sub)-a;
        const theta=blend(angle,past,u)+run.phi[f]*Math.exp(-u*6)
          +(.28+.31*u)*Math.sin(t*4.1-u*8.5);
        x-=Math.cos(theta)*k*.021;
        y+=Math.sin(theta)*k*.021;
        pts.push([x,y]);
      }
    }
    const z=zoom?.48:Math.min(1.25, w/470);
    const width=z*9;
    // Interpolate between simulated body positions to draw the tapered centerline.
    g.lineCap="round";g.lineJoin="round";
    for(const pad of [2.4,0]){
      for(let j=pts.length-2;j>=0;j--){
        line(g,[pts[j],pts[j+1]],pad?"#ffffff":col,2*pad+width*(.32+1.55*Math.sin(Math.PI*(.32+.68*j/(pts.length-1)))));
      }
      disk(g,...pts[0],width*1.03+pad,pad?"#ffffff":col);
    }
    const [x,y]=pts[0],angle=Math.atan2(y-pts[1][1],x-pts[1][0]);
    g.save();g.translate(x,y);g.rotate(angle);
    for(const sign of [-1,1])disk(g,2*z,sign*width*.39,1.55*z,"white");
    g.restore();
  });
  $("time").textContent=t.toFixed(1)+" s";
  const during=t>27.12 && t<29.8;
  const message=zoom?(t>55?(H.cut?"Both find the remembered target.":"The navigator finds the remembered target."):"Following the remembered cue…"):
    during?(H.cut?"Original reverses. Edited navigator keeps going.":"The navigator backs away."):
    H.cut?"Same touch, one connection removed.":"Watch the front touch at 27 s.";
  if($("outcome").textContent!==message)$("outcome").textContent=message;
}
function drawFirst(){
  if (!trials.cut) return;
  paintReflex(reflex);paintSwim(swimmer);
  $("scrub").value=H.t;
  $("motion").textContent=H.playing?"Pause":"Play";
  $("motion").setAttribute("aria-label",H.playing?"Pause simulation":"Play simulation");
}
function go(wide, t, playing=true){
  H.wide=wide;H.t=t;H.playing=playing;
  $("scrub").min=wide?22:24.7;$("scrub").max=wide?63.95:28.9;
  $("follow").textContent=wide?"Return to touch ↩":"Follow to target →";
  drawFirst();
}
function setupFirst(){
  reflex=canvas("reflex",paintReflex);swimmer=canvas("swim",paintSwim);
  $("wire").onclick=$("cut").onclick=()=>{
    if(!trials.cut)return;
    H.cut=!H.cut;
    const caption=H.cut?"Restore synapse":"Cut synapse";
    $("wire").setAttribute("aria-label",caption+" between AS5 and AS7");
    $("cut").querySelector("span").textContent=caption;
    $("cut").setAttribute("aria-pressed",H.cut);
    document.querySelector(".swim").classList.toggle("paired",H.cut);
    go(false,calm?27.62:26.02,!calm);
  };
  $("expand").onclick=()=>{
    H.full=!H.full;
    $("diagramName").textContent=H.full?"196 neurons":"Reflex schematic";
    $("expand").textContent=H.full?"Show reflex ↙":"Full circuit ↗";
    $("expand").setAttribute("aria-pressed",H.full);
    $("wire").hidden=H.full;
    $("neuron").textContent=H.full?"Point to a neuron to see its name and activity.":"";
    drawFirst();
  };
  $("reflex").onpointermove=e=>{
    if(!H.full||!trials.cut)return;
    const key=H.cut?"cut":"base",at=place(layouts[key],reflex);
    let best=18,id=null;
    for(const [i,[x,y]] of Object.entries(at)){
      const r=Math.hypot(e.offsetX-x,e.offsetY-y);
      if(r<best){best=r;id=i;}
    }
    $("neuron").textContent=id?D.names[id]+" · activity "+stateAt(key,H.t,id).toFixed(2):"Point to a neuron to see its name and activity.";
  };
  $("motion").onclick=()=>go(H.wide,H.t>=+($("scrub").max)-.02?+$("scrub").min:H.t,!H.playing);
  $("restart").onclick=()=>go(H.wide,H.wide?22:24.7);
  $("scrub").oninput=e=>go(H.wide,+e.target.value,false);
  $("follow").onclick=()=>go(!H.wide,H.wide?25:27.1);
}


// Scroll selects a complete picture. A short timed transition always finishes, even if scrolling stops.
const M={step:0,previous:0,changed:-1000};
function selectStep(step){
  if(M.step===step)return;
  M.previous=M.step;
  M.step=step;
  M.changed=performance.now();
  buildDiagram(assembly);
}
function buildDiagram({w,h,g}){
  if(!w||!h||!trials.base)return;
  const z=Math.min(w/565,h/355,1.1), mid=h/2;
  const [left,right]=[w*.19,w*.52], gap=49*z, memory=D.memory.slice(0,2);
  const fade=calm?1:ease((performance.now()-M.changed)/200);
  M.painting=fade<1;
  const level=stage=>blend(+(M.previous>=stage),+(M.step>=stage),fade);
  const full=level(2), loop=level(1), radius=z*(13+5*loop-5*full);
  const points=memory.map((id,i)=>[right,mid+gap*(2*i-1)]);
  g.clearRect(0,0,w,h);
  if(full>0){
    // Keep the two memory cells fixed and open a column for them in the full network.
    const L=layouts.base, at=place(L,{w,h});
    for(const p of Object.values(at))p[0]=p[0]<w*.5?p[0]*.78:w-(w-p[0])*.73;
    memory.forEach((id,i)=>at[id]=points[i]);
    drawNetwork({w,h,g},L,id=>stateAt("base",25,id),{at,labels:w>=480});
    if(full<1){
      g.fillStyle="rgba(240,244,243,"+(1-full)+")";
      g.fillRect(0,0,w,h);
    }
  }
  if(full<1){
    g.save();
    g.globalAlpha=1-full;
    label(g,"“Remember the high target.”",w*.5,h*.155,INK,Math.max(15,21*z));
    for(const [x,y] of points){
      g.beginPath();curve(g,[left,mid],[x-radius-2,y]);g.strokeStyle="#6083a6";g.lineWidth=2;g.stroke();
      arrow(g,x-radius-2,y,"#6083a6",z);
    }
    cell(g,left,mid,17*z,1);
    label(g,"Cue",left,mid+43*z,INK,13);
    g.restore();
  }
  const arc=45*z;
  if(loop>0){
    g.save();g.globalAlpha=loop;
    for(const sign of [-1,1]){
      const y=mid+sign*gap, x=right+sign*arc;
      g.lineWidth=2.4*z;g.strokeStyle=EDIT;
      g.beginPath();g.moveTo(right,y);g.bezierCurveTo(x,y,x,2*mid-y,right,2*mid-y);g.stroke();
      g.save();g.translate(right+sign*.75*arc,mid);g.rotate(-sign*Math.PI/2);arrow(g,5*z,0,EDIT,1.2*z);g.restore();
    }
    g.restore();
  }
  points.forEach(([x,y],i)=>{
    cell(g,x,y,radius,loop,EDIT);
    if(full<1){
      g.save();g.globalAlpha=1-full;
      label(g,D.names[memory[i]],x+64*z,y,INK,Math.max(11,13*z));
      g.restore();
    }
  });
  g.fillStyle="#f0f4f3";g.fillRect(right-29,mid+gap+44*z-9,58,18);
  label(g,"Memory",right,mid+gap+44*z,"#086656",Math.max(11,13*z),"center",600);
  const captions=["A brief cue identifies the target.","The two cells keep each other active after the cue ends.","The same two cells guide a 196-neuron navigator."];
  $("buildLabel").textContent=captions[M.step];
}


// Each population is a schematic. The fly's six leg groups and pause cells follow
// the clock of the recorded trajectory. Navigation uses the simulator frames.
const examples={
  walk:{
    lines:["Walk toward the goal.", "Pause when a threat approaches."],
    model:"GPT-6 Astra",prompt:"walking_turn1", code:"walk/gpt-6-astra_07",
    kind:"Schematic replay", button:"Compare walks ↗",
    groups:[["Goal memory",.145,.26,11,ORIG],["Pause",.145,.72,9,RED],["Gait",.52,.47,20,"#197d70"],["Legs",.882,.47,6,ORIG]],
    links:[[0,2],[1,2],[2,3]]
  },
  nav:{
    lines:["Remember the target.", "Wait 20 seconds, then find it."],
    model:"GPT-6 Astra",prompt:"navigation_turn1",code:"nav_one_cue/gpt-6-astra_08",
    kind:"Live simulation",button:"Cue low target",
    groups:[["Cue",.105,.26,2,ORIG],["Memory",.466,.26,4,"#197d70"],["Sensors",.105,.72,6,ORIG],["Steering",.466,.72,11,ORIG],["Motion",.871,.49,9,"#197d70"]],
    links:[[0,1],[1,3],[2,3],[3,4]]
  },
  odor:{
    lines:["Learn which odor earns a reward.", "Adapt when it changes."],
    model:"Gemini 4 Neon",prompt:"odor",code:"odor/gemini-4-neon_01",
    kind:"Illustration",button:"Swap reward ↔",
    groups:[["Odor",.12,.26,7,"#a46211"],["Reward",.12,.72,7,"#815799"],["Memory",.478,.48,15,ORIG],["Pick A",.861,.26,4,"#b16a17"],["Pick B",.861,.72,4,"#815799"]],
    links:[[0,2],[1,2],[2,3],[2,4]]
  }
};
const Q={key:"walk",clock:0,visible:false,playing:!calm,high:true,swap:false,age:0,reward:0,t:0,rates:[],running:false};

const buttons=[...document.querySelectorAll("[data-task]")];
function signals(){
  const sec=Math.max(0,Q.clock-introTime);
  if(Q.key==="walk"){
    const frame=Q.rates[Math.min(Q.rates.length-1,Math.floor(sec*30))];
    const stop=frame?frame[6]/255:limit(1-Math.abs(4-sec));
    const legs=frame?frame.slice(0,6).map(v=>v/255):[.55,.25,.55,.25,.55,.25];
    return [.85,stop,legs.reduce((a,b)=>a+b)/6*(1-.86*stop),legs];
  }
  if(Q.key==="nav"){
    const run=trials[Q.high?"high":"low"];
    if(!run)return [1,.75,0,0,0];
    const val=id=>run.s[atFrame(Q.t)*run.n+layouts.base.index[id]]||0;
    return [D.groups.cue.map(val),D.memory.map(val),D.groups.salt.map(val),D.groups.motor_dorsal.map(val),D.groups.motor_fwd.map(val)];
  }
  const a=Q.reward===0;
  return [.74,Q.age<1.4?1:.18,.74,a&&Q.age>=1.4?1:.08,!a&&Q.age>=1.4?1:.08];
}
function drawCircuit({w,h,g}){
  if(!w||!h)return;
  g.clearRect(0,0,w,h);
  const {groups,links}=examples[Q.key], vals=signals();
  const z=Math.min(w/365,h/230), small=w<250;
  const steps=links.map((_,k)=>stageLinks(k));
  const at=groups.map(([name,u,v,n,color],i)=>{
    const x=w*u,y=h*v;
    const leg=name==="Legs";
    const nodes=Array.from({length:n},(_,j)=>{
      const a=j*2.39996+i*1.4, r=z*8.25*Math.sqrt(j+.15);
      const dx=leg?0:r*Math.cos(a)*1.08;
      const dy=leg?(j-2.5)*22*z:r*Math.sin(a);
      const value=Array.isArray(vals[i])?vals[i][j%vals[i].length]:vals[i];
      return {x:x+dx,y:y+dy,value:limit(value||0),r:z*(leg?5.2:3.4+1.3*Math.cos(j*1.7)**2)};
    });
    const reveal=.38+.62*ease((Q.clock-.16*u)/.48);
    return {name,x,y,color,nodes,reveal,leg,v};
  });
  g.save();g.lineCap="round";
  // Fan bundles into the individual cells. Traveling pulses follow each active pathway.
  for(const [index,[source,target]] of links.entries()){
    const {active,extent}=steps[index];
    if(extent<=0)continue;
    const a=at[source],b=at[target];
    const alpha=Math.min(a.reveal,b.reveal);
    if(alpha<=0)continue;
    const count=b.leg?12:Math.max(6,Math.min(13,a.nodes.length*2));
    for(let j=0;j<count;j++){
      const p=a.nodes[j%a.nodes.length], q=b.nodes[(j*7+1)%b.nodes.length];
      const bend=2*z*(j-count/2);
      const u=(p.x+q.x)*.5+bend;
      const strength=b.leg?Math.abs(q.value-.5)*1.7:p.value;
      const col=active?highlightColor(codeState.step):a.color;
      // Draw just the growing portion of each cubic curve using de Casteljau subdivision.
      const t=limit(extent*1.24-.24*j/count),s=1-t;
      const bx=s*p.x+t*u,by=p.y+t*bend;
      const cx=s*bx+t*u,cy=s*by+t*(s*(p.y+bend)+t*(q.y-bend));
      const ex=s*s*s*p.x+3*t*s*u+t*t*t*q.x;
      const ey=s*s*s*p.y+3*t*s*(s*(p.y+bend)+t*(q.y-bend))+t*t*t*q.y;
      g.beginPath();g.moveTo(p.x,p.y);
      g.bezierCurveTo(bx,by,cx,cy,ex,ey);
      g.strokeStyle=col;g.lineWidth=Math.max(.78,z*(active?1.85:1));
      g.globalAlpha=alpha*(active?.58+.24*strength:.11+.11*strength);g.stroke();
      if(t>0&&t<1)disk(g,ex,ey,1.95*z,col);
      if(t>=1&&j%3===0&&strength>.10&&!codeState.building){
        const m=(Q.clock*.83+j*.241+source*.17)%1;
        const f=1-m;
        const x=f*f*f*p.x+3*m*f*u+m*m*m*q.x;
        const y=f*f*f*p.y+3*m*f*(f*(p.y+bend)+m*(q.y-bend))+m*m*m*q.y;
        g.globalAlpha=alpha*(.53+.47*strength);
        disk(g,x,y,Math.max(1.45,2.65*z),col,"white",.7);
      }
    }
  }
  for(const a of at){
    const {x,y,color,nodes,reveal,leg}=a;
    const linked=links.some((pair,k)=>pair.includes(at.indexOf(a))&&steps[k].active);
    if(linked)disk(g,x,y,Math.sqrt(nodes.length)*10.8*z,highlightColor(codeState.step)+"11");
    if(!reveal)continue;
    for(let j=0;j<nodes.length;j++){
      const p=nodes[j];
      g.globalAlpha=reveal*.22;
      if(j>0&&!leg)line(g,[[p.x,p.y],[nodes[j-1].x,nodes[j-1].y]],color,1.05*z);
    }
    for(const [idx,p] of nodes.entries()){
      const activity=codeState.building?(linked?.88:.13):p.value;
      const r=Math.max(1.55,p.r)*(.71+.29*reveal)*(1+.28*activity);
      g.globalAlpha=reveal;
      disk(g,p.x,p.y,r*(1.48+.66*activity),color+"1c");
      disk(g,p.x,p.y,r,mix("#f5f8f7",color,.16+.84*activity),color,Math.max(.7,1.02*z));
      if(!small&&idx%3===0)disk(g,p.x,p.y,r*.35,"#ffffffba");
    }
    g.globalAlpha=reveal;
    const dy=leg?78*z:Math.sqrt(nodes.length)*8*z+18*z;
    const size=Math.min(13,Math.max(small?9:11,13*z));
    const name=small&&a.name==="Goal memory"?"Goal":a.name;
    label(g,name,x,a.v<.46?Math.max(size,y-dy):Math.min(h-size,y+dy),linked?highlightColor(codeState.step):INK,size,"center",linked?600:500);
  }
  g.restore();
}


// Whitespace-wrapped excerpts from the released code. Each points to the actual
// Python line and identifies the corresponding bundles in the schematic.
const scripts={
  walk:[
    [204,"Pause → Gait",[1],"connect(looming_inhibition,\n        cells, 1.0)"],
    [214,"Memory → Gait",[0],"connect(memory[identity], cells,\n        0.0015 * clamp_ratio)"],
    [315,"Gait → Legs",[2],"connect(\n  gait[leg][component][phase][0],\n  joint_pools[excited_direction],\n  gait_excitation_ratio * magnitude)"]
  ],
  nav:[
    [148,"Cue → Memory",[0],"highmemory = latch(highcue)"],
    [224,"Inputs → Steering",[1,2],"defaultturn = gate(\n  [defaultbad],\n  [highmemory, lowmode])"],
    [261,"Steering → Motion",[3],"wire(turning, index, 0.4)"]
  ],
  odor:[
    [143,"Odor → Memory",[0],"add_s(synapses, buf[i],\n      mem[s][i], 3.0)"],
    [144,"Reward → Memory",[1],"add_s(synapses, e_wep[s],\n      mem[s][i], 3.0)"],
    [252,"Memory → Choice",[2,3],"add_s(synapses, win_p[d],\n      nout, 0.5)"]
  ]
};
const stepTime=2.5, introTime=stepTime*3, sequenceTime=introTime+7.2;
const codeState={step:0,building:true,selected:null,shown:0,rows:[]};

function highlightColor(index){
  const task=examples[Q.key], bundle=scripts[Q.key][index][2][0];
  return task.groups[task.links[bundle][0]][4];
}
function prepareCode(){
  // Reserve room for the complete listing so neither the prompt nor the circuit jumps.
  codeState.selected=null;
  codeState.shown=0;
  codeState.rows=scripts[Q.key].map(([number,caption,,code],i)=>{
    const tokens=code.split(/(\b(?:connect|add_s|gate|latch|wire)\b|\b\d+(?:\.\d+)?\b)/g);
    const snippet=el("code",{},...tokens.map((word,j)=>
      j%2?el("b",{className:/^\d/.test(word)?"num":""},word):word));
    const row=el("button",{className:"statement",type:"button"},snippet);
    row.setAttribute("aria-label","Line "+number+", "+caption+". "+code);
    row.style.setProperty("--ink",highlightColor(i));
    row.onclick=()=>inspectStep(i);
    return row;
  });
  $("statements").replaceChildren(...codeState.rows);
}
function writeCode(){
  const building=Q.clock<introTime, sec=Q.clock-introTime;
  const shown=Math.min(3,1+Math.floor(Q.clock/stepTime));
  // Once the build finishes, only the highlight follows the behavior.
  const step=codeState.selected??(building?shown-1:
    Q.key==="walk"?(sec>=2.45&&sec<4.5?0:2):
    Q.key==="nav"?(sec<2.2?0:sec<3.55?1:2):(Q.age<1.4?1:2));
  if(shown===codeState.shown&&step===codeState.step&&building===codeState.building)return;
  Object.assign(codeState,{step,building,shown});
  const [number,caption]=scripts[Q.key][step];
  for(const [i,row] of codeState.rows.entries()){
    row.classList.toggle("pending",i>=shown);
    row.setAttribute("aria-pressed",i===step);
  }
  $("source").href="https://github.com/yuxiangwei0808/Neural-Space-Programming/blob/main/networks/"+examples[Q.key].code+"/code.py#L"+number;
  $("source").setAttribute("aria-label","View Python source at line "+number);
  say("source","code.py · L"+number+" ↗");
  say("writer",examples[Q.key].model+(building?" writes":""));
  say("path",caption);
  $("path").style.color=highlightColor(step);
}
function stageLinks(k){
  const index=scripts[Q.key].findIndex(row=>row[2].includes(k));
  const age=Q.clock-index*stepTime;
  return {
    active:codeState.step===index,
    extent:codeState.selected===null?ease(age/.68):Number(index<codeState.shown)
  };
}
function inspectStep(index){
  playAnimation(false);
  // Looking back at a statement keeps all later statements and connections intact.
  if(Q.clock<introTime)Q.clock=Math.max(Q.clock,(Math.max(index+1,codeState.shown)-1)*stepTime+.7);
  codeState.selected=index;
  paintSequence();
}


// Horizontal progress is sampled from the recorded trials. We draw a top-down
// fly with an alternating tripod gait, using distance traveled as the stride clock.
function progressAt(t,edited=false){
  const a=Q.rates;
  if(!a.length||a[0].length!==9)return edited?limit(t/5.3):limit((Math.min(t,2.8)+Math.max(0,t-4.4))/5.6);
  const i=limit(t/7.2)*(a.length-1),j=Math.floor(i),col=edited?8:7;
  return blend(a[j][col],a[Math.min(j+1,a.length-1)][col],i-j)/10000;
}
function oval(g,x,y,a,b,fill,edge,width=1){
  g.beginPath();g.ellipse(x,y,a,b,0,0,Math.PI*2);
  if(fill){g.fillStyle=fill;g.fill();}
  if(edge){g.lineWidth=width;g.strokeStyle=edge;g.stroke();}
}
function fly(g,x,y,angle,size,distance,t){
  const outline="#162e40", warm="#d77a32", wing="#d3ebeff0";
  const cycle=distance/20;
  g.save();g.translate(x,y);g.rotate(angle);g.scale(size,size);
  g.lineJoin="round";g.lineCap="round";
  oval(g,-3,2,27,11,"#11303d12");
  for(const sign of [-1,1]){
    g.save();g.scale(1,sign);
    for(let i=0;i<3;i++){
      // Two opposite tripods alternate. The planted feet stay fixed on the ground.
      const phase=(cycle+((sign>0?i:i+1)%2)*.5)%1;
      const swing=phase<.5?1-4*phase:-Math.cos(2*Math.PI*(phase-.5));
      const lift=phase<.5?0:Math.sin(2*Math.PI*(phase-.5));
      const hip=[6-i*5,4.5];
      const foot=[(1-i)*19+5*swing,16+(i===1?7:i===2?5:0)-2*lift];
      const knee=[(1-i)*10.2+2.4*swing,13+(i===1?2:i===2?4:0)+1.5*lift];
      line(g,[hip,knee],outline,2.45);
      line(g,[knee,foot,[foot[0]+(i===2?-3:2),foot[1]+2]],outline,1.55);
      disk(g,...knee,1.4,outline);
    }
    const tip=2*Math.sin(3*t+sign);
    line(g,[[18,2],[24,4.5],[26,7+tip]],outline,1.3);
    disk(g,26,7+tip,1.12,outline);
    g.restore();
  }
  // Segmented abdomen, thorax and compound eyes.
  oval(g,-12,0,13,8,"#ecac51",outline,1.8);
  for(let j=0;j<3;j++){
    g.beginPath();const xx=-20+5*j;
    g.moveTo(xx,-6);g.quadraticCurveTo(xx-4,0,xx,6);
    g.strokeStyle="#86431e";g.lineWidth=1.9;g.stroke();
  }
  oval(g,1,0,10,9,outline);
  oval(g,1,0,8.5,7.7,warm);
  oval(g,14,0,6.5,8.2,outline);
  for(const sign of [-1,1]){
    g.save();g.scale(1,sign);
    oval(g,14.7,4.45,4.95,3.9,"#ba402e",outline,1.25);
    oval(g,16,4.8,1.65,.95,"#ffd5a5");
    // Veined wings fold back along the abdomen.
    g.scale(1,.8);
    const shape=new Path2D("M 3 4 C -6 4 -19 7 -27 13 C -34 19 -26 22 -17 18 Q -4 13 3 4 Z");
    g.fillStyle=wing;g.fill(shape);
    g.strokeStyle="#28495c";g.lineWidth=1.25;g.stroke(shape);
    const vein=new Path2D("M 1 5 Q-14 9 -27 17 M-12 10 L-17 17 M-6 7 L-9 12");
    g.strokeStyle="#658b99";g.lineWidth=.75;g.stroke(vein);
    g.restore();
  }
  line(g,[[4,-2],[-4,-2]],"#ffbe75",1);line(g,[[4,2],[-4,2]],"#ffbe75",1);
  g.restore();
}
function walkScene({w,h,g},t,edited=false,lane=false){
  if(!w||!h)return;
  const progress=progressAt(t,edited);
  const scale=lane?Math.min(h/102,w/328,2):Math.min(w/233,h/150);
  const radius=scale*30;
  const startX=radius+7,endX=w-radius*.9-10;
  const point=u=>[blend(startX,endX,u),lane?h*.58:h*(.726-.433*u-.052*Math.sin(u*2*Math.PI))];
  const [x,y]=point(progress);
  const [x1,y1]=point(progress+.005);
  const [px,py]=point(1);
  const k=Math.max(.58,Math.min(1.25,scale*.8));
  const goal=progress>=.985;
  g.save();g.lineCap="round";g.lineJoin="round";
  const route=Array.from({length:91},(_,j)=>point(j/90));
  line(g,route,"#88a299",1.7,[3,5]);
  if(progress>0)line(g,[...route.slice(0,Math.floor(progress*90)+1),[x,y]],"#669a90",2.1);
  disk(g,...point(0),3.4,"#70998f");
  // The approaching threat covers the path for exactly the same time in both lanes.
  const danger=ease((t-2.02)/.8)*(1-ease((t-4.03)/.47));
  if(danger>0){
    const [tx,ty]=point(.715);
    const r=(lane?Math.min(h*.34,w*.096):Math.min(w*.132,h*.21))*(.22+.78*danger);
    g.globalAlpha=danger;
    disk(g,tx,ty,r,"#df65411b","#c94a38",1.6);
    disk(g,tx,ty,r*.75,"#df654114","#cd6958",.8);
    disk(g,tx,ty,r*.49,"#df654127");
    label(g,"Threat",tx,ty-r-12,RED,Math.max(10,Math.min(13,12*k)),"center",600);
    g.globalAlpha=1;
  }
  disk(g,px,py,16*k,goal?"#0c796d":"#10827019","#147765",1.2);
  disk(g,px,py,4*k,"#0a7668");
  g.save();g.translate(px,py);g.scale(k,k);
  line(g,[[0,0],[0,-31]],"#075c4f",2);
  g.fillStyle="#13846d";g.fill(new Path2D("M1 -31 Q6 -34 12 -31 T24 -31 V-18 Q19 -15 12 -18 T1 -18Z"));
  g.restore();
  const angle=Math.atan2(y1-y,x1-x);
  const stepDistance=Math.hypot(x-startX,y-point(0)[1]);
  fly(g,x,y,angle,scale,stepDistance/scale,t);
  g.restore();
}
const comparison={time:0,playing:false};
let lanes;
function paintComparison({w,h,g}){
  if(!w||!h)return;
  const t=comparison.time;
  g.clearRect(0,0,w,h);
  for(let i=0;i<2;i++){
    g.save();g.translate(0,i*h/2);
    g.fillStyle=i?"#f1f7f5":"#f2f5f9";g.fillRect(0,0,w,h/2-3);
    const size=w<510?12:15;
    label(g,i?"Pause pathway cut":"Original",12,20,i?"#086858":ORIG,size,"left",600);
    const action=progressAt(t,i)>=.985?"At goal":t>2.75&&t<4.44?(i?"Keeps walking":"Stops"):"Walking";
    label(g,action,w-12,20,action==="Stops"?RED:INK,size,"right",500);
    g.translate(0,24);
    walkScene({w,h:h/2-27,g},t,!!i,true);
    g.restore();
  }
  $("compareTime").value=t;
  say("comparePlay",comparison.playing?"Pause":t>=7.2?"Replay":"Play");
}

function drawOdor({w,h,g}){
  if(!w)return;
  g.clearRect(0,0,w,h);
  for(let i=0;i<2;i++){
    const x=w*(i?.70:.30),y=h*.56,k=Math.min(w/300,h/238);
    const col=i?"#754f99":"#b36410",fill=i?"#e3d4ec":"#ffdfab";
    g.save();g.translate(x,y);g.scale(k,k);
    for(let j=0;j<12;j++){
      const p=(j/12+Q.age*.47)%1;
      g.globalAlpha=Math.sin(p*Math.PI)*.86;
      const sx=Math.cos(j*2.4+Q.age)*p*33;
      if (!i)disk(g,sx,-48-p*83,3+j%3,col);
      else{g.save();g.translate(sx,-48-p*83);g.rotate(.785);g.fillStyle=col;g.fillRect(-3,-3,6,6);g.restore();}
    }
    g.globalAlpha=1;
    const path=new Path2D("M-15 -38 L-15 -20 Q-15 -17 -27 -11 Q-36 -8 -36 2 V35 Q-36 45 -26 45 H26 Q36 45 36 35 V2 Q36 -8 27 -11 Q15 -17 15 -20 V-38 Z");
    g.fillStyle="#fff";g.fill(path);g.strokeStyle=INK;g.lineWidth=2;g.stroke(path);
    g.fillStyle=fill;g.fill(new Path2D("M-32 4 q15 -5 32 0 t32 0 V34 Q32 41 24 41 H-24 Q-32 41 -32 34Z"));
    g.fillStyle="#fff";g.fillRect(-20,-42,40,8);g.strokeRect(-20,-42,40,8);
    label(g,"AB"[i],0,23,col,24,"center",600);
    if(i===Q.reward){
      g.strokeStyle=EDIT;g.lineWidth=2;g.globalAlpha=.35;
      g.beginPath();g.ellipse(0,47,46,8,0,0,2*Math.PI);g.stroke();
      g.globalAlpha=1;
      disk(g,0,73,13,EDIT);
      if(Q.age<1.4){line(g,[[-7,73],[7,73]],"#fff",2);line(g,[[0,66],[0,80]],"#fff",2);}
      else line(g,[[-7,72],[-2,77],[7,68]],"#fff",2.6);
    }
    g.restore();
  }
}
function drawTarget({w,h,g}){
  if(!w||!h)return;
  g.clearRect(0,0,w,h);
  const q=trials[Q.high?"high":"low"];if(!q)return;
  const k=Math.min(w,h)/20.1, f=atFrame(Q.t), x=w/2,y=h/2;
  const grad=g.createRadialGradient(x,y,0,x,y,k*10.2);
  grad.addColorStop(0,"#8bceba");grad.addColorStop(1,"#e3eeef");
  disk(g,x,y,k*9.8,grad,"#c1dad4");
  for(let i=1;i<=12;i++)disk(g,x,y,k*.8*i,null,"#ffffff99");
  const size=w<260?10:12;
  for(const [c,on,name] of [[.8,Q.high,"High"],[.2,!Q.high,"Low"]]){
    const r=radiusAt(c)*k;
    if(!on)g.setLineDash([3,4]);
    disk(g,x,y,r,null,on?"#124d40":"#6d8990",on?1.8:1);
    g.setLineDash([]);label(g,name,x,c===.8?y:y+r-size,on?"#134f42":"#4e6777",size);
  }
  const pos=(i,j=0)=>[x+k*q.body.B[2*(i*q.body.N+j)],y-k*q.body.B[2*(i*q.body.N+j)+1]];
  const path=[];
  for(let i=440;i<=f;i+=2)path.push(pos(i));
  if(path.length>1)line(g,path,ORIG,1.85,[4,3]);
  const pts=Array.from({length:q.body.N},(_,j)=>pos(f,j));
  g.lineCap="round";g.lineJoin="round";
  line(g,pts,"white",9);line(g,pts,ORIG,6);
  disk(g,...pts[0],4.4,ORIG,"white",1.2);
}
function drawBehavior(o){
  if(Q.key==="walk"){
    o.g.clearRect(0,0,o.w,o.h);
    walkScene(o,Math.max(0,Q.clock-introTime));
  }
  if(Q.key==="odor")drawOdor(o);
  if(Q.key==="nav")drawTarget(o);
}


function say(id,word){
  if($(id).textContent!==word)$(id).textContent=word;
}
function paintSequence(){
  if(!circuit||!behavior)return;
  const sec=Math.max(0,Q.clock-introTime);
  const changed=sec>=3.6;
  Q.age=changed?sec-3.6:sec;
  Q.reward=Number(changed!==Q.swap);
  Q.t=sec<1?sec*2:sec<2.25?2+(sec-1)*16:Math.min(63.95,22+(sec-2.25)*9);
  const paused=sec>=2.75&&sec<4.44;
  const target=Q.high?"high":"low";
  const odor="AB"[Q.reward];
  const response={
    walk:paused?"Pausing for the threat":sec>6.98?"At the goal":sec>4.44?"Walking again":"Walking",
    nav:Q.t<2?"Cue · "+target:Q.t<22?"Remembering the target":Q.t<52?"Following the gradient":"At the "+target+" target",
    odor:Q.age<1.4?"Rewarding odor "+odor:"Chooses odor "+odor
  };
  const building=Q.clock<introTime;
  writeCode();
  say("action",building?"Ready":response[Q.key]);
  const active=Q.key==="walk"?+paused:Q.key==="nav"?+(Q.t>=2):+changed;
  [...$("request").children].forEach((span,i)=>span.classList.toggle("spoken",!building&&active===i));
  Q.indicator.style.transform="scaleX("+limit(Q.clock/sequenceTime)+")";
  drawCircuit(circuit);
  drawBehavior(behavior);
}
function playAnimation(on){
  Q.playing=on;
  if(on)codeState.selected=null;
  const button=$("autoplay"), done=Q.clock>=sequenceTime;
  const word=done?"Replay":on?"Pause":"Play";
  button.setAttribute("aria-label",word+" animation");
  button.querySelector("span").textContent=word;
  button.querySelector("path").setAttribute("d",done?"M3 9a7 7 0 1 1 1 5M3 4v5h5":on?"M6 4v12M14 4v12":"M5 3l11 7-11 7Z");
  $("replay").hidden=done;
}
function updateVisibility(){
  Q.running=Q.visible&&!document.hidden&&!$("movie").open&&!$("comparison").open;
}
function chooseTask(key,reset=true){
  if(reset){Q.high=true;Q.swap=false;}
  if(Q.clock>=sequenceTime&&!calm)Q.playing=true;
  Q.key=key;
  const task=examples[key];
  Q.clock=Q.playing?0:introTime+(key==="nav"?6.4:key==="walk"?3.7:2.3);
  prepareCode();
  playAnimation(Q.playing);
  Q.indicator=buttons.find(b=>b.dataset.task===key).querySelector("i");
  buttons.forEach(b=>b.setAttribute("aria-pressed",b.dataset.task===key));
  $("request").replaceChildren(el("span",{},"“"+task.lines[0])," ",el("span",{},task.lines[1]+"”"));
  if(!calm&&Q.playing)$("request").animate([{opacity:.1,transform:"translateY(5px)"},{opacity:1,transform:"translateY(0)"}],{duration:335});
  $("prompt").href="https://github.com/yuxiangwei0808/Neural-Space-Programming/blob/main/prompts/"+task.prompt+".txt";
  $("circuit").setAttribute("aria-label","Circuit schematic showing "+task.groups.map(g=>g[0].toLowerCase()).join(", "));
  $("behavior").setAttribute("aria-label",key==="walk"?"A fly walks toward the flag, stops for the approaching threat and resumes its walk.":key==="nav"?"The navigator follows the remembered cue to the target.":"The chosen odor switches when the reward changes.");
  say("kind","Code excerpts · "+(key==="walk"?"Schematic replay":"Circuit schematic · "+task.kind));
  say("variant",key==="nav"&&!Q.high?"Cue high target":task.button);
  paintSequence();
}
function advance(now){
  const dt=Math.min(.15,(now-(Q.last||now))/1000);
  Q.last=now;
  if(comparison.playing && $("comparison").open && !document.hidden){
    comparison.time=Math.min(7.2,comparison.time+dt);
    if(comparison.time===7.2)comparison.playing=false;
    paintComparison(lanes);
  }
  if(Q.running&&Q.playing){
    Q.clock=Math.min(sequenceTime,Q.clock+dt);
    paintSequence();
    if(Q.clock>=sequenceTime)playAnimation(false);
  }
  requestAnimationFrame(advance);
}
function setupTasks(){
  fetch("assets/gait.json?v=4").then(r=>r.json()).then(rows=>{
    Q.rates=rows;
    paintSequence();
    if($("comparison").open)paintComparison(lanes);
  }).catch(()=>{Q.rates=[];});
  lanes=canvas("lanes",paintComparison);
  circuit=canvas("circuit",drawCircuit);
  behavior=canvas("behavior",drawBehavior);
  buttons.forEach((b,i)=>{
    b.append(el("i"));
    b.onclick=()=>chooseTask(b.dataset.task);
    b.onkeydown=e=>{
      const step={ArrowLeft:-1,ArrowRight:1}[e.key];if(!step)return;
      e.preventDefault();const n=buttons[(i+step+3)%3];n.focus();n.click();
    };
  });
  for(const b of document.querySelectorAll("[data-side]")){
    b.onclick=()=>inspectStep((codeState.step+(b.dataset.side==="prev"?2:1))%3);
  }
  $("comparePlay").onclick=()=>{
    if(comparison.time>=7.2)comparison.time=0;
    comparison.playing=!comparison.playing;
    paintComparison(lanes);
  };
  $("compareTime").oninput=e=>{
    comparison.time=+e.target.value;comparison.playing=false;
    paintComparison(lanes);
  };
  $("compareReplay").onclick=()=>{comparison.time=0;comparison.playing=true;paintComparison(lanes);};
  $("replay").onclick=()=>{Q.playing=true;chooseTask(Q.key,false);};
  $("autoplay").onclick=()=>{
    if(Q.clock>=sequenceTime)$("replay").click();
    else playAnimation(!Q.playing);
  };
  $("variant").onclick=()=>{
    if(Q.key==="walk"){
      $("comparison").showModal();updateVisibility();
      comparison.time=calm?3.9:0;comparison.playing=!calm;paintComparison(lanes);
    }else{
      if(Q.key==="nav")Q.high=!Q.high;
      else Q.swap=Q.reward===0;
      chooseTask(Q.key,false);
      if(Q.playing)Q.clock=introTime;
      paintSequence();
    }
  };
  $("film").onclick=()=>{$("movie").showModal();updateVisibility();$("teaser").play().catch(()=>{});};
  $("hideFilm").onclick=()=>$("movie").close();
  $("movie").onclose=()=>{$("teaser").pause();updateVisibility();};
  $("hideComparison").onclick=()=>$("comparison").close();
  $("comparison").onclose=()=>{comparison.playing=false;updateVisibility();};
  const linkedTask=()=>({"#walk":"walk","#navigation":"nav","#odor":"odor"})[location.hash];
  chooseTask(linkedTask()||"walk");
  addEventListener("hashchange",()=>{
    if(linkedTask()){chooseTask(linkedTask());$("tasks").scrollIntoView({block:"center"});}
  });
  observe($("tasks"),v=>{Q.visible=v;updateVisibility();});
  document.addEventListener("visibilitychange",updateVisibility);
  requestAnimationFrame(advance);
}

/* Recompute both score views from the public per-network records. */
const tasks = {
  odor: ["Odor learning", 0, 0, 34600000],
  nav: ["Navigation", 1013, 600, 1400000],
  walk: ["Walking", 624, 680, null]
};
const series = {gpt:"NSP · GPT", gemini:"NSP · Gemini", trained:"Trained", trained_gpt:"BPTT · GPT cases", trained_gemini:"BPTT · Gemini cases"};
const seriesLabel = (domain,key) => key==="trained" ? domain==="walk"?"Trained · PPO":"Trained · BPTT" : series[key];
const pct = n => (100*n+1e-9).toFixed(1)+"%";
function inspectRuns(domain, key, runs) {
  $("scoreTitle").textContent=tasks[domain][0]+" / "+seriesLabel(domain,key);
  $("scoreBody").replaceChildren(...runs.map(([name,acc,ok])=>el("tr",{},
    ...[name,pct(acc),ok?"Yes":"No"].map(t=>el("td",{textContent:t})))));
  $("raw").href="https://github.com/yuxiangwei0808/Neural-Space-Programming/blob/main/"+(key.startsWith("trained")?"results/baselines/"+domain+".json":"networks/index.csv");
  $("scores").showModal();
  $("scores").querySelector(".scroll").scrollTop=0;
}
function setupResults(data) {
  const buttons=[...document.querySelectorAll("[data-metric]")];
  const definitions={
    acc:"Mean accuracy on each task’s main test of combined behaviors. Failed builds score zero.",
    pass:"Networks that passed every behavior, step size and control test, out of all attempts.",
    sims:"Mean simulations per network before testing, on a logarithmic scale up to 100 million. PPO reports 10 ms control steps, shown separately."
  };
  function show(metric){
    buttons.forEach(b=>b.setAttribute("aria-pressed",b.dataset.metric===metric));
    $("definition").textContent=definitions[metric];
    $("plots").replaceChildren();
    for(const [domain,group] of Object.entries(data)){
      const [name,gpt,gem,trained]=tasks[domain];
      const plot=el("div",{},el("h3",{className:"plotLabel",textContent:name}));
      for(const [key,runs] of Object.entries(group)){
        const n=runs.length, passed=runs.filter(r=>r[2]).length;
        const accuracy=runs.reduce((sum,r)=>sum+r[1],0)/n;
        const count=key==="gpt"?gpt:key==="gemini"?gem:trained;
        const size={acc:accuracy,pass:passed/n,sims:Math.log10(1+count)/8}[metric];
        const value={acc:pct(accuracy),pass:passed+" / "+n,sims:count===null?"468M control steps":count>=1e6?(count/1e6).toFixed(1)+"M":count.toLocaleString("en-US")}[metric];
        const button=el("button",{className:"bar",onclick:()=>inspectRuns(domain,key,runs)},
          el("span",{className:"row"},seriesLabel(domain,key),el("b",{textContent:value})));
        button.setAttribute("aria-label",name+", "+seriesLabel(domain,key)+", "+value+". Open individual scores");
        if(metric!=="sims"||count!==null){
          const bar=el("i",{className:key==="gpt"?"gpt":key==="gemini"?"gem":""});
          bar.style.width=(100*size)+"%";
          button.append(el("span",{className:"line"},bar));
        }
        plot.append(button);
      }
      $("plots").append(plot);
    }
  }
  buttons.forEach(b=>b.onclick=()=>show(b.dataset.metric));
  $("hideScores").onclick=()=>$("scores").close();
  show("acc");
}


const compact=matchMedia("(max-width:970px), (max-height:610px)");
const chapters=[...document.querySelectorAll("[data-lab]")];
const method=[...document.querySelectorAll("#how article")];
let pendingStart=null;
function observe(node,fn){
  new IntersectionObserver(([e])=>fn(e.isIntersecting)).observe(node);
}
function setInstruments(visible){
  const editing=S.tab==="cut";
  $("first").hidden=!editing||visible;
  $("instruments").hidden=!visible;
  $("inspect").hidden=!editing;
  $("inspect").textContent=visible?"← Back to the synapse":"Change the cue or touch →";
  if(editing && !visible && trials.cut)drawFirst();
  if(visible && S.runs.length)render();
}
function showExplanation(tab){
  const article=chapters.find(a=>a.dataset.lab===tab);
  chapters.forEach(a=>a.classList.toggle("active",a===article));
  const [heading,body,result,source]=[...article.children].map(n=>n.cloneNode(true));
  $("explanation").replaceChildren(heading,body,el("details",{},el("summary",{textContent:"See the finding"}),result,source));
}
function onScroll(){
  const point=innerHeight*(innerWidth<=780?.66:.48);
  const [a,b,c]=method.map(node=>node.getBoundingClientRect().top+node.offsetHeight*.32);
  selectStep(point<(a+b)*.5?0:point<(b+c)*.5?1:2);
  if(compact.matches)return;
  const bounds=$("demo").parentElement.getBoundingClientRect();
  if(bounds.top>innerHeight*.65 || bounds.bottom<innerHeight*.25)return;
  const article=chapters.filter(n=>n.getBoundingClientRect().top<=point).at(-1)||chapters[0];
  if(S.tab!==article.dataset.lab)open(article.dataset.lab);
}
function navigate(tab,at=null){
  pendingStart=at;
  open(tab);
  const target=compact.matches?$("demo"):chapters.find(a=>a.dataset.lab===tab);
  target.scrollIntoView({block:"start",behavior:"instant"});
}
function deepLink(){
  const m=location.hash.match(/^#try-(run|cut|rule|reuse)(?:@(\d+(?:\.\d+)?))?$/);
  if(!m)return false;
  navigate(m[1],m[2]?Math.min(END-.05,+m[2]):null);
  return true;
}
function animate(now){
  const dt=Math.min(.08,(now-styleTime)/1000);
  styleTime=now;
  if(H.playing && H.visible && trials.cut){
    H.t+=dt*(H.wide?4.5:H.t>26.85&&H.t<28.1?.53:1.1);
    if(H.wide && H.t>=END-.05){H.t=END-.05; H.playing=false;}
    else if(!H.wide && H.t>=28.9)H.t=24.7;
    drawFirst();
  }
  if(!calm && M.painting)buildDiagram(assembly);
  requestAnimationFrame(animate);
}
function setupLab(){
  arena=canvas("arena",drawArena);
  trace=canvas("trace",drawTrace);
  graph=canvas("graph",drawGraph);
  const tabs=[...document.querySelectorAll("[data-tab]")];
  tabs.forEach((b,i)=>{
    b.onclick=()=>navigate(b.dataset.tab);
    b.onkeydown=e=>{
      const k={ArrowRight:1,ArrowLeft:-1}[e.key];
      if(!k)return;
      e.preventDefault();
      const n=tabs[(i+k+tabs.length)%tabs.length];
      n.focus();n.click();
    };
  });
  $("play").onclick=()=>{
    if(S.t>=END-.06){S.t=0; S.playing=true;}
    else S.playing=!S.playing;
    render();
  };
  $("again").onclick=()=>{
    S.angle=Math.random()*6.283; S.turn=(Math.random()-.5)*6;
    S.seed=1+Math.floor(Math.random()*1e6); S.extra=[];
    S.playing=!calm; simulate();
  };
  $("seek").oninput=e=>{S.t=Math.min(END-.05,+e.target.value); S.playing=false; render();};
  $("inspect").onclick=()=>setInstruments($("instruments").hidden);
  observe($("instruments"),v=>S.seen=v);
  if(!deepLink())open("run");
  addEventListener("hashchange",deepLink);
  addEventListener("resize",onScroll);
  addEventListener("scroll",onScroll,{passive:true});
  onScroll();
}
function reportError(err){
  console.error(err);
  $("outcome").textContent="The simulation could not start. Reload to try again.";
  $("story").hidden=false;
  $("story").textContent=$("outcome").textContent;
}
function start(data){
  D=data;
  worker=new Worker("worker.js");
  worker.onerror=reportError;
  worker.onmessage=e=>{
    const m=e.data;
    if(m.key!=="intro")return received(e);
    trials[m.slot]=Object.assign(m.run,{body:body(m.run)});
    if(m.slot==="base")buildDiagram(assembly);
    if(m.slot==="cut"){$("wire").disabled=$("cut").disabled=false; drawFirst();}
    if(m.slot==="high"||m.slot==="low")paintSequence();
  };
  worker.postMessage({data:D});
  for(const key of ["base","cut"]){
    const L=layouts[key]=layout(D.nets[key],D);
    L.index=Object.fromEntries(D.nets[key].cells.map((c,i)=>[c[0],i]));
  }
  setupFirst();
  assembly=canvas("assembly",buildDiagram);
  observe($("first"),v=>H.visible=v);
  const direct=location.hash.startsWith("#try");
  if(direct)setupLab();
  for(const slot of ["base","cut","high","low"]){
    const episode={...NSP.start(2.28,2.23),cues:[[0,2,slot==="low"?"low":"high"]],
      touches:slot==="base"||slot==="cut"?[[27,"anterior",1,.5]]:[]};
    worker.postMessage({key:"intro",slot,net:slot==="cut"?"cut":"base",episode,seed:30});
  }
  if(!direct)setupLab();
  requestAnimationFrame(tick);
  requestAnimationFrame(animate);
}
document.querySelector(".institutions").onclick=e=>{
  const reveal=document.querySelector(".mast").classList.toggle("reveal");
  e.target.setAttribute("aria-expanded",reveal);
  e.target.textContent="Affiliations "+(reveal?"−":"+");
};
document.querySelector(".copy").onclick=async e=>{
  const b=e.target;
  try{await navigator.clipboard.writeText(b.nextElementSibling.textContent);b.textContent="Copied";}
  catch{
    const r=document.createRange(); r.selectNodeContents(b.nextElementSibling);
    getSelection().removeAllRanges();getSelection().addRange(r);b.textContent="Text selected";
  }
  setTimeout(()=>b.textContent="Copy",1500);
};
setupTasks();
fetch("scores.json").then(r=>r.json()).then(setupResults).catch(()=>{
  $("definition").textContent="Scores could not load. The full results are linked below.";
});
fetch("nets.json").then(r=>r.json()).then(start).catch(reportError);
})();
