import { setupCapabilities } from "./capabilities.js?v=7";
const $ = id => document.getElementById(id), INK = "#17222f", SOFT = "#667483", ORIG = "#2a55a0", EDIT = "#0d9373", RED = "#b8412b";
const {HOLD, HEAD, radiusAt} = NSP, FONT = "Inter, system-ui, sans-serif";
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
  for (const id in at) {
    const v = value ? value(id) : .45, [x, y] = at[id];
    g.beginPath(); g.arc(x, y, r + (value ? 1.6 * v : 0), 0, 7); g.fillStyle = mix("#dbe2e8", INK, v); g.fill();
  }
  if (marks.labels !== false) for (const [name, c, y] of L.labels) {
    const caption = w < 440 ? name.replace(" touch", "") : name;
    text(g, caption, c ? w - 4 : 6, 8 + (h - 16) * y, INK, c ? "right" : "left", "600 12px");
  }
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
let D, assembly, circuit, behavior;
const layouts = {}, trials = {};
const limit = t => Math.max(0, Math.min(1, t));
const ease = t => limit(t)**2 * (3 - 2*limit(t));
const blend = (a,b,t) => a+(b-a)*t;
const atFrame = t => Math.max(0,Math.min(1279,Math.round(t*20)));
const stateAt = (key,t,id) => {
  const run = trials[key], idx=layouts.base.index[id];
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


// Scroll selects a complete picture. A short timed transition always finishes, even if scrolling stops.
const M={step:0,previous:0,changed:-1000};
function selectStep(step){
  if(M.step===step)return;
  M.previous=M.step;
  M.step=step;
  M.changed=performance.now();
  buildDiagram(assembly);
  if(!calm && !M.frame)M.frame=requestAnimationFrame(finishTransition);
}
function finishTransition(){
  buildDiagram(assembly);
  M.frame=M.painting?requestAnimationFrame(finishTransition):0;
}
function buildDiagram({w,h,g}){
  if(!w||!h||!trials.high)return;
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
    drawNetwork({w,h,g},L,id=>stateAt("high",25,id),{at,labels:w>=480});
    if(full<1){
      g.fillStyle="rgba(240,244,243,"+(1-full)+")";
      g.fillRect(0,0,w,h);
    }
  }
  if(full<1){
    g.save();
    g.globalAlpha=1-full;
    label(g,"“Find the high salt level.”",w*.5,h*.155,INK,Math.max(15,21*z));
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
  const captions=["A two-second cue sets the target.","The loop holds the target for 20 seconds.","The memory guides a 196-neuron circuit."];
  $("buildLabel").textContent=captions[M.step];
}


// Each population is a schematic. The fly's six leg groups and pause cells follow
// the clock of the recorded trajectory. Navigation uses the simulator frames.
const examples={
  walk:{
    lines:["Walk to the flag.", "Pause if a threat approaches."],
    model:"GPT-6 Astra",prompt:"walking_turn1", code:"walk/gpt-6-astra_07",
    button:"Compare walks",
    groups:[["Goal memory",.145,.26,11,ORIG],["Pause",.145,.72,9,RED],["Gait",.52,.47,20,"#197d70"],["Legs",.882,.47,6,ORIG]],
    links:[[0,2],[1,2],[2,3]]
  },
  nav:{
    lines:["Remember the target.", "Wait 20 seconds, then find it."],
    model:"GPT-6 Astra",prompt:"navigation_turn1",code:"nav_one_cue/gpt-6-astra_08",
    button:"Cue low target",
    groups:[["Cue",.105,.26,2,ORIG],["Memory",.466,.26,4,"#197d70"],["Sensors",.105,.72,6,ORIG],["Steering",.466,.72,11,ORIG],["Motion",.871,.49,9,"#197d70"]],
    links:[[0,1],[1,3],[2,3],[3,4]]
  },
  odor:{
    lines:["Choose the odor that earns a reward.", "Switch when the other one does."],
    model:"Gemini 4 Neon",prompt:"odor",code:"odor/gemini-4-neon_01",
    button:"Swap reward ↔",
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
  const t=comparison.time;
  $("compareTime").value=t;
  $("compareReplay").hidden=t>=7.2;
  say("comparePlay",comparison.playing?"Pause":t>=7.2?"Replay":"Play");
  if(!w||!h)return;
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
  const k=Math.min(w,h)/20.1, f=Math.min(q.arrival,Q.t*20), x=w/2,y=h/2;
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
  const pos=(i,j=0)=>{
    const {N,B}=q.body, a=Math.floor(i), b=Math.min(q.frames-1,a+1);
    const u=2*(a*N+j), v=2*(b*N+j);
    return [x+k*blend(B[u],B[v],i-a),y-k*blend(B[u+1],B[v+1],i-a)];
  };
  const path=[];
  for(let i=HOLD*20;i<f;i+=2)path.push(pos(i));
  path.push(pos(f));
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
  const route=trials[Q.high?"high":"low"];
  const arrived=route && sec>=5.9;
  if(Q.key==="nav"&&route&&sec>=2.25){
    // Reach the ring once and keep the whole pose, including the tail, at that frame.
    Q.t=blend(HOLD,route.arrival/20,ease((sec-2.25)/3.65));
  }
  const paused=sec>=2.75&&sec<4.44;
  const target=Q.high?"high":"low";
  const odor="AB"[Q.reward];
  const response={
    walk:paused?"Pausing for the threat":sec>6.98?"At the goal":sec>4.44?"Walking again":"Walking",
    nav:Q.t<2?"Cue for "+target+" salt":Q.t<22?"Remembering the target":!arrived?"Following the salt gradient":"At the "+target+" target",
    odor:Q.age<1.4?"Rewarding odor "+odor:"Chooses odor "+odor
  };
  const building=Q.clock<introTime;
  writeCode();
  say("action",building?"":response[Q.key]);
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
  say("prompt",key==="nav"?"Example prompt ↗":"Full prompt ↗");
  $("prompt").href="https://github.com/yuxiangwei0808/Neural-Space-Programming/blob/main/prompts/"+task.prompt+".txt";
  $("circuit").setAttribute("aria-label","Circuit schematic showing "+task.groups.map(g=>g[0].toLowerCase()).join(", "));
  $("behavior").setAttribute("aria-label",key==="walk"?"A replay of the fly walking to the flag, pausing for a threat and walking again.":key==="nav"?"The navigator follows the remembered cue to the target.":"Illustration of the choice switching from one odor to the other as the reward changes.");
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
    acc:"Average accuracy on the main test of combined behaviors. Failed builds score zero.",
    pass:"Networks that passed every required test, out of all attempts.",
    sims:"Average simulations per network before testing (log scale). PPO uses a different unit (10 ms control steps)."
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

const method=[...document.querySelectorAll("#how article")];
function observe(node,fn){
  new IntersectionObserver(([e])=>fn(e.isIntersecting)).observe(node);
}
function onScroll(){
  const point=innerHeight*(innerWidth<=780?.66:.48);
  const [a,b,c]=method.map(node=>node.getBoundingClientRect().top+node.offsetHeight*.32);
  selectStep(point<(a+b)*.5?0:point<(b+c)*.5?1:2);
}
function reportError(error){
  console.error(error);
  say("phase","Could not load");
  say("intro","Reload to run the simulation.");
}
function start(data){
  D=data;
  const worker=new Worker("worker.js");
  const cache=new Map(), pending=new Map();
  worker.onmessage=({data:{key,run}})=>{
    pending.get(key)(run);
    pending.delete(key);
  };
  worker.onerror=reportError;
  worker.postMessage({data});
  // Both sections use identical start conditions. Reuse a simulation across tabs and replays.
  function runTrial(net,cues,touches=[]){
    const key=JSON.stringify([net,cues,touches]);
    if(!cache.has(key)){
      cache.set(key,new Promise(resolve=>{
        pending.set(key,resolve);
        const episode={...NSP.start(2.28,2.23),cues,touches};
        worker.postMessage({key,net,episode,seed:30});
      }));
    }
    return cache.get(key);
  }
  const L=layouts.base=layout(D.nets.base,D);
  L.index=Object.fromEntries(D.nets.base.cells.map((c,i)=>[c[0],i]));
  assembly=canvas("assembly",buildDiagram);
  addEventListener("scroll",onScroll,{passive:true});
  addEventListener("resize",onScroll);
  onScroll();
  setupCapabilities(data,runTrial);
  for(const cue of ["high","low"]){
    runTrial("base",[[0,2,cue]]).then(run=>{
      const target=cue==="high"?.8:.2;
      const arrival=run.c.findIndex(c=>Math.abs(c-target)<.02);
      trials[cue]={...run,body:body(run),arrival:arrival<0?run.frames-1:arrival};
      if(cue==="high")buildDiagram(assembly);
      paintSequence();
    });
  }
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
  $("definition").textContent="Scores unavailable. Use the data link below.";
});
fetch("nets.json").then(r=>r.json()).then(start).catch(reportError);
