const colors = ["#28569c", "#04735e"];
const ink = "#142b3a", red = "#c4482e", quiet = "#526972", dim = "#b2c5c8";
const clamp = n => Math.min(1, Math.max(n,0));
const smooth = x => clamp(x)**2*(3-2*clamp(x));

// The same simulation determines the destination and travel time in both views.
// Allow extra time for a slower arrival, then hold the final pose.
export function navigationRoute(run, windowSeconds=4.9){
  const target=run.c.at(-1)>.5?.8:.2;
  const first=run.c.findIndex(c=>Math.abs(c-target)<.02);
  const arrival=run.t[first<0?run.frames-1:first];
  const travel=windowSeconds-1.55+.8*clamp((arrival-30)/16);
  return {target,arrival,travel,progress:elapsed=>smooth(elapsed/travel)};
}

function fitCanvas(g,ratio,width=400,height=136){
  const {width:x,height:y}=g.canvas;
  g.resetTransform();g.clearRect(0,0,x,y);
  const scale=Math.min(x/width,y/height)||1;
  g.setTransform(scale,0,0,scale,(x-width*scale)/2,(y-height*scale)/2);
  g.lineJoin=g.lineCap="round";
  return {g, size:Math.max(13,Math.min(24,10*ratio/scale))};
}
function dot(g,x,y,r,color,stroke,weight=1){
  g.beginPath();g.arc(x,y,r,0,Math.PI*2);
  if(color){g.fillStyle=color;g.fill();}
  if(stroke){g.strokeStyle=stroke;g.lineWidth=weight;g.stroke();}
}
function label(g,s,x,y,color=ink,size=13,align="center"){
  g.font="500 "+size+"px Inter, sans-serif";
  g.textBaseline="middle";g.textAlign=align;
  g.fillStyle=color;g.fillText(s,x,y);
}
function line(g,x,y,x2,y2,color,w=2,dash=[]){
  g.beginPath();g.moveTo(x,y);g.lineTo(x2,y2);
  g.setLineDash(dash);g.lineWidth=w;g.strokeStyle=color;g.stroke();g.setLineDash([]);
}

// A traveling wave along one tapered outline. Tie its phase to distance so the
// entire animal, including its tail, comes to rest in a stable pose.
function worm(g,x,y,col,distance,turnLeft=false){
  const radius=12, arc=radius*Math.PI, back=[],front=[];
  const shift=turnLeft?radius*(1-2*smooth(distance/(arc+66))):0;
  const phase=distance*.087+.8;
  const heading=turnLeft?Math.PI*clamp(distance/arc):0;
  for(let j=0;j<=32;j++){
    const u=j/32, s=distance-u*66;
    const angle=turnLeft?Math.PI*clamp(s/arc):0;
    const dx=!turnLeft||s<=0?s:s<arc?radius*Math.sin(angle):arc-s;
    const dy=turnLeft?shift-radius*Math.cos(angle):0;
    const amp=turnLeft?1-.65*Math.sin(angle):1;
    const wave=amp*8*Math.sin(u*6.9-phase)*Math.sin(u*2.35);
    const half=1.6+6*(1-u*u)**.72;
    for(const sign of [-1,1]){
      const offset=wave+half*sign;
      (sign===1?front:back).push([x+dx-Math.sin(angle)*offset,y+dy+Math.cos(angle)*offset]);
    }
  }
  const headX=(front[0][0]+back[0][0])/2,headY=(front[0][1]+back[0][1])/2;
  g.beginPath();
  for(const p of front)g.lineTo(...p);
  for(let j=back.length-1;j>=0;j--)g.lineTo(...back[j]);
  g.arc(headX,headY,7.6,heading-Math.PI/2,heading+Math.PI/2);
  g.closePath();g.strokeStyle="#fff";g.lineWidth=4;g.stroke();
  g.fillStyle=col;g.fill();
  g.save();g.translate(headX,headY);g.rotate(heading);
  for(const side of [-1,1])dot(g,2,side*3,1.3,"white");
  g.restore();
}

export function drawNavigation(g,ratio,destination,progress,col=colors[destination>.5?0:1]){
  g.save();
  const {size}=fitCanvas(g,ratio);
  const arrived=progress===1;
  const gradient=g.createLinearGradient(5,0,395,0);
  gradient.addColorStop(0,"#ebf1f7");gradient.addColorStop(1,"#acd9cc");
  g.fillStyle=gradient;
  g.beginPath();g.roundRect(5,36,390,78,11);g.fill();
  for(let a=15;a<395;a+=16){
    for(let b=44;b<111;b+=12){
      if(((a*3+b*13)%397)/397 < a/420)dot(g,a+(b%8)-2,b,1.4,"#497f772d");
    }
  }
  for(const [target,name] of [[.2,"Low salt"],[.8,"High salt"]]){
    const X=27+346*target,chosen=arrived&&destination===target;
    const color=chosen?col:quiet;
    label(g,name,X,17,color,size);
    line(g,X,36,X,114,color,chosen?2:1.2,[3,4]);
    if(chosen)dot(g,X,74,24,col+"14",col+"6b",1.5);
  }
  const left=destination<.5, arc=left?Math.PI*12:0;
  const distance=(346*Math.abs(destination-.5)+arc)*progress;
  if(distance>arc){
    line(g,200,74,200+(left?-1:1)*(distance-arc),74,col,2.5,[4,6]);
    dot(g,200,74,3.6,col);
  }
  worm(g,200,74,col,distance,left);
  g.restore();
}

export function setupCapabilities(data, runTrial){
const $ = id => document.getElementById(id);
const all = selector => Array.from(document.querySelectorAll(selector));
const reduced = matchMedia("(prefers-reduced-motion: reduce)");
const end = NSP.END - .05;
const tests = {
  read: {
    heading:"Input", rows:["High cue", "Low cue"],
    intro:"The model identifies four memory neurons from the wiring. A different pair stays active for each cue.",
    stages:["Memory prediction", "Cue on", "20-second delay", "Navigating"],
    // Animation seconds, then simulation seconds. The opening freeze shows the intervention.
    timing:[[0,0],[1.6,0],[3.4,2],[5.9,22],[10.8,end]],
    result:["In ","46 of 50"," navigators, the model identified both memory and control pathways before simulation."],
    source:"results/circuits/nav.json",
    note:"Both trials use the same circuit. The high and low cues each last two seconds. Rings mark the four neurons the model identified before simulation."
  },
  edit: {
    heading:"Navigator", rows:["Original", "After cut"],
    intro:"Cut one synapse in the touch reflex. Both navigators receive the same tap on the head.",
    stages:["Cutting the synapse","Approaching","Head touch","Response"],
    timing:[[0,25.9],[1.9,25.9],[3.9,27],[5.5,27.12],[8.3,27.73]],
    result:["In ","40 of 40"," eligible cases, the navigator lost the reflex but still found the target."],
    source:"nsp/nav/circuits.py",
    note:"The only change is the connection from AS5 to AS7. The close-up ends during the reversal. The full trial shows that both navigators still reach the target."
  },
  extend: {
    heading:"Navigator", rows:["Original", "New rule"],
    intro:"Adjust two neurons to ignore a brief second cue but follow a longer one.",
    stages:["Adjusting two neurons","First cue","Waiting","Second cue","Remembering","Navigating"],
    timing:[[0,0],[1.6,0],[3.4,2],[4.2,9],[6.2,9.3],[7.5,22],[11.9,end]],
    result:["","40 of 40"," edits kept all six behaviors and added the rule on the first try. Only 8 of 40 rebuilds did both."],
    source:"results/edits/held_out.json",
    note:"The model changed two neurons’ response times, resting potentials, thresholds and biases. All 349 connections stayed in place. The second cue always names the opposite target."
  },
  reuse: {
    heading:"Navigator", rows:["No memory","Donor memory"],
    intro:"Give both navigators a low-salt cue. Only one receives a memory circuit from another network.",
    stages:["Transferring memory","Cue on","20-second delay","Navigating"],
    timing:[[0,0],[3.1,0],[4.8,2],[6.8,22],[11.6,end]],
    result:["Navigators passed without retraining after ","142 of 154"," compatible memory transfers."],
    source:"results/transplant/nav.json",
    note:"The upper circuit has its memory removed. The lower one receives another network’s cue and memory neurons. The close-up groups the donor cells by function."
  }
};
const lanes = colors.map(color => {
  const lane = $("row").content.firstElementChild.cloneNode(true);
  lane.style.setProperty("--series", color);
  $("rows").append(lane);
  const [circuit, motion] = lane.querySelectorAll("canvas");
  const [left, right] = lane.querySelectorAll("figcaption");
  return {circuit, motion, left, right, title:lane.querySelector("h3")};
});
const lerp = (a,b,t) => a+(b-a)*t;
const frame = t => Math.round(Math.min(end,t)*20);
const text = (node, value) => { if (node.textContent !== value) node.textContent = value; };
function select(selector, active) {
  all(selector).forEach((b,i)=>b.setAttribute("aria-pressed",active(b,i)));
}
let mode, demo, timing, duration, length="brief", view=1;
let clock=0, seconds=0, playing=false, finished=false, last=0, ready=false, visible=false, request=0;
let detailPlay=false, detailOnly=false;
const donor = () => $("donor").value;
const isLong = () => length==="long";
function setup(key,seekTime){
  mode=key;
  demo=tests[key];
  timing=demo.timing.map(point=>point.slice());
  if(key==="extend" && isLong()) timing[4][1]=12;
  duration=timing.at(-1)[0];
  $("heading").textContent=demo.heading;
  $("studySource").href="https://github.com/yuxiangwei0808/Neural-Space-Programming/blob/main/"+demo.source;
  $("intro").textContent=demo.intro;
  const score=document.createElement("strong");
  score.textContent=demo.result[1];
  $("result").replaceChildren(demo.result[0],score,demo.result[2]);
  $("duration").hidden=$("direction").hidden=key!=="extend";
  $("transplant").hidden=key!=="reuse";
  $("note").textContent=demo.note;
  select("[data-mode]",b=>b.dataset.mode===key);
  select("[data-length]",b=>b.dataset.length===length);
  select("[data-view]",(_,i)=>i===view);
  const first=$("cue").value;
  const networks={read:["base","base"],edit:["base","cut"],extend:["rule_before","rule_after"],reuse:["removed","from_"+donor()]};
  const token=++request, runs=[];
  ready=finished=detailPlay=detailOnly=false;
  playing=!reduced.matches;
  last=clock=0;
  text($("phase"),"Loading…");
  for (const [i,lane] of lanes.entries()){
    lane.run=null;
    lane.title.textContent=all("[data-view]")[i].textContent=demo.rows[i];
    lane.net=data.nets[networks[key][i]];
    lane.index=new Map(lane.net.cells.map(([id],idx)=>[id,idx]));
    lane.marked={read:data.memory,edit:data.cut[0],extend:data.edited,reuse:i?data.borrowed[donor()]:[]}[key];
    lane.first=key==="read"?["high","low"][i]:key==="reuse"?"low":key==="extend"?first:"high";
    lane.second=first==="high"?"low":"high";
    const cues=[[0,2,lane.first]];
    if(key==="extend")cues.push([9,isLong()?12:9.3,lane.second]);
    const touches=key==="edit"?[[27,"anterior",1,.5]]:[];
    runs.push(runTrial(networks[key][i],cues,touches));
    lane.pose=null;
    lane.left.textContent=lane.right.textContent="";
    for(const c of [lane.circuit,lane.motion])c.getContext("2d").clearRect(0,0,c.width,c.height);
  }
  $("position").value=0;
  controls();
  Promise.all(runs).then(results=>{
    if(token!==request)return;
    results.forEach((run,i)=>{
      const lane=lanes[i];
      lane.run=run;
      mapNetwork(lane);
      if(mode==="extend"){
        const id=lane.index.get(data.edited[lane.second==="high"?0:1]);
        lane.switchTime=run.t.find((t,j)=>t>=9 && run.s[j*run.n+id]>.3)??Infinity;
      }
    });
    if(mode!=="edit")timeApproach();
    ready=true;
    if(seekTime!==undefined){
      $("explore").open=true;
      $("simulation").value=seekTime;
      $("simulation").oninput();
    }else go(reduced.matches?duration:0,playing);
  });
}
// Spend most of the playback on the approach. The unaltered simulation still runs
// to its end in the chart, even after both illustrations have settled.
function timeApproach(){
  const arrivals=new Map();
  for(const lane of lanes){
    const release=demo.timing.at(-2)[0];
    lane.route=navigationRoute(lane.run,duration-release);
    lane.arrival=release+lane.route.travel;
    arrivals.set(lane.route.arrival,lane.arrival);
  }
  for(const [t,at] of [...arrivals].sort(([a],[b])=>a-b)){
    if(t>=end)continue;
    timing.splice(-1,0,[at,t]);
  }
}
function controls(){
  for(const id of ["play","position","labReplay","simulation","playDetail"])$(id).disabled=!ready;
  $("labReplay").hidden=finished;
  const name=finished?"Replay":playing?"Pause":"Play";
  text($("play").querySelector("span"),name);
  if(mode!=="edit")text($("playDetail"),name);
  $("play").setAttribute("aria-label",name);
  $("play").querySelector("path").setAttribute("d",finished?"M3 9a7 7 0 1 1 1 5M3 4v5h5":playing?"M6 4v12M14 4v12":"M5 3l11 7-11 7Z");
}
function go(t,on){
  detailPlay=detailOnly=false;
  clock=Math.max(0,Math.min(duration,t));
  finished=clock===duration;
  playing=on&&!finished;
  last=0;
  controls();
  render();
  schedule();
}
function render(){
  if(!ready)return;
  let j=0;
  while(j<timing.length-2 && clock>=timing[j+1][0])j++;
  const [a,t]=timing[j], [b,u]=timing[j+1];
  const trialTime=seconds;
  seconds=lerp(t,u,(clock-a)/(b-a));
  const phase=demo.stages[j]??(lanes.every(l=>clock>=l.arrival)?"At target":"Navigating");
  text($("phase"),finished?"Complete":phase);
  $("position").value=Math.round(clock/duration*1000);
  for(const [i,lane] of lanes.entries()){
    const f=frame(seconds),run=lane.run;
    const active=id=>run.s[f*run.n+lane.index.get(id)]||0;
    const diagram=drawCircuit(lane,colors[i],i,active);
    const action=drawBehavior(lane,colors[i],i);
    text(lane.left,diagram);
    text(lane.right,action);
    if(lane.circuit.getAttribute("aria-label")!==diagram)lane.circuit.setAttribute("aria-label",diagram);
    if(lane.motion.getAttribute("aria-label")!==action)lane.motion.setAttribute("aria-label",action);
  }
  if(detailOnly)seconds=trialTime;
  if ($("explore").open) details();
}
function animate(now){
  if(!ready||!(playing||detailPlay)||(!visible&&!$("explore").open)||document.hidden){last=0;return;}
  const d=last?Math.min(.15,(now-last)/1000):0;
  last=now;
  if(detailPlay){
    seconds=Math.min(end,seconds+d*Number($("rate").value)*(seconds>26.7&&seconds<28.2?.7:5));
    if(seconds===end)detailPlay=false;
    details();
    return;
  }
  clock=Math.min(duration,clock+d*Number($("rate").value));
  if(clock===duration){playing=false;finished=true;controls();}
  render();
}

// Draw in a common coordinate system so cells stay aligned across the two trials.
const sizes=new Map();
function context(canvas){
  const ratio=Math.min(2.5,window.devicePixelRatio||1);
  if(!sizes.has(canvas))sizes.set(canvas,[Math.round(canvas.clientWidth*ratio),Math.round(canvas.clientHeight*ratio)]);
  const [x,y]=sizes.get(canvas);
  if(canvas.width!==x||canvas.height!==y){canvas.width=x;canvas.height=y;}
  return {g:canvas.getContext("2d"),ratio};
}
function surface(canvas,width,height){
  const {g,ratio}=context(canvas);
  return fitCanvas(g,ratio,width,height);
}
function tip(g,x,y,angle,color,r=6){
  g.save();g.translate(x,y);g.rotate(angle);
  g.beginPath();g.moveTo(0,0);g.lineTo(-r*1.4,-r*.72);g.lineTo(-r*1.4,r*.72);
  g.closePath();g.fillStyle=color;g.fill();g.restore();
}
function cell(g,x,y,r,color,v=0,mark=false){
  const k=clamp(v);
  if(mark)dot(g,x,y,r+6,null,color,1.8);
  if(k>.06) dot(g,x,y,r+4+4*k,color+"23");
  dot(g,x,y,r,"#fcfdfc",k>.06?color:dim,2);
  dot(g,x,y,r*(.33+.58*k),k>.06?color:dim);
  if(k>.38)dot(g,x-1,y-1,r*.32,"#ffffffa8");
}
// A moving pulse follows the curve to the next neuron.
function wire(g,x,y,X,Y,color,activity=0,stop=0){
  const mid=(x+X)/2;
  g.beginPath();g.moveTo(x,y);g.bezierCurveTo(mid,y,mid,Y,X,Y);
  g.lineWidth=activity>0?2.6:1.8;g.strokeStyle=color;g.stroke();
  if(stop)tip(g,X-stop-3,Y,0,color,6);
  if(activity>0){
    const t=activity%1, u=1-t;
    dot(g,u**3*x+3*u*t*mid+t**3*X,u*u*(1+2*t)*y+t*t*(3-2*t)*Y,4.5,color,"white",1.2);
  }
}
function bundle(g,x,y,out,col,v){
  for(let j=-2;j<=2;j++){
    wire(g,x,y,out,y+j*15,col,v);
    cell(g,out,y+j*15,5.3,col,col===dim?0:1);
  }
}
function pair(g,x,y,col,v,mark){
  const color=v>.1?col:dim;
  for(const sign of [1,-1]){
    const h=y+sign*24;
    g.beginPath();g.moveTo(x-35,y);g.bezierCurveTo(x-21,h,x+21,h,x+35,y);
    g.strokeStyle=color;g.lineWidth=2.1;g.stroke();
    tip(g,x+sign*6,y+sign*18,sign===1?0:Math.PI,color,5);
    if(v>.2){
      const t=(clock*1.1+.06)%1;
      dot(g,x+sign*(t-.5)*66,y+sign*72*t*(1-t),3.7,col,"#fff",1);
    }
  }
  for(const dx of [-35,35])cell(g,x+dx,y,10,col,v,mark);
}
function drawCircuit(lane,col,i,activity){
  const {g,size}=surface(lane.circuit);
  const t=seconds, pulse=clock*1.34, y=68;
  if(mode==="read"){
    const cue=t>0&&t<2;
    const predicting=clock<1.6;
    const highlight=1-smooth((clock-1.2)/.85);
    const state=[activity(16),activity(18)];
    for(const j of [0,1]){
      const Y=j?99:37;
      const on=cue && j===i, v=state[j];
      const color=v>.1?col:dim;
      wire(g,93,Y,167,Y,on?col:dim,on?pulse:0,11);
      wire(g,237,Y,315,y,color,v>.1?pulse:0,12);
      label(g,j?"Low":"High",64,Y,j===i?col:quiet,size,"right");
      cell(g,93,Y,9,col,on?1:0);
      pair(g,202,Y,highlight>.2?"#087661":col,v,predicting||v>.1);
    }
    const firing=Math.max(...state)>.4 && t>=22;
    bundle(g,315,y,374,firing?col:dim,firing?pulse:0);
    cell(g,315,y,11,col,firing?1:0);
    return predicting?"Four predicted memory cells":cue?"Cue activates one pair":i?"Low cue remembered":"High cue remembered";
  }
  if(mode==="edit"){
    const split=i?smooth((clock-.55)/.85):0;
    const gap=22*split;
    const fired=t>=27, moving=clock>=5.12;
    // The same signal crosses AS5 in both rows and stops at the gap in the edited one.
    const wave=(clock-3.9)/.39;
    const pulseAt=step=>wave>step&&wave<step+1 ? wave-step : 0;
    const hit=fired?col:dim, back=moving&&!i;
    for(let j=-1;j<=1;j++){
      wire(g,38,y+26*j,136,y,hit,pulseAt(0));
      cell(g,38,y+26*j,8,col,fired?1:0);
    }
    wire(g,136,y,200-gap,y,wave>=1?col:i?red:quiet,pulseAt(1));
    wire(g,200+gap,y,264,y,split||wave<2?dim:hit,split?0:pulseAt(2),18);
    if(split){
      const a=12*split;
      for(const x of [194,206])line(g,x-5,y+a,x+5,y-a,red,3.5);
      label(g,"Cut",200,29,red,size);
    }
    cell(g,136,y,16,col,wave>=1?1:0);
    bundle(g,264,y,362,back?col:dim,back?pulseAt(3):0);
    cell(g,264,y,16,col,back?1:0);
    label(g,"Touch",38,124,quiet,size);
    label(g,"AS5",136,113,ink,size);
    label(g,"AS7",264,113,ink,size);
    label(g,"Reverse",351,124,quiet,size);
    return split>.9?wave>=2?"Reversal signal blocked":"Synapse cut":moving?"Reversal signal passes":"Intact synapse";
  }
  if(mode==="extend"){
    const second=t>=9,stop=isLong()?12:9.3;
    const on=t>0&&(t<2||second&&t<stop);
    const adjusted=i&&clock>.7;
    const switched=second && t>=lane.switchTime;
    const current=second?lane.second:lane.first;
    const remembered=switched?lane.second:lane.first;
    const v=activity(data.edited[current==="high"?0:1]);
    // Both cues are shown at the same time scale. The marker sweeps through each.
    const span=second?stop-9:2, left=10, width=29*span;
    line(g,left,y+15,111,y+15,dim);
    g.strokeStyle=second?red:col;g.lineWidth=3;
    g.beginPath();g.moveTo(left,y+15);g.lineTo(left,y-12);g.lineTo(left+width,y-12);g.lineTo(left+width,y+15);g.stroke();
    if(on)dot(g,left+29*(t-(second?9:0)),y-12,5,ink,"#fff");
    label(g,current==="low"?"Low":"High",50,24,ink,size);
    label(g,Number(span.toFixed(1))+" s",50,116,quiet,size);
    for(const j of [0,1]){
      const cy=j?93:43, value=activity(data.edited[j]);
      wire(g,112,y,174,cy,on&&current===(j?"low":"high")?col:dim,on&&current===(j?"low":"high")?pulse:0);
      wire(g,174,cy,285,y,value>.1?col:dim,value>.1?pulse:0,14);
      cell(g,174,cy,12,col,value,adjusted);
    }
    if(i&&second&&!isLong()){
      const cy=current==="low"?93:43;
      dot(g,174,cy,12,red+"18",red,2);
      line(g,168,cy,180,cy,red,2.4);
    }
    cell(g,285,y,13,col,t>.45?1:v);
    bundle(g,285,y,366,t>=22?col:dim,t>=22?pulse:0);
    label(g,"Target",285,21,quiet,size);
    label(g,t<.45?"—":remembered==="high"?"High":"Low",285,116,col,size);
    return !second?adjusted?"Two neurons adjusted":"Original response":
      i&&!isLong()?"Brief cue ignored":switched?"Target changes":"Second cue";
  }
  const transfer=i?smooth((clock-.8)/1.52):0, linked=i&&clock>2.37;
  const cue=t>0&&t<2, held=linked&&t>.1;
  const bridge=linked?col:dim;
  const donorVisible=i ? 1-smooth(transfer*1.7) : 0;
  for(const s of [-1,1]){
    const Y=y+s*22;
    g.save();
    g.globalAlpha=1-donorVisible;
    line(g,84,Y,linked?169:150,Y,linked&&cue&&s>0?col:bridge,2,linked?[]:[4,6]);
    cell(g,84,Y,9,col,s>0&&cue?1:0);
    g.restore();
    line(g,linked?245:260,Y,317,y,held&&s>0?col:bridge,2,linked?[]:[4,6]);
    if(!linked)dot(g,205,Y,18,null,dim,1.5);
  }
  if(donorVisible){
    g.save();g.globalAlpha=donorVisible;
    for(const dir of [-1,1])for(const j of [-1,0,1]){
      const a=62+dir*51,b=y+21*j;
      line(g,a,b,62+dir*23,y+11*j,quiet,1.7);
      cell(g,a,b,5.5,quiet,.5);
    }
    g.restore();
  }
  if(!linked){
    g.setLineDash([5,5]);g.strokeStyle="#899d9f";g.lineWidth=1.6;
    g.beginPath();g.roundRect(150,15,110,106,14);g.stroke();g.setLineDash([]);
  }
  if(i){
    g.save();
    g.translate(lerp(62,205,transfer),y-24*Math.sin(transfer*Math.PI));
    const scale=.59+.41*transfer;
    g.scale(scale,scale);
    if(transfer<1){
      g.fillStyle="#e4f3ed";g.strokeStyle=col;g.lineWidth=2;
      g.beginPath();g.roundRect(-53,-51,106,102,13);g.fill();g.stroke();
    }
    // Two loops of nine cells in the default Gemini donor.
    for(const sign of [-1,1]){
      const Y=sign*22, active=sign===1&&held, color=active?col:"#79a89c";
      g.beginPath();g.ellipse(0,Y,40,16,0,0,Math.PI*2);g.strokeStyle=color;g.lineWidth=2;g.stroke();
      const count=Math.max(2,Math.round(lane.marked.length/2));
      for(let j=0;j<count;j++){
        const a=j*Math.PI*2/count;
        cell(g,Math.cos(a)*40,Y+Math.sin(a)*16,4.8,color,active?1:0);
      }
      if(active)dot(g,40*Math.cos(clock*5),Y+16*Math.sin(clock*5),4.2,col,"#fff");
    }
    g.restore();
  }
  bundle(g,317,y,373,t>=22?col:dim,t>=22?pulse:0);
  cell(g,317,y,11,col,t>=22?1:0);
  label(g,i&&transfer<.4?"Donor":"Low cue",68,124,quiet,size);
  label(g,"Steer",342,124,quiet,size);
  return i?linked?held?"Low target stored":"Memory connected":transfer?"Inserting donor circuit":"Donor circuit":"Memory removed";
}

function drawBehavior(lane,col,i){
  const r=lane.run,t=seconds;
  const touch=mode==="edit",start=demo.timing.at(-2)[0];
  const progress=touch?null:lane.route.progress(clock-start);
  const arrived=progress===1;
  const status=arrived?lane.route.target>.5?"Reaches high salt":"Reaches low salt":
    progress>0?"Following the gradient":t>2?"Waiting for release":"Waiting";
  // Skip unchanged waiting and resting frames. Scrubbing backwards is deterministic.
  if(!touch&&lane.pose===progress)return status;
  lane.pose=progress;
  if(!touch){
    const {g,ratio}=context(lane.motion);
    drawNavigation(g,ratio,lane.route.target,progress,col);
    return status;
  }
  const {g,size}=surface(lane.motion);
  const at=frame(27),angle=r.th[at],delta=t-27;
  const q=t*20, f=Math.floor(q), y=70;
  const offset=values=>lerp(values[f],values[f+1],q-f)-values[at];
  const dx=offset(r.x)*Math.cos(angle)+offset(r.y)*Math.sin(angle);
  const x=217+dx*286,hit=delta>=0;
  for(let u=25;u<400;u+=25)line(g,u,y-28,u,y+28,"#d8e4e0",1);
  line(g,217,y-33,217,y+35,red,1.65,[3,4]);
  label(g,"Touch",217,18,red,size);
  if(hit){
    dot(g,217,y,14+smooth(delta*3)*19,"#cb462811","#ca4a3566");
    dot(g,217,y,6,red,"#fff",2);
  }
  worm(g,107,y,col,x-107);
  if(delta>.15){
    const s=i?1:-1;
    line(g,217+s*8,117,x,117,col,2.5);
    tip(g,x,117,s===1?0:Math.PI,col,7);
  }
  return delta>.15?i?"Keeps moving forward":"Backs away":hit?"Head touched":"Moving forward";
}
// Lay out each complete network once, in layers from inputs to motor cells.
function mapNetwork(lane){
  const net=lane.net,groups=data.groups;
  const stack=[...groups.cue,...groups.ant_touch,...groups.post_touch,...groups.salt,...groups.proprio_dorsal,...groups.proprio_ventral];
  const out=new Set([...groups.motor_fwd,...groups.motor_bwd,...groups.motor_dorsal,...groups.motor_ventral]);
  const next=new Map(net.cells.map(([n])=>[n,[]]));
  const levels=new Map(stack.map(id=>[id,0]));
  for(const [a,b] of net.chem)next.get(a).push(b);
  for(const [a,b] of net.gap){next.get(a).push(b);next.get(b).push(a);}
  for(const a of stack)for(const b of next.get(a)||[]){
    if(!levels.has(b)){levels.set(b,levels.get(a)+1);stack.push(b);}
  }
  const rows=Array.from({length:14},()=>[]);
  let outIndex=0;
  const inner=Array.from(next.keys()).filter(id=>{
    if(out.has(id))rows[11+Math.floor(outIndex++/18)].push(id);
    else if(levels.get(id)===0)rows[0].push(id);
    else return true;
    return false;
  }).sort((a,b)=>(levels.get(a)??100)-(levels.get(b)??100));
  inner.forEach((id,i)=>rows[1+Math.floor(10*i/inner.length)].push(id));
  const at=[];
  rows.forEach((row,i)=>row.forEach((id,j)=>at[id]=[18+Math.min(11,i)*39+Math.max(0,i-11)*16,12+(j+.5)*218/row.length]));
  lane.at=at;
}
function details(){
  if(mode==="edit")text($("playDetail"),playing||detailPlay?"Pause":seconds>=end?"Replay":"Play");
  const lane=lanes[view],net=lane.net;
  const a=surface($("network"),500,248).g;
  const at=lane.at;
  for(const [u,v,w] of [...net.chem,...net.gap]){
    const cut=mode==="edit"&&u===34&&v===36;
    line(a,...at[u],...at[v],cut?red:w<0?"#b8412b44":"#355c8f38",cut?2.8:.95);
  }
  if(mode==="edit"&&view===1)line(a,...at[34],...at[36],red,1.8,[2,4]);
  for(const [id,idx] of lane.index){
    const v=lane.run.s[frame(seconds)*lane.run.n+idx];
    const [x,y]=at[id];
    dot(a,x,y,3.3+v*1.5,"#cfdadf");
    a.globalAlpha=clamp(v);dot(a,x,y,4.8,ink);a.globalAlpha=1;
    if(lane.marked.includes(id))dot(a,x,y,6.9,null,colors[view],1.9);
  }
  text($("networkLabel"),net.cells.length+" neurons · "+(net.chem.length+net.gap.length)+" connections. Darker cells are more active.");
  const {g,size}=surface($("chart"),490,248);
  const speed=mode==="edit";
  const x=t=>45+t/64*423, Y=v=>speed?120-v*140:194-v*152;
  g.fillStyle="#eef2f0";g.fillRect(45,38,x(NSP.HOLD)-45,160);
  for(const [v,word] of speed?[[.35,"Fwd"],[0,"Still"],[-.45,"Back"]]:[[.8,"High"],[.2,"Low"]]){
    line(g,45,Y(v),468,Y(v),dim,1,[4,4]);
    label(g,word,39,Y(v),quiet,size,"right");
  }
  for(const u of [0,16,32,48,64])label(g,u+" s",x(u),220,quiet,size);
  if(speed)line(g,x(27),40,x(27),195,red,2);
  else{
    g.fillStyle=ink;g.fillRect(45,38,x(2)-45,160);
    if(mode==="extend")g.fillRect(x(9),38,Math.max(3,x(isLong()?12:9.3)-x(9)),160);
  }
  for(const [i,row] of lanes.entries()){
    const run=row.run,values=speed?run.vel:run.c;
    label(g,demo.rows[i],i?465:45,14,colors[i],size,i?"right":"left");
    g.beginPath();
    for(let n=0;n<run.frames;n++)g.lineTo(x(run.t[n]),Y(values[n]));
    g.lineWidth=i?2.4:3.7;g.strokeStyle=colors[i];g.stroke();
    dot(g,x(seconds),Y(values[frame(seconds)]),5,colors[i],"white",1.4);
  }
  line(g,x(seconds),32,x(seconds),202,ink,1.45);
  text($("chartLabel"),speed?"Forward speed · Head touch at 27 s":"Salt level at the nose · Shaded interval before release");
  text($("time"),seconds.toFixed(2)+" s");
  $("simulation").value=seconds;
}
function followLink(){
  const m=location.hash.match(/^#try-(read|edit|extend|reuse|run|cut|rule)(?:@(\d+(?:\.\d+)?))?$/);
  if(!m)return false;
  setup(({run:"read",cut:"edit",rule:"extend"})[m[1]]||m[1],m[2]);
  $("try").scrollIntoView({block:"start"});
  return true;
}
function bind(){
  all("[data-mode]").forEach((b,i,buttons)=>{
    b.onclick=()=>{
      if(mode===b.dataset.mode)return go(0,true);
      history.replaceState(null,"","#try-"+b.dataset.mode);
      setup(b.dataset.mode);
    };
    b.onkeydown=e=>{
      if(!["ArrowRight","ArrowLeft"].includes(e.key))return;
      e.preventDefault();
      const next=buttons[(i+(e.key==="ArrowRight"?1:3))%4];
      next.focus();next.click();
    };
  });
  all("[data-length]").forEach(b=>b.onclick=()=>{length=b.dataset.length;setup(mode);});
  all("[data-view]").forEach((b,i)=>b.onclick=()=>{
    view=i;select("[data-view]",(_,k)=>i===k);
    if(ready)details();
  });
  $("cue").onchange=$("donor").onchange=()=>setup(mode);
  $("position").oninput=e=>go(e.target.value/1000*duration,false);
  $("play").onclick=()=>go(finished?0:clock,!playing);
  $("playDetail").onclick=()=>{
    if(mode!=="edit")return $("play").click();
    if(playing)return go(clock,false);
    detailOnly=true;
    detailPlay=!detailPlay;
    if(seconds>=end)seconds=0;
    last=0;
    details();schedule();
  };
  $("labReplay").onclick=()=>go(0,true);
  $("simulation").max=end;
  $("simulation").oninput=()=>{
    const t=+$("simulation").value;
    const j=timing.findIndex(([,u])=>u>t);
    let position=duration;
    if(j===0)position=0;
    else if(j>0){
      const [a,u]=timing[j-1], [b,v]=timing[j];
      position=lerp(a,b,(t-u)/(v-u));
    }
    // The reflex close-up shows just the touch. The detailed view spans the full trial.
    go(position,false);
    if(mode==="edit" && (t<timing[0][1]||t>timing.at(-1)[1])){
      detailOnly=true; seconds=t;details();
    }
  };
  $("explore").ontoggle=()=>{
    if(!ready)return;
    sizes.clear();
    if(!$("explore").open && detailOnly)go(clock,false);
    else if($("explore").open){details();schedule();}
  };
  addEventListener("hashchange",followLink);
  const resize=new ResizeObserver(()=>{
    sizes.clear();
    for(const lane of lanes)lane.pose=null;
    render();
  });
  for(const canvas of all("#try canvas"))resize.observe(canvas);
  new IntersectionObserver(([e])=>{
    visible=e.intersectionRatio>=.2;
    last=0;
    schedule();
  },{threshold:.2}).observe($("stage"));
  document.fonts.ready.then(()=>{for(const lane of lanes)lane.pose=null;render();});
  document.addEventListener("visibilitychange",()=>{last=0;schedule();});
  reduced.addEventListener("change",()=>{if(ready&&reduced.matches)go(duration,false);});
}
let raf=0;
function schedule(){
  if(raf||!ready||!(playing||detailPlay)||document.hidden||!(visible||$("explore").open))return;
  raf=requestAnimationFrame(now=>{raf=0;animate(now);schedule();});
}
for(const id of data.donors){
  const name=id.replace("gemini-4-neon","Gemini 4 Neon").replace("gpt-6-astra","GPT-6 Astra").replace("gpt-6.1-sol","GPT-6.1 Sol").replace("_"," · ");
  $("donor").append(new Option(name,id));
}
$("donor").value="gemini-4-neon_09";
bind();
if(!followLink())setup("read");
}
