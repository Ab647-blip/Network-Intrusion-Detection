const $ = id => document.getElementById(id);
let stepTimer = null, graphTimer = null, rateTimer = null;
let flows = [], idx = 0, injectQueue = [];
let counts = {}, attacks = 0, benign = 0, running = false;
let rateHist = new Array(30).fill(0), flowsThisTick = 0;

// ---- live connection graph state ----
const G = { edges: [], cap: 90 };

function shortName(ep){ return ep.length > 22 ? ep.slice(0, 21) + "…" : ep; }

function whyTag(f){
  if(!f.attack) return "normal traffic";
  const p = f.pred.toLowerCase();
  if(p.includes("portscan")) return "scanning many ports";
  if(p.includes("ddos") || p.includes("dos")) return "flooding one service";
  if(p.includes("bot")) return "beaconing to C&C server";
  if(p.includes("patator")) return "password brute-force";
  if(p.includes("web attack")) return "malicious web request";
  if(p.includes("heartbleed")) return "memory-leak exploit";
  if(p.includes("infiltration")) return "internal compromise";
  return "anomalous flow";
}

async function loadWindows(){
  const list = await (await fetch("/api/windows")).json();
  $("windowSelect").innerHTML = list.map(w =>
    `<option value="${w.id}">${w.label} — ${w.flows.toLocaleString()} flows, ${w.attacks.toLocaleString()} attacks</option>`).join("");
}
async function loadAttacks(){
  const list = await (await fetch("/api/attack_types")).json();
  $("attackType").innerHTML = list.map(a => `<option value="${a}">${a}</option>`).join("");
}

function resetUI(){
  clearTimeout(stepTimer); clearInterval(graphTimer); clearInterval(rateTimer);
  flows = []; idx = 0; injectQueue = []; counts = {}; attacks = 0; benign = 0;
  rateHist = new Array(30).fill(0); flowsThisTick = 0;
  G.edges = [];
  $("feedBody").innerHTML = "";
  $("bars").innerHTML = "";
  $("tFlows").textContent = "0"; $("tAttacks").textContent = "0";
  $("tBenign").textContent = "0"; $("tTop").textContent = "—";
  drawSpark(); drawGraph();
  $("graphCallout").textContent = "Building connection graph…";
  $("graphCallout").className = "graph-callout";
  $("spotNote").textContent = "Waiting for traffic…"; $("spotNote").className = "spot-note";
  ["spDurFill","spPpsFill","spPszFill"].forEach(id => { const e=$(id); e.style.width="50%"; e.className="spot-fill"; });
  ["spDurVal","spPpsVal","spPszVal"].forEach(id => $(id).innerHTML = "—");
}

function setBanner(cls, main, sub){
  $("banner").className = "banner " + cls;
  $("bannerMain").textContent = main;
  $("bannerSub").textContent = sub || "";
}

// ---- sparkline ----
function drawSpark(){
  const w=170,h=44,n=rateHist.length, max=Math.max(...rateHist,1);
  const pts = rateHist.map((v,i)=>`${(i/(n-1))*w},${h-(v/max)*(h-4)-2}`).join(" ");
  const hot = rateHist.slice(-5).reduce((a,b)=>a+b,0) > 14;
  const col = hot ? "#ff5c6c" : "#2ad8a0";
  $("spark").innerHTML = `<polygon fill="${col}" points="0,${h} ${pts} ${w},${h}"/><polyline points="${pts}" stroke="${col}"/>`;
}
function tickRate(){ rateHist.push(flowsThisTick); if(rateHist.length>30) rateHist.shift(); flowsThisTick=0; drawSpark(); }

// ---- spotlight ----
function updateSpotlight(f){
  const atk=f.attack;
  const set=(id,bar)=>{ const e=$(id); e.style.width=Math.max(4,bar*100)+"%";
    const far=Math.abs(bar-0.5)>0.2; e.className="spot-fill "+(atk&&far?"high":(!atk?"low":"")); };
  set("spDurFill",f.dur_bar); set("spPpsFill",f.pps_bar); set("spPszFill",f.psz_bar);
  $("spDurVal").innerHTML=`${f.dur.toLocaleString()} μs<span class="sub">${f.dur_ratio.toFixed(2)}× normal</span>`;
  $("spPpsVal").innerHTML=`${f.pps.toLocaleString()}<span class="sub">${f.pps_ratio.toFixed(2)}× normal</span>`;
  $("spPszVal").innerHTML=`${f.psz.toLocaleString()} B<span class="sub">${f.psz_ratio.toFixed(2)}× normal</span>`;
  const note=$("spotNote");
  if(atk){
    const r=[];
    if(f.pps_ratio>3) r.push(`packet rate ${f.pps_ratio.toFixed(1)}× normal`);
    if(f.dur_ratio<0.3) r.push("very short flows");
    else if(f.dur_ratio>3) r.push("abnormally long flows");
    if(f.psz_ratio<0.4) r.push("tiny packets");
    note.textContent = `${f.pred}: ` + (r.length ? r.join(", ") : "pattern matches known attack");
    note.className="spot-note attack";
  } else { note.textContent="Flow sits within the normal range on every feature."; note.className="spot-note"; }
}

// ---- breakdown bars ----
function renderBars(){
  const e=Object.entries(counts).sort((a,b)=>b[1]-a[1]);
  const max=Math.max(...e.map(x=>x[1]),1);
  $("bars").innerHTML=e.map(([n,c])=>{const a=n!=="BENIGN";
    return `<div class="bar-row"><div class="bar-name">${n}</div>
      <div class="bar-track"><div class="bar-fill ${a?"attack":"benign"}" style="width:${(c/max*100).toFixed(1)}%"></div></div>
      <div class="bar-val">${c.toLocaleString()}</div></div>`;}).join("");
}

// ---- live graph ----
function pushEdge(f){
  G.edges.push({ s:`${f.src}:${f.sport}`, d:`${f.dst}:${f.dport}`, attack:f.attack });
  if(G.edges.length > G.cap) G.edges.shift();
}
function hashAngle(s){ let h=0; for(const c of s) h=(h*31+c.charCodeAt(0))>>>0; return h; }

function drawGraph(){
  const svg=$("graphSvg"); const W=600,H=430, cx=300, cy=210;
  if(!G.edges.length){ svg.innerHTML=""; return; }

  const deg={}, atkNode={};
  G.edges.forEach(e=>{ deg[e.s]=(deg[e.s]||0)+1; deg[e.d]=(deg[e.d]||0)+1;
    if(e.attack){ atkNode[e.s]=1; atkNode[e.d]=1; } });

  // hub: prefer the busiest attack-involved endpoint, else busiest overall
  const nodes=Object.keys(deg);
  const atkNodes=nodes.filter(n=>atkNode[n]);
  const pool = atkNodes.length ? atkNodes : nodes;
  const hub = pool.reduce((a,b)=> deg[b]>deg[a]?b:a, pool[0]);

  const nbrs=[...new Set(G.edges.filter(e=>e.s===hub||e.d===hub).map(e=> e.s===hub?e.d:e.s))].slice(0,46);
  const others=nodes.filter(n=> n!==hub && !nbrs.includes(n));

  const pos={}; pos[hub]=[cx,cy];
  nbrs.forEach((n,i)=>{ const a=(i/nbrs.length)*2*Math.PI; pos[n]=[cx+Math.cos(a)*150, cy+Math.sin(a)*150]; });
  others.forEach(n=>{ const h=hashAngle(n); const a=(h%360)*Math.PI/180; const r=188+(h%36);
    pos[n]=[cx+Math.cos(a)*r, cy+Math.sin(a)*r]; });

  let s="";
  // edges: benign first, attack on top
  const order=[...G.edges].sort((a,b)=>(a.attack?1:0)-(b.attack?1:0));
  order.forEach(e=>{ const p=pos[e.s],q=pos[e.d]; if(!p||!q) return;
    s+=`<line class="${e.attack?"attack":"benign"}" x1="${p[0].toFixed(1)}" y1="${p[1].toFixed(1)}" x2="${q[0].toFixed(1)}" y2="${q[1].toFixed(1)}"/>`; });
  // nodes
  for(const n in pos){ const [x,y]=pos[n]; const isHub=n===hub;
    const r=isHub?10:Math.min(7, 2.5+(deg[n]||1)*0.5);
    const cls=(atkNode[n]?"atk":"ben")+(isHub?" hub":"");
    s+=`<circle class="${cls}" cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="${r.toFixed(1)}"/>`; }
  // hub label
  const [hx,hy]=pos[hub];
  s+=`<text x="${hx}" y="${(hy-16).toFixed(1)}" text-anchor="middle">${shortName(hub)}</text>`;
  svg.innerHTML=s;

  // callout
  const inHub=G.edges.filter(e=>e.d===hub).length;
  const outHub=G.edges.filter(e=>e.s===hub).length;
  const anyAtk=G.edges.some(e=>e.attack);
  const co=$("graphCallout");
  if(!anyAtk){
    co.className="graph-callout";
    co.textContent="Normal traffic — connections fan out to many separate services. No single endpoint is under pressure.";
  } else if(inHub >= outHub*1.4){
    co.className="graph-callout attack";
    co.textContent=`Fan-in — ${inHub} flows converging on ${shortName(hub)}. Many sources hitting one service is the flood/DoS signature; this concentrated structure is exactly what the graph model keys on.`;
  } else if(outHub >= inHub*1.4){
    co.className="graph-callout attack";
    co.textContent=`Fan-out — ${shortName(hub)} reaching ${outHub} endpoints. One host spraying many targets is the port-scan signature.`;
  } else {
    co.className="graph-callout attack";
    co.textContent=`Attack cluster forming around ${shortName(hub)} — dense, repetitive connections unlike normal traffic.`;
  }
}

// ---- feed ----
function emit(f){
  const body=$("feedBody"); const atk=f.attack;
  const tr=document.createElement("tr"); tr.className="row-in"+(atk?" attack":"");
  tr.innerHTML=`<td>${f.i}</td><td>${f.src}</td><td>${f.dst}</td><td>${f.dport}</td>
    <td><span class="pill ${atk?"bad":"ok"}">${f.pred}</span> <span class="conf">${f.conf}</span></td>
    <td class="why ${atk?"bad":""}">${whyTag(f)}</td>`;
  body.prepend(tr);
  while(body.children.length>60) body.removeChild(body.lastChild);
  flowsThisTick++;
  pushEdge(f);
}

function step(){
  if(!running) return;
  const f = injectQueue.length ? injectQueue.shift() : flows[idx++];
  if(!f){ finish(); return; }
  counts[f.pred]=(counts[f.pred]||0)+1;
  if(f.attack) attacks++; else benign++;
  emit(f); updateSpotlight(f); renderBars();
  $("tFlows").textContent=(attacks+benign).toLocaleString();
  $("tAttacks").textContent=attacks.toLocaleString();
  $("tBenign").textContent=benign.toLocaleString();
  const top=Object.entries(counts).filter(e=>e[0]!=="BENIGN").sort((a,b)=>b[1]-a[1])[0];
  $("tTop").textContent=top?top[0]:"none";
  if(f.attack) setBanner("alert",`⚠ ATTACK — ${f.pred}`,`${attacks.toLocaleString()} attacks detected across ${(attacks+benign).toLocaleString()} flows`);
  else if(attacks===0) setBanner("normal","✓ NORMAL traffic",`${benign.toLocaleString()} flows analyzed, no threats`);
  stepTimer=setTimeout(step, 1000/Number($("speed").value));
}

function startStream(payload){
  resetUI();
  flows=payload.flows; running=true;
  $("startBtn").disabled=true; $("stopBtn").disabled=false;
  $("injectBtn").disabled=false; $("windowSelect").disabled=true;
  rateTimer=setInterval(tickRate,1000);
  graphTimer=setInterval(drawGraph,500);
  step();
}

function finish(){
  running=false;
  clearTimeout(stepTimer); clearInterval(rateTimer); clearInterval(graphTimer);
  drawGraph();
  $("startBtn").disabled=false; $("stopBtn").disabled=true;
  $("injectBtn").disabled=true; $("windowSelect").disabled=false;
  const total=attacks+benign;
  if(attacks>0) setBanner("alert",`⚠ ${attacks.toLocaleString()} ATTACKS DETECTED`,`Analysis of ${total.toLocaleString()} flows complete`);
  else setBanner("normal","✓ ALL CLEAR",`No threats in ${total.toLocaleString()} flows`);
}

async function startDemo(){
  const fd=new FormData(); fd.append("window_id",$("windowSelect").value);
  setBanner("idle","Analyzing…","");
  const json=await (await fetch("/api/predict",{method:"POST",body:fd})).json();
  if(json.error){ setBanner("alert","Error",json.error); return; }
  startStream(json);
}
async function injectAttack(){
  const fd=new FormData(); fd.append("attack_type",$("attackType").value);
  const json=await (await fetch("/api/inject",{method:"POST",body:fd})).json();
  if(json.error){ alert(json.error); return; }
  injectQueue.push(...json.flows);
}

$("startBtn").onclick=startDemo;
$("stopBtn").onclick=finish;
$("injectBtn").onclick=injectAttack;
loadWindows(); loadAttacks();