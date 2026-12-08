"""Genera report/uso-vm.html: uso de CPU y GPU de la VM durante la sensibilidad ASR."""
import json, os, pathlib

T = pathlib.Path(os.environ["TEMP"])
HERE = pathlib.Path(__file__).resolve().parent
data = json.loads((T / "vm-usage.json").read_text(encoding="utf-8"))
data["gpu"] = data["gpu"][:-1]  # descarta el ultimo minuto incompleto

BLOCK_LABEL = {
    "p1_validation": "F1 val.", "p1_campaign": "F1 campaña", "p2a_validation": "2A val.",
    "p2a_private": "2A priv.", "p2b_lossy": "2B-Lite pérdidas", "p2c_diagnostic": "2C diag.",
    "p2c_main": "2C principal", "smoke_largev3": "humo",
}
spans, order = {}, []
for g in data["gpu"]:
    for b in g["blocks"].split("|"):
        if b not in spans:
            spans[b] = [g["t"], g["t"]]; order.append(b)
        spans[b][1] = g["t"]
phases = [{"key": b, "label": BLOCK_LABEL.get(b, b), "t0": spans[b][0], "t1": spans[b][1]}
          for b in order if b in BLOCK_LABEL]

html = """<!doctype html>
<html lang="es"><head><meta charset="utf-8">
<title>Uso de la VM · sensibilidad ASR large-v3</title>
<style>
  :root { color-scheme: light dark; }
  body { margin:0; font:14px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif;
         background:#fcfcfb; color:#0b0b0b; }
  .viz-root { --surface-1:#fcfcfb; --text-primary:#0b0b0b; --text-secondary:#52514e; --text-muted:#8a8880;
              --grid:#e7e6e2; --axis:#c9c7c1; --series-gpu:#2a78d6; --series-cpu:#eb6834; --band:#f1f0ec;
              max-width:1080px; margin:0 auto; padding:28px 24px 40px; }
  h1 { font-size:20px; margin:0 0 6px; letter-spacing:-0.01em; }
  p.sub { margin:0 0 4px; color:var(--text-secondary); max-width:70ch; }
  p.note { margin:2px 0 20px; color:var(--text-muted); font-size:12.5px; max-width:78ch; }
  .legend { display:flex; gap:20px; align-items:center; margin:0 0 6px 0; }
  .legend span { display:inline-flex; align-items:center; gap:7px; color:var(--text-secondary); font-size:13px; }
  .swatch { width:14px; height:2.5px; border-radius:2px; display:inline-block; }
  svg { width:100%; height:auto; display:block; }
  .grid line { stroke:var(--grid); stroke-width:1; }
  .axis line, .axis path { stroke:var(--axis); stroke-width:1; }
  .axis text, .tick text { fill:var(--text-muted); font-size:11.5px; }
  .lbl { fill:var(--text-secondary); font-size:12px; font-weight:600; }
  .phase rect { fill:var(--band); }
  .phase text { fill:var(--text-muted); font-size:10.5px; }
  .crosshair { stroke:var(--axis); stroke-width:1; stroke-dasharray:3 3; }
  .tip { position:absolute; pointer-events:none; background:var(--surface-1); color:var(--text-primary);
         border:1px solid var(--axis); border-radius:8px; padding:8px 10px; font-size:12.5px;
         box-shadow:0 4px 14px rgba(0,0,0,.10); opacity:0; transition:opacity .08s; min-width:158px; }
  .tip b { font-weight:600; }
  .tip .row { display:flex; justify-content:space-between; gap:14px; }
  .tip .dot { width:8px;height:8px;border-radius:50%;display:inline-block;margin-right:6px; }
  details { margin-top:22px; }
  summary { cursor:pointer; color:var(--text-secondary); font-size:13px; }
  table { border-collapse:collapse; margin-top:12px; font-size:12.5px; }
  th,td { text-align:right; padding:3px 10px; border-bottom:1px solid var(--grid); }
  th:first-child, td:first-child { text-align:left; }
  @media (prefers-color-scheme: dark) {
    body { background:#1a1a19; color:#fff; }
    .viz-root { --surface-1:#1a1a19; --text-primary:#fff; --text-secondary:#c3c2b7; --text-muted:#8f8e86;
                --grid:#2e2e2c; --axis:#4a4945; --series-gpu:#3987e5; --series-cpu:#d95926; --band:#242423; }
  }
</style></head>
<body><div class="viz-root">
<h1>Uso de la VM durante la sensibilidad ASR con Whisper large-v3</h1>
<p class="sub">Instancia <code>g6.2xlarge</code> (8 vCPU, NVIDIA L4) en eu-south-2, 12 de septiembre de 2026, hora UTC.</p>
<p class="note">GPU: fracción de cada minuto ocupada transcribiendo, reconstruida con el tiempo medido de cada
transcripción del propio lote (resolución de 1 minuto). No hay histórico de GPU en CloudWatch, así que esta
serie es derivada del trabajo real, no una lectura del contador de la tarjeta. CPU: media de CloudWatch a
5 minutos sobre las 8 vCPU; el proceso de transcripción es de un solo hilo, por lo que satura la GPU sin
saturar la CPU.</p>
<div class="legend">
  <span><i class="swatch" style="background:var(--series-gpu)"></i>GPU ocupada</span>
  <span><i class="swatch" style="background:var(--series-cpu)"></i>CPU (CloudWatch)</span>
</div>
<div id="wrap" style="position:relative">
  <svg id="chart" viewBox="0 0 1000 420" role="img" aria-label="Uso de CPU y GPU de la VM"></svg>
  <div class="tip" id="tip"></div>
</div>
<details><summary>Ver los datos en tabla</summary><div id="tbl"></div></details>
<script>
const DATA = __DATA__;
const PHASES = __PHASES__;
const S = {l:52, r:96, t:16, b:64, w:1000, h:420};
const iw = S.w - S.l - S.r, ih = S.h - S.t - S.b;
const tmin = Math.min(...DATA.gpu.map(d=>Date.parse(d.t)), ...DATA.cpu.map(d=>Date.parse(d.t)));
const tmax = Math.max(...DATA.gpu.map(d=>Date.parse(d.t)), ...DATA.cpu.map(d=>Date.parse(d.t)));
const x = t => S.l + (Date.parse(t)-tmin)/(tmax-tmin)*iw;
const y = v => S.t + ih - (v/100)*ih;
const svg = document.getElementById('chart');
const ns = 'http://www.w3.org/2000/svg';
const el = (n,a={},txt) => { const e=document.createElementNS(ns,n);
  for (const k in a) e.setAttribute(k,a[k]); if(txt!=null) e.textContent=txt; svg.appendChild(e); return e; };
const hhmm = ms => new Date(ms).toISOString().slice(11,16);

// franja de fases
PHASES.forEach((p,i)=>{
  const x0=x(p.t0), x1=Math.max(x(p.t1), x0+2);
  const g=document.createElementNS(ns,'g'); g.setAttribute('class','phase'); svg.appendChild(g);
  const r=document.createElementNS(ns,'rect');
  r.setAttribute('x',x0); r.setAttribute('y',S.t+ih+26); r.setAttribute('width',Math.max(x1-x0-2,1));
  r.setAttribute('height',13); r.setAttribute('rx',3); g.appendChild(r);
  if (x1-x0 > 46) { const tx=document.createElementNS(ns,'text');
    tx.setAttribute('x',(x0+x1)/2); tx.setAttribute('y',S.t+ih+35.5); tx.setAttribute('text-anchor','middle');
    tx.textContent=p.label; g.appendChild(tx); }
});
// rejilla y eje y
[0,25,50,75,100].forEach(v=>{
  el('line',{x1:S.l,x2:S.l+iw,y1:y(v),y2:y(v),class:'grid'});
  el('text',{x:S.l-10,y:y(v)+4,'text-anchor':'end',class:'tick'},v+'%');
});
// eje x cada 20 min
for(let t=Math.ceil(tmin/1200000)*1200000;t<=tmax;t+=1200000){
  el('line',{x1:x(new Date(t).toISOString()),x2:x(new Date(t).toISOString()),y1:S.t+ih,y2:S.t+ih+5,class:'axis'});
  el('text',{x:x(new Date(t).toISOString()),y:S.t+ih+19,'text-anchor':'middle',class:'tick'},hhmm(t));
}
el('line',{x1:S.l,x2:S.l+iw,y1:S.t+ih,y2:S.t+ih,class:'axis'});
const path = (pts,color) => el('path',{d:pts.map((p,i)=>(i?'L':'M')+p[0].toFixed(1)+' '+p[1].toFixed(1)).join(' '),
  fill:'none',stroke:color,'stroke-width':2,'stroke-linejoin':'round','stroke-linecap':'round'});
path(DATA.gpu.map(d=>[x(d.t),y(d.gpu)]),'var(--series-gpu)');
path(DATA.cpu.map(d=>[x(d.t),y(d.avg)]),'var(--series-cpu)');
// etiquetas directas al final de cada linea
const lastG=DATA.gpu[DATA.gpu.length-1], lastC=DATA.cpu[DATA.cpu.length-1];
el('text',{x:x(lastG.t)+8,y:y(lastG.gpu)+4,class:'lbl',fill:'var(--series-gpu)'},'GPU');
el('text',{x:x(lastC.t)+8,y:y(lastC.avg)+4,class:'lbl',fill:'var(--series-cpu)'},'CPU');
// capa de interaccion
const ch = el('line',{x1:0,x2:0,y1:S.t,y2:S.t+ih,class:'crosshair',opacity:0});
const mg = el('circle',{r:4.5,fill:'var(--series-gpu)',stroke:'var(--surface-1)','stroke-width':2,opacity:0});
const mc = el('circle',{r:4.5,fill:'var(--series-cpu)',stroke:'var(--surface-1)','stroke-width':2,opacity:0});
const tip=document.getElementById('tip'), wrap=document.getElementById('wrap');
const near=(arr,ms)=>arr.reduce((a,b)=>Math.abs(Date.parse(b.t)-ms)<Math.abs(Date.parse(a.t)-ms)?b:a);
el('rect',{x:S.l,y:S.t,width:iw,height:ih,fill:'transparent'}).addEventListener('mousemove',ev=>{
  const bb=svg.getBoundingClientRect(), sx=(ev.clientX-bb.left)*S.w/bb.width;
  const ms=tmin+(sx-S.l)/iw*(tmax-tmin);
  const g=near(DATA.gpu,ms), c=near(DATA.cpu,ms);
  ch.setAttribute('x1',x(g.t)); ch.setAttribute('x2',x(g.t)); ch.setAttribute('opacity',1);
  mg.setAttribute('cx',x(g.t)); mg.setAttribute('cy',y(g.gpu)); mg.setAttribute('opacity',1);
  mc.setAttribute('cx',x(c.t)); mc.setAttribute('cy',y(c.avg)); mc.setAttribute('opacity',1);
  tip.innerHTML='<b>'+g.t.slice(11,16)+' UTC</b>'
    +'<div class="row"><span><i class="dot" style="background:var(--series-gpu)"></i>GPU</span><span>'+g.gpu.toFixed(0)+'%</span></div>'
    +'<div class="row"><span><i class="dot" style="background:var(--series-cpu)"></i>CPU</span><span>'+c.avg.toFixed(1)+'%</span></div>'
    +'<div class="row"><span>transcripciones</span><span>'+g.rows+'/min</span></div>'
    +'<div class="row"><span>bloque</span><span>'+(g.blocks||'-').split('|').map(b=>b).join(', ')+'</span></div>';
  tip.style.opacity=1;
  const px=x(g.t)*wrap.clientWidth/S.w;
  tip.style.left=Math.min(Math.max(px+14,0),wrap.clientWidth-190)+'px';
  tip.style.top=(y(g.gpu)*wrap.clientHeight/S.h-10)+'px';
});
svg.addEventListener('mouseleave',()=>{tip.style.opacity=0;ch.setAttribute('opacity',0);
  mg.setAttribute('opacity',0);mc.setAttribute('opacity',0);});
// tabla
let h='<table><thead><tr><th>Minuto UTC</th><th>GPU %</th><th>Transcripciones</th><th>Bloque</th></tr></thead><tbody>';
DATA.gpu.forEach(d=>{h+='<tr><td>'+d.t.slice(11,16)+'</td><td>'+d.gpu.toFixed(0)+'</td><td>'+d.rows+'</td><td>'+d.blocks+'</td></tr>';});
document.getElementById('tbl').innerHTML=h+'</tbody></table>';
</script>
</div></body></html>
"""
html = html.replace("__DATA__", json.dumps(data)).replace("__PHASES__", json.dumps(phases, ensure_ascii=False))
out = HERE / "uso-vm.html"
out.write_text(html, encoding="utf-8")
print("escrito", out, len(html), "bytes")
print("fases:", ", ".join(p["label"] for p in phases))
