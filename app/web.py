"""Local Corvus dashboard served with Python's standard library.

Purpose: let a reviewer browse indexed frames and test offline Q&A.
Inputs: local SQLite index and browser queries.
Outputs: localhost-only dashboard, JSON API, and generated frame previews.
"""

import json
import re
import sqlite3
import statistics
import secrets
from http.cookies import SimpleCookie
from time import perf_counter
from io import BytesIO
from datetime import datetime
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from PIL import Image, ImageDraw

from agent.graph import CorvusAgent
from agent.tools import CorvusTools
from app.cli import build_demo_index
from app.real_video import load_manifest
from memory.db import FrameDatabase
from memory.queries import FrameQueryService
from perception.detection import FrameDetections, TrackedDetection
from perception.image_zones import ImageZone, load_image_zones


ROOT = Path(__file__).resolve().parents[1]
HOST = "127.0.0.1"
PORT = 8765
SESSION_COOKIE = "corvus_groq_session"


def _annotate_real_thumbnail(
    image: Image.Image,
    detections: list[TrackedDetection],
    zones: list[ImageZone],
) -> Image.Image:
    """Draw configured zones and real track boxes onto a frame preview."""
    draw = ImageDraw.Draw(image)
    width, height = image.size
    for zone in zones:
        points = [(round(x * width), round(y * height)) for x, y in zone.polygon]
        draw.line(points + [points[0]], fill=(245, 190, 70), width=3)
        draw.text(points[0], zone.name, fill=(255, 225, 160))
    for detection in detections:
        x1, y1, x2, y2 = (round(value) for value in detection.bbox)
        draw.rectangle((x1, y1, x2, y2), outline=(70, 220, 150), width=3)
        label = f"{detection.cls} #{detection.track_id}"
        if detection.zone:
            label += f" · {detection.zone}"
        draw.text((x1, max(0, y1 - 16)), label, fill=(100, 255, 190))
    return image


def _real_frame_detections(clip_root: Path, frame_id: str) -> list[TrackedDetection]:
    """Find the matching detection row from live or batch inference output."""
    for filename in ("live_detections.jsonl", "detections.jsonl"):
        sidecar = clip_root / filename
        if not sidecar.is_file():
            continue
        with sidecar.open("r", encoding="utf-8") as handle:
            for line in handle:
                record = FrameDetections.model_validate_json(line)
                if record.frame_id.rsplit(":", 1)[-1] == frame_id:
                    return record.detections
    return []


PAGE = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Corvus | Security Monitor</title>
  <style>
    :root{color-scheme:dark;--bg:#0b1220;--panel:#111c2f;--muted:#91a2ba;--text:#e7eef9;--line:#22334d;--accent:#70d6b1;--amber:#f6c56a}
    *{box-sizing:border-box}body{margin:0;background:radial-gradient(ellipse at 70% 0%,#172941 0,#0b1220 55%);color:var(--text);font:15px/1.5 Segoe UI,system-ui,sans-serif}
    .wrap{max-width:1180px;margin:auto;padding:32px 22px 60px}.top{display:flex;align-items:center;justify-content:space-between;gap:12px}
    .brand{display:flex;gap:12px;align-items:center}.logo{width:42px;height:42px;border:1px solid #3f6b70;border-radius:13px;color:var(--accent);display:grid;place-items:center;font-size:21px}
    h1{font-size:21px;margin:0;letter-spacing:.02em}.sub{color:var(--muted);font-size:13px}.badge{color:var(--accent);border:1px solid #367365;background:#17352f;border-radius:99px;padding:6px 12px;font-size:12px}
    .hero{margin:42px 0 25px}.hero h2{font-size:34px;line-height:1.15;margin:0 0 10px}.hero p{margin:0;color:var(--muted);max-width:690px}
    .stats{display:grid;grid-template-columns:repeat(3,1fr);gap:14px;margin:24px 0}.card,.panel{background:linear-gradient(145deg,rgba(20,33,53,.96),rgba(15,26,43,.96));border:1px solid var(--line);border-radius:16px}
    .card{padding:18px}.label{color:var(--muted);font-size:12px;text-transform:uppercase;letter-spacing:.08em}.value{font-size:28px;font-weight:650;margin-top:8px}
    .grid{display:grid;grid-template-columns:1.3fr .7fr;gap:16px}.panel{padding:20px;min-width:0}.panel h3{margin:0 0 5px;font-size:17px}.hint{color:var(--muted);font-size:13px;margin:0 0 16px}
    form{display:flex;gap:8px;margin:12px 0 16px}input{flex:1;min-width:0;background:#0b1423;border:1px solid #2a3d59;border-radius:9px;padding:11px 12px;color:var(--text);outline:none}input:focus{border-color:var(--accent)}
    button{border:0;border-radius:9px;padding:10px 15px;background:var(--accent);color:#082019;font-weight:700;cursor:pointer}button:hover{filter:brightness(1.08)}
    .results{display:grid;gap:10px;max-height:590px;overflow:auto}.event{border:1px solid var(--line);background:#0d1727;border-radius:12px;padding:11px;display:grid;grid-template-columns:112px 1fr;gap:12px;align-items:center}
    .event img{width:112px;height:76px;object-fit:cover;border-radius:8px;background:#1a293e}.event .meta{font-size:12px;color:var(--muted)}.event .caption{margin-top:4px}.empty{color:var(--muted);padding:20px 4px}
    .filters{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:8px;margin:12px 0}.filters select,.filters input{background:#0b1423;border:1px solid #2a3d59;border-radius:9px;padding:9px;color:var(--text);min-width:0}
    .badge-small{display:inline-block;border:1px solid #33536b;border-radius:99px;color:#9ed8ff;padding:2px 7px;font-size:10px;margin:4px 4px 0 0}.alert-list{display:flex;gap:9px;overflow:auto}.alert{min-width:220px;border:1px solid #604b34;background:#211b16;border-radius:10px;padding:10px}.alert strong{color:var(--amber);font-size:12px}.alert div{font-size:13px;margin-top:3px}.inspect{margin-top:7px;background:#223750;color:#cfe4ff;padding:6px 9px;font-size:12px}
    dialog{max-width:min(900px,94vw);max-height:90vh;background:#101b2c;color:var(--text);border:1px solid var(--line);border-radius:16px;padding:20px}dialog::backdrop{background:#02060bc9}.detail-grid{display:grid;grid-template-columns:1fr 1fr;gap:14px}.detail-grid img{width:100%;border-radius:10px}.detail-grid pre{overflow:auto;max-height:55vh;white-space:pre-wrap;background:#0a1321;padding:12px;border-radius:9px;font-size:12px}
    .chatlog{height:360px;overflow:auto;background:#0c1524;border:1px solid var(--line);border-radius:11px;padding:12px;display:flex;flex-direction:column;gap:12px}
    .msg{padding:10px 12px;border-radius:10px;white-space:pre-wrap;overflow-wrap:anywhere}.user{background:#1b3650;align-self:flex-end;max-width:90%}.bot{background:#15243a;align-self:flex-start;max-width:95%}.msg small{display:block;color:var(--muted);margin-top:5px}
    .footer{color:var(--muted);font-size:12px;margin-top:18px}.amber{color:var(--amber)}
    .live-grid{display:grid;grid-template-columns:1.2fr .8fr;gap:14px}.live-preview{width:100%;max-height:440px;object-fit:contain;background:#07101c;border:1px solid var(--line);border-radius:10px}.live-log{height:250px;overflow:auto;background:#0c1524;border:1px solid var(--line);border-radius:10px;padding:10px;font:12px/1.6 ui-monospace,Consolas,monospace;white-space:pre-wrap}.live-graph{max-height:250px;overflow:auto;background:#0a1321;padding:10px;border-radius:9px;font-size:11px;white-space:pre-wrap}.live-counts{display:grid;grid-template-columns:repeat(4,1fr);gap:10px;margin:12px 0}.live-count{border:1px solid var(--line);border-radius:10px;padding:10px;background:#0d1727}.live-count strong{display:block;font-size:20px}.live-count span{color:var(--muted);font-size:11px}
    .chips{display:flex;flex-wrap:wrap;gap:7px;margin:10px 0}.chips button{background:#20364f;color:#cfe4ff;padding:7px 10px;font-size:12px}
    .settings{display:flex;align-items:end;gap:10px;margin:16px 0}.settings label{flex:1;max-width:520px}.settings label span{display:block;color:var(--muted);font-size:12px;margin-bottom:5px}.settings input{width:100%}.settings-status{color:var(--muted);font-size:12px;align-self:center}
    .danger-link{background:transparent;border:1px solid #604b4b;color:#e5a8a8;padding:9px 12px}
    @media(max-width:800px){.live-grid{grid-template-columns:1fr}.live-counts{grid-template-columns:repeat(2,1fr)}}
    @media(max-width:800px){.grid{grid-template-columns:1fr}.stats{grid-template-columns:repeat(2,1fr)}.hero h2{font-size:28px}}
  </style>
</head>
<body><main class="wrap">
  <header class="top"><div class="brand"><div class="logo">C</div><div><h1>CORVUS</h1><div class="sub">Private-property monitoring · local evidence dashboard</div></div></div><div class="badge">● SIMULATED AND REAL TRACKS LABELLED</div></header>
  <section class="hero"><h2>Property activity,<br>with evidence.</h2><p>Browse simulated evaluation records and real-video demo records separately. Real-video wall-clock timestamps are assumptions supplied at ingestion.</p></section>
  <section class="panel">
    <h3>Groq connection</h3>
    <p class="hint">Enter your own key for Groq Q&amp;A. It is held only in this server process for your browser session, is not written to <code>.env</code>, and is never shown after saving.</p>
    <form class="settings" id="groqForm">
      <label><span>Groq API key</span><input id="groqKey" type="password" autocomplete="off" placeholder="gsk_..." minlength="1"></label>
      <button type="submit">Save for this session</button>
      <button type="button" class="danger-link" id="clearGroq">Remove</button>
      <span class="settings-status" id="groqStatus">Checking…</span>
    </form>
  </section>
  <section class="stats">
    <div class="card"><div class="label">Alerts fired</div><div class="value" id="statAlerts">—</div></div>
    <div class="card"><div class="label">Keyframes kept</div><div class="value" id="statKeyframes">—</div></div>
    <div class="card"><div class="label">Entities tracked</div><div class="value" id="statEntities">—</div></div>
    <div class="card"><div class="label">VLM calls · cache hits</div><div class="value" id="statCalls">—</div></div>
    <div class="card"><div class="label">Median query latency</div><div class="value" id="statLatency">—</div></div>
    <div class="card"><div class="label">Provenance mix</div><div class="value" id="statMix">—</div></div>
  </section>
  <section class="panel"><h3>Latest alerts</h3><p class="hint">Rule-generated alerts with an evidence frame.</p><div class="alert-list" id="alerts"><div class="empty">Loading alerts…</div></div></section>
  <section class="panel" id="livePanel" style="margin-top:16px"><h3>Live replay · simulated or real</h3><p class="hint">Shows the current frame with zone overlays, detections and track IDs. Simulated frames use sim_mock; real-clip telemetry is synthetic and labelled sim_telemetry, and stock-clip timestamps are assumed.</p>
    <div class="live-counts">
      <div class="live-count"><strong id="liveFrames">0</strong><span>Frames processed</span></div>
      <div class="live-count"><strong id="liveKeyframes">0</strong><span>Keyframes kept</span></div>
      <div class="live-count"><strong id="liveCalls">0</strong><span>VLM API calls · cache hits <b id="liveCache">0</b></span></div>
      <div class="live-count"><strong id="liveLatency">—</strong><span>Median VLM latency · ms</span></div>
      <div class="live-count"><strong id="liveEntities">0</strong><span>Entities tracked</span></div>
      <div class="live-count"><strong id="liveAlerts">0</strong><span>Alerts fired</span></div>
      <div class="live-count"><strong id="liveKeyPct">0%</strong><span>Keyframes kept · percent</span></div>
      <div class="live-count"><strong id="liveMix">—</strong><span>Provenance mix</span></div>
    </div>
    <div class="live-grid"><div><img class="live-preview" id="livePreview" alt="Latest live frame with zone and detection overlays"><div class="hint" id="liveFrameLabel">No live frame available.</div><h4>Recent events and alerts</h4><div class="live-log" id="liveEvents">No live events yet.</div></div>
      <div><h4>Latest scene graph</h4><pre class="live-graph" id="liveGraph">{}</pre><div class="hint" id="liveStatus">Live replay is idle.</div></div>
    </div>
  </section>
  <section class="grid" style="margin-top:16px">
    <div class="panel"><h3>Detections</h3><p class="hint">Only frames with detected objects are shown by default. Select a row for frame detail.</p>
      <form id="searchForm">
        <input id="query" placeholder="Search caption…" autocomplete="off">
        <button>Apply</button>
      </form>
      <div class="filters">
        <select id="scenario"><option value="">All scenarios</option>
          <option>S01_normal_day</option><option>S02_midnight_loiter</option><option>S03_slow_casing</option><option>S04_lookalike_truck</option><option>S05_cat_at_night</option><option>S06_low_battery</option><option>S07_gps_drift</option><option>S08_sensor_dropout</option><option>S09_prompt_injection</option><option>S10_two_visits_truck</option>
        </select>
        <select id="classFilter"><option value="">All classes</option><option>person</option><option>car</option><option>truck</option><option>van</option><option>motorbike</option><option>animal</option></select>
        <select id="zoneFilter"><option value="">All zones</option><option>dock</option><option>main_gate</option><option>driveway</option><option>garage</option><option>front_yard</option><option>backyard</option><option>north_fence</option><option>east_perimeter</option></select>
        <input id="startFilter" type="datetime-local" aria-label="Start time">
        <input id="endFilter" type="datetime-local" aria-label="End time">
      </div>
      <div class="results" id="results"><div class="empty">Loading recent indexed events…</div></div>
    </div>
    <div class="panel"><h3>Ask Corvus</h3><p class="hint">Evidence questions search the selected live clip when one is loaded; replies cite frame or alert IDs.</p>
      <div class="chips" id="questionChips"><button type="button">Show all truck events</button><button type="button">What objects were in the video?</button><button type="button">List recent alerts</button></div>
      <div class="chatlog" id="chatlog"><div class="msg bot">Hello. Ask “show all truck events” or “what objects were in the video?”</div></div>
      <form id="chatForm"><input id="question" placeholder="Ask about indexed evidence…" autocomplete="off"><button>Ask</button></form>
    </div>
  </section>
  <div class="footer"><span class="amber">Synthetic prototype:</span> generated frames and mock perception are for demonstration, not real surveillance or deployment.</div>
</main>
<dialog id="detailDialog"><button id="closeDetail" style="float:right">Close</button><h3 id="detailTitle">Frame detail</h3><span id="detailProvenance" class="badge-small"></span><span id="detailTelemetryProvenance" class="badge-small"></span><div class="detail-grid"><img id="detailImage" alt="Selected frame"><pre id="detailJson"></pre></div></dialog>
<script>
const results=document.getElementById('results');
function addEvent(row){
  const article=document.createElement('article');article.className='event';
  const img=document.createElement('img');img.loading='lazy';img.src=frameUrl(row.frame_id,row.provenance);img.alt='Indexed scene '+row.frame_id;
  const content=document.createElement('div');const meta=document.createElement('div');meta.className='meta';meta.textContent=row.ts+' · '+(row.zone||'unknown')+' · '+row.frame_id;
  const caption=document.createElement('div');caption.className='caption';caption.textContent=row.caption;
  const badge=document.createElement('span');badge.className='badge-small';badge.textContent=(row.provenance||'sim_mock')==='sim_mock'?'TRACK A · simulated · sim_mock':'TRACK B · real · '+row.provenance;
  const keybadge=document.createElement('span');keybadge.className='badge-small';keybadge.textContent=row.is_keyframe?'KEYFRAME':'→ '+(row.key_ref||'no keyframe');
  const clockbadge=document.createElement('span');clockbadge.className='badge-small';clockbadge.textContent=row.assumed_wallclock?'ASSUMED CLOCK':'';
  const inspect=document.createElement('button');inspect.type='button';inspect.className='inspect';inspect.textContent='Frame details';inspect.addEventListener('click',()=>showDetail(row.frame_id));
  content.append(meta,caption,badge,keybadge);if(row.assumed_wallclock)content.append(clockbadge);content.append(inspect);article.append(img,content);return article;
}
async function search(){
  const params=new URLSearchParams();
  params.set('q',document.getElementById('query').value);
  params.set('scenario',document.getElementById('scenario').value);
  params.set('class',document.getElementById('classFilter').value);
  params.set('zone',document.getElementById('zoneFilter').value);
  params.set('start',document.getElementById('startFilter').value);
  params.set('end',document.getElementById('endFilter').value);
  results.replaceChildren();const response=await fetch('/api/frames?'+params.toString());const body=await response.json();
  if(!response.ok){results.textContent=body.error||'Search failed';return}
  if(body.median_query_latency_ms!=null)document.getElementById('statLatency').textContent=body.median_query_latency_ms.toFixed(2)+' ms';
  if(!body.frames.length){results.innerHTML='<div class="empty">No matching indexed frames.</div>';return}
  body.frames.forEach(row=>results.append(addEvent(row)));
}
async function loadAlerts(){
  const response=await fetch('/api/alerts');const body=await response.json();const target=document.getElementById('alerts');target.replaceChildren();
  if(!body.alerts.length){target.innerHTML='<div class="empty">No alerts recorded.</div>';return}
  body.alerts.forEach(item=>{const card=document.createElement('div');card.className='alert';const title=document.createElement('strong');title.textContent=item.severity+' · '+item.alert_type.toUpperCase();const text=document.createElement('div');text.textContent=item.ts+' · '+item.zone;const badge=document.createElement('span');badge.className='badge-small';badge.textContent=item.provenance==='sim_mock'?'TRACK A · simulated':'TRACK B · real · '+(item.provenance||'unknown');const evidence=document.createElement('button');evidence.className='inspect';evidence.textContent='Open evidence';evidence.addEventListener('click',()=>showDetail(item.frame_id));card.append(title,text,badge,evidence);target.append(card)});
}
async function showDetail(frameId){
  const response=await fetch('/api/frame?frame_id='+encodeURIComponent(frameId));const body=await response.json();
  if(!response.ok){return}
  document.getElementById('detailTitle').textContent=frameId+' · '+body.zone+' · '+body.ts+(body.assumed_wallclock?' · ASSUMED CLOCK':'');
  document.getElementById('detailProvenance').textContent='Provenance: '+(body.provenance||'unknown');
  const telemetry=JSON.parse(body.telemetry_json);
  document.getElementById('detailTelemetryProvenance').textContent=telemetry&&telemetry.provenance?'Telemetry: '+telemetry.provenance:'Telemetry: unavailable';
  document.getElementById('detailImage').src=frameUrl(frameId,body.provenance);
  document.getElementById('detailJson').textContent=JSON.stringify({scene_graph:JSON.parse(body.scene_graph_json),telemetry:telemetry,keyframe:body.is_keyframe,key_ref:body.key_ref,provenance:body.provenance,assumed_wallclock:!!body.assumed_wallclock},null,2);
  document.getElementById('detailDialog').showModal();
}
document.getElementById('closeDetail').addEventListener('click',()=>document.getElementById('detailDialog').close());
document.getElementById('searchForm').addEventListener('submit',e=>{e.preventDefault();search()});
let activeClip=null;
document.getElementById('questionChips').addEventListener('click',e=>{if(e.target.tagName!=='BUTTON')return;document.getElementById('question').value=e.target.textContent;document.getElementById('chatForm').requestSubmit()});
document.getElementById('chatForm').addEventListener('submit',async e=>{
  e.preventDefault();const input=document.getElementById('question');const question=input.value.trim();if(!question)return;input.value='';
  const log=document.getElementById('chatlog');const user=document.createElement('div');user.className='msg user';user.textContent=question;log.append(user);
  const response=await fetch('/api/ask',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({question,clip:activeClip})});const body=await response.json();
  const bot=document.createElement('div');bot.className='msg bot';bot.textContent=body.answer||body.error||'Request failed';
  if(body.provenance){const provenance=document.createElement('small');provenance.textContent='Provenance: '+body.provenance;bot.append(provenance)}
  if(body.citations&&body.citations.length){const small=document.createElement('small');small.textContent='Evidence: '+body.citations.join(', ');bot.append(small)}
  log.append(bot);log.scrollTop=log.scrollHeight;
});
function frameUrl(frameId,provenance){
  const parts=frameId.split(':');const frame=parts.pop();const owner=parts.join(':');
  if((provenance||'').startsWith('real_'))return '/frame?clip='+encodeURIComponent(owner)+'&frame='+encodeURIComponent(frame);
  return '/frame?scenario='+encodeURIComponent(owner)+'&frame='+encodeURIComponent(frame)
}
async function loadLive(){
  const response=await fetch('/api/live');const state=await response.json();
  activeClip=state.clip||null;
  document.getElementById('liveFrames').textContent=state.frames_processed||0;
  document.getElementById('liveKeyframes').textContent=state.keyframes||0;
  document.getElementById('liveCalls').textContent=state.vlm_calls||0;
  document.getElementById('liveCache').textContent=state.vlm_cache_hits||0;
  document.getElementById('liveLatency').textContent=state.median_latency_ms==null?'—':state.median_latency_ms;
  document.getElementById('liveEntities').textContent=state.entities_tracked||0;
  document.getElementById('liveAlerts').textContent=state.alerts_fired||0;
  document.getElementById('liveKeyPct').textContent=(state.keyframes_kept_percent||0)+'%';
  document.getElementById('liveMix').textContent=state.provenance_mix?Object.entries(state.provenance_mix).map(([k,v])=>k.replace('real_','')+': '+v).join(' · '):'—';
  const liveProvenance=(state.latest_scene_graph||{}).source||'—';
  document.getElementById('liveStatus').textContent='Status: '+(state.status||'idle')+' · source: '+(state.source||'—')+' · provenance: '+liveProvenance+(state.error?' · '+state.error:'')+' · '+(state.clip||'no clip');
  document.getElementById('liveGraph').textContent=JSON.stringify(state.latest_scene_graph||{},null,2);
  document.getElementById('liveFrameLabel').textContent=state.latest_frame_id?'Latest: '+state.latest_frame_id+' · provenance: '+liveProvenance+(state.assumed_wallclock?' · ASSUMED CLOCK':''):'No live frame available.';
  if(state.latest_frame_id)document.getElementById('livePreview').src='/live-preview?t='+Date.now();
  const events=(state.recent_events||[]).concat((state.recent_alerts||[]).map(a=>'ALERT '+a.severity+' · '+a.alert_type+' · '+a.frame_id));
  document.getElementById('liveEvents').textContent=events.length?events.slice(-100).join('\\n'):'No live events yet.';
  if(state.status!=='idle'){
    document.getElementById('statAlerts').textContent=state.alerts_fired||0;
    document.getElementById('statKeyframes').textContent=(state.keyframes_kept_percent||0)+'%';
    document.getElementById('statEntities').textContent=state.entities_tracked||0;
    document.getElementById('statCalls').textContent=(state.vlm_calls||0)+' · '+(state.vlm_cache_hits||0);
  }
}
async function loadGroqStatus(){
  const response=await fetch('/api/groq/status');
  const body=await response.json();
  document.getElementById('groqStatus').textContent=body.configured?'Key active for this browser session':'Using mock LLM unless a key is saved';
  document.getElementById('groqKey').value='';
}
document.getElementById('groqForm').addEventListener('submit',async e=>{
  e.preventDefault();
  const key=document.getElementById('groqKey').value.trim();
  if(!key)return;
  const response=await fetch('/api/groq/configure',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({api_key:key})});
  const body=await response.json();
  document.getElementById('groqStatus').textContent=response.ok?'Key active for this browser session':(body.error||'Could not save key');
  document.getElementById('groqKey').value='';
});
document.getElementById('clearGroq').addEventListener('click',async()=>{
  await fetch('/api/groq/configure',{method:'DELETE'});
  await loadGroqStatus();
});
(async()=>{await loadGroqStatus();const r=await fetch('/api/stats');const s=await r.json();document.getElementById('statAlerts').textContent=s.alerts;document.getElementById('statKeyframes').textContent=s.keyframe_percent+'%';document.getElementById('statEntities').textContent=s.entities;document.getElementById('statCalls').textContent='0 · 0';document.getElementById('statLatency').textContent=s.median_query_latency_ms==null?'—':s.median_query_latency_ms.toFixed(2)+' ms';document.getElementById('statMix').textContent=Object.entries(s.provenance_mix).map(([k,v])=>k.replace('real_','')+': '+v).join(' · ')||'—';search();loadAlerts();loadLive();setInterval(loadLive,1500)})();
</script></body></html>"""


def create_handler(database: FrameDatabase):
    """Create an HTTP handler bound to a local frame database."""
    tools = CorvusTools(database)
    queries = FrameQueryService(database)
    agents: dict[tuple[str | None, str | None], CorvusAgent] = {}
    groq_sessions: dict[str, str] = {}
    query_latencies_ms: list[float] = []

    def get_session_id(handler: "BaseHTTPRequestHandler") -> str | None:
        cookie = SimpleCookie()
        cookie.load(handler.headers.get("Cookie", ""))
        if SESSION_COOKIE not in cookie:
            return None
        session_id = cookie[SESSION_COOKIE].value
        return session_id if re.fullmatch(r"[A-Za-z0-9_-]{32,128}", session_id) else None

    def get_agent(
        clip_scope: str | None,
        api_key: str | None = None,
        session_id: str | None = None,
    ) -> CorvusAgent:
        cache_key = (clip_scope, session_id)
        if cache_key not in agents:
            scoped_tools = tools if clip_scope is None else CorvusTools(
                database,
                clip_scope=clip_scope,
            )
            agents[cache_key] = CorvusAgent.from_environment(
                scoped_tools,
                api_key_override=api_key,
            )
        return agents[cache_key]

    class DashboardHandler(BaseHTTPRequestHandler):
        def _json(self, payload: dict, status: int = 200) -> None:
            data = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path == "/":
                content = PAGE.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(content)))
                self.end_headers()
                self.wfile.write(content)
                return

            if parsed.path == "/api/groq/status":
                session_id = get_session_id(self)
                configured = bool(
                    session_id
                    and session_id in groq_sessions
                    and groq_sessions[session_id].strip()
                )
                self._json({"configured": configured})
                return

            if parsed.path == "/api/stats":
                frame_count = database.connection.execute("SELECT COUNT(*) FROM frames").fetchone()[0]
                object_count = database.connection.execute("SELECT COUNT(*) FROM objects").fetchone()[0]
                scenario_count = len(list((ROOT / "scenarios").glob("S*.yaml")))
                keyframe_count = database.connection.execute(
                    "SELECT COUNT(*) FROM frames WHERE is_keyframe = 1"
                ).fetchone()[0]
                entity_count = database.connection.execute(
                    "SELECT COUNT(*) FROM entities"
                ).fetchone()[0]
                alert_count = database.connection.execute(
                    "SELECT COUNT(*) FROM alerts"
                ).fetchone()[0]
                keyframe_percent = round(100 * keyframe_count / frame_count, 2) if frame_count else 0
                provenance_rows = database.connection.execute(
                    """
                    SELECT provenance, COUNT(*) AS count
                    FROM (
                        SELECT provenance FROM frames
                        UNION ALL
                        SELECT provenance FROM agent_interactions
                    )
                    GROUP BY provenance
                    """
                ).fetchall()
                provenance_mix = {
                    row["provenance"]: row["count"] for row in provenance_rows
                }
                telemetry_rows = database.connection.execute(
                    "SELECT telemetry_json FROM frames WHERE telemetry_json != 'null'"
                ).fetchall()
                for telemetry_row in telemetry_rows:
                    telemetry = json.loads(telemetry_row["telemetry_json"])
                    if isinstance(telemetry, dict):
                        telemetry_provenance = telemetry.get("provenance")
                        if telemetry_provenance:
                            provenance_mix[telemetry_provenance] = (
                                provenance_mix.get(telemetry_provenance, 0) + 1
                            )
                self._json(
                    {
                        "frames": frame_count,
                        "objects": object_count,
                        "scenarios": scenario_count,
                        "alerts": alert_count,
                        "keyframes": keyframe_count,
                        "keyframe_percent": keyframe_percent,
                        "entities": entity_count,
                        "provenance_mix": provenance_mix,
                        "median_query_latency_ms": (
                            statistics.median(query_latencies_ms)
                            if query_latencies_ms
                            else None
                        ),
                    }
                )
                return

            if parsed.path == "/api/live":
                state_path = ROOT / "data" / "real" / "live" / "state.json"
                if not state_path.is_file():
                    self._json({"status": "idle", "frames_processed": 0})
                    return
                try:
                    state = json.loads(state_path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError) as error:
                    self._json({"error": f"Could not read live state: {error}"}, status=500)
                    return
                self._json(state)
                return

            if parsed.path == "/live-preview":
                preview_path = ROOT / "data" / "real" / "live" / "preview.jpg"
                if not preview_path.is_file():
                    self.send_error(404, "No live preview is available")
                    return
                content = preview_path.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(content)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(content)
                return

            if parsed.path == "/api/alerts":
                self._json({"alerts": database.list_alerts(limit=30)})
                return

            if parsed.path == "/api/frames":
                params = parse_qs(parsed.query)
                term = params.get("q", [""])[0].strip()
                query_started = perf_counter()
                try:
                    object_class = params.get("class", [""])[0].strip() or None
                    scenario = params.get("scenario", [""])[0].strip() or None
                    zone = params.get("zone", [""])[0].strip() or None
                    start_value = params.get("start", [""])[0].strip()
                    end_value = params.get("end", [""])[0].strip()
                    rows = queries.query(
                        object=object_class,
                        zone=zone,
                        scenario=scenario,
                        start=datetime.fromisoformat(start_value) if start_value else None,
                        end=datetime.fromisoformat(end_value) if end_value else None,
                        free_text=term or None,
                        detections_only=True,
                        newest_first=True,
                        limit=30,
                    )
                except (sqlite3.Error, ValueError) as error:
                    self._json({"error": f"Search failed: {error}"}, status=400)
                    return
                query_latencies_ms.append((perf_counter() - query_started) * 1000)
                del query_latencies_ms[:-100]
                self._json(
                    {
                        "frames": [row.model_dump() for row in rows],
                        "median_query_latency_ms": statistics.median(query_latencies_ms),
                    }
                )
                return

            if parsed.path == "/api/frame":
                params = parse_qs(parsed.query)
                frame_id = params.get("frame_id", [""])[0]
                if len(frame_id) > 160 or not re.fullmatch(
                    r"(?:[A-Za-z0-9][A-Za-z0-9._-]*:)?F\d{6}", frame_id
                ):
                    self._json({"error": "Invalid frame ID."}, status=400)
                    return
                detail = database.get_frame(frame_id)
                if detail is None:
                    self._json({"error": "Frame not found."}, status=404)
                    return
                self._json(detail)
                return

            if parsed.path == "/frame":
                params = parse_qs(parsed.query)
                scenario = params.get("scenario", [""])[0]
                clip = params.get("clip", [""])[0]
                frame_id = params.get("frame", [""])[0]
                if not re.fullmatch(r"F\d{6}", frame_id):
                    self.send_error(400, "Invalid frame reference")
                    return
                if clip:
                    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", clip):
                        self.send_error(400, "Invalid real clip reference")
                        return
                    image_path = (
                        ROOT
                        / "data"
                        / "real"
                        / "processed"
                        / clip
                        / "frames"
                        / f"{frame_id}.jpg"
                    ).resolve()
                    allowed_root = (ROOT / "data" / "real" / "processed").resolve()
                    content_type = "image/jpeg"
                    clip_root = image_path.parents[1]
                else:
                    if not re.fullmatch(r"S\d{2}_[A-Za-z0-9_]+", scenario):
                        self.send_error(400, "Invalid simulated scenario reference")
                        return
                    image_path = (
                        ROOT / "data" / "scenarios" / scenario / "frames" / f"{frame_id}.png"
                    ).resolve()
                    allowed_root = (ROOT / "data" / "scenarios").resolve()
                    content_type = "image/png"
                if not image_path.is_relative_to(allowed_root) or not image_path.is_file():
                    self.send_error(404, "Frame image not found")
                    return
                if clip:
                    try:
                        with Image.open(image_path) as source_image:
                            image = source_image.convert("RGB")
                        detections = _real_frame_detections(clip_root, frame_id)
                        zones_path = ROOT / "data" / "real" / "zones" / f"{clip}.yaml"
                        zones = load_image_zones(zones_path) if zones_path.is_file() else []
                        image = _annotate_real_thumbnail(image, detections, zones)
                        output = BytesIO()
                        image.save(output, format="JPEG", quality=90)
                        content = output.getvalue()
                    except (OSError, ValueError, TypeError) as error:
                        self.send_error(500, f"Could not render real frame preview: {error}")
                        return
                else:
                    content = image_path.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(content)))
                self.send_header("Cache-Control", "public, max-age=3600")
                self.end_headers()
                self.wfile.write(content)
                return

            self.send_error(404)

        def do_POST(self) -> None:
            path = urlparse(self.path).path
            if path == "/api/groq/configure":
                try:
                    content_length = int(self.headers.get("Content-Length", "0"))
                    if not 0 < content_length <= 4096:
                        self._json({"error": "Request must be between 1 and 4096 bytes."}, 400)
                        return
                    payload = json.loads(self.rfile.read(content_length).decode("utf-8"))
                    api_key = payload.get("api_key")
                    if not isinstance(api_key, str) or not api_key.strip():
                        self._json({"error": "api_key must be a non-empty string."}, 400)
                        return
                    api_key = api_key.strip()
                    session_id = get_session_id(self) or secrets.token_urlsafe(48)
                    groq_sessions[session_id] = api_key
                    body = json.dumps({"configured": True}).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json; charset=utf-8")
                    self.send_header("Content-Length", str(len(body)))
                    self.send_header("Cache-Control", "no-store")
                    self.send_header(
                        "Set-Cookie",
                        f"{SESSION_COOKIE}={session_id}; HttpOnly; SameSite=Strict; Path=/; Max-Age=43200",
                    )
                    self.end_headers()
                    self.wfile.write(body)
                    return
                except (json.JSONDecodeError, UnicodeDecodeError, TypeError) as error:
                    self._json({"error": f"Invalid request: {error}"}, 400)
                    return

            if path != "/api/ask":
                self.send_error(404)
                return
            try:
                content_length = int(self.headers.get("Content-Length", "0"))
                if not 0 < content_length <= 4096:
                    self._json({"error": "Request must be between 1 and 4096 bytes."}, 400)
                    return
                payload = json.loads(self.rfile.read(content_length).decode("utf-8"))
                question = payload.get("question")
                if not isinstance(question, str) or not question.strip():
                    self._json({"error": "question must be a non-empty string."}, 400)
                    return
                clip_scope = payload.get("clip")
                if clip_scope is not None:
                    if not isinstance(clip_scope, str) or not re.fullmatch(
                        r"[A-Za-z0-9][A-Za-z0-9._-]*",
                        clip_scope,
                    ):
                        self._json({"error": "clip must be a valid real clip name."}, 400)
                        return
                    try:
                        manifest = load_manifest(ROOT / "data" / "real" / "clips.yaml")
                    except (OSError, ValueError) as error:
                        self._json({"error": f"Could not verify clip consent: {error}"}, 503)
                        return
                    clip = next(
                        (item for item in manifest.clips if item.name == clip_scope),
                        None,
                    )
                    if clip is None:
                        self._json({"error": "Clip is not present in the current manifest."}, 404)
                        return
                    if not clip.groq_consent:
                        self._json(
                            {
                                "error": (
                                    "Groq Q&A is disabled because groq_consent is false "
                                    "for this clip."
                                )
                            },
                            403,
                        )
                        return
                session_id = get_session_id(self)
                api_key = groq_sessions.get(session_id) if session_id else None
                response = get_agent(
                    clip_scope,
                    api_key=api_key,
                    session_id=session_id,
                ).ask(question[:1000])
                database.record_agent_interaction(
                question=question[:1000],
                answer=response.answer,
                citations=response.citations,
                tool_used=response.tool_used,
                provenance=response.provenance,
                ts=datetime.now().astimezone().isoformat(),
                )
                self._json(response.model_dump())
            except (json.JSONDecodeError, UnicodeDecodeError, TypeError) as error:
                self._json({"error": f"Invalid request: {error}"}, 400)
            except (RuntimeError, ValueError) as error:
                self._json({"error": str(error)}, 502)

        def do_DELETE(self) -> None:
            if urlparse(self.path).path != "/api/groq/configure":
                self.send_error(404)
                return
            session_id = get_session_id(self)
            if session_id:
                groq_sessions.pop(session_id, None)
            self.send_response(204)
            self.send_header(
                "Set-Cookie",
                f"{SESSION_COOKIE}=; HttpOnly; SameSite=Strict; Path=/; Max-Age=0",
            )
            self.send_header("Cache-Control", "no-store")
            self.end_headers()

        def log_message(self, format: str, *args) -> None:
            return

    return DashboardHandler


def main() -> None:
    """Serve the dashboard on localhost only."""
    database_path = ROOT / "data" / "corvus.db"
    if not database_path.exists() or database_path.stat().st_size == 0:
        database = build_demo_index(str(database_path))
    else:
        database = FrameDatabase(database_path)

    server = HTTPServer((HOST, PORT), create_handler(database))
    print(f"Corvus dashboard running at http://{HOST}:{PORT}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("Stopping Corvus dashboard.")
    finally:
        server.server_close()
        database.close()


if __name__ == "__main__":
    main()
