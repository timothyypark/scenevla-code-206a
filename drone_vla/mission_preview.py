"""Local, self-contained preview of executed mission traces and rejection reports."""

import json
from pathlib import Path

import numpy as np


def preview(batch: Path) -> Path:
    manifest = json.loads((batch / "batch_manifest.json").read_text())
    episodes = []
    for entry in manifest["episodes"]:
        folder = batch / entry["folder"]
        meta = json.loads((folder / "mission.json").read_text())
        source = folder / "physx/physics.npz"
        physical = source.exists()
        if not physical:
            source = folder / "executed.npz"
        with np.load(source, allow_pickle=False) as data:
            stride = max(1, len(data["t_sim"]) // 1500)
            samples = {
                k: data[k][::stride].tolist()
                for k in ("t_sim", "position", "step_index")
            }
        geometry = json.loads((folder / "geometry.json").read_text())
        episodes.append(
            {
                **entry,
                **samples,
                "phases": meta["phases"],
                "physical": physical,
                "review_video": (folder / "review.mp4").exists(),
                "capture_hz": meta["mission"]["rates"]["capture_hz"],
                "bounds": [geometry["lower"], geometry["upper"]],
            }
        )
    qualification_path = batch / "qualification.json"
    qualification = (
        json.loads(qualification_path.read_text())
        if qualification_path.exists()
        else {}
    )
    data = json.dumps(
        {
            "episodes": episodes,
            "failures": manifest["failures"],
            "qualification": qualification,
        }
    ).replace("<", "\\u003c")
    html = """<!doctype html><html lang="en"><meta charset="utf-8"><title>Flight mission review</title>
<style>body{background:#17212b;color:#e8edf1;font:16px system-ui;margin:24px}canvas{background:#223340;max-width:100%}select,input{padding:10px}img{max-width:640px}a{color:#79d9cc}pre{white-space:pre-wrap}</style>
<h1>Executed flight missions</h1><p id="qualification">Motor-driven simulation; combined acceptance audit pending.</p><p><a href="qualification.json">Combined flight and rendered-attention report</a>. Qualification applies to the configured simulator and controller.</p>
<select id="select"></select><input id="time" type="range" min="0" max="1000" value="0"><p id="status"></p>
<canvas id="map" width="700" height="600"></canvas><img id="image" alt="Recorded camera frame" hidden><video id="video" controls width="640" hidden></video><p id="links"></p><h2>Rejected candidates</h2><pre id="fail"></pre>
<script>const D=__DATA__,sel=document.querySelector('#select'),slider=document.querySelector('#time'),c=document.querySelector('#map'),ctx=c.getContext('2d');if(D.qualification.episodes)document.querySelector("#qualification").textContent=`${D.qualification.qualified}/${D.qualification.requested} episodes passed the combined flight and rendered-attention audit.`;D.episodes.forEach((e,i)=>sel.add(new Option(`${e.mission} · ${e.folder}`,i)));document.querySelector('#fail').textContent=JSON.stringify(D.failures,null,2);
function xy(p){return [350+p[0]*105,300-p[1]*105]}function draw(){if(!D.episodes.length)return;let e=D.episodes[+sel.value],j=Math.round((e.t_sim.length-1)*slider.value/1000),t=e.t_sim[j],phase=e.phases[e.step_index[j]];ctx.clearRect(0,0,700,600);ctx.strokeStyle='#a1afbc';let [lo,hi]=e.bounds;ctx.strokeRect(350+lo[0]*105,300-hi[1]*105,(hi[0]-lo[0])*105,(hi[1]-lo[1])*105);ctx.beginPath();e.position.forEach((p,i)=>{let [x,y]=xy(p);i?ctx.lineTo(x,y):ctx.moveTo(x,y)});ctx.strokeStyle='#64cdbc';ctx.stroke();let [x,y]=xy(e.position[j]);ctx.fillStyle='#fff';ctx.beginPath();ctx.arc(x,y,5,0,7);ctx.fill();if(phase.target.center){let [a,b]=xy(phase.target.center);ctx.fillStyle='#ffd37a';ctx.fillRect(a-5,b-5,10,10);ctx.fillText(phase.target.name,a+8,b)}document.querySelector('#status').textContent=`${t.toFixed(2)} s · altitude ${e.position[j][2].toFixed(2)} m · ${phase.kind} · ${phase.attention} · ${e.physical?'PhysX':'CPU'} execution`;let image=document.querySelector('#image');image.hidden=!e.physical||e.review_video;let video=document.querySelector("#video");video.hidden=!e.review_video;if(e.review_video){let url=e.folder+"/review.mp4";if(video.getAttribute("src")!==url)video.src=url;video.currentTime=t;}if(e.physical&&!e.review_video)image.src=e.folder+'/physx/images/'+String(Math.floor(t*e.capture_hz)).padStart(8,'0')+'.png';document.querySelector('#links').innerHTML=`<a href="${e.folder}/cpu_validation.json">CPU validation</a> · <a href="${e.folder}/mission.json">Task phases</a>`}sel.onchange=draw;slider.oninput=draw;draw();</script></html>""".replace(
        "__DATA__", data
    )
    path = batch / "preview.html"
    path.write_text(html)
    return path
