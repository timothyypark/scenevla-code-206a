"""Self-contained geometry preview and synchronized recorded-image replay."""

import json
from pathlib import Path

import numpy as np

from drone_vla.trajectory import Trajectory


def preview(batch: Path) -> Path:
    manifest = json.loads((batch / "batch_manifest.json").read_text())
    episodes = []
    for item in manifest["episodes"]:
        folder = batch / item["folder"]
        trajectory = Trajectory.read(folder / "trajectory.npz")
        times = np.linspace(
            0, trajectory.duration, max(2, int(trajectory.duration * 10) + 1)
        )
        sample = trajectory.sample(times)
        frames = []
        if (folder / "frames.jsonl").exists():
            frames = [
                json.loads(line)
                for line in (folder / "frames.jsonl").read_text().splitlines()
            ]
        episodes.append(
            {
                **item,
                "times": times.tolist(),
                "positions": sample["position"].tolist(),
                "poses": sample["T_world_camera_optical"].tolist(),
                "frames": [
                    {"t": f["t_sim"], "path": item["folder"] + "/" + f["image"]}
                    for f in frames
                ],
            }
        )
    data = json.dumps(
        {
            "geometry": manifest["geometry"],
            "task": manifest["task"],
            "camera": manifest["camera"],
            "episodes": episodes,
            "failures": manifest["failures"],
        },
        allow_nan=False,
    ).replace("<", "\\u003c")
    html = """<!doctype html><html lang="en"><meta charset="utf-8"><title>Synthetic trajectory preview</title>
<style>body{margin:0;background:#111820;color:#e5edf5;font:15px system-ui}header,footer{padding:18px}h1{font-size:22px;margin:0 0 10px}button,select{padding:8px;margin-right:8px;background:#263748;color:white;border:1px solid #526678;border-radius:5px}main{display:flex;flex-wrap:wrap}canvas{width:65vw;height:65vh;min-width:520px;background:#18232e}aside{padding:16px;max-width:30vw}img{width:100%;max-width:640px}input{width:75%}#status{white-space:pre-wrap;line-height:1.7}small{color:#b2c3d2}</style>
<header><h1>Scripted camera trajectories</h1><p><span id="generation"></span> · <a href="attempts.jsonl" style="color:#70e0c2">Attempt/rejection log</a></p><select id="episode"></select><button id="play">Play</button><button id="top">Top</button><button id="side">Side</button><button id="orbit">3D</button></header>
<main><canvas id="view" width="1100" height="750"></canvas><aside><p id="status"></p><img id="rgb" alt="Recorded camera frame" hidden><p id="sequence"></p></aside></main>
<footer><input id="time" type="range" min="0" max="1000" value="0"><span id="stamp"></span><p>Drag to rotate · scroll to zoom. Numbers identify physical gates; L/U identify openings. White numbered dots identify route visits.</p><small>Geometry preview uses conservative collision proxies, not a photorealistic visibility test. Recorded RGB is clean: labels and route graphics are preview-only.</small></footer>
<script>const DATA=__DATA__;const canvas=document.querySelector('#view'),ctx=canvas.getContext('2d'),slider=document.querySelector('#time'),select=document.querySelector('#episode');let az=-.7,el=.6,scale=105,playing=false,last=0;
DATA.episodes.forEach((e,i)=>{let o=document.createElement('option');o.value=i;o.textContent=`Episode ${e.episode_index} · seed ${e.base_seed} · attempt ${e.attempt_index}`;select.appendChild(o)});
document.querySelector('#generation').textContent=`${DATA.episodes.length} compiled · ${DATA.failures.length} failed episode requests`;
const add=(a,b)=>a.map((v,i)=>v+b[i]);function project(p){let x=Math.cos(az)*p[0]-Math.sin(az)*p[1],y=Math.sin(az)*p[0]+Math.cos(az)*p[1],z=p[2]-1.4;return [550+x*scale,375+(y*Math.sin(el)-z*Math.cos(el))*scale]}
function line(a,b,color,width=1){let p=project(a),q=project(b);ctx.beginPath();ctx.strokeStyle=color;ctx.lineWidth=width;ctx.moveTo(...p);ctx.lineTo(...q);ctx.stroke()}
function dot(p,text,color){let q=project(p);ctx.fillStyle=color;ctx.beginPath();ctx.arc(...q,4,0,Math.PI*2);ctx.fill();ctx.font='16px system-ui';ctx.fillText(text,q[0]+7,q[1]-7)}
function box(b){let pts=[];for(let x of [-1,1])for(let y of [-1,1])for(let z of [-1,1]){let v=[x,y,z].map((a,i)=>a*b.half[i]);pts.push(add(b.center,b.rotation.map(r=>r.reduce((s,a,i)=>s+a*v[i],0))))}for(let i=0;i<8;i++)for(let j=i+1;j<8;j++)if([1,2,4].includes(i^j))line(pts[i],pts[j],'#43586a')}
function render(){if(!DATA.episodes.length)return;const e=DATA.episodes[+select.value],fraction=slider.value/1000,t=fraction*e.duration_s,k=Math.min(e.positions.length-1,Math.round(fraction*(e.positions.length-1)));ctx.clearRect(0,0,1100,750);DATA.geometry.boxes.forEach(box);
let lo=DATA.geometry.lower,hi=DATA.geometry.upper;box({center:lo.map((v,i)=>(v+hi[i])/2),half:lo.map((v,i)=>(hi[i]-v)/2),rotation:[[1,0,0],[0,1,0],[0,0,1]]});
DATA.geometry.apertures.forEach(a=>{dot(a.center,`${a.gate}${a.opening==='lower'?'L':'U'}`,'#ffd47a');let n=a.rotation.map(r=>r[1]*.45);line(a.center,add(a.center,n),'#ffd47a',3);dot(add(a.center,n),'+Y','#ffd47a')});
for(let i=1;i<e.positions.length;i++)line(e.positions[i-1],e.positions[i],i<=k?'#70e0c2':'#438bba',2);e.events.forEach((v,i)=>dot(v.position,String(i+1),'#ffffff'));let p=e.positions[k],m=e.poses[k];dot(p,'Camera','#70e0c2');let corners=[];for(let x of [-1,1].map(v=>v*.55*DATA.camera.resolution[0]/(2*DATA.camera.intrinsics[0])))for(let y of [-1,1].map(v=>v*.55*DATA.camera.resolution[1]/(2*DATA.camera.intrinsics[1]))){let v=[x,y,.55],q=add(p,m.slice(0,3).map(r=>r.slice(0,3).reduce((s,a,i)=>s+a*v[i],0)));corners.push(q);line(p,q,'#70e0c2')}for(let [a,b] of [[0,1],[1,3],[3,2],[2,0]])line(corners[a],corners[b],'#70e0c2');
document.querySelector('#stamp').textContent=`${t.toFixed(2)} / ${e.duration_s.toFixed(2)} s`;document.querySelector('#status').textContent=`${DATA.task.task_id}\nClearance radius + margin: ${e.clearance_radius_with_margin_m.toFixed(2)} m\nSpeed scale: ${e.speed_scale.toFixed(3)}\n${e.frames.length?'Recorded episode replay':'Compiled geometry: passed'}`;document.querySelector('#sequence').textContent=e.events.map((v,i)=>`${i+1}: Gate ${v.gate} ${v.opening}, ${v.direction}`).join(' → ');let img=document.querySelector('#rgb');img.hidden=!e.frames.length;if(e.frames.length){let f=e.frames.reduce((a,b)=>Math.abs(a.t-t)<Math.abs(b.t-t)?a:b);if(img.getAttribute('src')!==f.path)img.src=f.path}}
slider.oninput=render;select.onchange=()=>{slider.value=0;render()};document.querySelector('#play').onclick=()=>playing=!playing;document.querySelector('#top').onclick=()=>{el=Math.PI/2;az=0;render()};document.querySelector('#side').onclick=()=>{el=0;az=0;render()};document.querySelector('#orbit').onclick=()=>{el=.6;az=-.7;render()};let drag=null;canvas.onpointerdown=e=>{drag=[e.clientX,e.clientY];canvas.setPointerCapture(e.pointerId)};canvas.onpointerup=()=>drag=null;canvas.onpointermove=e=>{if(drag){az+=(e.clientX-drag[0])*.01;el=Math.max(-1.5,Math.min(1.5,el+(e.clientY-drag[1])*.01));drag=[e.clientX,e.clientY];render()}};canvas.onwheel=e=>{e.preventDefault();scale=Math.max(25,Math.min(400,scale*Math.exp(-e.deltaY*.001)));render()};function tick(now){if(playing&&last&&DATA.episodes.length){let e=DATA.episodes[+select.value];slider.value=(+slider.value+(now-last)/e.duration_s)%1000;render()}last=now;requestAnimationFrame(tick)}render();requestAnimationFrame(tick);
</script></html>""".replace("__DATA__", data)
    target = batch / "preview.html"
    target.write_text(html)
    return target
