"""Save a self-contained browser replay. No display server required."""
import json

import numpy as np

from policy import ANGLES_DEG, features, network
from sim import HORIZON, Simulator


def replay(actor, track, obstacles, seed, path):
    sim = Simulator(track, 1, obstacles, np.random.default_rng(seed))
    sim.p[0] = track.points[0]
    sim.heading[0] = track.heading[0]
    sim.position[0] = 0
    frames = []
    status = 'Time limit reached'
    for _ in range(HORIZON):
        readings = sim.ranges()
        action = np.tanh(network(actor, features(readings))[0])
        frames.append([*sim.p[0].round(2), round(sim.heading[0], 3),
                       (readings[0] * 100).round(1).tolist()])
        _, done, crash, lap = sim.step(action)
        if done[0]:
            status = 'Lap complete' if lap[0] else 'Collision' if crash[0] else status
            break
    payload = json.dumps([track.points.round(2).tolist(), sim.width[0],
                          sim.obstacles[0].tolist(), ANGLES_DEG.tolist(), frames, status])
    path.write_text(HTML.replace('/*DATA*/', payload), encoding='utf-8')
    print(f'Replay: {path} ({status})')


HTML = """<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>LiDAR RC car replay</title>
<style>
body{margin:1rem auto;padding:0 1rem;max-width:1000px;font:16px system-ui;color:#172237}
canvas{display:block;width:100%;margin-top:1rem;background:#eaf4ed}
button{font:inherit;padding:.4rem .8rem;margin-right:.5rem} output{margin-left:.5rem}
</style>
<h1>LiDAR RC car replay</h1>
<button id="play">Pause</button><button id="restart">Restart</button><output id="state"></output>
<canvas width="1118" height="758" aria-label="Car and LiDAR rays on the supplied circuit" role="img"></canvas>
<script>
const [route,width,obstacles,angles,frames,status]=/*DATA*/;
const c=document.querySelector('canvas').getContext('2d');
const play=document.querySelector('#play'), state=document.querySelector('#state');
let i=0, running=true;
function draw() {
  c.clearRect(0,0,1118,758);
  c.beginPath(); c.moveTo(...route[0]); for (const p of route) c.lineTo(...p); c.closePath();
  c.lineJoin='round'; c.lineWidth=2*width+5; c.strokeStyle='#32593b'; c.stroke();
  c.lineWidth=2*width; c.strokeStyle='#5c6771'; c.stroke();
  for (const [x,y,r] of obstacles) {
    c.beginPath(); c.arc(x,y,r,0,Math.PI*2); c.fillStyle='#ffbd66'; c.fill();
  }
  c.fillStyle='#fff'; c.fillRect(536,71-width,6,2*width);
  const [x,y,a,rays]=frames[i];
  c.strokeStyle='#9eeaff'; c.lineWidth=1.5;
  rays.forEach((d,j)=>{const b=a+angles[j]*Math.PI/180;
    c.beginPath(); c.moveTo(x,y); c.lineTo(x+Math.cos(b)*d,y+Math.sin(b)*d); c.stroke();});
  c.save(); c.translate(x,y); c.rotate(a); c.fillStyle='#086bd6';
  c.fillRect(-12,-7,24,14); c.fillStyle='#e2f5ff'; c.fillRect(3,-5,5,10); c.restore();
}
play.onclick=()=>{if(i===frames.length-1)i=0; running=!running;
  play.textContent=running?'Pause':'Resume'; state.value=''; draw();};
document.querySelector('#restart').onclick=()=>{i=0;running=true;
  play.textContent='Pause';state.value='';draw();};
draw();
setInterval(()=>{if(!running)return;if(i<frames.length-1) {i=Math.min(i+2,frames.length-1);draw();}
  else {running=false;play.textContent='Play';state.value=status;}},30);
</script></html>
"""
