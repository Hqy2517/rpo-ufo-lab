#!/usr/bin/env python3
"""Read-only live dashboard for the RPO cloud training run."""

import csv
import json
import os
import shutil
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


RUN = Path(os.environ.get("UFO_DASHBOARD_RUN", "runs/rpo_fb_balance_16m_v2"))
DATA_DISK = Path(os.environ.get("UFO_DASHBOARD_DISK", "."))
TARGET = int(os.environ.get("UFO_DASHBOARD_TARGET", "16384000"))
PORT = int(os.environ.get("UFO_DASHBOARD_PORT", "8765"))

HTML = r"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>RP0 训练监控</title>
<style>
:root{color-scheme:dark;font-family:Inter,"Microsoft YaHei",sans-serif;background:#0b1020;color:#eef3ff}
*{box-sizing:border-box}body{margin:0;padding:30px;min-height:100vh;background:radial-gradient(ellipse at 80% 0%,#182b53 0,transparent 45%),#0b1020}
.wrap{max-width:1120px;margin:auto}.top{display:flex;justify-content:space-between;align-items:center;gap:12px;flex-wrap:wrap}
h1{font-size:27px;margin:0 0 7px}.sub{color:#9baecc;font-size:13px}.pill{border:1px solid #435c84;background:#162846;border-radius:30px;padding:8px 14px;font-size:13px}
.hero,.card{background:#141d32;border:1px solid #263957;border-radius:18px;box-shadow:0 12px 35px #0003}.hero{padding:24px;margin-top:24px}
.label{color:#a9b8cf;font-size:14px}.big{font-size:35px;font-weight:700;letter-spacing:-1px;margin:8px 0}.track{height:14px;background:#283858;border-radius:20px;overflow:hidden;margin:21px 0 10px}.fill{height:100%;background:linear-gradient(90deg,#3cc9c4,#62a4ff);width:0;transition:width .6s}
.line{display:flex;justify-content:space-between;flex-wrap:wrap;gap:8px;color:#9baecc;font-size:13px}.grid{display:grid;grid-template-columns:repeat(4,1fr);gap:14px;margin:14px 0}.card{padding:18px}.value{font-size:25px;font-weight:650;margin-top:9px}.muted{font-size:12px;color:#91a6c3;margin-top:6px}.charts{display:grid;grid-template-columns:repeat(2,1fr);gap:14px}.chart{height:270px}.chart canvas{width:100%;height:205px;margin-top:10px}.foot{color:#8fa2bd;font-size:12px;margin-top:20px}
@media(max-width:800px){.grid,.charts{grid-template-columns:repeat(2,1fr)}}@media(max-width:500px){body{padding:16px}.grid,.charts{grid-template-columns:1fr}.big{font-size:29px}}
</style></head><body><main class="wrap">
<div class="top"><div><h1>RP0 训练监控</h1><div class="sub">UFO · 站立抗推搡与跌倒恢复 · L40 云端训练</div></div><div class="pill" id="state">连接中…</div></div>
<section class="hero"><div class="label">训练进度</div><div class="big" id="progress">—</div><div class="track"><div class="fill" id="bar"></div></div><div class="line"><span id="percent">—</span><span id="updated">—</span></div></section>
<div class="grid"><div class="card"><div class="label">最新检查点</div><div class="value" id="checkpoint">—</div><div class="muted">完整保存的步数</div></div><div class="card"><div class="label">训练速度</div><div class="value" id="fps">—</div><div class="muted">环境步 / 秒</div></div><div class="card"><div class="label">磁盘剩余</div><div class="value" id="disk">—</div><div class="muted">云端数据盘</div></div><div class="card"><div class="label">预计剩余</div><div class="value" id="eta">—</div><div class="muted">按近期速度粗估，不含评估和保存</div></div></div>
<div class="charts"><div class="card chart"><div class="label">平均辅助奖励</div><canvas id="reward"></canvas></div><div class="card chart"><div class="label">躯干平均高度（米）</div><canvas id="height"></canvas></div><div class="card chart"><div class="label">躯干接触比例</div><canvas id="contact"></canvas></div><div class="card chart"><div class="label">训练速度（步/秒）</div><canvas id="speed"></canvas></div></div>
<div class="foot">每 4 秒自动刷新。指标只是训练曲线，不能单独证明真机可用。<span id="error"></span></div>
</main><script>
const fmt=n=>Number(n||0).toLocaleString('zh-CN');
function plot(id,rows,key,color){let c=document.getElementById(id),dpr=devicePixelRatio||1,w=c.clientWidth,h=c.clientHeight;c.width=w*dpr;c.height=h*dpr;let x=c.getContext('2d');x.scale(dpr,dpr);x.clearRect(0,0,w,h);let pts=rows.map(r=>Number(r[key])).filter(Number.isFinite);if(!pts.length)return;let lo=Math.min(...pts),hi=Math.max(...pts);if(hi===lo){lo-=1;hi+=1}let pad=25;x.strokeStyle='#30405d';x.lineWidth=1;for(let i=0;i<4;i++){let y=pad+(h-2*pad)*i/3;x.beginPath();x.moveTo(pad,y);x.lineTo(w-pad,y);x.stroke()}x.strokeStyle=color;x.lineWidth=2.5;x.beginPath();pts.forEach((v,i)=>{let px=pad+(w-2*pad)*i/Math.max(1,pts.length-1),py=h-pad-(v-lo)/(hi-lo)*(h-2*pad);i?x.lineTo(px,py):x.moveTo(px,py)});x.stroke();x.fillStyle='#9baecc';x.font='12px sans-serif';x.fillText(hi.toFixed(2),2,15);x.fillText(lo.toFixed(2),2,h-4)}
async function refresh(){try{let r=await fetch('/api/status',{cache:'no-store'});if(!r.ok)throw Error('HTTP '+r.status);let d=await r.json(),m=d.latest||{},step=Math.max(Number(m['distributed/global_env_steps']||0),Number(d.checkpoint||0)),p=Math.min(100,step/d.target*100),fps=Number(m.FPS||0),left=(d.target-step)/Math.max(1,fps);document.getElementById('progress').textContent=fmt(step)+' / '+fmt(d.target)+' 步';document.getElementById('bar').style.width=p+'%';document.getElementById('percent').textContent=p.toFixed(1)+'% 已完成';document.getElementById('updated').textContent='更新于 '+new Date().toLocaleTimeString('zh-CN');document.getElementById('checkpoint').textContent=fmt(d.checkpoint||0);document.getElementById('fps').textContent=fmt(Math.round(fps));document.getElementById('disk').textContent=d.disk_free_gib.toFixed(1)+' GiB';document.getElementById('eta').textContent=step>=d.target?'已完成':(left/3600).toFixed(1)+' 小时';document.getElementById('state').textContent=d.state;document.getElementById('error').textContent='';plot('reward',d.history,'mean_aux_reward','#57cfbe');plot('height',d.history,'torso_z_mean','#7faeff');plot('contact',d.history,'torso_contact_force_contact_frac','#efa96d');plot('speed',d.history,'FPS','#c59cf1')}catch(e){document.getElementById('state').textContent='连接中断';document.getElementById('error').textContent=' · '+e.message}}
refresh();setInterval(refresh,4000);
</script></body></html>"""


def status():
    rows = []
    try:
        with (RUN / "train_log.txt").open(newline="") as f:
            rows = list(csv.DictReader(f))
    except (OSError, csv.Error):
        pass
    checkpoint = 0
    try:
        checkpoint = json.loads((RUN / "checkpoint/train_status.json").read_text())["global_time"]
    except (OSError, ValueError, KeyError):
        pass
    latest = rows[-1] if rows else {}
    step = max(int(float(latest.get("distributed/global_env_steps") or 0)), checkpoint)
    resume_pid = RUN / "resume_pid"
    current_pid = RUN / "current_train_pid"
    pids = [9057]
    for pid_file in (resume_pid, current_pid):
        if pid_file.exists():
            try:
                pids.append(int(pid_file.read_text()))
            except ValueError:
                pass
    running = any(Path(f"/proc/{pid}").exists() for pid in pids)
    state = "训练中" if running else "已完成" if step >= TARGET else "保存后切换中" if (RUN / "SAVE_AND_STOP").exists() else "未运行"
    if (RUN / "SAVE_AND_STOP").exists() and running:
        state = "训练中 · 等待安全切换"
    disk = shutil.disk_usage(DATA_DISK)
    return {
        "latest": latest,
        "history": rows[-100:],
        "checkpoint": checkpoint,
        "target": TARGET,
        "disk_free_gib": disk.free / 2**30,
        "state": state,
    }


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/api/status":
            body = json.dumps(status(), ensure_ascii=False).encode()
            kind = "application/json; charset=utf-8"
        elif self.path == "/" or self.path == "/index.html":
            body = HTML.encode()
            kind = "text/html; charset=utf-8"
        else:
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type", kind)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


if __name__ == "__main__":
    print(f"Serving {RUN} on 127.0.0.1:{PORT}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
