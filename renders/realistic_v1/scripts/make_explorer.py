"""Build a standalone, offline flight-data explorer (one HTML file, data embedded, no libraries).

Input : renders/realistic_v1/data/flight1~4.csv (made by flight_data.py)
Output: renders/realistic_v1/data/flight_explorer.html  -> open it by double-clicking.
"""
import csv
import json
import os

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data')
COLS = ['time_s', 'pitch_deg', 'heading_deg', 'vt_fts', 'roll_deg', 'altitude_ft', 'alpha_deg', 'beta_deg',
        'p_roll_rate_dps', 'q_pitch_rate_dps', 'r_yaw_rate_dps', 'nz_g', 'thrust_lbs', 'elevator_deg',
        'aileron_deg', 'rudder_deg', 'action_thrust', 'action_elevator', 'action_aileron', 'action_rudder', 'reward']

flights, summary = {}, []
for f in range(1, 5):
    rows = list(csv.DictReader(open(os.path.join(DATA, f'flight{f}.csv'))))
    flights[f] = {c: [float(f'{float(r[c]):.5g}') for r in rows] for c in COLS}
    first, last = rows[0], rows[-1]
    summary.append(dict(flight=f, tp=round(float(first['target_pitch_deg'])), th=round(float(first['target_heading_deg'])),
                        tv=round(float(first['target_vt_fts'])), v0=round(float(first['vt_fts'])),
                        ok=float(last['reward']) > 100, dur=float(last['time_s'])))

TEMPLATE = r'''<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>F-16 비행 데이터 탐색 (오프라인)</title>
<style>
  :root { --fg:#1d1d1b; --muted:#5f5e5a; --bg:#fbfbfa; --panel:#ffffff; --line:#e4e3df; --grid:#efeeea;
          --actual:#2a78d6; --target:#eb6834; --limit:#8a8984; --ref:#d93b3b; }
  * { box-sizing: border-box; }
  body { margin: 0; background: var(--bg); color: var(--fg); font-family: "Noto Sans KR","Noto Sans CJK KR","Apple SD Gothic Neo","Malgun Gothic",sans-serif; font-size: 15px; }
  .wrap { max-width: 1180px; margin: 0 auto; padding: 24px 18px 60px; }
  h1 { font-size: 26px; margin: 0 0 6px; font-weight: 700; }
  .lead { color: var(--muted); margin: 0 0 20px; max-width: 80ch; line-height: 1.55; }
  .card { background: var(--panel); border: 1px solid var(--line); border-radius: 10px; padding: 18px 20px; margin-bottom: 18px; }
  h2 { font-size: 18px; margin: 0 0 4px; }
  .q { color: var(--muted); margin: 0 0 6px; line-height: 1.55; max-width: 85ch; }
  .bar { position: sticky; top: 0; z-index: 5; box-shadow: 0 2px 8px rgba(0,0,0,.06); }
  .controls { display: flex; flex-wrap: wrap; gap: 18px; align-items: flex-end; }
  .ctl { display: flex; flex-direction: column; gap: 4px; font-size: 12.5px; color: var(--muted); }
  select { font: inherit; padding: 5px 8px; border: 1px solid var(--line); border-radius: 6px; background: #fff; }
  input[type=range] { width: min(340px, 70vw); }
  .key { display: flex; flex-wrap: wrap; gap: 6px 20px; font-size: 12.5px; color: var(--muted); margin-top: 10px; }
  .sw { display: inline-block; width: 22px; height: 0; border-top: 2px solid; vertical-align: middle; margin-right: 6px; }
  table { border-collapse: collapse; width: 100%; font-variant-numeric: tabular-nums; }
  th, td { text-align: right; padding: 7px 10px; border-bottom: 1px solid var(--line); white-space: nowrap; }
  th:first-child, td:first-child { text-align: left; }
  th { color: var(--muted); font-size: 12.5px; font-weight: 600; }
  tbody tr { cursor: pointer; }
  tbody tr:hover { background: #f5f4f1; }
  tbody tr.sel td { font-weight: 700; }
  tbody tr.sel td:first-child { box-shadow: inset 3px 0 0 var(--fg); }
  .tw { overflow-x: auto; }
  .panel { margin-top: 12px; }
  .pt { font-size: 13px; font-weight: 700; }
  .pn { font-size: 12.5px; color: var(--muted); }
  .plot { min-height: 118px; touch-action: pan-y; }
  .plot svg { display: block; width: 100%; }
  .plot text { font-size: 11.5px; fill: var(--muted); font-family: inherit; }
  .plot text.read { fill: var(--fg); font-weight: 600; font-variant-numeric: tabular-nums; }
  .grid2 { display: grid; grid-template-columns: repeat(auto-fit, minmax(460px, 1fr)); gap: 0 22px; }
  details { margin-top: 6px; color: var(--muted); }
</style>
</head>
<body>
<div class="wrap">
  <h1>F-16 비행 데이터 탐색</h1>
  <p class="lead">최종 정책(총 6억 스텝 학습)이 현실화 F-16으로 날린 비행 4개를 0.02초(50 Hz)마다 기록한 데이터입니다.
    비행기를 고르고, 그래프 위에 마우스를 올리면 <b>모든 그래프에 같은 순간의 값</b>이 표시됩니다. 보기 범위를 줄이면 확대됩니다.
    인터넷 없이 동작합니다.</p>

  <section class="card">
    <h2>비행 4개</h2>
    <p class="q">행을 누르면 그 비행이 아래 그래프에 나옵니다.</p>
    <div class="tw"><table>
      <thead><tr><th>비행기</th><th>목표 pitch (°)</th><th>목표 heading (°)</th><th>목표 속도 (ft/s)</th><th>시작 속도 (ft/s)</th><th>결과</th><th>걸린 시간 (초)</th></tr></thead>
      <tbody id="ftable"></tbody>
    </table></div>
  </section>

  <div class="card bar">
    <div class="controls">
      <label class="ctl">비행기
        <select id="flight"><option value="1">비행기 1</option><option value="2">비행기 2</option><option value="3">비행기 3</option><option value="4" selected>비행기 4</option></select>
      </label>
      <label class="ctl">보기 범위
        <select id="win"><option value="0" selected>비행 전체</option><option value="5">5초 확대</option><option value="2">2초 확대</option><option value="1">1초 확대</option></select>
      </label>
      <label class="ctl">확대 위치 (왼쪽 = 비행 시작, 오른쪽 = 끝)
        <input type="range" id="pos" min="0" max="1000" value="0" disabled>
      </label>
    </div>
    <div class="key">
      <span><span class="sw" style="border-color:var(--actual)"></span>실제 값</span>
      <span><span class="sw" style="border-color:var(--target);border-top-style:dashed"></span>목표 (옅은 띠 = 성공 허용 범위)</span>
      <span><span class="sw" style="border-color:var(--limit);border-top-style:dotted"></span>시뮬레이터의 물리 한계</span>
      <span><span class="sw" style="border-color:var(--ref);border-top-style:dashed"></span>실제 F-16 기준</span>
      <span>가로축 = 시간 (초)</span>
    </div>
  </div>

  <section class="card">
    <h2>① 자세와 목표: 목표를 따라가나?</h2>
    <p class="q">세 값이 동시에 띠 안에 들어오는 순간 성공입니다.</p>
    <div class="panel"><div class="pt">pitch (°): 기수가 지평선보다 얼마나 위인가 (+ = 기수 위)</div><div class="plot" data-p="pitch"></div></div>
    <div class="panel"><div class="pt">heading (°): 기수가 가리키는 방위 (+ = 시계 방향)</div><div class="plot" data-p="heading"></div></div>
    <div class="panel"><div class="pt">roll (°): 날개 기울기 (+ = 오른쪽 날개가 내려감)</div><div class="plot" data-p="roll"></div></div>
  </section>

  <section class="card">
    <h2>② 속도·고도: 에너지를 어떻게 쓰나?</h2>
    <p class="q">에너지 높이 = 고도 + 속도² / (2 × 32.174). 고도 그래프의 세로축 눈금을 꼭 확인하세요.</p>
    <div class="panel"><div class="pt">속도 (ft/s)</div><div class="pn">점선: 허용 비행 범위 300~900 ft/s (벗어나면 실패)</div><div class="plot" data-p="vt"></div></div>
    <div class="panel"><div class="pt">고도 (ft)</div><div class="plot" data-p="alt"></div></div>
    <div class="panel"><div class="pt">에너지 높이 (ft): 계산값</div><div class="plot" data-p="energy"></div></div>
  </section>

  <section class="card">
    <h2>③ 공기를 어떻게 맞나: 받음각 α, 옆미끄럼각 β, 하중 Nz</h2>
    <p class="q">빨간 점선은 실제 F-16 기준입니다.</p>
    <div class="panel"><div class="pt">받음각 α (°): 날개가 공기를 위아래로 비스듬히 맞는 각도</div><div class="pn">빨간 점선: 실제 F-16 비행제어컴퓨터 한계 약 25°</div><div class="plot" data-p="alpha"></div></div>
    <div class="panel"><div class="pt">옆미끄럼각 β (°): 기체가 옆으로 미끄러지는 각도</div><div class="pn">빨간 점선: 0° (균형 선회)</div><div class="plot" data-p="beta"></div></div>
    <div class="panel"><div class="pt">수직 하중 Nz (g): 조종사가 느끼는 G (수평 비행 = 1 g)</div><div class="pn">빨간 점선: 실제 F-16 최대 +9 g</div><div class="plot" data-p="nz"></div></div>
  </section>

  <section class="card">
    <h2>④ 회전 속도 p, q, r: 지금 얼마나 빨리 돌고 있나?</h2>
    <p class="q">세 값 모두 <b>조종사(기체) 기준</b>의 회전 속도이고 단위는 °/s입니다. 실제 기체에서는 자이로 센서로 잽니다.</p>
    <div class="panel"><div class="pt">p (°/s): 날개가 빙글 기울어지는 속도 (roll 축)</div><div class="pn">음수 = 왼쪽으로 기우는 중 · 주로 에일러론이 만듦</div><div class="plot" data-p="p"></div></div>
    <div class="panel"><div class="pt">q (°/s): 기수가 조종사 머리 쪽으로 들리는 속도 (pitch 축)</div><div class="pn">주로 엘리베이터를 당기면 생김</div><div class="plot" data-p="q"></div></div>
    <div class="panel"><div class="pt">r (°/s): 기수가 좌우로 도는 속도 (yaw 축)</div><div class="pn">주로 러더가 만듦</div><div class="plot" data-p="r"></div></div>
  </section>

  <section class="card">
    <h2>⑤ 엔진과 조종면: 실제로 어떻게 움직였나?</h2>
    <p class="q">1초로 확대해서도 보세요. 엘리베이터는 음수 = 기수 들기(당김)입니다.</p>
    <div class="panel"><div class="pt">추력 (lbs)</div><div class="pn">점선: 1,000 ~ 19,000 lbs</div><div class="plot" data-p="thrust"></div></div>
    <div class="panel"><div class="pt">엘리베이터 (°)</div><div class="pn">점선: ±25°, 최대 60°/s</div><div class="plot" data-p="el"></div></div>
    <div class="panel"><div class="pt">에일러론 (°)</div><div class="pn">점선: ±21.5°, 최대 80°/s</div><div class="plot" data-p="ail"></div></div>
    <div class="panel"><div class="pt">러더 (°)</div><div class="pn">점선: ±30°, 최대 120°/s</div><div class="plot" data-p="rud"></div></div>
  </section>

  <section class="card">
    <h2>⑥ 신경망이 내린 명령 (−1 ~ +1)</h2>
    <p class="q">조종면이 따라가기 전의 원래 명령입니다. ⑤의 실제 조종면과 비교해 보세요. 확대하면 세로축이 데이터에 맞춰집니다(눈금을 꼭 확인하세요).</p>
    <div class="grid2">
      <div class="panel"><div class="pt">추력 명령</div><div class="plot" data-p="a_thrust"></div></div>
      <div class="panel"><div class="pt">엘리베이터 명령</div><div class="plot" data-p="a_el"></div></div>
      <div class="panel"><div class="pt">에일러론 명령</div><div class="plot" data-p="a_ail"></div></div>
      <div class="panel"><div class="pt">러더 명령</div><div class="plot" data-p="a_rud"></div></div>
    </div>
  </section>

  <section class="card">
    <h2>⑦ 매 순간 받은 reward</h2>
    <p class="q">목표 오차 벌점입니다(0에 가까울수록 좋음). 마지막 순간의 성공 +200은 눈금이 너무 커서 빼고 그렸습니다.</p>
    <div class="panel"><div class="pt">step reward</div><div class="plot" data-p="reward"></div></div>
  </section>

  <details><summary>데이터 설명</summary>
    <p>NeuralPlane control_realistic 과제, 최종 정책(realistic_v1_cont episode_49), 결정적(가장 좋은 행동만) 모드, seed 7.
    시작 자세는 수평(pitch 0°, heading 0°)입니다. heading은 목표 근처로 이어 붙여 그렸습니다(±180° 경계에서 끊기지 않게).
    원본: renders/realistic_v1/data/flight1~4.csv. 만든 스크립트: renders/realistic_v1/scripts/make_explorer.py</p>
  </details>
</div>

<script>
const FLIGHTS = __FLIGHTS__;
const SUMMARY = __SUMMARY__;
const REF = { alpha: 25, nz: 9, beta: 0 };
const PANELS = {
  pitch:  { col: 'pitch_deg', unit: '°', dec: 1, target: 'tp', tol: 5 },
  heading:{ col: 'heading_u', unit: '°', dec: 1, target: 'th', tol: 5 },
  roll:   { col: 'roll_deg', unit: '°', dec: 1, zero: true },
  vt:     { col: 'vt_fts', unit: ' ft/s', dec: 0, target: 'tv', tol: 20, limits: [300, 900] },
  alt:    { col: 'altitude_ft', unit: ' ft', dec: 0 },
  energy: { col: 'energy', unit: ' ft', dec: 0 },
  alpha:  { col: 'alpha_deg', unit: '°', dec: 1, refs: [REF.alpha], inc: true },
  beta:   { col: 'beta_deg', unit: '°', dec: 2, refs: [REF.beta], inc: true },
  nz:     { col: 'nz_g', unit: ' g', dec: 2, refs: [REF.nz], inc: true },
  p:      { col: 'p_roll_rate_dps', unit: '°/s', dec: 1, zero: true },
  q:      { col: 'q_pitch_rate_dps', unit: '°/s', dec: 1, zero: true },
  r:      { col: 'r_yaw_rate_dps', unit: '°/s', dec: 1, zero: true },
  thrust: { col: 'thrust_lbs', unit: ' lbs', dec: 0, limits: [1000, 19000], inc: true },
  el:     { col: 'elevator_deg', unit: '°', dec: 2, limits: [-25, 25], inc: true },
  ail:    { col: 'aileron_deg', unit: '°', dec: 2, limits: [-21.5, 21.5], inc: true },
  rud:    { col: 'rudder_deg', unit: '°', dec: 2, limits: [-30, 30], inc: true },
  a_thrust:{ col: 'action_thrust', unit: '', dec: 3, limits: [-1, 1], inc: true, h: 100 },
  a_el:   { col: 'action_elevator', unit: '', dec: 3, limits: [-1, 1], inc: true, h: 100 },
  a_ail:  { col: 'action_aileron', unit: '', dec: 3, limits: [-1, 1], inc: true, h: 100 },
  a_rud:  { col: 'action_rudder', unit: '', dec: 3, limits: [-1, 1], inc: true, h: 100 },
  reward: { col: 'reward_shaped', unit: '', dec: 4 },
};
const S = { flight: 4, win: 0, frac: 0, t: null };
const cursors = new Map();
const wrap = (d) => ((((d + 180) % 360) + 360) % 360) - 180;

// derived series
for (const s of SUMMARY) {
  const d = FLIGHTS[s.flight];
  d.heading_u = d.heading_deg.map((h) => s.th + wrap(h - s.th));
  d.energy = d.altitude_ft.map((h, i) => h + d.vt_fts[i] ** 2 / (2 * 32.174));
  d.reward_shaped = d.reward.slice();
  d.reward_shaped[d.reward_shaped.length - 1] -= s.ok ? 200 : -200;
}

const NS = 'http://www.w3.org/2000/svg';
function el(tag, attrs, parent) {
  const e = document.createElementNS(NS, tag);
  for (const k in attrs) e.setAttribute(k, attrs[k]);
  if (parent) parent.appendChild(e);
  return e;
}
const ctx = document.createElement('canvas').getContext('2d');
function textW(s) { ctx.font = '11.5px sans-serif'; return ctx.measureText(s).width; }
function niceTicks(lo, hi, n) {
  const raw = (hi - lo) / n, mag = Math.pow(10, Math.floor(Math.log10(raw)));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => s >= raw) || 10 * mag;
  const out = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-9; v += step) out.push(+v.toFixed(10));
  return { ticks: out, step };
}
function fmtTick(v, step) {
  const dec = step >= 1 ? 0 : Math.min(4, Math.ceil(-Math.log10(step)));
  return v.toLocaleString('en-US', { minimumFractionDigits: dec, maximumFractionDigits: dec });
}
function fmt(v, dec) { return v.toLocaleString('en-US', { minimumFractionDigits: dec, maximumFractionDigits: dec }); }
function bisect(T, t) { let lo = 0, hi = T.length; while (lo < hi) { const m = (lo + hi) >> 1; if (T[m] < t) lo = m + 1; else hi = m; } return lo; }

function draw(box) {
  const cfg = PANELS[box.dataset.p];
  const d = FLIGHTS[S.flight], s = SUMMARY.find((x) => x.flight === S.flight);
  const T = d.time_s, Y = d[cfg.col], dur = T[T.length - 1];
  const win = S.win > 0 && S.win < dur ? S.win : dur;
  const t0 = win < dur ? S.frac * (dur - win) : 0, t1 = t0 + win;
  const i0 = Math.max(0, bisect(T, t0) - 1), i1 = Math.min(T.length, bisect(T, t1) + 1);
  let lo = Infinity, hi = -Infinity;
  for (let i = i0; i < i1; i++) { lo = Math.min(lo, Y[i]); hi = Math.max(hi, Y[i]); }
  const tgt = cfg.target ? s[cfg.target] : null;
  if (tgt !== null) { lo = Math.min(lo, tgt - cfg.tol); hi = Math.max(hi, tgt + cfg.tol); }
  if (cfg.inc && cfg.limits && S.win === 0) { lo = Math.min(lo, ...cfg.limits); hi = Math.max(hi, ...cfg.limits); }
  if (cfg.inc && cfg.refs && S.win === 0) { lo = Math.min(lo, ...cfg.refs); hi = Math.max(hi, ...cfg.refs); }
  if (cfg.zero) { lo = Math.min(lo, 0); hi = Math.max(hi, 0); }
  if (hi - lo < 1e-6) { hi += 1; lo -= 1; }
  const pad = (hi - lo) * 0.08; lo -= pad; hi += pad;
  const yt = niceTicks(lo, hi, 4);

  const W = Math.max(280, box.clientWidth), H = cfg.h || 120, mt = 18, mb = 20, mr = 10;
  const ml = Math.ceil(Math.max(...yt.ticks.map((v) => textW(fmtTick(v, yt.step))))) + 12;
  const X = (t) => ml + (t - t0) / (t1 - t0) * (W - ml - mr);
  const Yp = (v) => mt + (hi - v) / (hi - lo) * (H - mt - mb);
  box.innerHTML = '';
  const svg = el('svg', { viewBox: `0 0 ${W} ${H}`, role: 'img' }, box);
  for (const v of yt.ticks) {
    el('line', { x1: ml, x2: W - mr, y1: Yp(v), y2: Yp(v), stroke: v === 0 && cfg.zero ? '#c9c8c3' : '#efeeea' }, svg);
    const tx = el('text', { x: ml - 6, y: Yp(v) + 4, 'text-anchor': 'end' }, svg); tx.textContent = fmtTick(v, yt.step);
  }
  const xt = niceTicks(t0, t1, Math.max(2, Math.floor((W - ml - mr) / 90)));
  el('line', { x1: ml, x2: W - mr, y1: H - mb, y2: H - mb, stroke: '#c9c8c3' }, svg);
  for (const v of xt.ticks) {
    el('line', { x1: X(v), x2: X(v), y1: H - mb, y2: H - mb + 3, stroke: '#c9c8c3' }, svg);
    const tx = el('text', { x: X(v), y: H - 5, 'text-anchor': 'middle' }, svg); tx.textContent = fmtTick(v, xt.step);
  }
  const clipId = 'c' + Math.random().toString(36).slice(2);
  el('rect', { x: ml, y: 0, width: W - ml - mr, height: H - mb }, el('clipPath', { id: clipId }, svg));
  const g = el('g', { 'clip-path': `url(#${clipId})` }, svg);
  if (tgt !== null) {
    el('rect', { x: ml, width: W - ml - mr, y: Yp(tgt + cfg.tol), height: Math.max(0, Yp(tgt - cfg.tol) - Yp(tgt + cfg.tol)), fill: 'var(--target)', opacity: 0.14 }, g);
    el('line', { x1: ml, x2: W - mr, y1: Yp(tgt), y2: Yp(tgt), stroke: 'var(--target)', 'stroke-width': 2, 'stroke-dasharray': '6 4' }, g);
  }
  for (const v of cfg.limits || []) el('line', { x1: ml, x2: W - mr, y1: Yp(v), y2: Yp(v), stroke: 'var(--limit)', 'stroke-width': 1.5, 'stroke-dasharray': '2 3' }, g);
  for (const v of cfg.refs || []) el('line', { x1: ml, x2: W - mr, y1: Yp(v), y2: Yp(v), stroke: 'var(--ref)', 'stroke-width': 1.5, 'stroke-dasharray': '6 4' }, g);
  let dstr = '';
  for (let i = i0; i < i1; i++) dstr += (i === i0 ? 'M' : 'L') + X(T[i]).toFixed(1) + ',' + Yp(Y[i]).toFixed(1);
  el('path', { d: dstr, fill: 'none', stroke: 'var(--actual)', 'stroke-width': 2, 'stroke-linejoin': 'round' }, g);
  if (t1 - t0 <= 2.01) for (let i = i0; i < i1; i++) el('circle', { cx: X(T[i]), cy: Yp(Y[i]), r: 2.3, fill: 'var(--actual)' }, g);

  const cur = el('line', { y1: mt - 4, y2: H - mb, stroke: '#5f5e5a', 'stroke-width': 1, visibility: 'hidden' }, svg);
  const dot = el('circle', { r: 4, fill: 'var(--actual)', stroke: '#fff', 'stroke-width': 2, visibility: 'hidden' }, svg);
  const read = el('text', { x: W - mr, y: 12, 'text-anchor': 'end', class: 'read' }, svg);
  const setCursor = (t) => {
    const inside = t !== null && t >= t0 && t <= t1;
    const k = inside ? Math.min(T.length - 1, Math.max(0, Math.round(t / 0.02) - 1)) : i1 - 1;
    cur.setAttribute('visibility', inside ? 'visible' : 'hidden');
    dot.setAttribute('visibility', inside ? 'visible' : 'hidden');
    if (inside) { cur.setAttribute('x1', X(T[k])); cur.setAttribute('x2', X(T[k])); dot.setAttribute('cx', X(T[k])); dot.setAttribute('cy', Yp(Y[k])); }
    read.textContent = `${T[k].toFixed(2)}초 · ${fmt(Y[k], cfg.dec)}${cfg.unit}` + (tgt !== null ? ` / 목표 ${fmt(tgt, cfg.dec)}${cfg.unit}` : '');
  };
  cursors.set(box, setCursor);
  setCursor(S.t);
  const hit = el('rect', { x: ml, y: 0, width: W - ml - mr, height: H - mb, fill: 'transparent' }, svg);
  hit.addEventListener('pointermove', (ev) => {
    const r = svg.getBoundingClientRect();
    const px = (ev.clientX - r.left) * (W / r.width);
    S.t = t0 + (px - ml) / (W - ml - mr) * (t1 - t0);
    cursors.forEach((fn) => fn(S.t));
  });
  hit.addEventListener('pointerleave', () => { S.t = null; cursors.forEach((fn) => fn(null)); });
}

function drawAll() { document.querySelectorAll('.plot').forEach(draw); }
function select(f) {
  S.flight = f; S.t = null;
  document.getElementById('flight').value = String(f);
  document.querySelectorAll('#ftable tr').forEach((tr) => tr.classList.toggle('sel', tr.dataset.f === String(f)));
  drawAll();
}
const tb = document.getElementById('ftable');
for (const s of SUMMARY) {
  const tr = document.createElement('tr'); tr.dataset.f = s.flight; tr.tabIndex = 0;
  for (const c of [`비행기 ${s.flight}`, s.tp, s.th, s.tv, s.v0, s.ok ? '성공' : '실패', s.dur.toFixed(1)]) {
    const td = document.createElement('td'); td.textContent = c; tr.appendChild(td);
  }
  tr.addEventListener('click', () => select(s.flight));
  tr.addEventListener('keydown', (e) => { if (e.key === 'Enter') select(s.flight); });
  tb.appendChild(tr);
}
document.getElementById('flight').addEventListener('change', (e) => select(+e.target.value));
document.getElementById('win').addEventListener('change', (e) => {
  S.win = +e.target.value; document.getElementById('pos').disabled = S.win === 0; drawAll();
});
document.getElementById('pos').addEventListener('input', (e) => { S.frac = +e.target.value / 1000; drawAll(); });
let rt; window.addEventListener('resize', () => { clearTimeout(rt); rt = setTimeout(drawAll, 120); });
select(4);
</script>
</body>
</html>
'''

html = TEMPLATE.replace('__FLIGHTS__', json.dumps(flights, separators=(',', ':'))).replace(
    '__SUMMARY__', json.dumps(summary, separators=(',', ':')))
out = os.path.join(DATA, 'flight_explorer.html')
open(out, 'w', encoding='utf-8').write(html)
print(out, f'{len(html) / 1024:.0f} KB')
