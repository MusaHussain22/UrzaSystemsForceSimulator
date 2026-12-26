// Helmet Pusher front end: state, API calls and panels. The 3D view lives in viewer.js.
import { Viewer, FORCE_COLORS, FORCE_LABELS, forceLevel } from './viewer.js';

const S = {
  boot: null, cfg: null, design: null, selected: null, hover: null, state: 'worn',
  seq: 0, client: Math.random().toString(36).slice(2), ctl: null, timer: 0, pending: false,
  unsaved: false, exact: 'off', tab: 'electrodes', filKey: '', cards: {}, syncers: [], parts: null, partsTimer: 0,
};
let viewer = null;

// ---------------------------------------------------------------------------------------------------------
// small helpers
// ---------------------------------------------------------------------------------------------------------
const $ = (id) => document.getElementById(id);
function h(tag, attrs, ...kids) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v === null || v === undefined || v === false) continue;
    if (k === 'class') el.className = v;
    else if (k === 'text') el.textContent = v;
    else if (k.startsWith('on')) el.addEventListener(k.slice(2), v);
    else if (k === 'dataset') Object.assign(el.dataset, v);
    else el.setAttribute(k, v === true ? '' : v);
  }
  for (const k of kids.flat()) if (k !== null && k !== undefined && k !== false) el.append(k.nodeType ? k : document.createTextNode(String(k)));
  return el;
}
// append children, skipping null / false (Element.append would print them as text)
const add = (parent, ...kids) => { for (const k of kids.flat()) if (k !== null && k !== undefined && k !== false) parent.append(k); return parent; };
const fx = (v, d = 1) => (v === null || v === undefined || !isFinite(v) ? '–' : Number(v).toFixed(d));
const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
const clone = (o) => JSON.parse(JSON.stringify(o));

async function api(path, body, signal) {
  const opt = body === undefined ? { signal } : { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body), signal };
  const r = await fetch(path, opt);
  let data = null;
  try { data = await r.json(); } catch (e) { /* not JSON */ }
  if (!r.ok) throw new Error((data && data.error) || `${path}: HTTP ${r.status}`);
  return data;
}

async function pollJob(id, onProgress) {
  for (;;) {
    const j = await api('/api/job/' + id);
    if (onProgress) onProgress(j);
    if (j.status === 'done') return j.result;
    if (j.status !== 'running') throw new Error(j.error || 'The job stopped.');
    await new Promise((r) => setTimeout(r, 300));
  }
}

let toastTimer = 0;
function toast(msg, kind) {
  const t = $('toast');
  t.textContent = msg;
  t.dataset.kind = kind || 'info';
  t.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { t.hidden = true; }, kind === 'error' ? 9000 : 4200);
}

// ---------------------------------------------------------------------------------------------------------
// design requests: debounced, stale responses dropped, in-flight request aborted
// ---------------------------------------------------------------------------------------------------------
function changed(opts = {}) {
  S.unsaved = true;
  $('unsaved').hidden = false;
  if (S.exact !== 'off') dropExact();
  S.pending = true;
  clearTimeout(S.timer);
  S.timer = setTimeout(runDesign, opts.now ? 0 : 80);
}

async function runDesign() {
  S.timer = 0;
  if (S.ctl) S.ctl.abort();
  const ctl = new AbortController();
  S.ctl = ctl;
  const seq = ++S.seq;
  $('status').classList.add('busy');
  try {
    const d = await api('/api/design', { config: S.cfg, client: S.client, seq }, ctl.signal);
    if (seq !== S.seq || d.stale) return;
    S.pending = false;
    applyDesign(d, !S.timer);
  } catch (e) {
    if (e.name === 'AbortError') return;
    if (seq === S.seq) { S.pending = false; setStatus('Design failed: ' + e.message, true); }
  } finally {
    if (seq === S.seq) $('status').classList.remove('busy');
  }
}

function applyDesign(d, adopt) {
  S.design = d;
  if (adopt && d.config) {
    const keep = { custom_filaments: S.cfg.custom_filaments, calibration: S.cfg.calibration };
    S.cfg = clone(d.config);
    delete S.cfg.autosize_notes;
    S.cfg.custom_filaments = S.cfg.custom_filaments || keep.custom_filaments || [];
    S.cfg.calibration = S.cfg.calibration || keep.calibration || {};
  }
  if (viewer) viewer.setDesign(d);
  updateFilaments(d.filaments);
  for (const n of S.boot.site_order) updateCard(n);
  for (const s of S.syncers) s();
  updateWarnings();
  const tot = d.totals || {};
  setStatus(`${tot.n ?? Object.keys(d.sites).length} electrodes, ${fx(tot.force_sum, 1)} N total, solved in ${fx(d.ms, 0)} ms`);
  if (S.tab === 'export') scheduleParts();
}

function setStatus(text, bad) {
  const s = $('status');
  s.textContent = text;
  s.classList.toggle('bad', !!bad);
}

// ---------------------------------------------------------------------------------------------------------
// controls
// ---------------------------------------------------------------------------------------------------------
// A labelled slider with a number box. get/set read and write the config; hardMin/hardMax bound typed values.
function numRow(o) {
  const range = h('input', { type: 'range', min: o.min, max: o.max, step: o.step, 'aria-label': o.label });
  const num = h('input', { type: 'number', min: o.hardMin ?? o.min, max: o.hardMax ?? o.max, step: o.step, inputmode: 'decimal', 'aria-label': o.label + (o.unit ? ` (${o.unit})` : '') });
  const note = h('span', { class: 'note' });
  const el = h('div', { class: 'row' + (o.cls ? ' ' + o.cls : ''), title: o.title || null },
    h('span', { class: 'lab' }, o.label), range, h('span', { class: 'numbox' }, num, h('i', {}, o.unit || '')), o.extra || null, note);
  const digits = o.digits ?? (String(o.step).includes('.') ? String(o.step).split('.')[1].length : 0);
  const put = (v, from) => {
    if (from !== range) range.value = v;
    if (from !== num) num.value = Number(v).toFixed(digits);
  };
  range.addEventListener('input', () => { const v = Number(range.value); o.set(v); put(v, range); changed(); });
  num.addEventListener('change', () => {
    let v = Number(num.value);
    if (!isFinite(v) || num.value === '') { put(o.get()); return; }
    v = clamp(v, o.hardMin ?? o.min, o.hardMax ?? o.max);
    o.set(v); put(v); changed();
  });
  num.addEventListener('keydown', (e) => { if (e.key === 'Enter') num.blur(); });
  const sync = () => {
    const v = o.get();
    if (v === null || v === undefined) return;
    if (document.activeElement !== range) range.value = v;
    if (document.activeElement !== num) num.value = Number(v).toFixed(digits);
  };
  sync();
  return { el, sync, range, num, note, setDisabled: (d) => { range.disabled = d; num.disabled = d; el.classList.toggle('disabled', d); } };
}

function checkRow(label, get, set, title) {
  const box = h('input', { type: 'checkbox' });
  const el = h('label', { class: 'check', title: title || null }, box, h('span', {}, label));
  box.addEventListener('change', () => { set(box.checked); changed(); });
  const sync = () => { box.checked = !!get(); };
  sync();
  return { el, sync, box };
}

// ---------------------------------------------------------------------------------------------------------
// electrode cards
// ---------------------------------------------------------------------------------------------------------
function buildElectrodes() {
  const pane = $('pane-electrodes');
  pane.textContent = '';
  pane.append(h('div', { class: 'cols-cap' }, h('span', {}, 'Electrode'), h('span', {}, 'Push toward the scalp'), h('span', {}, 'Contact force')));
  for (const n of S.boot.site_order) {
    const sc = () => S.cfg.sites[n];
    const c = { name: n };
    // ---- head row
    c.idName = h('b', {}, n);
    c.idCh = h('span', {});
    c.capL = h('span', { class: 'cap-l' }, 'Preload');
    c.capV = h('span', { class: 'cap-v' });
    c.main = h('input', { type: 'range', class: 'main-slider', 'aria-label': `${n} push distance` });
    c.fNum = h('b', {}, '–');
    c.fLvl = h('span', { class: 'lvl' });
    c.fFill = h('i', { class: 'fill' });
    c.fT = h('i', { class: 'tick target', title: 'target force' });
    c.fM = h('i', { class: 'tick max', title: 'force limit' });
    c.warn = h('span', { class: 'warn-dot', hidden: true });
    c.head = h('div', { class: 'card-head', role: 'button', tabindex: 0, 'aria-expanded': 'false' },
      h('div', { class: 'id' }, c.idName, c.idCh),
      h('div', { class: 'main' }, h('div', { class: 'cap' }, c.capL, c.capV), c.main),
      h('div', { class: 'force' }, h('div', { class: 'fnum' }, c.fNum, ' N ', c.fLvl), h('div', { class: 'fbar' }, c.fFill, c.fT, c.fM)),
      c.warn);
    c.main.addEventListener('click', (e) => e.stopPropagation());
    c.main.addEventListener('input', () => {
      const v = Number(c.main.value);
      if (sc().depth_base === null) sc().design_defl = v; else sc().depth_base = v;
      c.rows.forEach((r) => r.sync());
      changed();
    });
    c.head.addEventListener('click', () => selectSite(S.selected === n ? null : n, true));
    c.head.addEventListener('keydown', (e) => { if ((e.key === 'Enter' || e.key === ' ') && e.target === c.head) { e.preventDefault(); c.head.click(); } });

    // ---- body
    c.arm = h('div', { class: 'armline' });
    c.auto = checkRow('Auto depth (scalp gap + preload)', () => sc().depth_base === null, (on) => {
      const info = S.design && S.design.sites[n];
      sc().depth_base = on ? null : Math.round((info ? info.depth_base : sc().gap + sc().design_defl) * 2) / 2;
      syncCardInputs(n);
    }, 'On: the arm is designed so the electrode sits this far past the scalp at click 0. Off: set the depth yourself.');
    c.preload = numRow({ label: 'Preload at click 0', min: 0, max: 12, hardMax: 25, step: 0.5, unit: 'mm', get: () => sc().design_defl, set: (v) => { sc().design_defl = v; },
      title: 'How far the scalp pushes the electrode back with the cup at click 0. More preload = more force.' });
    c.depth = numRow({ label: 'Design depth', min: 0, max: 40, hardMax: 80, step: 0.5, unit: 'mm', get: () => (sc().depth_base === null ? (S.design && S.design.sites[n] ? S.design.sites[n].depth_base : null) : sc().depth_base),
      set: (v) => { sc().depth_base = v; }, title: 'How far the electrode is pushed in from its CAD position at click 0. Changing it reshapes the arm.' });
    c.gap = numRow({ label: 'Scalp gap', min: 0, max: 30, hardMin: -15, hardMax: 60, step: 0.5, unit: 'mm', get: () => sc().gap, set: (v) => { sc().gap = v; },
      title: 'Distance the electrode face has to travel from its position in the helmet CAD to touch this wearer\'s scalp.' });
    c.clicks = h('div', { class: 'clicks', role: 'group', 'aria-label': 'Click setting' });
    c.clickNote = h('span', { class: 'note' });
    const clickRow = h('div', { class: 'row clickrow', title: 'Cup position on its 1 mm click scale. Each click pushes the electrode 1 mm further in.' },
      h('span', { class: 'lab' }, 'Click setting'), c.clicks, c.clickNote);
    c.sizeBtn = h('button', { type: 'button', class: 'btn mini', title: 'Pick the thickness that gives the target force at this setting', onclick: () => autosize([n], c.sizeBtn) }, 'Size');
    c.t = numRow({ label: 'Arm thickness', min: 1.2, max: 8, step: 0.1, unit: 'mm', get: () => sc().t, set: (v) => { sc().t = v; }, extra: c.sizeBtn, cls: 'with-btn',
      title: 'Thickness in the bending direction. Stiffness goes with the cube of it.' });
    c.fil = h('select', { 'aria-label': `${n} arm filament` });
    c.fil.addEventListener('change', () => { sc().filament = c.fil.value; changed(); });
    c.filNote = h('span', { class: 'note' });
    const filRow = h('div', { class: 'row filrow' }, h('span', { class: 'lab' }, 'Arm filament'), c.fil, c.filNote);
    c.enabled = checkRow('Include this electrode', () => sc().enabled, (on) => { sc().enabled = on; });
    c.read = {};
    const cell = (key, label, title) => { const v = h('b', {}); c.read[key] = v; return h('div', { class: 'cell', title: title || null }, h('span', {}, label), v); };
    c.readout = h('div', { class: 'readout' },
      cell('defl', 'Deflection', 'How far the scalp pushes the electrode back'),
      cell('k', 'Stiffness', 'Initial spring rate of the arm at the electrode'),
      cell('p', 'Pressure', 'Force spread over the gel face'),
      cell('strain', 'Strain', 'Peak strain in the arm compared with the filament\'s working limit'),
      cell('len', 'Free length'),
      cell('tilt', 'Tip tilt', 'Angle between the cup and the scalp normal when worn'));
    c.canvas = h('canvas', { class: 'curve', width: 10, height: 10, 'aria-label': `${n} force against deflection` });
    c.canvas.addEventListener('pointermove', (e) => { const r = c.canvas.getBoundingClientRect(); c.hoverX = e.clientX - r.left; drawCurve(c); });
    c.canvas.addEventListener('pointerleave', () => { c.hoverX = null; drawCurve(c); });
    c.rows = [c.auto, c.preload, c.depth, c.gap, c.t, c.enabled];
    c.body = h('div', { class: 'card-body' }, c.arm, c.auto.el, c.preload.el, c.depth.el, c.gap.el, clickRow, c.t.el, filRow,
      h('div', { class: 'meas' }, c.readout, h('div', { class: 'curve-wrap' }, c.canvas)), c.enabled.el);
    c.el = h('section', { class: 'card', dataset: { site: n } }, c.head, c.body);
    c.el.addEventListener('pointerenter', () => setHover(n));
    c.el.addEventListener('pointerleave', () => setHover(null));
    S.cards[n] = c;
    pane.append(c.el);
  }
}

function syncCardInputs(n) {
  const c = S.cards[n];
  c.rows.forEach((r) => r.sync());
}

function siteWarnings(n) {
  if (!S.design) return [];
  return S.design.warnings.filter((w) => warnSites(w).includes(n));
}

function warnSites(w) {
  const raw = String(w.site || '');
  return raw.split('/').map((p) => {
    let s = p.replace(/^(Arm|Cup|Puck)_/, '');
    if (!S.boot.site_order.includes(s)) s = s.replace(/_\d+$/, '');
    return s;
  }).filter((s) => S.boot.site_order.includes(s));
}

function updateCard(n) {
  const c = S.cards[n], d = S.design;
  if (!c || !d) return;
  const sc = S.cfg.sites[n], info = d.sites[n], g = d.config.global;
  const auto = sc.depth_base === null;
  c.el.classList.toggle('off', !info);
  c.rows.forEach((r) => r.sync());
  c.preload.el.hidden = !auto;
  c.depth.el.hidden = auto;
  // head slider follows the mode
  c.capL.textContent = auto ? 'Preload' : 'Depth';
  const mainVal = auto ? sc.design_defl : sc.depth_base;
  c.main.min = 0; c.main.max = auto ? 12 : 40; c.main.step = 0.5;
  if (document.activeElement !== c.main) c.main.value = mainVal;
  c.capV.textContent = fx(mainVal, 1) + ' mm';
  c.main.disabled = !info;
  const ws = siteWarnings(n);
  c.warn.hidden = ws.length === 0;
  c.warn.textContent = ws.length;
  c.warn.title = ws.map((w) => w.msg).join('\n');
  if (!info) {
    c.idCh.textContent = sc.enabled ? 'not built' : 'off';
    c.fNum.textContent = '–';
    c.fLvl.textContent = sc.enabled ? 'see warnings' : 'not included';
    c.fFill.style.width = '0';
    c.arm.textContent = sc.enabled ? 'This arm could not be built with the current settings.' : 'This electrode is switched off.';
    return;
  }
  const level = forceLevel(info.force, g.f_target, g.f_max);
  c.idCh.textContent = info.dummy ? 'dummy' : info.cyton;
  c.idCh.title = info.dummy ? 'Mirrored dummy for balance, not wired' : 'OpenBCI Cyton input ' + info.cyton;
  c.fNum.textContent = fx(info.force, 2);
  c.fLvl.textContent = FORCE_LABELS[level];
  c.el.dataset.level = level;
  const scale = g.f_max * 1.3;
  c.fFill.style.width = clamp(info.force / scale, 0, 1) * 100 + '%';
  c.fFill.style.background = FORCE_COLORS[level];
  c.fT.style.left = clamp(g.f_target / scale, 0, 1) * 100 + '%';
  c.fM.style.left = clamp(g.f_max / scale, 0, 1) * 100 + '%';
  c.arm.textContent = `${info.arm === 'bow' ? 'Bow arm (a foot on each rail)' : 'Cantilever arm'}, ${fx(info.free_length, 0)} mm free length, E = ${fx(info.E, 0)} MPa`;
  // notes
  c.depth.note.textContent = `touches the scalp from ${fx(info.depth_min, 1)} mm`;
  c.depth.note.classList.toggle('bad', info.depth_base < info.depth_min - 1e-6);
  c.preload.note.textContent = `design depth ${fx(info.depth_base, 1)} mm`;
  const gapMin = info.gap_min;
  if (gapMin !== undefined && gapMin !== null) {
    c.gap.note.textContent = `cup fits from ${fx(gapMin, 1)} mm`;
    c.gap.note.classList.toggle('bad', sc.gap < gapMin - 1e-6);
  } else c.gap.note.textContent = '';
  // clicks
  const range = g.click_range, stop = info.hard_stop_click;
  if (c.clicks.childElementCount !== range + 1) {
    c.clicks.textContent = '';
    for (let k = 0; k <= range; k++) {
      c.clicks.append(h('button', { type: 'button', onclick: () => { S.cfg.sites[n].click = k; updateCard(n); changed(); } }, String(k)));
    }
  }
  [...c.clicks.children].forEach((b, k) => {
    b.classList.toggle('on', k === sc.click);
    b.classList.toggle('past', k > stop);
    b.setAttribute('aria-pressed', k === sc.click ? 'true' : 'false');
    b.title = k > stop ? `Click ${k} is past the hard stop: the force would exceed the limit` : `Click ${k}: electrode ${k} mm further in`;
  });
  c.clickNote.textContent = range === 0 ? 'fixed cup (click range 0)' : stop >= range ? `hard stop at ${stop} (end of scale)` : `hard stop at ${stop}`;
  c.clickNote.classList.toggle('bad', sc.click > stop);
  if (c.fil.value !== sc.filament) c.fil.value = sc.filament;
  const f = (d.filaments || []).find((x) => x.key === info.filament);
  c.filNote.textContent = f && f.calibrated ? `calibrated ×${fx(f.calibration, 2)}` : '';
  // readouts
  c.read.defl.textContent = fx(info.deflection, 1) + ' mm';
  c.read.k.textContent = fx(info.k0, 3) + ' N/mm';
  c.read.p.textContent = fx(info.pressure_kpa, 1) + ' kPa';
  c.read.strain.textContent = `${fx(info.strain * 100, 2)} % of ${fx(info.strain_limit * 100, 1)} %`;
  c.read.strain.classList.toggle('bad', info.strain > info.strain_limit);
  c.read.len.textContent = fx(info.free_length, 0) + ' mm';
  c.read.tilt.textContent = fx(info.tip_tilt_deg, 1) + '°';
  if (S.selected === n) drawCurve(c);
}

// force against deflection, with the operating point and each click position
function drawCurve(c) {
  const d = S.design, info = d && d.sites[c.name];
  const cv = c.canvas;
  const w = cv.clientWidth, hgt = cv.clientHeight;
  if (!info || !w || !hgt) return;
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  if (cv.width !== Math.round(w * dpr) || cv.height !== Math.round(hgt * dpr)) { cv.width = Math.round(w * dpr); cv.height = Math.round(hgt * dpr); }
  const ctx = cv.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, hgt);
  const g = d.config.global, xs = info.curve.delta, ys = info.curve.force;
  const L = 30, R = 8, T = 8, B = 20;
  const xMax = Math.max(8, Math.min(xs[xs.length - 1], Math.max(info.deflection * 1.6, 10)));
  const yMax = Math.max(g.f_max * 1.25, info.force * 1.15, 0.5);
  const X = (v) => L + (v / xMax) * (w - L - R), Y = (v) => hgt - B - (v / yMax) * (hgt - T - B);
  const at = (x) => { let i = 1; while (i < xs.length - 1 && xs[i] < x) i++; const k = (x - xs[i - 1]) / ((xs[i] - xs[i - 1]) || 1); return ys[i - 1] + (ys[i] - ys[i - 1]) * clamp(k, 0, 1); };
  ctx.font = '10px system-ui, "Segoe UI", sans-serif';
  ctx.lineWidth = 1;
  // grid and axes
  const yStep = yMax > 6 ? 2 : yMax > 3 ? 1 : 0.5, xStep = xMax > 16 ? 5 : xMax > 8 ? 4 : 2;
  ctx.textAlign = 'right'; ctx.textBaseline = 'middle';
  for (let v = 0; v <= yMax + 1e-9; v += yStep) {
    ctx.strokeStyle = v === 0 ? '#59626c' : '#2c3238';
    ctx.beginPath(); ctx.moveTo(L, Math.round(Y(v)) + 0.5); ctx.lineTo(w - R, Math.round(Y(v)) + 0.5); ctx.stroke();
    ctx.fillStyle = '#8f99a3'; ctx.fillText(yStep < 1 ? v.toFixed(1) : String(v), L - 5, Y(v));
  }
  ctx.textAlign = 'center'; ctx.textBaseline = 'top';
  for (let v = 0; v <= xMax + 1e-9; v += xStep) ctx.fillText(String(v), X(v), hgt - B + 4);
  ctx.textAlign = 'right'; ctx.fillText('mm', w - R, hgt - B + 4);
  ctx.textAlign = 'left'; ctx.textBaseline = 'top'; ctx.fillText('N', 4, 1);
  // target and limit
  const ref = (v, color, label) => {
    if (v > yMax) return;
    ctx.strokeStyle = color; ctx.setLineDash([4, 3]);
    ctx.beginPath(); ctx.moveTo(L, Math.round(Y(v)) + 0.5); ctx.lineTo(w - R, Math.round(Y(v)) + 0.5); ctx.stroke(); ctx.setLineDash([]);
    ctx.fillStyle = '#aeb6be'; ctx.textAlign = 'right'; ctx.textBaseline = 'bottom'; ctx.fillText(label, w - R - 2, Y(v) - 2);
  };
  ref(g.f_target, FORCE_COLORS.ok, 'target');
  ref(g.f_max, FORCE_COLORS.over, 'limit');
  // curve
  ctx.save();
  ctx.beginPath(); ctx.rect(L, T - 4, w - L - R, hgt - T - B + 4); ctx.clip();
  ctx.strokeStyle = '#d5dae0'; ctx.lineWidth = 2; ctx.lineJoin = 'round';
  ctx.beginPath();
  xs.forEach((x, i) => { if (i === 0) ctx.moveTo(X(x), Y(ys[i])); else ctx.lineTo(X(x), Y(ys[i])); });
  ctx.stroke();
  // click positions
  for (let k = 0; k <= g.click_range; k++) {
    const dx = Math.max(0, info.depth_base + k - info.gap);
    if (dx > xMax || k === info.click) continue;
    ctx.beginPath(); ctx.arc(X(dx), Y(at(dx)), 3, 0, Math.PI * 2);
    ctx.fillStyle = '#1f2327'; ctx.fill();
    ctx.strokeStyle = k > info.hard_stop_click ? FORCE_COLORS.over : '#aeb6be'; ctx.lineWidth = 1.5; ctx.stroke();
  }
  ctx.restore();
  // operating point
  const ox = X(Math.min(info.deflection, xMax)), oy = Y(Math.min(info.force, yMax));
  ctx.beginPath(); ctx.arc(ox, oy, 5, 0, Math.PI * 2);
  ctx.fillStyle = FORCE_COLORS[forceLevel(info.force, g.f_target, g.f_max)]; ctx.fill();
  ctx.strokeStyle = '#1f2327'; ctx.lineWidth = 2; ctx.stroke();
  // hover read-out
  if (c.hoverX !== null && c.hoverX !== undefined && c.hoverX >= L && c.hoverX <= w - R) {
    const xv = ((c.hoverX - L) / (w - L - R)) * xMax, yv = at(xv);
    ctx.strokeStyle = '#6b7480'; ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(Math.round(c.hoverX) + 0.5, T); ctx.lineTo(Math.round(c.hoverX) + 0.5, hgt - B); ctx.stroke();
    ctx.beginPath(); ctx.arc(c.hoverX, Y(Math.min(yv, yMax)), 3, 0, Math.PI * 2); ctx.fillStyle = '#e6e8ea'; ctx.fill();
    const txt = `${xv.toFixed(1)} mm  ${yv.toFixed(2)} N`;
    const tw = ctx.measureText(txt).width + 8, tx = clamp(c.hoverX - tw / 2, L, w - R - tw);
    ctx.fillStyle = '#0f1113'; ctx.fillRect(tx, T - 6, tw, 14);
    ctx.fillStyle = '#e6e8ea'; ctx.textAlign = 'left'; ctx.textBaseline = 'middle'; ctx.fillText(txt, tx + 4, T + 1);
  }
}

function selectSite(n, focus) {
  S.selected = n;
  for (const [k, c] of Object.entries(S.cards)) {
    const open = k === n;
    c.el.classList.toggle('open', open);
    c.head.setAttribute('aria-expanded', open ? 'true' : 'false');
  }
  if (viewer) { viewer.setSelected(n); if (n && focus) viewer.focus(n); }
  if (n) {
    if (S.tab !== 'electrodes') showTab('electrodes');
    const c = S.cards[n];
    updateCard(n);
    requestAnimationFrame(() => { drawCurve(c); c.el.scrollIntoView({ block: 'nearest' }); });
  }
}

function setHover(n) {
  if (S.hover === n) return;
  S.hover = n;
  for (const [k, c] of Object.entries(S.cards)) c.el.classList.toggle('hot', k === n);
  if (viewer) viewer.setHover(n);
}

// ---------------------------------------------------------------------------------------------------------
// setup pane
// ---------------------------------------------------------------------------------------------------------
const LINES_HELP = {
  along: 'Lines run along the arm (arm printed on its side). Strongest and springiest: bending is carried by continuous strands.',
  across: 'Lines run across the arm. Bending is carried by the bonds between neighbouring strands: softer and weaker than along.',
  stacked: 'Layers are stacked along the arm (arm printed standing up). Weakest: bending pulls the layers apart, so arms can snap at a layer line.',
};

function buildSetup() {
  const pane = $('pane-setup');
  pane.textContent = '';
  const G = () => S.cfg.global, D = S.boot.defaults.global;
  const add = (row) => { S.syncers.push(row.sync); return row.el; };
  const gnum = (key, label, min, max, step, unit, title) => add(numRow({ label, min, max, step, unit, title, get: () => G()[key], set: (v) => { G()[key] = v; } }));
  const group = (title, ...kids) => h('section', { class: 'group' }, h('h3', {}, title), ...kids);

  const linesSel = h('select', { id: 'linesSel', 'aria-label': 'Print-line direction' },
    h('option', { value: 'along' }, 'Along the arm'), h('option', { value: 'across' }, 'Across the arm'), h('option', { value: 'stacked' }, 'Stacked along the arm'));
  const linesHelp = h('p', { class: 'help' });
  linesSel.addEventListener('change', () => { G().lines = linesSel.value; linesHelp.textContent = LINES_HELP[linesSel.value]; changed(); });
  S.syncers.push(() => { linesSel.value = G().lines; linesHelp.textContent = LINES_HELP[G().lines] || ''; });
  const rigidSel = h('select', { id: 'rigidSel', 'aria-label': 'Filament for the hub and cups' });
  rigidSel.addEventListener('change', () => { G().rigid_filament = rigidSel.value; changed(); });
  S.rigidSel = rigidSel;
  S.syncers.push(() => { if (rigidSel.value !== G().rigid_filament) rigidSel.value = G().rigid_filament; });

  const gapIn = h('input', { type: 'number', step: 0.5, min: -15, max: 60, value: D ? S.boot.defaults.sites[S.boot.site_order[0]].gap : 14, id: 'allGaps', 'aria-label': 'Scalp gap for every electrode (mm)' });
  const gapBtn = h('button', { type: 'button', class: 'btn', onclick: () => {
    const v = Number(gapIn.value);
    if (!isFinite(v) || gapIn.value === '') return;
    for (const n of S.boot.site_order) S.cfg.sites[n].gap = clamp(v, -15, 60);
    for (const n of S.boot.site_order) syncCardInputs(n);
    changed({ now: true });
    toast(`Scalp gap set to ${fx(clamp(v, -15, 60), 1)} mm on every electrode`);
  } }, 'Apply to all');
  const autoBtn = h('button', { type: 'button', class: 'btn', id: 'autosizeBtn', onclick: () => autosize(null, autoBtn) }, 'Auto-size thickness');
  S.autoNotes = h('ul', { class: 'notes', id: 'autosizeNotes' });

  const groove = checkRow('Wire groove along each arm', () => G().groove_w > 0 && G().groove_d > 0, (on) => {
    if (on) { G().groove_w = G().groove_w > 0 ? G().groove_w : D.groove_w; G().groove_d = G().groove_d > 0 ? G().groove_d : D.groove_d; } else { G().groove_w = 0; }
  }, 'A channel on the shell side of the arm that carries the electrode lead toward the hub.');
  const neck = checkRow('Tilting neck before the cup', () => G().neck_len > 0, (on) => { G().neck_len = on ? (D.neck_len || 5) : 0; },
    'A thinner hinge just before the tip so the cup can settle flat on the scalp.');
  S.syncers.push(groove.sync, neck.sync);

  pane.append(
    group('Contact force',
      gnum('f_target', 'Target force', 0.1, 5, 0.1, 'N', 'Force each electrode should press with. Auto-size aims for this.'),
      gnum('f_max', 'Force limit', 0.2, 8, 0.1, 'N', 'Comfort limit. The cup hard stop is placed so no click can exceed it.')),
    group('Adjustment and arm',
      gnum('click_range', 'Click range', 0, 16, 1, 'mm', 'Travel of the cup on its click scale. 0 = fixed cup, lowest profile.'),
      gnum('arm_w', 'Arm width', 6, 20, 0.5, 'mm', 'Width of every arm = its height on the print bed.'),
      groove.el, neck.el),
    group('Printing',
      h('div', { class: 'row selrow' }, h('span', { class: 'lab' }, 'Print lines'), linesSel), linesHelp,
      h('div', { class: 'row selrow' }, h('span', { class: 'lab' }, 'Hub and cups'), rigidSel)),
    group('All electrodes',
      h('div', { class: 'row actrow' }, h('span', { class: 'lab' }, 'Set all gaps to'), h('span', { class: 'numbox' }, gapIn, h('i', {}, 'mm')), gapBtn),
      h('div', { class: 'row actrow' }, h('span', { class: 'lab' }, 'Arm thickness'), autoBtn, h('span', { class: 'note', id: 'autosizeState' })),
      h('p', { class: 'help' }, 'Auto-size picks each arm\'s thickness so it gives the target force at its current gap, depth and click. It may switch an arm between PETG and TPU when the target is out of reach.'),
      S.autoNotes),
    h('details', { class: 'group adv' }, h('summary', {}, 'Advanced geometry'),
      gnum('bow_inner_r', 'Bow U-turn radius', 1.5, 8, 0.1, 'mm', 'Inside radius of the U-turn on the bow arms (Cz, REF, Pz).'),
      gnum('hub_t', 'Hub thickness', 3, 8, 0.1, 'mm'),
      gnum('foot_t', 'Arm foot thickness', 2.5, 8, 0.1, 'mm'),
      gnum('shell_clear', 'Shell clearance', 0, 5, 0.1, 'mm', 'Gap kept between the moving parts and the inside of the shell.'),
      gnum('neck_len', 'Neck length', 0, 10, 0.5, 'mm', '0 switches the tilting neck off.'),
      gnum('neck_ratio', 'Neck thickness ratio', 0.3, 1, 0.05, '', 'Neck thickness divided by arm thickness.'),
      gnum('groove_w', 'Wire groove width', 0, 4, 0.1, 'mm'),
      gnum('groove_d', 'Wire groove depth', 0, 2, 0.1, 'mm'),
      gnum('post_h', 'Wire post height', 0, 4, 0.1, 'mm')),
  );
}

async function autosize(sites, btn) {
  const label = btn.textContent;
  btn.disabled = true;
  const st = sites ? null : $('autosizeState');
  try {
    const { job } = await api('/api/autosize', { config: S.cfg, sites: sites || undefined });
    const res = await pollJob(job, (j) => { btn.textContent = `Sizing ${Math.round(j.progress * 100)}%`; });
    const names = Object.keys(res.changed || {});
    for (const n of names) {
      const ch = res.changed[n];
      if (ch.t) S.cfg.sites[n].t = ch.t[1];
      if (ch.filament) S.cfg.sites[n].filament = ch.filament[1];
      syncCardInputs(n);
    }
    if (names.length) changed({ now: true });
    const notes = res.notes || [];
    if (!sites) {
      S.autoNotes.textContent = '';
      for (const n of names) {
        const ch = res.changed[n];
        const bits = [];
        if (ch.t) bits.push(`thickness ${fx(ch.t[0], 1)} → ${fx(ch.t[1], 1)} mm`);
        if (ch.filament) bits.push(`filament ${ch.filament[0]} → ${ch.filament[1]}`);
        S.autoNotes.append(h('li', {}, h('b', {}, n), ' ' + bits.join(', ')));
      }
      for (const x of notes) S.autoNotes.append(h('li', { class: 'warn' }, h('b', {}, x.site), ' ' + x.msg));
      if (st) st.textContent = names.length ? `${names.length} arm${names.length === 1 ? '' : 's'} changed` : 'already on target';
    }
    const extra = notes.filter((x) => !sites || sites.includes(x.site)).map((x) => `${x.site}: ${x.msg}`).join('; ');
    toast((names.length ? `Auto-size changed ${names.join(', ')}` : 'Auto-size: nothing to change') + (extra ? '. ' + extra : ''));
  } catch (e) {
    toast('Auto-size failed: ' + e.message, 'error');
  } finally {
    btn.disabled = false;
    btn.textContent = label;
  }
}

// ---------------------------------------------------------------------------------------------------------
// filaments pane + calibration dialog
// ---------------------------------------------------------------------------------------------------------
function updateFilaments(list) {
  if (!list) return;
  const key = JSON.stringify(list);
  if (key === S.filKey) return;
  S.filKey = key;
  S.filaments = list;
  const opts = (sel, cur) => {
    sel.textContent = '';
    for (const f of list) sel.append(h('option', { value: f.key }, f.name));
    if (cur && list.some((f) => f.key === cur)) sel.value = cur;
  };
  for (const n of S.boot.site_order) opts(S.cards[n].fil, S.cfg.sites[n].filament);
  if (S.rigidSel) opts(S.rigidSel, S.cfg.global.rigid_filament);
  opts($('calFil'), $('calFil').value);
  renderFilaments();
}

function renderFilaments() {
  const pane = $('pane-filaments');
  const list = S.filaments || [];
  const lines = S.cfg.global.lines;
  const used = (k) => S.boot.site_order.filter((n) => S.cfg.sites[n].enabled && S.cfg.sites[n].filament === k);
  pane.textContent = '';
  pane.append(h('p', { class: 'help' }, `Stiffness is the bending modulus for the current print-line direction (${lines}). Datasheet values vary between brands, TPU most of all: calibrate with the coupon before trusting a force.`));
  for (const f of list) {
    const u = used(f.key);
    const tag = f.calibrated ? h('span', { class: 'tag cal' }, `calibrated ×${fx(f.calibration, 2)}`) : h('span', { class: 'tag' }, f.custom ? 'your entry' : 'datasheet value');
    pane.append(h('section', { class: 'fil', dataset: { key: f.key } },
      h('div', { class: 'fil-head' }, h('b', {}, f.name), tag, h('span', { class: 'spacer' }),
        h('button', { type: 'button', class: 'btn mini', onclick: () => openCal(f.key) }, 'Calibrate'),
        f.custom ? h('button', { type: 'button', class: 'btn mini', onclick: () => removeCustom(f.key) }, 'Remove') : null),
      h('div', { class: 'fil-nums' },
        h('span', {}, h('i', {}, 'Stiffness'), ` ${fx(f.E_eff, 0)} MPa`),
        h('span', {}, h('i', {}, 'Working strain'), ` ${fx(f.max_strain_design * 100, 1)} %`),
        h('span', {}, h('i', {}, 'Arms'), ' ' + (u.length ? u.join(', ') : 'none'))),
      h('p', { class: 'fil-use' }, f.use || f.notes || '')));
  }
  const nm = h('input', { type: 'text', placeholder: 'Name, e.g. PCTG', maxlength: 40, id: 'cfName', 'aria-label': 'Custom filament name' });
  const em = h('input', { type: 'number', min: 1, max: 100000, step: 10, placeholder: '2000', id: 'cfE', 'aria-label': 'Bending modulus (MPa)' });
  const st = h('input', { type: 'number', min: 0.1, max: 50, step: 0.1, placeholder: '1.5', id: 'cfStrain', 'aria-label': 'Working strain (%)' });
  pane.append(h('section', { class: 'group' }, h('h3', {}, 'Add your own filament'),
    h('div', { class: 'cf-grid' },
      h('label', {}, 'Name', nm),
      h('label', {}, 'Modulus', h('span', { class: 'unit-in' }, em, h('i', {}, 'MPa'))),
      h('label', {}, 'Working strain', h('span', { class: 'unit-in' }, st, h('i', {}, '%')))),
    h('div', { class: 'row actrow' }, h('button', { type: 'button', class: 'btn', id: 'cfAdd', onclick: () => {
      const name = nm.value.trim(), E = Number(em.value), strain = Number(st.value);
      if (!name) return toast('Give the filament a name.', 'error');
      if (!(E >= 1 && E <= 100000)) return toast('Enter the modulus in MPa (PETG is about 2000, TPU 95A about 30).', 'error');
      if (!(strain >= 0.1 && strain <= 50)) return toast('Enter the working strain in percent (PETG is about 1.5).', 'error');
      let key = 'custom_' + name.toLowerCase().replace(/[^a-z0-9]+/g, '_').replace(/^_|_$/g, '');
      const taken = new Set(list.map((f) => f.key));
      for (let i = 2; taken.has(key); i++) key = key.replace(/(_\d+)?$/, '_' + i);
      S.cfg.custom_filaments.push({ key, name, family: 'custom', E_xy: E, E_z: Math.round(E * 0.85 * 10) / 10, max_strain_design: strain / 100,
        use: 'Your own entry. Calibrate it with the coupon.', notes: 'user-entered' });
      changed({ now: true });
      toast(`${name} added. Pick it in an electrode's filament list.`);
    } }, 'Add filament'),
    h('span', { class: 'note' }, 'Across-layer modulus is taken as 85 % of this.'))));
}

function removeCustom(key) {
  S.cfg.custom_filaments = S.cfg.custom_filaments.filter((f) => f.key !== key);
  delete S.cfg.calibration[key];
  for (const n of S.boot.site_order) if (S.cfg.sites[n].filament === key) S.cfg.sites[n].filament = 'petg';
  if (S.cfg.global.rigid_filament === key) S.cfg.global.rigid_filament = 'petg';
  changed({ now: true });
}

const cal = { timer: 0, result: null, seq: 0 };
function openCal(key) {
  const dlg = $('calDialog');
  $('calFil').value = key;
  const ts = S.boot.site_order.filter((n) => S.cfg.sites[n].enabled).map((n) => S.cfg.sites[n]);
  const pool = ts.filter((s) => s.filament === key);
  const count = {};
  for (const s of (pool.length ? pool : ts)) count[s.t] = (count[s.t] || 0) + 1;
  const t = Object.keys(count).sort((a, b) => count[b] - count[a])[0] || 2.5;
  $('calT').value = Number(t).toFixed(2);
  $('calB').value = Number(S.cfg.global.arm_w).toFixed(1);
  $('calL').value = Number(S.cfg.global.coupon_free_len ?? 70).toFixed(0);
  $('calMass').value = '';
  $('calDrop').value = '';
  cal.result = null;
  $('calApply').disabled = true;
  showCalState();
  if (dlg.showModal) dlg.showModal(); else dlg.setAttribute('open', '');
  $('calMass').focus();
}

function showCalState() {
  const key = $('calFil').value, f = (S.filaments || []).find((x) => x.key === key);
  const box = $('calResult');
  box.textContent = '';
  if (cal.result && cal.result.filament === key) {
    const r = cal.result;
    box.append(
      h('div', { class: 'cal-main' }, h('span', {}, 'Measured modulus'), h('b', {}, `${fx(r.E, 0)} MPa`), h('span', { class: 'note' }, `×${fx(r.factor, 2)} of the datasheet ${fx(r.E_nominal, 0)} MPa`)),
      h('div', { class: 'cal-sub' }, `Tip load ${fx(r.force_N, 3)} N. Small-deflection estimate ${fx(r.E_small_deflection, 0)} MPa; the value above accounts for the bend being large.`));
    if (r.note) box.append(h('div', { class: 'cal-sub warn' }, r.note));
  } else {
    box.append(h('div', { class: 'cal-sub' }, f && f.calibrated
      ? `${f.name} is calibrated: ${fx(f.E_eff, 0)} MPa (×${fx(f.calibration, 2)} of the datasheet ${fx(f.E_nominal, 0)} MPa). Enter a new mass and drop to replace it.`
      : 'Enter the mass and the drop to see the measured modulus.'));
  }
  $('calClear').disabled = !(f && f.calibrated);
  $('calApply').textContent = f ? `Use for ${f.name}` : 'Use this modulus';
}

function scheduleCal() {
  clearTimeout(cal.timer);
  cal.timer = setTimeout(async () => {
    const body = { config: S.cfg, filament: $('calFil').value, mass_g: Number($('calMass').value), deflection_mm: Number($('calDrop').value),
      free_length_mm: Number($('calL').value), t: Number($('calT').value), b: Number($('calB').value) };
    if (!(body.mass_g > 0) || !(body.deflection_mm > 0)) { cal.result = null; $('calApply').disabled = true; showCalState(); return; }
    const seq = ++cal.seq;
    try {
      const r = await api('/api/calibrate', body);
      if (seq !== cal.seq) return;
      cal.result = r;
      $('calApply').disabled = false;
      showCalState();
    } catch (e) {
      if (seq !== cal.seq) return;
      cal.result = null;
      $('calApply').disabled = true;
      $('calResult').textContent = '';
      $('calResult').append(h('div', { class: 'cal-sub warn' }, e.message));
    }
  }, 250);
}

function initCal() {
  const dlg = $('calDialog');
  const close = () => { if (dlg.close) dlg.close(); else dlg.removeAttribute('open'); };
  for (const id of ['calMass', 'calDrop', 'calT', 'calB', 'calL']) $(id).addEventListener('input', scheduleCal);
  $('calFil').addEventListener('change', () => { cal.result = null; $('calApply').disabled = true; showCalState(); scheduleCal(); });
  $('calClose').addEventListener('click', close);
  $('calForm').addEventListener('submit', (e) => e.preventDefault());
  $('calApply').addEventListener('click', () => {
    if (!cal.result) return;
    S.cfg.calibration[cal.result.filament] = cal.result.factor;
    changed({ now: true });
    toast(`${cal.result.filament_name} now uses ${fx(cal.result.E, 0)} MPa (×${fx(cal.result.factor, 2)}).`);
    close();
  });
  $('calClear').addEventListener('click', () => {
    const key = $('calFil').value;
    delete S.cfg.calibration[key];
    cal.result = null;
    changed({ now: true });
    toast('Calibration cleared; back to the datasheet value.');
    close();
  });
}

// ---------------------------------------------------------------------------------------------------------
// export pane
// ---------------------------------------------------------------------------------------------------------
function buildExport() {
  const pane = $('pane-export');
  pane.textContent = '';
  const stl = h('input', { type: 'checkbox', id: 'alsoStl', checked: true });
  const btn = h('button', { type: 'button', class: 'btn primary', id: 'exportBtn', onclick: runExport }, 'Export STEP');
  const cad = S.boot.cad || {};
  add(pane,
    h('section', { class: 'group' }, h('h3', {}, 'CAD export'),
      h('p', { class: 'help' }, 'Writes one STEP assembly with every part placed and named, one STEP file per part, the design as config.json and a summary of forces and print notes.'),
      h('label', { class: 'check' }, stl, h('span', {}, 'Also STL files for printing (each part lying the way it should be printed)')),
      h('div', { class: 'row actrow' }, btn, h('span', { class: 'note', id: 'exportState' })),
      h('div', { class: 'progress', id: 'exportProg', hidden: true }, h('i', {})),
      cad.available === false ? h('p', { class: 'help warn' }, 'Export is not available: ' + (cad.reason || 'the CAD kernel is missing.')) : null,
      h('div', { id: 'exportResult', class: 'export-result' })),
    h('section', { class: 'group' }, h('h3', {}, 'Print notes'), h('div', { id: 'partsList', class: 'parts' }, h('p', { class: 'help' }, 'Loading the part list…'))));
}

async function runExport() {
  const btn = $('exportBtn'), prog = $('exportProg'), st = $('exportState'), out = $('exportResult');
  btn.disabled = true;
  prog.hidden = false;
  prog.firstChild.style.width = '2%';
  out.textContent = '';
  st.textContent = 'Starting…';
  try {
    const { job } = await api('/api/export', { config: S.cfg, also_stl: $('alsoStl').checked });
    const r = await pollJob(job, (j) => { prog.firstChild.style.width = Math.max(2, j.progress * 100) + '%'; st.textContent = j.message || ''; });
    st.textContent = `Done: ${r.files.length} files`;
    const kb = (b) => (b > 1e6 ? (b / 1e6).toFixed(1) + ' MB' : Math.max(1, Math.round(b / 1e3)) + ' kB');
    add(out,
      h('div', { class: 'ex-row' }, h('span', {}, 'Folder'), h('code', { id: 'exportFolder' }, r.out_dir)),
      h('div', { class: 'ex-row' }, h('span', {}, 'Download'), h('a', { href: r.download, download: r.zip, id: 'exportLink' }, `${r.zip} (${kb(r.zip_size)})`)),
      ...(r.notes || []).map((x) => h('p', { class: 'help warn' }, x)),
      ...(r.failed_parts || []).map((f) => h('p', { class: 'help warn' }, `${f.name}: ${f.error}`)),
      (r.warnings || []).length ? h('p', { class: 'help warn' }, `Exported with ${r.warnings.length} open warning${r.warnings.length === 1 ? '' : 's'}; they are listed in summary.txt.`) : null,
      h('details', { class: 'files' }, h('summary', {}, `${r.files.length} files`),
        h('ul', {}, ...r.files.map((f) => h('li', {}, h('a', { href: f.url, download: f.path.split('/').pop() }, f.path), h('span', {}, kb(f.size)))))));
    toast('Export finished: ' + r.out_dir);
  } catch (e) {
    st.textContent = '';
    out.append(h('p', { class: 'help warn' }, 'Export failed: ' + e.message));
    toast('Export failed: ' + e.message, 'error');
  } finally {
    btn.disabled = false;
    prog.hidden = true;
  }
}

function scheduleParts() {
  clearTimeout(S.partsTimer);
  S.partsTimer = setTimeout(async () => {
    try {
      const d = await api('/api/design', { config: S.cfg, with_parts: true });
      renderParts(d.parts || []);
    } catch (e) {
      $('partsList').textContent = 'Could not load the part list: ' + e.message;
    }
  }, 350);
}

function renderParts(parts) {
  const box = $('partsList');
  box.textContent = '';
  // identical notes are grouped so eight cups do not repeat the same sentence
  const groups = new Map();
  for (const p of parts) {
    const k = `${p.kind}|${p.filament_name}|${p.notes}`;
    if (!groups.has(k)) groups.set(k, { ...p, names: [] });
    groups.get(k).names.push(p.name);
  }
  for (const gp of groups.values()) {
    box.append(h('div', { class: 'part' },
      h('div', { class: 'part-head' }, h('b', {}, gp.names.join(', ')), h('span', { class: 'tag' }, gp.filament_name || '')),
      h('p', {}, gp.notes || '')));
  }
  if (!parts.length) box.append(h('p', { class: 'help' }, 'No parts in this design.'));
}

// ---------------------------------------------------------------------------------------------------------
// viewport chrome: layers, views, legend, warnings, exact CAD
// ---------------------------------------------------------------------------------------------------------
function buildViewportTools() {
  const layers = [['shell', 'Shell'], ['head', 'Head'], ['pads', 'Pads'], ['backers', 'Backers'], ['leads', 'Leads'], ['cyton_pod', 'Cyton pod'], ['hub', 'Hub'], ['ghost', 'Ghost'], ['labels', 'Labels']];
  const box = $('layers');
  for (const [k, label] of layers) {
    const b = h('button', { type: 'button', class: 'chip' + (viewer.layers[k] ? ' on' : ''), 'aria-pressed': viewer.layers[k] ? 'true' : 'false', dataset: { layer: k },
      title: k === 'ghost' ? 'Faint outline of the other state (free when showing worn)' : `Show or hide: ${label.toLowerCase()}` }, label);
    b.addEventListener('click', () => { const on = !viewer.layers[k]; viewer.setLayer(k, on); b.classList.toggle('on', on); b.setAttribute('aria-pressed', on ? 'true' : 'false'); });
    box.append(b);
  }
  const views = $('views');
  for (const [k, label] of [['iso', '3D'], ['front', 'Front'], ['back', 'Back'], ['left', 'Left'], ['right', 'Right'], ['top', 'Top']]) {
    views.append(h('button', { type: 'button', class: 'chip', dataset: { view: k }, onclick: () => viewer.setView(k) }, label));
  }
  const lg = $('legend');
  lg.append(h('span', { class: 'lg-title' }, 'Contact force'));
  for (const k of ['none', 'low', 'ok', 'high', 'over']) lg.append(h('span', { class: 'lg' }, h('i', { style: `background:${FORCE_COLORS[k]}` }), FORCE_LABELS[k]));
  for (const b of $('stateSeg').querySelectorAll('button')) b.addEventListener('click', () => setState(b.dataset.state));
  $('exactBtn').addEventListener('click', toggleExact);
}

function setState(state) {
  S.state = state;
  for (const b of $('stateSeg').querySelectorAll('button')) b.classList.toggle('on', b.dataset.state === state);
  viewer.setState(state);
  exactNote();
}

function exactNote() {
  $('exactNote').textContent = S.exact === 'on' && S.state === 'worn' ? 'Bent arms are drawn as ribbons; switch to Free for the exact arm solids.' : '';
}

function dropExact() {
  S.exact = 'off';
  S.exactJob = null;
  if (viewer) viewer.setExactMeshes(null);
  const b = $('exactBtn');
  b.classList.remove('on'); b.disabled = false; b.textContent = 'Exact CAD';
  exactNote();
}

async function toggleExact() {
  const b = $('exactBtn');
  if (S.exact === 'on') { dropExact(); return; }
  if (S.exact === 'busy') return;
  S.exact = 'busy';
  b.disabled = true;
  const token = {};
  S.exactJob = token;
  try {
    const { job } = await api('/api/meshes', { config: S.cfg });
    const r = await pollJob(job, (j) => { if (S.exactJob === token) b.textContent = `Building CAD ${Math.round(j.progress * 100)}%`; });
    if (S.exactJob !== token) return;                 // the design changed while the solids were being built
    viewer.setExactMeshes(r.meshes);
    S.exact = 'on';
    b.classList.add('on'); b.textContent = 'Exact CAD on';
    if (r.errors && r.errors.length) toast(`${r.errors.length} part(s) could not be built and stay as ribbons: ${r.errors.map((e) => e.name).join(', ')}`, 'error');
    exactNote();
  } catch (e) {
    if (S.exactJob !== token) return;
    S.exact = 'off';
    b.textContent = 'Exact CAD';
    toast('Exact CAD failed: ' + e.message, 'error');
  } finally {
    if (S.exactJob === token || S.exact !== 'busy') b.disabled = false;
  }
}

function updateWarnings() {
  const box = $('warnings'), ws = S.design.warnings || [];
  box.textContent = '';
  box.classList.toggle('none', ws.length === 0);
  if (!ws.length) { box.append(h('div', { class: 'w-head ok' }, 'No warnings')); return; }
  const open = S.warnOpen !== false;
  const head = h('button', { type: 'button', class: 'w-head', 'aria-expanded': open ? 'true' : 'false', onclick: () => { S.warnOpen = !open; updateWarnings(); } },
    h('span', { class: 'w-icon', 'aria-hidden': 'true' }, '!'), `${ws.length} warning${ws.length === 1 ? '' : 's'}`, h('span', { class: 'w-toggle' }, open ? 'Hide' : 'Show'));
  box.append(head);
  if (!open) return;
  const list = h('ul', {});
  for (const w of ws) {
    const sites = warnSites(w);
    list.append(h('li', { class: w.level === 'error' ? 'err' : '' },
      h('button', { type: 'button', onclick: () => { if (sites[0]) selectSite(sites[0], true); } }, h('b', {}, String(w.site)), ' ' + w.msg)));
  }
  box.append(list);
}

function showTab(tab) {
  S.tab = tab;
  for (const b of document.querySelectorAll('.tabs button')) { const on = b.dataset.tab === tab; b.classList.toggle('on', on); b.setAttribute('aria-selected', on ? 'true' : 'false'); }
  for (const p of document.querySelectorAll('.pane')) p.classList.toggle('on', p.id === 'pane-' + tab);
  if (tab === 'export') scheduleParts();
  if (tab === 'filaments') renderFilaments();
}

// ---------------------------------------------------------------------------------------------------------
// save / reset
// ---------------------------------------------------------------------------------------------------------
async function save() {
  try {
    const cfg = clone(S.cfg);
    delete cfg.autosize_notes;
    const r = await api('/api/config', { config: cfg });
    S.unsaved = false;
    $('unsaved').hidden = true;
    toast('Saved to ' + r.path);
  } catch (e) { toast('Could not save: ' + e.message, 'error'); }
}

async function reset() {
  if (!window.confirm('Reset every setting to the built-in defaults? This also deletes the saved user_config.json.')) return;
  try {
    const r = await api('/api/config', { reset: true });
    S.cfg = clone(r.config);
    for (const n of S.boot.site_order) syncCardInputs(n);
    changed({ now: true });
    S.unsaved = false;
    $('unsaved').hidden = true;
    toast('Back to the defaults.');
  } catch (e) { toast('Could not reset: ' + e.message, 'error'); }
}

// ---------------------------------------------------------------------------------------------------------
async function main() {
  const loading = $('loading');
  try {
    viewer = new Viewer($('viewport'));
  } catch (e) {
    loading.textContent = 'The 3D view could not start (WebGL is unavailable in this browser). The panels still work.';
    loading.classList.add('bad');
    viewer = null;
  }
  let boot;
  try {
    boot = await api('/api/bootstrap');
  } catch (e) {
    loading.textContent = 'Could not reach the local server: ' + e.message;
    loading.classList.add('bad');
    return;
  }
  S.boot = boot;
  S.cfg = clone(boot.config);
  S.cfg.custom_filaments = S.cfg.custom_filaments || [];
  S.cfg.calibration = S.cfg.calibration || {};
  buildElectrodes();
  buildSetup();
  buildExport();
  initCal();
  for (const b of document.querySelectorAll('.tabs button')) b.addEventListener('click', () => showTab(b.dataset.tab));
  $('saveBtn').addEventListener('click', save);
  $('resetBtn').addEventListener('click', reset);
  window.addEventListener('beforeunload', (e) => { if (S.unsaved) { e.preventDefault(); e.returnValue = ''; } });
  if (viewer) {
    buildViewportTools();
    viewer.onSelect = (n) => selectSite(n, false);
    viewer.onHover = (n) => setHover(n);
    viewer.onInteract = () => { $('vpHint').hidden = true; };
  }
  if (boot.design && !boot.design.error) applyDesign(boot.design, false);
  else { setStatus('Design failed: ' + ((boot.design && boot.design.error) || 'no result'), true); }
  if (viewer) {
    try {
      const r = await fetch('/api/context.bin');
      if (!r.ok) throw new Error('HTTP ' + r.status);
      viewer.loadContext(boot.context, await r.arrayBuffer());
      loading.hidden = true;
    } catch (e) {
      loading.textContent = 'The helmet meshes could not be loaded (' + e.message + '); the arms are still shown.';
      loading.classList.add('bad');
    }
  }
  window.app = { S, viewer, selectSite, setState, showTab, runDesign, ready: true };
  document.body.dataset.ready = '1';
}

main();
