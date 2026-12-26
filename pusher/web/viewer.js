// 3D view: helmet context, hub, arms (ribbons from the centre line), cups, electrodes and floating force labels.
// World frame: X = wearer's right, Y = front, Z = up, millimetres.
import * as THREE from './vendor/three.module.js';
import { OrbitControls } from './vendor/OrbitControls.js';

export const FORCE_COLORS = { none: '#8a94a0', low: '#4c9be8', ok: '#2fb457', high: '#f2b01e', over: '#e5484d' };
export const FORCE_LABELS = { none: 'no contact', low: 'light', ok: 'on target', high: 'high', over: 'over limit' };

export function forceLevel(force, target, max) {
  if (!(force > 0.005)) return 'none';
  if (force > max + 1e-9) return 'over';
  if (force < 0.7 * target) return 'low';
  if (force > target + 0.5 * (max - target)) return 'high';
  return 'ok';
}

const V = (a) => new THREE.Vector3(a[0], a[1], a[2]);

function placementMatrix(p, out) {
  const m = out || new THREE.Matrix4();
  m.makeBasis(V(p.x), V(p.y), V(p.z));
  m.setPosition(p.origin[0], p.origin[1], p.origin[2]);
  return m;
}

// ---------------------------------------------------------------------------------------------------------
// arm ribbon: a rectangular tube swept along the centre line; buffers are rewritten in place on update
// ---------------------------------------------------------------------------------------------------------
class Ribbon {
  constructor(material) {
    this.n = 0;
    this.mesh = new THREE.Mesh(new THREE.BufferGeometry(), material);
    this.mesh.frustumCulled = false;
  }

  _alloc(n) {
    const g = new THREE.BufferGeometry();
    const nv = 8 * n + 8;
    this.pos = new Float32Array(nv * 3);
    this.nor = new Float32Array(nv * 3);
    const pa = new THREE.BufferAttribute(this.pos, 3); pa.setUsage(THREE.DynamicDrawUsage);
    const na = new THREE.BufferAttribute(this.nor, 3); na.setUsage(THREE.DynamicDrawUsage);
    g.setAttribute('position', pa);
    g.setAttribute('normal', na);
    const idx = [];
    for (let i = 0; i < n - 1; i++) {
      for (let f = 0; f < 4; f++) {
        const a = i * 8 + 2 * f, b = a + 1, c = (i + 1) * 8 + 2 * f, d = c + 1;
        idx.push(a, c, b, b, c, d);
      }
    }
    const s = 8 * n, e = 8 * n + 4;
    idx.push(s, s + 1, s + 2, s, s + 2, s + 3, e, e + 2, e + 1, e, e + 3, e + 2);
    g.setIndex(idx);
    this.mesh.geometry.dispose();
    this.mesh.geometry = g;
    this.n = n;
  }

  update(pts, thick, width, wdir) {
    const n = pts ? pts.length : 0;
    if (n < 2) { this.mesh.visible = false; this.empty = true; return; }
    this.empty = false;
    if (n !== this.n) this._alloc(n);
    const pos = this.pos, nor = this.nor;
    const wl = Math.hypot(wdir[0], wdir[1], wdir[2]) || 1;
    const wx = wdir[0] / wl, wy = wdir[1] / wl, wz = wdir[2] / wl;
    const hw = width / 2;
    let pbx = 0, pby = 0, pbz = 1, tx0 = 0, ty0 = 0, tz0 = 0, tx1 = 0, ty1 = 0, tz1 = 0;
    const corner = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    for (let i = 0; i < n; i++) {
      const p = pts[i], a = pts[Math.max(0, i - 1)], b = pts[Math.min(n - 1, i + 1)];
      let tx = b[0] - a[0], ty = b[1] - a[1], tz = b[2] - a[2];
      const tl = Math.hypot(tx, ty, tz) || 1; tx /= tl; ty /= tl; tz /= tl;
      // thickness direction = width x tangent
      let bx = wy * tz - wz * ty, by = wz * tx - wx * tz, bz = wx * ty - wy * tx;
      const bl = Math.hypot(bx, by, bz);
      if (bl > 1e-6) { bx /= bl; by /= bl; bz /= bl; pbx = bx; pby = by; pbz = bz; } else { bx = pbx; by = pby; bz = pbz; }
      const ht = (thick[Math.min(i, thick.length - 1)] || 2) / 2;
      // corners: c0 = +b+w, c1 = +b-w, c2 = -b-w, c3 = -b+w
      const sb = [1, 1, -1, -1], sw = [1, -1, -1, 1];
      for (let c = 0; c < 4; c++) {
        corner[c * 3] = p[0] + sb[c] * bx * ht + sw[c] * wx * hw;
        corner[c * 3 + 1] = p[1] + sb[c] * by * ht + sw[c] * wy * hw;
        corner[c * 3 + 2] = p[2] + sb[c] * bz * ht + sw[c] * wz * hw;
      }
      const fn = [bx, by, bz, -wx, -wy, -wz, -bx, -by, -bz, wx, wy, wz];
      for (let f = 0; f < 4; f++) {
        const c0 = f, c1 = (f + 1) % 4, o = (i * 8 + 2 * f) * 3;
        pos[o] = corner[c0 * 3]; pos[o + 1] = corner[c0 * 3 + 1]; pos[o + 2] = corner[c0 * 3 + 2];
        pos[o + 3] = corner[c1 * 3]; pos[o + 4] = corner[c1 * 3 + 1]; pos[o + 5] = corner[c1 * 3 + 2];
        nor[o] = nor[o + 3] = fn[f * 3]; nor[o + 1] = nor[o + 4] = fn[f * 3 + 1]; nor[o + 2] = nor[o + 5] = fn[f * 3 + 2];
      }
      if (i === 0 || i === n - 1) {
        const o = (8 * n + (i === 0 ? 0 : 4)) * 3, sgn = i === 0 ? -1 : 1;
        for (let c = 0; c < 4; c++) {
          pos[o + c * 3] = corner[c * 3]; pos[o + c * 3 + 1] = corner[c * 3 + 1]; pos[o + c * 3 + 2] = corner[c * 3 + 2];
          nor[o + c * 3] = sgn * tx; nor[o + c * 3 + 1] = sgn * ty; nor[o + c * 3 + 2] = sgn * tz;
        }
        if (i === 0) { tx0 = tx; ty0 = ty; tz0 = tz; } else { tx1 = tx; ty1 = ty; tz1 = tz; }
      }
    }
    const g = this.mesh.geometry;
    g.attributes.position.needsUpdate = true;
    g.attributes.normal.needsUpdate = true;
    g.computeBoundingSphere();
  }
}

// ---------------------------------------------------------------------------------------------------------
// simple solids for the cup stand-in (the exact part comes from "Exact CAD")
// ---------------------------------------------------------------------------------------------------------
function pushQuad(out, a, b, c, d) { out.push(...a, ...b, ...c, ...a, ...c, ...d); }

function pushRing(out, ri, ro, z0, z1, a0, a1, seg) {
  const full = Math.abs(a1 - a0 - Math.PI * 2) < 1e-6;
  for (let i = 0; i < seg; i++) {
    const u0 = a0 + (a1 - a0) * i / seg, u1 = a0 + (a1 - a0) * (i + 1) / seg;
    const c0 = Math.cos(u0), s0 = Math.sin(u0), c1 = Math.cos(u1), s1 = Math.sin(u1);
    pushQuad(out, [ro * c0, ro * s0, z0], [ro * c1, ro * s1, z0], [ro * c1, ro * s1, z1], [ro * c0, ro * s0, z1]);
    if (ri > 1e-6) pushQuad(out, [ri * c1, ri * s1, z0], [ri * c0, ri * s0, z0], [ri * c0, ri * s0, z1], [ri * c1, ri * s1, z1]);
    pushQuad(out, [ri * c0, ri * s0, z1], [ro * c0, ro * s0, z1], [ro * c1, ro * s1, z1], [ri * c1, ri * s1, z1]);
    pushQuad(out, [ri * c1, ri * s1, z0], [ro * c1, ro * s1, z0], [ro * c0, ro * s0, z0], [ri * c0, ri * s0, z0]);
  }
  if (!full) {
    for (const [u, flip] of [[a0, false], [a1, true]]) {
      const c = Math.cos(u), s = Math.sin(u);
      const q = [[ri * c, ri * s, z0], [ro * c, ro * s, z0], [ro * c, ro * s, z1], [ri * c, ri * s, z1]];
      if (flip) q.reverse();
      pushQuad(out, q[0], q[1], q[2], q[3]);
    }
  }
}

function pushBox(out, x0, x1, y0, y1, z0, z1) {
  const p = (x, y, z) => [x, y, z];
  pushQuad(out, p(x0, y0, z0), p(x0, y1, z0), p(x1, y1, z0), p(x1, y0, z0));
  pushQuad(out, p(x0, y0, z1), p(x1, y0, z1), p(x1, y1, z1), p(x0, y1, z1));
  pushQuad(out, p(x0, y0, z0), p(x1, y0, z0), p(x1, y0, z1), p(x0, y0, z1));
  pushQuad(out, p(x0, y1, z0), p(x0, y1, z1), p(x1, y1, z1), p(x1, y1, z0));
  pushQuad(out, p(x0, y0, z0), p(x0, y0, z1), p(x0, y1, z1), p(x0, y1, z0));
  pushQuad(out, p(x1, y0, z0), p(x1, y1, z0), p(x1, y1, z1), p(x1, y0, z1));
}

function flatGeometry(tris) {
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(tris, 3));
  g.computeVertexNormals();
  return g;
}

// Cup-local frame: origin = centre of the cartridge-back contact face, +Z toward the head, +X toward the arm
// root (C opening), blades at +-Y rising toward the shell (-Z).  Dimensions follow pusher/parts.py.
function cupGeometry(g) {
  const ri = (22.5 + (g.cup_fit ?? 0.3)) / 2, ro = ri + (g.cup_wall ?? 2.2);
  const ft = g.floor_t ?? 2.2, half = THREE.MathUtils.degToRad((g.cup_open_deg ?? 70) / 2);
  const tris = [];
  pushRing(tris, 0, ro, -ft, 0, 0, Math.PI * 2, 40);
  pushRing(tris, ri, ro, 0, g.cup_wall_h ?? 4, half, Math.PI * 2 - half, 36);
  const pinMin = (g.eye_h ?? 8) / 2 + 0.5, bladeH = pinMin + (g.click_range ?? 4) + 3.6;
  const bw = (g.blade_w ?? 10) / 2, bt = g.blade_t ?? 3, y0 = (g.arm_w ?? 12) / 2 + 0.35;
  pushBox(tris, -bw, bw, y0, y0 + bt, -ft - bladeH, -ft);
  pushBox(tris, -bw, bw, -y0 - bt, -y0, -ft - bladeH, -ft);
  return flatGeometry(tris);
}

function cupKey(g) {
  return ['cup_fit', 'cup_wall', 'floor_t', 'cup_open_deg', 'cup_wall_h', 'eye_h', 'click_range', 'blade_w', 'blade_t', 'arm_w']
    .map((k) => g[k]).join('|');
}

function b64ToBuffer(b64) {
  const bin = atob(b64), u8 = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) u8[i] = bin.charCodeAt(i);
  return u8.buffer;
}

// ---------------------------------------------------------------------------------------------------------
export class Viewer {
  constructor(container) {
    this.container = container;
    this.sites = {};            // name -> scene objects
    this.order = [];
    this.state = 'worn';
    this.layers = { shell: true, head: true, pads: true, backers: false, leads: false, cyton_pod: true, hub: true, ghost: true, labels: true };
    this.context = {};
    this.electrodeGeo = [];
    this.design = null;
    this.selected = null;
    this.hover = null;
    this.exact = null;
    this.onSelect = null;
    this.onHover = null;
    this.headCenter = new THREE.Vector3(0, -8, 70);
    this.sceneCenter = new THREE.Vector3(0, -18, 95);
    this._dirty = true;
    this._raf = 0;
    this._anim = null;
    this._cupKey = '';
    this._hubKey = '';

    const canvas = document.createElement('canvas');
    container.appendChild(canvas);
    this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: false, powerPreference: 'high-performance' });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.setClearColor(0x15171a, 1);
    this.scene = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(30, 1, 5, 5000);
    this.camera.up.set(0, 0, 1);
    this.scene.add(this.camera);
    this.scene.add(new THREE.HemisphereLight(0xffffff, 0x50555c, 1.5));
    const key = new THREE.DirectionalLight(0xffffff, 2.0);
    key.position.set(-0.6, 0.9, 1.2);
    this.camera.add(key);                 // light travels with the camera: no dark side while orbiting
    this.camera.add(key.target);
    key.target.position.set(0, 0, -1);

    this.controls = new OrbitControls(this.camera, canvas);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.14;
    this.controls.rotateSpeed = 0.9;
    this.controls.zoomSpeed = 1.1;
    this.controls.minDistance = 60;
    this.controls.maxDistance = 2500;
    this.controls.target.copy(this.sceneCenter);
    this.controls.addEventListener('change', () => { this._dirty = true; });
    this.controls.addEventListener('start', () => { this._anim = null; if (this.onInteract) this.onInteract(); });
    this.setView('iso', true);

    this.gContext = new THREE.Group(); this.scene.add(this.gContext);
    this.gDesign = new THREE.Group(); this.scene.add(this.gDesign);
    this.gExact = new THREE.Group(); this.scene.add(this.gExact);

    this.matCupGhost = new THREE.MeshLambertMaterial({ color: 0xaab2bb, transparent: true, opacity: 0.16, depthWrite: false, side: THREE.DoubleSide });
    this.matArmGhost = new THREE.MeshLambertMaterial({ color: 0xc6ccd3, transparent: true, opacity: 0.26, depthWrite: false, side: THREE.DoubleSide });
    this.matHub = new THREE.MeshLambertMaterial({ color: 0x6f7c8a, transparent: true, opacity: 0.5, depthWrite: false, side: THREE.DoubleSide });
    this.matDummy = new THREE.MeshLambertMaterial({ color: 0x7b838c });

    // labels
    this.labelLayer = document.createElement('div');
    this.labelLayer.className = 'labels';
    this.leaders = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
    this.leaders.setAttribute('class', 'leaders');
    container.appendChild(this.leaders);
    container.appendChild(this.labelLayer);

    this.raycaster = new THREE.Raycaster();
    this._pointer = { x: 0, y: 0, downX: 0, downY: 0, down: false, moved: false, pending: false };
    canvas.addEventListener('pointerdown', (e) => { this._pointer.down = true; this._pointer.downX = e.clientX; this._pointer.downY = e.clientY; this._pointer.moved = false; });
    canvas.addEventListener('pointermove', (e) => {
      if (this._pointer.down && Math.hypot(e.clientX - this._pointer.downX, e.clientY - this._pointer.downY) > 4) this._pointer.moved = true;
      this._pointer.x = e.clientX; this._pointer.y = e.clientY;
      if (!this._pointer.down && !this._pointer.pending) {
        this._pointer.pending = true;
        requestAnimationFrame(() => { this._pointer.pending = false; this._hoverAt(this._pointer.x, this._pointer.y); });
      }
    });
    canvas.addEventListener('pointerup', (e) => {
      const click = this._pointer.down && !this._pointer.moved;
      this._pointer.down = false;
      if (click) { const s = this._pick(e.clientX, e.clientY); if (s && this.onSelect) this.onSelect(s); }
    });
    canvas.addEventListener('pointerleave', () => { this._pointer.down = false; if (this.hover && this.onHover) this.onHover(null); });

    this._ro = new ResizeObserver(() => this.resize());
    this._ro.observe(container);
    this.resize();
    this.startLoop();
  }

  // ---- loop ---------------------------------------------------------------------------------------------
  startLoop() {
    if (this._raf) return;
    const tick = (t) => {
      this._raf = requestAnimationFrame(tick);
      this._step(t);
    };
    this._raf = requestAnimationFrame(tick);
  }

  stopLoop() { if (this._raf) cancelAnimationFrame(this._raf); this._raf = 0; }

  _step(t) {
    if (this._anim) this._animate(t);
    if (this.controls.update()) this._dirty = true;
    if (this._dirty) this._render();
  }

  _render() {
    this._dirty = false;
    this.renderer.render(this.scene, this.camera);
    this._layoutLabels();
  }

  renderOnce() {
    if (this._anim) { this._animate(Infinity); }
    this.controls.update();
    this._render();
  }

  requestRender() { this._dirty = true; }

  resize() {
    const w = Math.max(50, this.container.clientWidth), h = Math.max(50, this.container.clientHeight);
    this.renderer.setSize(w, h, false);
    this.renderer.domElement.style.width = w + 'px';
    this.renderer.domElement.style.height = h + 'px';
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.leaders.setAttribute('viewBox', `0 0 ${w} ${h}`);
    this._w = w; this._h = h;
    this._dirty = true;
  }

  // ---- camera -------------------------------------------------------------------------------------------
  setView(name, instant) {
    const dirs = { iso: [0.78, -0.72, 0.62], front: [0, 1, 0.12], back: [0, -1, 0.18], left: [-1, 0, 0.12], right: [1, 0, 0.12], top: [0, -0.02, 1] };
    const d = new THREE.Vector3(...(dirs[name] || dirs.iso)).normalize();
    const target = this.sceneCenter.clone();
    this._flyTo(target.clone().addScaledVector(d, 640), target, instant);
  }

  focus(name, instant) {
    const s = this.sites[name], v = this.design && this.design.view[name];
    if (!s || !v) return;
    const pl = this.state === 'worn' ? v.electrode_worn : v.electrode_free;
    const tip = V(pl.origin).addScaledVector(V(pl.z), 6);
    const line = this.state === 'worn' ? v.worn : v.free;
    const mid = new THREE.Vector3();
    let ext = 0;
    for (const p of line) mid.add(V(p));
    mid.multiplyScalar(1 / Math.max(1, line.length));
    for (const p of line) ext = Math.max(ext, V(p).distanceTo(mid));
    const target = tip.clone().lerp(mid, 0.45);
    const out = tip.clone().sub(this.headCenter).normalize();
    const w = V(v.normal).normalize();
    const cur = this.camera.position.clone().sub(this.controls.target).normalize();
    if (w.dot(cur) < 0) w.negate();
    const dir = w.multiplyScalar(1.0).addScaledVector(out, 0.55);
    dir.z += 0.18;
    dir.normalize();
    this._flyTo(target.clone().addScaledVector(dir, THREE.MathUtils.clamp(240 + ext * 2.6, 340, 500)), target, instant);
  }

  _flyTo(pos, target, instant) {
    const reduce = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    if (instant || reduce || !this._raf) {
      this.camera.position.copy(pos); this.controls.target.copy(target); this.controls.update(); this._anim = null; this._dirty = true;
      return;
    }
    this._anim = { p0: this.camera.position.clone(), t0: this.controls.target.clone(), p1: pos, t1: target, start: performance.now(), dur: 420 };
  }

  _animate(t) {
    const a = this._anim;
    let k = Math.min(1, (t - a.start) / a.dur);
    if (!isFinite(k)) k = 1;
    const e = k < 0.5 ? 2 * k * k : 1 - Math.pow(-2 * k + 2, 2) / 2;
    // interpolate on a sphere around the moving target so the camera does not cut through the head
    const tgt = a.t0.clone().lerp(a.t1, e);
    const r0 = a.p0.clone().sub(a.t0), r1 = a.p1.clone().sub(a.t1);
    const len = r0.length() + (r1.length() - r0.length()) * e;
    const dir = r0.normalize().lerp(r1.normalize(), e);
    if (dir.lengthSq() < 1e-6) dir.copy(r1);
    dir.normalize();
    this.camera.position.copy(tgt).addScaledVector(dir, len);
    this.controls.target.copy(tgt);
    this._dirty = true;
    if (k >= 1) this._anim = null;
  }

  // ---- helmet context -------------------------------------------------------------------------------------
  loadContext(manifest, buffer) {
    for (const m of manifest) {
      const pos = new Float32Array(buffer, m.v_off, m.v_count * 3);
      const idx = new Uint32Array(buffer, m.t_off, m.t_count * 3);
      const g = new THREE.BufferGeometry();
      g.setAttribute('position', new THREE.BufferAttribute(pos, 3));
      g.setIndex(new THREE.BufferAttribute(idx, 1));
      g.computeVertexNormals();
      const transparent = m.opacity < 0.999;
      if (m.name.startsWith('electrode_local/')) {
        const part = m.name.split('/')[1];
        const tone = /gel/i.test(part) ? 0xbfd6d8 : /ring/i.test(part) ? 0x5c626b : 0x3d4551;
        const mat = new THREE.MeshLambertMaterial({ color: tone });
        this.electrodeGeo.push({ name: m.name.split('/')[1], geo: g, mat });
        continue;
      }
      let mat;
      if (m.name === 'shell') {
        mat = new THREE.MeshLambertMaterial({ color: 0x9aa7b5, transparent: true, opacity: 0.13, depthWrite: false, side: THREE.DoubleSide });
      } else if (m.name === 'head') {
        mat = new THREE.MeshLambertMaterial({ color: 0xb9a596 });
      } else {
        // context parts stay neutral so that colour in the scene always means contact force
        const tone = { pads: 0x7f8791, backers: 0x565d66, leads: 0x4f5760, cyton_pod: 0x4b525b }[m.name] ?? 0x6a727c;
        const op = m.name === 'pads' ? 0.22 : m.name === 'backers' ? 0.3 : m.opacity;
        mat = new THREE.MeshLambertMaterial({ color: tone, transparent: op < 0.999, opacity: op, depthWrite: !(op < 0.999), side: op < 0.999 ? THREE.DoubleSide : THREE.FrontSide });
      }
      const mesh = new THREE.Mesh(g, mat);
      mesh.name = m.name;
      mesh.renderOrder = m.name === 'shell' ? 20 : transparent ? 10 : 0;
      mesh.visible = this.layers[m.name] !== false;
      this.context[m.name] = mesh;
      this.gContext.add(mesh);
    }
    if (this.design) { this._applyHead(this.design.head); this._ensureSites(this.design); this._applyState(); }
    this._dirty = true;
  }

  _applyHead(head) {
    const mesh = this.context.head;
    if (head && Array.isArray(head.center)) this.headCenter.set(head.center[0], head.center[1], head.center[2]);
    if (!mesh) return;
    const s = head && isFinite(head.scale) && head.scale > 0 ? head.scale : 1;
    const c = this.headCenter;
    mesh.scale.setScalar(s);
    mesh.position.set(c.x * (1 - s), c.y * (1 - s), c.z * (1 - s));
  }

  setLayer(name, on) {
    this.layers[name] = on;
    if (this.context[name]) this.context[name].visible = on;
    if (name === 'labels') { this.labelLayer.style.display = on ? '' : 'none'; this.leaders.style.display = on ? '' : 'none'; }
    this._applyState();
  }

  // ---- design ---------------------------------------------------------------------------------------------
  _ensureSites(design) {
    const names = Object.keys(design.view);
    for (const n of names) {
      if (this.sites[n]) continue;
      const matArm = new THREE.MeshPhongMaterial({ color: 0x2fb457, shininess: 30, specular: 0x222222 });
      const matCup = new THREE.MeshLambertMaterial({ color: 0xd9dde2, side: THREE.DoubleSide });
      const s = {
        name: n, matArm, matCup,
        worn: new Ribbon(matArm), free: new Ribbon(matArm), ghost: new Ribbon(this.matArmGhost),
        cup: new THREE.Mesh(new THREE.BufferGeometry(), matCup), cupGhost: new THREE.Mesh(new THREE.BufferGeometry(), this.matCupGhost),
        electrode: new THREE.Group(), elParts: 0, label: null, anchor: new THREE.Vector3(),
      };
      for (const m of [s.worn.mesh, s.free.mesh, s.cup, s.electrode]) { m.userData.site = n; }
      s.ghost.mesh.renderOrder = 5; s.cupGhost.renderOrder = 5;
      s.cup.matrixAutoUpdate = false; s.cupGhost.matrixAutoUpdate = false; s.electrode.matrixAutoUpdate = false;
      this.gDesign.add(s.worn.mesh, s.free.mesh, s.ghost.mesh, s.cup, s.cupGhost, s.electrode);
      const el = document.createElement('button');
      el.type = 'button';
      el.className = 'elabel';
      el.innerHTML = '<span class="chip"></span><span class="nm"></span><span class="ch"></span><span class="fv"></span>';
      el.addEventListener('click', () => { if (this.onSelect) this.onSelect(n); });
      el.addEventListener('pointerenter', () => { if (this.onHover) this.onHover(n); });
      el.addEventListener('pointerleave', () => { if (this.onHover) this.onHover(null); });
      this.labelLayer.appendChild(el);
      const line = document.createElementNS('http://www.w3.org/2000/svg', 'line');
      this.leaders.appendChild(line);
      s.label = el; s.leader = line;
      this.sites[n] = s;
    }
    for (const n of Object.keys(this.sites)) {
      const s = this.sites[n];
      if (s.elParts === 0 && this.electrodeGeo.length) {
        for (const e of this.electrodeGeo) {
          const m = new THREE.Mesh(e.geo, e.mat);
          m.userData.site = n; m.userData.part = e.name;
          s.electrode.add(m);
        }
        s.elParts = this.electrodeGeo.length;
      }
    }
  }

  setDesign(design) {
    this.design = design;
    const g = design.config.global;
    this._ensureSites(design);
    this._applyHead(design.head);
    const ck = cupKey(g);
    const newCup = ck !== this._cupKey ? cupGeometry(g) : null;
    if (newCup) { if (this._cupGeo) this._cupGeo.dispose(); this._cupGeo = newCup; this._cupKey = ck; }
    for (const n of Object.keys(this.sites)) {
      const s = this.sites[n], v = design.view[n], info = design.sites[n];
      s.present = !!(v && info);
      if (!s.present) continue;
      s.worn.update(v.worn, v.thickness, v.width, v.normal);
      s.free.update(v.free, v.thickness, v.width, v.normal);
      s.ghost.update(this.state === 'worn' ? v.free : v.worn, v.thickness, v.width, v.normal);
      if (s.cup.geometry !== this._cupGeo) { s.cup.geometry = this._cupGeo; s.cupGhost.geometry = this._cupGeo; }
      const level = forceLevel(info.force, g.f_target, g.f_max);
      s.level = level;
      s.matArm.color.set(FORCE_COLORS[level]);
      s.label.querySelector('.chip').style.background = FORCE_COLORS[level];
      s.label.querySelector('.nm').textContent = n;
      s.label.querySelector('.ch').textContent = info.dummy ? 'dummy' : info.cyton;
      s.label.querySelector('.fv').textContent = info.force.toFixed(2) + ' N';
      s.label.title = `${n} (${info.dummy ? 'dummy, no channel' : 'Cyton ' + info.cyton}): ${info.force.toFixed(2)} N, ${FORCE_LABELS[level]}`;
      s.label.dataset.level = level;
      s.electrode.children.forEach((m) => { m.material = info.dummy ? this.matDummy : this.electrodeGeo.find((e) => e.name === m.userData.part).mat; });
    }
    this._updateHub(design.hub);
    this._applyState();
    this._applyHighlight();
    this._dirty = true;
  }

  _updateHub(hub) {
    if (!hub || !hub.outline_world || hub.outline_world.length < 3) { if (this.hubMesh) this.hubMesh.visible = false; return; }
    const key = JSON.stringify(hub);
    if (key === this._hubKey) return;
    this._hubKey = key;
    let ring = hub.outline_world.map(V);
    if (ring.length > 3 && ring[0].distanceTo(ring[ring.length - 1]) < 1e-3) ring = ring.slice(0, -1);
    const n = V(hub.normal).normalize(), t = hub.thickness || 5;
    const ex = new THREE.Vector3(1, 0, 0).addScaledVector(n, -n.x).normalize(), ey = new THREE.Vector3().crossVectors(n, ex);
    const flat = ring.map((p) => new THREE.Vector2(p.dot(ex), p.dot(ey)));
    const faces = THREE.ShapeUtils.triangulateShape(flat, []);
    const top = ring.map((p) => p.clone().addScaledVector(n, t));
    const tris = [];
    const arr = (p) => [p.x, p.y, p.z];
    for (const f of faces) {
      tris.push(...arr(ring[f[0]]), ...arr(ring[f[1]]), ...arr(ring[f[2]]));
      tris.push(...arr(top[f[0]]), ...arr(top[f[2]]), ...arr(top[f[1]]));
    }
    for (let i = 0; i < ring.length; i++) {
      const j = (i + 1) % ring.length;
      pushQuad(tris, arr(ring[i]), arr(ring[j]), arr(top[j]), arr(top[i]));
    }
    const geo = flatGeometry(tris);
    if (!this.hubMesh) {
      this.hubMesh = new THREE.Mesh(geo, this.matHub);
      this.hubMesh.renderOrder = 8;
      this.gDesign.add(this.hubMesh);
    } else { this.hubMesh.geometry.dispose(); this.hubMesh.geometry = geo; }
  }

  setState(state) {
    this.state = state === 'free' ? 'free' : 'worn';
    if (this.design) {
      for (const n of Object.keys(this.sites)) {
        const s = this.sites[n], v = this.design.view[n];
        if (s.present && v) s.ghost.update(this.state === 'worn' ? v.free : v.worn, v.thickness, v.width, v.normal);
      }
    }
    this._applyState();
  }

  _applyState() {
    const d = this.design;
    if (!d) return;
    const worn = this.state === 'worn', ghost = this.layers.ghost !== false;
    const ex = this.exact;
    for (const n of Object.keys(this.sites)) {
      const s = this.sites[n], v = d.view[n];
      const on = !!(s.present && v);
      const exactArm = on && ex && ex.arms[n] && !worn;       // the exact arm exists only in its as-printed shape
      const exactCup = on && ex && ex.cups[n];
      s.worn.mesh.visible = on && worn && !s.worn.empty;
      s.free.mesh.visible = on && !worn && !exactArm && !s.free.empty;
      s.ghost.mesh.visible = on && ghost && !s.ghost.empty;
      s.cup.visible = on && !exactCup;
      s.cupGhost.visible = on && ghost;
      s.electrode.visible = on;
      s.label.style.display = on ? '' : 'none';
      s.leader.style.display = on ? '' : 'none';
      if (!on) continue;
      const cupNow = worn ? v.cup_worn : v.cup_free, cupOther = worn ? v.cup_free : v.cup_worn;
      placementMatrix(cupNow, s.cup.matrix);
      placementMatrix(cupOther, s.cupGhost.matrix);
      const elNow = worn ? v.electrode_worn : v.electrode_free;
      placementMatrix(elNow, s.electrode.matrix);
      s.anchor.set(elNow.origin[0], elNow.origin[1], elNow.origin[2]);
      s.cup.matrixWorldNeedsUpdate = s.cupGhost.matrixWorldNeedsUpdate = s.electrode.matrixWorldNeedsUpdate = true;
      if (ex) {
        if (ex.arms[n]) ex.arms[n].visible = !worn;
        for (const m of ex.cupParts[n] || []) { placementMatrix(cupNow, m.matrix); m.matrixWorldNeedsUpdate = true; m.visible = true; }
      }
    }
    if (this.hubMesh) this.hubMesh.visible = this.layers.hub !== false && !(ex && ex.hub);
    if (ex && ex.hub) ex.hub.visible = this.layers.hub !== false;
    this._dirty = true;
  }

  // ---- exact CAD meshes -------------------------------------------------------------------------------------
  setExactMeshes(list) {
    for (const m of [...this.gExact.children]) { this.gExact.remove(m); m.geometry.dispose(); }
    this.exact = null;
    if (list && list.length) {
      const ex = { arms: {}, cups: {}, cupParts: {}, hub: null };
      for (const p of list) {
        if (p.kind === 'coupon' || !p.n_triangles) continue;
        const g = new THREE.BufferGeometry();
        g.setAttribute('position', new THREE.BufferAttribute(new Float32Array(b64ToBuffer(p.vertices_b64)), 3));
        g.setIndex(new THREE.BufferAttribute(new Uint32Array(b64ToBuffer(p.triangles_b64)), 1));
        g.computeVertexNormals();
        const site = p.kind === 'hub' ? null : p.name.replace(/^[A-Za-z]+_/, '');
        const s = site && this.sites[site];
        let mat;
        if (p.kind === 'arm' && s) mat = s.matArm;
        else if (p.kind === 'hub') mat = new THREE.MeshLambertMaterial({ color: 0x8794a3, transparent: true, opacity: 0.62, depthWrite: false, side: THREE.DoubleSide });
        else if (p.kind === 'puck') mat = this.matDummy;
        else mat = s ? s.matCup : new THREE.MeshLambertMaterial({ color: 0xd9dde2 });
        const mesh = new THREE.Mesh(g, mat);
        mesh.matrixAutoUpdate = false;
        if (p.placement) placementMatrix(p.placement, mesh.matrix);
        mesh.userData.site = site;
        if (p.kind === 'hub') { ex.hub = mesh; mesh.renderOrder = 8; }
        else if (p.kind === 'arm') ex.arms[site] = mesh;
        else if (p.kind === 'cup') { ex.cups[site] = mesh; (ex.cupParts[site] ||= []).push(mesh); }
        else if (p.kind === 'puck') { mesh.visible = false; continue; }      // the electrode stand-in already shows the dummy
        this.gExact.add(mesh);
      }
      this.exact = ex;
    }
    this._applyState();
    this._applyHighlight();
  }

  // ---- highlight / picking ------------------------------------------------------------------------------------
  setSelected(name) { this.selected = name; this._applyHighlight(); }
  setHover(name) { if (this.hover === name) return; this.hover = name; this._applyHighlight(); }

  _applyHighlight() {
    for (const n of Object.keys(this.sites)) {
      const s = this.sites[n];
      const hot = n === this.hover, sel = n === this.selected;
      s.matArm.emissive.set(hot ? 0x3a3a3a : sel ? 0x1c1c1c : 0x000000);
      s.matCup.emissive.set(hot ? 0x2e3d4f : sel ? 0x1a2633 : 0x000000);
      s.label.classList.toggle('hot', hot);
      s.label.classList.toggle('sel', sel);
    }
    this._dirty = true;
  }

  _pick(cx, cy) {
    const r = this.renderer.domElement.getBoundingClientRect();
    const ndc = new THREE.Vector2(((cx - r.left) / r.width) * 2 - 1, -((cy - r.top) / r.height) * 2 + 1);
    this.raycaster.setFromCamera(ndc, this.camera);
    const objs = [];
    for (const s of Object.values(this.sites)) {
      if (!s.present) continue;
      for (const m of [s.worn.mesh, s.free.mesh, s.cup, s.electrode]) if (m.visible) objs.push(m);
    }
    if (this.exact) for (const m of this.gExact.children) if (m.visible && m.userData.site) objs.push(m);
    const hit = this.raycaster.intersectObjects(objs, true)[0];
    if (!hit) return null;
    let o = hit.object;
    while (o && !o.userData.site) o = o.parent;
    return o ? o.userData.site : null;
  }

  _hoverAt(cx, cy) {
    const s = this._pick(cx, cy);
    this.renderer.domElement.style.cursor = s ? 'pointer' : '';
    if (s !== this.hover && this.onHover) this.onHover(s);
  }

  // ---- labels ---------------------------------------------------------------------------------------------
  _layoutLabels() {
    if (this.layers.labels === false || !this.design) return;
    const w = this._w, h = this._h, cam = this.camera;
    const c = this.headCenter.clone().project(cam);
    const cx = (c.x * 0.5 + 0.5) * w, cy = (-c.y * 0.5 + 0.5) * h;
    const items = [];
    const tmp = new THREE.Vector3();
    for (const n of Object.keys(this.sites)) {
      const s = this.sites[n];
      if (!s.present) continue;
      tmp.copy(s.anchor).project(cam);
      const x = (tmp.x * 0.5 + 0.5) * w, y = (-tmp.y * 0.5 + 0.5) * h;
      const off = tmp.z > 1 || tmp.z < -1 || x < -40 || y < -40 || x > w + 40 || y > h + 40;
      const facing = tmp.copy(s.anchor).sub(this.headCenter).dot(new THREE.Vector3().copy(cam.position).sub(s.anchor)) > 0;
      items.push({ s, x, y, off, facing, depth: cam.position.distanceTo(s.anchor) });
    }
    items.sort((a, b) => (b.facing - a.facing) || (a.depth - b.depth));
    const placed = [];
    for (const it of items) {
      const el = it.s.label, line = it.s.leader;
      if (it.off) { el.style.visibility = 'hidden'; line.style.visibility = 'hidden'; continue; }
      const bw = el.offsetWidth || 96, bh = el.offsetHeight || 22;
      let dx = it.x - cx, dy = it.y - cy;
      const dl = Math.hypot(dx, dy);
      if (dl < 12) { dx = 0; dy = -1; } else { dx /= dl; dy /= dl; }
      let best = null;
      const px = -dy, py = dx;
      const tries = [[46, 0], [70, 0], [46, 30], [46, -30], [96, 0], [70, 44], [70, -44], [124, 0], [96, 60], [96, -60], [156, 0]];
      for (const [r, tside] of tries) {
        const lx = it.x + dx * r + px * tside, ly = it.y + dy * r + py * tside;
        const box = { x0: lx - bw / 2, y0: ly - bh / 2, x1: lx + bw / 2, y1: ly + bh / 2 };
        if (box.x0 < 4) { box.x1 += 4 - box.x0; box.x0 = 4; }
        if (box.x1 > w - 4) { box.x0 -= box.x1 - (w - 4); box.x1 = w - 4; }
        if (box.y0 < 36) { box.y1 += 36 - box.y0; box.y0 = 36; }
        if (box.y1 > h - 40) { box.y0 -= box.y1 - (h - 40); box.y1 = h - 40; }
        const hit = placed.some((p) => box.x0 < p.x1 + 4 && box.x1 > p.x0 - 4 && box.y0 < p.y1 + 3 && box.y1 > p.y0 - 3);
        if (!hit) { best = box; break; }
        if (!best) best = box;
      }
      placed.push(best);
      el.style.visibility = 'visible';
      el.style.transform = `translate(${Math.round(best.x0)}px, ${Math.round(best.y0)}px)`;
      el.classList.toggle('behind', !it.facing);
      const mx = Math.max(best.x0, Math.min(it.x, best.x1)), my = Math.max(best.y0, Math.min(it.y, best.y1));
      line.style.visibility = 'visible';
      line.setAttribute('x1', it.x.toFixed(1)); line.setAttribute('y1', it.y.toFixed(1));
      line.setAttribute('x2', mx.toFixed(1)); line.setAttribute('y2', my.toFixed(1));
      line.setAttribute('class', it.facing ? '' : 'behind');
    }
  }
}
