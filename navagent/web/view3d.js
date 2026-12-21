// A small WebGL scene viewer: boxes, routes, shadows, labels, orbit camera, picking and dragging.
// World axes: x east, y north, z up, in metres. It draws only when something changes.

const VERT = `
attribute vec3 p; attribute vec3 n;
uniform mat4 vp, m; uniform vec3 light; uniform float lit;
varying float shade;
void main() {
  vec4 w = m * vec4(p, 1.0);
  shade = mix(1.0, 0.80 + 0.20 * dot(normalize(n), light), lit);
  gl_Position = vp * w;
}`;
const FRAG = `
precision mediump float;
uniform vec4 color; varying float shade;
void main() { gl_FragColor = vec4(color.rgb * shade * color.a, color.a); }`;

const LIGHT = norm([-0.55, 0.4, 1.1]);
const FOV = 0.7;

// ------------------------------------------------------------------ maths

const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const add = (a, b, k = 1) => [a[0] + b[0] * k, a[1] + b[1] * k, a[2] + b[2] * k];
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const clamp = (v, lo, hi) => Math.min(Math.max(v, lo), hi);
function norm(a) { const l = Math.hypot(...a) || 1; return [a[0] / l, a[1] / l, a[2] / l]; }

function mul(a, b) { // column-major 4x4
  const o = new Float32Array(16);
  for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++) {
    o[c * 4 + r] = a[r] * b[c * 4] + a[4 + r] * b[c * 4 + 1] + a[8 + r] * b[c * 4 + 2] + a[12 + r] * b[c * 4 + 3];
  }
  return o;
}
const IDENTITY = new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
const place = (pos, size) => new Float32Array([size[0], 0, 0, 0, 0, size[1], 0, 0, 0, 0, size[2], 0, ...pos, 1]);

export function pointBoxDistance(p, box) {
  return Math.hypot(...[0, 1, 2].map((k) => Math.max(box.min[k] - p[k], 0, p[k] - box.max[k])));
}

/** Point at distance `s` along a polyline. */
export function along(points, s) {
  for (let i = 1; i < points.length; i++) {
    const d = sub(points[i], points[i - 1]), l = Math.hypot(...d);
    if (s <= l || i === points.length - 1) return add(points[i - 1], d, l ? clamp(s / l, 0, 1) : 0);
    s -= l;
  }
  return points[0];
}

// --------------------------------------------------------------- geometry

function unitBox() {
  const v = [];
  for (let k = 0; k < 3; k++) for (const s of [0, 1]) {
    const u = (k + 1) % 3, w = (k + 2) % 3, n = [0, 0, 0];
    n[k] = s ? 1 : -1;
    for (const [a, b] of [[0, 0], [1, 0], [1, 1], [0, 0], [1, 1], [0, 1]]) {
      const p = [0, 0, 0];
      p[k] = s; p[u] = a; p[w] = b;
      v.push(...p, ...n);
    }
  }
  return v;
}

function boxEdges() {
  const v = [];
  for (let k = 0; k < 3; k++) for (const a of [0, 1]) for (const b of [0, 1]) for (const t of [0, 1]) {
    const p = [0, 0, 0];
    p[k] = t; p[(k + 1) % 3] = a; p[(k + 2) % 3] = b;
    v.push(...p, 0, 0, 1);
  }
  return v;
}

/** Directions on a cube-sphere. No component is ever 0, so each has a clear octant. */
function sphereTriangles(steps = 7) {
  const at = (k, s, i, j) => {
    const p = [0, 0, 0];
    p[k] = s; p[(k + 1) % 3] = (2 * i) / steps - 1; p[(k + 2) % 3] = (2 * j) / steps - 1;
    return norm(p);
  };
  const out = [];
  for (let k = 0; k < 3; k++) for (const s of [-1, 1]) for (let i = 0; i < steps; i++) for (let j = 0; j < steps; j++) {
    const [a, b, c, d] = [at(k, s, i, j), at(k, s, i + 1, j), at(k, s, i + 1, j + 1), at(k, s, i, j + 1)];
    out.push(a, b, c, a, c, d);
  }
  return out;
}
const SPHERE = sphereTriangles();

/** The real clearance zone of a box: its faces pushed out by r, with rounded edges. */
function roundedBox(box, r) {
  const v = [];
  for (const n of SPHERE) {
    for (let k = 0; k < 3; k++) v.push((n[k] > 0 ? box.max[k] : box.min[k]) + n[k] * r);
    v.push(...n);
  }
  return v;
}

function tube(points, r, sides = 10) {
  const v = [];
  for (let i = 1; i < points.length; i++) {
    const a = points[i - 1], b = points[i], d = norm(sub(b, a));
    const u = norm(cross(d, Math.abs(d[2]) > 0.9 ? [1, 0, 0] : [0, 0, 1])), w = cross(d, u);
    const ring = (j) => { const t = (j / sides) * 2 * Math.PI; return add([u[0] * Math.cos(t), u[1] * Math.cos(t), u[2] * Math.cos(t)], w, Math.sin(t)); };
    for (let j = 0; j < sides; j++) {
      const n0 = ring(j), n1 = ring(j + 1);
      for (const [p, n] of [[a, n0], [b, n0], [b, n1], [a, n0], [b, n1], [a, n1]]) v.push(...add(p, n, r), ...n);
    }
  }
  for (const p of points) for (const n of SPHERE) v.push(...add(p, n, r), ...n); // round joints
  return v;
}

/** A flat ribbon on the ground under a route. */
function ribbon(points, r, z) {
  const v = [];
  for (let i = 1; i < points.length; i++) {
    const a = points[i - 1], b = points[i], l = Math.hypot(b[0] - a[0], b[1] - a[1]);
    if (l < 1e-9) continue;
    const s = [(-(b[1] - a[1]) / l) * r, ((b[0] - a[0]) / l) * r];
    const q = [[a, 1], [b, 1], [b, -1], [a, 1], [b, -1], [a, -1]];
    for (const [p, k] of q) v.push(p[0] + s[0] * k, p[1] + s[1] * k, z, 0, 0, 1);
  }
  return v;
}

function gridStep(extent) {
  const raw = extent / 12, p = 10 ** Math.floor(Math.log10(raw));
  return [1, 2, 5, 10].map((k) => k * p).find((s) => s >= raw);
}

// ----------------------------------------------------------------- viewer

export class View3D {
  /**
   * @param canvas   the canvas to draw on
   * @param overlay  an element over the canvas that receives the labels
   * @param on       callbacks: select(target), drag(target, position, phase), route(index)
   */
  constructor(canvas, overlay, on) {
    this.canvas = canvas;
    this.overlay = overlay;
    this.on = on;
    const gl = canvas.getContext("webgl", { antialias: true, alpha: false, stencil: true });
    if (!gl) throw new Error("WebGL is not available in this browser.");
    this.gl = gl;
    this.cam = { yaw: -2.0, pitch: 0.62, dist: 100, target: [0, 0, 0] };
    this.scene = null;
    this.routes = [];
    this.selectedRoute = 0;
    this.selection = null;
    this.drone = null;
    this.showClearance = false;
    this.labels = new Map();
    this.setup();
    this.bindInput();
    new ResizeObserver(() => this.draw()).observe(canvas);
    canvas.addEventListener("webglcontextlost", (e) => e.preventDefault());
    canvas.addEventListener("webglcontextrestored", () => { this.setup(); this.rebuild(); });
  }

  setup() {
    const gl = this.gl, prog = gl.createProgram();
    for (const [type, src] of [[gl.VERTEX_SHADER, VERT], [gl.FRAGMENT_SHADER, FRAG]]) {
      const s = gl.createShader(type);
      gl.shaderSource(s, src);
      gl.compileShader(s);
      gl.attachShader(prog, s);
    }
    gl.bindAttribLocation(prog, 0, "p");
    gl.bindAttribLocation(prog, 1, "n");
    gl.linkProgram(prog);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) throw new Error("The 3D view could not start.");
    gl.useProgram(prog);
    this.u = Object.fromEntries(["vp", "m", "light", "lit", "color"].map((n) => [n, gl.getUniformLocation(prog, n)]));
    gl.uniform3fv(this.u.light, LIGHT);
    gl.enableVertexAttribArray(0);
    gl.enableVertexAttribArray(1);
    gl.enable(gl.DEPTH_TEST);
    gl.depthFunc(gl.LEQUAL);
    gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    this.box = this.mesh(unitBox());
    this.edges = this.mesh(boxEdges());
    this.ball = this.mesh(SPHERE.flatMap((n) => [...n, ...n]));
    this.readColors();
  }

  mesh(data) {
    const gl = this.gl, buffer = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(data), gl.STATIC_DRAW);
    return { buffer, count: data.length / 6 };
  }

  readColors() {
    const probe = document.createElement("i");
    this.overlay.append(probe);
    const read = (name) => { // the browser resolves the variable for the current theme
      probe.style.color = `var(${name})`;
      return getComputedStyle(probe).color.match(/[\d.]+/g).slice(0, 3).map((v) => v / 255);
    };
    this.colors = {
      sky: read("--sky"), ground: read("--ground"), grid: read("--grid"), box: read("--box"), edge: read("--box-edge"),
      picked: read("--picked"), cap: read("--cap"), ink: read("--ink"), start: read("--start"), goal: read("--goal"),
      routes: [read("--r1"), read("--r2"), read("--r3")],
    };
    probe.remove();
    this.draw();
  }

  // ------------------------------------------------------------- content

  setScene(scene, { fit = false } = {}) {
    this.scene = scene;
    this.rebuild();
    if (fit) this.preset("3d");
  }

  setRoutes(routes, selected = 0) {
    this.routes = routes;
    this.selectedRoute = selected;
    this.rebuild();
  }

  get size() {
    const b = this.scene.bounds;
    return Math.max(b.max[0] - b.min[0], b.max[1] - b.min[1], b.max[2] - b.min[2], 1);
  }

  rebuild() {
    if (!this.scene) return;
    const gl = this.gl, { min, max } = this.scene.bounds;
    for (const m of this.owned || []) gl.deleteBuffer(m.buffer);
    const step = gridStep(this.size), lines = [];
    for (let x = min[0]; x <= max[0] + 1e-6; x += step) lines.push(x, min[1], min[2], 0, 0, 1, x, max[1], min[2], 0, 0, 1);
    for (let y = min[1]; y <= max[1] + 1e-6; y += step) lines.push(min[0], y, min[2], 0, 0, 1, max[0], y, min[2], 0, 0, 1);
    this.gridMesh = this.mesh(lines);
    const r = this.size * 0.0042, lift = min[2] + this.size * 0.002;
    this.routeMeshes = this.routes.map((route, i) => ({
      tube: this.mesh(tube(route.waypoints, i === this.selectedRoute ? r * 1.5 : r)),
      shadow: this.mesh(ribbon(route.waypoints, r, lift)),
      drops: this.mesh(route.waypoints.slice(1, -1).flatMap((p) => [...p, 0, 0, 1, p[0], p[1], min[2], 0, 0, 1])),
    }));
    const c = this.scene.clearance;
    this.zones = this.showClearance && c > 0 ? this.scene.obstacles.map((o) => this.mesh(roundedBox(o, c))) : [];
    this.owned = [this.gridMesh, ...this.zones, ...this.routeMeshes.flatMap((m) => [m.tube, m.shadow, m.drops])];
    this.draw();
  }

  preset(name) {
    const { min, max } = this.scene.bounds;
    const center = [0, 1].map((k) => (min[k] + max[k]) / 2);
    const aspect = (this.canvas.clientWidth || 1) / (this.canvas.clientHeight || 1);
    const w = max[0] - min[0], d = max[1] - min[1], h = max[2] - min[2];
    const half = Math.tan(FOV / 2);
    if (name === "top") {
      this.cam = { yaw: -Math.PI / 2, pitch: Math.PI / 2 - 0.001, target: [...center, min[2]], dist: 0.56 * Math.max(w / aspect, d) / half + h * 0.3 };
    } else if (name === "side") {
      this.cam = { yaw: -Math.PI / 2, pitch: 0.02, target: [...center, min[2] + h * 0.42], dist: d / 2 + 0.56 * Math.max(w / aspect, h) / half };
    } else {
      this.cam = { yaw: -Math.PI / 2 - 0.42, pitch: 0.62, target: [...center, min[2] + h * 0.12], dist: 0.56 * Math.max(Math.hypot(w, d) / Math.min(aspect, 1.6), d) / half + d * 0.2 };
    }
    this.draw();
  }

  // -------------------------------------------------------------- camera

  eye() {
    const { yaw, pitch, dist, target } = this.cam;
    return add(target, [Math.cos(yaw) * Math.cos(pitch), Math.sin(yaw) * Math.cos(pitch), Math.sin(pitch)], dist);
  }

  updateCamera() {
    const eye = this.eye(), f = norm(sub(this.cam.target, eye));
    const s = norm(cross(f, [0, 0, 1])), u = cross(s, f);
    const view = new Float32Array([s[0], u[0], -f[0], 0, s[1], u[1], -f[1], 0, s[2], u[2], -f[2], 0, -dot(s, eye), -dot(u, eye), dot(f, eye), 1]);
    const near = Math.max(this.size * 0.01, this.cam.dist - this.size * 1.8), far = this.cam.dist + this.size * 6, t = 1 / Math.tan(FOV / 2);
    const aspect = this.canvas.width / this.canvas.height;
    const proj = new Float32Array([t / aspect, 0, 0, 0, 0, t, 0, 0, 0, 0, (far + near) / (near - far), -1, 0, 0, (2 * far * near) / (near - far), 0]);
    this.vp = mul(proj, view);
    this.basis = { eye, f, s, u, aspect };
  }

  project(p) {
    const m = this.vp, w = m[3] * p[0] + m[7] * p[1] + m[11] * p[2] + m[15];
    if (w <= 0) return null;
    return [
      ((m[0] * p[0] + m[4] * p[1] + m[8] * p[2] + m[12]) / w * 0.5 + 0.5) * this.canvas.clientWidth,
      (0.5 - (m[1] * p[0] + m[5] * p[1] + m[9] * p[2] + m[13]) / w * 0.5) * this.canvas.clientHeight,
    ];
  }

  ray(x, y) {
    const { eye, f, s, u, aspect } = this.basis, t = Math.tan(FOV / 2);
    const nx = ((2 * x) / this.canvas.clientWidth - 1) * t * aspect, ny = (1 - (2 * y) / this.canvas.clientHeight) * t;
    return { eye, dir: norm(add(add(f, s, nx), u, ny)) };
  }

  // ------------------------------------------------------------- drawing

  draw() {
    if (this.pending) return;
    this.pending = true;
    requestAnimationFrame(() => { this.pending = false; this.render(); });
  }

  render() {
    const gl = this.gl, cv = this.canvas, ratio = Math.min(devicePixelRatio || 1, 2);
    const w = Math.round(cv.clientWidth * ratio), h = Math.round(cv.clientHeight * ratio);
    if (!w || !h || !this.scene || gl.isContextLost()) return;
    if (cv.width !== w || cv.height !== h) { cv.width = w; cv.height = h; }
    this.updateCamera();
    const C = this.colors, sc = this.scene, { min, max } = sc.bounds, S = this.size;
    gl.viewport(0, 0, w, h);
    gl.clearColor(...C.sky, 1);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT | gl.STENCIL_BUFFER_BIT);
    gl.uniformMatrix4fv(this.u.vp, false, this.vp);

    const shape = (mesh, color, { m = IDENTITY, alpha = 1, lit = 1, mode = gl.TRIANGLES } = {}) => {
      if (!mesh.count) return;
      gl.bindBuffer(gl.ARRAY_BUFFER, mesh.buffer);
      gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 24, 0);
      gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 24, 12);
      gl.uniformMatrix4fv(this.u.m, false, m);
      gl.uniform4f(this.u.color, ...color, alpha);
      gl.uniform1f(this.u.lit, lit);
      gl.drawArrays(mode, 0, mesh.count);
    };
    const extent = sub(max, min), lift = S * 0.001;

    // ground, grid and flat shadows
    gl.enable(gl.STENCIL_TEST);
    gl.stencilFunc(gl.ALWAYS, 1, 255);
    gl.stencilOp(gl.KEEP, gl.KEEP, gl.REPLACE);
    shape(this.box, C.ground, { m: place([min[0], min[1], min[2] - S * 0.004], [extent[0], extent[1], S * 0.004 - lift]), lit: 0 });
    shape(this.gridMesh, C.grid, { mode: gl.LINES, lit: 0 });
    gl.enable(gl.BLEND);
    gl.stencilFunc(gl.EQUAL, 1, 255); // shadows fall on the ground only and darken a pixel once
    gl.stencilOp(gl.KEEP, gl.KEEP, gl.INCR);
    const z = min[2] + lift, kx = -LIGHT[0] / LIGHT[2], ky = -LIGHT[1] / LIGHT[2];
    for (const o of sc.obstacles) {
      const flat = new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, kx, ky, 0, 0, -kx * min[2], -ky * min[2], z, 1]);
      shape(this.box, [0, 0, 0], { m: mul(flat, place(o.min, sub(o.max, o.min))), alpha: 0.13, lit: 0 });
    }
    gl.disable(gl.STENCIL_TEST);
    gl.disable(gl.BLEND);

    for (const o of sc.obstacles) {
      const picked = this.selection?.kind === "obstacle" && this.selection.id === o.id;
      const m = place(o.min, sub(o.max, o.min).map((v) => Math.max(v, S * 0.001)));
      shape(this.box, picked ? C.picked : C.box, { m });
      shape(this.edges, C.edge, { m, mode: gl.LINES, lit: 0 });
    }
    shape(this.edges, C.grid, { m: place(min, extent), mode: gl.LINES, lit: 0 });

    this.routeMeshes.forEach((r, i) => {
      const color = C.routes[i % 3];
      gl.enable(gl.BLEND);
      shape(r.shadow, color, { alpha: i === this.selectedRoute ? 0.4 : 0.18, lit: 0 });
      if (i === this.selectedRoute) shape(r.drops, color, { alpha: 0.6, lit: 0, mode: gl.LINES });
      gl.disable(gl.BLEND);
      shape(r.tube, color);
    });
    const dotSize = S * 0.013;
    for (const name of ["start", "goal"]) {
      const picked = this.selection?.kind === name;
      shape(this.ball, C[name], { m: place(sc[name], Array(3).fill(dotSize * (picked ? 1.35 : 1))) });
    }
    if (this.drone) shape(this.ball, C.ink, { m: place(this.drone, [dotSize * 1.7, dotSize * 1.7, dotSize * 0.8]) });

    // routes behind buildings stay faintly visible
    gl.enable(gl.BLEND);
    gl.depthMask(false);
    gl.depthFunc(gl.GREATER);
    this.routeMeshes.forEach((r, i) => shape(r.tube, C.routes[i % 3], { alpha: i === this.selectedRoute ? 0.28 : 0.12, lit: 0 }));
    gl.depthFunc(gl.LEQUAL);

    gl.enable(gl.CULL_FACE); // translucent zones: front faces only
    for (const zone of this.zones) shape(zone, C.cap, { alpha: 0.13 });
    gl.disable(gl.CULL_FACE);
    if (sc.max_altitude < max[2] && sc.max_altitude > min[2]) {
      const m = place([min[0], min[1], sc.max_altitude], [extent[0], extent[1], 0]);
      shape(this.box, C.cap, { m, alpha: 0.03, lit: 0 });
      shape(this.edges, C.cap, { m, alpha: 0.8, lit: 0, mode: gl.LINES });
    }
    gl.depthMask(true);
    gl.disable(gl.BLEND);
    this.placeLabels();
  }

  placeLabels() {
    const sc = this.scene, { min, max } = sc.bounds, S = this.size;
    const items = [
      ...sc.obstacles.map((o) => ["o:" + o.id, o.id, [(o.min[0] + o.max[0]) / 2, (o.min[1] + o.max[1]) / 2, o.max[2]], ""]),
      ["start", "Start", add(sc.start, [0, 0, S * 0.025]), "point"],
      ["goal", "Goal", add(sc.goal, [0, 0, S * 0.025]), "point"],
      ["n", "N", [(min[0] + max[0]) / 2, max[1] + S * 0.035, min[2]], "axis"],
      ["e", "E", [max[0] + S * 0.035, (min[1] + max[1]) / 2, min[2]], "axis"],
    ];
    if (sc.max_altitude < max[2] && sc.max_altitude > min[2]) {
      items.push(["cap", `Altitude limit ${sc.max_altitude} m`, [min[0], min[1], sc.max_altitude], "cap"]);
    }
    const seen = new Set(), taken = [], { eye } = this.basis;
    const order = { point: 0, cap: 1, "": 2, axis: 3 };
    for (const [key, text, pos, kind] of items.sort((a, b) => order[a[3]] - order[b[3]])) {
      let el = this.labels.get(key);
      if (!el) {
        el = document.createElement("span");
        this.labels.set(key, el);
        this.overlay.append(el);
      }
      seen.add(key);
      el.className = "label " + kind;
      if (el.textContent !== text) el.textContent = text;
      const at = this.project(pos), half = text.length * 3.6 + 6;
      const blocked = key.startsWith("o:") && this.firstBox(eye, sub(pos, eye));
      const clash = !at || (blocked && blocked.box.id !== text && blocked.t < 0.999) || taken.some((t) => Math.abs(t[0] - at[0]) < t[2] + half && Math.abs(t[1] - at[1]) < 17);
      el.hidden = clash;
      if (clash) continue;
      taken.push([...at, half]);
      el.style.transform = `translate(${at[0].toFixed(1)}px, ${at[1].toFixed(1)}px) translate(-50%, -100%)`;
    }
    for (const [key, el] of this.labels) if (!seen.has(key)) { el.remove(); this.labels.delete(key); }
  }

  // --------------------------------------------------------------- input

  /** The first obstacle hit by a ray, and where (in multiples of dir). */
  firstBox(eye, dir) {
    let best = null;
    for (const box of this.scene.obstacles) {
      let t0 = 0, t1 = Infinity;
      for (let k = 0; k < 3; k++) {
        const a = (box.min[k] - eye[k]) / dir[k], b = (box.max[k] - eye[k]) / dir[k];
        t0 = Math.max(t0, Math.min(a, b));
        t1 = Math.min(t1, Math.max(a, b));
      }
      if (t0 <= t1 && (!best || t0 < best.t)) best = { box, t: t0 };
    }
    return best;
  }

  pick(x, y) {
    const sc = this.scene, { eye, dir } = this.ray(x, y);
    const boxHit = this.firstBox(eye, dir);
    const best = boxHit && { kind: "obstacle", id: boxHit.box.id };
    for (const kind of ["start", "goal"]) {
      const at = this.project(sc[kind]);
      if (at && Math.hypot(at[0] - x, at[1] - y) < 14) return { kind };
    }
    for (let i = 0; i < this.routes.length; i++) {
      const pts = this.routes[i].waypoints.map((p) => this.project(p));
      for (let j = 1; j < pts.length; j++) {
        const [a, b] = [pts[j - 1], pts[j]];
        if (!a || !b) continue;
        const dx = b[0] - a[0], dy = b[1] - a[1], l2 = dx * dx + dy * dy || 1;
        const t = clamp(((x - a[0]) * dx + (y - a[1]) * dy) / l2, 0, 1);
        if (Math.hypot(a[0] + t * dx - x, a[1] + t * dy - y) < 7) return { kind: "route", index: i };
      }
    }
    return best;
  }

  positionOf(target) {
    const o = target.kind === "obstacle" && this.scene.obstacles.find((b) => b.id === target.id);
    return o ? o.min : this.scene[target.kind];
  }

  bindInput() {
    const cv = this.canvas, pointers = new Map();
    let drag = null, pinch = null;
    const local = (e) => { const r = cv.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; };
    const onPlane = ([x, y], z) => {
      const { eye, dir } = this.ray(x, y), t = (z - eye[2]) / dir[2];
      return t > 0 && Number.isFinite(t) ? add(eye, dir, t) : null;
    };

    cv.addEventListener("pointerdown", (e) => {
      if (!this.scene) return;
      cv.setPointerCapture(e.pointerId);
      const at = local(e);
      pointers.set(e.pointerId, at);
      if (pointers.size === 2) {
        const [a, b] = [...pointers.values()];
        pinch = { d: Math.hypot(a[0] - b[0], a[1] - b[1]), dist: this.cam.dist, mid: [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2] };
        drag = null;
        return;
      }
      const hit = e.button === 0 && !e.ctrlKey ? this.pick(...at) : null;
      drag = { at, last: at, moved: false, pan: e.button !== 0 || e.ctrlKey, hit };
      // an object moves only once it is selected, so orbiting never shifts the scene by accident
      const same = hit && this.selection && hit.kind === this.selection.kind && hit.id === this.selection.id;
      if (hit && (same || hit.kind === "start" || hit.kind === "goal") && hit.kind !== "route") {
        const origin = [...this.positionOf(hit)];
        drag.move = { origin, grab: onPlane(at, origin[2]) };
      }
    });

    cv.addEventListener("pointermove", (e) => {
      const at = local(e);
      if (!drag && !pinch) {
        const hit = this.scene && e.pointerType === "mouse" ? this.pick(...at) : null;
        cv.style.cursor = hit ? "pointer" : "grab";
        return;
      }
      if (!pointers.has(e.pointerId)) return;
      pointers.set(e.pointerId, at);
      if (pinch && pointers.size === 2) {
        const [a, b] = [...pointers.values()], mid = [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2];
        this.zoomTo((pinch.dist * pinch.d) / Math.max(Math.hypot(a[0] - b[0], a[1] - b[1]), 10));
        this.pan(mid[0] - pinch.mid[0], mid[1] - pinch.mid[1]);
        pinch.mid = mid;
        return;
      }
      if (!drag) return;
      const dx = at[0] - drag.last[0], dy = at[1] - drag.last[1];
      if (!drag.moved && Math.hypot(at[0] - drag.at[0], at[1] - drag.at[1]) < 4) return;
      const first = !drag.moved;
      drag.moved = true;
      drag.last = at;
      if (drag.move) {
        const { origin, grab } = drag.move;
        let next = null;
        if (e.shiftKey && drag.hit.kind !== "obstacle") { // vertical
          const perPixel = (2 * Math.tan(FOV / 2) * Math.hypot(...sub(origin, this.basis.eye))) / cv.clientHeight;
          next = [origin[0], origin[1], origin[2] - (at[1] - drag.at[1]) * perPixel];
        } else {
          const p = onPlane(at, origin[2]);
          if (p && grab) next = [origin[0] + p[0] - grab[0], origin[1] + p[1] - grab[1], origin[2]];
        }
        if (next) this.on.drag(drag.hit, next, first ? "start" : "move");
      } else if (drag.pan) {
        this.pan(dx, dy);
      } else {
        this.orbit(-dx * 0.006, dy * 0.006);
      }
    });

    const release = (e) => {
      if (!pointers.delete(e.pointerId)) return;
      if (pinch) { if (pointers.size < 2) pinch = null; return; }
      if (!drag) return;
      const { hit, moved, move } = drag;
      drag = null;
      if (moved) { if (move) this.on.drag(hit, null, "end"); return; }
      if (hit?.kind === "route") this.on.route(hit.index);
      else this.on.select(hit);
    };
    cv.addEventListener("pointerup", release);
    cv.addEventListener("pointercancel", release);
    cv.addEventListener("contextmenu", (e) => e.preventDefault());
    cv.addEventListener("wheel", (e) => { e.preventDefault(); this.zoomTo(this.cam.dist * Math.exp(clamp(e.deltaY, -120, 120) * 0.0016)); }, { passive: false });
    cv.addEventListener("keydown", (e) => {
      const turn = { ArrowLeft: [-0.12, 0], ArrowRight: [0.12, 0], ArrowUp: [0, 0.1], ArrowDown: [0, -0.1] }[e.key];
      if (turn) this.orbit(...turn);
      else if (e.key === "+" || e.key === "=") this.zoomTo(this.cam.dist * 0.88);
      else if (e.key === "-") this.zoomTo(this.cam.dist / 0.88);
      else return;
      e.preventDefault();
    });
  }

  orbit(yaw, pitch) {
    this.cam.yaw += yaw;
    this.cam.pitch = clamp(this.cam.pitch + pitch, 0.02, Math.PI / 2 - 0.001);
    this.draw();
  }

  pan(dx, dy) {
    const k = (2 * Math.tan(FOV / 2) * this.cam.dist) / this.canvas.clientHeight, { s, u } = this.basis;
    this.cam.target = add(add(this.cam.target, s, -dx * k), u, dy * k);
    this.draw();
  }

  zoomTo(dist) {
    this.cam.dist = clamp(dist, this.size * 0.12, this.size * 5);
    this.draw();
  }
}
