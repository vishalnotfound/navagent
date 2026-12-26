// A small WebGL scene viewer: boxes, routes, shadows, labels, orbit camera, picking and dragging.
// World axes: x east, y north, z up, in metres. It draws only when something changes.

const VERT = `
attribute vec3 p; attribute vec3 n;
uniform mat4 vp, m; uniform vec3 light, fog; uniform float lit, ao;
varying float shade; varying vec2 out_;
void main() {
  vec4 w = m * vec4(p, 1.0);
  shade = mix(1.0, 0.78 + 0.24 * dot(normalize(n), light), lit) * (1.0 - ao * (1.0 - p.z));
  out_ = (w.xy - fog.xy) * fog.z;
  gl_Position = vp * w;
}`;
const FRAG = `
precision mediump float;
uniform vec4 color; uniform vec3 sky; varying float shade; varying vec2 out_;
void main() { gl_FragColor = vec4(mix(color.rgb * shade * color.a, sky, smoothstep(0.35, 1.0, length(out_))), color.a); }`;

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

const OVER_GAP = 0.5; // as in scene.py

/** Where a stop is: a fixed point, or just above an obstacle. */
export function stopPoint(scene, stop) {
  const o = stop.over !== undefined && scene.obstacles.find((b) => b.id === stop.over);
  return o ? [(o.min[0] + o.max[0]) / 2, (o.min[1] + o.max[1]) / 2, o.max[2] + scene.clearance + OVER_GAP] : stop.at;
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

function tube(points, r, piece, sides = 10) {
  const v = [];
  const joint = (p) => { for (const n of SPHERE) v.push(...add(p, n, r), ...n); };
  joint(points[0]);
  for (let i = 1; i < points.length; i++) {
    const whole = sub(points[i], points[i - 1]), parts = Math.max(1, Math.ceil(Math.hypot(...whole) / piece)), d = norm(whole);
    const u = norm(cross(d, Math.abs(d[2]) > 0.9 ? [1, 0, 0] : [0, 0, 1])), w = cross(d, u);
    const ring = (j) => { const t = (j / sides) * 2 * Math.PI; return add([u[0] * Math.cos(t), u[1] * Math.cos(t), u[2] * Math.cos(t)], w, Math.sin(t)); };
    for (let q = 0; q < parts; q++) {
      const a = add(points[i - 1], whole, q / parts), b = add(points[i - 1], whole, (q + 1) / parts);
      for (let j = 0; j < sides; j++) {
        const n0 = ring(j), n1 = ring(j + 1);
        for (const [p, n] of [[a, n0], [b, n0], [b, n1], [a, n0], [b, n1], [a, n1]]) v.push(...add(p, n, r), ...n);
      }
    }
    joint(points[i]);
  }
  return v;
}

/** A quadcopter that points along +x and is about 2 units wide. */
function quadcopter() {
  const body = [], rotors = [];
  const box = (c, size, turn = 0) => {
    const [cos, sin] = [Math.cos(turn), Math.sin(turn)], raw = unitBox();
    for (let i = 0; i < raw.length; i += 6) {
      const [x, y, z] = [0, 1, 2].map((k) => (raw[i + k] - 0.5) * size[k]), n = raw.slice(i + 3, i + 6);
      body.push(c[0] + x * cos - y * sin, c[1] + x * sin + y * cos, c[2] + z, n[0] * cos - n[1] * sin, n[0] * sin + n[1] * cos, n[2]);
    }
  };
  for (const n of SPHERE) body.push(n[0] * 0.46, n[1] * 0.27, n[2] * 0.17, ...n);
  box([0, 0, 0.04], [1.9, 0.09, 0.07], Math.PI / 4);
  box([0, 0, 0.04], [1.9, 0.09, 0.07], -Math.PI / 4);
  for (const x of [-0.67, 0.67]) for (const y of [-0.67, 0.67]) {
    box([x, y, 0.09], [0.14, 0.14, 0.16]);
    for (let j = 0; j < 28; j++) {
      const at = (k) => [x + 0.44 * Math.cos((k * Math.PI) / 14), y + 0.44 * Math.sin((k * Math.PI) / 14), 0.18, 0, 0, 1];
      rotors.push(x, y, 0.18, 0, 0, 1, ...at(j), ...at(j + 1));
    }
  }
  return [body, rotors];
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

// Obstacles can look like something, but always inside the box that routes keep clear of. All fit a unit box.

/** Flat triangles that face away from `middle`. */
function facets(triangles, middle) {
  return triangles.flatMap(([a, b, c]) => {
    let n = norm(cross(sub(b, a), sub(c, a)));
    if (dot(n, sub(a, middle)) < 0) n = n.map((v) => -v);
    return [a, b, c].flatMap((p) => [...p, ...n]);
  });
}

function cone(r0, r1, z0, z1, sides = 9) {
  const at = (r, z, j) => { const t = (j / sides) * 2 * Math.PI; return [0.5 + r * Math.cos(t), 0.5 + r * Math.sin(t), z]; }, out = [];
  for (let j = 0; j < sides; j++) {
    out.push([at(r0, z0, j), at(r0, z0, j + 1), at(r1, z1, j)], [at(r0, z0, j), at(r0, z0, j + 1), [0.5, 0.5, z0]]);
    if (r1) out.push([at(r1, z1, j), at(r0, z0, j + 1), at(r1, z1, j + 1)]);
  }
  return facets(out, [0.5, 0.5, z0 + (z1 - z0) * 0.3]);
}

const pineTree = () => [cone(0.08, 0.06, 0, 0.24, 6), [...cone(0.5, 0, 0.16, 0.6), ...cone(0.4, 0, 0.4, 0.8), ...cone(0.29, 0, 0.63, 1)]];

function broadTree() {
  const ball = sphereTriangles(3).map((n) => [0.5 + n[0] * 0.5, 0.5 + n[1] * 0.5, 0.63 + n[2] * 0.37]), crown = [];
  for (let i = 0; i < ball.length; i += 3) crown.push(ball.slice(i, i + 3));
  return [cone(0.09, 0.07, 0, 0.34, 6), facets(crown, [0.5, 0.5, 0.63])];
}

/** Walls, roof and outline of a house whose ridge runs along x, or along y when `turned`. */
function house(turned) {
  const E = 0.62, at = (x, y, z) => (turned ? [y, x, z] : [x, y, z]), middle = [0.5, 0.5, 0.4];
  const quad = (a, b, c, d) => [[a, b, c], [a, c, d]], walls = [], lines = [];
  for (const s of [0, 1]) {
    walls.push(...quad(at(0, s, 0), at(1, s, 0), at(1, s, E), at(0, s, E)), ...quad(at(s, 0, 0), at(s, 1, 0), at(s, 1, E), at(s, 0, E)), [at(s, 0, E), at(s, 1, E), at(s, 0.5, 1)]);
    lines.push([at(0, s, E), at(1, s, E)], [at(s, 0, E), at(s, 0.5, 1)], [at(s, 1, E), at(s, 0.5, 1)]);
    for (const y of [0, 1]) lines.push([at(s, y, 0), at(s, y, E)]);
  }
  lines.push([at(0, 0.5, 1), at(1, 0.5, 1)]);
  const roof = [0, 1].flatMap((s) => quad(at(0, s, E), at(1, s, E), at(1, 0.5, 1), at(0, 0.5, 1)));
  return [facets(walls, middle), facets(roof, middle), lines.flatMap(([a, b]) => [...a, 0, 0, 1, ...b, 0, 0, 1])];
}

const isTree = (o) => o.kind === "tree" || o.kind === "pine";

function gridStep(extent) {
  const raw = extent / 12, p = 10 ** Math.floor(Math.log10(raw));
  return [1, 2, 5, 10].map((k) => k * p).find((s) => s >= raw);
}

// ----------------------------------------------------------------- viewer

export class View3D {
  /**
   * @param canvas   the canvas to draw on
   * @param overlay  an element over the canvas that receives the labels
   * @param room     an element over the canvas that marks the part nothing covers; the scene is centred in it
   * @param on       callbacks: select(target), drag(target, position, phase), route(index), moved()
   */
  constructor(canvas, overlay, room, on) {
    this.canvas = canvas;
    this.overlay = overlay;
    this.room = room;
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
    this.showLimits = false;
    this.heading = 0;
    this.shown = 1; // share of the routes that is drawn
    this.calm = matchMedia("(prefers-reduced-motion: reduce)");
    this.labels = new Map();
    this.setup();
    this.bindInput();
    const sizes = new ResizeObserver(() => this.refit());
    sizes.observe(canvas);
    sizes.observe(room);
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
    this.u = Object.fromEntries(["vp", "m", "light", "lit", "color", "ao", "fog", "sky"].map((n) => [n, gl.getUniformLocation(prog, n)]));
    gl.uniform3fv(this.u.light, LIGHT);
    gl.enableVertexAttribArray(0);
    gl.enableVertexAttribArray(1);
    gl.enable(gl.DEPTH_TEST);
    gl.depthFunc(gl.LEQUAL);
    gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    this.box = this.mesh(unitBox());
    this.edges = this.mesh(boxEdges());
    this.ball = this.mesh(SPHERE.flatMap((n) => [...n, ...n]));
    this.disc = this.mesh(Array.from({ length: 96 }, (_, i) => { const t = ((Math.floor(i / 3) + (i % 3) - 1) * Math.PI) / 16; return i % 3 ? [Math.cos(t), Math.sin(t), 0, 0, 0, 1] : [0, 0, 0, 0, 0, 1]; }).flat());
    [this.body, this.rotors] = quadcopter().map((m) => this.mesh(m));
    const parts = (meshes, colors) => ({ parts: colors.map((c, i) => [this.mesh(meshes[i]), c]), edges: meshes[colors.length] && this.mesh(meshes[colors.length]) });
    this.looks = {
      box: { parts: [[this.box, "box"]], edges: this.edges },
      house: parts(house(false), ["box", "roof"]), turned: parts(house(true), ["box", "roof"]),
      pine: parts(pineTree(), ["trunk", "pine"]), tree: parts(broadTree(), ["trunk", "leaf"]),
    };
    this.readColors();
  }

  look(o) {
    if (o.kind === "house") return o.max[1] - o.min[1] > o.max[0] - o.min[0] ? this.looks.turned : this.looks.house;
    return this.looks[o.kind] ?? this.looks.box;
  }

  /** Shallow water is part of the ground: shadows and the grid lie on it. */
  shallow() {
    return this.scene.obstacles.filter((o) => o.kind === "water" && o.max[2] - this.scene.bounds.min[2] < this.size * 0.06);
  }

  get floor() {
    return Math.max(this.scene.bounds.min[2], ...this.shallow().map((o) => o.max[2]));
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
      picked: read("--picked"), cap: read("--cap"), ink: read("--ink"), route: read("--route"), alt: read("--alt"),
      water: read("--water"), roof: read("--roof"), trunk: read("--trunk"), leaf: read("--leaf"), pine: read("--pine"),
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

  /** Everything that can be visited, as {kind, id, pos, label}. */
  places() {
    const sc = this.scene;
    return [
      { kind: "start", pos: sc.start, label: "Start" }, { kind: "goal", pos: sc.goal, label: "Goal" },
      ...sc.stops.map((s, i) => ({ kind: "stop", id: s.id, pos: stopPoint(sc, s), label: `${i + 1} ${s.id}` })),
    ];
  }

  get size() {
    const b = this.scene.bounds;
    return Math.max(b.max[0] - b.min[0], b.max[1] - b.min[1], b.max[2] - b.min[2], 1);
  }

  rebuild() {
    if (!this.scene) return;
    const gl = this.gl, { min, max } = this.scene.bounds;
    for (const m of this.owned || []) gl.deleteBuffer(m.buffer);
    const step = gridStep(this.size), lines = [], z = this.floor;
    for (let x = min[0]; x <= max[0] + 1e-6; x += step) lines.push(x, min[1], z, 0, 0, 1, x, max[1], z, 0, 0, 1);
    for (let y = min[1]; y <= max[1] + 1e-6; y += step) lines.push(min[0], y, z, 0, 0, 1, max[0], y, z, 0, 0, 1);
    this.gridMesh = this.mesh(lines);
    const r = this.size * 0.0036, floor = this.floor, lift = floor + this.size * 0.002;
    this.routeMeshes = this.routes.map((route, i) => ({
      tube: this.mesh(tube(route.waypoints, i === this.selectedRoute ? r * 2 : r, this.size * 0.02)),
      shadow: this.mesh(ribbon(route.waypoints, i === this.selectedRoute ? r * 1.6 : r, lift)),
      drops: this.mesh(route.waypoints.slice(1, -1).flatMap((p) => [...p, 0, 0, 1, p[0], p[1], floor, 0, 0, 1])),
    }));
    const c = this.scene.clearance;
    this.zones = this.showClearance && c > 0 ? this.scene.obstacles.map((o) => this.mesh(roundedBox(o, c))) : [];
    this.owned = [this.gridMesh, ...this.zones, ...this.routeMeshes.flatMap((m) => [m.tube, m.shadow, m.drops])];
    this.draw();
  }

  preset(name, { glide = false } = {}) {
    const to = this.framing(name);
    this.framed = { ...to, name };
    if (glide) return this.glide(to);
    this.halt();
    this.cam = to;
    this.draw();
  }

  /** After a size change, keep the angle and zoom but fit the scene to the new shape. */
  refit() {
    if (this.framed && this.canvas.clientWidth && this.canvas.clientHeight) {
      const next = this.framing(this.framed.name);
      if (this.gliding) this.halt(), this.cam = { ...next };
      else {
        this.cam.dist *= next.dist / this.framed.dist;
        if (this.cam.target.every((v, k) => v === this.framed.target[k])) this.cam.target = next.target; // not moved by hand
      }
      this.framed = { ...next, name: this.framed.name };
    }
    this.draw();
  }

  /** The free part of the canvas in pixels: centre and size. */
  free() {
    const c = this.canvas.getBoundingClientRect(), r = this.room.getBoundingClientRect();
    const W = c.width || 1, H = c.height || 1;
    if (r.width < 40 || r.height < 40) return { W, H, x: W / 2, y: H / 2, w: W, h: H };
    return { W, H, x: r.left - c.left + r.width / 2, y: r.top - c.top + r.height / 2, w: r.width, h: r.height };
  }

  /** The camera that shows the whole scene from one side. */
  framing(name) {
    const [yaw, pitch] = { top: [-Math.PI / 2, Math.PI / 2 - 0.001], side: [-Math.PI / 2, 0.02] }[name] ?? [-Math.PI / 2 - 0.42, 0.62];
    const { min, max } = this.scene.bounds, { H, w, h } = this.free();
    // the highest thing that matters, not the empty air above it
    const top = Math.min(max[2], Math.max(min[2] + this.size * 0.1, ...this.places().map((p) => p.pos[2]), ...this.scene.obstacles.map((o) => o.max[2])));
    const hi3 = [max[0], max[1], top];
    const back = [Math.cos(yaw) * Math.cos(pitch), Math.sin(yaw) * Math.cos(pitch), Math.sin(pitch)];
    const right = norm(cross(back.map((v) => -v), [0, 0, 1])), up = cross(back, right);
    const middle = [0, 1, 2].map((k) => (min[k] + hi3[k]) / 2);
    const corners = Array.from({ length: 8 }, (_, i) => sub([0, 1, 2].map((k) => (i >> k & 1 ? hi3 : min)[k]), middle));
    const tan = Math.tan(FOV / 2), tx = (tan * w * 0.94) / H, ty = (tan * h * 0.94) / H;
    // move up or down until the top and bottom corners need the same distance
    const need = (shift, side) => Math.max(...corners.map((c) => dot(c, back) + (side * (dot(c, up) - shift)) / ty));
    let lo = -this.size, hi = this.size;
    for (let i = 0; i < 30; i++) { const m = (lo + hi) / 2; if (need(m, 1) > need(m, -1)) lo = m; else hi = m; }
    const dist = Math.max(need(lo, 1), ...corners.map((c) => dot(c, back) + Math.abs(dot(c, right)) / tx));
    return { yaw, pitch, target: add(middle, up, lo), dist };
  }

  // -------------------------------------------------------------- motion

  halt() {
    cancelAnimationFrame(this.gliding);
    this.gliding = 0;
  }

  /** Move the camera smoothly to another position. */
  glide(to, ms = 750) {
    this.halt();
    if (this.calm.matches) { this.cam = { ...to }; return this.draw(); }
    const from = { ...this.cam }, turn = Math.atan2(Math.sin(to.yaw - from.yaw), Math.cos(to.yaw - from.yaw)), start = performance.now();
    const tick = (now) => {
      const t = clamp((now - start) / ms, 0, 1), k = 1 - (1 - t) ** 3, mix = (a, b) => a + (b - a) * k;
      this.gliding = t < 1 ? requestAnimationFrame(tick) : 0;
      this.cam = t < 1 ? { yaw: from.yaw + turn * k, pitch: mix(from.pitch, to.pitch), dist: mix(from.dist, to.dist), target: from.target.map((v, i) => mix(v, to.target[i])) } : { ...to, target: [...to.target] };
      this.draw();
    };
    this.gliding = requestAnimationFrame(tick);
  }

  /** One step of following the drone from behind. */
  chase(ms) {
    if (!this.drone || this.calm.matches) return;
    this.halt();
    this.chasing = true;
    const cam = this.cam, near = 1 - Math.exp(-ms / 450), slow = 1 - Math.exp(-ms / 1100), yaw = this.heading + Math.PI;
    cam.target = cam.target.map((v, k) => v + (this.drone[k] - v) * near);
    cam.yaw += Math.atan2(Math.sin(yaw - cam.yaw), Math.cos(yaw - cam.yaw)) * slow;
    cam.pitch += (0.62 - cam.pitch) * slow;
    cam.dist += (Math.max(this.size * 0.75, this.framed.dist * 0.5) - cam.dist) * slow;
    this.draw();
  }

  /** Stop following and show the whole scene again. */
  release() {
    if (!this.chasing) return;
    this.chasing = false;
    this.preset(this.framed.name, { glide: true });
  }

  /** Draw new routes from start to end. */
  reveal(ms = 1100) {
    cancelAnimationFrame(this.revealing);
    if (this.calm.matches) return;
    const start = performance.now();
    const tick = (now) => {
      const t = clamp((now - start) / ms, 0, 1);
      this.shown = 1 - (1 - t) ** 2;
      if (t < 1) this.revealing = requestAnimationFrame(tick);
      this.draw();
    };
    this.shown = 0;
    this.revealing = requestAnimationFrame(tick);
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
    const { W, H, x, y } = this.free(), aspect = W / H;
    const ox = (2 * x) / W - 1, oy = 1 - (2 * y) / H; // shifts the picture so that the target is in the middle of the free part
    const proj = new Float32Array([t / aspect, 0, 0, 0, 0, t, 0, 0, -ox, -oy, (far + near) / (near - far), -1, 0, 0, (2 * far * near) / (near - far), 0]);
    this.vp = mul(proj, view);
    this.basis = { eye, f, s, u, aspect, ox, oy };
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
    const { eye, f, s, u, aspect, ox, oy } = this.basis, t = Math.tan(FOV / 2);
    const nx = ((2 * x) / this.canvas.clientWidth - 1 - ox) * t * aspect, ny = (1 - (2 * y) / this.canvas.clientHeight - oy) * t;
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
    gl.stencilMask(255);
    gl.clearColor(...C.sky, 1);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT | gl.STENCIL_BUFFER_BIT);
    gl.uniformMatrix4fv(this.u.vp, false, this.vp);

    const shape = (mesh, color, { m = IDENTITY, alpha = 1, lit = 1, ao = 0, share = 1, mode = gl.TRIANGLES } = {}) => {
      const count = Math.floor((mesh.count * share) / 6) * 6;
      if (!count) return;
      gl.bindBuffer(gl.ARRAY_BUFFER, mesh.buffer);
      gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 24, 0);
      gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 24, 12);
      gl.uniformMatrix4fv(this.u.m, false, m);
      gl.uniform4f(this.u.color, ...color, alpha);
      gl.uniform1f(this.u.lit, lit);
      gl.uniform1f(this.u.ao, ao);
      gl.drawArrays(mode, 0, share < 1 ? count : mesh.count);
    };
    const extent = sub(max, min), lift = S * 0.001;

    // the ground fades into the background
    const middle = [(min[0] + max[0]) / 2, (min[1] + max[1]) / 2], R = S * 2.4, limits = this.showLimits;
    gl.uniform3f(this.u.sky, ...C.sky);
    gl.uniform3f(this.u.fog, ...middle, 1 / R);
    gl.enable(gl.STENCIL_TEST);
    gl.stencilFunc(gl.ALWAYS, 1, 255);
    gl.stencilOp(gl.KEEP, gl.KEEP, gl.REPLACE);
    const waters = this.shallow(), floor = this.floor;
    const flood = waters.find((o) => [0, 1].every((k) => o.min[k] <= min[k] && o.max[k] >= max[k])); // water everywhere goes on beyond the scene
    const land = flood ? flood.max[2] : min[2];
    shape(this.box, flood ? C.water : C.ground, { m: place([middle[0] - R, middle[1] - R, land - S * 0.004], [2 * R, 2 * R, S * 0.004 - lift]), lit: 0 });
    for (const o of waters) if (o !== flood) shape(this.box, C.water, { m: place(o.min, sub(o.max, o.min)), lit: 0 });
    gl.uniform3f(this.u.fog, 0, 0, 0);

    // soft shadows: a few faint copies with slightly different light; each darkens a pixel once
    gl.enable(gl.BLEND);
    gl.depthMask(false);
    const z = floor + lift;
    [0.45, 0.6, 0.75, 0.9, 0].forEach((k, i) => {
      const bit = 2 << i, kx = (-LIGHT[0] / LIGHT[2]) * k, ky = (-LIGHT[1] / LIGHT[2]) * k, grow = k ? 0 : S * 0.006;
      gl.stencilFunc(gl.EQUAL, 1, 1 | bit);
      gl.stencilOp(gl.KEEP, gl.KEEP, gl.INVERT);
      gl.stencilMask(bit);
      const flat = new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, kx, ky, 0, 0, -kx * floor, -ky * floor, z, 1]);
      for (const o of sc.obstacles) {
        if (o.kind === "water" || o.max[2] <= floor || (!k && (isTree(o) || o.min[2] > floor + S * 0.01))) continue; // only what stands on the ground touches it
        const base = isTree(o) ? o.min[2] : Math.max(o.min[2], floor), size = [o.max[0] - o.min[0], o.max[1] - o.min[1], o.max[2] - base];
        const m = mul(flat, place([o.min[0] - grow, o.min[1] - grow, base], [size[0] + 2 * grow, size[1] + 2 * grow, size[2]]));
        for (const [mesh] of this.look(o).parts) shape(mesh, [0, 0, 0], { m, alpha: 0.042, lit: 0 });
      }
    });
    gl.stencilMask(255);
    gl.disable(gl.STENCIL_TEST);
    gl.depthMask(true);
    shape(this.gridMesh, C.grid, { mode: gl.LINES, alpha: limits ? 0.7 : 0.35, lit: 0 });

    gl.enable(gl.POLYGON_OFFSET_FILL); // keeps the edges crisp
    gl.polygonOffset(1, 1);
    const ghosts = [];
    for (const o of sc.obstacles) {
      const picked = this.selection?.kind === "obstacle" && this.selection.id === o.id;
      if (waters.includes(o)) continue;
      if (this.chasing && this.drone && this.hides(o, this.drone)) { ghosts.push(o); continue; }
      const { parts, edges } = this.look(o);
      const m = place(o.min, sub(o.max, o.min).map((v) => Math.max(v, S * 0.001)));
      gl.disable(gl.BLEND);
      for (const [mesh, color] of parts) shape(mesh, picked ? C.picked : C[o.kind === "water" ? "water" : color], { m, ao: 0.13 });
      gl.enable(gl.BLEND);
      if (edges) shape(edges, C.edge, { m, mode: gl.LINES, alpha: 0.55, lit: 0 });
    }
    gl.disable(gl.POLYGON_OFFSET_FILL);
    if (limits) shape(this.edges, C.grid, { m: place(min, extent), mode: gl.LINES, lit: 0 });

    const share = this.shown, chosen = (i) => i === this.selectedRoute;
    // routes behind buildings stay faintly visible; drawn before the routes so that they never shine through themselves
    gl.enable(gl.STENCIL_TEST);
    gl.stencilOp(gl.KEEP, gl.KEEP, gl.INVERT);
    gl.stencilFunc(gl.EQUAL, 0, 128);
    gl.stencilMask(128);
    gl.depthMask(false);
    gl.depthFunc(gl.GREATER);
    [...this.routeMeshes.keys()].sort((a, b) => chosen(b) - chosen(a)).forEach((i) =>
      shape(this.routeMeshes[i].tube, chosen(i) ? C.route : C.alt, { alpha: chosen(i) ? 0.34 : 0.16, lit: 0, share }));
    gl.depthFunc(gl.LEQUAL);
    gl.depthMask(true);
    gl.stencilMask(255);
    gl.disable(gl.STENCIL_TEST);
    this.routeMeshes.forEach((r, i) => {
      const color = chosen(i) ? C.route : C.alt;
      shape(r.shadow, color, { alpha: (chosen(i) ? 0.3 : 0.14) * share, lit: 0 });
      if (chosen(i)) shape(r.drops, color, { alpha: 0.35 * share, lit: 0, mode: gl.LINES });
      gl.disable(gl.BLEND);
      shape(r.tube, color, { share });
      gl.enable(gl.BLEND);
    });
    gl.disable(gl.BLEND);
    const dot_ = S * 0.011;
    for (const { kind, id, pos } of this.places()) {
      const picked = this.selection?.kind === kind && this.selection.id === id;
      if (this.drone && Math.hypot(...sub(pos, this.drone)) < S * 0.03) continue; // the drone is there
      shape(this.ball, picked ? C.route : C.ink, { m: place(pos, Array(3).fill(dot_ * (picked ? 1.4 : 1))) });
    }
    if (this.drone) {
      const k = S * 0.026, [c, n] = [Math.cos(this.heading) * k, Math.sin(this.heading) * k], [x, y, h_] = this.drone;
      const m = new Float32Array([c, n, 0, 0, -n, c, 0, 0, 0, 0, k, 0, x, y, h_ + S * 0.008, 1]);
      shape(this.body, C.ink, { m });
      gl.enable(gl.BLEND);
      shape(this.rotors, C.ink, { m, alpha: 0.28, lit: 0 });
      shape(this.disc, [0, 0, 0], { m: place([x, y, Math.max(z, floor + lift) + lift], [k, k, 1]), alpha: 0.16, lit: 0 });
    }

    gl.enable(gl.BLEND);
    gl.depthMask(false);
    for (const o of ghosts) { // buildings in front of the drone turn to glass while following it
      const m = place(o.min, sub(o.max, o.min)), { parts, edges } = this.look(o);
      if (parts[0][0] === this.box) gl.enable(gl.CULL_FACE);
      for (const [mesh, color] of parts) shape(mesh, C[color], { m, alpha: edges ? 0.32 : 0.16 });
      gl.disable(gl.CULL_FACE);
      if (edges) shape(edges, C.edge, { m, mode: gl.LINES, alpha: 0.6, lit: 0 });
    }
    gl.enable(gl.CULL_FACE); // translucent zones: front faces only
    for (const zone of this.zones) shape(zone, C.cap, { alpha: 0.12 });
    gl.disable(gl.CULL_FACE);
    if (limits && sc.max_altitude < max[2] && sc.max_altitude > min[2]) {
      const m = place([min[0], min[1], sc.max_altitude], [extent[0], extent[1], 0]);
      shape(this.box, C.cap, { m, alpha: 0.03, lit: 0 });
      shape(this.edges, C.cap, { m, alpha: 0.8, lit: 0, mode: gl.LINES });
    }
    gl.depthMask(true);
    gl.disable(gl.BLEND);
    this.placeLabels();
  }

  /** Trees, water and numbered houses speak for themselves, and a stop already names the place below it. */
  named(o) {
    if (this.selection?.kind === "obstacle" && this.selection.id === o.id) return true;
    if (isTree(o) || o.kind === "water" || (o.kind === "house" && /\d$/.test(o.id))) return false;
    return !this.scene.stops.some((s) => s.over === o.id && s.id === o.id);
  }

  placeLabels() {
    const sc = this.scene, { min, max } = sc.bounds, S = this.size;
    const items = [
      ...sc.obstacles.filter((o) => this.named(o)).map((o) => ["o:" + o.id, o.id, [(o.min[0] + o.max[0]) / 2, (o.min[1] + o.max[1]) / 2, o.max[2]], ""]),
      ...this.places().map((p) => [`p:${p.kind}:${p.id ?? ""}`, p.label, add(p.pos, [0, 0, S * 0.025]), "point"]),
    ];
    if (this.showLimits) {
      items.push(["n", "N", [(min[0] + max[0]) / 2, max[1] + S * 0.035, min[2]], "axis"], ["e", "E", [max[0] + S * 0.035, (min[1] + max[1]) / 2, min[2]], "axis"]);
    }
    if (this.showLimits && sc.max_altitude < max[2] && sc.max_altitude > min[2]) {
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
      if (box.kind === "water") continue; // like the ground, water is not picked by clicking it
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

  /** Is a point hidden behind a box? The box counts as slightly larger, so that the view does not flicker. */
  hides(box, p) {
    const { eye } = this.basis, dir = sub(p, eye), room = this.size * 0.03;
    let t0 = 0, t1 = 0.98;
    for (let k = 0; k < 3; k++) {
      const grow = k < 2 ? room : 0, a = (box.min[k] - grow - eye[k]) / dir[k], b = (box.max[k] + grow - eye[k]) / dir[k];
      t0 = Math.max(t0, Math.min(a, b));
      t1 = Math.min(t1, Math.max(a, b));
    }
    return t0 <= t1;
  }

  pick(x, y) {
    const { eye, dir } = this.ray(x, y);
    const boxHit = this.firstBox(eye, dir);
    const best = boxHit && { kind: "obstacle", id: boxHit.box.id };
    for (const { kind, id, pos } of this.places()) {
      const at = this.project(pos);
      if (at && Math.hypot(at[0] - x, at[1] - y) < 14) return id === undefined ? { kind } : { kind, id };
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
    return o ? o.min : this.places().find((p) => p.kind === target.kind && p.id === target.id).pos;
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
      if (hit && (same || hit.kind !== "obstacle") && hit.kind !== "route") {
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

  /** The user takes over the camera. */
  byHand() {
    this.halt();
    this.chasing = false;
    this.on.moved();
  }

  orbit(yaw, pitch) {
    this.byHand();
    this.cam.yaw += yaw;
    this.cam.pitch = clamp(this.cam.pitch + pitch, 0.02, Math.PI / 2 - 0.001);
    this.draw();
  }

  pan(dx, dy) {
    this.byHand();
    const k = (2 * Math.tan(FOV / 2) * this.cam.dist) / this.canvas.clientHeight, { s, u } = this.basis;
    this.cam.target = add(add(this.cam.target, s, -dx * k), u, dy * k);
    this.draw();
  }

  zoomTo(dist) {
    this.byHand();
    this.cam.dist = clamp(dist, this.size * 0.12, this.size * 5);
    this.draw();
  }
}
