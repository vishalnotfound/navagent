import { View3D, along, pointBoxDistance } from "/view3d.js";

const $ = (id) => document.getElementById(id);
const clone = (v) => JSON.parse(JSON.stringify(v));
const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);
const plural = (n, word) => `${n} ${word}${n === 1 ? "" : "s"}`;
const trim = (v, d = 2) => String(+Number(v).toFixed(d));
const OPEN = 1e6; // clearance reported when there is nothing to keep clear of
const clearanceText = (v) => (v >= OPEN ? "open" : `${trim(v)} m`);
const STORE = "navagent";
const DEFAULT_REQUEST = "Find three routes and recommend the shortest.";

const app = {
  scenes: [],      // library entries: {key, scene}
  key: null,       // library key of the open scene, null for an unsaved one
  scene: null,     // the working copy on screen
  undo: [],
  turns: [],       // {request, result, session, scene, steps}
  active: -1,      // the turn whose routes are shown
  route: 0,
  selection: null,
  busy: null,      // AbortController of the running request
};
let view;

/** Build an element: h("button", {class, onclick, ...}, children). Text is always text, never markup. */
function h(tag, props = {}, ...children) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) {
    if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
    else if (k in el && k !== "list") el[k] = v;
    else if (v !== null && v !== false) el.setAttribute(k, v === true ? "" : v);
  }
  el.append(...children.flat().filter((c) => c !== null && c !== undefined && c !== false));
  return el;
}

function toast(text) {
  const el = $("toast");
  el.textContent = text;
  el.hidden = false;
  clearTimeout(toast.timer);
  toast.timer = setTimeout(() => { el.hidden = true; }, 4200);
}

async function api(path, body, method = body ? "POST" : "GET") {
  let res;
  try {
    res = await fetch(path, { method, headers: body ? { "Content-Type": "application/json" } : {}, body: body && JSON.stringify(body) });
  } catch {
    throw new Error("NavAgent is not running. Start it again and retry.");
  }
  const data = await res.json();
  if (!res.ok) throw new Error(data.error);
  return data;
}

/** One dialog for questions: resolves to the typed text, true, or null when cancelled. */
function ask(text, { value = null, ok = "OK" } = {}) {
  const box = $("ask"), input = $("ask-input");
  $("ask-text").textContent = text;
  $("ask-ok").textContent = ok;
  input.hidden = value === null;
  input.required = value !== null;
  input.value = value ?? "";
  box.returnValue = "";
  box.showModal();
  if (value !== null) input.select();
  return new Promise((resolve) => {
    box.addEventListener("close", () => resolve(box.returnValue !== "ok" ? null : value === null ? true : input.value.trim()), { once: true });
  });
}

function download(name, text, type) {
  const url = URL.createObjectURL(new Blob([text], { type }));
  h("a", { href: url, download: name }).click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
const fileName = (s) => s.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "") || "scene";

// ------------------------------------------------------------ persistence

function remember() {
  const turns = app.turns.slice(-12);
  const data = { key: app.key, scene: app.scene, turns, active: app.active - (app.turns.length - turns.length), provider: $("provider").value };
  try {
    localStorage.setItem(STORE, JSON.stringify(data));
  } catch {
    try { localStorage.setItem(STORE, JSON.stringify({ ...data, turns: [], active: -1 })); } catch { /* storage is off */ }
  }
}

function recall() {
  try { return JSON.parse(localStorage.getItem(STORE)); } catch { return null; }
}

// ------------------------------------------------------------------ scene

const savedScene = () => app.scenes.find((s) => s.key === app.key)?.scene;
const isDirty = () => !same(app.scene, savedScene());

async function refreshLibrary() {
  app.scenes = (await api("/api/scenes")).scenes;
}

function openScene(scene, key, { keepTurns = false } = {}) {
  app.scene = clone(scene);
  app.key = key;
  app.undo = [];
  app.selection = null;
  if (!keepTurns) { app.turns = []; app.active = -1; }
  view.selection = null;
  view.setScene(app.scene, { fit: true });
  renderAll();
}

/** Change the working copy. Edits that belong together (a drag) share one undo step. */
function edit(change, { undo = true } = {}) {
  const before = clone(app.scene);
  change(app.scene);
  if (same(before, app.scene)) return;
  if (undo) pushUndo(before);
  sceneChanged();
}

function pushUndo(scene) {
  app.undo.push({ scene, key: app.key });
  if (app.undo.length > 100) app.undo.shift();
}

function undo() {
  const last = app.undo.pop();
  if (!last) return;
  const switched = last.key !== app.key;
  app.scene = last.scene;
  app.key = last.key;
  if (app.selection?.kind === "obstacle" && !last.scene.obstacles.some((o) => o.id === app.selection.id)) select(null);
  if (switched) view.setScene(app.scene, { fit: true });
  sceneChanged();
}

function sceneChanged() {
  view.setScene(app.scene);
  renderScene();
  renderHeader();
  checkScene();
  renderStale();
  remember();
}

let checkTimer = 0, checkRun = 0;
function checkScene() {
  clearTimeout(checkTimer);
  const run = ++checkRun;
  checkTimer = setTimeout(async () => {
    let text = "";
    try {
      const report = await api("/api/check", { scene: app.scene });
      if (report.proven_infeasible) text = report.reason;
    } catch (e) {
      text = e.message;
    }
    if (run !== checkRun) return;
    $("problem").textContent = text;
    $("problem").hidden = !text;
  }, 250);
}

function select(target) {
  app.selection = target;
  view.selection = target;
  view.draw();
  renderObstacles();
  if (target?.kind === "obstacle") document.querySelector("#obstacles .open")?.scrollIntoView({ block: "nearest" });
}

/** A number field that commits valid values on change and flags the rest. */
function numberField(label, get, set, { min = null } = {}) {
  const input = h("input", { type: "number", step: "any", value: trim(get(), 3), "aria-label": label });
  const value = () => (input.value.trim() === "" ? NaN : Number(input.value));
  const ok = () => Number.isFinite(value()) && (min === null || value() >= min);
  input.addEventListener("input", () => input.classList.toggle("bad", !ok()));
  input.addEventListener("change", () => {
    if (ok()) edit((s) => set(s, value()));
    else { input.value = trim(get(), 3); input.classList.remove("bad"); }
  });
  return input;
}

function renderForm() {
  const s = app.scene, focus = document.activeElement?.getAttribute?.("aria-label");
  const pointRow = (label, key) => h("div", { class: "row" }, h("span", {}, label), [0, 1, 2].map((k) =>
    numberField(`${label} ${"xyz"[k]}`, () => app.scene[key][k], (sc, v) => { sc[key][k] = v; })));
  const limitRow = (label, key, min) => h("div", { class: "row" }, h("span", {}, label),
    numberField(label, () => app.scene[key], (sc, v) => { sc[key] = v; }, { min }), h("span", { class: "unit" }, "m"));
  const cornerRow = (label, side) => h("div", { class: "row" }, h("span", {}, label), [0, 1, 2].map((k) =>
    numberField(`${label} ${"xyz"[k]}`, () => app.scene.bounds[side][k], (sc, v) => {
      if (side === "min" ? v < sc.bounds.max[k] : v > sc.bounds.min[k]) sc.bounds[side][k] = v;
      else toast("The far corner must stay beyond the near corner.");
    })));
  $("scene-form").replaceChildren(
    h("div", { class: "row head" }, h("span"), h("span", {}, "x"), h("span", {}, "y"), h("span", {}, "z")),
    pointRow("Start", "start"), pointRow("Goal", "goal"),
    cornerRow("Near corner", "min"), cornerRow("Far corner", "max"),
    h("div", { class: "row gap" }, h("span", {}, "Altitude limit"), limitRow("Altitude limit", "max_altitude").children[1], h("span", { class: "unit" }, "m")),
    limitRow("Distance limit", "max_distance", 0.001), limitRow("Clearance", "clearance", 0),
  );
  if (focus) $("scene-form").querySelector(`[aria-label="${CSS.escape(focus)}"]`)?.focus();
  s.preference ||= "shortest";
}

function renderObstacles() {
  const list = app.scene.obstacles, open = app.selection?.kind === "obstacle" ? app.selection.id : null;
  $("obstacle-count").textContent = list.length || "";
  const items = list.map((o) => {
    const find = (s) => s.obstacles.find((b) => b.id === o.id);
    const size = [0, 1, 2].map((k) => trim(o.max[k] - o.min[k], 1)).join(" × ");
    const head = h("button", { type: "button", "aria-expanded": String(o.id === open), onclick: () => select(o.id === open ? null : { kind: "obstacle", id: o.id }) },
      h("span", {}, o.id), h("span", {}, `${size} m`));
    if (o.id !== open) return h("li", {}, head);
    const name = h("input", { value: o.id, maxLength: 40, "aria-label": "Name" });
    name.addEventListener("change", () => {
      const id = name.value.trim();
      if (!id || (id !== o.id && app.scene.obstacles.some((b) => b.id === id))) {
        toast(id ? `There is already an obstacle called ${id}.` : "An obstacle needs a name.");
        name.value = o.id;
        return;
      }
      app.selection = view.selection = { kind: "obstacle", id };
      edit((s) => { find(s).id = id; });
    });
    return h("li", { class: "open" }, head, h("div", { class: "edit" },
      name,
      h("div", { class: "row head" }, h("span"), h("span", {}, "x"), h("span", {}, "y"), h("span", {}, "z")),
      h("div", { class: "row" }, h("span", {}, "Corner"), [0, 1, 2].map((k) => numberField(`${o.id} corner ${"xyz"[k]}`, () => o.min[k], (s, v) => {
        const b = find(s); b.max[k] = round(b.max[k] + v - b.min[k]); b.min[k] = v;
      }))),
      h("div", { class: "row" }, h("span", {}, "Size"), [0, 1, 2].map((k) => numberField(`${o.id} size ${"xyz"[k]}`, () => round(o.max[k] - o.min[k]), (s, v) => {
        const b = find(s); b.max[k] = round(b.min[k] + v);
      }, { min: 0 }))),
      h("div", { class: "buttons" },
        h("button", { type: "button", class: "quiet", onclick: () => addObstacle(o) }, "Duplicate"),
        h("button", { type: "button", class: "quiet danger", onclick: () => removeObstacle(o.id) }, "Remove"))));
  });
  $("obstacles").replaceChildren(...items);
  if (!list.length) $("obstacles").append(h("li", { class: "empty" }, "None yet. Add a box for every building or object to avoid."));
}
const round = (v) => +v.toFixed(4);

function addObstacle(source = null) {
  const { min, max } = app.scene.bounds, span = [0, 1, 2].map((k) => max[k] - min[k]);
  let id, n = 1;
  do { id = source ? `${source.id} ${++n}` : `Obstacle ${n++}`; } while (app.scene.obstacles.some((o) => o.id === id));
  const box = source
    ? { id, min: source.min.map((v, k) => round(v + (k < 2 ? span[k] * 0.05 : 0))), max: source.max.map((v, k) => round(v + (k < 2 ? span[k] * 0.05 : 0))) }
    : { id, min: [0, 1, 2].map((k) => (k < 2 ? round(min[k] + span[k] * 0.45) : min[2])), max: [0, 1, 2].map((k) => round(min[k] + span[k] * (k < 2 ? 0.55 : 0.4))) };
  edit((s) => s.obstacles.push(box));
  select({ kind: "obstacle", id });
}

function removeObstacle(id) {
  app.selection = view.selection = null;
  edit((s) => { s.obstacles = s.obstacles.filter((o) => o.id !== id); });
}

function renderScene() {
  renderForm();
  renderObstacles();
}

/** Dragging in the 3D view. Positions snap to a step that suits the scene. */
let beforeDrag = null;
function onDrag(target, pos, phase) {
  if (phase === "end") {
    if (beforeDrag && !same(beforeDrag, app.scene)) pushUndo(beforeDrag);
    beforeDrag = null;
    sceneChanged();
    return;
  }
  if (phase === "start") { beforeDrag = clone(app.scene); app.selection = view.selection = target; }
  const { min, max } = app.scene.bounds, step = view.size > 60 ? 0.5 : view.size > 20 ? 0.25 : 0.1;
  const snap = (v, k, room = 0) => round(Math.min(Math.max(Math.round(v / step) * step, min[k]), max[k] - room));
  if (target.kind === "obstacle") {
    const o = app.scene.obstacles.find((b) => b.id === target.id);
    for (const k of [0, 1]) {
      const size = o.max[k] - o.min[k];
      o.min[k] = snap(pos[k], k, size);
      o.max[k] = round(o.min[k] + size);
    }
  } else {
    app.scene[target.kind] = pos.map((v, k) => snap(v, k));
  }
  view.draw();
  if (target.kind === "obstacle" && view.zones.length) view.rebuild();
}

// ----------------------------------------------------------------- header

function renderHeader() {
  const select = $("scene-select");
  const options = app.scenes.map((s) => h("option", { value: s.key }, s.key === app.key ? app.scene.id : s.scene.id));
  if (app.key === null) options.unshift(h("option", { value: "" }, app.scene.id));
  select.replaceChildren(...options);
  select.value = app.key ?? "";
  const dirty = isDirty();
  $("dirty").hidden = !dirty;
  $("dirty").textContent = app.key === null ? "Not saved" : "Edited";
  $("save").disabled = !dirty;
  $("undo").disabled = !app.undo.length;
  document.querySelector('[data-do="revert"]').disabled = !dirty || app.key === null;
  document.title = `${app.scene.id} – NavAgent`;
}

async function save(scene = app.scene, replaces = app.key) {
  const before = clone(app.scene);
  const entry = await api("/api/scenes", { scene, ...(replaces && { replaces }) });
  await refreshLibrary();
  app.undo = app.undo.filter((u) => u.key === null || app.scenes.some((s) => s.key === u.key)); // a renamed scene has a new key
  app.scene = same(before, app.scene) ? clone(entry.scene) : { ...app.scene, id: entry.scene.id }; // keep edits made meanwhile
  app.key = entry.key;
  sceneChanged();
  toast(`Saved ${entry.scene.id}.`);
}

/** Ask before throwing away unsaved edits. */
const mayLeave = async () => !isDirty() || (await ask(`Discard the unsaved changes to ${app.scene.id}?`, { ok: "Discard" })) !== null;

async function nameScene(question, value) {
  const current = value;
  for (;;) {
    const id = await ask(question, { value, ok: "Save" });
    if (!id) return null;
    if (id === current || !app.scenes.some((s) => fileName(s.scene.id) === fileName(id))) return id;
    toast(`There is already a scene called ${id}.`);
    value = id;
  }
}

const MENU = {
  async new() {
    if (!(await mayLeave())) return;
    const id = await nameScene("Name the new scene", "New scene");
    if (!id) return;
    openScene({ id, bounds: { min: [0, 0, 0], max: [100, 80, 40] }, start: [5, 40, 5], goal: [95, 40, 5], max_altitude: 40, max_distance: 250, clearance: 2, obstacles: [], preference: "shortest" }, null);
    setTab("scene");
  },
  async rename() {
    const id = await nameScene("Rename the scene", app.scene.id);
    if (id && id !== app.scene.id) await save({ ...app.scene, id });
  },
  async copy() {
    const id = await nameScene("Name the copy", `${app.scene.id} copy`);
    if (id) await save({ ...app.scene, id }, null);
  },
  revert() {
    const saved = savedScene();
    if (saved) edit((s) => { Object.assign(s, clone(saved)); });
  },
  async import() { if (await mayLeave()) $("file").click(); },
  export() { download(`${fileName(app.scene.id)}.json`, JSON.stringify(app.scene, null, 2) + "\n", "application/json"); },
  async delete() {
    if (app.key === null) return openScene(app.scenes[0].scene, app.scenes[0].key);
    if (app.scenes.length < 2) return toast("This is the only scene, so it stays.");
    if (!(await ask(`Delete ${app.scene.id} for good? Export it first if you may need it again.`, { ok: "Delete" }))) return;
    await api(`/api/scenes/${encodeURIComponent(app.key)}`, null, "DELETE");
    await refreshLibrary();
    openScene(app.scenes[0].scene, app.scenes[0].key);
  },
};

async function importFile(file) {
  let scene;
  try { scene = JSON.parse(await file.text()); } catch { throw new Error(`${file.name} is not a JSON file.`); }
  await api("/api/check", { scene }); // rejects files that are not scenes, with the reason
  scene = { preference: "shortest", ...scene, id: String(scene.id) };
  openScene(scene, null);
  toast(`Imported ${scene.id}. Save it to keep it in your library.`);
}

// --------------------------------------------------------------- planning

const CHANGE_LABELS = { max_altitude: "Altitude limit", max_distance: "Distance limit", clearance: "Clearance", start: "Start", goal: "Goal" };

function changeText(c) {
  if (c.field === "obstacles") return `Obstacles ${c.source}`;
  if (c.field === "scene") return `Scene: ${c.to}`;
  if (c.field === "preference") return c.to === "clearance" ? "Ranked by clearance" : "Ranked by length";
  return `${CHANGE_LABELS[c.field]} ${Array.isArray(c.to) ? `(${c.to.map((v) => trim(v)).join(", ")})` : `${trim(c.from)} → ${trim(c.to)} m`}`;
}

function stepText(e) {
  switch (e.event) {
    case "llm_response": return e.thought || null;
    case "llm_retry": return `The model did not answer (${e.error}). Trying again.`;
    case "feasibility": return e.proven_infeasible ? "Proved that no route can exist." : e.tight_passages ? `Found a tight passage between ${e.tight_passages.map((p) => p.between.join(" and ")).join("; ")}.` : "No proof against a route.";
    case "validation": return e.valid ? `Route ${e.candidate} is valid: ${trim(e.length_m)} m, clearance ${clearanceText(e.min_clearance_m)}.` : `Route ${e.candidate} rejected: ${e.failed_checks.map((c) => c.replaceAll("_", " ")).join(", ")}.`;
    case "tool_retry": return `${e.tool.replaceAll("_", " ")} failed and is being retried.`;
    case "tool_failure": return `${e.tool.replaceAll("_", " ")} failed: ${e.error}`;
    default: return null;
  }
}

async function send(request) {
  if (app.busy || !request.trim()) return;
  const turn = { request: request.trim(), steps: [], result: null, session: null, scene: null };
  const session = app.turns[app.active]?.session ?? app.turns.findLast((t) => t.session)?.session ?? null;
  app.turns.push(turn);
  app.active = app.turns.length - 1;
  app.route = 0;
  app.busy = new AbortController();
  const asked = clone(app.scene);
  renderTurns();
  renderRoutes();
  try {
    const res = await fetch("/api/plan", {
      method: "POST", headers: { "Content-Type": "application/json" }, signal: app.busy.signal,
      body: JSON.stringify({ request: turn.request, scene: asked, session, provider: $("provider").value }),
    });
    if (!res.ok) throw new Error((await res.json()).error);
    await readLines(res.body, (msg) => {
      if (msg.type === "result") { turn.result = msg.result; turn.session = msg.session; return; }
      const text = stepText(msg);
      if (text) { turn.steps.push(text); showProgress(text); }
    });
    if (!turn.result) throw new Error("The connection was lost before the answer arrived. Try again.");
  } catch (e) {
    if (e.name === "AbortError") {
      app.turns.splice(app.turns.indexOf(turn), 1);
      app.active = app.turns.length - 1;
      $("request").value ||= turn.request;
    } else {
      turn.failure = e instanceof TypeError ? "NavAgent is not running. Start it again and retry." : e.message;
    }
  }
  app.busy = null;
  if (turn.session) {
    turn.scene = { id: turn.session.scene_id, ...turn.session.constraints };
    // the request may have changed the scene; edits made while waiting are kept instead
    if (same(asked, app.scene)) adoptScene(turn.scene);
  }
  renderTurns();
  renderRoutes();
  remember();
}

async function readLines(stream, onMessage) {
  const reader = stream.pipeThrough(new TextDecoderStream()).getReader();
  let rest = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) return;
    const lines = (rest + value).split("\n");
    rest = lines.pop();
    for (const line of lines) if (line) onMessage(JSON.parse(line));
  }
}

/** Put the scene of an answer on screen as one undoable step. */
function adoptScene(scene) {
  if (same(scene, app.scene)) return;
  const switched = scene.id !== app.scene.id;
  const entry = switched && app.scenes.find((s) => s.scene.id === scene.id);
  pushUndo(clone(app.scene));
  if (switched) app.key = entry?.key ?? null;
  app.scene = clone(scene);
  if (app.selection?.kind === "obstacle" && !scene.obstacles.some((o) => o.id === app.selection.id)) app.selection = view.selection = null;
  view.setScene(app.scene, { fit: switched });
  renderScene();
  renderHeader();
  checkScene();
}

function showTurn(i, route = 0) {
  app.active = i;
  app.route = route;
  if (app.turns[i].scene) adoptScene(app.turns[i].scene);
  renderTurns({ scroll: false });
  renderRoutes();
  remember();
}

// ---------------------------------------------------------- plan rendering

function showProgress(text) {
  const el = document.querySelector(".progress");
  if (el) el.textContent = text;
}

/** Were the routes on screen planned for the scene on screen? The ranking preference does not matter. */
function routesAreStale() {
  const t = app.turns[app.active];
  if (!t?.scene) return false;
  const geometry = ({ preference, id, ...rest }) => rest;
  return !same(geometry(t.scene), geometry(app.scene));
}

function renderStale() {
  const el = $("stale");
  if (el) el.hidden = !routesAreStale();
}

function renderTurns({ scroll = true } = {}) {
  const box = $("turns");
  if (!app.turns.length) {
    box.replaceChildren(h("p", { class: "empty" }, "Say what you need, for example which limits apply and whether the shortest or the safest route matters more. Each request builds on the one before."));
  } else {
    box.replaceChildren(...app.turns.map(renderTurn));
  }
  if (scroll && box.lastElementChild) box.scrollTop = box.lastElementChild.offsetTop - box.offsetTop - 10;
  $("send").textContent = app.busy ? "Stop" : "Plan";
  $("clear").hidden = !app.turns.length;
  renderSuggestions();
}

function renderTurn(turn, i) {
  const r = turn.result, active = i === app.active;
  const parts = [h("p", { class: "request" }, turn.request)];
  if (turn.failure) parts.push(h("p", { class: "answer bad" }, turn.failure));
  else if (!r) parts.push(h("p", { class: "progress" }, turn.steps.at(-1) || "Reading the request."));
  if (r) {
    if (r.constraint_changes?.length) parts.push(h("ul", { class: "changes" }, r.constraint_changes.map((c) => h("li", {}, changeText(c)))));
    for (const n of r.notes || []) parts.push(h("p", { class: "note" }, n));
    parts.push(h("p", { class: r.status === "error" ? "answer bad" : "answer" }, headline(r)));
    if (r.routes.length) {
      if (active) parts.push(h("p", { class: "note", id: "stale", hidden: !routesAreStale() }, "The scene changed after these routes were planned. ",
        h("button", { type: "button", onclick: () => send("Find the routes again.") }, "Plan again")));
      parts.push(h("div", { class: "routes" }, r.routes.map((route, k) => h("button", {
        type: "button", class: `route c${k}`, "aria-pressed": String(active && k === app.route), onclick: () => (active ? selectRoute(k) : showTurn(i, k)),
      }, h("i"), h("b", {}, k === 0 ? "Recommended" : `Alternative ${k}`), h("span", {}, `${trim(route.length_m, 1)} m`),
      h("span", { title: "Smallest distance to any obstacle" }, `↔ ${clearanceText(route.min_clearance_m)}`), h("small", {}, route.passes)))));
    }
    if (active && r.routes.length) {
      parts.push(h("div", { class: "actions" },
        h("button", { type: "button", class: "quiet", onclick: copyWaypoints }, "Copy waypoints"),
        h("button", { type: "button", class: "quiet", onclick: exportCsv }, "Export CSV"),
        h("button", { type: "button", class: "quiet", onclick: () => download(`${fileName(r.scene_id)}-plan.json`, JSON.stringify(r, null, 2) + "\n", "application/json") }, "Export JSON")));
    }
    const how = [...turn.steps, `${plural(r.attempts, "planning attempt")} in ${r.agent.duration_s} s${r.agent.llm_model ? ` with ${r.agent.llm_model}` : ""}.`];
    parts.push(h("details", {}, h("summary", {}, "How it was planned"), h("ol", {}, how.map((s) => h("li", {}, s)))));
    if (!active && turn.scene) parts.push(h("div", { class: "actions" }, h("button", { type: "button", class: "quiet", onclick: () => showTurn(i) }, "Go back to this plan")));
  }
  return h("article", { class: active ? "turn" : "turn past" }, parts);
}

function headline(r) {
  if (r.status === "error") return r.error.message;
  if (r.status === "infeasible" || r.status === "not_found") return r.shortfall.reason;
  const [a, b] = r.routes, by = r.preference === "clearance" ? "safest" : "shortest";
  let text = b ? `${plural(r.routes.length, "distinct route")}. The ${by} is recommended` : "One route found";
  if (b && r.preference === "shortest") text += `, ${trim(b.length_m - a.length_m, 2)} m shorter than the next`;
  return `${text}.${r.status === "partial" ? ` ${r.shortfall.reason.split("; ").at(-1).replace(/^./, (c) => c.toUpperCase())}` : ""}`;
}

function renderSuggestions() {
  const s = app.scene;
  const top = Math.max(s.start[2], s.goal[2]), cap = Math.round(top + (Math.min(s.max_altitude, s.bounds.max[2]) - top) * 0.4);
  const ideas = [
    app.turns.length ? null : DEFAULT_REQUEST,
    s.preference === "clearance" ? "Find the shortest route" : "Find the safest route",
    cap > top && cap < s.max_altitude ? `Limit altitude to ${cap} m` : null,
    `Keep ${trim(s.clearance ? s.clearance * 1.5 : 1, 1)} m clearance`,
  ].filter(Boolean);
  $("suggestions").replaceChildren(...ideas.slice(0, 3).map((t) => h("button", { type: "button", disabled: !!app.busy, onclick: () => send(t) }, t)));
}

function renderRoutes() {
  const routes = app.turns[app.active]?.result?.routes ?? [];
  view.setRoutes(routes, app.route);
  stopFlight();
  $("player").hidden = !routes.length;
  $("scrub").value = 0;
  if (routes.length) showPosition(0, false);
}

function selectRoute(k) {
  app.route = k;
  document.querySelectorAll(".turn:not(.past) .route").forEach((el, i) => el.setAttribute("aria-pressed", String(i === k)));
  renderRoutes();
}

const currentRoute = () => app.turns[app.active].result.routes[app.route];

async function copyWaypoints() {
  const text = currentRoute().waypoints.map((p) => p.map((v) => trim(v, 4)).join(", ")).join("\n");
  try { await navigator.clipboard.writeText(text); toast("Waypoints copied."); } catch { toast("The browser blocked copying. Use Export CSV instead."); }
}

function exportCsv() {
  const r = currentRoute();
  const rows = r.waypoints.map((p, i) => [i + 1, ...p.map((v) => trim(v, 4))].join(","));
  download(`${fileName(app.scene.id)}-${r.id.toLowerCase()}.csv`, ["waypoint,x_m,y_m,z_m", ...rows].join("\r\n") + "\r\n", "text/csv");
}

// ------------------------------------------------------------ flying along

let flight = 0;
function showPosition(share, drone = true) {
  const route = currentRoute(), s = share * route.length_m, p = along(route.waypoints, s);
  const scene = app.turns[app.active].scene ?? app.scene;
  const near = Math.min(OPEN, ...scene.obstacles.map((o) => pointBoxDistance(p, o)));
  $("p-dist").textContent = `${s.toFixed(1)} m`;
  $("p-alt").textContent = `${p[2].toFixed(1)} m`;
  $("p-clr").textContent = near >= OPEN ? "open" : `${near.toFixed(1)} m`;
  view.drone = drone ? p : null;
  view.draw();
}

function stopFlight() {
  cancelAnimationFrame(flight);
  flight = 0;
  view.drone = null;
  $("play").textContent = "Fly";
}

function fly() {
  if (flight) { cancelAnimationFrame(flight); flight = 0; $("play").textContent = "Fly"; return; }
  const bar = $("scrub");
  let at = bar.value >= 1000 ? 0 : bar.value / 1000, last = performance.now();
  $("play").textContent = "Pause";
  const tick = (now) => {
    at = Math.min(1, at + (now - last) / 9000);
    last = now;
    bar.value = at * 1000;
    showPosition(at);
    if (at < 1) flight = requestAnimationFrame(tick);
    else { flight = 0; $("play").textContent = "Fly"; }
  };
  flight = requestAnimationFrame(tick);
}

// ------------------------------------------------------------------ setup

function renderAll() {
  renderHeader();
  renderScene();
  renderTurns();
  renderRoutes();
  checkScene();
  remember();
}

function setTab(tab) {
  document.body.dataset.tab = tab;
  document.querySelectorAll(".tabs button").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.tab === tab)));
}

function toggleMenu(open) {
  $("menu").hidden = !open;
  $("menu-button").setAttribute("aria-expanded", String(open));
}

function bind() {
  const guarded = (fn) => async (...args) => { try { await fn(...args); } catch (e) { toast(e.message); } };
  // Actions that open, save or delete scenes run one at a time: each one relies on which scene is current.
  let working = false;
  const exclusive = (fn) => guarded(async (...args) => {
    if (working) return renderHeader();
    working = true;
    try { await fn(...args); } finally { working = false; }
  });

  $("composer").addEventListener("submit", (e) => {
    e.preventDefault();
    if (app.busy) return app.busy.abort();
    const text = $("request").value;
    if (!text.trim()) return $("request").focus();
    $("request").value = "";
    send(text);
  });
  $("request").addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); if (!app.busy) $("composer").requestSubmit(); }
  });
  $("clear").addEventListener("click", () => {
    app.busy?.abort();
    app.turns = [];
    app.active = -1;
    renderTurns();
    renderRoutes();
    remember();
  });

  $("scene-select").addEventListener("change", exclusive(async (e) => {
    const entry = app.scenes.find((s) => s.key === e.target.value);
    if (entry && (await mayLeave())) { app.busy?.abort(); openScene(entry.scene, entry.key); } else renderHeader();
  }));
  $("save").addEventListener("click", exclusive(() => save()));
  $("undo").addEventListener("click", undo);
  $("add-obstacle").addEventListener("click", () => addObstacle());
  $("scene-form").addEventListener("submit", (e) => e.preventDefault());
  $("menu-button").addEventListener("click", () => toggleMenu($("menu").hidden));
  $("menu").addEventListener("click", exclusive(async (e) => {
    const action = e.target.dataset.do;
    if (action) { toggleMenu(false); await MENU[action](); }
  }));
  $("file").addEventListener("change", exclusive(async (e) => {
    const [file] = e.target.files;
    e.target.value = "";
    if (file) await importFile(file);
  }));
  $("provider").addEventListener("change", remember);

  document.addEventListener("pointerdown", (e) => { if (!e.target.closest(".menu")) toggleMenu(false); });
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") { toggleMenu(false); if (!$("ask").open) select(null); }
    const typing = e.target.closest("input:not([type=range], [type=checkbox]), textarea, select, dialog");
    if (typing) return;
    if ((e.ctrlKey || e.metaKey) && !e.shiftKey && e.key.toLowerCase() === "z") { e.preventDefault(); undo(); }
    if (e.key === "Delete" && app.selection?.kind === "obstacle") removeObstacle(app.selection.id);
  });
  addEventListener("beforeunload", remember);

  document.querySelectorAll(".tabs button").forEach((b) => b.addEventListener("click", () => setTab(b.dataset.tab)));
  document.querySelectorAll("[data-view]").forEach((b) => b.addEventListener("click", () => view.preset(b.dataset.view)));
  $("show-clearance").addEventListener("change", (e) => { view.showClearance = e.target.checked; view.rebuild(); });
  $("play").addEventListener("click", fly);
  $("scrub").addEventListener("input", (e) => { if (flight) fly(); showPosition(e.target.value / 1000); });
  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => view.readColors());
}

async function start() {
  view = new View3D($("view"), $("labels"), { select, drag: onDrag, route: selectRoute });
  const [status] = await Promise.all([api("/api/status"), refreshLibrary()]);
  $("provider").replaceChildren(...status.providers.map((p) => h("option", { value: p.id, disabled: !!p.setup },
    p.setup ? `${p.label} (${p.setup})` : p.id === "builtin" ? p.label : `${p.label}: ${p.model}`)));
  const usable = (id) => status.providers.some((p) => p.id === id && !p.setup);
  const saved = recall();
  $("provider").value = [saved?.provider, status.provider, "builtin"].find(usable);
  bind();

  const entry = app.scenes.find((s) => s.key === saved?.key);
  if (saved?.scene && (entry || saved.key === null)) {
    app.turns = (saved.turns || []).filter((t) => t.result || t.failure);
    app.active = Math.min(saved.active ?? -1, app.turns.length - 1);
    openScene(saved.scene, saved.key, { keepTurns: true });
  } else if (app.scenes.length) {
    openScene(app.scenes[0].scene, app.scenes[0].key);
    if (!saved && $("provider").value === "builtin") send(DEFAULT_REQUEST); // first visit: show a worked example
  } else {
    openScene({ id: "New scene", bounds: { min: [0, 0, 0], max: [100, 80, 40] }, start: [5, 40, 5], goal: [95, 40, 5], max_altitude: 40, max_distance: 250, clearance: 2, obstacles: [], preference: "shortest" }, null);
  }
}

start().catch((e) => {
  document.querySelector("main").replaceChildren(h("p", { class: "fatal" }, e.message));
});
