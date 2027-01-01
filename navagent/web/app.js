import { View3D, along, pointBoxDistance, stopPoint } from "/view3d.js";

const $ = (id) => document.getElementById(id);
const clone = (v) => JSON.parse(JSON.stringify(v));
const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);
const plural = (n, word) => `${n} ${word}${n === 1 ? "" : "s"}`;
const trim = (v, d = 2) => String(+Number(v).toFixed(d));
const OPEN = 1e6; // clearance reported when there is nothing to keep clear of
const clearanceText = (v) => (v >= OPEN ? "open" : `${trim(v)} m`);
const STORE = "navagent";
const LOOK = "navagent.look"; // theme.js reads it too
const DEFAULT_REQUEST = "Find three routes and recommend the shortest.";

const NEW_SCENE = {
  id: "New scene", bounds: { min: [0, 0, 0], max: [100, 80, 40] }, start: [5, 40, 5], goal: [95, 40, 5],
  max_altitude: 40, max_distance: 500, clearance: 2, obstacles: [], preference: "shortest",
};
/** A scene with every field, in the server's order, so that two scenes can be compared as text. */
function complete(s) {
  return {
    id: String(s.id), bounds: s.bounds, start: s.start, goal: s.goal, max_altitude: s.max_altitude, max_distance: s.max_distance,
    clearance: s.clearance, obstacles: s.obstacles, preference: s.preference ?? "shortest",
    stops: (s.stops ?? []).map((t) => ({ id: String(t.id ?? t.over), ...(t.over != null ? { over: t.over } : { at: t.at }), hover_s: t.hover_s ?? 0 })),
    return_to_start: s.return_to_start ?? false, speed: s.speed ?? 5, battery_min: s.battery_min ?? null, battery_reserve: s.battery_reserve ?? 20,
  };
}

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
  const data = { key: app.key, scene: app.scene, turns, active: app.active - (app.turns.length - turns.length), reader: app.reader };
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
  app.scene = clone(complete(scene));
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
  dropLostSelection();
  if (switched) view.setScene(app.scene, { fit: true });
  sceneChanged();
}

/** Forget a selected obstacle or stop that is no longer in the scene. */
function dropLostSelection() {
  const { kind, id } = app.selection ?? {};
  const list = kind === "obstacle" ? app.scene.obstacles : kind === "stop" ? app.scene.stops : null;
  if (list && !list.some((x) => x.id === id)) app.selection = view.selection = null;
}

function sceneChanged() {
  view.setScene(app.scene);
  renderScene();
  renderHeader();
  checkScene();
  if (!app.busy) renderTurns({ scroll: false }); // times follow the speed
  if (app.turns[app.active]?.result?.routes.length) showPosition($("scrub").value / 1000, !!view.drone);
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
  renderStops();
  renderObstacles();
  document.querySelector(".items .open")?.scrollIntoView({ block: "nearest" });
}

/** A number field that commits valid values on change and flags the rest. */
function numberField(label, get, set, { min = null, max = null, optional = null } = {}) {
  const show = () => (get() === null ? "" : trim(get(), 3));
  const input = h("input", { type: "number", step: "any", value: show(), placeholder: optional ?? "", "aria-label": label });
  const value = () => (input.value.trim() === "" ? (optional && !input.validity.badInput ? null : NaN) : Number(input.value));
  const ok = () => value() === null || (Number.isFinite(value()) && (min === null || value() >= min) && (max === null || value() <= max));
  input.addEventListener("input", () => input.classList.toggle("bad", !ok()));
  input.addEventListener("change", () => {
    if (ok()) edit((s) => set(s, value()));
    else { input.value = show(); input.classList.remove("bad"); }
  });
  return input;
}

function renderForm() {
  const focus = document.activeElement?.getAttribute?.("aria-label");
  const pointRow = (label, key) => h("div", { class: "row" }, h("span", {}, label), [0, 1, 2].map((k) =>
    numberField(`${label} ${"xyz"[k]}`, () => app.scene[key][k], (sc, v) => { sc[key][k] = v; })));
  const limitRow = (label, key, unit, range = {}) => h("div", { class: "row" }, h("span", {}, label),
    numberField(label, () => app.scene[key], (sc, v) => { sc[key] = v; }, range), h("span", { class: "unit" }, unit));
  const head = () => h("div", { class: "row head" }, h("span"), h("span", {}, "x"), h("span", {}, "y"), h("span", {}, "z"));
  const cornerRow = (label, side) => h("div", { class: "row" }, h("span", {}, label), [0, 1, 2].map((k) =>
    numberField(`${label} ${"xyz"[k]}`, () => app.scene.bounds[side][k], (sc, v) => {
      if (side === "min" ? v < sc.bounds.max[k] : v > sc.bounds.min[k]) sc.bounds[side][k] = v;
      else toast("The far corner must stay beyond the near corner.");
    })));
  $("ends-form").replaceChildren(head(), pointRow("Start", "start"), pointRow("Goal", "goal"));
  $("limits-form").replaceChildren(
    limitRow("Altitude", "max_altitude", "m"), limitRow("Distance", "max_distance", "m", { min: 0.001 }),
    limitRow("Clearance", "clearance", "m", { min: 0 }),
    head(), cornerRow("Near corner", "min"), cornerRow("Far corner", "max"),
  );
  $("drone-form").replaceChildren(
    limitRow("Speed", "speed", "m/s", { min: 0.1, max: 100 }),
    limitRow("Battery life", "battery_min", "min", { min: 0.1, optional: "none" }),
    limitRow("Reserve", "battery_reserve", "%", { min: 0, max: 99 }),
  );
  $("return").checked = app.scene.return_to_start;
  if (focus) document.querySelector(`.fields [aria-label="${CSS.escape(focus)}"]`)?.focus();
}

/** One line of the stop or obstacle list, opened when it is selected. */
function listItem(kind, id, label, detail, edit) {
  const open = app.selection?.kind === kind && app.selection.id === id;
  const head = h("button", { type: "button", "aria-expanded": String(open), onclick: () => select(open ? null : { kind, id }) },
    h("span", {}, label), h("span", {}, detail));
  return open ? h("li", { class: "open" }, head, h("div", { class: "edit" }, edit())) : h("li", {}, head);
}

/** A text field that keeps names unique within a list. */
function nameField(kind, list, item, rename) {
  const name = h("input", { value: item.id, maxLength: 40, "aria-label": "Name" });
  name.addEventListener("change", () => {
    const id = name.value.trim();
    if (!id || (id !== item.id && list().some((b) => b.id === id))) {
      toast(id ? `There is already ${kind === "stop" ? "a stop" : "an obstacle"} called ${id}.` : "This needs a name.");
      name.value = item.id;
      return;
    }
    const old = item.id;
    app.selection = view.selection = { kind, id };
    edit((s) => rename(s, old, id));
  });
  return name;
}

function renderStops() {
  const list = app.scene.stops, action = (text, run, props = {}) => h("button", { type: "button", class: "quiet", onclick: run, ...props }, text);
  $("stop-count").textContent = list.length || "";
  $("best-order").hidden = list.length < 2;
  $("stops").replaceChildren(...list.map((stop, i) => {
    const find = (s) => s.stops.find((t) => t.id === stop.id), at = stopPoint(app.scene, stop);
    const move = (by) => edit((s) => { s.stops.splice(i + by, 0, ...s.stops.splice(i, 1)); });
    const detail = stop.over !== undefined ? `above, at ${trim(at[2], 1)} m` : at.map((v) => trim(v, 1)).join(", ");
    return listItem("stop", stop.id, [h("span", { class: "number" }, String(i + 1)), stop.id], detail + (stop.hover_s ? `, ${clock(stop.hover_s)}` : ""), () => [
      nameField("stop", () => app.scene.stops, stop, (s, old, id) => { s.stops.find((t) => t.id === old).id = id; }),
      h("div", { class: "row" }, h("span", {}, "Position"), [0, 1, 2].map((k) => numberField(`${stop.id} ${"xyz"[k]}`, () => round(at[k]), (s, v) => {
        const p = at.map(round); p[k] = v; fixStop(find(s), p);
      }))),
      h("div", { class: "row" }, h("span", {}, "Hover"), numberField(`${stop.id} hover`, () => stop.hover_s, (s, v) => { find(s).hover_s = v; }, { min: 0, max: 3600 }), h("span", { class: "unit" }, "s")),
      h("div", { class: "buttons" },
        action("Earlier", () => move(-1), { disabled: i === 0 }), action("Later", () => move(1), { disabled: i === list.length - 1 }),
        action("Remove", () => { app.selection = view.selection = null; edit((s) => { s.stops.splice(i, 1); }); }, { class: "quiet danger" })),
    ]);
  }));
  if (!list.length) $("stops").append(h("li", { class: "empty" }, "None. Add places to visit between start and goal, in order."));
}

/** Put the stops in the order that makes the flight shortest. */
async function sortStops() {
  const asked = clone(app.scene);
  const button = $("best-order"), text = button.textContent;
  button.disabled = true;
  button.textContent = "Working…"; // a few seconds in a busy scene
  try {
    const { order, saved_m } = await api("/api/order", { scene: asked });
    if (!same(asked, app.scene)) return toast("The scene changed in the meantime. Try again.");
    edit((s) => s.stops.sort((a, b) => order.indexOf(a.id) - order.indexOf(b.id)));
    toast(orderText(saved_m));
  } finally {
    button.disabled = false;
    button.textContent = text;
  }
}
const orderText = (saved) => (saved === 0 ? "The stops were already in the best order" : `Best order for the stops${saved === null ? "" : `, ${trim(saved, 1)} m shorter`}`);

/** Give a stop fixed coordinates; from then on it no longer follows an obstacle. */
function fixStop(stop, p) {
  delete stop.over;
  const hover = stop.hover_s;
  delete stop.hover_s;
  Object.assign(stop, { at: p, hover_s: hover }); // keeps the server's field order
}

const MAX_STOPS = 12;
function addStop(over = null) {
  if (app.scene.stops.length >= MAX_STOPS) return toast(`A mission can have at most ${MAX_STOPS} stops.`);
  const taken = (id) => app.scene.stops.some((s) => s.id === id);
  let id = over ?? "Stop 1";
  for (let n = 2; taken(id); n++) id = `${over ?? "Stop"} ${n}`;
  const a = app.scene.stops.length ? stopPoint(app.scene, app.scene.stops.at(-1)) : app.scene.start, b = app.scene.goal;
  edit((s) => s.stops.push({ id, ...(over !== null ? { over } : { at: a.map((v, k) => round((v + b[k]) / 2)) }), hover_s: 0 }));
  select({ kind: "stop", id });
}

const KINDS = { "": "Block", house: "House", tree: "Tree", pine: "Pine", water: "Water" }; // as in scene.py
function renderObstacles() {
  const list = app.scene.obstacles;
  $("obstacle-count").textContent = list.length || "";
  const items = list.map((o) => {
    const find = (s) => s.obstacles.find((b) => b.id === o.id);
    const size = [0, 1, 2].map((k) => trim(o.max[k] - o.min[k], 1)).join(" × ");
    return listItem("obstacle", o.id, o.id, `${size} m`, () => [
      nameField("obstacle", () => app.scene.obstacles, o, (s, old, id) => {
        s.obstacles.find((b) => b.id === old).id = id;
        for (const t of s.stops) if (t.over === old) { t.over = id; if (t.id === old && !s.stops.some((x) => x.id === id)) t.id = id; }
      }),
      h("div", { class: "row head" }, h("span"), h("span", {}, "x"), h("span", {}, "y"), h("span", {}, "z")),
      h("div", { class: "row" }, h("span", {}, "Corner"), [0, 1, 2].map((k) => numberField(`${o.id} corner ${"xyz"[k]}`, () => o.min[k], (s, v) => {
        const b = find(s); b.max[k] = round(b.max[k] + v - b.min[k]); b.min[k] = v;
      }))),
      h("div", { class: "row" }, h("span", {}, "Size"), [0, 1, 2].map((k) => numberField(`${o.id} size ${"xyz"[k]}`, () => round(o.max[k] - o.min[k]), (s, v) => {
        const b = find(s); b.max[k] = round(b.min[k] + v);
      }, { min: 0 }))),
      h("label", { class: "row" }, h("span", {}, "Type"), h("select", { onchange: (e) => edit((s) => {
        const b = find(s);
        if (e.target.value) b.kind = e.target.value; else delete b.kind;
      }) }, Object.entries(KINDS).map(([value, text]) => h("option", { value, selected: (o.kind ?? "") === value }, text)))),
      h("div", { class: "buttons" },
        h("button", { type: "button", class: "quiet", onclick: () => addStop(o.id) }, "Visit"),
        h("button", { type: "button", class: "quiet", onclick: () => addObstacle(o) }, "Duplicate"),
        h("button", { type: "button", class: "quiet danger", onclick: () => removeObstacle(o.id) }, "Remove")),
    ]);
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
    ? { id, min: source.min.map((v, k) => round(v + (k < 2 ? span[k] * 0.05 : 0))), max: source.max.map((v, k) => round(v + (k < 2 ? span[k] * 0.05 : 0))), ...(source.kind ? { kind: source.kind } : {}) }
    : { id, min: [0, 1, 2].map((k) => (k < 2 ? round(min[k] + span[k] * 0.45) : min[2])), max: [0, 1, 2].map((k) => round(min[k] + span[k] * (k < 2 ? 0.55 : 0.4))) };
  edit((s) => s.obstacles.push(box));
  select({ kind: "obstacle", id });
}

function removeObstacle(id) {
  app.selection = view.selection = null;
  edit((s) => {
    s.obstacles = s.obstacles.filter((o) => o.id !== id);
    s.stops = s.stops.filter((t) => t.over !== id);
  });
}

function renderScene() {
  renderForm();
  renderStops();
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
  } else if (target.kind === "stop") {
    fixStop(app.scene.stops.find((s) => s.id === target.id), pos.map((v, k) => snap(v, k)));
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
    openScene({ ...NEW_SCENE, id }, null);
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
  openScene(scene, null);
  toast(`Imported ${app.scene.id}. Save it to keep it in your library.`);
}

// --------------------------------------------------------------- planning

const CHANGE_LABELS = { max_altitude: "Altitude limit", max_distance: "Distance limit", clearance: "Clearance", start: "Start", goal: "Goal", speed: "Speed", battery_min: "Battery life", battery_reserve: "Battery reserve" };
const CHANGE_UNITS = { speed: "m/s", battery_min: "min", battery_reserve: "%" };

function changeText(c) {
  if (c.field === "obstacles") return `Obstacles ${c.source}`;
  if (c.field === "scene") return `Scene: ${c.to}`;
  if (c.field === "preference") return c.to === "clearance" ? "Ranked by clearance" : "Ranked by length";
  if (c.field === "stops") return c.to.length ? `Stops: ${c.to.join(", ")}` : "No stops";
  if (c.field === "stop_order") return orderText(c.saved_m);
  if (c.field === "return_to_start") return c.to ? "Return to start" : "End at the goal";
  if (c.from === null || CHANGE_UNITS[c.field]) return `${CHANGE_LABELS[c.field]} ${c.from === null ? "" : `${trim(c.from)} → `}${trim(c.to)} ${CHANGE_UNITS[c.field]}`;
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
  const fresh = !!turn.result?.routes.length;
  if (turn.session) {
    turn.scene = complete({ id: turn.session.scene_id, ...turn.session.constraints });
    // the request may have changed the scene; edits made while waiting are kept instead
    if (same(asked, app.scene)) adoptScene(turn.scene);
  }
  renderTurns();
  renderRoutes({ fresh });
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
  dropLostSelection();
  view.setScene(app.scene, { fit: switched });
  renderScene();
  renderHeader();
  checkScene();
}

function showTurn(i, route = 0) {
  app.active = i;
  app.route = route;
  if (app.turns[i].scene) adoptScene(app.turns[i].scene);
  renderTurns();
  renderRoutes();
  remember();
}

// ---------------------------------------------------------- plan rendering

function showProgress(text) {
  const el = document.querySelector(".progress");
  if (el) el.textContent = text;
}

/** Were the routes on screen planned for the scene on screen? What only affects ranking and time does not matter. */
function routesAreStale() {
  const t = app.turns[app.active];
  if (!t?.scene) return false;
  const geometry = ({ preference, id, speed, battery_min, battery_reserve, stops, ...rest }) =>
    ({ ...rest, stops: stops.map((s) => stopPoint({ ...rest }, s)) });
  return !same(geometry(t.scene), geometry(app.scene));
}

function renderTurns({ scroll = true } = {}) {
  const box = $("turns");
  if (!app.turns.length) {
    box.replaceChildren(h("p", { class: "empty" }, "Say where to go and what matters: places to visit, limits, or whether the shortest or the safest route is best. Each request builds on the one before."));
  } else {
    box.replaceChildren(...app.turns.map(renderTurn));
  }
  if (scroll) toActiveTurn();
  $("send").textContent = app.busy ? "Stop" : "Plan";
  $("clear").hidden = !app.turns.length;
  renderSuggestions();
}

/** Scroll the open answer to the top of the list. */
function toActiveTurn() {
  const box = $("turns"), now = box.querySelector(".turn");
  if (now) box.scrollTop = now.offsetTop - box.offsetTop - 10;
}

const shownTurns = new WeakSet(); // only new answers fade in
function renderTurn(turn, i) {
  const r = turn.result, active = i === app.active;
  if (!active) {
    const best = r?.routes[0], text = [h("span", {}, turn.request), h("span", {}, best ? `${trim(best.length_m, 0)} m` : r ? "No route" : "Failed")];
    return turn.scene ? h("button", { type: "button", class: "past", title: "Go back to this plan", onclick: () => showTurn(i) }, text) : h("p", { class: "past" }, text);
  }
  const parts = [h("p", { class: "request" }, turn.request)];
  if (turn.failure) parts.push(h("p", { class: "answer bad" }, turn.failure));
  else if (!r) parts.push(h("p", { class: "progress" }, turn.steps.at(-1) || "Reading the request."));
  if (r) {
    parts.push(h("h2", {}, title(r)), h("p", { class: r.status === "error" ? "answer bad" : "answer" }, headline(r)));
    if (!r.routes.length && r.shortfall && reasons(r).length > 1) {
      const more = reasons(r).slice(1);
      parts.push(h("details", {}, h("summary", {}, plural(more.length, "more reason")), h("ul", {}, more.map((s) => h("li", {}, s)))));
    }
    for (const n of r.notes || []) parts.push(h("p", { class: "note" }, n));
    if (r.routes.length) {
      const scene = turnScene(turn), limit = usableTime(scene), times = r.routes.map((route) => timeline(route, scene).at(-1).t);
      if (times[0] > limit) {
        parts.push(h("p", { class: "note" }, `The recommended route takes ${clock(times[0])}, but the battery allows ${clock(limit)} after the ${trim(scene.battery_reserve)}% reserve. ${times.some((t) => t <= limit) ? "Another route below fits." : "Fly faster, hover less or remove a stop."}`));
      }
      parts.push(h("p", { class: "note", id: "stale", hidden: !routesAreStale() }, "The scene changed after these routes were planned. ",
        h("button", { type: "button", onclick: () => send("Find the routes again.") }, "Plan again")));
      parts.push(h("div", { class: "routes" }, r.routes.map((route, k) => h("button", {
        type: "button", class: "route", "aria-pressed": String(k === app.route), onclick: () => selectRoute(k),
      }, h("i"), h("span", {}, h("b", {}, k === 0 ? "Recommended" : `Alternative ${k}`),
        h("small", {}, `${trim(route.length_m, 1)} m, ${route.min_clearance_m >= OPEN ? "nothing nearby" : `${clearanceText(route.min_clearance_m)} clearance`}`), h("small", { class: "way" }, route.passes)),
      h("span", { title: times[k] > limit ? "Longer than the battery allows" : "Estimated flight time", class: times[k] > limit ? "time over" : "time" }, digital(times[k]))))));
      if (scene.stops.length || scene.return_to_start) {
        parts.push(h("p", { class: "chain" }, ["Start", ...scene.stops.map((s) => s.id), "Goal", ...(scene.return_to_start ? ["Start"] : [])].join(" → ")));
      }
    }
    if (r.constraint_changes?.length) parts.push(h("ul", { class: "changes" }, r.constraint_changes.map((c) => h("li", {}, changeText(c)))));
    if (r.routes.length) {
      parts.push(h("div", { class: "actions" },
        h("button", { type: "button", class: "quiet", onclick: copyWaypoints }, "Copy waypoints"),
        h("button", { type: "button", class: "quiet", onclick: exportCsv }, "Export CSV"),
        h("button", { type: "button", class: "quiet", onclick: () => download(`${fileName(r.scene_id)}-plan.json`, JSON.stringify(r, null, 2) + "\n", "application/json") }, "Export JSON")));
    }
    const how = [...turn.steps, `${plural(r.attempts, "planning attempt")} in ${r.agent.duration_s} s${r.agent.llm_model ? ` with ${r.agent.llm_model}` : ""}.`];
    parts.push(h("details", {}, h("summary", {}, "How it was planned"), h("ol", {}, how.map((s) => h("li", {}, s)))));
  }
  const known = shownTurns.has(r ?? turn);
  shownTurns.add(r ?? turn);
  return h("article", { class: known ? "turn" : "turn new" }, parts);
}

/** The scene a turn's routes belong to: the one on screen while it still matches. */
const turnScene = (turn) => (turn === app.turns[app.active] && !routesAreStale() ? app.scene : turn.scene ?? app.scene);

const title = (r) => ({ error: "That did not work", infeasible: "No route is possible", not_found: "No route found" })[r.status] ?? `${plural(r.routes.length, "route")} found`;

/** Why there is no route, one sentence per problem. */
const reasons = (r) => r.shortfall.reason.replace(/^No valid route can exist because /, "").replace(/\.$/, "").split("; ")
  .map((s) => `${s.replace(/from obstacle /g, "from ").replace(/\d+\.\d+/g, (n) => trim(n)).replace(/^./, (c) => c.toUpperCase())}.`);

function headline(r) {
  if (r.status === "error") return r.error.message;
  if (r.status === "infeasible" || r.status === "not_found") return reasons(r)[0];
  const [a, b] = r.routes, by = r.preference === "clearance" ? "safest" : "shortest";
  if (r.constraints_applied.battery_min && r.routes[0].over_battery === false && r.routes.some((x) => x.over_battery)) return `The ${by} that fits the battery is recommended.`;
  let text = b ? `The ${by} is recommended` : "It is the only route that meets every limit";
  if (b && r.preference === "shortest") text += `, ${trim(b.length_m - a.length_m, 2)} m shorter than the next`;
  return `${text}.${r.status === "partial" ? ` ${r.shortfall.reason.split("; ").at(-1).replace(/^./, (c) => c.toUpperCase())}` : ""}`;
}

function renderSuggestions() {
  const s = app.scene;
  const top = Math.max(s.start[2], s.goal[2], ...s.stops.map((t) => stopPoint(s, t)[2])), cap = Math.round(top + (Math.min(s.max_altitude, s.bounds.max[2]) - top) * 0.4);
  const sorted = app.turns[app.active]?.result?.constraint_changes?.some((c) => c.field === "stop_order");
  const ideas = [
    app.turns.length ? null : DEFAULT_REQUEST,
    s.preference === "clearance" ? "Find the shortest route" : "Find the safest route",
    s.stops.length > 2 && !sorted ? "Visit the stops in the best order" : null,
    s.stops.length ? (s.return_to_start ? null : "Return to start afterwards") : visitIdea(s),
    cap > top && cap < s.max_altitude ? `Limit altitude to ${cap} m` : null,
    `Keep ${trim(s.clearance ? s.clearance * 1.5 : 1, 1)} m clearance`,
  ].filter(Boolean);
  $("suggestions").replaceChildren(...ideas.slice(0, 3).map((t) => h("button", { type: "button", disabled: !!app.busy, onclick: () => send(t) }, t)));
}

/** Suggest visiting the tallest building that still leaves room below the altitude limit. */
function visitIdea(s) {
  const ok = s.obstacles.filter((o) => !["tree", "pine", "water"].includes(o.kind) && stopPoint(s, { over: o.id })[2] <= Math.min(s.max_altitude, s.bounds.max[2]));
  const best = ok.sort((a, b) => b.max[2] - a.max[2])[0];
  return best ? `Visit ${best.id} on the way` : null;
}

function renderRoutes({ fresh = false } = {}) {
  const routes = app.turns[app.active]?.result?.routes ?? [];
  view.setRoutes(routes, app.route);
  if (fresh) view.reveal();
  stopFlight();
  $("player").hidden = !routes.length;
  $("scrub").value = 0;
  if (routes.length) showPosition(0, false);
}

function selectRoute(k) {
  app.route = k;
  document.querySelectorAll(".route").forEach((el, i) => el.setAttribute("aria-pressed", String(i === k)));
  renderRoutes();
}

const currentRoute = () => app.turns[app.active].result.routes[app.route];

async function copyWaypoints() {
  const text = currentRoute().waypoints.map((p) => p.map((v) => trim(v, 4)).join(", ")).join("\n");
  try { await navigator.clipboard.writeText(text); toast("Waypoints copied."); } catch { toast("The browser blocked copying. Use Export CSV instead."); }
}

function exportCsv() {
  const r = currentRoute();
  const stops = new Map([[0, "Start"], ...(r.legs ?? [{ to: "Goal", last_waypoint: r.waypoints.length - 1 }]).map((l) => [l.last_waypoint, l.to])]);
  const cell = (text) => (/[",\n]/.test(text) ? `"${text.replaceAll('"', '""')}"` : /^[=+@-]/.test(text) ? `'${text}` : text); // no formulas
  const rows = r.waypoints.map((p, i) => [i + 1, ...p.map((v) => trim(v, 4)), cell(stops.get(i) ?? "")].join(","));
  download(`${fileName(app.scene.id)}-${r.id.toLowerCase()}.csv`, ["waypoint,x_m,y_m,z_m,stop", ...rows].join("\r\n") + "\r\n", "text/csv");
}

// ------------------------------------------------------------ flying along

const clock = (s) => { const v = Math.round(s); return v < 60 ? `${v} s` : `${Math.floor(v / 60)} min${v % 60 ? ` ${v % 60} s` : ""}`; };
const digital = (s) => { const v = Math.round(s); return `${Math.floor(v / 60)}:${String(v % 60).padStart(2, "0")}`; };
const usableTime = (scene) => (scene.battery_min === null ? Infinity : scene.battery_min * 60 * (1 - scene.battery_reserve / 100));

/** When the drone is where, as [{t: seconds, s: metres}]. The same formulas as flight.py. */
function timeline(route, scene) {
  const w = route.waypoints, n = w.length - 1, hovers = Array(n + 1).fill(0), A = 2, CLIMB = 3; // m/s2, m/s
  for (const leg of route.legs ?? []) hovers[leg.last_waypoint] += scene.stops.find((s) => s.id === leg.to)?.hover_s ?? 0;
  const step = w.slice(1).map((p, i) => p.map((v, k) => v - w[i][k])), len = step.map((d) => Math.hypot(...d));
  const top = step.map((d, i) => (Math.abs(d[2]) > 1e-9 ? Math.min(scene.speed, (CLIMB * len[i]) / Math.abs(d[2])) : scene.speed));
  const at = Array(n + 1).fill(0); // the speed at every waypoint
  for (let i = 1; i < n; i++) {
    const [d, e, l] = [step[i - 1], step[i], len[i - 1] * len[i]], cos = l > 1e-18 ? (d[0] * e[0] + d[1] * e[1] + d[2] * e[2]) / l : 1;
    at[i] = hovers[i] ? 0 : Math.min(top[i - 1], top[i]) * (1 - Math.sqrt(Math.min(1, Math.max(0, (1 - cos) / 2))));
  }
  for (let i = 0; i < n; i++) at[i + 1] = Math.min(at[i + 1], Math.sqrt(at[i] ** 2 + 2 * A * len[i]));
  for (let i = n - 1; i >= 0; i--) at[i] = Math.min(at[i], Math.sqrt(at[i + 1] ** 2 + 2 * A * len[i]));
  let t = 0, s = 0;
  const out = [{ t, s }];
  for (let i = 0; i < n; i++) {
    const [u, v, l] = [at[i], at[i + 1], len[i]];
    if (l > 1e-9) {
      const peak = Math.min(top[i], Math.sqrt((u * u + v * v) / 2 + A * l)), ramps = (2 * peak * peak - u * u - v * v) / (2 * A);
      t += (2 * peak - u - v) / A + Math.max(0, l - ramps) / peak;
      s += l;
    }
    out.push({ t, s });
    if (hovers[i + 1]) out.push({ t: (t += hovers[i + 1]), s });
  }
  return out;
}

let flight = 0;
function showPosition(share, drone = true) {
  const route = currentRoute(), scene = turnScene(app.turns[app.active]), times = timeline(route, scene), total = times.at(-1).t;
  const t = share * total, i = Math.max(1, times.findIndex((k) => k.t >= t)), [a, b] = [times[i - 1], times[i]];
  const s = b.t > a.t ? a.s + ((b.s - a.s) * (t - a.t)) / (b.t - a.t) : b.s, p = along(route.waypoints, s);
  const near = Math.min(OPEN, ...scene.obstacles.map((o) => pointBoxDistance(p, o)));
  $("p-dist").textContent = `${s.toFixed(1)} m`;
  $("p-time").textContent = `${digital(t)} / ${digital(total)}`;
  $("p-alt").textContent = `${p[2].toFixed(1)} m`;
  $("p-clr").textContent = near >= OPEN ? "open" : `${near.toFixed(1)} m`;
  $("scrub").style.setProperty("--at", `${share * 100}%`);
  const step = view.size * 0.004, ahead = along(route.waypoints, s + step), behind = along(route.waypoints, Math.max(0, s - step));
  if (Math.hypot(ahead[0] - behind[0], ahead[1] - behind[1]) > step * 0.1) view.heading = Math.atan2(ahead[1] - behind[1], ahead[0] - behind[0]);
  view.drone = drone ? p : null;
  view.draw();
}

function stopFlight() {
  cancelAnimationFrame(flight);
  flight = 0;
  view.drone = null;
  setFlying(false);
  view.release();
}

function setFlying(on) {
  $("play").classList.toggle("flying", on);
  $("play").setAttribute("aria-label", on ? "Pause" : "Fly the route");
}

function setFollow(on) {
  $("follow").setAttribute("aria-pressed", String(on));
  if (!on) view.release();
}

/** Long flights play faster than real time. */
const clampTime = (seconds) => Math.min(Math.max(seconds, 6), 20) * 1000;

function fly() {
  if (flight) { cancelAnimationFrame(flight); flight = 0; setFlying(false); return; }
  const bar = $("scrub");
  let at = bar.value >= 1000 ? 0 : bar.value / 1000, last = performance.now();
  setFlying(true);
  const length = clampTime(timeline(currentRoute(), turnScene(app.turns[app.active])).at(-1).t);
  const tick = (now) => {
    at = Math.min(1, at + (now - last) / length);
    const passed = now - last;
    last = now;
    bar.value = at * 1000;
    showPosition(at);
    if ($("follow").getAttribute("aria-pressed") === "true") view.chase(passed);
    if (at < 1) flight = requestAnimationFrame(tick);
    else { flight = 0; setFlying(false); view.release(); }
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
  if (tab === "plan" && app.selection) select(null);
  document.querySelectorAll(".tabs button").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.tab === tab)));
  if (tab === "plan") toActiveTurn();
  view.showLimits = tab === "scene"; // the bounds and altitude limit matter while editing
  view.draw();
}

function toggleMenu(open) {
  const menu = $("menu");
  menu.hidden = !open;
  if (open) menu.style.maxHeight = `${innerHeight - menu.getBoundingClientRect().top - 8}px`; // small screens scroll it
  $("menu-button").setAttribute("aria-expanded", String(open));
}

/** "light", "dark", or "auto" to follow the system. */
function setLook(look) {
  const root = document.documentElement;
  root.classList.add("switching"); // everything changes at once instead of fading piece by piece
  if (look === "auto") delete root.dataset.theme; else root.dataset.theme = look;
  try { localStorage.setItem(LOOK, look); } catch { /* storage is off */ }
  showLook();
  view.readColors();
  requestAnimationFrame(() => root.classList.remove("switching"));
}

function showLook() {
  const look = document.documentElement.dataset.theme ?? "auto";
  document.querySelectorAll("[data-look]").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.look === look)));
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
  for (const id of ["ends-form", "limits-form", "drone-form"]) $(id).addEventListener("submit", (e) => e.preventDefault());
  $("add-stop").addEventListener("click", () => addStop());
  $("best-order").addEventListener("click", guarded(sortStops));
  $("return").addEventListener("change", (e) => edit((s) => { s.return_to_start = e.target.checked; }));
  $("menu-button").addEventListener("click", () => toggleMenu($("menu").hidden));
  $("menu").addEventListener("click", exclusive(async (e) => {
    const action = e.target.dataset.do;
    if (action) { toggleMenu(false); await MENU[action](); }
  }));
  document.querySelectorAll("[data-look]").forEach((b) => b.addEventListener("click", () => setLook(b.dataset.look)));
  showLook();
  $("file").addEventListener("change", exclusive(async (e) => {
    const [file] = e.target.files;
    e.target.value = "";
    if (file) await importFile(file);
  }));
  $("provider").addEventListener("change", (e) => { app.reader = e.target.value; remember(); });

  document.addEventListener("pointerdown", (e) => { if (!e.target.closest(".menu")) toggleMenu(false); });
  addEventListener("resize", () => toggleMenu(!$("menu").hidden)); // an open menu keeps fitting the window
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") { toggleMenu(false); if (!$("ask").open) select(null); }
    const typing = e.target.closest("input:not([type=range], [type=checkbox]), textarea, select, dialog");
    if (typing) return;
    if ((e.ctrlKey || e.metaKey) && !e.shiftKey && e.key.toLowerCase() === "z") { e.preventDefault(); undo(); }
    if (e.key === "Delete" && app.selection?.kind === "obstacle") removeObstacle(app.selection.id);
  });
  addEventListener("beforeunload", remember);

  document.querySelectorAll(".tabs button").forEach((b) => b.addEventListener("click", () => setTab(b.dataset.tab)));
  document.querySelectorAll("[data-view]").forEach((b) => b.addEventListener("click", () => view.preset(b.dataset.view, { glide: true })));
  $("show-clearance").addEventListener("change", (e) => { view.showClearance = e.target.checked; view.rebuild(); });
  $("play").addEventListener("click", fly);
  $("scrub").addEventListener("input", (e) => { if (flight) fly(); showPosition(e.target.value / 1000); });
  $("follow").addEventListener("click", () => setFollow($("follow").getAttribute("aria-pressed") !== "true"));
  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => view.readColors());
}

async function start() {
  const pick = (target) => { if (target?.id !== undefined) setTab("scene"); select(target); };
  view = new View3D($("view"), $("labels"), $("room"), { select: pick, drag: onDrag, route: selectRoute, moved: () => { if (flight) setFollow(false); } });
  const [status] = await Promise.all([api("/api/status"), refreshLibrary()]);
  $("provider").replaceChildren(...status.providers.map((p) => h("option", { value: p.id, disabled: !!p.setup },
    p.setup ? `${p.label} (${p.setup})` : p.id === "builtin" ? p.label : `${p.model} (${p.label})`)));
  const usable = (id) => status.providers.some((p) => p.id === id && !p.setup);
  const saved = recall();
  app.reader = saved?.reader; // only what the user picked; otherwise the setting decides
  $("provider").value = [app.reader, status.provider, "builtin"].find(usable);
  const wanted = status.providers.find((p) => p.id === (app.reader ?? status.provider));
  if (wanted?.setup) toast(`${wanted.label} is not ready: ${wanted.setup}. Using the built-in planner.`);
  bind();

  const entry = app.scenes.find((s) => s.key === saved?.key);
  if (saved?.scene && (entry || saved.key === null)) {
    app.turns = (saved.turns || []).filter((t) => t.result || t.failure).map((t) => ({ ...t, scene: t.scene && complete(t.scene) }));
    app.active = Math.min(saved.active ?? -1, app.turns.length - 1);
    openScene(saved.scene, saved.key, { keepTurns: true });
  } else if (app.scenes.length) {
    openScene(app.scenes[0].scene, app.scenes[0].key);
    if (!saved && $("provider").value === "builtin") send(DEFAULT_REQUEST); // first visit: show a worked example
  } else {
    openScene(NEW_SCENE, null);
  }
}

start().catch((e) => {
  document.querySelector("main").replaceChildren(h("p", { class: "fatal" }, e.message));
});
