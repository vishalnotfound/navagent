# NavAgent

Plan safe drone routes through 3D scenes by saying what you need: "Find three routes and recommend the
shortest", "Visit the library and the hotel, then return to start", "My battery lasts 12 minutes".

![Demo: a typed request gives three routes, then the drone flies the best one through five stops in a flooded town](docs/demo.gif)

| City block, dark | Forest, light |
|---|---|
| ![A round trip with a stop through a city block, in the dark look](docs/screenshot.jpg) | ![Three routes between the trees of a forest, in the light look](docs/forest.jpg) |

NavAgent runs on your computer and opens in your browser. It works offline with its built-in planner. You can
also connect an OpenAI-compatible model or a local Ollama model to read freer wording.

Whatever reads the request, ordinary code does the geometry. Every route shown has been checked along its whole
length against obstacles, clearance, altitude, distance and the scene's bounds. A model cannot invent a route or
a number.

## Install

You need Python 3.10 or newer.

- **Windows:** double-click `run.bat`.
- **macOS and Linux:** run `sh run.sh` in this folder.

The first run sets everything up in a private `.venv` folder; after that the app starts straight away. Options go after
the name, for example `sh run.sh --port 9000`.

To install the `navagent` command yourself instead:

```powershell
pip install .
```

Then start it:

```powershell
navagent
```

The first start adds five sample scenes: a city block, a flooded town with five checkpoints, a forest, a warehouse and
a river bridge.

## Use

- **Ask.** Each request builds on the previous one, so "now find the safest route" keeps earlier limits. If part
  of a request was not understood, the answer says so.
- **Plan missions.** Add up to 12 stops, in order: a point, or the space above an obstacle. Each can have a hover
  time, and the drone can return to the start. Say "in any order", or press **Best order** in the **Scene** tab, and
  NavAgent puts the stops in the order that makes the flight shortest, counting the detours around obstacles.
- **Check the battery.** Set the drone's speed, battery life and reserve. Every route shows its flight time, and
  routes that fit the battery are recommended first. If none fits, NavAgent tells you.
- **Choose the look.** Open the **…** menu and pick **Light**, **Dark**, or **Auto** to match your system.
- **Edit the scene.** Open the **Scene** tab, then drag the start, goal, stops or obstacles in the 3D view, or type exact coordinates. NavAgent warns
  you at once when an edit makes every route impossible. An obstacle can look like a house, tree, pine or water; routes
  always keep clear of its whole box.
- **Compare routes.** You get up to three clearly different routes, with length, flight time and smallest clearance. Press
  play to fly one, with the camera following the drone.
- **Take it with you.** Copy waypoints, or export them as CSV or the full plan as JSON. Scenes import and export
  as JSON files.

If no route can exist, NavAgent says why, for example that a wall closes the whole passage. If it only failed to
find one, it says that instead.

### What the built-in planner understands

| To change | Say, for example |
|---|---|
| Stops | "Visit the Mall, then the Clinic", "Hover 20 s at each stop", "Skip the Clinic" |
| Order of the stops | "Visit the Mall, the Clinic and the School in any order", "Put the stops in the best order" |
| Return | "Round trip", "One way" |
| Drone | "Fly at 8 m/s", "My battery lasts 12 minutes", "Keep 30% reserve" |
| Limits | "Limit altitude to 21 m", "Keep 4 m clearance", "Set the distance limit to 1.2 km" |
| Obstacles | "Ignore the Crane" |
| Preference | "Find the safest route", "Find the shortest route" |

Feet, kilometres and km/h work too. For freer wording, connect a model.

## Connect a model (optional)

Copy [`.env.example`](.env.example) to `~/.navagent/.env` and fill in the part you need. Then choose the model
from the list under the request box, or set `LLM_PROVIDER` to make it the default.

| `LLM_PROVIDER` | What it uses | Settings |
|---|---|---|
| `builtin` (default) | Rules that run offline | none |
| `openai` | OpenAI, or any server with the same API | `OPENAI_MODEL`, `OPENAI_API_KEY`, `OPENAI_BASE_URL` |
| `ollama` | A local Ollama model that supports tool calling | `OLLAMA_MODEL`, `OLLAMA_HOST` |

`run.bat` and `run.sh` include what `openai` needs. If you installed NavAgent with `pip`, add one more package:

```powershell
pip install ".[openai]"
```

With `openai`, your requests and scene data go to the server you configure. With the other two, nothing leaves
your computer, unless you point `OLLAMA_HOST` at another machine.

## Command line

Plan without opening the app:

```powershell
navagent plan navagent/scenes/city-block.json "Find the safest route below 30 m"
```

| Option | Effect |
|---|---|
| `--session FILE` | Keep limits and routes between calls |
| `--out FILE` | Write the full result as JSON |
| `--json` | Print the full result as JSON |
| `--log-dir FOLDER` | Write an event log |
| `--provider NAME` | Use another planner for this run |

The exit code is 0 when the request was answered, including "no route exists", and 1 on an error. Results follow
[`result.schema.json`](navagent/schema/result.schema.json).

`navagent serve --help` lists the app's options, such as the port and the scene folder.

## Scene files

Lengths are in metres. Obstacles are axis-aligned boxes, and the drone is treated as a point, so include its size
in `clearance`.

```json
{
  "id": "Yard",
  "bounds": { "min": [0, 0, 0], "max": [60, 40, 30] },
  "start": [2, 20, 2],
  "goal": [58, 20, 2],
  "max_altitude": 25,
  "max_distance": 300,
  "clearance": 2,
  "obstacles": [{ "id": "Shed", "min": [25, 12, 0], "max": [35, 28, 10] }],
  "preference": "shortest",
  "stops": [
    { "over": "Shed", "hover_s": 10 },
    { "id": "Gate", "at": [50, 10, 5] }
  ],
  "return_to_start": true,
  "speed": 5,
  "battery_min": 12,
  "battery_reserve": 20
}
```

An obstacle can also have a `kind` that changes how it is drawn: `house`, `tree`, `pine` or `water`.
Everything from `preference` on is optional. `preference` is `shortest` or `clearance`. A stop `over` an obstacle
sits just above it and follows it when it moves. `speed` is in m/s, `battery_min` in minutes and
`battery_reserve` in percent.

Flight times assume the drone speeds up and brakes at 2 m/s², climbs and descends at up to 3 m/s, and slows down
for corners.

Your scenes are stored in `~/.navagent/scenes`.

NavAgent plans paths on a simplified model. Flight times are estimates without wind. It does not account for
moving obstacles, positioning error or airspace rules, so check a route yourself before flying it.

## Develop

[PROJECT_GUIDE.md](PROJECT_GUIDE.md) shows how the app works and what every file does.

```powershell
pip install -e ".[dev]"
```

```powershell
python -m pytest
```

| Part | What it does |
|---|---|
| [`navagent/planning`](navagent/planning) | Generates routes: visibility graph, 3D grid, maximum clearance |
| [`navagent/validation.py`](navagent/validation.py), [`feasibility.py`](navagent/feasibility.py) | Checks routes exactly, and proves when none can exist |
| [`navagent/flight.py`](navagent/flight.py) | Estimates flight time and battery use |
| [`navagent/agent`](navagent/agent) | Runs the planning loop, sessions and results |
| [`navagent/llm`](navagent/llm) | Built-in, OpenAI-compatible and Ollama planners |
| [`navagent/server.py`](navagent/server.py), [`web`](navagent/web) | The app: a standard-library server and plain JavaScript, with no build step |
