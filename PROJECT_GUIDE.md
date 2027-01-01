# Project guide

How NavAgent works, and what each file and folder does. To install and use it, see the [README](README.md).

## The flow

```mermaid
flowchart TD
    A[You type a request] --> B[The planner reads it]
    B --> C[The scene and limits are updated]
    C --> D[Routes are generated]
    D --> E[Every route is checked]
    E -->|not enough good routes| D
    E -->|enough good routes| F[Routes are ranked]
    E -->|none can exist| G[The reason is explained]
    F --> H[Up to 3 routes are shown in 3D]
```

| Step | What happens | Where |
|---|---|---|
| 1. Ask | The app or the command line takes your request and the scene. | `web/app.js`, `server.py`, `cli.py` |
| 2. Understand | The built-in planner or an AI model works out what you want and picks a tool. | `llm/`, `nl.py` |
| 3. Update | Stops, limits and drone settings are changed. | `agent/tools.py`, `scene.py` |
| 4. Generate | Planning code looks for possible routes. | `planning/` |
| 5. Check | Each route is tested against obstacles, clearance, altitude, distance and bounds. | `validation.py` |
| 6. Rank | Clearly different routes are picked, and the best is recommended. | `distinct.py`, `ranking.py`, `flight.py` |
| 7. Answer | The result is written in plain words and drawn in 3D. | `agent/result.py`, `describe.py`, `web/view3d.js` |

Steps 3 to 6 run in a loop until there are enough good routes, no more can be found, or no route can exist.

**The main rule:** the planner or AI model only decides *what to do*. Ordinary code does all the geometry, so a
model cannot invent a route or a number.

## Folder structure

```text
.
├── navagent/              the app
│   ├── agent/             runs one request from start to finish
│   ├── llm/               reads requests: built-in planner or AI models
│   ├── planning/          finds routes
│   ├── scenes/            sample scenes
│   ├── schema/            format of the result
│   └── web/               the page you see in the browser
├── tests/                 automated tests
├── docs/                  demo and screenshots for the README
├── run.bat                sets up and starts the app on Windows
├── run.sh                 sets up and starts the app on macOS and Linux
├── README.md              how to install and use the app
├── PROJECT_GUIDE.md       this file
├── pyproject.toml         package name, dependencies and test settings
├── .env.example           sample settings for connecting an AI model
├── .gitattributes         keeps the right line endings in run.bat and run.sh
└── .gitignore             files Git should skip
```

## `navagent/`: the app

**Starting it**

| File | What it does |
|---|---|
| `__init__.py` | Holds the version numbers and one shared retry limit. |
| `__main__.py` | Lets you start the app with `python -m navagent`. |
| `cli.py` | The `navagent` command: opens the app, or plans in the terminal. |
| `server.py` | The local web server: serves the page, stores scenes and runs plans. |
| `config.py` | Reads settings from the environment and `.env` files. |
| `errors.py` | The error types used across the project. |

**Understanding the request and the scene**

| File | What it does |
|---|---|
| `nl.py` | Reads plain-English requests with rules, and reports the parts it did not understand. |
| `scene.py` | Defines scenes, obstacles, stops and limits, and checks scene files for mistakes. |

**Checking and comparing routes**

| File | What it does |
|---|---|
| `geometry.py` | Exact distances between points, lines and boxes. |
| `validation.py` | Decides whether a route is valid. Every route shown must pass it. |
| `feasibility.py` | Proves when no route can exist, for example when a wall closes the whole passage. |
| `distinct.py` | Tells whether two routes are really different. |
| `ranking.py` | Orders the routes and picks up to three. |
| `flight.py` | Estimates flight time and how much of it the battery allows. |
| `describe.py` | Describes a route in words, such as "north of Tower". |

### `agent/`: runs one request

| File | What it does |
|---|---|
| `service.py` | The entry point: takes a request and returns the result. |
| `loop.py` | Asks the planner or model for the next tool, runs it, and repeats until done. |
| `tools.py` | The six tools it can use: read the state, update limits, check feasibility, generate routes, rank routes and finish. |
| `prompts.py` | The instructions given to the model. |
| `state.py` | Remembers the limits, routes and attempts during a request. |
| `session.py` | Carries limits and routes over to your next request. |
| `result.py` | Builds the final answer and its explanation. |
| `eventlog.py` | Records each step for the progress display and optional log files. |
| `__init__.py` | Lists what the rest of the app can import from this folder. |

### `llm/`: reads the request

| File | What it does |
|---|---|
| `__init__.py` | Picks the planner you chose. |
| `base.py` | The common interface that all planners follow. |
| `builtin.py` | The built-in planner. It works offline, without an AI model. |
| `openai_compat.py` | Connects to OpenAI or a server with the same API. |
| `ollama.py` | Connects to a local Ollama model. |

### `planning/`: finds routes

| File | What it does |
|---|---|
| `generator.py` | Runs the chosen method and, for missions, joins the parts between stops. |
| `problem.py` | Prepares the space where the drone may fly. |
| `roadmap.py` | Finds short routes around obstacle corners (visibility graph). |
| `lattice.py` | Searches a 3D grid for short routes (A*) or for the most open ones. |
| `order.py` | Finds the best order for the stops: the travelling salesman problem, solved exactly for up to 12 stops. |
| `refine.py` | Shortens and tidies the routes that were found. |
| `__init__.py` | Lists what the rest of the app can import from this folder. |

### `web/`: the page in the browser

| File | What it does |
|---|---|
| `index.html` | The layout of the page. |
| `app.css` | Colours, spacing, light and dark mode, and the layouts for desktop, tablet and phone. |
| `theme.js` | Applies the chosen look (light or dark) before the page is drawn. |
| `app.js` | Everything you click: scene editing, requests, route cards, playback and export. |
| `view3d.js` | Draws the 3D scene and the drone, moves the camera, and handles selecting and dragging. |
| `icon.svg` | The app icon. |

### `scenes/` and `schema/`

| File | What it does |
|---|---|
| `scenes/city-block.json` | Sample scene with buildings and a crane. |
| `scenes/warehouse.json` | Sample indoor scene with racks. |
| `scenes/river-bridge.json` | Sample scene with a bridge over a river. |
| `scenes/flooded-town.json` | Sample rescue mission over a flooded town, with five checkpoints. |
| `scenes/forest.json` | Sample forest with 75 trees, a stream, a cabin and a lookout tower. |
| `schema/result.schema.json` | The exact format of a result. |

## `tests/`: automated tests

Run them all with `python -m pytest`. They need no internet connection.

| File | What it tests |
|---|---|
| `conftest.py` | Nothing itself: it holds helpers shared by the tests. |
| `test_agent.py` | Whole requests, from the text to the result. |
| `test_missions.py` | Stops, return to start, flight time and battery. |
| `test_order.py` | The best order for the stops, compared with trying every order. |
| `test_llm_and_nl.py` | Reading requests and connecting to models. |
| `test_planning_feasibility.py` | Finding, comparing and ranking routes, and proving when none exist. |
| `test_geometry_validation.py` | Distances and route checks. |
| `test_scenery.py` | Houses, trees and water, and adding new sample scenes. |
| `test_scale.py` | Larger and more crowded scenes. |
| `test_server.py` | The local web server and scene storage. |
| `test_cli.py` | The command line. |
| `fixtures/` | Three small scenes used by the tests. |
