"""Request interpretation, provider selection and provider adapters (no network)."""
from __future__ import annotations

import json
from types import SimpleNamespace

import httpx
import pytest

from conftest import ONE_BLOCK, SHORTEST, GAP_AND_CAP, MOST_CLEARANCE
from navagent.config import Settings, load_settings
from navagent.errors import LLMError
from navagent.llm import BuiltinPlanner, create_llm
from navagent.llm.base import tool_calls_from_text
from navagent.llm.ollama import OllamaClient
from navagent.llm.openai_compat import OpenAICompatibleClient
from navagent.nl import interpret, unread_parts

TOOLS = [{"type": "function", "function": {"name": n, "parameters": {}}} for n in ("generate_routes", "finish")]


# ----------------------------------------------------------- interpretation


SCENES = ["Narrow gap", "City block", "A"]


def test_everyday_requests_are_understood():
    assert interpret(SHORTEST) == {"preference": "shortest"}
    assert interpret(GAP_AND_CAP, known_scenes=SCENES) == {"obstacles_from_scene": "Narrow gap", "max_altitude": 4.0}
    assert interpret(MOST_CLEARANCE) == {"preference": "clearance"}


@pytest.mark.parametrize(
    "text, expected",
    [
        ("Keep a clearance of 1.2 m and limit the distance to 20 m.", {"clearance": 1.2, "max_distance": 20.0}),
        ("Fly no higher than 6 m, safest route please", {"max_altitude": 6.0, "preference": "clearance"}),
        ("Remove obstacle O2 and find the shortest route", {"remove_obstacle_ids": ["O2"], "preference": "shortest"}),
        ("Start at (2, 5, 1) and goal (8, 5, 1)", {"start": [2.0, 5.0, 1.0], "goal": [8.0, 5.0, 1.0]}),
        ("Switch to scene C", {"load_scene": "scene C"}),
        ("switch to city-block", {"load_scene": "City block"}),
        ("Use a clearance of 2 m", {"clearance": 2.0}),  # "a" is an article here, not scene A
        ("Max altitude 20, shortest", {"max_altitude": 20.0, "preference": "shortest"}),
        ("Stay 5 m from buildings", {"clearance": 5.0}),
        ("Find the safest route below 30 m", {"max_altitude": 30.0, "preference": "clearance"}),
        ("Go no higher than 12 m", {"max_altitude": 12.0}),
        ("Ignore the site crane", {"remove_obstacle_ids": ["Site crane"]}),
        ("Add obstacle O3 from (2,2,0) to (3,3,4)", {"add_obstacles": [{"id": "O3", "min": [2.0, 2.0, 0.0], "max": [3.0, 3.0, 4.0]}]}),
    ],
)
def test_interpretation_variants(text, expected):
    assert interpret(text, ["O1", "O2", "Site crane"], SCENES) == expected


@pytest.mark.parametrize(
    "text, note",
    [
        ("Climb by 30 ft", "climb by 9.144 m"),
        ("Find the shortest route within 90 seconds", "90 seconds"),
        ("Make it nicer", "Nothing in this request"),
        ("Find 3 routes", None),
        ("Find the routes again", None),
        ("Remove O2 and keep 2 m clearance", None),
    ],
)
def test_ignored_instructions_are_reported(text, note):
    notes = unread_parts(text, ["O1", "O2"], SCENES)
    assert (note in notes[0]) if note else notes == []


def test_added_obstacles_get_a_free_name():
    out = interpret("add obstacle from (1,1,0) to (2,2,2)", ["N1"])
    assert out["add_obstacles"][0]["id"] == "N2"
    assert interpret("Add obstacle Shed from (1,1,0) to (2,2,2)")["add_obstacles"][0]["id"] == "Shed"


# -------------------------------------------------------- provider selection


def test_provider_is_selected_by_one_setting():
    assert load_settings(env={}).provider == "builtin"
    s = load_settings(env={"LLM_PROVIDER": "openai", "OPENAI_MODEL": "m", "OPENAI_API_KEY": "k", "OPENAI_BASE_URL": "http://x/v1"})
    assert (s.provider, s.openai_model, s.openai_base_url) == ("openai", "m", "http://x/v1")
    s = load_settings(env={"LLM_PROVIDER": "ollama", "OLLAMA_MODEL": "llama3.1"})
    assert (s.provider, s.ollama_model) == ("ollama", "llama3.1")
    assert isinstance(create_llm(Settings(provider="builtin")), BuiltinPlanner)
    assert isinstance(create_llm(Settings(provider="openai", openai_model="m", openai_api_key="k")), OpenAICompatibleClient)
    assert isinstance(create_llm(Settings(provider="ollama")), OllamaClient)
    with pytest.raises(LLMError):
        create_llm(Settings(provider="gpt-telepathy"))
    with pytest.raises(LLMError):
        create_llm(Settings(provider="openai"))  # no model configured


# ----------------------------------------------------------------- adapters


def _openai_response(content=None, calls=()):
    tc = [SimpleNamespace(id=f"c{i}", function=SimpleNamespace(name=n, arguments=json.dumps(a))) for i, (n, a) in enumerate(calls)]
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content, tool_calls=tc or None))])


class _FakeOpenAI:
    """Stands in for openai.OpenAI; answers like the real API using the built-in planner."""

    def __init__(self):
        self.policy = BuiltinPlanner()
        self.requests = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kw):
        self.requests.append(kw)
        resp = self.policy.chat(kw["messages"], kw["tools"])
        return _openai_response(resp.content, [(c.name, c.arguments()) for c in resp.tool_calls])


def test_openai_adapter_parses_tool_calls():
    fake = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **kw: _openai_response(None, [("finish", {"summary": "s"})]))))
    client = OpenAICompatibleClient(model="m", api_key="k", client=fake)
    resp = client.chat([{"role": "user", "content": "hi"}], TOOLS)
    assert resp.tool_calls[0].name == "finish" and resp.tool_calls[0].arguments() == {"summary": "s"}


def test_openai_adapter_turns_errors_into_llm_errors():
    def boom(**kw):
        raise TimeoutError("slow")

    client = OpenAICompatibleClient(model="m", api_key="k", client=SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=boom))))
    with pytest.raises(LLMError):
        client.chat([], TOOLS)


def test_full_agent_run_through_the_openai_adapter(run):
    fake = _FakeOpenAI()
    r = run(ONE_BLOCK, SHORTEST, llm=OpenAICompatibleClient(model="test-model", api_key="k", client=fake))
    assert r["status"] == "ok" and r["agent"]["llm_provider"] == "openai"
    last = fake.requests[-1]
    assert last["tool_choice"] == "auto" and {t["function"]["name"] for t in last["tools"]} >= {"generate_routes", "finish"}
    assert any(m["role"] == "tool" for m in last["messages"])


def test_ollama_adapter_round_trip():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen["body"] = body
        return httpx.Response(200, json={"message": {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "generate_routes", "arguments": {"strategy": "direct"}}}]}})

    client = OllamaClient(model="qwen2.5", transport=httpx.MockTransport(handler))
    history = [
        {"role": "user", "content": "go"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "a", "type": "function", "function": {"name": "finish", "arguments": "{\"summary\": \"x\"}"}}]},
        {"role": "tool", "tool_call_id": "a", "content": "{}"},
    ]
    resp = client.chat(history, TOOLS)
    assert resp.tool_calls[0].name == "generate_routes" and resp.tool_calls[0].arguments() == {"strategy": "direct"}
    sent = seen["body"]["messages"]
    assert sent[1]["tool_calls"][0]["function"]["arguments"] == {"summary": "x"}  # Ollama wants objects
    assert sent[2]["tool_name"] == "finish" and seen["body"]["stream"] is False


def test_ollama_connection_error_is_an_llm_error():
    def handler(request):
        raise httpx.ConnectError("refused")

    with pytest.raises(LLMError):
        OllamaClient(model="m", transport=httpx.MockTransport(handler)).chat([], TOOLS)


def test_tool_calls_written_as_text_are_recovered():
    text = 'Sure:\n```json\n{"name": "generate_routes", "arguments": {"strategy": "grid_astar"}}\n```'
    (call,) = tool_calls_from_text(text, {"generate_routes"})
    assert call.arguments() == {"strategy": "grid_astar"}
    assert tool_calls_from_text("no tools here", {"generate_routes"}) == []


def test_luna_responses_tool_loop_with_sdk(run):
    from openai import OpenAI

    requests = []

    def respond(request):
        assert request.url.path == "/v1/responses"
        body = json.loads(request.content)
        requests.append(body)
        step = len(requests)
        name, args = [
            ("generate_routes", {"strategy": "visibility_graph", "num_routes": 3}),
            ("finish", {"summary": "Routes validated."}),
        ][step - 1]
        return httpx.Response(200, json={
            "id": f"resp_{step}", "object": "response", "created_at": 1, "status": "completed",
            "model": "gpt-6-luna", "output": [
                {"type": "reasoning", "id": f"rs_{step}", "summary": [], "encrypted_content": "opaque"},
                {"type": "function_call", "id": f"fc_{step}", "call_id": f"call_{step}",
                 "name": name, "arguments": json.dumps(args), "status": "completed"},
            ],
        })

    with OpenAI(api_key="test", base_url="https://example.invalid/v1",
                http_client=httpx.Client(transport=httpx.MockTransport(respond))) as sdk:
        llm = OpenAICompatibleClient(model="gpt-6-luna", api_key="test", temperature=0.7, client=sdk)
        r = run(ONE_BLOCK, SHORTEST, llm=llm)
    assert r["status"] == "ok" and len(requests) == 2
    assert "opaque" not in json.dumps(r)
    for body in requests:
        assert body["reasoning"] == {"effort": "medium"}
        assert "temperature" not in body and body["store"] is False
        assert all("name" in f and f["strict"] is False for f in body["tools"])
    reasoning, call, result = requests[1]["input"][-3:]
    assert reasoning["encrypted_content"] == "opaque"
    assert call["call_id"] == result["call_id"] == "call_1"
    assert result["type"] == "function_call_output" and json.loads(result["output"])["ok"]


def test_luna_effort_from_configuration():
    env = {"LLM_PROVIDER": "openai", "OPENAI_MODEL": "gpt-6-luna", "OPENAI_API_KEY": "test",
           "OPENAI_REASONING_EFFORT": "HIGH"}
    assert create_llm(load_settings(env)).reasoning_effort == "high"
    with pytest.raises(LLMError, match="OPENAI_REASONING_EFFORT"):
        create_llm(load_settings({**env, "OPENAI_REASONING_EFFORT": "bad"}))


@pytest.mark.parametrize(
    "text, expected",
    [
        # "scene" followed by an ordinary word is not a scene reference
        ("Use the scene as is and find the shortest route.", {"preference": "shortest"}),
        # a distance kept from obstacles is a clearance, never a route-length limit
        ("Keep a distance of 2 m from obstacles and find the shortest route.", {"preference": "shortest", "clearance": 2.0}),
        ("Find the shortest route that stays at least 1 m from obstacles.", {"preference": "shortest", "clearance": 1.0}),
        ("Keep a clearance of at least 1.5 m", {"clearance": 1.5}),
        # "clearance" followed by a value sets the clearance, not the clearance preference
        ("Find the best route with a clearance of 1 m.", {"clearance": 1.0}),
        ("Set maximum altitude 4 m and clearance 1 m", {"max_altitude": 4.0, "clearance": 1.0}),
        ("Do not fly higher than 6 m.", {"max_altitude": 6.0}),
        ("Keep the travel distance under 25 m", {"max_distance": 25.0}),
    ],
)
def test_no_false_readings(text, expected):
    assert interpret(text, known_obstacle_ids=["O1", "O2"]) == expected
