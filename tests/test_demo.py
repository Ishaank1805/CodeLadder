"""X15 demo: bundle, streamed replay events and the HTTP endpoints (toy tasks, fake model)."""

import copy
import json
import threading
import urllib.request
from http.server import ThreadingHTTPServer

from conftest import FakeClient
from test_live import _cfg
from test_pipeline import SOLUTIONS, toy_tasks

from codeladder.config import REPO_ROOT
from codeladder.demo import Demo, make_bundle, make_handler
from codeladder.evaluate import make_cost_fn, run_experiment
from codeladder.generate import generate_pools, load_pools
from codeladder.live import export_policy
from codeladder.results import result_path


def _setup(tmp_path):
    cfg = _cfg(tmp_path)
    cfg["paths"]["llm_cache"] = str(tmp_path / "cache")
    tasks = toy_tasks()
    generate_pools(tasks, "t1", FakeClient(SOLUTIONS, bug_every=2), cfg, workers=2)
    generate_pools(tasks, "t2", FakeClient(SOLUTIONS, bug_every=5), cfg, workers=2)
    pools = load_pools(cfg["paths"]["pools"], "toy", ["t1", "t2"])
    run = tmp_path / "results" / "toy-t1-t2-resample-agreement-subsets"
    run_experiment([copy.deepcopy(p) for p in pools.values() for _ in range(10)], ["t1", "t2"], cfg,
                   make_cost_fn("weighted_tokens", {}), run)  # fmt: skip
    (tmp_path / "policies").mkdir()
    (tmp_path / "policies" / "toy.json").write_text(json.dumps(export_policy(run, cfg, alpha=0.3)))
    assert make_bundle(tmp_path / "demo", ("toy",)) == {"toy": 3}
    return Demo(
        cfg, str(REPO_ROOT / "configs" / "models.yaml"), tmp_path / "demo", [tmp_path / "policies"]
    )


def test_replay_streams_every_step(tmp_path):
    app = _setup(tmp_path)
    assert [p["id"] for p in app.policies()] == ["toy"]
    assert {t["id"] for t in app.task_list("toy", ["t1", "t2"]) if t["replay"]} == {
        "toy/add",
        "toy/remove_duplicates",
        "toy/is_prime",
    }
    events = []
    app.run(
        {"policy": "toy", "benchmark": "toy", "task_id": "toy/add", "mode": "replay"}, events.append
    )
    json.dumps(events)  # everything the page receives is plain JSON
    types = [e["type"] for e in events]
    assert types[0] == "start" and types[1] == "problem" and types[-1] == "result"
    assert "draw" in types and "scores" in types and ("accept" in types or "abstain" in types)
    draws = [e for e in events if e["type"] == "draw"]
    assert all(d["cand"]["code"] and "checks_ok" in d["cand"] for d in draws)
    result = events[-1]
    assert result["drawn"] == len(draws) and result["guarantee"]


def test_http_endpoints(tmp_path):
    app = _setup(tmp_path)
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(app))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        assert b"CodeLadder" in urllib.request.urlopen(base + "/").read()
        assert json.load(urllib.request.urlopen(base + "/api/policies"))[0]["id"] == "toy"
        task = json.load(urllib.request.urlopen(base + "/api/task?benchmark=toy&id=toy/is_prime"))
        assert "def is_prime" in task["prompt"]
        req = urllib.request.Request(
            base + "/api/run",
            data=json.dumps(
                {"policy": "toy", "benchmark": "toy", "task_id": "toy/is_prime"}
            ).encode(),
            headers={"Content-Type": "application/json"},
        )
        lines = [json.loads(ln) for ln in urllib.request.urlopen(req).read().decode().splitlines()]
        assert lines[0]["type"] == "start" and lines[-1]["type"] == "result"
    finally:
        server.shutdown()


def test_ladder_builder_certify_and_batch(tmp_path):
    app = _setup(tmp_path)
    cfg = app.cfg
    pools = load_pools(cfg["paths"]["pools"], "toy", ["t1", "t2"])
    run = result_path(tmp_path / "results", "toy-t1-t2-resample-agreement-subsets-k64-lb1")
    run_experiment([copy.deepcopy(p) for p in pools.values() for _ in range(10)], ["t1", "t2"], cfg,
                   make_cost_fn("weighted_tokens", {}), run)  # fmt: skip
    (cat,) = app.catalog()  # the run without the catalog tag is left out
    assert cat["run"] == run.name and cat["tiers"] == ["t1", "t2"]
    assert cat["family"] == "subsets" and cat["lean"] and cat["benchmarks"] == ["toy"]
    meta = app.certify(run.name, 0.3)
    assert meta["id"] == f"run:{run.name}@0.3" and len(meta["thresholds"]) == 2
    events = []
    app.batch({"policy": meta["id"], "n": 0, "seed": 1}, events.append)
    tasks = [e for e in events if e["type"] == "task"]
    assert events[0]["type"] == "loading" and events[-1]["type"] == "batch_done"
    assert len(tasks) == 3 and all(t["cost"] >= 0 for t in tasks)
    assert all(t["hidden_pass"] is None for t in tasks if not t["accepted"])
    one = []
    app.run({"policy": meta["id"], "benchmark": "toy", "task_id": tasks[0]["id"]}, one.append)
    assert one[0]["type"] == "start" and one[-1]["type"] == "result"
    status = app.live_status()  # no servers or keys in tests: every tier reported, none callable
    assert set(status) >= {"t1", "t2"} and all(isinstance(v["ok"], bool) for v in status.values())
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(app))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        assert json.load(urllib.request.urlopen(base + "/api/catalog"))[0]["run"] == run.name
        ok = json.load(urllib.request.urlopen(f"{base}/api/certify?run={run.name}&alpha=0.3"))
        assert ok["thresholds"] == meta["thresholds"]
        bad = json.load(urllib.request.urlopen(f"{base}/api/certify?run={run.name}&alpha=0.0"))
        assert "error" in bad  # nothing can be certified at alpha 0
        req = urllib.request.Request(base + "/api/batch", data=json.dumps(
            {"policy": meta["id"], "n": 2}).encode(), headers={"Content-Type": "application/json"})  # fmt: skip
        lines = [json.loads(ln) for ln in urllib.request.urlopen(req).read().decode().splitlines()]
        assert sum(ln["type"] == "task" for ln in lines) == 2
    finally:
        server.shutdown()


def test_api_subset_runs(tmp_path):
    app = _setup(tmp_path)
    cfg = app.cfg
    generate_pools(toy_tasks(), "api", FakeClient(SOLUTIONS, bug_every=3), cfg, workers=2)
    pools = load_pools(cfg["paths"]["pools"], "toy", ["t1", "t2", "api"])
    subset = {"toy/add", "toy/remove_duplicates"}  # pools exist for every task; the run pins two
    for tiers in (["t1", "api"], ["t1", "t2"]):
        name = f"toy-{'-'.join(tiers)}-resample-agreement-singles-k64-subset_api400"
        run_experiment(
            [copy.deepcopy([p[i] for i in (0, 1 + (tiers[1] == "api"))])
             for tid, p in pools.items() if tid in subset for _ in range(10)],
            tiers, cfg, make_cost_fn("weighted_tokens", {}), result_path(tmp_path / "results", name),
        )  # fmt: skip
    (cat,) = app.catalog()  # the subset's reference without the API tier is left out
    assert cat["tiers"] == ["t1", "api"] and cat["subset"]
    meta = app.certify(cat["run"], 0.3)
    assert meta["run"] == cat["run"]
    assert {t["id"] for t in app.task_list("toy", ["t1", "api"], cat["run"])} == subset
    assert len(app.task_list("toy", ["t1", "api"])) == 3
    events = []
    app.batch({"policy": meta["id"], "n": 0}, events.append)
    assert {e["id"] for e in events if e["type"] == "task"} == subset


def test_feedback_rounds_long_decimals():
    from codeladder.demo import _short_decimals

    assert _short_decimals(
        "expected '0.666666666666666666666666666667', got '0.515873015873015928'."
    ) == ("expected '0.666667', got '0.515873'.")
    assert _short_decimals("got 3.5 and 12.25") == "got 3.5 and 12.25"  # short values are untouched


def test_run_with_a_task_of_another_benchmark_reports_it(tmp_path):
    app = _setup(tmp_path)
    events = []
    req = {"policy": "toy", "benchmark": "toy", "task_id": "lcb/none", "mode": "replay"}
    app.run(req, events.append)
    assert events[-1]["type"] == "error" and "lcb/none" in events[-1]["message"]


def test_policy_kept_in_two_folders_is_listed_once(tmp_path):
    app = _setup(tmp_path)
    other = tmp_path / "policies_copy"
    other.mkdir()
    (other / "toy.json").write_text((tmp_path / "policies" / "toy.json").read_text())
    app.policy_dirs = [tmp_path / "policies", other]
    assert [p["id"] for p in app.policies()] == ["toy"]


def test_input_weight_scales_only_the_input_part_of_the_cost():
    from codeladder.types import Candidate

    c = Candidate(
        "c", "t1", "sample", 0, 0, "", 1.0, "pass", None, "", True, tokens_in=100, tokens_out=50
    )
    params = {"t1": 2.0}
    assert make_cost_fn("weighted_tokens", params)(c) == (50 + 0.1 * 100) * 2.0
    assert make_cost_fn("weighted_tokens", params, input_weight=0.0)(c) == 50 * 2.0
    assert make_cost_fn("weighted_tokens", params, input_weight=1.0)(c) == 150 * 2.0
