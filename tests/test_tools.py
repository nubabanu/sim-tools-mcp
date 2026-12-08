# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Zuhal Karadavut

"""The tool layer on its own: inputs, refusals, routing, the store, the checks."""

from __future__ import annotations

import json
import math
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from bench.cases import BASE, PHYSICS_CHECK_CASE, fixed_cases
from cooling_surrogate import checks, model, physics
from sim_tools_mcp.server import tool_definitions
from sim_tools_mcp.tools import (
    BUNDLE_DIR,
    CHECK_LIMITS,
    PARAMS,
    TOOLS,
    Outputs,
    ToolBox,
    check_values,
    default_store_path,
)


def test_every_input_in_every_schema_has_unit_range_and_box():
    for tool in tool_definitions():
        props = tool.input_schema["properties"]
        assert tool.input_schema["additionalProperties"] is False
        for name, p in PARAMS.items():
            if name not in props:
                continue
            node = props[name]
            node = next((o for o in node.get("anyOf", [node]) if o.get("type") == "number"), node)
            text = props[name]["description"]
            assert p.unit in text and "Allowed" in text and "trained on" in text, (tool.name, name)
            assert {"minimum", "exclusiveMinimum"} & set(node) and {"maximum", "exclusiveMaximum"} & set(node)


def test_tools_are_marked_read_only_and_idempotent():
    for tool in tool_definitions():
        annotations, schema = tool.annotations, tool.output_schema
        assert annotations is not None and schema is not None, tool.name
        assert annotations.read_only_hint and annotations.idempotent_hint
        assert not annotations.destructive_hint and not annotations.open_world_hint
        assert schema["required"] == ["ok", "tool", "cost"]


@pytest.mark.parametrize(
    "bad",
    ["230", True, None, [230.0], float("nan"), float("inf"), -float("inf")],
)
def test_wrong_types_and_non_finite_numbers_are_refused(toolbox, bad):
    env = toolbox.call("predict_cooling", {**BASE, "melt_temp_c": bad})
    assert env["ok"] is False and env["refusal"]["code"] == "invalid_input"
    assert "melt_temp_c" in env["refusal"]["reason"] and "allowed" in env["refusal"]["reason"]
    assert env["cost"]["surrogate_evals"] == env["cost"]["solver_runs"] == 0


def test_integers_are_numbers(toolbox):
    env = toolbox.call("predict_cooling", {**BASE, "melt_temp_c": 230})
    assert env["ok"] and env["answer"]["inputs"]["melt_temp_c"] == 230.0


def test_refuse_mode_runs_nothing_outside_the_box(toolbox):
    env = toolbox.call("predict_cooling", {**BASE, "thickness_mm": 4.5, "on_out_of_box": "refuse"})
    assert env["refusal"]["code"] == "outside_training_box"
    assert env["cost"]["surrogate_evals"] == env["cost"]["solver_runs"] == 0


def test_outside_the_box_the_solver_answers(toolbox):
    env = toolbox.call("predict_cooling", {**BASE, "thickness_mm": 4.5})
    a = env["answer"]
    assert (a["source"], a["fallback_reason"], a["outside_training_box"]) == ("solver", "out_of_box", ["thickness_mm"])
    want = physics.solve(np.array([[BASE[n] if n != "thickness_mm" else 4.5 for n in physics.PARAM_NAMES]]))
    assert a["cooling_time_s"] == float(want.t_cool[0])
    assert env["cost"]["solver_runs"] == 1


def test_inside_the_box_a_failed_check_sends_the_case_to_the_solver(toolbox):
    a = toolbox.call("predict_cooling", PHYSICS_CHECK_CASE)["answer"]
    assert a["source"] == "solver" and a["fallback_reason"] == "physics_check"
    assert a["surrogate_failed_checks"] == ["coolest_at_face"] and a["outside_training_box"] == []


def test_same_call_twice_same_answer_from_the_store():
    tb = ToolBox.load()
    first = tb.call("run_solver", BASE)
    second = tb.call("run_solver", dict(reversed(list(BASE.items()))))
    assert first["result_id"] == second["result_id"] and first["answer"] == second["answer"]
    assert second["cost"]["cache_hit"] and second["cost"]["solver_runs"] == 0
    assert len(tb._store) == 1


def test_result_ids_depend_on_arguments_and_model():
    tb, tb8 = ToolBox.load(), ToolBox.load(int8=True)
    a = tb.call("predict_cooling", BASE)["result_id"]
    assert a == ToolBox.load().call("predict_cooling", BASE)["result_id"]
    assert a != tb.call("predict_cooling", {**BASE, "include_profile": True})["result_id"]
    assert a != tb.call("run_solver", BASE)["result_id"]
    assert a != tb8.call("predict_cooling", BASE)["result_id"]


def test_store_is_bounded_and_forgets_oldest(tmp_path):
    path = tmp_path / "results.sqlite"
    tb = ToolBox.load(store_path=path)
    tb.store_size = 3
    ids = [tb.call("predict_cooling", {**BASE, "mould_temp_c": 30.0 + i})["result_id"] for i in range(5)]
    assert list(tb._store) == ids[2:]
    assert tb.call("check_physics", {"result_id": ids[0]})["refusal"]["code"] == "unknown_result_id"
    again = ToolBox.load(store_path=path)
    assert list(again._store) == ids[2:]
    assert again.call("check_physics", {"result_id": ids[0]})["refusal"]["code"] == "unknown_result_id"


def test_in_memory_store_is_bounded_and_forgets_oldest():
    tb = ToolBox.load(store_size=3)
    ids = [tb.call("predict_cooling", {**BASE, "mould_temp_c": 30.0 + i})["result_id"] for i in range(5)]
    assert list(tb._store) == ids[2:]
    assert tb.call("check_physics", {"result_id": ids[0]})["refusal"]["code"] == "unknown_result_id"


def test_shared_store_two_processes_evict_by_db_seen_order_and_respect_cap(tmp_path):
    path = tmp_path / "shared.sqlite"
    server_a = ToolBox.load(store_path=path, store_size=3)
    cases = [{**BASE, "mould_temp_c": 30.0 + i} for i in range(7)]
    ids = [server_a.call("predict_cooling", cases[i])["result_id"] for i in range(3)]
    server_b = ToolBox.load(store_path=path, store_size=3)

    # A separate process reuses ids[0], advancing its `seen` in SQLite without updating server_a's memory.
    touch_script = (
        "import json, sys; from pathlib import Path; from sim_tools_mcp.tools import ToolBox; "
        "tb = ToolBox.load(store_path=Path(sys.argv[1]), store_size=3); "
        "env = tb.call('predict_cooling', json.loads(sys.argv[2])); "
        "assert env['cost']['cache_hit'] is True, env"
    )
    subprocess.run(
        [sys.executable, "-c", touch_script, str(path), json.dumps(cases[0])],
        check=True,
    )

    # server_a writes a 4th id: SQLite must evict ids[1] (oldest in DB), not ids[0].
    id3 = server_a.call("predict_cooling", cases[3])["result_id"]
    with sqlite3.connect(path) as db:
        rows = [row[0] for row in db.execute("SELECT result_id FROM answers ORDER BY seen ASC").fetchall()]
    assert rows == [ids[2], ids[0], id3]

    # Live server_b sees the DB truth: ids[1] is evicted (never served from stale memory), ids[0] and id3 work.
    assert server_b.call("check_physics", {"result_id": ids[1]})["refusal"]["code"] == "unknown_result_id"
    assert server_b.call("check_physics", {"result_id": ids[0]})["ok"] is True
    assert server_b.call("check_physics", {"result_id": id3})["ok"] is True

    # Interleaved writes from both servers never let SQLite exceed store_size.
    id4 = server_b.call("predict_cooling", cases[4])["result_id"]
    id5 = server_a.call("predict_cooling", cases[5])["result_id"]
    id6 = server_b.call("predict_cooling", cases[6])["result_id"]
    with sqlite3.connect(path) as db:
        rows = [row[0] for row in db.execute("SELECT result_id FROM answers ORDER BY seen ASC").fetchall()]
    assert rows == [id4, id5, id6]
    restarted = ToolBox.load(store_path=path, store_size=3)
    assert list(restarted._store) == [id4, id5, id6]


def test_second_store_from_the_same_path_checks_the_written_id(tmp_path):
    path = tmp_path / "results.sqlite"
    first = ToolBox.load(store_path=path)
    rid = first.call("predict_cooling", BASE)["result_id"]
    assert first.call("predict_cooling", BASE)["cost"]["cache_hit"] is True
    second = ToolBox.load(store_path=path)
    checked = second.call("check_physics", {"result_id": rid})
    assert checked["ok"] is True
    assert checked["answer"]["result_id"] == rid
    assert checked["answer"]["tool"] == "predict_cooling"
    assert checked["answer"]["all_passed"] is True


def test_default_store_path(monkeypatch, tmp_path):
    monkeypatch.setenv("SIM_TOOLS_STORE", str(tmp_path / "chosen.sqlite"))
    assert default_store_path() == tmp_path / "chosen.sqlite"
    monkeypatch.setenv("SIM_TOOLS_STORE", "")
    assert default_store_path() == Path.home() / ".sim-tools-mcp" / "results.sqlite"


def test_check_margins_give_the_same_verdicts_as_the_library(toolbox):
    """check_physics reports values; a value above its limit must be exactly a violation in checks.py."""
    params = np.array([[c["args"][n] for n in physics.PARAM_NAMES] for c in fixed_cases()])
    net8, meta = model.load(BUNDLE_DIR / "model")
    outputs: list[Any] = [
        physics.solve(params),
        model.predict(toolbox.net, toolbox.meta, params),
        model.predict(model.quantize_int8(net8), meta, params),  # fails often: both sides get exercised
    ]
    violations = 0
    for out in outputs:
        values = check_values(Outputs(params, out.t_cool, out.field, out.heat))
        verdicts = checks.run_all(out, params)
        for name, (limit, _, _) in CHECK_LIMITS.items():
            assert np.array_equal(values[name] > limit, verdicts[name]), name
            violations += int(verdicts[name].sum())
    assert violations > 0


def test_weights_with_another_hash_are_refused(tmp_path):
    shutil.copytree(BUNDLE_DIR, tmp_path / "b")
    w = tmp_path / "b" / "model" / "weights.pt"
    blob = bytearray(w.read_bytes())
    blob[-1] ^= 1
    w.write_bytes(bytes(blob))
    with pytest.raises(RuntimeError, match="SHA-256"):
        ToolBox.load(tmp_path / "b")


def test_every_envelope_is_plain_json(toolbox):
    for name in TOOLS:
        env = toolbox.call(name, {})
        json.dumps(env, allow_nan=False)
    env = toolbox.call("predict_cooling", {**BASE, "include_profile": True})
    text = json.dumps(env, allow_nan=False)
    assert all(math.isfinite(v) for row in env["answer"]["profile"]["temperatures_c"] for v in row)
    assert len(text) > 4000


def test_sweep_needs_the_swept_input_left_out(toolbox):
    args = {**BASE, "parameter": "mould_temp_c", "start": 20.0, "stop": 60.0, "points": 5}
    env = toolbox.call("sweep_parameter", args)
    assert env["refusal"]["code"] == "invalid_input" and "leave out mould_temp_c" in env["refusal"]["reason"]
    del args["mould_temp_c"]
    a = toolbox.call("sweep_parameter", args)["answer"]
    assert a["values"] == [20.0, 30.0, 40.0, 50.0, 60.0] and a["counts"] == {"surrogate": 5, "solver": 0}
