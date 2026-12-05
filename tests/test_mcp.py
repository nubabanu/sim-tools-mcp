# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Zuhal Karadavut

"""Through the MCP client: correctness, safety and the agent session, in memory and over stdio."""

from __future__ import annotations

import pytest

from bench import correctness, safety, session
from bench.agent import QUESTIONS, Agent, truth_mould_temp
from bench.clients import call, connect

pytestmark = pytest.mark.anyio


async def test_tool_answers_equal_direct_library_calls():
    async with connect("memory") as client:
        res = await correctness.run(client)
    assert res["mismatches"] == []
    assert res["checked"] == res["equal"] > 100
    assert res["sweep_vs_single_point_max_rel_diff"] < 1e-6


async def test_bad_calls_are_refused_or_routed_never_silently_answered():
    async with connect("memory") as client:
        bat = await safety.run_battery(client)
        fuzz = await safety.run_fuzz(client, 80)
        guard = await safety.run_guard(client, 8)
    bad = [r["label"] for r in bat["rows"] if not r["as_expected"]]
    assert bad == []
    assert bat["silent_surrogate_answers"] == 0 and fuzz["silent_surrogate_answers"] == 0
    assert bat["refusals"] == bat["refusals_with_reason_and_hint"] == bat["refusals_flagged_is_error"]
    assert fuzz["mismatches"] == []
    assert guard["returned_answers_failing_a_check"] == 0


async def test_with_a_broken_model_no_failing_answer_comes_back():
    async with connect("memory", int8=True) as client:
        guard = await safety.run_guard(client, 12)
    assert guard["surrogate_answers_failing_a_check"] > 0
    assert guard["answered_by"].get("solver:physics_check", 0) == guard["surrogate_answers_failing_a_check"]
    assert guard["returned_answers_failing_a_check"] == 0


@pytest.mark.parametrize("question", QUESTIONS, ids=[q.name for q in QUESTIONS])
async def test_scripted_agent_finds_the_crossing_and_confirms_it_with_the_solver(question):
    truth = truth_mould_temp(question)
    async with connect("memory") as client:
        agent = Agent(client)
        result = await agent.plan_sweep(question)
    assert -question.resolution_c < result["answer_c"] - truth <= 0
    assert result["solver_at_answer_s"] <= question.target_s < result["solver_at_next_s"]
    assert result["physics_checks_passed"]
    summary = agent.log.summary()
    assert summary["tool_calls"] <= 9 and summary["refusals"] == 0
    if question.name == "leaves_box":
        sweeps = [c for c in agent.log.calls if c["tool"] == "sweep_parameter"]
        assert all(c["sources"].get("solver", 0) > 0 for c in sweeps)


async def test_stdio_server_lists_tools_and_answers_like_in_memory():
    async with connect("stdio") as a, connect("memory") as b:
        tools = {t.name for t in (await a.list_tools()).tools}
        assert tools == {
            "describe_model",
            "run_solver",
            "predict_cooling",
            "sweep_parameter",
            "check_physics",
            "compare_with_solver",
        }
        ra = await call(a, "predict_cooling", {**QUESTIONS[0].fixed, "mould_temp_c": 44.0})
        rb = await call(b, "predict_cooling", {**QUESTIONS[0].fixed, "mould_temp_c": 44.0})
        assert ra.envelope["answer"] == rb.envelope["answer"] and ra.envelope["result_id"] == rb.envelope["result_id"]
        bad = await call(a, "predict_cooling", {**QUESTIONS[0].fixed, "mould_temp_c": 120.0})
        assert bad.is_error and bad.envelope["refusal"]["code"] == "invalid_input"


async def test_two_server_processes_give_byte_identical_answers():
    async with connect("stdio") as first, connect("stdio") as second:
        det = await correctness.determinism(first, second)
    assert det["same_in_second_process"] == det["same_when_repeated"] == det["calls"]
    assert det["repeats_served_from_store"] == det["calls"] and det["solver_runs_on_repeat"] == 0


async def test_session_runner_records_every_plan():
    res = await session.run(transport="memory", questions=QUESTIONS[:1])
    runs = {r["plan"]: r for r in res["questions"][0]["runs"]}
    assert set(runs) == {"sweep", "points", "solver"}
    assert all(r["within_resolution"] for r in runs.values())
    assert runs["sweep"]["tool_calls"] < runs["points"]["tool_calls"]
