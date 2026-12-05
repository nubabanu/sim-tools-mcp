# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Zuhal Karadavut

"""The committed result files say what the README says, and what the tests demand."""

from __future__ import annotations

from bench.readme import BEGIN, END, ROOT, load, render


def test_readme_block_is_rendered_from_the_result_files():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    block = readme.split(BEGIN, 1)[1].split(END, 1)[0].strip("\n")
    assert block == render(load(ROOT / "results"))


def test_committed_results_meet_the_bar():
    r = load(ROOT / "results")
    assert r["correctness"]["mismatches"] == [] and r["correctness"]["checked"] == r["correctness"]["equal"]
    det = r["correctness"]["determinism"]
    assert det["same_in_second_process"] == det["calls"]
    s = r["safety"]
    assert s["battery"]["as_expected"] == s["battery"]["calls"]
    assert s["battery"]["silent_surrogate_answers"] == s["fuzz"]["silent_surrogate_answers"] == 0
    assert s["fuzz"]["mismatches"] == []
    assert s["guard_v1"]["returned_answers_failing_a_check"] == s["guard_int8"]["returned_answers_failing_a_check"] == 0
    for q in r["agent_session"]["questions"]:
        assert all(run["within_resolution"] for run in q["runs"])


def test_readme_has_no_em_or_en_dashes():
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "\u2014" not in text and "\u2013" not in text
