"""CLI tests: argument parsing, summary math, and an end-to-end eval with fakes (no network, no dataset)."""

import json

import pytest

import main


def test_eval_defaults():
    args = main.build_parser().parse_args(["eval"])
    assert (args.tools, args.level, args.limit, args.offset, args.max_steps, args.repeats) == ("search", 1, 20, 0, 15, 1)
    assert args.models is None and not args.skip_files


def test_repeatable_model_flag_and_bad_choices():
    args = main.build_parser().parse_args(["eval", "-m", "a", "--model", "anthropic/b", "--tools", "none"])
    assert args.models == ["a", "anthropic/b"] and args.tools == "none"
    with pytest.raises(SystemExit):
        main.build_parser().parse_args(["eval", "--tools", "everything"])
    with pytest.raises(SystemExit):
        main.build_parser().parse_args([])  # a subcommand is required


def row(task_id, correct, steps=None, error=False, solvable=True):
    r = {"task_id": task_id, "correct": correct, "is_solvable": solvable}
    if steps is not None:
        r["steps"] = steps
    if error:
        r["error"] = "boom"
    return r


def test_summarize_over_repeats():
    problems = [{"task_id": "a", "file_name": ""}, {"task_id": "b", "file_name": "x.xlsx"}]
    runs = [
        {"m": [row("a", True, 2), row("b", False, 4)]},
        {"m": [row("a", False, 3), row("b", False, 15, error=True, solvable=None)]},
    ]
    s = main.summarize(runs, problems)["m"]
    assert s["scores"] == [1, 0] and s["mean_correct"] == 0.5 and (s["min_correct"], s["max_correct"]) == (0, 1)
    assert s["accuracy"] == 0.25
    assert s["errors"] == 0.5 and s["judged_solvable"] == 1.5      # averaged per repeat
    assert s["mean_steps"] == 6
    assert s["accuracy_without_file_problems"] == 0.5               # only problem "a", right 1 of 2 times


def test_summarize_baseline_rows_have_no_steps():
    s = main.summarize([{"m": [row("a", True)]}], [{"task_id": "a"}])["m"]
    assert s["mean_steps"] is None and s["accuracy"] == 1.0


@pytest.mark.parametrize("toolset", ["none", "search"])
def test_eval_end_to_end_with_fakes(monkeypatch, tmp_path, capsys, toolset):
    problems = [{"task_id": f"t{i}", "Question": "q", "Final answer": "a", "file_name": ""} for i in range(3)]
    seen = {}

    async def fake_run_experiment(probs, models, tools=None, max_steps=15):
        seen.setdefault("calls", []).append((len(probs), models, tools, max_steps))
        return {m: [row(p["task_id"], i == 0, steps=2) for i, p in enumerate(probs)] for m in models}

    monkeypatch.setattr(main, "load_problems", lambda *a: problems)
    monkeypatch.setattr(main, "RUNS_DIR", tmp_path)
    import agent.eval.gaia as gaia
    monkeypatch.setattr(gaia, "run_experiment", fake_run_experiment)

    code = main.main(["eval", "--tools", toolset, "-m", "x", "--repeats", "2", "--max-steps", "7", "--label", "my test"])
    assert code == 0
    expected_tools = None if toolset == "none" else ["calculator", "search_web"]
    assert [(n, m, t and [f.__name__ for f in t], s) for n, m, t, s in seen["calls"]] == [(3, ["x"], expected_tools, 7)] * 2

    [saved] = list(tmp_path.glob("*.json"))
    assert saved.name.endswith(f"_{toolset}-x-my_test.json")
    data = json.loads(saved.read_text())
    assert data["config"]["models"] == ["x"] and data["config"]["repeats"] == 2
    assert data["summary"]["x"]["scores"] == [1, 1] and len(data["runs"]) == 2
    assert {"commit", "dirty"} <= set(data["git"])
    assert "1.0/3" in capsys.readouterr().out


def test_search_toolset_is_calculator_and_search():
    import asyncio
    tools = asyncio.run(main.build_tools("search"))
    assert [t.__name__ for t in tools] == ["calculator", "search_web"]
    assert asyncio.run(main.build_tools("none")) is None


@pytest.mark.parametrize("toolset,remote", [("mcp", True), ("mcp-local", False)])
def test_mcp_toolsets_pick_remote_or_local_server(monkeypatch, toolset, remote):
    import asyncio
    import agent.tools as tools_mod

    seen = []

    async def fake_load(connection):
        seen.append(connection)
        return ["tool"]

    monkeypatch.setattr(tools_mod, "load_mcp_tools", fake_load)
    assert asyncio.run(main.build_tools(toolset)) == ["tool"]
    assert ("url" in seen[0]) is remote and ("command" in seen[0]) is (not remote)
