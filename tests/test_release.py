"""Quick checks, about one minute. `scripts/rescore.py` repeats the full evaluations."""
import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
NETWORKS, RESULTS = ROOT / "networks", ROOT / "results"


def read(path):
    return json.loads(path.read_text())


# ------------------------------------------------------------------------------------------------------ records
def test_index_matches_results():
    rows = list(csv.DictReader(open(NETWORKS / "index.csv")))
    for domain in ("odor", "rules", "nav", "walk"):
        record = read(RESULTS / domain / "held_out.json")["networks"]
        mine = {r["network"]: r["passed"] == "True" for r in rows if r["domain"] == domain}
        assert mine == {k: v["passed"] for k, v in record.items()}


@pytest.mark.parametrize("domain, model, passed, total, accuracy", [
    ("odor", "gpt", 14, 16, 89.0), ("odor", "gemini", 16, 16, 100.0), ("nav", "gpt", 19, 30, 97.3),
    ("nav", "gemini", 6, 10, 97.0), ("walk", "gpt", 8, 20, 75.2), ("walk", "gemini", 2, 10, 30.0)])
def test_paper_table(domain, model, passed, total, accuracy):
    rows = [r for r in csv.DictReader(open(NETWORKS / "index.csv"))
            if r["domain"] == domain and r["model"].startswith(model)]
    assert (sum(r["passed"] == "True" for r in rows), len(rows)) == (passed, total)
    assert 100 * np.mean([float(r["task_accuracy"]) for r in rows]) == pytest.approx(accuracy, abs=.06)


# ------------------------------------------------------------------------------------------------------ odor
def test_odor_build_and_choose():
    from nsp.odor import sandbox, stimuli
    from nsp.odor.network import compile_network, kernel, simulate
    from nsp.odor.scoring import choices
    folder = NETWORKS / "odor/gpt-6-astra_01"
    spec = sandbox.build((folder / "code.py").read_text())
    assert spec == read(folder / "network.json")
    net = compile_network(spec)
    events, answers, _ = stimuli.context_panel(7, "intact", 0)
    out = simulate(net, events, 50, backend="numpy")
    assert (choices(out[:, 2:]) == answers).mean() > .95
    if kernel():
        assert np.array_equal(out, simulate(net, events, 50, backend="c"))


def test_odor_rejects_unsafe_code():
    from nsp.odor import sandbox
    with pytest.raises(ValueError):
        sandbox.build("import os\ndef build():\n    return {}\n")


# ------------------------------------------------------------------------------------------------------ navigation
def test_nav_build_and_score():
    from nsp.nav import network, sandbox, tasks
    from nsp.nav.cells import cell_table
    name = "gpt-6-astra_01"
    record = read(RESULTS / "nav/held_out.json")
    net = network.load(NETWORKS / f"nav/{name}/network.npz", cell_table("K2"))
    built = sandbox.build((NETWORKS / f"nav/{name}/code.py").read_text(), "K2")
    assert abs(built.w_chem - net.w_chem).max() < 1e-12 and abs(built.g_gap - net.g_gap).max() < 1e-12
    cases = [c for c in tasks.held_out_cases("K2", record["panels"]["gpt"]) if c["family"] == "F3"]
    assert len(cases) == 20
    out = tasks.evaluate(net, "K2", cases, steps_ms=(10.,))
    assert out["tests"]["F3"]["passes"]["10ms"][0] == record["networks"][name]["passes"]["F3"]["10ms"]


def test_nav_edit():
    from nsp.nav import editing, network
    from nsp.nav.cells import cell_table
    folder = NETWORKS / "edits/circuit_01"
    net = network.load(folder / "network.npz", cell_table("K1"))
    edit = read(folder / "edit_gpt-6.1-sol.json")
    new, size = editing.apply_edit(net, edit)
    assert size["cells"] <= editing.MAX_CELLS and size["connections"] <= editing.MAX_CONNECTIONS
    assert abs(new.w_chem - net.w_chem).nnz > 0
    with pytest.raises(ValueError):
        editing.apply_edit(net, dict(edit, chem_edits=[dict(src=0, dst=0, weight=1.)]))


# ------------------------------------------------------------------------------------------------------ walking
def test_walk_build_and_step():
    pytest.importorskip("mujoco")
    from nsp.walk import network, sandbox, tasks
    from nsp.walk.body import Body, MotorReadout, SensoryEncoder
    from nsp.walk.stepper import NeuralStepper
    from nsp.walk.stimuli import Timeline
    folder = NETWORKS / "walk/gpt-6-astra_07"
    net = network.load(folder / "network.npz")
    built = sandbox.build((folder / "code.py").read_text())
    assert (built.weights != net.weights).nnz == 0
    cases = tasks.held_out_cases(read(RESULTS / "walk/held_out.json")["panel"])
    assert len(cases) == 320
    body, cells = Body(Timeline(cases[0]), 5e-5), NeuralStepper(net)
    encode, readout, torque = SensoryEncoder(1), MotorReadout(net.kind), np.zeros(42)
    for _ in range(400):                              # 0.1 s
        fired, release = cells.step(encode(body.observe(), 2.5e-4))
        body.advance(torque, 5)
        torque = readout(fired, release, 2.5e-4)
    assert body.time_s == pytest.approx(.1) and np.abs(torque).max() > 0


def test_walking_score_command(monkeypatch):
    pytest.importorskip("mujoco")
    from nsp import command
    from nsp.walk import episode, tasks
    stub = dict(valid=True, passed=True, checks={}, metrics={}, state=None)
    monkeypatch.setattr(episode, "run_trial", lambda net, case: stub)
    case = next(c for c in tasks.held_out_cases("demo") if c["family"] == "H4")
    row = command._walk((NETWORKS / "walk/gpt-6-astra_07/network.npz", case))
    total = tasks.summarize([row])
    assert row["id"] == case["id"] and total["tests"]["H4"][case["split"]] == 1 and total["passed"] is None


def test_score_command_reaches_its_workers():
    """A K2 network is not valid at K0. The workers must load, find that out and report it, and not hang."""
    run = subprocess.run([sys.executable, "-m", "nsp", "score", "nav", str(NETWORKS / "nav/gpt-6-astra_01/network.npz"),
                          "--level", "K0", "--jobs", "2"], cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert run.returncode == 1 and "ValueError: input_gain must be 0" in run.stderr


def test_walking_records_add_up():
    from nsp.walk import tasks
    cases = {c["id"]: c for c in tasks.held_out_cases(read(RESULTS / "walk/held_out.json")["panel"])}
    for name, record in read(RESULTS / "walk/held_out.json")["networks"].items():
        trials = [json.loads(t) for t in open(RESULTS / f"walk/trials/{name}.jsonl")]
        total = tasks.summarize([dict(cases[t["id"]], **t) for t in trials])
        assert (total["passed"], total["task_accuracy"]) == (record["passed"], pytest.approx(record["task_accuracy"]))
