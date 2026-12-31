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
    ("nav", "gemini", 6, 10, 97.0), ("walk", "gpt", 8, 20, 75.3), ("walk", "gemini", 2, 10, 30.0)])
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


# ------------------------------------------------------------------------------------------------------ the paper's tables
def tables():
    import importlib.util
    spec = importlib.util.spec_from_file_location("tables", ROOT / "scripts/tables.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("number, rows", [
    (1, [["NSP (GPT)", "89.0%", "87.5% (14/16)"], ["NSP (Gemini)", "100.0%", "100.0% (16/16)"],
         ["BPTT", "42.4%", "0.0% (0/16)"],
         ["NSP (GPT)", "97.3%", "63.3% (19/30)"], ["NSP (Gemini)", "97.0%", "60.0% (6/10)"],
         ["BPTT (GPT cases)", "0.0%", "0.0% (0/30)"], ["BPTT (Gemini cases)", "0.0%", "0.0% (0/30)"],
         ["NSP (GPT)", "75.3%", "40.0% (8/20)"], ["NSP (Gemini)", "30.0%", "20.0% (2/10)"],
         ["PPO", "11.0%", "0.0% (0/15)"]]),
    (2, [["98.4%", "50.0%"], ["50.0%", "100.0%"]]),
    (3, [["100.0% (30/30)", "100.0% (30/30)", "96.7% (29/30)"], ["92.0% (46/50)", "88.0% (44/50)", "20.0% (10/50)"],
         ["62.5% (5/8)"] * 3]),
    (4, [["100.0%", "0.0%", "100.0%", "5.6%"], ["100.0%", "2.2%", "100.0%", "12.4%"], ["91.2%", "0.0%", "88.0%", "0.0%"]]),
    (5, [["100.0% (40/40)"] * 3, ["20.0% (8/40)", "72.5% (29/40)", "20.0% (8/40)"],
         ["55.0% (22/40)", "95.0% (38/40)", "55.0% (22/40)"]]),
    (6, [["71.9% (197/274)", "68.2% (101/148)", "100.0% (30/30)"], ["92.2% (142/154)", "94.4% (67/71)", "100.0% (12/12)"],
         ["100.0% (21/21)", "100.0% (11/11)", ""]])])
def test_tables_match_the_paper(number, rows):
    _, *mine = getattr(tables(), f"table_{number}")()
    assert [list(r)[-len(want):] for r, want in zip(mine, rows)] == rows and len(mine) == len(rows)


def test_baseline_records():
    odor = read(RESULTS / "baselines/odor.json")["networks"]
    for run in odor.values():
        context = run["context_joint"] >= 48 and run["declined_ties"] >= .75
        assert run["passed"] == (run["learning"] and context)

    nav = read(RESULTS / "baselines/nav.json")["networks"]
    for run in nav.values():
        assert set(run["panels"]) == {"gpt", "gemini"}
        for panel in run["panels"].values():
            assert panel["task_accuracy"] == panel["passes"]["G2"] / 20
            assert panel["passed"] == (min(panel["passes"].values()) >= 15)

    walk = read(RESULTS / "baselines/walk.json")["networks"]
    assert sum(name.endswith("_continued") for name in walk) == 5
    for run in walk.values():
        assert run["task_accuracy"] == run["tests"]["H4"]["nominal"] / 20
        walks = all(min(split.values()) >= 16 for split in run["tests"].values())
        remembers = run["memory"]["reset"] <= 24 and run["memory"]["recue"] >= 32
        assert run["passed"] == (walks and remembers)

    noisy = read(RESULTS / "baselines/odor_noisy.json")["networks"].values()
    assert len(noisy) == 16 and not any(r["passed"] for r in noisy)
    assert 100 * np.mean([r["task_accuracy"] for r in noisy]) == pytest.approx(76.9, abs=.05)


# ------------------------------------------------------------------------------------------------------ circuits, transplants
def test_odor_transplant():
    from nsp.odor.network import compile_network
    from nsp.odor.transplant import transplant
    folder = NETWORKS / "odor_recognizers"
    donor, recipient = ([read(folder / n / f) for f in ("network.json", "module.json")]
                        for n in ("gpt-6-astra_01", "gemini-4-neon_08"))
    new = transplant(*recipient, *donor)
    compile_network(new)
    kept = len(recipient[0]["neurons"]) - len(set(recipient[1]["cells"]) - set(recipient[1]["shared"]))
    assert len(new["neurons"]) == kept + len(donor[1]["cells"])


def test_nav_transplant_and_circuits():
    from nsp.nav import circuits, network, tasks, transplant
    from nsp.nav.cells import cell_table
    table, record = cell_table("K1"), read(RESULTS / "circuits/nav.json")["networks"]
    names = ("gpt-6-astra_01", "gemini-4-neon_03")
    donor, recipient = (network.load(NETWORKS / "nav_one_cue" / n / "network.npz", table) for n in names)
    memory = [record[f"nav_one_cue/{n}"]["network_and_code"]["cells"] for n in names]
    new = transplant.transplant(donor, memory[0], recipient, memory[1])
    cases = tasks.make_cases("F3", 1, 2, "test")
    assert tasks.evaluate(new, "K1", cases, steps_ms=(10.,))["tests"]["F3"]["passes"]["10ms"][0] == 2
    answer = record["nav_one_cue/gpt-6-astra_01"]["network_only"]
    cut = circuits.without(donor, answer["connections"])
    assert cut.w_chem.nnz + cut.g_gap.nnz < donor.w_chem.nnz + donor.g_gap.nnz


def test_walk_transplant():
    pytest.importorskip("mujoco")
    from nsp.walk import network
    from nsp.walk.transplant import module, transplant
    donor, recipient = (network.load(NETWORKS / "walk" / n / "network.npz") for n in ("gpt-6-astra_03", "gpt-6-astra_05"))
    new = transplant(donor, recipient)
    assert len(module(new)["inhibitory"]) == len(module(donor)["inhibitory"])
