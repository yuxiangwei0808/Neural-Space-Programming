<div align="center">

<h1>Neural Space Programming</h1>

<h3>Compiling Natural Language into Biological Neural Systems</h3>

Yuxiang Wei · Zundong Wu · Weiyu Sun · Qizhen Lan · Yanteng Zhang · Vince D. Calhoun

[![arXiv](https://img.shields.io/badge/arXiv-coming_soon-b31b1b)](#citation) [![License: MIT](https://img.shields.io/badge/License-MIT-0f766e)](LICENSE) [![Python 3.9+](https://img.shields.io/badge/Python-3.9+-1d4ed8)](pyproject.toml)

<img src="assets/teaser.gif" width="100%" alt="A written description, the wiring code a language model wrote from it, and a simulated fly driven by the resulting network">

<sub>Excerpts from one held-out trial of a network written by GPT-6 Astra. The traces show its own memory and pause neurons.</sub>

</div>

**Describe a behavior, and a language model writes the wiring of a neural system that does it.** The code runs once and leaves a fixed network of neurons and synapses. That network then senses and acts on its own in simulation, with no language model, no training and no weight changes. This repository has the simulators, the prompts and the networks for three tasks: learning which odor is rewarded, navigating from memory, and walking on six legs.

## Installation

```bash
git clone https://github.com/yuxiangwei0808/Neural-Space-Programming.git
cd Neural-Space-Programming
pip install -e ".[walk]"      # leave out [walk] if you do not need the walking simulator
```

Linux is needed to run wiring code, because it runs in a sandbox.

## Quick start

Compile wiring code into a network, then test it on new cases:

```bash
python -m nsp build nav networks/nav/gpt-6-astra_01/code.py -o my_network.npz
python -m nsp score nav my_network.npz --jobs 4
```

Use `odor`, `nav` or `walk` for the three tasks. To try your own model, send it a prompt from [`prompts/`](prompts) and build the code it returns.

## Reproducing the paper

`scripts/tables.py` prints the NSP results of Tables 1 to 6 from the recorded scores in [`results/`](results). `scripts/rescore.py` simulates the networks again on the same held-out cases and lists any score that differs.

### Table 1: NSP against training

```bash
python scripts/tables.py 1                 # print the NSP rows
python scripts/rescore.py odor --jobs 8    # simulate the 32 odor networks again
python scripts/rescore.py nav --jobs 8     # the 40 navigation networks
python scripts/rescore.py walk --jobs 8    # the 30 walkers, first trial of each test
```

Add `--per-set 40` to run every walking trial. The trained rows need a GPU. This trains and scores one navigation network, and [`baselines/`](baselines) has the other tasks and all seeds:

```bash
pip install -e ".[baselines]"
python baselines/nav.py --seed 0 --out runs/nav
python baselines/score.py nav runs/nav/seed_00.npz
```

### What NSP can do, and where it is in the code

| NSP can | Paper | Code | `scripts/rescore.py` |
|:--|:--|:--|:--|
| build networks that learn, navigate and respond to threats | Table&nbsp;1, Figure&nbsp;2 | [`nsp/odor`](nsp/odor), [`nsp/nav`](nsp/nav), [`nsp/walk`](nsp/walk) | `odor`, `nav`, `walk` |
| follow the rule written in the prompt | Table&nbsp;2 | [`prompts/odor_rule_*.txt`](prompts), [`nsp/odor/rules.py`](nsp/odor/rules.py) | `rules` |
| build networks whose parts can be found from the weights alone | Table&nbsp;3 | [`prompts/read_*.txt`](prompts), `circuits.py` of each task | `circuits` |
| build different circuits for the same behavior | Figure&nbsp;3 | `code.py` and the network of each run in [`networks/`](networks) | |
| change one behavior with a small circuit edit | Table&nbsp;4, Figure&nbsp;4 | `swap` and `cut` in [`odor`](nsp/odor/circuits.py), [`nav`](nsp/nav/circuits.py), [`walk`](nsp/walk/circuits.py) | `circuits` |
| add a behavior to an existing network | Table&nbsp;5 | [`prompts/edit_example.txt`](prompts/edit_example.txt), [`nsp/nav/editing.py`](nsp/nav/editing.py) | `edits` |
| move a module between networks, and repair the transfer | Table&nbsp;6, Figure&nbsp;5 | `transplant` in [`odor`](nsp/odor/transplant.py), [`nav`](nsp/nav/transplant.py), [`walk`](nsp/walk/transplant.py) | `transplant` |

`--networks` picks networks by name, for example one transfer between two navigators:

```bash
python scripts/rescore.py transplant --networks "nav/gpt-6-astra_01 -> gemini-4-neon_03"
```

## Citation

```bibtex
@article{wei2026neural,
  title  = {Neural Space Programming: Compiling Natural Language into Biological Neural Systems},
  author = {Wei, Yuxiang and Wu, Zundong and Sun, Weiyu and Lan, Qizhen and Zhang, Yanteng and Calhoun, Vince D.},
  year   = {2026}
}
```

## Acknowledgments

The fly body comes from [FlyGym](https://github.com/NeLy-EPFL/flygym), and the neuron names and transmitters from [OpenWorm](https://openworm.org). See [THIRD_PARTY.md](THIRD_PARTY.md). Our code is under the [MIT license](LICENSE).
