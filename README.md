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

## What you can do with a network

- **Predict from the wiring.** Shown only the neurons and weights, a language model can point to the cells that hold a memory and the synapses that drive a behavior, before anything is simulated ([prompt](prompts/read_walking.txt)).
- **Edit one behavior.** Cut the synapses that make a walker pause, and it walks past the threat with its gait intact ([code](nsp/walk/circuits.py)).
- **Add a rule.** A small change to the weights teaches a navigator to ignore a brief cue and follow a long one, while it keeps everything it could do before ([prompt](prompts/edit_example.txt), [code](nsp/nav/editing.py)).
- **Reuse a module.** Move the odor recognizer of one network into another, with no retraining ([code](nsp/odor/transplant.py)).

Try them:

```bash
# swap the memory and cut the pause that a model found in a walker
python scripts/rescore.py circuits --networks "walk/gpt-6-astra_07"

# add the cue rule to a navigator
python scripts/rescore.py edits --networks "circuit_01"

# move an odor recognizer from one network to another
python scripts/rescore.py transplant --networks "odor/gpt-6-astra_01 -> gemini-4-neon_01"
```

## Reproducing the results

The networks are in [`networks/`](networks) and their scores in [`results/`](results). Print the main comparison, or simulate every network again on the same held-out cases:

```bash
python scripts/tables.py 1          # accuracy on the three tasks
python scripts/rescore.py odor      # or nav, walk
```

The code that trains the baselines is in [`baselines/`](baselines).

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
