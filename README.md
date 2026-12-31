<div align="center">

<h1>Neural Space Programming</h1>

<h3>Compiling Natural Language into Biological Neural Systems</h3>

[![Project page](https://img.shields.io/badge/Project-Page-0b6b57)](https://yuxiangwei0808.github.io/Neural-Space-Programming/) [![License: MIT](https://img.shields.io/badge/License-MIT-0f766e)](LICENSE) [![Python 3.9+](https://img.shields.io/badge/Python-3.9+-1d4ed8)](pyproject.toml)

<img src="assets/teaser.gif" width="640" alt="NSP builds circuits for odor learning, navigation and walking. Cutting the pause connection lets one walker pass a threat while the original stops.">

<sub>In this illustration, both walkers face the same threat. Only the one with the intact pause pathway stops.</sub>

</div>

**Describe a behavior, and a language model writes the wiring code for a simulated neural circuit.** Once built, the circuit senses and acts on its own, without training or further model calls.

## Quick start

On Linux, build a navigator and test it on new cases.

```bash
git clone https://github.com/yuxiangwei0808/Neural-Space-Programming.git
cd Neural-Space-Programming
python -m pip install -e .
python -m nsp build nav networks/nav/gpt-6-astra_01/code.py -o my_network.npz
python -m nsp score nav my_network.npz --jobs 4
```

For walking, install MuJoCo with `python -m pip install -e ".[walk]"`. To try your own model, give it a [task prompt](prompts) and build the wiring code it returns.

## What NSP enables

- **[Predict from wiring](prompts/read_walking.txt).** Identify the walker’s pause pathway before simulation.
- **[Edit a behavior](nsp/walk/circuits.py).** Cut that pathway so the walker keeps moving past a threat.
- **[Add a rule](nsp/nav/editing.py).** Make the navigator ignore brief cues while keeping its six original behaviors.
- **[Reuse a module](nsp/odor/transplant.py).** Transfer an odor recognizer between networks without retraining.

<details>
<summary>Run the walking, navigation and odor examples</summary>

```bash
python scripts/rescore.py circuits --networks "walk/gpt-6-astra_07"
python scripts/rescore.py edits --networks "circuit_01"
python scripts/rescore.py transplant --networks "odor/gpt-6-astra_01 -> gemini-4-neon_01"
```

</details>

## Reproducing the results

Browse the [network index](networks/index.csv), [NSP results](results) and [trained baseline scores](results/baselines). Print all six summaries using just Python.

```bash
python scripts/tables.py
```

Run NSP evaluations with [`scripts/rescore.py`](scripts/rescore.py). The [baseline guide](baselines) explains how to train and score your own networks. Trained baseline weights are omitted.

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
