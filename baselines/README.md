# Trained baselines

[Per-run scores](../results/baselines) are included for the trained networks. Run `python scripts/tables.py 1` from the repository root to compare them with NSP. The reported task accuracy averages all runs, including failures. Full pass requires meeting every criterion.

| Task | Training | Runs | Task accuracy measures |
| --- | --- | ---: | --- |
| [Odor learning](../results/baselines/odor.json) | BPTT | 16 | Correct paired choices across contexts at 50 ms |
| [Navigation](../results/baselines/nav.json) | BPTT | 30 | Combined task (G2), using the lower pass rate at 10 and 5 ms |
| [Walking](../results/baselines/walk.json) | PPO | 15 | Combined task (H4) under nominal conditions |
| [Noisy odors](../results/baselines/odor_noisy.json) | BPTT | 16 | Correct choices on altered odors at 50 ms |

The same 30 navigators ran on both the GPT and Gemini test cases. The walking runs include 10 trained from scratch and 5 continued from earlier training on the first five wirings. The noisy-odor runs are a separate experiment.

## Train and score a network

The scripts below train with backpropagation through time (BPTT) for odor context switching and navigation, and proximal policy optimization (PPO) for walking. Training needs Python 3.12 and, in practice, a GPU. Walking also needs many CPU cores.

```bash
pip install -e ".[baselines]"

python baselines/odor.py --seed 0 --out runs/odor
python baselines/nav.py  --seed 0 --out runs/nav
python baselines/walk.py train  --seed 0 --out runs/walk_0 --workers 96
python baselines/walk.py select --seed 0 --out runs/walk_0 --workers 96
```

For a quick CPU check, add `--smoke` to the training commands. To score a trained network on the original test cases, run the matching command below.

```bash
python baselines/score.py odor runs/odor/seed_00.json
python baselines/score.py nav  runs/nav/seed_00.npz --panel gpt --jobs 2
python baselines/score.py walk runs/walk_0/seed_00.npz --per-set 1 --jobs 7
```

For navigation, use `--panel gemini` to score the second set of cases. The walking example samples one trial per set. Use `--per-set 40` for all 320 trials, including the memory controls.

Odor and navigation runs use the checkpoint with the best development score. The five continued walking runs require earlier checkpoints, which are outside this release. Only load your own checkpoints with `walk.py --resume` because it opens a Python pickle.
