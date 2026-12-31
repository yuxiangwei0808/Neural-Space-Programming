# Trained baselines

Networks with the same neuron model and wiring limits, trained by backpropagation (odor, navigation) or PPO (walking).
Training needs Python 3.12 and, in practice, a GPU. Walking also needs many processor cores.

```bash
pip install -e ".[baselines]"

python baselines/odor.py --seed 0 --out runs/odor
python baselines/nav.py  --seed 0 --out runs/nav
python baselines/walk.py train  --seed 0 --out runs/walk_0 --workers 96
python baselines/walk.py select --seed 0 --out runs/walk_0 --workers 96
```

Add `--smoke` to the odor, navigation and `train` commands for a tiny run on a CPU. Then score a trained network on the
held-out cases of the paper:

```bash
python baselines/score.py odor runs/odor/seed_00.json
python baselines/score.py nav  runs/nav/seed_00.npz --panel gpt --jobs 2
python baselines/score.py walk runs/walk_0/seed_00.npz --per-set 1 --jobs 7
```

`task_accuracy` is the score that Table 1 averages over all seeds. For walking, `--per-set 20` covers all its trials.

The settings of the paper are the defaults. Odor ran with seeds 0 to 15, navigation with 0 to 29 and walking with 0 to 9.
Five more walking runs continued networks from an earlier simulator, so they cannot be repeated from the start.
`walk.py --resume` opens a Python pickle, so only use states that you saved yourself.
