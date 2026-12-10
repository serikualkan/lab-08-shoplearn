# ShopLearn — Lab 08

A deterministic, resumable tabular Q-learning program for the inventory shop simulation. Requires **Python 3.12**.

## Setup

```bash
python -m venv .venv
# Windows CMD:
.venv\Scripts\activate.bat
# macOS/Linux:
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Run the instructor checks and project tests

```bash
python -m pytest -q
```

## Train, resume, and evaluate

```bash
python -m shoplearn train --fee 200 --days 3000 --seed 7 --out run.json
python -m shoplearn evaluate run.json
python -m shoplearn train --fee 200 --days 1000 --seed 7 --resume run.json --out continued.json
python -m shoplearn evaluate continued.json
```

`--fee` is the delivery fixed cost in tenge. `--alpha` defaults to `0.5`, `--half-life` to `50`, and `--epsilon` to `0.2`. Use `--half-life inf` for a constant step size. On resume, the saved hyperparameters apply; if supplied again, they must match.

## Compare strategies

```bash
python -m shoplearn compare --fee 200 --days 3000 --n-seeds 5
```

This runs the supplied order-up-to sweep, value iteration, and Q-learning comparison using seeds `0` through `K-1`.

## Checkpoints

A checkpoint stores the Q table, per-state/action visit counts, environment state (including demand RNG state), agent RNG state, total trained days, and training settings. It is written atomically. The original `lab08_core.py` is kept unchanged.
