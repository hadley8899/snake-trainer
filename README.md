# Snake AI (DQN) - Python + PyTorch + Pygame

A reinforcement learning project where a Snake agent learns with Deep Q-Learning (no Gymnasium / SB3).

## Features

- Custom Snake environment in Pygame
- Deep Q-Network (DQN) in PyTorch
- Experience replay
- Target network updates for more stable training
- Epsilon-greedy exploration with decay
- Resume training from last checkpoint
- Two food types:
  - Normal food (always present)
  - Juicy food (high-value, temporary, expires)

## Project Structure

```text
snake-ai/
  requirements.txt
  train.py
  play.py
  README.md
  src/
    __init__.py
    game.py
    agent.py
    model.py
    helper.py
  models/
    best_model.pth
    latest_model.pth
    training_state.json
```

## Requirements

- Python 3.11+ (recommended: 3.11)
- Ubuntu/Linux, macOS, or Windows

If you are on Python 3.14 and `pygame` fails to build, use Python 3.11 for better wheel support.

## Setup

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
pip install -r requirements.txt
```

## Train

Headless (fastest):

```bash
python train.py
```

Headless with multiple concurrent games feeding one shared DQN:

```bash
python train.py --games 8 --no-plot
```

Headless with per-environment exploration spread:

```bash
python train.py --games 8 --epsilon-spread --min-env-epsilon 0.01 --max-env-epsilon 0.8 --no-plot
```

With game rendering:

```bash
python train.py --render --speed 30
```

Render multiple concurrent games in one tiled window:

```bash
python train.py --games 8 --render --speed 30
```

Start fresh (ignore checkpoints):

```bash
python train.py --no-resume
```

### Checkpoints

Training saves to `models/`:

- `latest_model.pth`: overwritten each completed game
- `best_model.pth`: updated when record improves
- `training_state.json`: games played, record, score history

By default, `train.py` resumes from `latest_model.pth` if present.

## Watch a Trained Model

```bash
python play.py --model models/best_model.pth
```

## How Learning Works (short version)

- State: 43 features, including immediate danger, direction, food vectors, wall distances,
  free-space rays, action-relative free space, reachable area after each candidate move,
  tail movement, snake length, timeout progress, and juicy-food context.
- Actions: `[straight, right, left]`
- Rewards:
  - `+10` normal food
  - `+16` juicy food
  - `-10` collision / timeout death
  - small shaping for moving toward/away from target food
- The target food for state/reward shaping is the closer of normal/juicy food when juicy food is active,
  otherwise normal food.
- `--games N` runs N independent headless Snake environments in one process. They share
  the same agent, model, target network, and replay buffer, so training collects experience
  faster without requiring multiprocessing.
- `--render --games N` draws those environments in one tiled pygame window.
- `--epsilon-spread` gives each environment a different fixed exploration rate between
  `--min-env-epsilon` and `--max-env-epsilon` while still training one shared model.

## Notes

- Rendering is useful for debugging behavior, but slows training.
- Existing checkpoints from older state sizes are intentionally ignored as incompatible;
  start with `--no-resume` after changing state features.
- Mean score can plateau; improvement often comes in jumps.
- For Wayland issues with window display, try:

```bash
SDL_VIDEODRIVER=x11 python train.py --render
```
