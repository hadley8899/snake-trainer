from __future__ import annotations

import argparse
import os

from src.agent import Agent
from src.game import SnakeGame


def play(model_path):
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found: {model_path}")

    agent = Agent()
    if not agent.load(model_path):
        raise RuntimeError(
            "Model checkpoint is incompatible with the current network input size. "
        )
    game = SnakeGame(render=True, speed=30)

    while True:
        state = game.get_state()
        action = agent.get_action(state, explore=False)
        reward, done, score = game.play_step(action)
        if done:
            print(f"Game over | Score: {score} | Reward: {reward}")
            game.reset()


def parse_args():
    parser = argparse.ArgumentParser(description="Play Snake using a trained DQN model.")
    parser.add_argument("--model", default="models/best_model.pth", help="Path to .pth model file")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    play(args.model)
