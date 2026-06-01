from __future__ import annotations

import argparse
import json
import os

from src.agent import Agent, TARGET_UPDATE_GAMES
from src.game import SnakeGame
from src.helper import plot


TRAINING_STATE_PATH = "models/training_state.json"
LATEST_MODEL_PATH = "models/latest_model.pth"


def _load_training_state():
    if not os.path.exists(TRAINING_STATE_PATH):
        return None
    with open(TRAINING_STATE_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def _save_training_state(n_games, record, total_score, scores, mean_scores):
    os.makedirs("models", exist_ok=True)
    data = {
        "n_games": n_games,
        "record": record,
        "total_score": total_score,
        "scores": scores,
        "mean_scores": mean_scores,
    }
    with open(TRAINING_STATE_PATH, "w", encoding="utf-8") as f:
        json.dump(data, f)


def train(render=False, speed=40, resume=True):
    scores = []
    mean_scores = []
    total_score = 0
    record = 0
    agent = Agent()
    game = SnakeGame(render=render, speed=speed)

    if resume and os.path.exists(LATEST_MODEL_PATH):
        if agent.load(LATEST_MODEL_PATH):
            saved = _load_training_state()
            if saved is not None:
                agent.n_games = int(saved.get("n_games", 0))
                record = int(saved.get("record", 0))
                total_score = float(saved.get("total_score", 0))
                scores = list(saved.get("scores", []))
                mean_scores = list(saved.get("mean_scores", []))
                if scores and mean_scores:
                    plot(scores, mean_scores)
            print(f"Resumed from {LATEST_MODEL_PATH} (games: {agent.n_games}, record: {record})")
        else:
            print("Checkpoint is incompatible with current state size. Starting a fresh run.")

    while True:
        state_old = game.get_state()
        agent.update_epsilon()
        final_move = agent.get_action(state_old, explore=True)
        mean_score = total_score / agent.n_games if agent.n_games > 0 else 0.0
        game.set_hud(
            [
                f"Game: {agent.n_games + 1}",
                f"Epsilon: {agent.epsilon:.3f}",
                f"Record: {record}",
                f"Mean: {mean_score:.2f}",
            ]
        )
        reward, done, score = game.play_step(final_move)
        state_new = game.get_state()

        agent.train_short_memory(state_old, final_move, reward, state_new, done)
        agent.remember(state_old, final_move, reward, state_new, done)

        if done:
            game.reset()
            agent.n_games += 1
            agent.train_long_memory()
            if agent.n_games % TARGET_UPDATE_GAMES == 0:
                agent.update_target_model()
            agent.model.save("latest_model.pth")

            if score > record:
                record = score
                agent.model.save("best_model.pth")

            print(f"Game {agent.n_games} | Score {score} | Record {record}")

            scores.append(score)
            total_score += score
            mean_score = total_score / agent.n_games
            mean_scores.append(mean_score)
            _save_training_state(agent.n_games, record, total_score, scores, mean_scores)
            plot(scores, mean_scores)


def parse_args():
    parser = argparse.ArgumentParser(description="Train a Snake DQN agent.")
    parser.add_argument("--render", action="store_true", help="Render the game window while training")
    parser.add_argument("--speed", type=int, default=40, help="Game FPS when rendering")
    parser.add_argument("--no-resume", action="store_true", help="Start training from scratch")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train(render=args.render, speed=args.speed, resume=not args.no_resume)
