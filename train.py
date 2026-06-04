from __future__ import annotations

import argparse
import json
import math
import os

import pygame

from src.agent import Agent, TARGET_UPDATE_GAMES
from src.game import BG_DARK, BOARD_BORDER, WHITE, SnakeGame
from src.helper import plot


TRAINING_STATE_PATH = "models/training_state.json"
LATEST_MODEL_PATH = "models/latest_model.pth"


class MultiGameRenderer:
    def __init__(self, games, speed, max_width=1600, max_height=1000, padding=8, label_height=24):
        pygame.init()
        pygame.display.set_caption("Snake AI Training")
        self.games = games
        self.speed = speed
        self.padding = padding
        self.label_height = label_height
        self.font = pygame.font.Font(None, 22)
        self.clock = pygame.time.Clock()
        self.board_width = games[0].width
        self.board_height = games[0].height
        self.cols, self.rows, self.scale = self._best_layout(len(games), max_width, max_height)
        self.scaled_board_width = max(1, int(self.board_width * self.scale))
        self.scaled_board_height = max(1, int(self.board_height * self.scale))
        self.tile_width = self.scaled_board_width
        self.tile_height = self.label_height + self.scaled_board_height
        window_width = self.padding + self.cols * (self.tile_width + self.padding)
        window_height = self.padding + self.rows * (self.tile_height + self.padding)
        self.display = pygame.display.set_mode((window_width, window_height))
        self.board_surfaces = [
            pygame.Surface((self.board_width, self.board_height)) for _ in self.games
        ]

    def _best_layout(self, num_games, max_width, max_height):
        best = None
        for cols in range(1, num_games + 1):
            rows = math.ceil(num_games / cols)
            available_width = (max_width - self.padding * (cols + 1)) / cols
            available_height = (max_height - self.padding * (rows + 1)) / rows - self.label_height
            if available_width <= 0 or available_height <= 0:
                continue
            scale = min(1.0, available_width / self.board_width, available_height / self.board_height)
            candidate = (scale, -rows, -cols, cols, rows)
            if best is None or candidate > best:
                best = candidate
        if best is None:
            return num_games, 1, 0.1
        return best[3], best[4], best[0]

    def render(self):
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                raise SystemExit

        self.display.fill(BG_DARK)
        for index, game in enumerate(self.games):
            col = index % self.cols
            row = index // self.cols
            x = self.padding + col * (self.tile_width + self.padding)
            y = self.padding + row * (self.tile_height + self.padding)

            label = self.font.render(f"Env {index + 1}  Score {game.score}", True, WHITE)
            self.display.blit(label, (x, y + 3))

            board_surface = self.board_surfaces[index]
            game.draw(board_surface)
            if self.scale == 1.0:
                scaled_board = board_surface
            else:
                scaled_board = pygame.transform.smoothscale(
                    board_surface,
                    (self.scaled_board_width, self.scaled_board_height),
                )
            board_rect = pygame.Rect(x, y + self.label_height, self.scaled_board_width, self.scaled_board_height)
            self.display.blit(scaled_board, board_rect)
            pygame.draw.rect(self.display, BOARD_BORDER, board_rect, width=1)

        pygame.display.flip()
        self.clock.tick(self.speed)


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


def _env_epsilon(base_epsilon, game_index, num_games, epsilon_spread, min_env_epsilon, max_env_epsilon):
    if not epsilon_spread:
        return base_epsilon
    if num_games == 1:
        return min_env_epsilon
    fraction = game_index / (num_games - 1)
    return min_env_epsilon + fraction * (max_env_epsilon - min_env_epsilon)


def train(
    render=False,
    speed=40,
    resume=True,
    num_games=1,
    plot_enabled=True,
    epsilon_spread=False,
    min_env_epsilon=0.01,
    max_env_epsilon=0.8,
):
    if num_games < 1:
        raise ValueError("num_games must be at least 1")
    if min_env_epsilon < 0 or max_env_epsilon > 1 or min_env_epsilon > max_env_epsilon:
        raise ValueError("Expected 0 <= min_env_epsilon <= max_env_epsilon <= 1")

    scores = []
    mean_scores = []
    total_score = 0
    record = 0
    agent = Agent()
    games = [SnakeGame(render=False, speed=speed) for _ in range(num_games)]
    renderer = MultiGameRenderer(games, speed) if render else None

    if resume and os.path.exists(LATEST_MODEL_PATH):
        if agent.load(LATEST_MODEL_PATH):
            saved = _load_training_state()
            if saved is not None:
                agent.n_games = int(saved.get("n_games", 0))
                record = int(saved.get("record", 0))
                total_score = float(saved.get("total_score", 0))
                scores = list(saved.get("scores", []))
                mean_scores = list(saved.get("mean_scores", []))
                if plot_enabled and scores and mean_scores:
                    plot(scores, mean_scores)
            print(f"Resumed from {LATEST_MODEL_PATH} (games: {agent.n_games}, record: {record})")
        else:
            print("Checkpoint is incompatible with current state size. Starting a fresh run.")

    while True:
        for game_index, game in enumerate(games):
            state_old = game.get_state()
            agent.update_epsilon()
            env_epsilon = _env_epsilon(
                agent.epsilon,
                game_index,
                num_games,
                epsilon_spread,
                min_env_epsilon,
                max_env_epsilon,
            )
            final_move = agent.get_action(state_old, explore=True, epsilon=env_epsilon)
            mean_score = total_score / agent.n_games if agent.n_games > 0 else 0.0
            if render:
                game.set_hud(
                    [
                        f"Env: {game_index + 1}/{num_games}",
                        f"Game: {agent.n_games + 1}",
                        f"Epsilon: {env_epsilon:.3f}",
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

                env_label = f" | Env {game_index + 1}/{num_games}" if num_games > 1 else ""
                print(f"Game {agent.n_games}{env_label} | Score {score} | Record {record}")

                scores.append(score)
                total_score += score
                mean_score = total_score / agent.n_games
                mean_scores.append(mean_score)
                _save_training_state(agent.n_games, record, total_score, scores, mean_scores)
                if plot_enabled:
                    plot(scores, mean_scores)

        if renderer is not None:
            renderer.render()


def parse_args():
    parser = argparse.ArgumentParser(description="Train a Snake DQN agent.")
    parser.add_argument("--render", action="store_true", help="Render the game window while training")
    parser.add_argument("--speed", type=int, default=40, help="Game FPS when rendering")
    parser.add_argument("--no-resume", action="store_true", help="Start training from scratch")
    parser.add_argument("--games", type=int, default=1, help="Number of concurrent headless games")
    parser.add_argument("--no-plot", action="store_true", help="Disable live matplotlib training plot")
    parser.add_argument(
        "--epsilon-spread",
        action="store_true",
        help="Use fixed per-environment epsilon values spread from min to max",
    )
    parser.add_argument("--min-env-epsilon", type=float, default=0.01, help="Lowest epsilon when using --epsilon-spread")
    parser.add_argument("--max-env-epsilon", type=float, default=0.8, help="Highest epsilon when using --epsilon-spread")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train(
        render=args.render,
        speed=args.speed,
        resume=not args.no_resume,
        num_games=args.games,
        plot_enabled=not args.no_plot,
        epsilon_spread=args.epsilon_spread,
        min_env_epsilon=args.min_env_epsilon,
        max_env_epsilon=args.max_env_epsilon,
    )
