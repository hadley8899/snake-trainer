from __future__ import annotations

from collections import deque
import random
import torch

from src.model import LinearQNet, QTrainer
from src.game import STATE_SIZE


MAX_MEMORY = 100_000
BATCH_SIZE = 1000
LR = 0.001
TARGET_UPDATE_GAMES = 10
EPSILON_START = 1.0
EPSILON_MIN = 0.01
EPSILON_DECAY = 0.995


class Agent:
    def __init__(self):
        self.n_games = 0
        self.epsilon = EPSILON_START
        self.gamma = 0.9
        self.memory = deque(maxlen=MAX_MEMORY)
        self.model = LinearQNet(STATE_SIZE, 256, 3)
        self.target_model = LinearQNet(STATE_SIZE, 256, 3)
        self.update_target_model()
        self.trainer = QTrainer(self.model, self.target_model, lr=LR, gamma=self.gamma)

    def remember(self, state, action, reward, next_state, done):
        self.memory.append((state, action, reward, next_state, done))

    def train_long_memory(self):
        if len(self.memory) > BATCH_SIZE:
            mini_sample = random.sample(self.memory, BATCH_SIZE)
        else:
            mini_sample = self.memory

        states, actions, rewards, next_states, dones = zip(*mini_sample)
        self.trainer.train_step(states, actions, rewards, next_states, dones)

    def train_short_memory(self, state, action, reward, next_state, done):
        self.trainer.train_step(state, action, reward, next_state, done)

    def update_epsilon(self):
        self.epsilon = max(EPSILON_MIN, EPSILON_START * (EPSILON_DECAY ** self.n_games))

    def get_action(self, state, explore=True, epsilon=None):
        final_move = [0, 0, 0]
        explore_rate = self.epsilon if epsilon is None else epsilon
        if explore and random.random() < explore_rate:
            move = random.randint(0, 2)
            final_move[move] = 1
            return final_move

        state0 = torch.tensor(state, dtype=torch.float)
        prediction = self.model(state0)
        move = torch.argmax(prediction).item()
        final_move[move] = 1
        return final_move

    def load(self, model_path):
        try:
            self.model.load(model_path, map_location=torch.device("cpu"))
        except RuntimeError as exc:
            print(f"Could not load model from {model_path}: {exc}")
            return False
        self.update_target_model()
        return True

    def update_target_model(self):
        self.target_model.load_state_dict(self.model.state_dict())
        self.target_model.eval()
