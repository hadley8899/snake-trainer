from __future__ import annotations

from collections import namedtuple
from enum import Enum
import random

import numpy as np
import pygame


class Direction(Enum):
    RIGHT = 1
    LEFT = 2
    UP = 3
    DOWN = 4


Point = namedtuple("Point", "x y")


WHITE = (240, 246, 255)
BG_DARK = (14, 18, 24)
GRID_LINE = (29, 38, 50)
BOARD_BORDER = (56, 72, 95)
SNAKE_BODY = (58, 167, 255)
SNAKE_HEAD = (112, 204, 255)
SNAKE_SHADOW = (10, 12, 16)
NORMAL_FOOD = (228, 72, 72)
NORMAL_FOOD_HIGHLIGHT = (248, 140, 140)
JUICY_FOOD = (255, 157, 44)
JUICY_FOOD_HIGHLIGHT = (255, 206, 120)
HUD_BG = (10, 14, 20, 185)
STATE_SIZE = 43


class SnakeGame:
    def __init__(
        self,
        width=640,
        height=480,
        block_size=20,
        speed=40,
        render=False,
        juicy_spawn_chance=0.01,
        juicy_lifetime_steps=120,
    ):
        self.width = width
        self.height = height
        self.block_size = block_size
        self.speed = speed
        self.render = render
        self.juicy_spawn_chance = juicy_spawn_chance
        self.juicy_lifetime_steps = juicy_lifetime_steps

        self.display = None
        self.clock = None
        self.font_main = None
        self.font_small = None
        if self.render:
            pygame.init()
            pygame.display.set_caption("Snake AI")
            self.display = pygame.display.set_mode((self.width, self.height))
            self.clock = pygame.time.Clock()
            self._init_fonts()

        self.direction = Direction.RIGHT
        self.head = None
        self.snake = []
        self.score = 0
        self.normal_food = None
        self.juicy_food = None
        self.juicy_timer = 0
        self.frame_iteration = 0
        self.hud_lines = []
        self.reset()

    def reset(self):
        self.direction = Direction.RIGHT
        center_x = self.width // 2
        center_y = self.height // 2
        self.head = Point(center_x, center_y)
        self.snake = [
            self.head,
            Point(center_x - self.block_size, center_y),
            Point(center_x - 2 * self.block_size, center_y),
        ]
        self.score = 0
        self.normal_food = None
        self.juicy_food = None
        self.juicy_timer = 0
        self.frame_iteration = 0
        self._place_normal_food()
        return self.get_state()

    def set_hud(self, lines):
        self.hud_lines = list(lines)

    def _init_fonts(self):
        if self.font_main is None:
            self.font_main = pygame.font.Font(None, 25)
        if self.font_small is None:
            self.font_small = pygame.font.Font(None, 21)

    def _random_free_point(self, excluded_points=None):
        excluded = set(excluded_points or [])
        while True:
            x = random.randint(0, (self.width - self.block_size) // self.block_size) * self.block_size
            y = random.randint(0, (self.height - self.block_size) // self.block_size) * self.block_size
            point = Point(x, y)
            if point in self.snake:
                continue
            if point in excluded:
                continue
            return point

    def _place_normal_food(self):
        excluded = [self.juicy_food] if self.juicy_food is not None else []
        self.normal_food = self._random_free_point(excluded_points=excluded)

    def _maybe_spawn_juicy_food(self):
        if self.juicy_food is not None:
            return
        if random.random() < self.juicy_spawn_chance:
            self.juicy_food = self._random_free_point(excluded_points=[self.normal_food])
            self.juicy_timer = self.juicy_lifetime_steps

    def _get_target_food(self):
        if self.juicy_food is None:
            return self.normal_food
        normal_distance = abs(self.head.x - self.normal_food.x) + abs(self.head.y - self.normal_food.y)
        juicy_distance = abs(self.head.x - self.juicy_food.x) + abs(self.head.y - self.juicy_food.y)
        return self.juicy_food if juicy_distance < normal_distance else self.normal_food

    def play_step(self, action):
        self.frame_iteration += 1

        if self.render:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    pygame.quit()
                    raise SystemExit

        target_food = self._get_target_food()
        prev_distance = abs(self.head.x - target_food.x) + abs(self.head.y - target_food.y)
        self._move(action)
        self.snake.insert(0, self.head)

        reward = -0.01  # small step penalty to discourage wandering
        game_over = False
        if self._is_collision() or self.frame_iteration > 100 * len(self.snake):
            game_over = True
            reward = -10
            return reward, game_over, self.score

        target_food = self._get_target_food()
        current_distance = abs(self.head.x - target_food.x) + abs(self.head.y - target_food.y)
        if current_distance < prev_distance:
            reward += 0.1
        elif current_distance > prev_distance:
            reward -= 0.1

        ate_food = False
        if self.head == self.normal_food:
            self.score += 1
            reward = 10
            ate_food = True
            self._place_normal_food()

        if self.juicy_food is not None and self.head == self.juicy_food:
            self.score += 2
            reward = 16
            ate_food = True
            self.juicy_food = None
            self.juicy_timer = 0

        if not ate_food:
            self.snake.pop()

        if self.juicy_food is not None:
            self.juicy_timer -= 1
            if self.juicy_timer <= 0:
                self.juicy_food = None
                self.juicy_timer = 0
        self._maybe_spawn_juicy_food()

        if self.render:
            self._update_ui()
            self.clock.tick(self.speed)

        return reward, game_over, self.score

    def _is_collision(self, point=None):
        if point is None:
            point = self.head

        if point.x > self.width - self.block_size or point.x < 0:
            return True
        if point.y > self.height - self.block_size or point.y < 0:
            return True
        if point in self.snake[1:]:
            return True
        return False

    def _update_ui(self):
        self.draw(self.display)
        pygame.display.flip()

    def draw(self, display):
        self._init_fonts()
        previous_display = self.display
        self.display = display
        self.display.fill(BG_DARK)
        self._draw_grid()
        self._draw_snake()
        self._draw_foods()
        self._draw_hud()
        self.display = previous_display

    def _draw_grid(self):
        for x in range(0, self.width, self.block_size):
            pygame.draw.line(self.display, GRID_LINE, (x, 0), (x, self.height), 1)
        for y in range(0, self.height, self.block_size):
            pygame.draw.line(self.display, GRID_LINE, (0, y), (self.width, y), 1)
        pygame.draw.rect(self.display, BOARD_BORDER, pygame.Rect(0, 0, self.width, self.height), width=2)

    def _draw_snake(self):
        for idx, point in enumerate(self.snake):
            body_rect = pygame.Rect(point.x, point.y, self.block_size, self.block_size)
            shadow_rect = body_rect.move(1, 2)
            pygame.draw.rect(self.display, SNAKE_SHADOW, shadow_rect, border_radius=6)
            color = SNAKE_HEAD if idx == 0 else SNAKE_BODY
            pygame.draw.rect(self.display, color, body_rect, border_radius=6)

        left_eye, right_eye = self._get_head_eyes(self.snake[0])
        pygame.draw.circle(self.display, WHITE, left_eye, 2)
        pygame.draw.circle(self.display, WHITE, right_eye, 2)

    def _get_head_eyes(self, head_point):
        cx = head_point.x + self.block_size // 2
        cy = head_point.y + self.block_size // 2
        offset = 4
        if self.direction == Direction.RIGHT:
            return (cx + offset, cy - 3), (cx + offset, cy + 3)
        if self.direction == Direction.LEFT:
            return (cx - offset, cy - 3), (cx - offset, cy + 3)
        if self.direction == Direction.UP:
            return (cx - 3, cy - offset), (cx + 3, cy - offset)
        return (cx - 3, cy + offset), (cx + 3, cy + offset)

    def _draw_foods(self):
        radius = max(4, self.block_size // 2 - 2)
        nx = self.normal_food.x + self.block_size // 2
        ny = self.normal_food.y + self.block_size // 2
        pygame.draw.circle(self.display, NORMAL_FOOD, (nx, ny), radius)
        pygame.draw.circle(self.display, NORMAL_FOOD_HIGHLIGHT, (nx - 3, ny - 3), max(2, radius // 3))

        if self.juicy_food is None:
            return

        jx = self.juicy_food.x + self.block_size // 2
        jy = self.juicy_food.y + self.block_size // 2
        pygame.draw.circle(self.display, JUICY_FOOD, (jx, jy), radius)
        pygame.draw.circle(self.display, JUICY_FOOD_HIGHLIGHT, (jx - 3, jy - 3), max(2, radius // 3))
        pygame.draw.circle(self.display, WHITE, (jx, jy), radius, width=1)

    def _draw_hud(self):
        lines = [f"Score: {self.score}", *self.hud_lines]
        juicy_text = f"Juicy Timer: {self.juicy_timer}" if self.juicy_food is not None else "Juicy Timer: --"
        lines.append(juicy_text)

        panel_height = 16 + 20 * len(lines)
        panel_rect = pygame.Rect(8, 8, 180, panel_height)
        panel_surface = pygame.Surface((panel_rect.width, panel_rect.height), pygame.SRCALPHA)
        panel_surface.fill(HUD_BG)
        self.display.blit(panel_surface, panel_rect.topleft)
        pygame.draw.rect(self.display, BOARD_BORDER, panel_rect, width=1, border_radius=6)

        y = panel_rect.y + 10
        for i, line in enumerate(lines):
            font = self.font_main if i == 0 else self.font_small
            text = font.render(line, True, WHITE)
            self.display.blit(text, (panel_rect.x + 10, y))
            y += 20

    def _move(self, action):
        # action: [straight, right, left]
        clockwise = [Direction.RIGHT, Direction.DOWN, Direction.LEFT, Direction.UP]
        idx = clockwise.index(self.direction)

        if np.array_equal(action, [1, 0, 0]):
            new_dir = clockwise[idx]
        elif np.array_equal(action, [0, 1, 0]):
            new_dir = clockwise[(idx + 1) % 4]
        else:
            new_dir = clockwise[(idx - 1) % 4]

        self.direction = new_dir

        x = self.head.x
        y = self.head.y
        if self.direction == Direction.RIGHT:
            x += self.block_size
        elif self.direction == Direction.LEFT:
            x -= self.block_size
        elif self.direction == Direction.DOWN:
            y += self.block_size
        elif self.direction == Direction.UP:
            y -= self.block_size

        self.head = Point(x, y)

    def _free_steps(self, point, dx, dy):
        steps = 0
        x, y = point.x, point.y
        while True:
            x += dx * self.block_size
            y += dy * self.block_size
            test_point = Point(x, y)
            if self._is_collision(test_point):
                return steps
            steps += 1

    def _direction_vectors(self):
        if self.direction == Direction.RIGHT:
            return (1, 0), (0, 1), (0, -1)
        if self.direction == Direction.LEFT:
            return (-1, 0), (0, -1), (0, 1)
        if self.direction == Direction.UP:
            return (0, -1), (1, 0), (-1, 0)
        return (0, 1), (-1, 0), (1, 0)

    def _next_point(self, point, dx, dy):
        return Point(point.x + dx * self.block_size, point.y + dy * self.block_size)

    def _would_eat_food(self, point):
        return point == self.normal_food or (self.juicy_food is not None and point == self.juicy_food)

    def _is_blocked(self, point, occupied):
        if point.x > self.width - self.block_size or point.x < 0:
            return True
        if point.y > self.height - self.block_size or point.y < 0:
            return True
        return point in occupied

    def _reachable_space_ratio(self, start, vacate_tail=True):
        occupied = set(self.snake)
        if vacate_tail and self.snake:
            occupied.discard(self.snake[-1])
        if self._is_blocked(start, occupied):
            return 0.0

        max_cells = (self.width // self.block_size) * (self.height // self.block_size)
        frontier = [start]
        visited = {start}
        occupied.add(start)

        while frontier:
            point = frontier.pop()
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                next_point = self._next_point(point, dx, dy)
                if next_point in visited or self._is_blocked(next_point, occupied):
                    continue
                visited.add(next_point)
                frontier.append(next_point)

        return len(visited) / max(1, max_cells)

    def _food_features(self, food, max_dx, max_dy, max_manhattan):
        if food is None:
            return [0.0, 0.0, 0.0]
        return [
            (food.x - self.head.x) / max_dx,
            (food.y - self.head.y) / max_dy,
            (abs(food.x - self.head.x) + abs(food.y - self.head.y)) / max_manhattan,
        ]

    def get_state(self):
        head = self.head
        point_left = Point(head.x - self.block_size, head.y)
        point_right = Point(head.x + self.block_size, head.y)
        point_up = Point(head.x, head.y - self.block_size)
        point_down = Point(head.x, head.y + self.block_size)
        food = self._get_target_food()

        dir_left = self.direction == Direction.LEFT
        dir_right = self.direction == Direction.RIGHT
        dir_up = self.direction == Direction.UP
        dir_down = self.direction == Direction.DOWN

        max_dx = max(1, self.width - self.block_size)
        max_dy = max(1, self.height - self.block_size)
        max_manhattan = max_dx + max_dy

        food_dx_norm = (food.x - head.x) / max_dx
        food_dy_norm = (food.y - head.y) / max_dy
        food_dist_norm = (abs(food.x - head.x) + abs(food.y - head.y)) / max_manhattan

        wall_left = head.x / max_dx
        wall_right = (self.width - self.block_size - head.x) / max_dx
        wall_up = head.y / max_dy
        wall_down = (self.height - self.block_size - head.y) / max_dy

        max_steps_x = max(1, self.width // self.block_size)
        max_steps_y = max(1, self.height // self.block_size)
        free_left = self._free_steps(head, -1, 0) / max_steps_x
        free_right = self._free_steps(head, 1, 0) / max_steps_x
        free_up = self._free_steps(head, 0, -1) / max_steps_y
        free_down = self._free_steps(head, 0, 1) / max_steps_y
        straight_vec, right_vec, left_vec = self._direction_vectors()
        relative_free_steps = []
        relative_reachable_space = []
        for dx, dy in (straight_vec, right_vec, left_vec):
            max_steps = max_steps_x if dx else max_steps_y
            relative_free_steps.append(self._free_steps(head, dx, dy) / max_steps)
            next_point = self._next_point(head, dx, dy)
            relative_reachable_space.append(
                self._reachable_space_ratio(next_point, vacate_tail=not self._would_eat_food(next_point))
            )

        tail_left = tail_right = tail_up = tail_down = 0
        if len(self.snake) >= 2:
            tail = self.snake[-1]
            prev = self.snake[-2]
            if tail.x < prev.x:
                tail_left = 1
            elif tail.x > prev.x:
                tail_right = 1
            elif tail.y < prev.y:
                tail_up = 1
            elif tail.y > prev.y:
                tail_down = 1

        board_cells = (self.width // self.block_size) * (self.height // self.block_size)
        length_ratio = len(self.snake) / max(1, board_cells)
        timeout_limit = max(1, 100 * len(self.snake))
        timeout_progress = min(1.0, self.frame_iteration / timeout_limit)
        juicy_present = 1.0 if self.juicy_food is not None else 0.0
        juicy_timer_norm = self.juicy_timer / max(1, self.juicy_lifetime_steps)
        target_is_juicy = 1.0 if food == self.juicy_food and self.juicy_food is not None else 0.0
        normal_food_features = self._food_features(self.normal_food, max_dx, max_dy, max_manhattan)
        juicy_food_features = self._food_features(self.juicy_food, max_dx, max_dy, max_manhattan)

        state = [
            # Danger straight
            (dir_right and self._is_collision(point_right))
            or (dir_left and self._is_collision(point_left))
            or (dir_up and self._is_collision(point_up))
            or (dir_down and self._is_collision(point_down)),
            # Danger right
            (dir_up and self._is_collision(point_right))
            or (dir_down and self._is_collision(point_left))
            or (dir_left and self._is_collision(point_up))
            or (dir_right and self._is_collision(point_down)),
            # Danger left
            (dir_down and self._is_collision(point_right))
            or (dir_up and self._is_collision(point_left))
            or (dir_right and self._is_collision(point_up))
            or (dir_left and self._is_collision(point_down)),
            # Move direction
            dir_left,
            dir_right,
            dir_up,
            dir_down,
            # Food location
            food.x < self.head.x,  # food left
            food.x > self.head.x,  # food right
            food.y < self.head.y,  # food up
            food.y > self.head.y,  # food down
            # Global context features
            food_dx_norm,
            food_dy_norm,
            food_dist_norm,
            wall_left,
            wall_right,
            wall_up,
            wall_down,
            free_left,
            free_right,
            free_up,
            free_down,
            *relative_free_steps,
            *relative_reachable_space,
            tail_left,
            tail_right,
            tail_up,
            tail_down,
            length_ratio,
            timeout_progress,
            juicy_present,
            juicy_timer_norm,
            target_is_juicy,
            *normal_food_features,
            *juicy_food_features,
        ]
        if len(state) != STATE_SIZE:
            raise ValueError(f"State size mismatch: expected {STATE_SIZE}, got {len(state)}")
        return np.array(state, dtype=np.float32)
