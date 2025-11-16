# grid_menu_env.py
import math
import random
from typing import Optional, Tuple, Dict, List

import numpy as np
import pygame

import gymnasium as gym
from gymnasium import spaces

# compatibility for register in different gym versions
try:
    from gymnasium.envs.registration import register
except Exception:
    from gym.envs.registration import register


class GridMenuEnv(gym.Env):
    """
    Grid menu environment:
    - Grid size: size x size cells
    - n_items items with ids 0..n_items-1
    - Each cell can hold up to max_group_size items (a "folder")
    - Observation: numpy array shape (size, size, max_group_size), padded with -1
    - Action: encoded as a single integer → decoded to (item_id, target_coord (i,j))
    - Cost rule: item cost = 1 if it is alone in its cell, else 2 (folder)
    - Reward: rt = alpha*(cost_before - cost_after) + beta * ((worst - cost_after) / max(1, (worst - best)))
    """

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 4}

    def __init__(
        self,
        render_mode: Optional[str] = None,
        size: int = 3,
        n_items: int = 15,
        max_group_size: int = 4,
        max_steps: int = 100,
        alpha: float = 0.8, #1.0
        beta: float = 0.2, #0.5
        window_size: int = 512,
        seed: Optional[int] = None,
    ):
        super().__init__()
        assert max_group_size >= 1, "max_group_size must be >= 1"
        self.render_mode = render_mode
        self.size = size
        self.n_items = n_items
        self.max_group_size = max_group_size
        self.max_steps = max_steps
        self.alpha = alpha
        self.beta = beta
        self.window_size = window_size

        # internal state
        self.grid: List[List[List[int]]] = []  # grid[i][j] = list of item_ids
        self.item_positions: Dict[int, Tuple[int, int]] = {}  # item_id -> (i, j)
        self.step_count = 0

        # Observation: padded with -1 for empty slots
        self.observation_space = spaces.Box(
            low=-1,
            high=max(0, n_items - 1),
            shape=(size, size, max_group_size),
            dtype=np.int32,
        )

        # ✅ Action space: encode (item, i, j) as a single integer
        self.action_space = spaces.Discrete(n_items * size * size)

        # Precompute best / worst theoretical costs
        self.num_cells = self.size * self.size
        self.best_cost = self._compute_best_cost()
        self.worst_cost = self._compute_worst_cost()

        # Pygame rendering
        self.window = None
        self.clock = None
        self._pygame_initialized = False

        # Seeding
        self._seed = seed
        self.reset(seed=seed)

    # -------------------------
    # State / Cost utilities
    # -------------------------
    def _init_empty_grid(self):
        return [[[] for _ in range(self.size)] for _ in range(self.size)]

    def _compute_current_cost(self) -> int:
        """Compute total click cost for current layout."""
        total = 0
        for i in range(self.size):
            for j in range(self.size):
                k = len(self.grid[i][j])
                if k == 0:
                    continue
                elif k == 1:
                    total += 1
                else:
                    total += 2 * k
        return total

    def _compute_best_cost(self) -> int:
        n = self.n_items
        C = self.num_cells
        m = self.max_group_size
        if n <= C:
            return n
        if m == 1:
            return n
        extra = n - C
        grouped_cells = math.ceil(extra / (m - 1))
        grouped_cells = min(grouped_cells, C) #!
        singletons = C - grouped_cells
        grouped_items = n - singletons
        return singletons * 1 + grouped_items * 2

    def _compute_worst_cost(self) -> int:
        n = self.n_items
        C = self.num_cells
        m = self.max_group_size
        if n == 0:
            return 0
        s_min = None
        max_s = min(n, C)
        for s in range(0, max_s + 1):
            remaining = n - s
            if remaining == 0:
                s_min = s
                break
            min_g = math.ceil(remaining / m)
            max_g = remaining // 2
            allowed_cells = C - s
            if min_g <= allowed_cells and min_g <= max_g:
                s_min = s
                break
        if s_min is None:
            return n * 2
        return s_min * 1 + (n - s_min) * 2
    def _is_priority_action(self, item_id, src_i, src_j, target_i, target_j) -> bool:
        """Vérifie si une action est prioritaire selon les règles définies."""
        # règle 1 : déplacer d'un dossier de 2 vers une case vide
        if len(self.grid[src_i][src_j]) == 2 and len(self.grid[target_i][target_j]) == 0:
            return True

        # règle 2 : si toutes les cases sont non vides
        all_filled = all(len(self.grid[i][j]) > 0 for i in range(self.size) for j in range(self.size))
        if all_filled and len(self.grid[src_i][src_j]) == 2:
            # cible = cellule avec le plus grand nombre d'items
#            max_items = max(len(self.grid[i][j]) for i in range(self.size) for j in range(self.size))
            if len(self.grid[target_i][target_j]) == 3:
                return True

        return False

    # -------------------------
    # Observation & Info
    # -------------------------
    def _get_obs(self) -> np.ndarray:
        obs = np.full((self.size, self.size, self.max_group_size), -1, dtype=np.int32)
        for i in range(self.size):
            for j in range(self.size):
                items = self.grid[i][j]
                for k, item_id in enumerate(items[: self.max_group_size]):
                    obs[i, j, k] = int(item_id)
        return obs

    def _get_info(self) -> dict:
        current = self._compute_current_cost()
        return {
            "current_cost": int(current),
            "best_cost": int(self.best_cost),
            "worst_cost": int(self.worst_cost),
            "difference": int(current - self.best_cost),
        }

    # -------------------------
    # Reset / Step
    # -------------------------
    def reset(self, seed: Optional[int] = None, options: Optional[dict] = None):
        if seed is not None:
            self._seed = seed
        if self._seed is not None:
            self._rng = np.random.default_rng(self._seed)
        else:
            self._rng = np.random.default_rng()

        self.grid = self._init_empty_grid()
        self.item_positions = {}
        self.step_count = 0

        # distribute items randomly
        slots = [(i, j) for i in range(self.size) for j in range(self.size) for _ in range(self.max_group_size)]
        if len(slots) < self.n_items:
            raise ValueError("Total capacity less than n_items.")
        chosen = list(self._rng.choice(len(slots), size=self.n_items, replace=False))
        for idx_item, slot_idx in enumerate(chosen):
            i, j = slots[slot_idx]
            self.grid[i][j].append(idx_item)
            self.item_positions[idx_item] = (i, j)

        self.best_cost = self._compute_best_cost()
        self.worst_cost = self._compute_worst_cost()
        self.init_cost = self._compute_current_cost()
        
        obs = self._get_obs()
        info = self._get_info()
        return obs, info

    def step(self, action):
        """
        Action is an integer → decode to (item_id, target_i, target_j)
        """
        self.step_count += 1
        terminated = False
        truncated = False

        # decode action
        item_id = action // (self.size * self.size)
        pos = action % (self.size * self.size)
        target_i, target_j = divmod(pos, self.size)

        cost_before = self._compute_current_cost()
        src_i, src_j = self.item_positions[item_id]

        if (src_i, src_j) == (target_i, target_j):
            cost_after = cost_before
            reward = -0.1
        elif len(self.grid[target_i][target_j]) >= self.max_group_size: #!
            cost_after = cost_before
            reward = -0.5
        else:
            self.grid[src_i][src_j].remove(item_id)
            self.grid[target_i][target_j].append(item_id)
            self.item_positions[item_id] = (target_i, target_j)
            cost_after = self._compute_current_cost()
            denom = max(1e-8, (self.worst_cost - self.best_cost))
            reward_val = self.alpha * (cost_before - cost_after) + self.beta * ((self.worst_cost - cost_after) / denom)

            reward = max(-1.0, min(1.0, reward_val))

        if self._is_priority_action(item_id, src_i, src_j, target_i, target_j):
            reward += 1.0  # bonus supplémentaire
                
        improvement_ratio = (self.init_cost - cost_after) / max(1, (self.init_cost - self.best_cost))
        if self.n_items >= self.num_cells:
            all_filled = all(len(self.grid[i][j]) > 0 for i in range(self.size) for j in range(self.size))
        if improvement_ratio >= 0.8 and all_filled:   #  80% d'amélioration atteinte
            terminated = True
#        if cost_after >= self.worst_cost:
#            terminated = True
        if self.step_count >= self.max_steps:
            truncated = True

        return self._get_obs(), float(reward), bool(terminated), bool(truncated), self._get_info()

    # -------------------------
    # Rendering
    # -------------------------
    def _render_frame(self):
        cell_w = self.window_size // self.size
        cell_h = self.window_size // self.size

        if self.render_mode == "human":
            if not self._pygame_initialized:
                pygame.init()
                pygame.display.set_caption("GridMenuEnv")
                self.window = pygame.display.set_mode((self.window_size, self.window_size))
                self.clock = pygame.time.Clock()
                self._pygame_initialized = True
            surface = self.window
        elif self.render_mode == "rgb_array":
            if not self._pygame_initialized:
                pygame.init()
                self._pygame_initialized = True
            surface = pygame.Surface((self.window_size, self.window_size))
        else:
            return None

        surface.fill((30, 30, 30))
        font = pygame.font.SysFont("Arial", max(12, cell_h // 6))
        for i in range(self.size):
            for j in range(self.size):
                rect = pygame.Rect(j * cell_w, i * cell_h, cell_w, cell_h)
                pygame.draw.rect(surface, (200, 200, 200), rect, width=1)
                items = self.grid[i][j]
                for idx_item, item_id in enumerate(items[: self.max_group_size]):
                    text_surf = font.render(str(item_id), True, (255, 255, 255))
                    pad_x = 6
                    pad_y = 6 + idx_item * (text_surf.get_height() + 2)
                    surface.blit(text_surf, (j * cell_w + pad_x, i * cell_h + pad_y))

        if self.render_mode == "human":
            pygame.display.flip()
            self.clock.tick(self.metadata["render_fps"])
        else:
            arr = pygame.surfarray.array3d(surface)
            arr = np.transpose(arr, (1, 0, 2))
            return arr

    def render(self):
        return self._render_frame()

    def close(self):
        if self._pygame_initialized:
            try:
                pygame.display.quit()
                pygame.quit()
            except Exception:
                pass
            self._pygame_initialized = False


# Register the environment
register(
    id="GridMenuEnv-v0",
    entry_point="grid_menu_env:GridMenuEnv",
    max_episode_steps=500,
)
