import numpy as np
from collections import deque


class GridWorldEnv:
    """GridWorld for DQN training with configurable mode (static or random).

    Grid coordinates: (row, col) with (0,0) top-left.
    Actions: 0=up,1=down,2=left,3=right
    """

    def __init__(self, mode='static', seed=None):
        """
        Args:
            mode: 'static' for fixed positions, 'random' for random positions each episode
            seed: Random seed for reproducibility in random mode
        """
        self.size = 5
        self.mode = mode
        self.max_steps = 50
        self.state_channels = 4  # player, goal, pit, walls
        self.state_dim = self.size * self.size * self.state_channels
        
        if seed is not None:
            np.random.seed(seed)
        
        if mode == 'static':
            # Static mode: fixed positions
            self.player_start = (2, 1)
            self.goal = (4, 4)
            self.pit = (2, 2)
            self.walls = {(1, 3), (3, 1), (4, 3)}
        elif mode == 'random':
            # Random mode: positions will be randomized in reset()
            self._randomize_positions()
        else:
            raise ValueError(f"Unknown mode: {mode}. Use 'static' or 'random'")
        
        self.reset()

    def _randomize_positions(self):
        """Randomly generate a solvable layout for start, goal, pit, and walls."""
        all_positions = [(r, c) for r in range(self.size) for c in range(self.size)]

        def bfs_has_path(start, goal, walls, pit):
            blocked = set(walls)
            if pit is not None:
                blocked.add(pit)
            q = deque([start])
            visited = {start}
            while q:
                r, c = q.popleft()
                if (r, c) == goal:
                    return True
                for nr, nc in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
                    if 0 <= nr < self.size and 0 <= nc < self.size and (nr, nc) not in blocked and (nr, nc) not in visited:
                        visited.add((nr, nc))
                        q.append((nr, nc))
            return False

        while True:
            sampled = np.random.choice(len(all_positions), 3, replace=False)
            self.player_start = all_positions[int(sampled[0])]
            self.goal = all_positions[int(sampled[1])]
            self.pit = all_positions[int(sampled[2])]

            forbidden = {self.player_start, self.goal, self.pit}
            available = [pos for pos in all_positions if pos not in forbidden]
            num_walls = np.random.randint(1, 3)  # 1-2 walls keeps the task learnable
            num_walls = min(num_walls, len(available))
            wall_idx = np.random.choice(len(available), num_walls, replace=False)
            self.walls = {available[int(i)] for i in wall_idx}

            if bfs_has_path(self.player_start, self.goal, self.walls, self.pit):
                break

    def reset(self):
        if self.mode == 'random':
            self._randomize_positions()
        
        self.player = tuple(self.player_start)
        self.steps = 0
        return self._get_state()

    def _get_state(self):
        # Multi-channel grid encoding:
        # channel 0 = player, channel 1 = goal, channel 2 = pit, channel 3 = walls
        s = np.zeros((self.state_channels, self.size, self.size), dtype=np.float32)
        pr, pc = self.player
        gr, gc = self.goal
        tr, tc = self.pit
        s[0, pr, pc] = 1.0
        s[1, gr, gc] = 1.0
        s[2, tr, tc] = 1.0
        for wr, wc in self.walls:
            s[3, wr, wc] = 1.0
        return s.reshape(-1)

    def step(self, action):
        self.steps += 1
        r, c = self.player
        prev_dist = abs(r - self.goal[0]) + abs(c - self.goal[1])
        if action == 0:
            nr, nc = r - 1, c
        elif action == 1:
            nr, nc = r + 1, c
        elif action == 2:
            nr, nc = r, c - 1
        elif action == 3:
            nr, nc = r, c + 1
        else:
            raise ValueError("invalid action")

        # check bounds
        if not (0 <= nr < self.size and 0 <= nc < self.size):
            nr, nc = r, c

        # check walls
        if (nr, nc) in self.walls:
            nr, nc = r, c

        self.player = (nr, nc)

        done = False
        reward = -1.0  # step penalty

        # Small shaping reward encourages movement toward the goal.
        new_dist = abs(self.player[0] - self.goal[0]) + abs(self.player[1] - self.goal[1])
        reward += 0.2 * (prev_dist - new_dist)

        if self.player == self.goal:
            reward = 10.0
            done = True
        elif self.player == self.pit:
            reward = -10.0
            done = True

        if self.steps >= self.max_steps:
            done = True

        return self._get_state(), reward, done, {}

    def render(self):
        grid = [['.' for _ in range(self.size)] for _ in range(self.size)]
        for (wr, wc) in self.walls:
            grid[wr][wc] = '#'
        pr, pc = self.player
        grid[pr][pc] = 'P'
        gr, gc = self.goal
        grid[gr][gc] = 'G'
        prt = '\n'.join(' '.join(row) for row in grid)
        print(prt)
