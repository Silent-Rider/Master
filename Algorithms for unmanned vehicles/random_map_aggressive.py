from gym_duckietown.tasks.task_solution import TaskSolution
import math
import heapq
import numpy as np
import cv2

class RandomMapAggressiveTaskSolution(TaskSolution):

    def __init__(self, generated_task, threshold = 0.05, base_speed=0.5, stop_frac=0.12):
        super().__init__(generated_task)
        self.env = self.generated_task['env']
        self.tile_size = getattr(self.env, 'road_tile_size')
        self.threshold = threshold
        self.base_speed = base_speed
        self.stop_frac = stop_frac
        self.drivable_tiles = {
            (i, j)
            for i in range(self.env.grid_width)
            for j in range(self.env.grid_height)
            if self.env._get_tile(i, j)['drivable']
        }

        if 'target_coordinates' in self.generated_task:
            c = self.generated_task['target_coordinates'][0]
            self.target_pos = (c[0], c[2])
        else:
            self.target_pos = (6.5 * self.tile_size, 9.5 * self.tile_size)

    def solve(self):
        env = self.env
        start = self.tile(env.cur_pos[0], env.cur_pos[2])
        goal = self.tile(*self.target_pos)
        path = self.astar(start, goal)
        print("start:", start, "goal:", goal, "path:", path)
        if path is None:
            env.step([0, 0])
            env.render()
            return

        for x, z in self.lane_points(path):
            self.go_to(x, z, reach=0.06)
        self.go_to(self.target_pos[0], self.target_pos[1], reach=0.05)

        env.step([0, 0])
        env.render()

    def tile(self, x, z):
        return int(x // self.tile_size), int(z // self.tile_size)

    def astar(self, start: tuple, goal: tuple):
        # heuristic - эвристика
        h = lambda c: abs(c[0] - goal[0]) + abs(c[1] - goal[1])
        # стоимость достижения тайла из начального
        g: dict[tuple, float] = {start: 0}
        prev: dict[tuple, tuple | None] = {start: None}
        # priority queue
        heap = [(h(start), start)]

        while heap:
            _, cur = heapq.heappop(heap)
            if cur == goal:
                path = []
                while cur is not None:
                    path.append(cur)
                    cur = prev[cur]
                return path[::-1]
            for di, dj in ((0, -1), (1, 0), (0, 1), (-1, 0)):
                n = (cur[0] + di, cur[1] + dj)
                if n not in self.drivable_tiles:
                    continue
                if g[cur] + 1 < g.get(n, math.inf):
                    g[n] = g[cur] + 1
                    prev[n] = cur
                    heapq.heappush(heap, (g[n] + h(n), n))
        return None

    def go_to(self, wx, wz, reach):
        env = self.env
        obs, _, _, _ = env.step([0, 0])
        env.render()

        for _ in range(1500):
            dx, dz = wx - env.cur_pos[0], wz - env.cur_pos[2]
            if math.hypot(dx, dz) < reach:
                return
            diff = math.atan2(-dz, dx) - env.cur_angle
            err = math.atan2(math.sin(diff), math.cos(diff))
            omega = max(-3.0, min(3.0, 3.0 * err))

            k = 1 - abs(omega) / 3.0

            s = self.speed_from_red_fraction(obs)
            v = max(0.1, self.base_speed * k) * s
            obs, _, _, _ = env.step([v, omega])
            env.render()

    def speed_from_red_fraction(self, obs):
        img = np.ascontiguousarray(obs)
        h, w = img.shape[:2]

        y0, y1 = int(0.2 * h), int(0.8 * h)
        roi = img[y0:y1]

        hsv = cv2.cvtColor(roi, cv2.COLOR_RGB2HSV)
        m1 = cv2.inRange(hsv, np.array([0, 100, 60]), np.array([10, 255, 255]))
        m2 = cv2.inRange(hsv, np.array([170, 100, 60]), np.array([179, 255, 255]))
        mask = cv2.bitwise_or(m1, m2)

        red_fraction = np.count_nonzero(mask) / mask.size
        r = (self.stop_frac - red_fraction) / (self.stop_frac - self.threshold)
        return float(np.clip(r, 0.0, 1.0))

    def edge_mid(self, tile, toward):
        x = (tile[0] + 0.5) * self.tile_size + (toward[0] - tile[0]) * self.tile_size * 0.5
        z = (tile[1] + 0.5) * self.tile_size + (toward[1] - tile[1]) * self.tile_size * 0.5
        return x, z

    def lane_points(self, path, samples=6):
        points = []
        cur_pos = (self.env.cur_pos[0], self.env.cur_pos[2])
        for k, tile in enumerate(path):
            if k == len(path) - 1:
                break

            entry = self.edge_mid(tile, path[k - 1]) if k > 0 else cur_pos
            exit = self.edge_mid(tile, path[k + 1])

            curves = self.env._get_tile(*tile)['curves']
            # выбор лучшего набора из 4 опорных точек
            best = min(curves, key=lambda c: math.hypot(c[0][0] - entry[0], c[0][2] - entry[1])
                                             + math.hypot(c[3][0] - exit[0], c[3][2] - exit[1]))
            # кривая Безье
            for s in range(1, samples + 1):
                t = s / samples
                # полиномы Бернштейна
                b = [(1 - t) ** 3, 3 * (1 - t) ** 2 * t, 3 * (1 - t) * t ** 2, t ** 3]
                points.append((sum(b[m] * best[m][0] for m in range(4)),
                               sum(b[m] * best[m][2] for m in range(4))))

            if k == 0:
                closest_idx = min(range(len(points)),
                              key=lambda i: math.hypot(points[i][0] - cur_pos[0], points[i][1] - cur_pos[1]))
                points = points[closest_idx + 1:]

        return points