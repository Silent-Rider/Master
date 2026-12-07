from gym_duckietown.tasks.task_solution import TaskSolution
import math
import heapq

class RandomMapAggressiveTaskSolution(TaskSolution):

    def __init__(self, generated_task, threshold = 0.008, base_speed=0.5, stop_frac=0.07):
        super().__init__(generated_task)
        self.env = self.generated_task['env']
        self.tile_size = getattr(self.env, 'road_tile_size')
        self.threshold = threshold
        self.base_speed = base_speed
        self.stop_frac = stop_frac
        self.drivable_cells = {
            t['coords'] for t in self.env._grid if t['drivable']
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

        for (i, j) in path[1:-1]:
            self.go_to((i + 0.5) * self.tile_size, (j + 0.5) * self.tile_size, reach=0.12)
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
                if n not in self.drivable_cells:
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
            v = max(0.1, self.base_speed * k * s)
            env.step([v, omega])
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