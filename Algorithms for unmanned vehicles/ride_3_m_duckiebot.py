import math
import cv2
import numpy as np
from gym_duckietown.tasks.task_solution import TaskSolution


class Ride3MDuckiebotTaskSolution(TaskSolution):

    def __init__(self, generated_task, need_init=False, target_distance=3.5,
                 threshold = 0.008, base_speed=0.5, stop_frac=0.07):
        super().__init__(generated_task)
        self.env = self.generated_task['env']
        if need_init:
            self.env.unwrapped.cur_pos = np.array([0.2925, 0., 0.8775])
            self.env.unwrapped.cur_angle = 0.0
        self.target_distance = target_distance
        self.threshold = threshold
        self.cruise_speed = base_speed
        self.stop_frac = stop_frac

    def solve(self):
        env = self.env

        start_pos = env.cur_pos
        obs, _, _, _ = env.step([0, 0])

        while True:
            diff = np.linalg.norm(env.cur_pos - start_pos)
            remaining = float(self.target_distance - diff)
            if remaining <= 0.0:
                break

            frac = self.red_fraction(obs)
            s = self.speed_from_frac(frac, remaining)
            obs, _, _, _ = env.step([s, 0])
            env.render()

            # отладка
            bots = [o for o in env.objects if type(o).__name__ == "DuckiebotObj"]
            gap = min(np.hypot(env.cur_pos[0] - o.pos[0], env.cur_pos[2] - o.pos[2]) for o in bots)
            print(f"frac={frac:.3f} gap={gap:.3f} s={s:.3f}")

        env.step([0, 0])
        env.render()

    def speed_from_frac(self, frac, remaining):
        # порог видимости бота
        lo = self.threshold
        k = float(np.clip((self.stop_frac - frac) / (self.stop_frac - lo), 0.0, 1.0))
        return min(self.cruise_speed * k, remaining * 15 + 0.1)

    def rotate(self, target_angle):
        env = self.env
        while True:
            diff = target_angle - env.cur_angle
            error = math.atan2(math.sin(diff), math.cos(diff))
            if abs(error) <= 0.01:
                break
            omega = max(-3.0, min(3.0, 3.0 * error))
            env.step([0, omega])
            env.render()

    def red_fraction(self, obs):
        img = np.ascontiguousarray(obs)
        h, w = img.shape[:2]

        y0, y1 = int(0.2 * h), int(0.8 * h)
        roi = img[y0:y1]

        hsv = cv2.cvtColor(roi, cv2.COLOR_RGB2HSV)
        m1 = cv2.inRange(hsv, np.array([0, 100, 60]), np.array([10, 255, 255]))
        m2 = cv2.inRange(hsv, np.array([170, 100, 60]), np.array([179, 255, 255]))
        mask = cv2.bitwise_or(m1, m2)
        return np.count_nonzero(mask) / mask.size