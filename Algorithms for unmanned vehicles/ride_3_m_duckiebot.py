import math
import cv2
import numpy as np
from gym_duckietown.tasks.task_solution import TaskSolution


class Ride3MDuckiebotTaskSolution(TaskSolution):

    def __init__(self, generated_task, target_distance=3.1,
                 threshold = 0.03, base_speed=0.5, stop_frac=0.15):
        super().__init__(generated_task)
        self.env = self.generated_task['env']
        self.target_distance = target_distance
        self.threshold = threshold
        self.cruise_speed = base_speed
        self.stop_frac = stop_frac

    def solve(self):
        env = self.env
        self.lane_center_init()

        start_pos = env.cur_pos
        obs, _, _, _ = env.step([0, 0])

        baseline = self.red_fraction(obs)
        print("baseline:", baseline)

        while True:
            diff = np.linalg.norm(env.cur_pos - start_pos)
            remaining = float(self.target_distance - diff)
            if remaining <= 0.0:
                break

            frac = self.red_fraction(obs)
            s = self.speed_from_frac(frac, baseline, remaining)
            obs, _, _, _ = env.step([s, 0])
            env.render()

            # отладка
            # bots = [o for o in env.objects if type(o).__name__ == "DuckiebotObj"]
            # gap = min(np.hypot(env.cur_pos[0] - o.pos[0], env.cur_pos[2] - o.pos[2]) for o in bots)
            # print(f"frac={frac:.3f} gap={gap:.3f} s={s:.3f}")
            #


        env.step([0, 0])
        env.render()

    def speed_from_frac(self, frac, baseline, remaining):
        # порог видимости бота
        lo = baseline + self.threshold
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
        x0, x1 = int(0.15 * w), int(0.85 * w)
        roi = img[y0:y1, x0:x1]

        hsv = cv2.cvtColor(roi, cv2.COLOR_RGB2HSV)
        m1 = cv2.inRange(hsv, np.array([0, 100, 60]), np.array([10, 255, 255]))
        m2 = cv2.inRange(hsv, np.array([170, 100, 60]), np.array([179, 255, 255]))
        mask = cv2.bitwise_or(m1, m2)
        return np.count_nonzero(mask) / mask.size

    def lane_center_init(self):
        env = self.env

        lane_angle = 0
        center_pos = np.array([0.295, 1.0])

        dx = center_pos[0] - env.cur_pos[0]
        dz = center_pos[1] - env.cur_pos[2]

        if math.hypot(dx, dz) > 0.005:
            self.rotate(math.atan2(-dz, dx))
            prev = math.inf
            for i in range(2000):
                p = np.array([env.cur_pos[0], env.cur_pos[2]])
                remain = float(np.linalg.norm(center_pos - p))
                if remain <= 0.005 or remain > prev:
                    break
                prev = remain
                env.step([min(1.0, remain * 15 + 0.05), 0])
                env.render()

        self.rotate(lane_angle)