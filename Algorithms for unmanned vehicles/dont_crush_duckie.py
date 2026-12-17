import math
import cv2
import numpy as np
from gym_duckietown.tasks.task_solution import TaskSolution


class DontCrushDuckieTaskSolution(TaskSolution):
    def __init__(self, generated_task):
        super().__init__(generated_task)
        self.env = self.generated_task['env']

    def solve(self):
        env = self.env

        SPEED = 0.5
        THRESHOLD = 0.2
        MAX_STEPS = 3000

        lane_center = LaneCenterTaskSolution(self.generated_task)
        lane_center.solve()

        obs, _, _, _ = env.step([0, 0])
        env.render()
        print(f"Shape: {obs.shape}")

        baseline = self.yellow_fraction(obs)
        print("baseline:", baseline)

        for i in range(MAX_STEPS):
            obs, _, _, _ = env.step([SPEED, 0])
            env.render()

            frac = self.yellow_fraction(obs)
            if i % 5 == 0:
                print(i, round(frac, 3))

            if frac > baseline + THRESHOLD:
                print("Утка обнаружена, стоп: ", frac)
                break

        env.step([0, 0])
        env.render()

    def yellow_fraction(self, obs):
        # гарантирует что массив лежит в памяти непрерывным блоком
        img = np.ascontiguousarray(obs)
        h, w = img.shape[:2]

        y0, y1 = int(0.5 * h), int(0.8 * h)
        x0, x1 = int(0.35 * w), int(0.9 * w)
        roi = img[y0:y1, x0:x1]

        hsv = cv2.cvtColor(roi, cv2.COLOR_RGB2HSV)
        mask = cv2.inRange(hsv, np.array([15, 120, 120]), np.array([35, 255, 255]))
        return np.count_nonzero(mask) / mask.size


class LaneCenterTaskSolution(TaskSolution):

    def __init__(self, generated_task):
        super().__init__(generated_task)
        self.env = self.generated_task['env']
        env = self.env

        # сразу разворот в сторону движения, чтобы выбрать полосу с +x
        self.rotate(0)

        lane_pos = env.get_lane_pos2(env.cur_pos, env.cur_angle)
        self.lane_angle = env.cur_angle + lane_pos.angle_rad

        x = env.cur_pos[0] - lane_pos.dist * math.sin(self.lane_angle)
        z = env.cur_pos[2] - lane_pos.dist * math.cos(self.lane_angle)
        self.center_pos = np.array([x, z])

    def solve(self):
        env = self.env

        dx = self.center_pos[0] - env.cur_pos[0]
        dz = self.center_pos[1] - env.cur_pos[2]

        if math.hypot(dx, dz) > 0.005:
            self.rotate(math.atan2(-dz, dx))
            print("Машинка повернулась перпендикулярно к полосе")
            prev = math.inf
            for i in range(2000):
                remain = self.distance_to_center()
                if remain <= 0.005 or remain > prev:
                    break
                prev = remain
                env.step([min(1.0, remain * 15 + 0.05), 0])
                env.render()

        self.rotate(self.lane_angle)
        env.step([0, 0])
        env.render()

    def distance_to_center(self):
        p = np.array([self.env.cur_pos[0], self.env.cur_pos[2]])
        return float(np.linalg.norm(self.center_pos - p))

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