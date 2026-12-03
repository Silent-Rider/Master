import cv2
import numpy as np
from gym_duckietown.tasks.task_solution import TaskSolution


class DontCrushPedestrianTaskSolution(TaskSolution):

    def __init__(self, generated_task, need_init=False, threshold=0.06, base_speed=0.7, stop_frac=0.2):
        super().__init__(generated_task)
        self.env = self.generated_task['env']
        if need_init:
            self.env.unwrapped.cur_pos = np.array([0.2925, 0., 0.8775])
            self.env.unwrapped.cur_angle = 0.0
        if 'target_coordinates' in self.generated_task:
            coordinates = self.generated_task['target_coordinates'][-1]
        else:
            coordinates = [5.02, 0., 0.9945]
        self.target_x = coordinates[0]
        self.threshold = threshold
        self.base_speed = base_speed
        self.stop_frac = stop_frac

    def solve(self):
        env = self.env

        obs, _, _, _ = env.step([0, 0])

        while True:
            x = env.cur_pos[0]

            remaining = self.target_x - x
            if remaining <= 0.0:
                break

            frac = self.yellow_fraction(obs)
            s = self.speed_from_frac(frac, remaining)
            obs, _, _, _ = env.step([s, 0])
            env.render()

        env.step([0, 0])
        env.render()

    def yellow_fraction(self, obs):
        img = np.ascontiguousarray(obs)
        h, w = img.shape[:2]

        y0, y1 = int(0.4 * h), int(0.8 * h)
        x0, x1 = int(0.1 * w), int(0.9 * w)
        roi = img[y0:y1, x0:x1]

        hsv = cv2.cvtColor(roi, cv2.COLOR_RGB2HSV)
        mask = cv2.inRange(hsv, np.array([15, 120, 120]), np.array([35, 255, 255]))
        return np.count_nonzero(mask) / mask.size

    def speed_from_frac(self, frac, remaining):
        lo = self.threshold
        k = float(np.clip((self.stop_frac - frac) / (self.stop_frac - lo), 0.0, 1.0))
        return min(self.base_speed * k, remaining * 15 + 0.1)