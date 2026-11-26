import math

import numpy as np
from gym_duckietown.tasks.task_solution import TaskSolution


class Ride1MTaskSolution(TaskSolution):

    def __init__(self, generated_task):
        super().__init__(generated_task)
        self.env = self.generated_task['env']

    def solve(self):
        target_angle = 0
        self.rotate_to_road(target_angle)
        print("Машинка повернулась к дороге")

        target_distance = 1.0
        self.drive(target_distance)
        print("Машинка проехала 1 метр")

    def rotate_to_road(self, target_angle):
        env = self.env
        while True:
            diff = target_angle - env.cur_angle
            error = math.atan2(math.sin(diff), math.cos(diff))
            if abs(error) <= 0.01:
                break
            omega = max(-3.0, min(3.0, 3.0 * error))
            env.step([0, omega])
            env.render()

    def drive(self, target_distance):
        env = self.env
        start_pos = self.get_pos()

        while True:
            diff = np.linalg.norm(self.get_pos() - start_pos)
            remaining = target_distance - diff
            if remaining <= 0.0:
                break
            s = min(1.0, remaining * 15 + 0.1)
            env.step([s, 0])
            env.render()

    def get_pos(self):
        p = self.env.cur_pos
        return np.array([p[0], p[2]])