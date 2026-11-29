import math

import numpy as np
from gym_duckietown.tasks.task_solution import TaskSolution


class LaneCenterTaskSolution(TaskSolution):

    def __init__(self, generated_task):
        super().__init__(generated_task)
        self.env = self.generated_task['env']
        env = self.env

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