import numpy as np
from gym_duckietown.objects import TrafficLightObj
from gym_duckietown.tasks.task_solution import TaskSolution


class TrafficlightTaskSolution(TaskSolution):

    def __init__(self, generated_task, need_init=False, target_tile=20.0,
                 base_speed=1.0, before_dist=0.3, margin=0.1):
        super().__init__(generated_task)
        self.env = self.generated_task['env']
        if need_init:
            self.env.unwrapped.cur_pos = np.array([0.2925, 0., 0.2925])
            self.env.unwrapped.cur_angle = 0.0
        self.target_x = 0.585 * target_tile
        self.base_speed = base_speed
        self.before_dist = before_dist
        self.margin = margin
        self.lights = sorted(
            [o for o in self.env.objects if isinstance(o, TrafficLightObj)],
            key=lambda l: l.pos[0])

    def solve(self):
        env = self.env
        while env.cur_pos[0] < self.target_x:
            x = env.cur_pos[0]
            while self.lights and x > self.lights[0].pos[0] + self.before_dist:
                self.lights.pop(0)

            s = self.calculate_speed()
            env.step([s, 0])
            env.render()

        env.step([0, 0])
        env.render()

    def calculate_speed(self):
        x = self.env.cur_pos[0]
        light = self.lights[0] if self.lights else None

        s = min(self.base_speed, (self.target_x - x) * 15 + 0.1)

        if not light:
            return s

        zone_start = light.pos[0] - self.before_dist
        if light.pattern == 1 or x >= zone_start:
            return s

        gap = zone_start - self.margin - x
        return min(s, max(0.0, gap * 15))