import math

from gym_duckietown.tasks.task_solution import TaskSolution


class RoundtripTaskSolution(TaskSolution):

    def __init__(self, generated_task, base_speed=0.5):
        super().__init__(generated_task)
        self.env = self.generated_task['env']

        if 'target_coordinates' in self.generated_task:
            coordinates = self.generated_task['target_coordinates'][-1]
        else:
            coordinates = [5.02, 0., 0.2925]

        self.start_coordinates = self.env.cur_pos[0], self.env.cur_pos[2]
        self.target_coordinates = coordinates[0], coordinates[2]

        self.base_speed = base_speed

    def solve(self):
        env = self.env

        angle = self.calculate_angle((env.cur_pos[0], env.cur_pos[2]), self.target_coordinates)
        self.rotate(angle)
        print("Повернулся по направлению к цели")
        self.drive_forward(self.target_coordinates)
        print("Доехал к цели")
        angle = self.calculate_angle((env.cur_pos[0], env.cur_pos[2]), self.start_coordinates)
        self.rotate(angle)
        print("Развернулся к старту")
        self.drive_forward(self.start_coordinates)
        print("Доехал до старта")

        env.step([0, 0])
        env.render()

    def drive_forward(self, target_pos):
        env = self.env
        prev = math.inf
        for i in range(2000):
            dx = target_pos[0] - env.cur_pos[0]
            dz = target_pos[1] - env.cur_pos[2]
            diff = math.hypot(dx, dz)
            if diff < 0.005 or diff > prev:
                break
            prev = diff

            s = min(self.base_speed, diff * 15 + 0.1)
            env.step([s, 0])
            env.render()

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

    def calculate_angle(self, coord1, coord2):
        dx = coord2[0] - coord1[0]
        dz = coord2[1] - coord1[1]
        return math.atan2(-dz, dx)