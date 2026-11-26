from ride_1_m import *

if __name__ == "__main__":
    from gym_duckietown.tasks.default.task_generator import DefaultTaskGenerator

    task_generator = DefaultTaskGenerator()
    task_generator.generate_task('straight_road')
    solution = Ride1MTaskSolution(task_generator.generated_task)
    solution.solve()