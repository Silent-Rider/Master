from dont_crush_duckie import *
from no_move import *
from ride_1_m import *
from lane_center import *
from gym_duckietown.tasks.default.task_generator import DefaultTaskGenerator

if __name__ == "__main__":
    task_generator = DefaultTaskGenerator()

    #no_move
    # task_generator.generate_task()

    # ride_1_m
    # task_generator.generate_task('straight_road')

    # lane_center
    # task_generator.generate_task('straight_road_no_start_tile')

    # dont_crush_duckie
    task_generator.generate_task(map_name='straight_road_duckie', initial_pose=(0,0))

    # solution = NoMoveTaskSolution(task_generator.generated_task)
    # solution = Ride1MTaskSolution(task_generator.generated_task)
    # solution = LaneCenterTaskSolution(task_generator.generated_task)
    solution = DontCrushDuckieTaskSolution(task_generator.generated_task)
    solution.solve()