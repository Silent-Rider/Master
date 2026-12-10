from dont_crush_duckie import *
from dont_crush_pedestrian import DontCrushPedestrianTaskSolution
from no_move import *
from ride_1_m import *
from lane_center import *
from ride_3_m_duckiebot import *
from trafficlight import *
from dont_crush_duckie import *
from roundtrip import *
from random_map import *
from random_map_aggressive import *
from straight_corner import *
from left_corner import *
from right_corner import *
from gym_duckietown.tasks.default.task_generator import DefaultTaskGenerator

if __name__ == "__main__":
    generator = DefaultTaskGenerator()

    #no_move
    # generator.generate_task()

    # ride_1_m
    # generator.generate_task(map_name='straight_road')

    # lane_center
    # generator.generate_task(map_name='straight_road_no_start_tile')

    # dont_crush_duckie
    # generator.generate_task(map_name='straight_road_duckie', initial_pose=(0,0))

    # ride_3_m_duckiebot
    # generator.generate_task(map_name='straight_road_with_side_floor_duckiebot', initial_pose=(0, 1))

    # trafficlight
    # generator.generate_task(map_name='straight_road_trafficlight', initial_pose=(0,0))

    # dont_crush_pedestrian
    # generator.generate_task(map_name='straight_road_with_side_floor_pedestrians', initial_pose=(0, 1))

    # roundtrip
    # generator.generate_task(map_name='straight_road_10_tiles_no_start_tile')

    # random_map
    # generator.generate_task(map_name='random_map')

    # random_map_aggressive
    # generator.generate_task(map_name='random_map_aggressive')

    #straight_corner & left_corner
    # generator.generate_task(map_name='udem1', initial_pose=(4, 1))

    #right_corner
    generator.generate_task(map_name='udem1', initial_pose=(3, 2))

    generated_task = generator.generated_task

    # solution = NoMoveTaskSolution(generated_task)
    # solution = Ride1MTaskSolution(generated_task)
    # solution = LaneCenterTaskSolution(generated_task)
    # solution = DontCrushDuckieTaskSolution(generated_task)
    # solution = Ride3MDuckiebotTaskSolution(generated_task, True)
    # solution = TrafficlightTaskSolution(generated_task, True)
    # solution = DontCrushPedestrianTaskSolution(generated_task, True)
    # solution = RoundtripTaskSolution(generated_task)
    # solution = RandomMapTaskSolution(generated_task)
    # solution = RandomMapAggressiveTaskSolution(generated_task)
    # solution = StraightCornerTaskSolution(generated_task)
    # solution = LeftCornerTaskSolution(generated_task)
    solution = RightCornerTaskSolution(generated_task)

    solution.solve()