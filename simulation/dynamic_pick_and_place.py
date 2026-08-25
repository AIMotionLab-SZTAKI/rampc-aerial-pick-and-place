import os
import numpy as np
from aiml_virtual import scene, simulator, xml_directory
from aiml_virtual.simulated_object.dynamic_object.controlled_object.car import Car
from mujoco_mpc import xml_directory as xml_save_directory
from mujoco_mpc.simulated_objects import FixedPropBumblebee, LoadOnBumblebee
from mujoco_mpc.mpc.mujoco_acados_mpc import MujocoAcadosMPC, Phases
from mujoco_mpc.mpc.mpc_config import RobustDroneMpcConfig
from mujoco_mpc.utils.car_trajectory_generators import paperclip, DelayedCarTrajectory
from mujoco_mpc.utils.drone_reference_generators import HookupTrajectory
from mujoco_mpc.utils.script_helpers import (add_payload_on_trailer, set_camera_parameters,
                                             create_drone_payload_control_model, add_detach_trailer,
                                             TurnoffController)
from mujoco_mpc.parameter_estimation import ExtendedKalmanFilterMujoco as ParamEKF
from scipy.spatial.transform import Rotation
from mujoco_mpc.utils.script_helpers import Scenario


# define scenarios with different parameters
scenarios = [
    Scenario(
        drone_y=None,  # if None, drone_init_xy is used, otherwise drone_y is used to 
                       # compute initial position on the boundary of the flight space
        roll=0.29,  # car starting point on paperclip shaped path, 0.29 equals to initial position in real experiments
        speed=0.0,  # later scaled to [0.4, 0.6]
        grasp_window_start=12.0,
        detach_window_start=16.0,
        nominal_mass=0.05,
        actual_mass=0.1,
        robust_adaptive=True,  # can use nominal MPC if this is False
        drone_init_xy=(-1.0, 2.0),
        drone_z=0.8,
        max_duration=50
    ),
    Scenario(
        drone_y=None,
        roll=0.29,
        speed=0.5,
        grasp_window_start=6.0,
        detach_window_start=16.0,
        nominal_mass=0.05,
        actual_mass=0.2,
        robust_adaptive=True,
        drone_init_xy=(-1.0, -2.0),
        drone_z=0.8,
        max_duration=40
    ),
    Scenario(
        drone_y=None,
        roll=0.29,
        speed=1.0,
        grasp_window_start=9.5,
        detach_window_start=12.5,
        nominal_mass=0.05,
        actual_mass=0.15,
        robust_adaptive=True,
        drone_init_xy=(1.0, -2.0),
        drone_z=0.8,
        max_duration=35
    ),
]

def main(scenario: Scenario, hookup_constraint_params: dict = None, takeoff_and_land=False):
    # Define scenario parameters: drone pos, car trajectory shift, car speed
    path_points = [np.roll(paperclip(), shift=int(scenario.roll*45), axis=0), np.roll(paperclip(), shift=int(scenario.roll*45)-21, axis=0)]
    path_points = [np.vstack((points, points)) for points in path_points]

    # Create the main simulation
    scn = scene.Scene(os.path.join(xml_directory, "empty_checkerboard.xml"), save_filename=os.path.join(xml_save_directory, "main_scene.xml"))

    bb = FixedPropBumblebee()
    drone_z = 0.07 if takeoff_and_land else scenario.drone_z
    if scenario.drone_y is not None:
        drone_x = 2*scenario.drone_y if scenario.drone_y < 0.5 else 0
        drone_y = 2*(scenario.drone_y - 0.5) if scenario.drone_y >= 0.5 else 0
        drone_pos = np.array([5 * drone_x - 2.5, 7 * drone_y - 3.5, drone_z])
    else:
        drone_pos = np.array([scenario.drone_init_xy[0], scenario.drone_init_xy[1], drone_z])
    drone_quat = "1 0 0 0"
    
    scn.add_object(bb, " ".join(map(str, drone_pos)), " ".join(map(str, drone_quat)), "0.5 0.5 0.5 1")

    car_trajectory_0 = DelayedCarTrajectory()
    car_trajectory_0.build_from_points_const_speed(path_points=path_points[0], path_smoothing=1e-4, 
                                                    path_degree=5, const_speed=scenario.speed * (0.6-0.4) + 0.4)
    kwargs = {k: v for k, v in {"constraint_params": hookup_constraint_params}.items() if v is not None}  # pass only if not None
    car_0, payload, hookup_constraint_params = add_payload_on_trailer(car_trajectory_0, scn, payload_mass=scenario.actual_mass, **kwargs)

    car_trajectory_1 = DelayedCarTrajectory()
    car_trajectory_1.build_from_points_const_speed(path_points=path_points[1], path_smoothing=1e-4, 
                                                         path_degree=5, const_speed=scenario.speed * (0.6-0.4) + 0.4)
    car_1, detach_constraint_params = add_detach_trailer(car_trajectory_1, scn)

    constraint_params = {k: hookup_constraint_params[k] + detach_constraint_params[k] for k in hookup_constraint_params} # merge dicts


    sim = simulator.Simulator(scn)

    # Create the MuJoCo model for computing the MPC
    control_model, control_data, control_xml_name = create_drone_payload_control_model(drone_pos, drone_quat)

    # Initialize EKF
    ekf_scn = scene.Scene(os.path.join(xml_directory, "empty_checkerboard.xml"), save_filename=os.path.join(xml_save_directory, "estimator_scene.xml"))
    ekf_scn.add_object(LoadOnBumblebee(), "0 0 1.615", "1 0 0 0")
    ekf_sim = simulator.Simulator(ekf_scn)

    R = np.diag(np.hstack((1e-4*np.ones(8), 1e-3*np.ones(2), 1e-3*np.ones(8), 1e-3*np.ones(2))))
    R[12, 12] = 1e-4

    # Initialize zoro
    W_dist = np.hstack((1e-3 * np.ones(10), 2e-2 * np.ones(3), 1e-2 * np.ones(3), 1e-2 * np.ones(4)))

    # Initialize controller and trajectory
    N = 25

    mpc_config = RobustDroneMpcConfig(
        Q_x = np.diag(np.hstack((10*np.ones(2), 30*np.ones(1), 2*np.ones(3),
                                2*np.ones(2), 2*np.ones(2),
                                4*np.ones(3), 10*np.ones(3),
                                2*np.ones(2), 2*np.ones(2)))),
        Q_u = np.diag([5, 20, 20, 20]),
        timestep = 0.05,
        u_ref = np.array([np.sum(control_model.body_mass[1:8]) * 9.81, 0, 0, 0]),  # nominal hovering input
        N = N,
        x_lb = np.hstack((-10*np.ones(control_model.nv),-10*np.ones(control_model.nv))),
        x_ub = np.hstack((10*np.ones(control_model.nv),10*np.ones(control_model.nv))),
        u_lb = np.array([0, -1, -1, -1]),
        u_ub = np.array([20, 1, 1, 1]),
        qp_solver = 'PARTIAL_CONDENSING_HPIPM',
        nlp_solver_type = 'SQP_RTI',
        print_level = 0,
        contact_treshold=np.array([0.02, 0.045, 0.04]),
        payload_mass = scenario.nominal_mass,
        transport_vel_weight=16.0,
        transport_yaw_weight=1.0,
        payload_estimator=ParamEKF(ekf_sim.model, ekf_sim.data, R=R, Q=1e-7*np.eye(1), P0=np.diag([0.1**2])) if scenario.robust_adaptive else None,
        P0_mat = 1e-4 * np.eye(2 * control_model.nv),
        W_mat = np.diag(np.hstack((0.1**2, W_dist))),
        input_G = True,
        output_P_matrices = True,
    )
    mpc = MujocoAcadosMPC(control_model, control_data, control_xml_name, constraint_params, mpc_config, 
                          use_zoro_update=scenario.robust_adaptive)
    bb.controller = mpc

    bb.update_frequency = 50

    if takeoff_and_land:
        load_pos_ref = drone_pos.copy()
        load_pos_ref[2] = 0.3

    planner_horizon = scenario.max_duration * bb.update_frequency + N + 200
    bb.trajectory = HookupTrajectory(sim, [car_trajectory_0, car_trajectory_1], planner_horizon, 
                                     1 / bb.update_frequency, bb.controller.dt, N, takeoff_pos=[load_pos_ref, np.zeros(3)] if takeoff_and_land else None,
                                     landing_pos=[np.array([0.0, -0.6, -0.75]), np.array([0, 0, np.pi/2])] if takeoff_and_land else None)

    bb.controller.phase = Phases.takeoff if takeoff_and_land else Phases.approach

    bb.trajectory.phase = bb.controller.phase

    takeoff_time = bb.trajectory.takeoff_time if takeoff_and_land else 0.0
    if takeoff_and_land:
        car_trajectory_0.set_delay_time(bb.trajectory.takeoff_time)
        car_trajectory_1.set_delay_time(bb.trajectory.takeoff_time)
        car_max_torque = Car.MAX_TORQUE
        # Prevent car from starting before the drone takes off
        Car.MAX_TORQUE = 0.0
        bb.trajectory.takeoff_time = 2.2

    grasp_time = -1
    unhook_time = -1

    # Launch simulation
    with sim.launch(width=1536, height=864, with_display=True):
        set_camera_parameters(sim, 3.5, 140, -30, [1.0, -1.0, 0.5])
        # set_camera_parameters(sim, 2, 90, -30, [0, 0, 1])
        if takeoff_and_land:
            sim.data.qpos[7] = -1.6
            sim.data.qpos[8] = 0.0

        # sim.visualizer.toggle_record()  # uncomment to record video (make sure to have ffmpeg installed)

        while not sim.display_should_close() and sim.data.time < scenario.max_duration:
            # sim.visualizer.mjvCamera.lookat = list(sim.data.qpos[0:3])  # uncomment to have camera follow the drone
            sim.tick()

            if sim.data.time > takeoff_time and bb.controller.phase == Phases.takeoff and unhook_time < 0:
                bb.controller.phase = Phases.approach
                bb.trajectory.takeoff_time = takeoff_time
                # start cars
                Car.MAX_TORQUE = car_max_torque

            if sim.data.time > scenario.grasp_window_start + takeoff_time and not bb.controller.grasp_time_passed:
                bb.controller.grasp_time_passed = True
                sim.model.site("hookup_constraint").size[0] = 5e-3

            if sim.data.time > scenario.detach_window_start + takeoff_time and not bb.controller.detach_time_passed:
                bb.controller.detach_time_passed = True
                sim.model.site("detach_constraint").size[0] = 5e-3
            
            if bb.controller.phase in (Phases.transport, Phases.detach) and grasp_time < 0:
                grasp_time = sim.data.time

            if (grasp_time > 0 and sim.data.time > grasp_time + 1.0 and scenario.robust_adaptive and 
                not bb.controller.enable_estimation and unhook_time < 0):
                bb.controller.enable_estimation = True
                # print("estimation enabled at time", sim.data.time)

            if bb.controller.phase == Phases.unhook and unhook_time < 0:
                unhook_time = sim.data.time
                bb.controller.enable_estimation = False
                # print("estimation disabled at time", sim.data.time)

            if bb.controller.phase == Phases.unhook and sim.data.time > unhook_time + 3.0:
                if takeoff_and_land:
                    qpos = sim.data.qpos.copy()
                    drone_rot = Rotation.from_quat(np.roll(qpos[3:7], -1))
                    drone_hook_pos = (qpos[0:3] + drone_rot.apply(np.array([0, 0, -FixedPropBumblebee.COG_TO_HINGE_Y])) +
                                    (drone_rot * Rotation.from_euler("YXZ", (qpos[7], 0, 0))).apply(np.array((0, 0, -FixedPropBumblebee.HINGE_Y_TO_HINGE_X))) +
                                    (drone_rot * Rotation.from_euler("YXZ", (qpos[7], qpos[8], 0))).apply(np.array((0, 0, -(FixedPropBumblebee.ROD_LENGTH + 
                                                                                                                            FixedPropBumblebee.ROD_TO_HOOK_TIP))))
                                    )                    
                    bb.trajectory.initiate_landing(drone_hook_pos, Rotation.from_quat(np.roll(qpos[3:7], -1)).as_euler("xyz")[2], sim.data.time)
                    bb.controller.phase = Phases.land
                    bb.trajectory.phase = Phases.land

                else:
                    break
            
            if bb.controller.phase == Phases.land and sim.data.time >= bb.trajectory.land_init_time + bb.trajectory.landing_time:
                    if isinstance(bb.controller, MujocoAcadosMPC):  # save last pose and turn off controller
                        qpos_last = sim.data.qpos.copy()
                        bb.controller = TurnoffController()  # turn off controller after landing
                    else:
                        sim.data.qpos[0:9] = qpos_last[0:9]
                        sim.data.qvel[0:8] = np.zeros(8)

            bb.trajectory.phase = bb.controller.phase


if __name__ == "__main__":
    scenario = scenarios[0]  # change index to select different scenarios
    main(scenario, takeoff_and_land=True, hookup_constraint_params={"center_point": [np.array((0.3, 0.0, -0.2))], "radius": [0.5]})
