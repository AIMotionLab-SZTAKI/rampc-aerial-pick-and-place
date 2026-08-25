import os
import numpy as np
import copy
import time
import glfw
from aiml_virtual.trajectory.trajectory import Trajectory
from aiml_virtual.trajectory.car_trajectory import CarTrajectory
from aiml_virtual.controller.car_lpv_controller import CarLPVController
from aiml_virtual.scene import Scene
from aiml_virtual.simulator import Simulator
from aiml_virtual import xml_directory
from aiml_virtual.simulated_object.dynamic_object.controlled_object.car import Car
from aiml_virtual.simulated_object.dynamic_object.dynamic_object import TeardropPayload
from aiml_virtual.utils.utils_general import quaternion_from_euler
from scipy.spatial.transform import Rotation
from scipy.interpolate import interp1d
import mujoco
from mujoco_mpc import xml_directory as xml_save_directory
from mujoco_mpc.mpc.mujoco_acados_mpc import Phases

class GraspingPredictor:
    def __init__(self, main_sim: Simulator, car_trajectory: CarTrajectory, time_horizon: int, mpc_timestep: float):
        super().__init__()
        self.main_sim = main_sim

        scn = Scene(os.path.join(xml_directory, "empty_checkerboard.xml"), save_filename=os.path.join(xml_save_directory, "grasping_predictor.xml"))

        payload = TeardropPayload()

        payload_eul = [0, 0, 0]
        payload_quat = quaternion_from_euler(*payload_eul)
        payload_quat_str = " ".join(map(str, payload_quat)) # convert to string
        scn.add_object(payload, "0 0 0.2", payload_quat_str)

        car = Car(has_trailer=True)
        car.update_frequency = 20
    
        car.trajectory = copy.deepcopy(car_trajectory)

        scn.add_object(car, pos="0 0 0.05", quat='1 0 0 0')

        car.controller = CarLPVController(car.mass, car.inertia)

        self.sim = Simulator(scn)

        self.sim.model.opt.timestep = 0.01

        self.save_every_n_data = int(mpc_timestep / self.sim.model.opt.timestep)

        self.N = time_horizon * self.save_every_n_data

        self.prediction = {
            "load_pos": np.zeros((3, time_horizon)),
            "load_rot": np.zeros((3, time_horizon)),
            "car_pos": np.zeros((3, time_horizon)),
            "car_rot": np.zeros((3, time_horizon)),            
            "load_vel": np.zeros((3, time_horizon)),
            "load_ang_vel": np.zeros((3, time_horizon)),              
            "car_vel": np.zeros((3, time_horizon)),
            "car_ang_vel": np.zeros((3, time_horizon)),
            "time": np.zeros((1, time_horizon))
        }

    def evaluate(self):
        # self.sim.data.time = self.main_sim.data.time
        with self.sim.launch(with_display=False):
            self.sim.data.qpos = self.main_sim.data.qpos[9:39].copy()
            self.sim.data.qvel = self.main_sim.data.qvel[8:35].copy()
            # self.sim.tick()
            # self.sim.pause_physics()
            for i in range(self.N):
                self.sim.tick()
                if i % self.save_every_n_data == 0:
                    log_idx = int(i / self.save_every_n_data)
                    sim_data = np.hstack((self.sim.data.qpos[:14], self.sim.data.qvel[:12]))
                    idx = 0
                    for k, v in self.prediction.items():
                        if k == "time":
                            v[:, log_idx] = self.sim.data.time
                        elif k.endswith("rot"): # quaternions
                            v[:, log_idx] = Rotation.from_quat(np.roll(sim_data[idx : idx + 4], -1)).as_rotvec()
                            idx += 4
                        else:
                            v[:, log_idx] = sim_data[idx : idx + 3]
                            idx += 3
        return self.prediction.copy()
    
class DetachPredictor:
    def __init__(self, main_sim: Simulator, car_trajectory: CarTrajectory, time_horizon: int, mpc_timestep: float, 
                 same_as_grasping: bool = False, detach_pos_shift: np.ndarray = np.zeros(3)):
        self.main_sim = main_sim

        scn = Scene(os.path.join(xml_directory, "empty_checkerboard.xml"), save_filename=os.path.join(xml_save_directory, "detach_predictor.xml"))

        car = Car(has_trailer=True)
        car.update_frequency = 20
    
        car.trajectory = copy.deepcopy(car_trajectory)

        scn.add_object(car, pos="0 0 0.05", quat='1 0 0 0')

        car.controller = CarLPVController(car.mass, car.inertia)

        self.sim = Simulator(scn)

        self.sim.model.opt.timestep = 0.01

        self.save_every_n_data = int(mpc_timestep / self.sim.model.opt.timestep)

        self.N = time_horizon * self.save_every_n_data

        self.prediction = {
            "load_pos": np.zeros((3, time_horizon)),
            "load_rot": np.zeros((3, time_horizon)),
            "car_pos": np.zeros((3, time_horizon)),
            "car_rot": np.zeros((3, time_horizon)),            
            "load_vel": np.zeros((3, time_horizon)),
            "load_ang_vel": np.zeros((3, time_horizon)),              
            "car_vel": np.zeros((3, time_horizon)),
            "car_ang_vel": np.zeros((3, time_horizon)),
            "time": np.zeros((1, time_horizon))
        }
        
        self.car_name = car.name
        self.same_as_grasping = same_as_grasping
        self.detach_pos_shift = detach_pos_shift

    def evaluate(self):
        if self.same_as_grasping:
            qpos_idx = 16
            qvel_idx = 14
        else:
            qpos_idx = 39
            qvel_idx = 35

        with self.sim.launch(with_display=False):
            self.sim.data.qpos = self.main_sim.data.qpos[qpos_idx : qpos_idx+23].copy()
            # print(self.sim.data.qpos[0])
            self.sim.data.qvel = self.main_sim.data.qvel[qvel_idx : qvel_idx+21].copy()
            # self.sim.data.time = self.main_sim.data.time
            mujoco.mj_forward(self.sim.model, self.sim.data)            
            for i in range(self.N):
                self.sim.tick()
                if i % self.save_every_n_data == 0:
                    log_idx = int(i / self.save_every_n_data)
                    trailer_pos = self.sim.data.sensor(self.car_name + "_trailer_pos").data.copy()
                    trailer_quat = self.sim.data.sensor(self.car_name + "_trailer_quat").data.copy()
                    self.prediction["load_pos"][:, log_idx] = trailer_pos + Rotation.from_quat(np.roll(trailer_quat, -1)).apply(self.detach_pos_shift)
                    self.prediction["load_vel"][:, log_idx] = self.sim.data.sensor(self.car_name + "_trailer_vel").data.copy()
                    self.prediction["load_rot"][:, log_idx] = Rotation.from_quat(np.roll(trailer_quat, -1)).as_rotvec()
                    self.prediction["load_ang_vel"][:, log_idx] = self.sim.data.sensor(self.car_name + "_trailer_ang_vel").data.copy()
                    
                    self.prediction["car_pos"][:, log_idx] = self.sim.data.qpos[0:3]
                    self.prediction["car_vel"][:, log_idx] = self.sim.data.qvel[0:3]
                    self.prediction["car_rot"][:, log_idx] = Rotation.from_quat(np.roll(self.sim.data.qpos[3:7], -1)).as_rotvec()
                    self.prediction["car_ang_vel"][:, log_idx] = self.sim.data.qvel[3:6]
                    self.prediction["time"][:, log_idx] = self.sim.data.time
        return self.prediction.copy()
    

class StaticPredictor:
    def __init__(self, target: list, time_horizon: int):
        self.prediction = {
            "load_pos": np.tile(target[0], (time_horizon, 1)).T,
            "load_rot": np.tile(target[1], (time_horizon, 1)).T
        }


class HookupTrajectory(Trajectory):
    def __init__(self, main_sim: Simulator, car_trajectory: list[CarTrajectory], time_horizon: int, sampling_timestep: float, mpc_timestep: float, 
                 mpc_horizon: int, takeoff_pos=None, detach_pos_shift=np.zeros(3), landing_pos=None):
        if takeoff_pos is not None:
            self.takeoff_predictor = StaticPredictor(takeoff_pos, time_horizon)
            self.takeoff_prediction = self.takeoff_predictor.prediction
            self.takeoff_time = 3
            self.init_height = -0.5  # have to account for rod length
            self.takeoff_height = takeoff_pos[0][2]
            self.phase = Phases.takeoff
        else:
            self.phase = Phases.approach
            self.takeoff_time = 0
        self.grasping_predictor = GraspingPredictor(main_sim, car_trajectory[0], time_horizon, sampling_timestep)
        self.grasping_prediction = self.grasping_predictor.evaluate()
        if isinstance(car_trajectory[1], CarTrajectory):  # put down payload to moving platform
            self.detach_predictor = DetachPredictor(main_sim, car_trajectory[1], time_horizon, sampling_timestep, detach_pos_shift=detach_pos_shift)
            self.detach_prediction = self.detach_predictor.evaluate()
        elif isinstance(car_trajectory[1], list) and len(car_trajectory[1]) == 2:  # put down payload to the ground
            self.detach_predictor = StaticPredictor(car_trajectory[1], time_horizon)
            self.detach_prediction = self.detach_predictor.prediction
        elif isinstance(car_trajectory[1], list) and len(car_trajectory[1]) == 3:  # bring payload to hover, then put down to moving platform
            self.static_detach_predictor = StaticPredictor(car_trajectory[1][0:2], time_horizon)
            self.moving_detach_predictor = DetachPredictor(main_sim, car_trajectory[1][2], time_horizon, sampling_timestep, 
                                                           same_as_grasping=True, detach_pos_shift=detach_pos_shift)
            self.moving_detach_prediction = self.moving_detach_predictor.evaluate()
            self.detach_predictor = self.static_detach_predictor
            self.detach_prediction = self.static_detach_predictor.prediction

        # self.timestep = 0
        # self.sampling_timestep = sampling_timestep
        self.mpc_timestep = mpc_timestep
        self.mpc_horizon = mpc_horizon
        ref_time_grid = np.arange(0, time_horizon * sampling_timestep, sampling_timestep)
        # ref_time_grid = self.grasping_prediction["time"].flatten()  # use actual time from grasping predictor
        self.grasping_interp = {key: interp1d(ref_time_grid, arr, kind='linear', axis=1) for key, arr in self.grasping_prediction.items()}
        if hasattr(self, "detach_predictor"):
            if isinstance(self.detach_predictor, DetachPredictor):
                self.detach_interp = {key: interp1d(ref_time_grid, arr, kind='linear', axis=1) for key, arr in self.detach_prediction.items()}
        # print("Trajectory initialized")
        if landing_pos is not None:
            self.landing_pos = landing_pos[0]
            self.landing_yaw = Rotation.from_rotvec(landing_pos[1]).as_euler("xyz")[2]
            self.landing_time = 3
            self.landing_init_height = 0.2
            self.landing_height = self.landing_init_height - self.landing_pos[2]
            self.landing_horizontal = self.landing_height * 4 / 3  # this works nice in practice
            self.landing_initiation_pos = self.landing_pos + Rotation.from_rotvec(landing_pos[1]).apply(np.array([self.landing_horizontal, 0, self.landing_height]))

    def initiate_landing(self, pos, yaw, cur_time):
        self.land_init_pos = pos
        self.land_init_yaw = yaw
        self.land_init_time = cur_time
        self.time_to_init_landing = 1. + np.linalg.norm(pos[0:2] - self.landing_initiation_pos[0:2]) * 2
        self.time_to_land = 5.0
        self.landing_time = self.time_to_init_landing + self.time_to_land

    def evaluate(self, cur_time):
        if self.phase == Phases.takeoff:
            takeoff_prediction = self.takeoff_prediction.copy()
            time_since_takeoff = cur_time
            takeoff_prediction["load_pos"][2, :] = np.clip(time_since_takeoff / self.takeoff_time, 0, 1) * self.takeoff_height + np.clip((1 - time_since_takeoff / self.takeoff_time), 0, 1) * self.init_height
            return takeoff_prediction.copy()
        elif self.phase in (Phases.transport, Phases.detach, Phases.unhook) and isinstance(self.detach_predictor, StaticPredictor):
            return self.detach_prediction.copy()
        elif self.phase == Phases.land:
            if cur_time - self.land_init_time <= self.time_to_init_landing:
                landing_progress = (cur_time - self.land_init_time) / self.time_to_init_landing
                pos_ref = landing_progress * self.landing_initiation_pos + (1 - landing_progress) * self.land_init_pos
                rot_ref = Rotation.from_euler("z", landing_progress * self.landing_yaw + (1 - landing_progress) * self.land_init_yaw).as_rotvec()
            else:
                landing_progress = (cur_time - self.land_init_time - self.time_to_init_landing) / self.time_to_land
                pos_ref = landing_progress * self.landing_pos + (1 - landing_progress) * self.landing_initiation_pos
                rot_ref = Rotation.from_euler("z", self.landing_yaw).as_rotvec()
            return {
                "load_pos": np.tile(pos_ref, (self.mpc_horizon, 1)).T,
                "load_rot": np.tile(rot_ref, (self.mpc_horizon, 1)).T
            }
        else:
            interps = self.grasping_interp if self.phase in (Phases.approach, Phases.grasp) else self.detach_interp
            future_times = cur_time - self.takeoff_time + np.arange(self.mpc_horizon) * self.mpc_timestep
            future_slice = {key: f(future_times) for key, f in interps.items()}
            future_slice["time"] = future_times.reshape(1, -1)
            return future_slice
    
class StaticHookupTrajectory(Trajectory):
    def __init__(self, takeoff_pos, grasping_pos, detach_pos, time_horizon: int, sampling_time):
        self.takeoff_pos = takeoff_pos
        self.grasping_pos = grasping_pos
        self.detach_pos = detach_pos
        self.init_height = -0.5  # have to account for rod length
        # self.target_height = takeoff_pos[0][2]
        self.target_height = 0.3
        self.target = takeoff_pos
        self.phase = 0
        self.time_horizon = time_horizon
        self.takeoff_time = 3
        self.time_since_takeoff = 0
        self.sampling_time = sampling_time

    def grasp(self):
        self.target = self.grasping_pos
        self.phase = 1

    def detach(self):
        self.target = self.detach_pos
        self.phase = 2

    def evaluate(self):
        if self.phase == 0:  # takeoff
            # if self.time_since_takeoff <= self.takeoff_time:
            self.target[0][2] = np.clip(self.time_since_takeoff / self.takeoff_time, 0, 1) * self.target_height + np.clip((1 - self.time_since_takeoff / self.takeoff_time), 0, 1) * self.init_height
            # else:
            #     self.target[0][2] = np.clip((1 - (self.time_since_takeoff - self.takeoff_time) / self.takeoff_time), 0, 1) * self.target_height + np.clip((self.time_since_takeoff-self.takeoff_time) / self.takeoff_time, 0, 1) * self.init_height
        # print(self.target[0][2])
        output = {
            "load_pos": np.tile(self.target[0], (self.time_horizon, 1)).T,
            "load_rot": np.tile(self.target[1], (self.time_horizon, 1)).T
        }
        self.time_since_takeoff += self.sampling_time
        return output

