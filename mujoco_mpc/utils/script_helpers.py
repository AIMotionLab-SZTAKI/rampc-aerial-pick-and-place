import os
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
from aiml_virtual import scene, simulator, xml_directory
from aiml_virtual.trajectory import trajectory
from aiml_virtual.trajectory.car_trajectory import CarTrajectory
from aiml_virtual.utils.utils_general import quaternion_from_euler
from aiml_virtual.simulated_object.dynamic_object.controlled_object.car import Car, TRAILER
from aiml_virtual.controller.car_lpv_controller import CarLPVController
from mujoco_mpc import xml_directory as xml_save_directory
from mujoco_mpc.simulated_objects import FixedPropBumblebee, ConstrainedPayload, LoadOnBumblebee, DetachCar
from mujoco_mpc.mpc.mujoco_acados_mpc import Phases
from dataclasses import dataclass


class TurnoffController:
    def __init__(self):
        # dummy properties to avoid errors
        self.log = {"sphere_distance": [1.0]}
        self.phase = Phases.land
        self.grasp_time_passed = True
        self.detach_time_passed = True
        self.enable_estimation = False
        self.status = 0

    def compute_control(self, *args, **kwargs):
        return np.zeros(4)


class TakeoffSetpoint(trajectory.Trajectory):
    def __init__(self, load_pos, load_rot):
        super().__init__()
        self.load_pos = load_pos
        self.load_rot = load_rot
        self.output = {}

    def evaluate(self):
        # here the target setpoint is constant
        self.output["load_pos"] = self.load_pos
        self.output["load_rot"] = self.load_rot
        return self.output


def is_body_in_contact(model, data, body1_name, body2_name):
    # Convert names to body IDs
    body1_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body1_name)
    body2_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body2_name)

    # Check each contact
    for i in range(data.ncon):
        contact = data.contact[i]
        body_a = model.geom_bodyid[contact.geom1]
        body_b = model.geom_bodyid[contact.geom2]

        if (body_a == body1_id and body_b == body2_id) or \
           (body_a == body2_id and body_b == body1_id):
            return True
    return False

def add_payload_on_trailer(car_trajectory: CarTrajectory, scn: scene.Scene, payload_mass=0.07, 
                           constraint_params={"center_point": [np.array((0.7, 0.0, -0.6))], "radius": [0.7]}):
    # Set car and payload parameters
    car_pos = np.array([car_trajectory.pos_tck[1][0][0], car_trajectory.pos_tck[1][1][0], 0.052])
    heading_smoothing_index = 5
    car_heading = np.arctan2(car_trajectory.pos_tck[1][1][heading_smoothing_index] - car_trajectory.pos_tck[1][1][0],
                                car_trajectory.pos_tck[1][0][heading_smoothing_index] - car_trajectory.pos_tck[1][0][0])
    car_quat = quaternion_from_euler(0, 0, car_heading)
    car_rot = np.array([[np.cos(car_heading), -np.sin(car_heading), 0],
                        [np.sin(car_heading), np.cos(car_heading), 0],
                        [0, 0, 1]])
    payload_offset = np.array([-0.5, 0, 0.067])
    payload_pos = car_pos + car_rot @ payload_offset
    payload_quat = car_quat
    
    payload = ConstrainedPayload(constraint_params, payload_mass)


    scn.add_object(payload, " ".join(map(str, payload_pos)), " ".join(map(str, payload_quat)))
    
    car = Car(has_trailer=True)
    car.update_frequency = 20
    scn.add_object(car, pos=" ".join(map(str, car_pos)), quat=" ".join(map(str, car_quat)))
    car.trajectory = car_trajectory
    car.controller = CarLPVController(car.mass, car.inertia)
    
    return car, payload, constraint_params


def get_trailer_pos_from_qpos(qpos):
    # get the position of the center of the trailer that is carrying the payload
    assert qpos.shape[0] >= 27
    car_pos = qpos[7:10]
    # print(f"car_pos: {car_pos}")
    car_rot = Rotation.from_quat(np.roll(qpos[10:14], -1))
    # print(f"car_rot: {car_rot}")
    hitch_pos = car_pos + car_rot.apply([-TRAILER.CAR_COG_TO_HITCH, 0, 0])
    # print(f"hitch_pos: {hitch_pos}")
    car_to_rod_rot = car_rot * Rotation.from_quat(np.roll(qpos[20:24], -1))
    trailer_front_pos = hitch_pos + car_to_rod_rot.apply([-TRAILER.DRAWBAR_LENGTH, 0, 0])
    # print(f"trailer_front_pos: {trailer_front_pos}")
    car_to_trailer_rot = car_to_rod_rot * Rotation.from_euler('xyz', [0, 0, qpos[27]])
    trailer_pos = trailer_front_pos + car_to_trailer_rot.apply([-TRAILER.TRAILER_COG_TO_HITCH, 0, 0])
    return trailer_pos

def get_detach_trailer_pos_from_qpos(qpos):
    # get the position of the center of the trailer that is carrying the payload
    assert qpos.shape[0] >= 20
    car_pos = qpos[0:3]
    # print(f"car_pos: {car_pos}")
    car_rot = Rotation.from_quat(np.roll(qpos[3:7], -1))
    # print(f"car_rot: {car_rot}")
    hitch_pos = car_pos + car_rot.apply([-TRAILER.CAR_COG_TO_HITCH, 0, 0])
    # print(f"hitch_pos: {hitch_pos}")
    car_to_rod_rot = car_rot * Rotation.from_quat(np.roll(qpos[13:17], -1))
    trailer_front_pos = hitch_pos + car_to_rod_rot.apply([-TRAILER.DRAWBAR_LENGTH, 0, 0])
    # print(f"trailer_front_pos: {trailer_front_pos}")
    car_to_trailer_rot = car_to_rod_rot * Rotation.from_euler('xyz', [0, 0, qpos[20]])
    trailer_pos = trailer_front_pos + car_to_trailer_rot.apply([-TRAILER.TRAILER_COG_TO_HITCH, 0, 0])
    trailer_pos[2] = 0.111
    return trailer_pos

def get_detach_trailer_rot_from_qpos(qpos):
    # get the position of the center of the trailer that is carrying the payload
    assert qpos.shape[0] >= 24
    car_rot = Rotation.from_quat(np.roll(qpos[3:7], -1))
    car_to_rod_rot = car_rot * Rotation.from_quat(np.roll(qpos[13:17], -1))
    car_to_trailer_rot = car_to_rod_rot * Rotation.from_euler('xyz', [0, 0, qpos[20]])
    return car_to_trailer_rot
    
def add_detach_trailer(car_trajectory: CarTrajectory, scn: scene.Scene):
    # Set car and payload parameters
    car_pos = np.array([car_trajectory.pos_tck[1][0][0], car_trajectory.pos_tck[1][1][0], 0.052])
    heading_smoothing_index = 5
    car_heading = np.arctan2(car_trajectory.pos_tck[1][1][heading_smoothing_index] - car_trajectory.pos_tck[1][1][0],
                                car_trajectory.pos_tck[1][0][heading_smoothing_index] - car_trajectory.pos_tck[1][0][0])
    car_quat = quaternion_from_euler(0, 0, car_heading)
    
    constraint_radii = [0.5]    
    constraint_params = {
        "center_point": [np.array([-0.2, 0, -0.2])],
        "radius": constraint_radii
    }
    
    car = DetachCar(constraint_params)
    car.update_frequency = 20
    scn.add_object(car, pos=" ".join(map(str, car_pos)), quat=" ".join(map(str, car_quat)))
    car.trajectory = car_trajectory
    car.controller = CarLPVController(car.mass, car.inertia)
    
    return car, constraint_params


def create_drone_payload_control_model(drone_pos, drone_quat):
    scn = scene.Scene(os.path.join(xml_directory, "empty_checkerboard.xml"), save_filename=os.path.join(xml_save_directory, "control_scene.xml"))

    bb = LoadOnBumblebee()
    
    scn.add_object(bb, " ".join(map(str, drone_pos + np.array([0, 0, 1]))), " ".join(map(str, drone_quat)), "0.5 0.5 0.5 1")

    sim = simulator.Simulator(scn)

    return sim.model, sim.data, scn.xml_name

def set_camera_parameters(sim: simulator.Simulator, distance=4, azimuth=90, elevation=-35, lookat=[2, 0, 1]):
    sim.visualizer.mjvCamera.distance = distance
    sim.visualizer.mjvCamera.azimuth = azimuth
    sim.visualizer.mjvCamera.elevation = elevation
    sim.visualizer.mjvCamera.lookat = lookat


@dataclass
class Scenario:
    drone_y: float
    roll: float
    speed: float
    grasp_window_start: float
    detach_window_start: float
    nominal_mass: float
    actual_mass: float
    robust_adaptive: bool
    drone_z: float = 1.1
    max_duration: float = 40
    drone_init_xy: np.ndarray = None
    grasp_window_end: float = None
    detach_window_end: float = None