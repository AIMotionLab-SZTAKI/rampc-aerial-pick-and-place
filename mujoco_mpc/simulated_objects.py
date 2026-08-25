import numpy as np
import math
import xml.etree.ElementTree as ET
from typing import Optional
import mujoco
from aiml_virtual.utils import utils_general
from aiml_virtual.simulated_object.dynamic_object.controlled_object.drone import hooked_bumblebee, bumblebee, crazyflie
from aiml_virtual.simulated_object.dynamic_object.controlled_object.car import Car
from aiml_virtual.simulated_object.dynamic_object.controlled_object.controlled_object import ControlledObject
from aiml_virtual.simulated_object.dynamic_object.dynamic_object import TeardropPayload, BoxPayload
from aiml_virtual.simulated_object.mocap_object.mocap_object import MocapObject
from aiml_virtual.simulated_object.simulated_object import SimulatedObject
from mujoco_mpc import xml_directory
import os

BB = bumblebee.Bumblebee
CF = crazyflie.Crazyflie
light_magenta = "1 0.33 0.6 0.15"
light_green = "0.33 1 0.33 0.15"

class FixedPropBumblebee(hooked_bumblebee.HookedBumblebee2DOF):
    """
    This object is a Bumblebee with 2DoF hook. Differences compared to hooked_bumblebee.HookedBumblebee2DOF:
        - control inputs are collective thrust and torques, u = [ F tau ]
        - actuators are attached to the drone COG, not to the propellers
        - drone_contact_point site is added to the xml
        - qpos, qvel, and site positions are added to the sensor data
    """
    # ROD_LENGTH = 0.412
    ROD_LENGTH = 0.362
    COG_TO_HINGE_Y = 0.085
    HINGE_Y_TO_HINGE_X = 0.023
    MASS = 0.76
    ROD_TO_HOOK_TIP = 0.08

    def __init__(self):
        super().__init__()
        self.actuators = []
    
    def create_xml_element(self, pos: str, quat: str, color: str) -> dict[str, list[ET.Element]]:
        L = FixedPropBumblebee.ROD_LENGTH
        L1 = FixedPropBumblebee.COG_TO_HINGE_Y
        L2 = FixedPropBumblebee.HINGE_Y_TO_HINGE_X
        L3 = FixedPropBumblebee.ROD_TO_HOOK_TIP
        # grab the parent's xml to augment with our own
        bumblebee_xml = self.create_xml_drone(pos, quat, color)
        drone_body = bumblebee_xml["worldbody"][0]
        actuators = bumblebee_xml["actuator"]
        sensors = bumblebee_xml["sensor"]
        hook_name = f"{self.name}_hook"
        site_name = self.name + "_hook_base"
        # The hook structure consists of the rod (which is a geom in the xml), and the head of the hook (which is a body
        # in the xml, although it is welded to the parent body). The head of the hook in turn consists of other geoms.
        # The rationale is that although we could have the hook structure be only geoms, it's simpler to define the
        # geoms of the hook's 'head' in relation to the end of the rod
        hook = ET.SubElement(drone_body, "body", name=hook_name, pos="0 0 0")  # parent body of rod+hook_head
        # this site is at the end of the rod, which is the same as the base of the head of the hook
        ET.SubElement(hook, "site", name=site_name, pos=f"0 0 {L}", type="sphere", size="0.002")
        # In order to make a 2DOF joint, we just stack two 1DOF joints, as opposed to a ball joint, which would allow
        # rotation.
        # ET.SubElement(hook, "geom", type="capsule", pos="0 0 -0.03", size="0.005 0.03")
        ET.SubElement(hook, "joint", name=f"{hook_name}_y", axis="0 1 0", pos=f"0 0 -{L1}", damping="0.001")
        # ET.SubElement(hook, "geom", type="capsule", pos="0 0 -0.0715", size="0.005 0.0115")
        ET.SubElement(hook, "joint", name=f"{hook_name}_x", axis="1 0 0", pos=f"0 0 -{L1+L2}", damping="0.001")
        ET.SubElement(hook, "geom", name=f"{self.name}_rod", type="cylinder", fromto=f"0 0 -{L1+L2}  0 0 -{L+L1+L2}",
                      size="0.005", mass="0.009")
        # this is the body for the "head" of the hook, which is welded to the parent body
        hook_head = ET.SubElement(hook, "body", name=f"{hook_name}_head", pos=f"0 0 -{L+L1+L2}", euler="0 3.141592 3.141592")

        # ET.SubElement(hook_head, "joint", name=self.name + "joint", type="free")
        # ET.SubElement(hook_head, "geom", type="box", pos="0 0 -0.002", size="0.004 0.004 0.002", mass="0.02") # marker deck weight
        # ET.SubElement(hook_head, "geom", type="box", pos="0 0 -0.02", size="0.004 0.004 0.02", mass="0.0001")
        # ET.SubElement(hook_head, "geom", type="box", pos="0 0.019 -0.054", euler="0.92 0 0", size="0.004 0.004 0.026",
        #               mass="0.0001")
        # ET.SubElement(hook_head, "geom", type="box", pos="0 0.02 -0.0825", euler="-0.92 0 0", size="0.004 0.004 0.026",
        #               mass="0.0001")
        # ET.SubElement(hook_head, "geom", type="box", pos="0 -0.018 -0.085", euler="1.0472 0 0", size="0.004 0.004 0.026",
        #               mass="0.0001")
        margin = "0.0"
        capsule_width = "0.004"
        condim = "3"
        ET.SubElement(hook_head, "geom", type="capsule", pos="0 0 0.002", size=capsule_width+" 0.002", mass="0.035", condim=condim, margin=margin) # marker deck weight
        ET.SubElement(hook_head, "geom", type="capsule", pos="0 0 0.01", size=capsule_width+" 0.01", mass="0.0001", condim=condim, margin=margin)
        link1_length = 0.06/2
        link1_euler = np.pi/2
        link1_pos = np.array([link1_length, 0.03])
        link2_length = 0.037/2
        link2_pos = link1_pos + np.array([link1_length, link2_length])
        link2_euler = 0.0
        link3_length = np.sqrt(0.027**2 + 0.06**2)/2
        link3_pos = link2_pos + np.array([0, link2_length]) + np.array([-0.06/2, 0.027/2])
        link3_euler = np.arctan2(0.06, 0.027)
        link4_length = np.sqrt(0.027**2 + 0.06**2)/2
        link4_pos = link3_pos + np.array([-2*link3_pos[0], 0])
        link4_euler = -np.arctan2(0.06, 0.027)
        ET.SubElement(hook_head, "geom", type="capsule", pos=f"0 {link1_pos[0]} {link1_pos[1]}", euler=f"{link1_euler} 0 0", 
                      size=f"{capsule_width} {link1_length}", mass="0.0001", condim=condim, margin=margin)
        ET.SubElement(hook_head, "geom", type="capsule", pos=f"0 {link2_pos[0]} {link2_pos[1]}", euler=f"{link2_euler} 0 0", 
                      size=f"{capsule_width} {link2_length}", mass="0.0001", condim=condim, margin=margin)
        ET.SubElement(hook_head, "geom", type="capsule", pos=f"0 {link3_pos[0]} {link3_pos[1]}", euler=f"{link3_euler} 0 0", 
                      size=f"{capsule_width} {link3_length}", mass="0.0001", condim=condim, margin=margin)        
        ET.SubElement(hook_head, "geom", type="capsule", pos=f"0 {link4_pos[0]} {link4_pos[1]}", euler=f"{link4_euler} 0 0", 
                      size=f"{capsule_width} {link4_length}", mass="0.0001", condim=condim, margin=margin)
        ET.SubElement(hook_head, "site", name="drone_contact_point", pos=f"0 0 {L3}", type="sphere", size="0.003")  # TODO: BO has been ran with pos="0 0 0.085"

        sensors.append(ET.Element("framepos", objtype="site", objname=site_name, name=f"{self.name}_hook_pos"))
        sensors.append(ET.Element("framelinvel", objtype="site", objname=site_name, name=f"{self.name}_hook_vel"))
        sensors.append(ET.Element("framequat", objtype="site", objname=site_name, name=f"{self.name}_hook_quat"))
        sensors.append(ET.Element("frameangvel", objtype="site", objname=site_name, name=f"{self.name}_hook_ang_vel"))
        return bumblebee_xml

    def create_xml_drone(self, pos: str, quat: str, color: str) -> dict[str, list[ET.Element]]:
        name = self.name
        mass = f"{FixedPropBumblebee.MASS}"
        diaginertia = BB.DIAGINERTIA
        Lx1 = BB.OFFSET_X1
        Lx2 = BB.OFFSET_X2
        Ly = BB.OFFSET_Y
        Lz = BB.OFFSET_Z
        motor_param = BB.MOTOR_PARAM
        max_thrust = BB.MAX_THRUST
        cog = "0 0 0"
        drone = ET.Element("body", name=name, pos=pos, quat=quat)  # the top level body
        # need to rotate the body mesh to match optitrack orientation
        quat_mesh = utils_general.quaternion_from_euler(0, 0, math.radians(270))
        quat_mesh_str = str(quat_mesh[0]) + " " + str(quat_mesh[1]) + " " + str(quat_mesh[2]) + " " + str(quat_mesh[3])
        # this is the main body of the crazyflie (from mesh):
        ET.SubElement(drone, "geom", name=name + "_body", pos="0.0132 0 0", type="mesh", quat=quat_mesh_str,
                      mesh="bumblebee_body", rgba=color)
        ret = {"worldbody": [drone],
               "actuator": [],
               "sensor": []}
        # we give the inertia by hand instead of it auto-computing based on geoms
        ET.SubElement(drone, "inertial", pos=cog, diaginertia=diaginertia, mass=mass)
        ET.SubElement(drone, "joint", name=name, type="free")  # the free joint that allows this to move freely
        site_name = name + "_cog"
        # ET.SubElement(drone, "site", name=site_name, pos="0 0 0", size="0.03", rgba="1 0 0 1")  # center of gravity
        ET.SubElement(drone, "site", name=site_name, pos="0 0 0", size="0.005")  # center of gravity
        prop_site_size = "0.0001"
        prop_mass = "0.00001"  # mass of the propeller is approximately zero it seems
        prop_pos = [f"{Lx2} -{Ly} {Lz}",
                    f"-{Lx1} -{Ly} {Lz}",
                    f"-{Lx1} {Ly} {Lz}",
                    f"{Lx2} {Ly} {Lz}"]
        for i, propeller in enumerate(self.propellers):
            prop_name = f"{name}_prop{i}"
            prop_body = ET.SubElement(drone, "body", name=prop_name)  # propeller body in the kinematic chain
            mesh = f"bumblebee_{propeller.dir_mesh}_prop"
            ET.SubElement(prop_body, "geom", name=prop_name, type="mesh", mesh=mesh, mass=prop_mass,
                          pos=prop_pos[i], rgba=BB.PROP_COLOR)  # geom initialized from the mesh
            ET.SubElement(drone, "site", name=prop_name, pos=prop_pos[i], size=prop_site_size)

        actuator = ET.Element("general", site=site_name, name=f"{name}_actr{0}", gear="0 0 1 0 0 0", ctrllimited="true", ctrlrange=f"0 {4*max_thrust}")
        ret["actuator"].append(actuator)
        actuator = ET.Element("general", site=site_name, name=f"{name}_actr{1}", gear="0 0 0 1 0 0", ctrllimited="false")
        ret["actuator"].append(actuator)
        actuator = ET.Element("general", site=site_name, name=f"{name}_actr{2}", gear="0 0 0 0 1 0", ctrllimited="false")
        ret["actuator"].append(actuator)
        actuator = ET.Element("general", site=site_name, name=f"{name}_actr{3}", gear="0 0 0 0 0 1", ctrllimited="false")
        ret["actuator"].append(actuator)

        ret["sensor"].append(ET.Element("gyro", site=site_name, name=name + "_gyro"))
        ret["sensor"].append(ET.Element("framelinvel", objtype="site", objname=site_name, name=name + "_velocimeter"))
        ret["sensor"].append(ET.Element("accelerometer", site=site_name, name=name + "_accelerometer"))
        ret["sensor"].append(ET.Element("framepos", objtype="site", objname=site_name, name=name + "_posimeter"))
        ret["sensor"].append(ET.Element("framequat", objtype="site", objname=site_name, name=name + "_orimeter"))
        ret["sensor"].append(
            ET.Element("frameangacc", objtype="site", objname=site_name, name=name + "_ang_accelerometer"))
        return ret

    def bind_to_data(self, data: mujoco.MjData) -> None:
        if self.model is None:
            raise RuntimeError
        if self.controller is None:
            self.set_default_controller()
        self.data = data

        # if self.controller.nq == self.controller.model.nq:  # no payload in control model
        #     jnt_names = [self.name, self.name + '_hook_y', self.name + '_hook_x']
        #     self.sensors["qpos"] = [self.data.joint(name).qpos for name in jnt_names]
        #     self.sensors["qvel"] = [self.data.joint(name).qvel for name in jnt_names]
        # else:
        self.sensors["qpos"] = self.data.qpos
        self.sensors["qvel"] = self.data.qvel
        self.sensors["drone_contact_pos"] = self.data.site("drone_contact_point").xpos
        try:
            self.sensors["load_hook_center_point"] = self.data.site("ConstrainedPayload_0_hook_center_point").xpos
            self.sensors["load_contact_pos"] = self.data.site("ConstrainedPayload_0_contact_point").xpos  # TODO this is not very nice
        except KeyError:
            print("No constrained payload added to scene, checking constrained box payload...")
            try:
                self.sensors["load_hook_center_point"] = self.data.site("ConstrainedBoxPayload_0_hook_center_point").xpos
                self.sensors["load_contact_pos"] = self.data.site("ConstrainedBoxPayload_0_contact_point").xpos  # TODO this is not very nice
            except KeyError:
                print("No constrained payload added to scene, this can lead to MPC errors!")
        try:
            self.sensors["detach_platform_center"] = self.data.site("DetachCar_0_trailer_connection_point").xpos
        except KeyError:
            # print("No second car with trailer added to scene, this can lead to MPC errors!")
            self.sensors["detach_platform_center"] = np.array([0., 0., -10.]) # bury it underground
        for i in range(4):
            self.actuators.append(self.data.actuator(f"{self.name}_actr{i}").ctrl)

    def update(self) -> None:
        if self.trajectory is not None and self.controller is not None:
            setpoint = self.trajectory.evaluate(self.data.time)
            self.ctrl_output = self.controller.compute_control(state=self.state, setpoint=setpoint, time=self.data.time)
            for i in range(4):
                self.actuators[i][0] = self.ctrl_output[i]



class LoadOnBumblebee(FixedPropBumblebee):
    """
    This object is a Bumblebee with 2DoF hook and attached payload. Differences compared to FixedPropBumblebee:
        - payload is added to the object through a 2DoF joint
        - different sensors can also be added
    """
    
    def create_xml_element(self, pos: str, quat: str, color: str) -> dict[str, list[ET.Element]]:
        bumblebee_xml = super().create_xml_element(pos, quat, color)

        # Extract hook_head, it's a subelement of the hook body
        worldbody = bumblebee_xml["worldbody"][0]
        hook_head = None
        for body in worldbody.findall("body"):
            if body.attrib.get("name") == f"{self.name}_hook":
                for sub_body in body.findall("body"):
                    if sub_body.attrib.get("name") == f"{self.name}_hook_head":
                        hook_head = sub_body
        
        # add another 2 DoF joint and payload
        # these are mainly copied from TeardropPayload
        load_mass = "0.1"  # it is instantly modified by MPC
        segment_mass = "0.0001"
        black = "0 0 0 1"
        load_name = self.name + "_payload"
        load_pos = f"0 0 {FixedPropBumblebee.ROD_TO_HOOK_TIP + 0.16}"
        load_eul = [np.pi, 0, -np.pi/2]
        load_quat = utils_general.quaternion_from_euler(*load_eul)
        load_quat_str = " ".join(map(str, load_quat)) # convert to string
        payload = ET.SubElement(hook_head, "body", name=load_name, pos=load_pos, quat=load_quat_str)
        ET.SubElement(payload, "joint", name=f"{load_name}_y", axis="0 1 0", pos="0 0 0.16", damping="0.01")
        ET.SubElement(payload, "joint", name=f"{load_name}_x", axis="1 0 0", pos="0 0 0.16", damping="0.01")
        ET.SubElement(payload, "geom", name=load_name, type="mesh", mesh="payload_simplified", pos="0 0 0.0405",
                      rgba="0 0 0 1", euler="1.57 0 0", mass=segment_mass)
        ET.SubElement(payload, "geom", name=f"{load_name}_bottom", type="box", size=".016 .016 .02",
                      pos="0 0 0.0175", mass=load_mass, rgba="1.0 1.0 1.0 0.0")
        ET.SubElement(payload, "geom", type="capsule", pos="0 0 0.075", size="0.004 0.027", rgba=black,
                      mass=segment_mass)
        ET.SubElement(payload, "geom", type="capsule", pos="0 0.01173 0.10565", euler="-1.12200 0 0",
                      size="0.004 0.01562", rgba=black, mass=segment_mass)
        ET.SubElement(payload, "geom", type="capsule", pos="0 0.01061 0.10439", euler="-1.17810 0 0",
                      size="0.004 0.01378", rgba=black, mass=segment_mass)
        ET.SubElement(payload, "geom", type="capsule", pos="0 0.02561 0.11939", euler="-0.39270 0 0",
                      size="0.004 0.01378", rgba=black, mass=segment_mass)
        ET.SubElement(payload, "geom", type="capsule", pos="0 0.02561 0.14061", euler="0.39270 0 0",
                      size="0.004 0.01378", rgba=black, mass=segment_mass)
        ET.SubElement(payload, "geom", type="capsule", pos="0 0.01061 0.15561", euler="1.17810 0 0",
                      size="0.004 0.01378", rgba=black, mass=segment_mass)
        ET.SubElement(payload, "geom", type="capsule", pos="0 -0.01061 0.15561", euler="1.96350 0 0",
                      size="0.004 0.01378", rgba=black, mass=segment_mass)
        ET.SubElement(payload, "geom", type="capsule", pos="0 -0.02561 0.14061", euler="2.74889 0 0",
                      size="0.004 0.008", rgba=black, mass=segment_mass)
        
        return bumblebee_xml

    def bind_to_data(self, data: mujoco.MjData) -> None:
        if self.model is None:
            raise RuntimeError
        if self.controller is None:
            self.set_default_controller()
        self.data = data

        # if self.controller.nq == self.controller.model.nq: 
        #     jnt_names = [self.name, self.name + '_hook_y', self.name + '_hook_x']
        #     self.sensors["qpos"] = [self.data.joint(name).qpos for name in jnt_names]
        #     self.sensors["qvel"] = [self.data.joint(name).qvel for name in jnt_names]
        # else:
        self.sensors["qpos"] = self.data.qpos
        self.sensors["qvel"] = self.data.qvel
        # self.sensors["drone_contact_pos"] = self.data.site("drone_contact_point").xpos
        # self.sensors["load_contact_pos"] = self.data.site("load_contact_point").xpos  # TODO this is not very nice
        for i in range(4):
            self.actuators.append(self.data.actuator(f"{self.name}_actr{i}").ctrl)

class ConstrainedPayload(TeardropPayload):
    def __init__(self, constraint_params: dict, mass: float):
        super().__init__()
        self.constraint_params = constraint_params
        self.body_mass = mass

    def create_xml_element(self, pos: str, quat: str, color: str) -> dict[str, list[ET.Element]]:
        xml_root = super().create_xml_element(pos, quat, color)
        for geom in xml_root["worldbody"][0].findall("geom"):
            if geom.get("name") == self.name + "_bottom":
                geom.set("mass", str(self.body_mass))

        ET.SubElement(xml_root["worldbody"][0], 
                        "site", 
                        name="hookup_constraint", 
                        pos=" ".join(map(str, self.constraint_params["center_point"][0])), 
                        type="sphere", size=str(self.constraint_params["radius"][0]), 
                        rgba=light_green
                        )
            # Left here only for visualization
            # ET.SubElement(xml_root["worldbody"][0], 
            #               "site", 
            #               name=f"constraint_center_{i}", 
            #               pos=" ".join(map(str, self.constraint_params["center_point"][i])), 
            #               type="sphere", size="0.05", 
            #               rgba="0 0 0 1"
            #               )
        # ET.SubElement(xml_root["worldbody"][0], 
        #               "site", 
        #               name="payload_bound", 
        #               pos="0 0 0.04", 
        #               type="sphere", size="0.055", # size obtained from stl_min_sphere.py + mesh scaling 
        #               rgba="0 0 0 0.3"
        #               )
        ET.SubElement(xml_root["worldbody"][0], 
                    "site", 
                    name="payload_com", 
                    pos="0 0 0", 
                    type="sphere", size="0.06", # size obtained from stl_min_sphere.py + mesh scaling 
                    rgba="0 0 0 0"
                    )
        return xml_root
    
class ConstrainedBoxPayload(BoxPayload):
    def __init__(self, constraint_params: dict, mass: float):
        super().__init__()
        self.constraint_params = constraint_params
        self.body_mass = mass

    def create_xml_element(self, pos: str, quat: str, color: str) -> dict[str, list[ET.Element]]:
        xml_root = super().create_xml_element(pos, quat, color)
        for geom in xml_root["worldbody"][0].findall("geom"):
            if geom.get("name") == self.name:
                geom.set("mass", str(self.body_mass))

        ET.SubElement(xml_root["worldbody"][0], 
                        "site", 
                        name="hookup_constraint", 
                        pos=" ".join(map(str, self.constraint_params["center_point"][0])), 
                        type="sphere", size=str(self.constraint_params["radius"][0]), 
                        rgba="0 0 0 0.3"
                        )
            # Left here only for visualization
            # ET.SubElement(xml_root["worldbody"][0], 
            #               "site", 
            #               name=f"constraint_center_{i}", 
            #               pos=" ".join(map(str, self.constraint_params["center_point"][i])), 
            #               type="sphere", size="0.05", 
            #               rgba="0 0 0 1"
            #               )
        # ET.SubElement(xml_root["worldbody"][0], 
        #               "site", 
        #               name="payload_bound", 
        #               pos="0 0 0.04", 
        #               type="sphere", size="0.055", # size obtained from stl_min_sphere.py + mesh scaling 
        #               rgba="0 0 0 0.3"
        #               )
        # ET.SubElement(xml_root["worldbody"][0], 
        #             "site", 
        #             name="payload_com", 
        #             pos="0 0 0", 
        #             type="sphere", size="0.06", # size obtained from stl_min_sphere.py + mesh scaling 
        #             rgba="0 0 0 0.2"
        #             )
        return xml_root
    
class DetachCar(Car):
    # Car with trailer and detach platform bubble
    def __init__(self, constraint_params: dict):
        super().__init__(has_trailer=True)
        self.constraint_params = constraint_params
    
    def create_xml_element(self, pos: str, quat: str, color: str) -> dict[str, list[ET.Element]]:
        xml_root = super().create_xml_element(pos, quat, color)
        for body in xml_root["worldbody"][0].findall("body"):
            if body.get("name") == self.name + "_trailer":
                ET.SubElement(body, "site", name="detach_constraint",
                              pos=" ".join(map(str, self.constraint_params["center_point"][0])),
                              type="sphere", size=str(self.constraint_params["radius"][0]), 
                              rgba=light_magenta
                              )
        for body in xml_root["worldbody"][0].findall("body"):
            for inner_body in body.findall("body"):
                for even_inner_body in inner_body.findall("body"):
                    for geom in even_inner_body.findall("geom"):
                        if geom.get("name") == self.name + "_trailer_top_plate":
                            geom.set("rgba", "1 1 1 1")
        # for geom in xml_root["worldbody"][0].findall("geom"):
        #     if geom.get("name") == self.name + "_trailer_top_plate":
        #         geom.set("rgba", light_magenta)
        return xml_root
    

class SimplifiedPayload(TeardropPayload):

    def create_xml_element(self, pos: str, quat: str, color: str) -> dict[str, list[ET.Element]]:
        load_mass = "0.07"  # I'm pretty sure it's something like 70g
        segment_mass = "0.0001"
        black = "0 0 0 1"
        body = ET.Element("body", name=self.name, pos=pos, quat=quat)
        ET.SubElement(body, "joint", name=self.name, type="free")
        # ET.SubElement(body, "geom", name=self.name, type="mesh", mesh="payload_simplified", pos="0 0 0.0405",
        #               rgba="0 0 0 1", euler="1.57 0 0", mass=segment_mass)
        ET.SubElement(body, "geom", name=f"{self.name}_bottom", type="box", size=".016 .016 .02",
                      pos="0 0 0.0175", mass=load_mass, rgba="1.0 1.0 1.0 0.0")
        # ET.SubElement(body, "geom", name="dummy1", type="sphere", size="0.004",
        #               pos="0.02 0 0.001", mass=segment_mass, rgba="1.0 1.0 1.0 0.0")
        # ET.SubElement(body, "geom", name="dummy2", type="sphere", size="0.004",
        #               pos="-0.02 0.02 0.001", mass=segment_mass, rgba="1.0 1.0 1.0 0.0")
        # ET.SubElement(body, "geom", name="dummy3", type="sphere", size="0.004",
        #               pos="0.02 0.02 0.001", mass=segment_mass, rgba="1.0 1.0 1.0 0.0")

        ET.SubElement(body, "site", name=f"{self.name}_contact_point", pos="0 0 0.16", type="sphere", size="0.002", rgba=black)
        ET.SubElement(body, "site", name=f"{self.name}_hook_center_point", pos="0 0 0.1275", type="sphere", size="0.001", rgba=black)
        ET.SubElement(body, "site", name=f"{self.name}_origin", pos="0 0 0", type="sphere", size="0.001", rgba=black)
        return {"worldbody": [body]}

        
class DetachPlatform(SimulatedObject):

    def create_xml_element(self, pos: str, quat: str, color: str) -> dict[str, list[ET.Element]]:
        body = ET.Element("body", name=self.name, pos=pos, quat="1 0 0 0")
        ET.SubElement(body, "geom", name=self.name, type="cylinder", pos="0 0 0", size="0.1 0.001", rgba=color)
        return {"worldbody": [body]}
    
    def bind_to_data(self, data: mujoco.MjData) -> None:
        pass

    def update(self) -> None:
        pass
    

class MyBumblebee(BB):
    """
    This object is a Bumblebee. Differences compared to bumblebee.Bumblebee:
        - control inputs are collective thrust and torques, u = [ F tau ]
        - actuators are attached to the drone COG, not to the propellers
        - qpos, qvel are added to the sensor data
    """
    def __init__(self):
        super().__init__()
        self.actuators = []
    
    def create_xml_element(self, pos: str, quat: str, color: str) -> dict[str, list[ET.Element]]:
        # grab the parent's xml to augment with our own
        bumblebee_xml = self.create_xml_drone(pos, quat, color)
        return bumblebee_xml

    def create_xml_drone(self, pos: str, quat: str, color: str) -> dict[str, list[ET.Element]]:
        name = self.name
        mass = "0.69"
        diaginertia = BB.DIAGINERTIA
        Lx1 = BB.OFFSET_X1
        Lx2 = BB.OFFSET_X2
        Ly = BB.OFFSET_Y
        Lz = BB.OFFSET_Z
        motor_param = BB.MOTOR_PARAM
        max_thrust = BB.MAX_THRUST
        cog = "0.000001 0.0 0.0"
        drone = ET.Element("body", name=name, pos=pos, quat=quat)  # the top level body
        # need to rotate the body mesh to match optitrack orientation
        quat_mesh = utils_general.quaternion_from_euler(0, 0, math.radians(270))
        quat_mesh_str = str(quat_mesh[0]) + " " + str(quat_mesh[1]) + " " + str(quat_mesh[2]) + " " + str(quat_mesh[3])
        # this is the main body of the crazyflie (from mesh):
        ET.SubElement(drone, "geom", name=name + "_body", pos="0.0132 0 0", type="mesh", quat=quat_mesh_str,
                      mesh="bumblebee_body", rgba=color)
        ret = {"worldbody": [drone],
               "actuator": [],
               "sensor": []}
        # we give the inertia by hand instead of it auto-computing based on geoms
        ET.SubElement(drone, "inertial", pos=cog, diaginertia=diaginertia, mass=mass)
        ET.SubElement(drone, "joint", name=name, type="free")  # the free joint that allows this to move freely
        site_name = name + "_cog"
        ET.SubElement(drone, "site", name=site_name, pos="0 0 0", size="0.005")  # center of gravity
        prop_site_size = "0.0001"
        prop_mass = "0.00001"  # mass of the propeller is approximately zero it seems
        prop_pos = [f"{Lx2} -{Ly} {Lz}",
                    f"-{Lx1} -{Ly} {Lz}",
                    f"-{Lx1} {Ly} {Lz}",
                    f"{Lx2} {Ly} {Lz}"]
        for i, propeller in enumerate(self.propellers):
            prop_name = f"{name}_prop{i}"
            prop_body = ET.SubElement(drone, "body", name=prop_name)  # propeller body in the kinematic chain
            mesh = f"bumblebee_{propeller.dir_mesh}_prop"
            ET.SubElement(prop_body, "geom", name=prop_name, type="mesh", mesh=mesh, mass=prop_mass,
                          pos=prop_pos[i], rgba=BB.PROP_COLOR)  # geom initialized from the mesh
            ET.SubElement(drone, "site", name=prop_name, pos=prop_pos[i], size=prop_site_size)

        actuator = ET.Element("general", site=site_name, name=f"{name}_actr{0}", gear="0 0 1 0 0 0", ctrllimited="true", ctrlrange=f"0 {4*float(max_thrust)}")
        ret["actuator"].append(actuator)
        actuator = ET.Element("general", site=site_name, name=f"{name}_actr{1}", gear="0 0 0 1 0 0", ctrllimited="false")
        ret["actuator"].append(actuator)
        actuator = ET.Element("general", site=site_name, name=f"{name}_actr{2}", gear="0 0 0 0 1 0", ctrllimited="false")
        ret["actuator"].append(actuator)
        actuator = ET.Element("general", site=site_name, name=f"{name}_actr{3}", gear="0 0 0 0 0 1", ctrllimited="false")
        ret["actuator"].append(actuator)

        ret["sensor"].append(ET.Element("gyro", site=site_name, name=name + "_gyro"))
        ret["sensor"].append(ET.Element("framelinvel", objtype="site", objname=site_name, name=name + "_velocimeter"))
        ret["sensor"].append(ET.Element("accelerometer", site=site_name, name=name + "_accelerometer"))
        ret["sensor"].append(ET.Element("framepos", objtype="site", objname=site_name, name=name + "_posimeter"))
        ret["sensor"].append(ET.Element("framequat", objtype="site", objname=site_name, name=name + "_orimeter"))
        ret["sensor"].append(
            ET.Element("frameangacc", objtype="site", objname=site_name, name=name + "_ang_accelerometer"))
        return ret

    def bind_to_data(self, data: mujoco.MjData) -> None:
        if self.model is None:
            raise RuntimeError
        if self.controller is None:
            self.set_default_controller()
        self.data = data

        # if self.controller.nq == self.controller.model.nq:  # no payload in control model
        #     jnt_names = [self.name, self.name + '_hook_y', self.name + '_hook_x']
        #     self.sensors["qpos"] = [self.data.joint(name).qpos for name in jnt_names]
        #     self.sensors["qvel"] = [self.data.joint(name).qvel for name in jnt_names]
        # else:
        self.sensors["qpos"] = self.data.qpos
        self.sensors["qvel"] = self.data.qvel
        for i in range(4):
            self.actuators.append(self.data.actuator(f"{self.name}_actr{i}").ctrl)

    def update(self) -> None:
        if self.trajectory is not None and self.controller is not None:
            setpoint = self.trajectory.evaluate()
            self.ctrl_output = self.controller.compute_control(state=self.state, setpoint=setpoint, time=self.data.time)
            for i in range(4):
                self.actuators[i][0] = self.ctrl_output[i]


class MyCrazyflie(CF):
    """
    This object is a Crazyflie. Differences compared to crazyflie.Crazyflie:
        - control inputs are collective thrust and torques, u = [ F tau ]
        - actuators are attached to the drone COG, not to the propellers
        - qpos, qvel are added to the sensor data
    """
    def __init__(self):
        super().__init__()
        self.actuators = []
    
    def create_xml_element(self, pos: str, quat: str, color: str) -> dict[str, list[ET.Element]]:
        # grab the parent's xml to augment with our own
        crazyflie_xml = self.create_xml_drone(pos, quat, color)
        return crazyflie_xml

    def create_xml_drone(self, pos: str, quat: str, color: str) -> dict[str, list[ET.Element]]:
        name = self.name
        mass = "0.04"
        diaginertia = CF.DIAGINERTIA
        Lx1 = CF.OFFSET
        Lx2 = CF.OFFSET
        Ly = CF.OFFSET
        Lz = CF.OFFSET_Z
        motor_param = CF.MOTOR_PARAM
        max_thrust = CF.MAX_THRUST
        cog = "0.000001 0.0 0.0"
        drone = ET.Element("body", name=name, pos=pos, quat=quat)  # the top level body
        # need to rotate the body mesh to match optitrack orientation
        quat_mesh = utils_general.quaternion_from_euler(0, 0, math.radians(270))
        quat_mesh_str = str(quat_mesh[0]) + " " + str(quat_mesh[1]) + " " + str(quat_mesh[2]) + " " + str(quat_mesh[3])
        # this is the main body of the crazyflie (from mesh):
        ET.SubElement(drone, "geom", name=name + "_body", pos="0.0132 0 0", type="mesh", quat=quat_mesh_str,
                      mesh="crazyflie_body", rgba=color)
        ret = {"worldbody": [drone],
               "actuator": [],
               "sensor": []}
        # we give the inertia by hand instead of it auto-computing based on geoms
        ET.SubElement(drone, "inertial", pos=cog, diaginertia=diaginertia, mass=mass)
        ET.SubElement(drone, "joint", name=name, type="free")  # the free joint that allows this to move freely
        site_name = name + "_cog"
        ET.SubElement(drone, "site", name=site_name, pos="0 0 0", size="0.005")  # center of gravity
        prop_site_size = "0.0001"
        prop_mass = "0.00001"  # mass of the propeller is approximately zero it seems
        prop_pos = [f"{Lx2} -{Ly} {Lz}",
                    f"-{Lx1} -{Ly} {Lz}",
                    f"-{Lx1} {Ly} {Lz}",
                    f"{Lx2} {Ly} {Lz}"]
        for i, propeller in enumerate(self.propellers):
            prop_name = f"{name}_prop{i}"
            prop_body = ET.SubElement(drone, "body", name=prop_name)  # propeller body in the kinematic chain
            mesh = f"crazyflie_{propeller.dir_mesh}_prop"
            ET.SubElement(prop_body, "geom", name=prop_name, type="mesh", mesh=mesh, mass=prop_mass,
                          pos=prop_pos[i], rgba=CF.PROP_COLOR)  # geom initialized from the mesh
            ET.SubElement(drone, "site", name=prop_name, pos=prop_pos[i], size=prop_site_size)

        actuator = ET.Element("general", site=site_name, name=f"{name}_actr{0}", gear="0 0 1 0 0 0", ctrllimited="true", ctrlrange=f"0 {4*float(max_thrust)}")
        ret["actuator"].append(actuator)
        actuator = ET.Element("general", site=site_name, name=f"{name}_actr{1}", gear="0 0 0 1 0 0", ctrllimited="false")
        ret["actuator"].append(actuator)
        actuator = ET.Element("general", site=site_name, name=f"{name}_actr{2}", gear="0 0 0 0 1 0", ctrllimited="false")
        ret["actuator"].append(actuator)
        actuator = ET.Element("general", site=site_name, name=f"{name}_actr{3}", gear="0 0 0 0 0 1", ctrllimited="false")
        ret["actuator"].append(actuator)

        ret["sensor"].append(ET.Element("gyro", site=site_name, name=name + "_gyro"))
        ret["sensor"].append(ET.Element("framelinvel", objtype="site", objname=site_name, name=name + "_velocimeter"))
        ret["sensor"].append(ET.Element("accelerometer", site=site_name, name=name + "_accelerometer"))
        ret["sensor"].append(ET.Element("framepos", objtype="site", objname=site_name, name=name + "_posimeter"))
        ret["sensor"].append(ET.Element("framequat", objtype="site", objname=site_name, name=name + "_orimeter"))
        ret["sensor"].append(
            ET.Element("frameangacc", objtype="site", objname=site_name, name=name + "_ang_accelerometer"))
        return ret

    def bind_to_data(self, data: mujoco.MjData) -> None:
        if self.model is None:
            raise RuntimeError
        if self.controller is None:
            self.set_default_controller()
        self.data = data

        # if self.controller.nq == self.controller.model.nq:  # no payload in control model
        #     jnt_names = [self.name, self.name + '_hook_y', self.name + '_hook_x']
        #     self.sensors["qpos"] = [self.data.joint(name).qpos for name in jnt_names]
        #     self.sensors["qvel"] = [self.data.joint(name).qvel for name in jnt_names]
        # else:
        self.sensors["qpos"] = self.data.qpos
        self.sensors["qvel"] = self.data.qvel
        for i in range(4):
            self.actuators.append(self.data.actuator(f"{self.name}_actr{i}").ctrl)

    def update(self) -> None:
        if self.trajectory is not None and self.controller is not None:
            setpoint = self.trajectory.evaluate()
            self.ctrl_output = self.controller.compute_control(state=self.state, setpoint=setpoint, time=self.data.time)
            for i in range(4):
                self.actuators[i][0] = self.ctrl_output[i]

class DronePendulum(MyBumblebee):
    def __init__(self):
        super().__init__()
        
    def create_xml_element(self, pos: str, quat: str, color: str) -> dict[str, list[ET.Element]]:
        L = 0.355
        bumblebee_xml = self.create_xml_drone(pos, quat, color)
        drone_body = bumblebee_xml["worldbody"][0]
        actuators = bumblebee_xml["actuator"]
        sensors = bumblebee_xml["sensor"]
        pend1 = ET.SubElement(drone_body, "body", name="pend1", pos="0 0 0") 
        ET.SubElement(pend1, "joint", name="pend1_y", axis="0 1 0", pos="0 0 -0.06", damping="0.001")
        ET.SubElement(pend1, "joint", name="pend1_x", axis="1 0 0", pos="0 0 -0.083", damping="0.001")
        ET.SubElement(pend1, "geom", name=f"{self.name}_pend1", type="capsule", fromto=f"0 0 -0.083  0 0 -{L+0.083}",
                      size="0.005", mass="0.01")
        ET.SubElement(pend1, "geom", name=f"{self.name}_pend1_end", type="box", pos=f"0 0 -{L+0.083}", size="0.02 0.02 0.02", mass="0.02")

        pend2 = ET.SubElement(pend1, "body", name="pend2", pos=f"0 0 -{L+0.083}") 
        ET.SubElement(pend2, "joint", name="pend2_y", axis="0 1 0", pos="0 0 0", damping="0.001")
        ET.SubElement(pend2, "joint", name="pend2_x", axis="1 0 0", pos="0 0 0", damping="0.001")
        ET.SubElement(pend2, "geom", name=f"{self.name}_pend2", type="capsule", fromto=f"0 0 0  0 0 -0.1",
                      size="0.005", mass="0.01")
        ET.SubElement(pend2, "geom", name=f"{self.name}_pend2_end", type="box", pos=f"0 0 -0.1", size="0.02 0.02 0.02", mass="0.1")
        return bumblebee_xml


class StaticSphereObstacle(SimulatedObject):
    def __init__(self, radius):
        super().__init__()
        self.radius = radius
            
    def create_xml_element(self, pos: str, quat: str, color: str) -> dict[str, list[ET.Element]]:
        body = ET.Element("body", name=self.name, pos=pos, quat="1 0 0 0")
        ET.SubElement(body, "geom", name=self.name, type="sphere", pos="0 0 0", size=str(self.radius), rgba=color)
        return {"worldbody": [body]}
    
    def bind_to_data(self, data: mujoco.MjData) -> None:
        pass

    def update(self) -> None:
        pass


class StaticBoxObstacle(SimulatedObject):
            
    def create_xml_element(self, pos: str, quat: str, color: str) -> dict[str, list[ET.Element]]:
        body = ET.Element("body", name=self.name, pos=pos, quat="1 0 0 0")
        ET.SubElement(body, "geom", name=self.name, type="box", pos="0 0 0", size="0.5 0.5 0.5", rgba=color)
        return {"worldbody": [body]}
    
    def bind_to_data(self, data: mujoco.MjData) -> None:
        pass

    def update(self) -> None:
        pass


class ControlledSlider(ControlledObject):

    def __init__(self):
        super().__init__()
        self.sensors = {}  #: Dictionary of sensor data.
        self.state = self.sensors  #: Convenience alias for sensors.
        self.actuators = []
        self.ctrl = 0
        self.update_frequency = 10

    def create_xml_element(self, pos: str, quat: str, color: str):
        name = self.name
        mass = "0.1"
        body = ET.Element("body", name=name, pos=pos, quat=quat)  # the top level body
        # ET.SubElement(body, "inertial", pos="0 0 0", mass=mass)
        # simple cube geom:
        ET.SubElement(body, "geom", name=name + "_body", type="box", size="0.05 0.05 0.05", rgba=color)

        ret = {"worldbody": [body],
               "actuator": [],
               "sensor": []}

        ET.SubElement(body, "joint", name=name+"_y", type="slide", axis="0 1 0")
        ET.SubElement(body, "joint", name=name+"_z", type="slide", axis="0 0 1")
        site_name = name + "_cog"
        ET.SubElement(body, "site", name=site_name, pos="0 0 0", size="0.01")
        actuator = ET.Element("general", site=site_name, name="actuator_y", gear="0 1 0 0 0 0")
        ret["actuator"].append(actuator)
        actuator = ET.Element("general", site=site_name, name="actuator_z", gear="0 0 1 0 0 0")
        ret["actuator"].append(actuator)
        return ret

    def update(self):
        setpoint = self.trajectory.evaluate()
        self.ctrl = self.controller.compute_control(state=self.state, setpoint=setpoint, time=self.data.time)
        for i in range(len(self.actuators)):
            self.actuators[i][0] = self.ctrl[i]


    def bind_to_data(self, data: mujoco.MjData):
        if self.model is None:
            raise RuntimeError
        if self.controller is None:
            self.set_default_controller()
        self.data = data
        self.sensors["qpos"] = self.data.qpos
        self.sensors["qvel"] = self.data.qvel
        self.actuators.append(self.data.actuator("actuator_y").ctrl)
        self.actuators.append(self.data.actuator("actuator_z").ctrl)

    def set_default_controller(self):
        self.controller = DummyController()


class GenericRobot(ControlledObject):
    def __init__(self):
        super().__init__()
        self.sensors = {}  #: Dictionary of sensor data.
        self.state = self.sensors  #: Convenience alias for sensors.
        self.actuators = []
        self.ctrl = 0
        self.update_frequency = 50

    def update(self):
        setpoint = self.trajectory.evaluate()
        self.ctrl = self.controller.compute_control(state=self.state, setpoint=setpoint, time=self.data.time)
        for i in range(len(self.actuators)):
            self.actuators[i][0] = self.ctrl[i]


    def bind_to_data(self, data: mujoco.MjData):
        if self.model is None:
            raise RuntimeError
        if self.controller is None:
            self.set_default_controller()
        self.data = data
        self.sensors["qpos"] = self.data.qpos
        self.sensors["qvel"] = self.data.qvel
        # Extract the full null-separated names string
        names_str = self.model.names.decode("utf-8")

        # Extract actuator names using name_actuatoradr indices
        actuator_names = []
        for adr in self.model.name_actuatoradr:
            name = names_str[adr:].split("\0", 1)[0]  # Extract the name up to the next null character
            actuator_names.append(name)

        for name in actuator_names:
            self.actuators.append(self.data.actuator(name).ctrl)

    def set_default_controller(self):
        self.controller = DummyController()



class Cheetah(GenericRobot):

    def create_xml_element(self, pos: str, quat: str, color: str):
        ret = parse_mujoco_xml(os.path.join(xml_directory, "cheetah_processed.xml"))
        return ret
    
    def bind_to_data(self, data: mujoco.MjData):
        super().bind_to_data(data)
        self.sensors["torso_subtreelinvel"] = self.data.sensor("torso_subtreelinvel").data


class Hopper(GenericRobot):

    def create_xml_element(self, pos: str, quat: str, color: str):
        ret = parse_mujoco_xml(os.path.join(xml_directory, "hopper_processed.xml"))
        return ret
   

class Walker(GenericRobot):

    def create_xml_element(self, pos: str, quat: str, color: str):
        ret = parse_mujoco_xml(os.path.join(xml_directory, "walker_processed.xml"))
        return ret

class CartPole(GenericRobot):

    def create_xml_element(self, pos: str, quat: str, color: str):
        ret = parse_mujoco_xml(os.path.join(xml_directory, "cartpole.xml"))
        return ret


class Hook(GenericRobot):

    def create_xml_element(self, pos: str, quat: str, color: str):
        hook_head = ET.Element("body", name=self.name, pos=pos, quat=quat)
        ET.SubElement(hook_head, "joint", name=self.name + "joint", type="free")
        # ET.SubElement(hook_head, "joint", name=self.name + "joint_x", type="slide", axis="1 0 0", limited="false")
        # ET.SubElement(hook_head, "joint", name=self.name + "joint_y", type="slide", axis="0 1 0", limited="false")
        # ET.SubElement(hook_head, "joint", name=self.name + "joint_z", type="slide", axis="0 0 1", limited="false")
        # hook_head = ET.SubElement(hook_body, "body", name=self.name+"_body", pos="0 0 0", euler="0 3.141592 0")
        ET.SubElement(hook_head, "geom", type="capsule", pos="0 0 -0.002", size="0.006 0.002", mass="0.02", condim="1") # marker deck weight
        ET.SubElement(hook_head, "geom", type="capsule", pos="0 0 -0.02", size="0.006 0.02", mass="0.0001", condim="1")
        ET.SubElement(hook_head, "geom", type="capsule", pos="0 0.019 -0.054", euler="0.92 0 0", size="0.006 0.026",
                      mass="0.0001", condim="1")
        ET.SubElement(hook_head, "geom", type="capsule", pos="0 0.02 -0.0825", euler="-0.92 0 0", size="0.006 0.026",
                      mass="0.0001", condim="1")
        ET.SubElement(hook_head, "geom", type="capsule", pos="0 -0.018 -0.085", euler="1.0472 0 0", size="0.006 0.026",
                      mass="0.0001", condim="1")
        # ET.SubElement(hook_head, "site", name="drone_contact_point", pos="0 0 0.085", type="sphere", size="0.001")
        ET.SubElement(hook_head, "site", name=self.name + "top", pos="0 0 0", type="sphere", size="0.001")
    
        ret = {"worldbody": [hook_head],
               "actuator": [],
               "sensor": []}
        
        actuator = ET.Element("general", site=self.name + "top", name="act_x", gear="1 0 0 0 0 0", ctrllimited="false")
        ret["actuator"].append(actuator)        
        actuator = ET.Element("general", site=self.name + "top", name="act_y", gear="0 1 0 0 0 0", ctrllimited="false")
        ret["actuator"].append(actuator)
        actuator = ET.Element("general", site=self.name + "top", name="act_z", gear="0 0 1 0 0 0", ctrllimited="false")
        ret["actuator"].append(actuator)
        return ret
    
class ActuatedSphere(GenericRobot):

    def create_xml_element(self, pos: str, quat: str, color: str):
        body = ET.Element("body", name=self.name, pos=pos, quat=quat)
        # ET.SubElement(hook_head, "joint", name=self.name + "joint", type="free")
        # ET.SubElement(hook_head, "joint", name=self.name + "joint_x", type="slide", axis="1 0 0", limited="false")
        # ET.SubElement(hook_head, "joint", name=self.name + "joint_y", type="slide", axis="0 1 0", limited="false")
        ET.SubElement(body, "joint", name=self.name + "joint_z", type="slide", axis="0 0 1", limited="false")
        ET.SubElement(body, "geom", type="sphere", pos="0 0 0", size="0.1", mass="0.5", condim="1")
        ET.SubElement(body, "site", name=self.name + "cog", pos="0 0 0", type="sphere", size="0.001")
    
        ret = {"worldbody": [body],
               "actuator": [],
               "sensor": []}
        
        # actuator = ET.Element("general", site=self.name + "cog", name="act_x", gear="1 0 0 0 0 0", ctrllimited="false")
        # ret["actuator"].append(actuator)        
        # actuator = ET.Element("general", site=self.name + "cog", name="act_y", gear="0 1 0 0 0 0", ctrllimited="false")
        # ret["actuator"].append(actuator)
        actuator = ET.Element("general", site=self.name + "cog", name="act_z", gear="0 0 1 0 0 0", ctrllimited="false")
        ret["actuator"].append(actuator)
        return ret
    
class PassiveSphere(SimulatedObject):

    def create_xml_element(self, pos: str, quat: str, color: str):
        body = ET.Element("body", name=self.name, pos=pos, quat=quat)
        # ET.SubElement(hook_head, "joint", name=self.name + "joint", type="free")
        # ET.SubElement(hook_head, "joint", name=self.name + "joint_x", type="slide", axis="1 0 0", limited="false")
        # ET.SubElement(hook_head, "joint", name=self.name + "joint_y", type="slide", axis="0 1 0", limited="false")
        ET.SubElement(body, "joint", name=self.name + "joint_z", type="slide", axis="0 0 1", limited="false")
        ET.SubElement(body, "geom", type="sphere", pos="0 0 0", size="0.1", mass="0.5", condim="1")
        ET.SubElement(body, "site", name=self.name + "cog", pos="0 0 0", type="sphere", size="0.001")
    
        ret = {"worldbody": [body],
               "actuator": [],
               "sensor": []}
        
        # actuator = ET.Element("general", site=self.name + "cog", name="act_x", gear="1 0 0 0 0 0", ctrllimited="false")
        # ret["actuator"].append(actuator)        
        # actuator = ET.Element("general", site=self.name + "cog", name="act_y", gear="0 1 0 0 0 0", ctrllimited="false")
        # ret["actuator"].append(actuator)
        # actuator = ET.Element("general", site=self.name + "cog", name="act_z", gear="0 0 1 0 0 0", ctrllimited="false")
        # ret["actuator"].append(actuator)
        return ret
    
    def bind_to_data(self, data: mujoco.MjData) -> None:
        pass

    def update(self) -> None:
        pass

class FloatingPlatform(SimulatedObject):

    def create_xml_element(self, pos: str, quat: str, color: str):
        body = ET.Element("body", name=self.name, pos=pos, quat=quat)
        ET.SubElement(body, "joint", name=self.name + "joint_x", type="slide", axis="1 0 0", limited="false", damping="1.0")
        ET.SubElement(body, "joint", name=self.name + "joint_y", type="slide", axis="0 1 0", limited="false", damping="1.0")
        ET.SubElement(body, "geom", type="cylinder", pos="0 0 -0.02", size="0.25 0.02", mass="5", solref="0.002 2.0", solimp="0 0.95 0.005 0.5 2")
        ET.SubElement(body, "site", name=self.name + "top", pos="0 0 0", type="sphere", size="0.001")
    
        ret = {"worldbody": [body],
               "actuator": [],
               "sensor": []}
        return ret
    
    def bind_to_data(self, data: mujoco.MjData) -> None:
        # self.data = data
        # self.sensors["qpos"] = self.data.qpos
        # self.sensors["qvel"] = self.data.qvel
        pass

    def update(self) -> None:
        pass

class FloatingPlatformMocap(MocapObject):

    def create_xml_element(self, pos: str, quat: str, color: str):
        body = ET.Element("body", name=self.name, pos=pos, quat=quat)
        # ET.SubElement(body, "joint", name=self.name + "joint_x", type="slide", axis="1 0 0", limited="false")
        # ET.SubElement(body, "joint", name=self.name + "joint_y", type="slide", axis="0 1 0", limited="false")
        ET.SubElement(body, "geom", type="cylinder", pos="0 0 -0.02", size="0.25 0.02", mass="5", solref="0.02 1.0", solimp="0 0.95 0.005 0.5 2")
        # ET.SubElement(body, "site", name=self.name + "top", pos="0 0 0", type="sphere", size="0.001")
    
        ret = {"worldbody": [body],}
        return ret

class TargetPos(MocapObject):
    """
    Mocap object to display a sphere that represents some fixed location in space.
    """
    def __init__(self, radius, source=None, mocap_name=None):
        super().__init__(source, mocap_name)
        self.radius = radius

    def create_xml_element(self, pos: str, quat: str, color: str):
        body = ET.Element("body", name=self.name, pos=pos, quat=quat, mocap="true")
        ET.SubElement(body, "geom", name=self.name, type="sphere", pos="0 0 0",
                      size=str(self.radius), rgba="0 0.7 0 0.1", contype="0", conaffinity="0")
        return {"worldbody": [body],}

class DummyController:
    def compute_control(self, state, setpoint, time):
        return None

from collections import defaultdict

def parse_mujoco_xml(xml_path: str):
    tree = ET.parse(xml_path)
    root = tree.getroot()
    
    defaults = {}  # Store default attributes by class
    
    # Extract default properties
    for default in root.findall("default/default"):
        class_name = default.get("class")
        if class_name:
            defaults[class_name] = {child.tag: child.attrib.copy() for child in default}
    
    # Function to apply default properties to a given element
    def apply_defaults(element: ET.Element, class_attr: str = None):
        if class_attr is None:
            class_attr = element.get("childclass")
        
        if class_attr and class_attr in defaults:
            class_defaults = defaults[class_attr]
            
            # Apply defaults to child joints and geoms
            for child in element:
                if child.tag in ["joint", "geom"]:
                    joint_class = child.get("class")
                    if joint_class and joint_class in defaults:
                        for attr, value in defaults[joint_class].get(child.tag, {}).items():
                            if attr not in child.attrib:  # Only set if not already present
                                child.set(attr, value)
                        del child.attrib["class"]  # Remove class attribute after applying defaults
                
            # Apply defaults to the element itself
            if "body" in class_defaults:
                for attr, value in class_defaults["body"].items():
                    if attr not in element.attrib:  # Only set if not already present
                        element.set(attr, value)
            
            for tag, attrs in class_defaults.items():
                if tag != "body":
                    existing_tag = element.find(tag)
                    if existing_tag is not None:
                        for attr, value in attrs.items():
                            if attr not in existing_tag.attrib:  # Only set if not already present
                                existing_tag.set(attr, value)
                    else:
                        ET.SubElement(element, tag, attrs)  # Create new tag if it doesn't exist
        
        # Remove 'childclass' attribute since MuJoCo cannot resolve it
        if "childclass" in element.attrib:
            del element.attrib["childclass"]
        
        for child in element.findall("body"):
            apply_defaults(child, class_attr=child.get("childclass"))
    
    result = defaultdict(list)
    
    # Extract relevant elements
    worldbody = root.find("worldbody")
    if worldbody is not None:
        for body in worldbody.findall("body"):
            apply_defaults(body, class_attr=body.get("childclass"))
            result["worldbody"].append(body)
    
    for section in ["actuator", "sensor"]:
        sec = root.find(section)
        if sec is not None:
            result[section].extend(sec.findall("*"))
    
    return result
