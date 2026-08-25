import numpy as np
import mujoco as mj
import casadi as ca
from acados_template import AcadosOcp, AcadosOcpSolver, ZoroDescription
import scipy.linalg
from scipy.spatial.transform import Rotation
from scipy.stats import chi2
from spatial_casadi.spatial import Rotation as sca
import os
from aiml_virtual.controller.controller import Controller
import time as time_ext
from mujoco_mpc import pkg_dir
import shutil
from enum import Enum, auto
import copy
from multiprocessing import shared_memory
import pickle
import matplotlib.pyplot as plt
from typing import Union
from mujoco_mpc.mpc.mpc_config import RobustDroneMpcConfig
from mujoco_mpc.parameter_estimation import ExtendedKalmanFilterMujoco as ParamEKF
from mujoco_mpc.simulated_objects import FixedPropBumblebee
import gc
gc.disable()  # needed to avoid random spikes in ocp parameter setting
np.set_printoptions(precision=3)

class Phases(Enum):
    takeoff = auto()
    approach = auto()
    grasp = auto()
    transport = auto()
    detach = auto()
    unhook = auto()
    land = auto()

class MujocoAcadosMPC(Controller):
    """
    MPC for payload stabilization with acados solver
    """

    ################################################################################

    def __init__(
        self,
        model,
        data,
        xml_path,
        sphere_constraint_params,
        mpc_config: RobustDroneMpcConfig,
        use_zoro_update: bool = False,
        code_export_dir = None
    ):
        self.model: mj.MjModel = model
        self.data: mj.MjData = data
        self.nx = 2 * self.model.nv
        self.nu = self.model.nu
        self.nq = 11
        self.nv = 10
        self.sphere_constraint_params = sphere_constraint_params
        self.mpc_config: RobustDroneMpcConfig = mpc_config
        self.num_spheres = len(self.sphere_constraint_params["center_point"]) # number of sphere constraints
        self.use_zoro_update = use_zoro_update

        # Estimator for payload mass
        self.estimator: ParamEKF = self.mpc_config.payload_estimator
        self.com_shift = self.mpc_config.com_shift_init
        self.payload_mass = self.mpc_config.payload_mass


        # Time step for simulation and prediction
        self.model.opt.timestep = self.mpc_config.timestep
        self.dt = self.mpc_config.timestep
        
        # Hovering input
        self.u_ref = self.mpc_config.u_ref
        
        # Quaternion states in the model are relative, this is the setpoint
        self.qpos0 = np.zeros(self.model.nq)
        self.qpos0[3] = 1  # quaternion real part
        
        # Prediction horizon
        self.N = self.mpc_config.N
        
        # Last MPC solution
        self.x_n = None
        self.u_n = None
        
        # Cost function weights
        self.Q_x = self.mpc_config.Q_x
        self.Q_u = self.mpc_config.Q_u

        # State and input lower and upper bounds
        x_lb = self.mpc_config.x_lb
        x_ub = self.mpc_config.x_ub

        u_lb = self.mpc_config.u_lb
        u_ub = self.mpc_config.u_ub
        
        # Write xml path, time step, and reference parameters to the c source code
        self.xml_path = xml_path
        self.model_c_file = os.path.join(pkg_dir, "dynamics_c_source", "mujoco_acados_dyn.c")
        shutil.copyfile(self.model_c_file, 'disc_dyn_mujoco.c')
        self.write_parameters_to_c_source()

        # symbolic variables
        x = ca.SX.sym('x', self.nx, 1) # states
        u = ca.SX.sym('u', self.nu, 1) # controls
        # parameters: payload mass, hook attached, sphere constraint centerpoint, radius
        p = ca.SX.sym('p', 2 + self.num_spheres * 4) 

        # acados ocp model
        ocp = AcadosOcp()
        ocp.model.name = 'drone_payload'

        # symbolics
        ocp.model.x = x
        ocp.model.u = u
        ocp.model.p = p

        ocp.parameter_values = np.array([self.payload_mass, 0] + self.num_spheres * 4 * [0])

        # cost
        ocp.cost.cost_type = 'CONVEX_OVER_NONLINEAR'

        r_hook = (x[:3] + sca.from_rotvec(ca.vertcat(x[3:6])).as_matrix() @ ca.vertcat(0, 0, -FixedPropBumblebee.COG_TO_HINGE_Y) +
                  (sca.from_rotvec(ca.vertcat(x[3:6])) * sca.from_euler("YXZ", ca.vertcat(x[6], 0, 0))).as_matrix() @ ca.vertcat(0, 0, -FixedPropBumblebee.HINGE_Y_TO_HINGE_X) +
                  (sca.from_rotvec(ca.vertcat(x[3:6])) * sca.from_euler("YXZ", ca.vertcat(x[6], x[7], 0))).as_matrix() @ 
                  ca.vertcat(0, 0, -(FixedPropBumblebee.ROD_LENGTH + FixedPropBumblebee.ROD_TO_HOOK_TIP))
                  )
        psi = sca.from_rotvec(x[3:6]).as_euler("xyz")[2]

        r_load = r_hook + sca.from_euler("YXZ", ca.vertcat(x[8], x[9], 0)).as_matrix() @ ca.vertcat(0, 0, -(0.16-0.0175))
        r_load_con = r_hook + sca.from_euler("YXZ", ca.vertcat(x[8], x[9], 0)).as_matrix() @ ca.vertcat(0, 0, -0.12)
        
        cost_y = ca.vertcat(r_hook, psi, r_load, x[self.nv:], u)
        ocp.model.cost_y_expr = cost_y
        r = ca.SX.sym('r', cost_y.shape[0], 1)
        ocp.model.cost_r_in_psi_expr = r
        ocp.cost.yref = np.zeros(cost_y.shape[0])

        epsilon = self.mpc_config.epsilon
        gamma = self.mpc_config.gamma
        alpha = self.mpc_config.alpha
        cost_terms_grasp = [alpha * (ca.sqrt(r[i]**2 + gamma**2) - gamma) for i in range(2)]
        alpha_z = self.mpc_config.alpha_z
        cost_terms_grasp.append(alpha_z * (ca.sqrt(r[2]**2 + gamma**2) - gamma))

        yaw_error = ca.if_else(r[3] > np.pi, r[3] - 2*np.pi, ca.if_else(r[3] < -np.pi, r[3] + 2*np.pi, r[3])) # TODO: not sure this helps
        cost_terms_grasp.append(alpha * (ca.sqrt(yaw_error**2 + gamma**2) - gamma))
        
        W_damp = scipy.linalg.block_diag(0.05*self.Q_x[self.nv:, self.nv:], 0.05*self.Q_u)
        cost_terms_damp = r[-self.nv-self.nu:].T @ W_damp @ r[-self.nv-self.nu:]
        
        r_transport = ca.vertcat(r[4:7], r[3])  # payload position + yaw angle
        W_transport = np.hstack((np.diag(self.Q_x[:3, :3]), self.Q_x[5, 5]))
        
        cost_terms_transport = [W_transport[i] * (ca.sqrt(r_transport[i]**2 + epsilon**2) - epsilon) for i in range(r_transport.shape[0])]
        
        ocp.model.cost_psi_expr = (
            (1 - p[1]) * ca.sum1(ca.vertcat(*cost_terms_grasp)) + 
            p[1] * ca.sum1(ca.vertcat(*cost_terms_transport)) + 
            (1 + p[1]*self.mpc_config.transport_vel_weight) * cost_terms_damp - 
            p[1] * (self.mpc_config.transport_vel_weight - self.mpc_config.transport_yaw_weight) * W_damp[5, 5] * r[-self.nv-self.nu+5]**2 +  # shitty solution to avoid too slow yaw motion
            p[1] * self.mpc_config.transport_vel_weight_z * W_damp[2, 2] @ r[-self.nv-self.nu+2]**2  # z velocity penalty during transportation
        )

        # External dynamics
        ocp.model.dyn_ext_fun_type = 'generic'
        ocp.model.dyn_generic_source = 'disc_dyn_mujoco.c'
        ocp.model.dyn_disc_fun = 'disc_dyn_fun'
        ocp.model.dyn_disc_fun_jac = 'disc_dyn_fun_jac'
        
        # State and input lower and upper bounds

        ocp.constraints.lbu = u_lb
        ocp.constraints.ubu = u_ub
        ocp.constraints.idxbu = np.arange(self.nu)

        ocp.constraints.lbx = x_lb
        ocp.constraints.ubx = x_ub
        ocp.constraints.idxbx = np.hstack((np.arange(self.nv), np.arange(self.model.nv, self.model.nv+self.nv)))

        ocp.constraints.lbx_0 = np.zeros(self.nx)
        ocp.constraints.ubx_0 = np.zeros(self.nx)
        ocp.constraints.idxbx_0 = np.arange(self.nx)

        # Minimum distance from payload before T_g
        load_radius = 0.055
        ocp.model.con_h_expr = ca.vertcat(ca.norm_2(r_hook - p[2 : 5]) - p[5],
                                          ca.norm_2(r_load_con - p[6 : 9]) - p[9] - load_radius,
                                          r_load[2])

        self.obstacle_avoidance_con = ocp.model.con_h_expr
        self.r_hook = r_hook

        # Set nonlinear constraint sizes and bounds
        ocp.dims.nh = self.num_spheres + 1
        ocp.constraints.lh = np.zeros(self.num_spheres + 1)
        ocp.constraints.uh = 100*np.ones(self.num_spheres + 1)

        if self.use_zoro_update:
            # custom update: disturbance propagation
            ocp.solver_options.custom_update_filename = 'custom_update_function.c'
            ocp.solver_options.custom_update_header_filename = 'custom_update_function.h'

            ocp.solver_options.custom_update_copy = False
            ocp.solver_options.custom_templates = [
                ('custom_update_function_zoro_template.in.c', 'custom_update_function.c'),
                ('custom_update_function_zoro_template.in.h', 'custom_update_function.h'),
            ]
        
        # acados ocp opts
        ocp.solver_options.tf = self.N * self.dt
        ocp.solver_options.N_horizon = self.N
        ocp.solver_options.hessian_approx = 'GAUSS_NEWTON'
        ocp.solver_options.nlp_solver_max_iter = 100
        ocp.solver_options.tol = 1e-5
        ocp.solver_options.qp_solver = 'PARTIAL_CONDENSING_HPIPM' # 'FULL_CONDENSING_DAQP'
        ocp.solver_options.integrator_type = 'DISCRETE'
        ocp.solver_options.nlp_solver_type = 'SQP_RTI'
        ocp.solver_options.print_level = 0

        if self.use_zoro_update:
            # zoro stuff
            zoro_description = ZoroDescription()
            zoro_description.verbose = False
            zoro_description.backoff_scaling_gamma = 1
            # uncertainty propagation: P_{k+1} = (A_k+B_kK) @ P_k @ (A_k+B_kK)^T + G @ W @ G^T
            # G.shape = (nx, nw), W.shape = (nw, nw)
            zoro_description.fdbk_K_mat = np.zeros((self.nu, self.nx))
            self.nw = self.mpc_config.W_mat.shape[0]
            zoro_description.unc_jac_G_mat = np.zeros((self.nx, self.nw))
            if self.nw > self.nx:
                zoro_description.unc_jac_G_mat[-self.nx:, -self.nx:] = np.eye(self.nx)
            self.P0_mat = self.mpc_config.P0_mat
            zoro_description.P0_mat = self.P0_mat
            zoro_description.W_mat = self.mpc_config.W_mat
            self.W_inv_param_est = np.linalg.inv(self.mpc_config.W_mat[-self.nx:, -self.nx:])
            zoro_description.idx_lbx_t = []
            zoro_description.idx_ubx_t = []
            zoro_description.idx_lh_t = [0, 1]
            zoro_description.idx_uh_t = []
            zoro_description.input_G = self.mpc_config.input_G
            zoro_description.output_P_matrices = self.mpc_config.output_P_matrices
            self.zoro_iter = 1

            ocp.zoro_description = zoro_description

            # Initialize P matrix
            self.P_mats = np.zeros((self.N+1, self.nx, self.nx))
            self.P_mats[0,:,:] = self.P0_mat.copy()
            for i in range(1, self.N+1):
                self.P_mats[i,:,:] = zoro_description.P0_mat.copy()

            # Initialize G matrix
            self.G_mats = np.zeros((self.N+1, self.nx, self.nw))
            for i in range(self.N+1):
                self.G_mats[i,:,:] = zoro_description.unc_jac_G_mat.copy()

        acados_dir = os.environ.get('ACADOS_SOURCE_DIR')
        ocp.solver_options.model_external_shared_lib_dir = os.path.join(acados_dir, "include", "mujoco-3.2.4", "lib")
        ocp.solver_options.model_external_shared_lib_name = 'mujoco'

        if isinstance(code_export_dir, str):
            ocp.code_export_directory = code_export_dir
            ocp.json_file = os.path.join(code_export_dir, "acados_ocp.json")
        else:
            ocp.code_export_directory = os.path.join(pkg_dir, "acados_generated")
            ocp.json_file = os.path.join(pkg_dir, "acados_generated", "acados_ocp.json")

        self.ocp_solver = AcadosOcpSolver(ocp, verbose=False)
        self.ocp = ocp

        self.log = {
            "solve_time": [],
            "time_lin": [],
            "time_reg": [],
            "time_qp": [],
            "iteration_count": [],
            "full_time": [],
            "t": [],
            "setpoints": [],
            "states": [],
            "inputs": [],
            "body_rates": [],
            "drone_contact_pos": [],
            "load_hook_center_point": [],
            "load_pos": [],
            "load_eul": [],
            "process_noise": [],
            "phase": [],
            "sphere_distance": [],
            "param_estimate": [],
            "param_covariance": [],
            "cost": [],
            "detach_error": [],
            "control_loop_time": [],
        }

        self.first_call = True
        if isinstance(self.mpc_config.contact_treshold, float):
            self.contact_treshold = self.mpc_config.contact_treshold * np.ones(3)
        elif isinstance(self.mpc_config.contact_treshold, np.ndarray):
            if self.mpc_config.contact_treshold.shape[0] == 3:
                self.contact_treshold = self.mpc_config.contact_treshold
            else:
                raise ValueError("Shape of contact treshold is wrong")
        self.in_contact = False
        self.grasp_time_passed = False
        self.detach_time_passed = False
        self.payload_detached = False
        self.phase = Phases.takeoff
        self.virtual_rot = Rotation.identity()
        self.virtual_rot_prev_inv = Rotation.identity()
        self.shm = None
        self.status = 0
        # Obstacle for constraint tightening during transportation
        self.grasp_time = 0
        self.const_offset_z = False  # used for demo with only one trailer
        self.enable_estimation = False
        self.first_ekf_call = True

    def init_shm(self, shm_name, lock, pred_N):
        self.shm = shared_memory.SharedMemory(name=shm_name)
        self.lock = lock
        self.pred_N = pred_N

    ################################################################################

    def compute_control(self, state, setpoint, time) -> np.array:
        start_time = time_ext.time()
        ctrl_acados = self.compute_acados_mpc(state, setpoint, time)
        self.log["full_time"].append((time_ext.time() - start_time)*1000)
        return ctrl_acados

    ################################################################################

    def compute_acados_mpc(self, state, setpoint, time):
        # extract current state
        drone_qpos = state["qpos"][:9].copy() + np.array([0, 0, 1, 0, 0, 0, 0, 0, 0])
        drone_qvel = state["qvel"][:8].copy()
        load_qpos = state["qpos"][9:16].copy()
        load_qvel = state["qvel"][8:14].copy()
        # Practical consideration: if the hook touches the ground, we don't take into account the corresponding error term
        if drone_qpos[2] < 1.6:
            v_b = Rotation.from_quat(np.roll(drone_qpos[3:7], -1)).inv().apply(np.array([0, 0, 1.0]))
            vx, vy, vz = v_b
            drone_qpos[7] = np.arcsin(vy)
            drone_qpos[8] = np.arctan2(vx, vz)
            drone_qvel[6:8] = 0

        # We introduce a virtual rotation that rotates the whole simulation with the negative yaw angle of the drone.
        # This way, we improve the convergence of the MPC.
        drone_yaw = Rotation.from_quat(np.roll(drone_qpos[3:7], -1)).as_euler("xyz")[2]
        self.virtual_rot = Rotation.from_euler("xyz", (0, 0, -drone_yaw))

        cur_qpos, cur_qvel = self.get_joint_states(drone_qpos, drone_qvel, load_qpos, load_qvel)

        if isinstance(self.estimator, ParamEKF) and self.enable_estimation:
            if not self.first_ekf_call:
                if self.estimator.R.shape[0] == 2*self.estimator.model.nv:  # measurement contains full state info
                    z = np.hstack((cur_qpos, cur_qvel))
                elif self.estimator.R.shape[0] == self.estimator.model.nv:  # measurement contains pose info
                    z = cur_qpos
                else:
                    raise ValueError("Check shape of R matrix")
                ekf_input = self.ocp_solver.get(0, 'u')
                self.estimator.update(z, ekf_input, 0.02)

            # update EKF inner state, which is the next prior
            self.estimator.data.qpos = cur_qpos.copy()
            self.estimator.data.qvel = cur_qvel.copy()

            # set control model parameters
            self.estimator.p = np.clip(self.estimator.p, np.array([0.001]), np.array([0.5]))
            self.payload_mass = self.estimator.p.copy()[0]
            self.model.body_mass[8] = self.payload_mass

            mj.mj_forward(self.model, self.data)
            self.first_ekf_call = False

        self.log["t"].append(time)
        qpos_log = cur_qpos.copy()
        qpos_log[2] -= 1
        self.log["states"].append(np.hstack((qpos_log, cur_qvel)))
        self.log["drone_contact_pos"].append(state["drone_contact_pos"].copy())
        self.log["load_hook_center_point"].append(state["load_hook_center_point"].copy())
        self.log["load_pos"].append(load_qpos[:3].copy())
        self.log["load_eul"].append(Rotation.from_quat(np.roll(load_qpos[3:7].copy(), -1)).as_euler("xyz"))

        load_hook_offset = self.mpc_config.load_hook_offset

        setpoint_load_pos = setpoint.get("load_pos")
        if setpoint_load_pos is not None:
            if setpoint_load_pos.ndim == 1:
                self.log["setpoints"].append(setpoint_load_pos + load_hook_offset - np.array([0, 0, 1]))
            else:
                self.log["setpoints"].append(setpoint_load_pos[:, 0] + load_hook_offset - np.array([0, 0, 1]))

        cur_qpos[0:3] = self.virtual_rot.apply(cur_qpos[0:3])
        cur_qpos[3:7] = np.roll((self.virtual_rot * Rotation.from_quat(np.roll(cur_qpos[3:7], -1))).as_quat(), 1)
        cur_qvel[0:3] = self.virtual_rot.apply(cur_qvel[0:3])

        qpos_rel = np.zeros(self.model.nv)
        mj.mj_differentiatePos(self.model, qpos_rel, 1, self.qpos0, cur_qpos)

        # check if phase transition is required
        if self.phase == Phases.approach and self.grasp_time_passed:
            self.phase = Phases.grasp
        elif self.phase == Phases.grasp:
            grasp_diff_global = state["drone_contact_pos"] - state["load_hook_center_point"]
            grasp_diff_local = self.virtual_rot.apply(grasp_diff_global)
            if np.all(np.abs(grasp_diff_local) < self.contact_treshold):
                # successful grasping
                self.phase = Phases.transport
                self.grasp_time = time
                #print("Switching from grasp to transport phase")
        elif self.phase == Phases.transport and self.detach_time_passed:
            self.phase = Phases.detach
            # print("Switching from transport to detach phase")
        elif (self.phase == Phases.detach 
              and np.linalg.norm(setpoint["load_pos"][0:2, 0] - load_qpos[0:2]) < 0.15 
              and load_qpos[2] < setpoint["load_pos"][2, 0] + 0.05 
              and load_qpos[2] < 0.2
              and not self.payload_detached):
            self.payload_detached = True
            self.phase = Phases.unhook
            # print("Switching from detach to unhook phase")

        constraint_center_points = [self.virtual_rot.apply(state["load_hook_center_point"] + np.array([0, 0, 1]) +
                                    Rotation.from_quat(np.roll(load_qpos[3:7], -1)).as_matrix() @ 
                                    self.sphere_constraint_params["center_point"][0]),
                                    self.virtual_rot.apply(state["detach_platform_center"] + np.array([0, 0, 1]) )#+
                                    ]

        # MPC initial state constraint
        x_0 = np.hstack((qpos_rel[:self.model.nv], cur_qvel[:self.model.nv]))

        if self.phase in (Phases.transport, Phases.detach):
            p_cur = np.array([self.payload_mass, 1])
        else:
            p_cur = np.array([0.0001, 0])
        
        self.model.body_mass[8] = p_cur[0]
            
        p_cur = np.append(p_cur, constraint_center_points[0] - np.array([0, 0, 3.0]) * self.grasp_time_passed)
        p_cur = np.append(p_cur, self.sphere_constraint_params["radius"][0] * (not self.grasp_time_passed))
        p_cur = np.append(p_cur, constraint_center_points[1] - np.array([0, 0, 3.0]) * self.detach_time_passed)
        p_cur = np.append(p_cur,  self.sphere_constraint_params["radius"][1] * (not self.detach_time_passed))

        u_ref = self.u_ref + np.array([p_cur[0] * 9.81, 0, 0, 0])

        self.ocp_solver.set(0, 'lbx', x_0)
        self.ocp_solver.set(0, 'ubx', x_0)
        
        # initialize decision variables
        if self.x_n is None:
            self.x_n = np.tile(np.hstack((qpos_rel, np.zeros_like(qpos_rel))), (self.N, 1)).T
        if self.u_n is None:
            self.u_n = np.tile(u_ref, (self.N - 1, 1)).T


        if self.phase in (Phases.takeoff, Phases.land):
            y_ref = np.hstack((self.virtual_rot.apply(setpoint["load_pos"][:, 0]) + load_hook_offset, 
                                (self.virtual_rot * Rotation.from_rotvec(setpoint["load_rot"][:, 0])).as_euler("xyz")[2],
                                np.zeros(3),
                                np.zeros(self.nv), u_ref))

        elif self.phase == Phases.approach:
            y_ref = np.hstack((self.virtual_rot.apply(setpoint["load_pos"][:, 0]) + load_hook_offset,
                                (self.virtual_rot * Rotation.from_rotvec(setpoint["load_rot"][:, 0])).as_euler("xyz")[2],
                                np.zeros(3),
                                np.zeros(self.nv), u_ref))

        for i in range(self.N):
            self.ocp_solver.set(i, 'x', self.x_n[:, i])
            self.ocp_solver.set(i, 'p', p_cur)

        for i in range(self.N):
            if self.phase in (Phases.takeoff, Phases.approach, Phases.land):  # reference constant over the horizon
                self.ocp_solver.set(i, 'y_ref', y_ref)

            elif self.phase == Phases.grasp:
                self.ocp_solver.set(i, 'y_ref', np.hstack((self.virtual_rot.apply(setpoint["load_pos"][:, i]) + load_hook_offset,
                                    (self.virtual_rot * Rotation.from_rotvec(setpoint["load_rot"][:, i])).as_euler("xyz")[2],
                                    #    setpoint["load_rot"][2, i],
                                    np.zeros(3),
                                    np.zeros(self.nv), u_ref)))

            elif self.phase in (Phases.transport, Phases.detach):
                hor_dist_vec = setpoint["load_pos"][:2, 0] - load_qpos[:2]
                hor_dist = np.linalg.norm(hor_dist_vec)
                if i == 0:
                    self.log["detach_error"].append(hor_dist_vec.copy())
                if self.const_offset_z:
                    transport_offset_z = 0.3
                else:
                    transport_offset_z = self.detach_function(hor_dist, -0.03, 0.4, 0.09, slope=30)
                load_target = self.virtual_rot.apply(setpoint["load_pos"][:, i] + np.array([0, 0, 1 + transport_offset_z]))
                self.ocp_solver.set(i, 'y_ref', np.hstack((np.zeros(3), 
                                                           (self.virtual_rot * Rotation.from_rotvec(setpoint["load_rot"][:, i])).as_euler("xyz")[2], # target yaw
                                                           load_target,  # target load pos + [0, 0, 1]
                                                           np.zeros(self.nv), u_ref)))
            elif self.phase == Phases.unhook:
                load_target = setpoint["load_pos"][:, i] + np.array([0, 0, -0.04])
                hook_target = load_target + Rotation.from_rotvec(setpoint["load_rot"][:, i]).apply(np.array([-0.3, 0, 0]))
                self.ocp_solver.set(i, 'y_ref', np.hstack((self.virtual_rot.apply(hook_target) + load_hook_offset, 
                                    (self.virtual_rot * Rotation.from_rotvec(setpoint["load_rot"][:, i])).as_euler("xyz")[2],
                                    #    setpoint["load_rot"][2, i],
                                    np.zeros(3),
                                    np.zeros(self.nv), u_ref)))

        for i in range(self.N - 1):
            self.ocp_solver.set(i, 'u', self.u_n[:, i])

        # solve
        if self.use_zoro_update:
            for i_sqp in range(self.zoro_iter):
                # preparation rti_phase
                self.ocp_solver.options_set('rti_phase', 1)
                status = self.ocp_solver.solve()
                self.update_G_mats()

                unc_scaling = (self.phase in (Phases.transport, Phases.detach) and self.estimator is not None 
                               and self.enable_estimation and time > self.grasp_time + 1.5)
                # unc_scaling = False
                

                if unc_scaling:

                    G_mats_scaled = self.G_mats.copy()
                    G_mats_scaled[:, :, 0] = G_mats_scaled[:, :, 0] / np.sqrt(self.mpc_config.W_mat[0, 0]) * np.sqrt(self.estimator.P * chi2.ppf(0.95, 1))

                    if self.mpc_config.input_G:
                        input_custom_update = np.ascontiguousarray(np.concatenate((self.P0_mat.flatten(), G_mats_scaled.flatten(), self.P_mats[:,:,:].flatten())))
                    else:
                        input_custom_update = np.ascontiguousarray(np.concatenate((self.P0_mat.flatten(), self.P_mats[:,:,:].flatten())))
                    self.ocp_solver.custom_update(input_custom_update)
                    if self.mpc_config.input_G:
                        self.P_mats = input_custom_update[self.nx**2 + self.nx*self.nw*(self.N+1):].reshape((self.N+1, self.nx, self.nx))
                    else:
                        self.P_mats = input_custom_update[self.nx**2:].reshape((self.N+1, self.nx, self.nx))
                else:
                    if self.mpc_config.input_G:
                        input_custom_update = np.ascontiguousarray(np.concatenate((self.P0_mat.flatten(), self.G_mats.flatten(), self.P_mats[:,:,:].flatten())))
                    else:
                        input_custom_update = np.ascontiguousarray(np.concatenate((self.P0_mat.flatten(), self.P_mats[:,:,:].flatten())))
                    self.ocp_solver.custom_update(input_custom_update)
                # feedback rti_phase
                self.ocp_solver.options_set('rti_phase', 2)
                status = self.ocp_solver.solve()
        else:  # nominal MPC
            if self.first_call:
                for _ in range(20):
                    status = self.ocp_solver.solve()
            else:
                status = self.ocp_solver.solve()

        # get info
        self.status = status
        iteration_count = self.ocp_solver.get_stats('sqp_iter')
        time_tot = self.ocp_solver.get_stats('time_tot')*1000
        time_lin = self.ocp_solver.get_stats('time_lin')*1000
        time_reg = self.ocp_solver.get_stats('time_reg')*1000
        time_qp = self.ocp_solver.get_stats('time_qp')*1000

        self.log["iteration_count"].append(iteration_count)
        self.log["solve_time"].append(time_tot)
        self.log["time_lin"].append(time_lin)
        self.log["time_reg"].append(time_reg)
        self.log["time_qp"].append(time_qp)

        self.log["inputs"].append(self.u_n[:, 0].copy())
        self.log["body_rates"].append(self.x_n[self.nv + 3:self.nv + 6, 1].copy())

        self.log["phase"].append(self.phase.value)

        self.log["cost"].append(self.ocp_solver.get_cost())

        if isinstance(self.estimator, ParamEKF) and self.enable_estimation:
            self.log["param_estimate"].append(self.estimator.p.copy()[0])
            self.log["param_covariance"].append(self.estimator.P.copy()[0, 0])
        
        for i in range(self.N):
            self.x_n[:, i] = self.ocp_solver.get(i, 'x')
        for i in range(self.N - 1):
            self.u_n[:, i] = self.ocp_solver.get(i, 'u')

        if self.phase in (Phases.takeoff, Phases.approach):
            constraint_slack = ca.substitute([self.obstacle_avoidance_con[0]], [self.ocp.model.x, self.ocp.model.p], [ca.SX(x_0), ca.SX(p_cur)])[0]
        elif self.phase == Phases.transport:
            constraint_slack = ca.substitute([self.obstacle_avoidance_con[1]], [self.ocp.model.x, self.ocp.model.p], [ca.SX(x_0), ca.SX(p_cur)])[0]
        else:
            constraint_slack = 1.0  # dummy value greater than zero, not relevant in this phase
        self.log["sphere_distance"].append(float(constraint_slack))
     
        self.x_n[:, 0] = x_0
        self.first_call = False
        return self.u_n[:, 0]
    
    def get_joint_states(self, drone_qpos, drone_qvel, load_qpos, load_qvel):
        if self.in_contact:  # bodies in contact
            load_rotmat = Rotation.from_quat(np.roll(load_qpos[3:7], -1)).as_matrix()
            
            hook_rotmat = Rotation.from_quat(np.roll(drone_qpos[3:7], -1)).as_matrix() @ \
                            Rotation.from_euler("YXZ", (drone_qpos[7], drone_qpos[8], 0)).as_matrix()
            
            load_eul_rel = Rotation.from_matrix(hook_rotmat.T @ load_rotmat).as_euler("YXZ")
            # print(f"Yaw angle difference in contact is {load_eul_rel[2]}")
            load_qpos_rel = load_eul_rel[0:2]
            load_qvel_rel = np.zeros(2)
        else:

            load_qpos_rel = np.zeros(2)  # no error term in MPC cost
            load_qvel_rel = np.zeros(2)  # no error term in MPC cost

        joint_qpos = np.hstack((drone_qpos, load_qpos_rel))
        joint_qvel = np.hstack((drone_qvel, load_qvel_rel))

        return joint_qpos, joint_qvel

    def write_parameters_to_c_source(self):
        c_source_path = 'disc_dyn_mujoco.c'
        start_row = 17
        # Read the file lines into a list
        try:
            with open(c_source_path, 'r') as file:
                lines = file.readlines()
        except FileNotFoundError as e:
            raise FileNotFoundError("\n\nC source file not found") from None

        # Modify the specified rows (start_row is 1-based)
        idx = start_row - 1
        lines[idx] = f"static char xml_path[200] = \"{self.xml_path}\";\n"
        idx += 1
        lines[idx] = f"static double timestep = {self.dt};\n"

        # Write the modified content back to the file
        with open(c_source_path, 'w') as file:
            file.writelines(lines)

    def update_G_mats(self):
        # compute sensitivity of the next state with respect to the uncertain parameters via finite differences
        fd_eps_param = 1e-6
        for i in range(self.N+1):
            cur_state = self.ocp_solver.get(i, 'x')
            if i < self.N:
                self.data.ctrl = self.ocp_solver.get(i, 'u')
            qpos = self.qpos0.copy()
            mj.mj_integratePos(self.model, qpos, cur_state[:self.nv], 1)
            self.data.qpos = qpos.copy()
            self.data.qvel = cur_state[self.nv:].copy()
            mj.mj_step(self.model, self.data)
            qpos_nom = self.data.qpos.copy()
            qvel_nom = self.data.qvel.copy()

            self.data.qpos = qpos.copy()
            self.data.qvel = cur_state[self.nv:].copy()
            self.model.body_mass[8] += fd_eps_param

            mj.mj_forward(self.model, self.data)
            mj.mj_step(self.model, self.data)
            qpos_eps = self.data.qpos.copy()
            qvel_eps = self.data.qvel.copy()

            qpos_diff = np.zeros(self.nv)
            mj.mj_differentiatePos(self.model, qpos_diff, fd_eps_param, qpos_nom, qpos_eps)
            qvel_diff = (qvel_eps - qvel_nom) / fd_eps_param

            self.G_mats[i, :, 0] = np.hstack((qpos_diff.copy(), qvel_diff.copy()))
            self.model.body_mass[8] -= fd_eps_param
            mj.mj_forward(self.model, self.data)

    @staticmethod
    def detach_function(dist, height_min, height_max, descend_bound, slope=50):
        amplitude = height_max - height_min
        return amplitude / 2 * (np.tanh(slope*(dist-descend_bound)) + 1) + height_min
