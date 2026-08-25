import numpy as np
from dataclasses import dataclass, field
from mujoco_mpc.parameter_estimation import ExtendedKalmanFilterMujoco

@dataclass
class MpcConfig:
    # quadratic cost weights
    Q_x: np.ndarray
    Q_u: np.ndarray
    timestep: float
    u_ref: np.ndarray  # feedforward input
    N: float  # horizon_length
    x_lb: np.ndarray
    x_ub: np.ndarray
    u_lb: np.ndarray
    u_ub: np.ndarray
    qp_solver: str
    nlp_solver_type: str
    print_level: int = 0
    tolerance: float = 1e-3
    grad_eval_step: int = 1
    Q_x_e: np.ndarray = None


@dataclass
class RobustMpcConfig(MpcConfig):
    P0_mat: np.ndarray = None
    W_mat: np.ndarray = None
    input_G: bool = False
    output_P_matrices: bool = False


@dataclass
class DroneMpcConfig(MpcConfig):
    payload_mass: float = 0.07
    alpha: float = 1.5
    gamma: float = 0.2
    epsilon: float = 0.1
    alpha_z: float = 1.5
    transport_vel_weight: float = 39.0
    transport_yaw_weight: float = 3.0
    transport_vel_weight_z: float = 4.0  # extra damping for vertical motion
    load_hook_offset: np.ndarray = field(default_factory=lambda: np.array([0, 0, 1.115]))
    com_shift_init: np.ndarray = field(default_factory=lambda: np.zeros(2))
    contact_treshold: float = 0.02
    payload_estimator: ExtendedKalmanFilterMujoco = None
    uncertainty_type: int = 0


@dataclass
class RobustDroneMpcConfig(RobustMpcConfig, DroneMpcConfig):
    pass