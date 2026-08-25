from enum import Enum, auto
import numpy as np    
from scipy.linalg import inv
import mujoco as mj

class ExtendedKalmanFilterMujoco:
    # Extended Kalman filter for parameter estimation of Mujoco models

    def __init__(self, model: mj.MjModel, data: mj.MjData, R: np.ndarray, Q: np.ndarray, P0: np.ndarray):
        self.model = model
        self.data = data

        # R: measurement noise covariance
        # Q: process noise covariance
        # P0: initial covariance
        self.R = R
        self.Q = Q
        self.P0 = P0
        self.p = np.array([0.05])
        self.P = self.P0.copy()

        self.failed = False

    def update(self, z: np.ndarray, u: np.ndarray, dt: float):
        """Update step with measurement z, control input u."""
        # Predict dynamics
        self.P = self.P + self.Q
        # State dynamics is identity: self.p = self.p
        self.data.ctrl = u
        self.model.opt.timestep = dt
        # compute jacobian and next state
        G = self.param_sensitivity()

        if self.R.shape[0] == 2 * self.model.nv:  # measurement contains full state info
            z_pred = np.hstack((self.data.qpos, self.data.qvel))  # posterior
        elif self.R.shape[0] == self.model.nv:  # measurement contains pose info
            z_pred = self.data.qpos.copy()
        else:
            raise ValueError("Check shape of R matrix")
        # output jacobian
        y_pos = np.zeros(self.model.nv)
        # y = z - z_pred
        mj.mj_differentiatePos(self.model, y_pos, 1, z_pred[:self.model.nq], z[:self.model.nq])

        if self.R.shape[0] == 2 * self.model.nv:
            y = np.hstack((y_pos, z[self.model.nq:] - z_pred[self.model.nq:]))
        else:
            y = y_pos

        # Update
        # sensitivity:
        S = G @ self.P @ G.T + self.R
        try:
            # Kalman gain:
            K = self.P @ G.T @ inv(S)
            # State estimate measurement update:
            dx = K @ y
            I = np.eye(self.P0.shape[0])
            self.P = (I - K @ G) @ self.P @ (I - K @ G).T + K @ self.R @ K.T # Joseph form
            if self.P[0, 0] < 1e-10:
                self.P[0, 0] = 1e-10
            self.p += dx
            self.model.body_mass[8] = self.p[0]

            mj.mj_forward(self.model, self.data)
        except:
            print("EKF error, states not updated")
            self.failed = True

    def param_sensitivity(self):
        # compute G sensitivity matrix AND predict dynamics 1 step ahead
        fd_eps_param = 1e-8
        qpos_prev = self.data.qpos.copy()
        qvel_prev = self.data.qvel.copy()
        mj.mj_step(self.model, self.data)
        qpos_nom = self.data.qpos.copy()
        qvel_nom = self.data.qvel.copy()
        if self.R.shape[0] == 2 * self.model.nv:  # measurement contains full state info
            G = np.zeros((2*self.model.nv, self.p.shape[0]))
        elif self.R.shape[0] == self.model.nv:  # measurement contains pose info
            G = np.zeros((self.model.nv, self.p.shape[0]))
        else:
            raise ValueError("Check shape of R matrix")

        self.data.qpos = qpos_prev.copy()
        self.data.qvel = qvel_prev.copy()
        self.model.body_mass[8] += fd_eps_param
        mj.mj_forward(self.model, self.data)
        mj.mj_step(self.model, self.data)
        qpos_eps = self.data.qpos.copy()
        qvel_eps = self.data.qvel.copy()

        qpos_diff = np.zeros(self.model.nv)
        mj.mj_differentiatePos(self.model, qpos_diff, fd_eps_param, qpos_nom, qpos_eps)

        if G.shape[0] == 2*self.model.nv:
            qvel_diff = (qvel_eps - qvel_nom) / fd_eps_param
            G[:, 0] = np.hstack((qpos_diff.copy(), qvel_diff.copy()))
        else:
            G[:, 0] = qpos_diff.copy()

        self.model.body_mass[8] -= fd_eps_param
        mj.mj_forward(self.model, self.data)
        return G
