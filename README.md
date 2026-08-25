# MuJoCo model based robust adaptive MPC design for payload transportation with quadcopters

## Installation

Clone the repository:

```bash
git clone -b core https://github.com/AIMotionLab-SZTAKI/rampc-aerial-pick-and-place/
cd rampc-aerial-pick-and-place/
```

Create a virtual environment and activate it:

```bash
python3 -m venv venv
source venv/bin/activate
```

Install our fork of acados, at <https://github.com/AIMotionLab-SZTAKI/acados-mujoco-zoro#>, based on the instructions found there.
Install the Python interface of acados-mujoco-zoro to the virtual environment.

Next, install the ```AIMotionLab-Virtual``` simulator with
```bash
pip install https://github.com/AIMotionLab-SZTAKI/AIMotionLab-Virtual
```

Finally, install this python package:
```bash
pip install -e .
```

To test the installation run the simulation script:

```bash
cd simulation
python3 dynamic_pick_and_place.py
```

**Dynamics evaluation:**

For predicting the dynamics and computing its Jacobians, ```acados``` calls the ```disc_dyn_fun_jac()``` function implemented in ```mujoco_dyn.c```. This function:

- Loads the MuJoCo model from ```control_scene.xml``` (only at first call)
- Calls the forward dynamics function of MuJoCo (```mj_step```)
- Computes the Jacobian of the forward dynamics by finite differencing the states and inputs (```mjd_transitionFD```)
