import os
import numpy as np
import pinocchio as pin


system_id = 'ulixarm'


''' --- CACTO parameters --- '''
NUPDATES = (25000 * 5) + 1                                                        # Max NNs updates
UPDATE_LOOPS = np.clip(np.arange(1000, 500000, 3000), 0, 1.5e4)  # NOTE: was np.clip(np.arange(1000, 500000, 3000), 0, 1.5e4)                # Number of updates of both critic and actor performed every EP_UPDATE episodes                                                                           
EP_UPDATE = 300 #200                                                                # Number of episodes before updating critic and actor
NLOOPS = len(UPDATE_LOOPS)                                                     # Number of algorithm loops
NSTEPS = 100                                                                   # Max episode length
CRITIC_LEARNING_RATE = 5e-4                                                    # Learning rate for the critic network
STD_CRITIC_LEARNING_RATE = 2*CRITIC_LEARNING_RATE                              # Learning rate for the std-critic network
ACTOR_LEARNING_RATE = 6e-4                                                     # Learning rate for the policy network
REPLAY_SIZE = 2**16                                                            # Size of the replay buffer
BATCH_SIZE = 2048  # NOTE: was 2048                                                              # Size of the mini-batch 

# Set _steps_TD_N ONLY if MC not used
MC = 0
nsteps_TD_N = NSTEPS                                                           # Flag to use MC or TD(n)
UPDATE_RATE = 0
if not MC:
    UPDATE_RATE = 0.001                                                        # Homotopy rate to update the target critic network if TD(n) is used
    nsteps_TD_N = int(NSTEPS/4)                                                # Number of lookahed steps if TD(n) is used


### Savings parameters
save_flag = 1
if save_flag:
    save_interval = 5000 #5000                                                      # Save NNs interval
else:
    save_interval = np.inf                                                     # Save NNs interval

plot_flag = 1
if plot_flag:
    plot_rollout_interval_diff_loc = 1000 #6000                                      # plot.rollout() interval - diff_loc (# update)
else:
    plot_rollout_interval_diff_loc = np.inf                                    # plot.rollout() interval - diff_loc (# update)


''' --- Cost function parameters --- '''
### Obstacles: C made of 3 equal ellipses on the plane, open toward the robot base [m]
ELL_L = 0.25                                 # length of every ellipse (long full axis) [m]
ELL_W = 0.10                                 # width of every ellipse (short full axis) [m]
XC1, YC1 = 0.46, 0.00                        # center of the vertical ellipse (closing bar, far side) [m]
TARGET_GAP = 0.04                            # distance of the target behind the closing bar [m]

# The two horizontal ellipses (arms) depend on the vertical one (as in obs_viz.py)
X_ARM = XC1 + ELL_W / 5 - ELL_L / 2          # x center of the arms [m]
XC2, YC2 = X_ARM, YC1 + ELL_L / 2            # upper arm
XC3, YC3 = X_ARM, YC1 - ELL_L / 2            # lower arm
A1, B1 = ELL_W, ELL_L                        # full axes along x, y: vertical ellipse
A2, B2 = ELL_L, ELL_W                        # upper arm
A3, B3 = ELL_L, ELL_W                        # lower arm
obs_param = np.array([XC1, YC1, XC2, YC2, XC3, YC3, A1, B1, A2, B2, A3, B3])

### Target (EE position on the plane), behind the closing bar [m]
x_des, y_des = XC1 + ELL_W / 2 + TARGET_GAP, YC1
TARGET_STATE = np.array([x_des, y_des])



''' --- Constrained TO and Actor parameters --- '''
CACTO_ALM = 1               # 1: constraints as hard constraints in the TO (AL-iLQR); 0: soft penalties in the cost (original CACTO)

# Constrained TO parameters (constraints in mm)
maxiter_al = 9                   # Max outer iterations of the Augmented Lagrangian (AL) loop
penalty_init = 1e-3               # [1/mm^2] Initial AL penalty rho of the TO 
penalty_update_rate = 3.0        # Growth factor of rho at each AL iteration
constraints_threshold = 2        # [mm] max violation of every constraint 

# Actor AL terms 
lambda_init = 0.8         # [1/mm] Initial Lagrange multipliers of the inequalities
lambda_init_equality = 0.01  # [1/mm] Initial Lagrange multipliers of the plane band (actor only)
plane_eps = 0.1           # [mm] Actor ALM: plane as band |h| <= plane_eps (two inequalities); the TO keeps the equality
rho_init = 0.016          # [1/mm^2] Initial penalty 
eta_lambda = 0.2          # Dual step size per update of the inequalities
eta_lambda_equality = 0.002  # Dual step size per update of the plane band (actor only)
rho_growth = 1 + 1e-3     # Penalty growth per update
lambda_max = 1e5          # [1/mm] Upper bound of the multipliers
rho_max = 1e3             # [1/mm^2] Upper bound of the penalty
viol_tol = 0.5            # [mm] Violation (minibatch mean) above which rho grows 

### Weights (rescaled from the single integrator: lengths ~50x smaller)
w_d = 2.5e5                                    # Distance from target weight (single integrator: 100 x 50^2)
w_peak = 5e5                                   # Target threshold weight
w_u = 1e2                                      # Control effort weight
w_b = 1e4                                      # Control bound weight (barrier on u/u_max, active also with ALM)
w_ob = 0 if CACTO_ALM else 5e6                 # Obstacle weight
w_q = 0 if CACTO_ALM else 5e5                  # Joint limits and wrist weight
w_z = 0 if CACTO_ALM else 5e6                  # Plane weight
cost_weights_running = np.array([w_d, w_peak, w_ob, w_q, w_z, w_u])   # Running cost weights vector

### SoftMax parameters
alpha_obs = 50                                     # Soft abs coefficient (obstacle)
alpha_peak = 250                                   # Soft abs coefficient (peak) [1/m] (single integrator: 5 x 50)
eps_peak = 4e-5                                # Soft abs smoothing (peak) [m^2] (single integrator: 0.1 / 50^2)
soft_max_param = np.array([alpha_obs, alpha_peak])     # Soft parameters vector

### Cost function parameters
offset_cost_fun = 0                            # Reward/cost offset factor
scale_cost_fun = 1e-5                          # Reward/cost scale factor
cost_funct_param = np.array([offset_cost_fun, scale_cost_fun])

maxiter = 100                    # Max TO iterations
max_cost = 1e3                   # Max TO cost
maxiter_ws = 50                  # Max TO iterations - CACTO warm-start
quant_maxiter = 1
psd_delta = 1e-4                 # PSD matrix regularization factor

# Constraints parameters
l_c = 1.0                    # [m/rad] joint limits: 1 rad of violation counts as l_c metres 


''' --- Path parameters --- '''
test_set = 'set test - 1'                                                                                   # Test id  
Config_path = './Results Ulixarm/Results {}/Configs/'.format(test_set)                            # Configuration path
Fig_path = './Results Ulixarm/Results {}/Figures'.format(test_set)                                # Figure path
NNs_path = './Results Ulixarm/Results {}/NNs'.format(test_set)                                    # NNs path
Log_path = './Results Ulixarm/Results {}/Log/'.format(test_set)                                   # Log path
Code_path = './Results Ulixarm/Results {}/Code/'.format(test_set)                                 # Code path
path_list = [Fig_path, NNs_path, Log_path, Code_path]                                                       # Path list


''' --- Sampling parameters --- '''
q_ik_nominal = np.array([0.0, -0.5, 2.0, 1.2, 0.0])   # Nominal start posture of the IK (q1 replaced by atan2(y, x)) [rad]
ik_noise = 0.4                                        # Std of the noise on the start posture [rad] (variety of wrist postures)
ik_max_tries = 5                                      # IK tries on the same point 



''' --- System parameters --- '''
URDF_FILENAME = "arm.urdf"
modelPath = os.getcwd() + "/urdf/" + URDF_FILENAME
robot_full = pin.buildModelFromUrdf(modelPath)                     # full model: 6 joints

# j6 locked: it rotates the EE about its own axis and does not move the EE position
locked_joints = ["joint6"]
q_locked = pin.neutral(robot_full)                                 # value of the locked joints (j6 = 0)
robot_model = pin.buildReducedModel(robot_full,
                                    [robot_full.getJointId(n) for n in locked_joints],
                                    q_locked)                      # reduced model: joint1..joint5

end_effector_frame_id = 'manipulator_tool0'                        # EE = wrist flange (on the j6 axis)

nq = robot_model.nq                                                # 5
nv = robot_model.nv                                                # 5
nx = nq                                                            # first-order model: state = q only
na = nv                                                            # control = joint velocities


### Dynamics parameters
dt = 0.05                                               # Timestep 


### Joint limits (from the URDF) 
q_min = robot_model.lowerPositionLimit.copy()          # [rad]
q_max = robot_model.upperPositionLimit.copy()          # [rad]
q_margin = 0.05                                        # [rad] safety margin inside the URDF limits
q_center = (q_max + q_min) / 2                         # center of the joint range
q_range = (q_max - q_min) / 2                          # half-width of the joint range


### State parameters
nb_state = nq + 1                                      # State size (robot state + time)
x_init_min = np.append(q_min + q_margin, 0.0)           # Lower bound of the initial states 
x_init_max = np.append(q_max - q_margin, 0.0)           # Upper bound of the initial states 

T_horizon = NSTEPS * dt
shift = np.append(-q_center, -T_horizon / 2)            # NN input normalization: (x + shift) / state_norm_arr
state_norm_arr = np.append(q_range, T_horizon / 2)      # -> q in [-1, 1], t in [-1, 1]


### Action parameters
nb_action = na                                                             # Action size
#u_max = robot_model.velocityLimit.copy()                                   # [8, 8, 8, 30, 30] rad/s (system specs)
u_max = np.full(nq, 2.0)
u_min = -u_max
stabilizing_controller = np.zeros(nb_action)                               # Naive initial guess (robot still)


''' --- Task parameters --- '''
### Working plane (equality constraint: EE on z = z0)
z0 = 0.04                        # Plane height [m]

### Table safety (inequality constraint: wrist above z_wrist_min)
wrist_joints = ["joint4", "joint5"]   # Wrist joints
z_wrist_min = 0.08                    # Min height of the wrist joints [m]

### Usable area of the EE on the plane (initial states)
R_MIN, R_MAX = 0.13, 0.63        # Min and max distance from the base axis [m]
TH_MAX = np.radians(55)          # Max angle from the x axis [rad]

# Evaluation initial positions of the EE (relative to the C)
X_MOUTH = X_ARM - ELL_L / 2                    # X coord of the mouth of the C
Y_SIDE = ELL_L / 2 + ELL_W / 2 + 0.03          # |y| beside the C
init_pos_sim = [
    [(X_MOUTH + XC1) / 2, YC1],                           # inside the C
    [X_MOUTH, YC1],                                       # mouth of the C
    [X_MOUTH - 0.07, YC1],                                # in front of the C
    [X_MOUTH, YC1 + Y_SIDE], [X_MOUTH, YC1 - Y_SIDE],     # beside the C
    [x_des, YC1 + Y_SIDE], [x_des, YC1 - Y_SIDE],         # around the corners
]

### Plot parameters
fig_ax_lim = np.array([[-0.05, R_MAX + 0.05], [-(R_MAX + 0.05), R_MAX + 0.05]])   # Figure axis limit [[x_min, x_max], [y_min, y_max]]



profile = 0                                                                                           # Profile flag
supervise_learn_flag = 0                                                                              # Supervised flag


### NNs parameters
features_critic = [128, 128, 256, 256, 1] #features_critic = [64, 64, 128, 128, 1]                                                                     # Features critic and std-critic networks
features_actor = [256, 256, 256, nb_action] # NOTE: was [256, 256, nb_action]                     # Features actor network

NORMALIZE_INPUTS = 1                                                                                        # Flag to normalize inputs (state)

areg = 1e-3
creg = 1e-1

remapped_indices = None  # joints with limits inside (-pi, pi): no cos/sin remapping (step 5)

tau2u = 0   #first-order model: TO and actor use the same control (u = dq)
nb_MPC_step = 1

# NOTE NEW: Added for lax.map() function
MAP_BATCH_SIZE_TO = 300                                                                                            # Batch size for lax.map() function


# {'test_n': 24, 'seed': 0, 'system_id': 'ulixarm', 'GPU_device': '1', 'plot_flag': 1, 'w_S': 0.01, 'BICSf': 0, 'unif_f': 0}

# {'test_n': 51, 'seed': 1, 'system_id': 'ulixarm', 'GPU_device': '1', 'plot_flag': 1, 'w_S': 0.01, 'BICSf': 0.6, 'unif_f': 0.3}