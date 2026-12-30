import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3' # {'0' -> show all logs, '1' -> filter out info, '2' -> filter out warnings}
os.environ['XLA_PYTHON_CLIENT_PREALLOCATE'] = 'false'   # Allocate GPU memory on demand (no 75% preallocation: shared workstation)
os.environ.setdefault('JAX_DEFAULT_MATMUL_PRECISION', 'highest')   # Full float32 matmul on GPU (no TF32: it changes the TO and critic results)
import jax
os.environ['XLA_FLAGS'] = (
    "--xla_backend_extra_options="
    "xla_cpu_disable_new_fusion_emitters=true"
)
import sys
import time
import shlex
import shutil
import random
import argparse
import importlib
import jax.numpy as jnp
from functools import partial
from optax import incremental_update
from flax.training.train_state import TrainState

from plot_utils import PLOT
from TO import TO_JAX 
from replay_buffer import init_buffer, buffer_add, buffer_sample

from NN_jax import create_networks, save_weights, custom_log, TrainStateC, TrainStateA

jax.config.update("jax_enable_x64", False)

# NOTE NEW: Tee class to log stdout and stderr to a file
class Tee:
    """Write everything printed on the terminal also to a log file."""  
    def __init__(self, stream, log_file):
        self.stream = stream          # original terminal stream (sys.stdout or sys.stderr)
        self.log_file = log_file

    def write(self, message):
        self.stream.write(message)
        self.log_file.write(message)
        self.log_file.flush()         # write to disk immediately, so the log is complete even if the run crashes

    def flush(self):
        self.stream.flush()
        self.log_file.flush()


def parse_args():
    ''' Parse the arguments for CACTO training '''
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)

    parser.add_argument('--test-n',                           type=int,   default=0,                                    
                        help="Test number")
    
    parser.add_argument('--seed',                             type=int,   default=0,                                    
                        help="random and tf.random seed")

    parser.add_argument('--system-id',                        type=str,   default='single_integrator',
                        choices=["single_integrator", "double_integrator", "car", "manipulator", "aliengo", "reacher", "ulixarm"],
                        help="System-id (single_integrator, double_integrator, car, manipulator, aliengo")

    parser.add_argument('--GPU-device',                       type=str,  default=None,
                        help="GPU device to use (default None: CPU)")
    
    parser.add_argument('--plot-flag',                        type=int,  default=0,
                        choices=[1, 0],
                        help="Flag to plot results")
    
    parser.add_argument('--w-S',                              type=float, default=1e-3,
                        help="Sobolev training - weight of the value related error (higher means more importance given to the value related error)")

    parser.add_argument('--BICSf',                            type=float, default=0,
                        help="BICS factor - percentage of the initial TO states biased sampled from the second cycle onwards")

    # NOTE NEW: arg that choses the % of the initial TO states randomly sampled from the second cycle onwards
    parser.add_argument('--unif-f',                            type=float, default=0,
                        help="Uniform factor - percentage of the initial TO states randomly sampled from the second cycle onwards")
    
    args = parser.parse_args()
    dict_args = vars(args)

    return dict_args




if __name__ == '__main__':
    args = parse_args()
    
    #########################################################
    ###############           Input           ###############
    #########################################################
    N_try     = args['test_n']

    if args['seed'] == None:
        seed = random.randint(1,100000)
    else:
        seed = args['seed']
    random.seed(seed)

    system_id = args['system_id'] 
    
    GPU_device = args['GPU_device']  
    if GPU_device is None:
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = GPU_device

    plot_flag = args['plot_flag']

    w_S = args['w_S']

    BICS_factor = args['BICSf']
    unif_factor = args['unif_f']
    #########################################################



    # Import configuration file and environment file
    system_map = {
        'single_integrator': ('conf_single_integrator', 'SingleIntegrator_CAMS'),
        'double_integrator': ('conf_double_integrator', 'DoubleIntegrator_CAMS'),
        'car':               ('conf_car', 'Car_CAMS'),
        'manipulator':       ('conf_manipulator', 'Manipulator_CAMS'),
        'aliengo':           ('conf_aliengo', 'AlienGo_CAMS'),
        'reacher':           ('conf_reacher', 'Reacher_CAMS'),
        'ulixarm':           ('conf_ulixarm', 'UlixArm_CAMS')
    }
    try:
        conf_module, env_TO_class = system_map[system_id]
        conf = importlib.import_module(conf_module)
        Environment_TO = getattr(importlib.import_module('environment_TO'), env_TO_class)
    except KeyError:
        print('System {} not found'.format(system_id))
        sys.exit()

    # Create folders to store the results and the trained NNs
    for path in conf.path_list:
        os.makedirs(path + '/N_try_{}'.format(N_try), exist_ok=True)
    os.makedirs(conf.Config_path, exist_ok=True)

    # NOTE NEW: copy everything printed on the terminal (and the error messages) to Log/N_try_N/terminal_log.txt
    log_file = open(conf.Log_path + 'N_try_{}/terminal_log.txt'.format(N_try), 'w')
    sys.stdout = Tee(sys.stdout, log_file)
    sys.stderr = Tee(sys.stderr, log_file)

    # NOTE NEW: write the command used to launch the run and the resulting arguments at the top of the log
    print('Command: python3 ' + ' '.join(shlex.quote(a) for a in sys.argv))
    print('Arguments: {}'.format(args))
    print('Seed used: {}'.format(seed))

    # Save configuration
    params = [p for p in conf.__dict__ if not p.startswith("__")]
    with open(conf.Config_path + '/config{}.txt'.format(N_try), 'w') as f:
        for p in params:
            f.write('{} = {}\n'.format(p, conf.__dict__[p]))
        f.write('Seed = {}\n'.format(seed))
        f.write('w_S = {}'.format(w_S))

    # Save code
    shutil.copy('{}.py'.format(conf_module), conf.Config_path + '/' + conf_module + '_{}.py'.format(N_try))
    with open(conf.Config_path + '/' + conf_module + '_{}.py'.format(N_try), 'a') as f:
        f.write('\n\n# {}'.format(args))
    
    for file in os.listdir("./"):
        if file.endswith(".py"):
            shutil.copy(os.path.join("./", file), os.path.join(conf.Code_path + '/N_try_{}'.format(N_try), file))

    # Create empty txt file in Log_path to store the test info
    open(conf.Log_path + '/info.txt', 'a').close()



    ### Create instances of the main classes ###
    env_TO = Environment_TO('running_model', conf)          # Initialize the environment
    HAS_EQ = hasattr(env_TO, 'eq_constraint_func_wrapped')  # True if the system has equality constraints 
    TrOpU = TO_JAX(env_TO, conf)                            # Initialize Trajectory Optimization class for uniform initialization
    if BICS_factor > 0:
        TrOpB = TO_JAX(env_TO, conf)                        # Initialize Trajectory Optimization class for biased initialization (if BICS is enabled)

    # In the case of the ulixarm, compute the initial joint config. for plotting the desired EE positions using IK
    if system_id == 'ulixarm':
        key_ik = jax.random.PRNGKey(0)
        while True:
            key_ik, k = jax.random.split(key_ik)
            q_plot, success_plot = env_TO.ik_on_plane_wrapped(jnp.array(conf.init_pos_sim), k)

            if bool(jnp.all(success_plot)):
                break
        conf.init_states_sim = [jnp.append(q, 0.0) for q in q_plot]          # state = [q, t0 = 0]


    TrOpPlot =  TO_JAX(env_TO, conf)                        # Initialize Trajectory Optimization class for plotting

    buffer = init_buffer(conf)                              # Initialize replay buffer for RL training
    
    plot_fun = PLOT(N_try, env_TO, TrOpPlot, conf)          # Initialize plotting utilities                                                                   
    
    
    @jax.jit
    def update_critic(
            critic_state: TrainStateC,
            observations: jnp.ndarray,
            next_observations: jnp.ndarray,
            rewards: jnp.ndarray,
            dV_values: jnp.ndarray,
            terminations: jnp.ndarray,
            ):
        """Update the critic network parameters."""
        
        # Compute target critic values (bootstrapped from next state)
        critic_next_target = critic.apply(critic_state.target_params, next_observations).reshape(-1)
        next_critic_value = (rewards.reshape(-1) + (1 - terminations).reshape(-1) * (critic_next_target)).reshape(-1)
        def mse_loss(params):
            """Mean squared error loss with gradient matching."""
            critic_values = critic.apply(params, observations).squeeze()
            dcritic_values = jax.vmap(jax.grad(lambda s: critic.apply(params, s).squeeze()))(observations)

            # NOTE NEW: the two terms are computed separately and also returned (aux) for the debug print; the loss is unchanged
            value_err = (critic_values - next_critic_value)**2                                                                       # value term (without w_S)
            grad_err = jnp.mean((custom_log(dcritic_values[:,:conf.nb_state-1]) - custom_log(dV_values[:,:conf.nb_state-1]))**2, axis=1).reshape(-1)   # gradient term (Sobolev)
            return (w_S*value_err + grad_err).mean(), (value_err.mean(), grad_err.mean())

        # Compute loss and gradients
        # NOTE NEW: has_aux -> also the value and gradient terms of the loss
        (critic_loss_value, (value_err, grad_err)), grads = jax.value_and_grad(mse_loss, has_aux=True)(critic_state.params)

        # Apply gradient update
        critic_state = critic_state.apply_gradients(grads=grads)

        # Soft update of target network parameters
        critic_state = critic_state.replace(
            target_params=incremental_update(critic_state.params, critic_state.target_params, conf.UPDATE_RATE)
        )
        
        return critic_state, jnp.stack([critic_loss_value, value_err, grad_err])   # NOTE NEW: [total loss, value term, gradient term]
    
    @jax.jit
    def update_std_critic(
            std_critic_state: TrainState,
            critic_state: TrainState,
            observations: jnp.ndarray,
            next_observations: jnp.ndarray,
            rewards: jnp.ndarray,
            terminations: jnp.ndarray,
            ):
        """Update the standard deviation critic network."""
        
        # Compute critic target values
        critic_next_target = critic.apply(critic_state.target_params, next_observations).reshape(-1)
        
        # Compute current critic error
        reference_values = (rewards.reshape(-1) + (1 - terminations).reshape(-1) * (critic_next_target)).reshape(-1)
        critic_values = critic.apply(critic_state.params, observations).squeeze()
        critic_error = (reference_values - critic_values)**2
        
        def mse_loss(params):
            # Compute std critic values
            std_critic_values = std_critic.apply(params, observations).squeeze()
            exp_std_critic_values = jnp.exp(std_critic_values)
            
            return (std_critic_values + critic_error / exp_std_critic_values).mean()

        # Compute loss and gradients
        std_critic_loss_value, grads = jax.value_and_grad(mse_loss)(std_critic_state.params)
        
        # Apply gradient update
        std_critic_state = std_critic_state.apply_gradients(grads=grads)

        return std_critic_state, std_critic_loss_value
    
    # NOTE NEW: Modified actor update to include ALM terms in the loss function (if CACTO_ALM is enabled)
    @jax.jit
    def update_actor(
        actor_state: TrainStateA,
        critic_state: TrainStateC,
        observations: jnp.ndarray,
        alm_lambda: jnp.ndarray,        # Lagrange multipliers of the inequalities
        alm_rho: float,                 # AL penalty
        ):
        """Update the actor network parameters."""
        
        # Store current parameters
        actor_state = actor_state.replace(prev_params=actor_state.params)

        # Discrete time update
        tau = actor.apply(actor_state.params, observations) # controls predicted by the actor
        state_next = jax.vmap(env_TO.dynamics_tau_func_wrapped)(observations, tau)
        dcritic_dstate_next = jax.vmap(jax.grad(lambda s: critic.apply(critic_state.params, s).squeeze()))(state_next)[:, None, :]
    
        ddyn_da = jax.vmap(jax.jacrev(env_TO.dynamics_tau_func_wrapped, argnums=1))(observations, tau) # /conf.state_norm_arr[:,None]
        
        dcritic_da = (dcritic_dstate_next @ ddyn_da).squeeze()[:, None, :]

        def actor_loss(params):
            # Compute actor loss
            tau = actor.apply(params, observations)
            loss = (dcritic_da @ tau[:, :, None]).squeeze() + jax.vmap(env_TO.cost_tau_func_wrapped)(observations, tau).squeeze()

            g_mean = jnp.zeros_like(alm_lambda)               # placeholder (used if CACTO_ALM is off)

            if conf.CACTO_ALM:
                state_next = jax.vmap(env_TO.dynamics_tau_func_wrapped)(observations, tau)
                g = jax.vmap(env_TO.constraint_func_wrapped)(state_next)                                        # inequalities of the TO (batch, n_ineq)

                if HAS_EQ:
                    # equalities as band |h| <= eps (two inequalities each), appended to the inequalities
                    g = jnp.concatenate([g, jax.vmap(env_TO.eq_band_constraint_func_wrapped)(state_next)], axis=1)  # (batch, n_ineq + 2*n_eq)

                g = jnp.maximum(0.0, g)                                                                          # violation
                loss = loss + g @ alm_lambda + 0.5 * alm_rho * jnp.sum(g*g, axis=1)                             # ALM loss term
                g_mean = jnp.mean(g, axis=0)                                                                     # mean violation per constraint

            return loss.mean(), g_mean

        # Compute loss and gradients
        (actor_loss_value, g_mean), grads = jax.value_and_grad(actor_loss, has_aux=True)(actor_state.params)

        # Apply gradient update
        actor_state = actor_state.apply_gradients(grads=grads)

        return actor_state, actor_loss_value, g_mean
    

    def sample_ICS(n, key):
        """Sample uniformly initial conditions"""
        if system_id == 'reacher':
            subkey, subkey_dist, subkey_ang, subkey_other = jax.random.split(key, 4)
            dist = jax.random.uniform(subkey_dist, shape=(n, 1), minval=conf.x_init_min[4], maxval=conf.x_init_max[4])
            ang = jax.random.uniform(subkey_ang, shape=(n, 1), minval=conf.x_init_min[5], maxval=conf.x_init_max[5])
            init_rand_state_t = jax.random.uniform(subkey_other, shape=(n, conf.nb_state), minval=conf.x_init_min, maxval=conf.x_init_max)
            
            init_rand_state_t = init_rand_state_t.at[:,4].set((dist * jnp.cos(ang)).squeeze())
            init_rand_state_t = init_rand_state_t.at[:,5].set((dist * jnp.sin(ang)).squeeze())
            p_ee = jax.vmap(env_TO.p_ee_jax_wrapped)(init_rand_state_t)
            init_rand_state_t = init_rand_state_t.at[:,6:8].set(p_ee[:,:2]-init_rand_state_t[:,4:6])
            init_rand_t = jnp.zeros((n,))
            
        elif system_id == 'aliengo':
            subkey, subkey_wsn, subkey_wsp, subkey_xcom, subkey_obs = jax.random.split(key, 5)
            init_rand_state_t = jax.random.uniform(subkey, shape=(n, conf.nb_state), minval=conf.x_init_min, maxval=conf.x_init_max)
            wall_state_pos = jax.random.uniform(subkey_wsp, shape=(n,2), minval=1*jnp.ones(2), maxval=(conf.room_size-1)*jnp.ones(2))
            wall_state_neg = jax.random.uniform(subkey_wsn, shape=(n,2), minval=-conf.room_size*jnp.ones(2)+wall_state_pos, maxval=-1*jnp.ones(2))
            xCoM_state = jax.random.uniform(subkey_xcom, shape=(n,2), minval=wall_state_neg, maxval=wall_state_pos)
            obstacle_state = jax.random.uniform(subkey_obs, shape=(n,2), minval=wall_state_neg, maxval=wall_state_pos)
            init_rand_state_t = init_rand_state_t.at[:, 4:6].set(xCoM_state)
            init_rand_state_t = init_rand_state_t.at[:, 8:10].set(obstacle_state)
            init_rand_state_t = init_rand_state_t.at[:, 10:12].set(wall_state_pos)
            init_rand_state_t = init_rand_state_t.at[:, 12:14].set(wall_state_neg)

            subkey, subkey_wsn, subkey_wsp, subkey_xcom, subkey_obs = jax.random.split(subkey, 5)
            wall_state_neg = jax.random.uniform(subkey_wsn, shape=(n//2, 2), minval=-conf.room_size * jnp.ones(2), maxval=-1 * jnp.ones(2))
            wall_state_pos = jax.random.uniform(subkey_wsp, shape=(n//2, 2), minval=1 * jnp.ones(2), maxval=(conf.room_size - 1) * jnp.ones(2) + wall_state_neg)
            xCoM_state = jax.random.uniform(subkey_xcom, shape=(n//2, 2), minval=wall_state_neg, maxval=wall_state_pos)
            obstacle_state = jax.random.uniform(subkey_obs, shape=(n//2, 2), minval=wall_state_neg, maxval=wall_state_pos)
            init_rand_state_t = init_rand_state_t.at[-n//2:, 4:6].set(xCoM_state)
            init_rand_state_t = init_rand_state_t.at[-n//2:, 8:10].set(obstacle_state)
            init_rand_state_t = init_rand_state_t.at[-n//2:, 10:12].set(wall_state_pos)
            init_rand_state_t = init_rand_state_t.at[-n//2:, 12:14].set(wall_state_neg)

            init_rand_state_t = init_rand_state_t.at[:,14].set(jnp.sqrt((init_rand_state_t[:,4] - init_rand_state_t[:,8])**2 + (init_rand_state_t[:,5] - init_rand_state_t[:,9])**2))
            init_rand_state_t = init_rand_state_t.at[:,15].set(jnp.sqrt((init_rand_state_t[:,4])**2 + (init_rand_state_t[:,5])**2))

            init_rand_state_t = init_rand_state_t.at[:, 16:17].set(0)#1.000*jax.random.randint(subkey, shape=(n,1), minval=0, maxval=2))
            init_rand_t = jnp.zeros((n,))

        elif system_id == 'car':
            subkey, subkey_other = jax.random.split(key, 2)
            init_rand_state_t = jax.random.uniform(subkey_other, shape=(n, conf.nb_state), minval=conf.x_init_min, maxval=conf.x_init_max)
            sin = jnp.sqrt(1-jnp.square(init_rand_state_t[:,2]))
            init_rand_state_t = init_rand_state_t.at[:,3].set(sin)
            init_rand_t = jnp.zeros((n,))

        elif system_id == 'ulixarm':

            def sample_area(key, n):
                """n EE points (x, y) uniform in r and theta inside the usable area."""
                k_r, k_th = jax.random.split(key)
                r = jax.random.uniform(k_r, shape=(n, 1), minval=conf.R_MIN, maxval=conf.R_MAX)
                th = jax.random.uniform(k_th, shape=(n, 1), minval=-conf.TH_MAX, maxval=conf.TH_MAX)
                x = r * jnp.cos(th)
                y = r * jnp.sin(th)
                return jnp.concatenate([x, y], axis=1)

            key, k_p = jax.random.split(key)
            p_xy = sample_area(k_p, n)

            Q = jnp.zeros((n, conf.nq)) # Initialize joint configurations resulting from IK
            success = jnp.zeros((n,), dtype=bool) # Initialize success mask

            n_try = 0

            # Sample until all points have a successful IK solution
            while not bool(jnp.all(success)):
                key, k_ik = jax.random.split(key)
                Q_new, success_new = env_TO.ik_on_plane_wrapped(p_xy, k_ik) # Compute IK for all points in p_xy

                Q = jnp.where(success[:, None], Q, Q_new) # Update Q only where success_new is True
                success = success | success_new   # Update success mask

                n_try += 1

                # If the maximum number of tries is reached, resample the points in the usable area
                if n_try % conf.ik_max_tries == 0:
                    key, k_p = jax.random.split(key)
                    p_xy = jnp.where(success[:, None], p_xy, sample_area(k_p, n))

            init_rand_state_t = jnp.concatenate([Q, jnp.zeros((n, 1))], axis=1)            # state = [q, t0 = 0]
            init_rand_t = jnp.zeros((n,))

        else:
            init_rand_state_t = jax.random.uniform(key, shape=(n, conf.nb_state), minval=conf.x_init_min, maxval=conf.x_init_max)
            init_rand_t = jnp.zeros((n,))

        return init_rand_state_t, init_rand_t

    def create_unif_TO_init(n_UICS, key):
        ''' Create n uniformely distributed ICS '''
        # Create uniformly distributed initial conditions (ICS)
        init_rand_state_t, init_rand_t = sample_ICS(n_UICS, key)

        mask_unfeas = jax.vmap(env_TO.check_feasible_wrapped)(init_rand_state_t) != 1

        feasible_init_state = init_rand_state_t[~mask_unfeas]
        feasible_init_t = init_rand_t[~mask_unfeas]

        # Resample if not enough feasible ICS are found
        while feasible_init_state.shape[0] < n_UICS:
            key, subkey = jax.random.split(key)
            init_rand_state_t, init_rand_t = sample_ICS(n_UICS, subkey)

            mask_unfeas = jax.vmap(env_TO.check_feasible_wrapped)(init_rand_state_t) != 1

            feasible_init_state_new = init_rand_state_t[~mask_unfeas]
            feasible_init_t_new = init_rand_t[~mask_unfeas]

            feasible_init_state = jnp.concatenate([feasible_init_state, feasible_init_state_new], axis=0)
            feasible_init_t = jnp.concatenate([feasible_init_t, feasible_init_t_new], axis=0)

        return feasible_init_state[:n_UICS], feasible_init_t[:n_UICS]
    
    @jax.jit
    def evaluate_ics(init_rand_state_t, std_critic_state, actor_state, critic_state):
        """Evaluate initial conditions (ICS) based on critic uncertainty and actor optimality."""
        # Check feasibility of each initial condition
        mask_unfeas = jax.vmap(env_TO.check_feasible_wrapped)(init_rand_state_t) != 1

        # Compute critic uncertainty (C)
        std_values_C = jnp.exp(jax.vmap(lambda x: std_critic.apply(std_critic_state.params, x).squeeze())(init_rand_state_t)) - mask_unfeas*jnp.inf

        # Sort states by s=C
        idx = jnp.argsort(std_values_C)

        return init_rand_state_t[idx]
    
    def create_biased_TO_init(n_BICS, std_critic_state, actor_state, critic_state, key, factor=10):
        """Create biased initial conditions (ICS)"""
        # Sample an overset of random initial conditions
        init_rand_state_t, _ = sample_ICS(n_BICS*factor, key)
        
        # Evaluate and sort them based on s-based metric
        sorted_init_rand_state_t = evaluate_ics(init_rand_state_t, std_critic_state, actor_state, critic_state)

        # Select n_BICS states with highest combined score
        return sorted_init_rand_state_t[-n_BICS:, :], sorted_init_rand_state_t[-n_BICS:, -1]

    # NOTE OLD: one_update_step and run_all_updates_jit stacking the actor params at every step of the scan
    # def one_update_step(carry, step_idx):
    #     (key, actor_state, critic_state, buffer, n_updates) = carry

    #     # Mask: whether this step is active
    #     do_update = step_idx < n_updates

    #     def do_update_fn(carry):
    #         (key, actor_state, critic_state, buffer, n_updates) = carry

    #         key, subkey = jax.random.split(key)

    #         state_b, rtg_b, state_next_b, dVdx_b, d_b, w_b = buffer_sample(buffer, subkey, batch_size=conf.BATCH_SIZE, n_sample=1)

    #         state_b, state_next_b, rtg_b, dVdx_b, d_b = state_b[0], state_next_b[0], rtg_b[0], dVdx_b[0], d_b[0]

    #         critic_state, critic_loss = update_critic( critic_state, state_b, state_next_b, rtg_b, dVdx_b, d_b)

    #         actor_state, actor_loss = update_actor(actor_state, critic_state, state_b)

    #         return (key, actor_state, critic_state, buffer, n_updates), (critic_loss, actor_loss, actor_state.params)

    #     def skip_update_fn(carry):
    #         key, actor_state, critic_state, buffer, n_updates = carry
    #         return carry, (0.0, 0.0, actor_state.params)

    #     new_carry, losses = jax.lax.cond(do_update, do_update_fn, skip_update_fn, carry)

    #     return new_carry, losses

    # @partial(jax.jit, static_argnames=("MAX_UPDATES",))
    # def run_all_updates_jit(
    #     key,
    #     actor_state,
    #     critic_state,
    #     buffer,
    #     n_updates,
    #     MAX_UPDATES,
    # ):
    #     init = (key, actor_state, critic_state, buffer, n_updates)

    #     steps = jnp.arange(MAX_UPDATES)

    #     final_carry, (critic_losses, actor_losses, actor_state_params) = jax.lax.scan(one_update_step, init, steps)

    #     return final_carry, (critic_losses, actor_losses, actor_state_params)


    # NOTE NEW: the actor params are no longer returned by the scan at every step (15000 stacked copies ~ 4 GB of RAM).
    # Only the params at the save steps are stored in the small buffer `saved` (N_SLOTS copies), carried through the scan.
    SAVE_INT = int(conf.save_interval) if conf.save_interval != float('inf') else 10**9    # Save interval (finite value also if saving is disabled)
    N_SLOTS = int(max(conf.UPDATE_LOOPS)) // SAVE_INT + 1                                      # Max number of saves in a single call of run_all_updates_jit

    def one_update_step(carry, step_idx):
        """One update step: sample a minibatch, update critic and actor, and (if CACTO_ALM) update lambda and rho."""

        # NOTE NEW: carry now includes the ALM multipliers and penalty
        (key, actor_state, critic_state, buffer, n_updates, saved, offset, alm_lambda, alm_rho) = carry 

        # Mask: whether this step is active
        do_update = step_idx < n_updates

        def do_update_fn(carry):

            # NOTE NEW: carry now includes the ALM multipliers and penalty
            (key, actor_state, critic_state, buffer, n_updates, saved, offset, alm_lambda, alm_rho) = carry

            key, subkey = jax.random.split(key)

            state_b, rtg_b, state_next_b, dVdx_b, d_b, w_b = buffer_sample(buffer, subkey, batch_size=conf.BATCH_SIZE, n_sample=1)

            state_b, state_next_b, rtg_b, dVdx_b, d_b = state_b[0], state_next_b[0], rtg_b[0], dVdx_b[0], d_b[0]

            critic_state, critic_loss = update_critic( critic_state, state_b, state_next_b, rtg_b, dVdx_b, d_b)

            # NOTE NEW: the actor receives the current lambda and rho and returns the mean violation of the minibatch
            actor_state, actor_loss, g_mean = update_actor(actor_state, critic_state, state_b, alm_lambda, alm_rho)

            if conf.CACTO_ALM:
                # dual update after every minibatch
                alm_lambda = jnp.clip(alm_lambda + alm_eta  * alm_rho * g_mean, 0.0, conf.lambda_max)   # inequalities: lambda >= 0
                max_viol = jnp.max(g_mean)                                                                       # largest (mean) violation
                alm_rho = jnp.where(max_viol > conf.viol_tol, jnp.minimum(conf.rho_growth * alm_rho, conf.rho_max), alm_rho)

            # NOTE NEW: g_mean returned for the log (actor violation during the training)
            return (key, actor_state, critic_state, buffer, n_updates, saved, offset, alm_lambda, alm_rho), (critic_loss, actor_loss, g_mean) # NOTE NEW returnoign alm_lambda and alm_rho in the carry

        def skip_update_fn(carry):
            return carry, (jnp.zeros(3), 0.0, jnp.zeros_like(carry[7]))   # NOTE NEW: critic loss is now [total, value, gradient]; carry[7] = alm_lambda

        new_carry, losses = jax.lax.cond(do_update, do_update_fn, skip_update_fn, carry)
        (key, actor_state, critic_state, buffer, n_updates, saved, offset, alm_lambda, alm_rho) = new_carry # NOTE NEW: returning alm_lambda and alm_rho in the carry

        # Store the actor params only at the save steps (global update index multiple of SAVE_INT)
        is_save = do_update & ((offset + step_idx) % SAVE_INT == 0)
        slot = step_idx // SAVE_INT
        saved = jax.lax.cond(
            is_save,
            lambda sv: jax.tree.map(lambda a, p: a.at[slot].set(p), sv, actor_state.params),
            lambda sv: sv,
            saved,
        )

        # NOTE NEW: return the updated ALM multipliers and penalty
        return (key, actor_state, critic_state, buffer, n_updates, saved, offset, alm_lambda, alm_rho), losses

    @partial(jax.jit, static_argnames=("MAX_UPDATES",))
    def run_all_updates_jit(
        key,
        actor_state,
        critic_state,
        buffer,
        n_updates,
        offset,
        alm_lambda,
        alm_rho,
        MAX_UPDATES,
    ):
        """Run all the updates of one CACTO cycle in a single compiled scan."""
        # Buffer of the actor params to be saved (N_SLOTS copies instead of MAX_UPDATES)
        saved = jax.tree.map(lambda p: jnp.zeros((N_SLOTS,) + p.shape, p.dtype), actor_state.params)

        init = (key, actor_state, critic_state, buffer, n_updates, saved, offset, alm_lambda, alm_rho)

        steps = jnp.arange(MAX_UPDATES)

        final_carry, (critic_losses, actor_losses, g_means) = jax.lax.scan(one_update_step, init, steps)

        key, actor_state, critic_state, buffer, n_updates, saved, _, alm_lambda, alm_rho = final_carry

        # lambda and rho returned so that they persist to the next CACTO cycle
        # NOTE NEW: g_means = mean actor violation of each minibatch (MAX_UPDATES, n_constraints), for the log
        return (key, actor_state, critic_state, buffer, n_updates, alm_lambda, alm_rho), (critic_losses, actor_losses, g_means), saved
    
    # End new code

    


    def one_stdc_update_step(carry, step_idx):
        (key, std_critic_state, critic_state, buffer, n_updates) = carry

        # Mask: whether this step is active
        do_update = step_idx < n_updates

        def do_update_fn(carry):
            (key, std_critic_state, critic_state, buffer, n_updates) = carry

            key, subkey = jax.random.split(key)

            state_b, rtg_b, state_next_b, dVdx_b, d_b, w_b = buffer_sample(buffer, subkey, batch_size=conf.BATCH_SIZE, n_sample=1)

            state_b, state_next_b, rtg_b, dVdx_b, d_b = state_b[0], state_next_b[0], rtg_b[0], dVdx_b[0], d_b[0]

            std_critic_state, std_critic_loss = update_std_critic(std_critic_state, critic_state, state_b, state_next_b, rtg_b, d_b)

            return (key, std_critic_state, critic_state, buffer, n_updates), std_critic_loss

        def skip_update_fn(carry):
            return carry, 0.0

        new_carry, losses = jax.lax.cond(do_update, do_update_fn, skip_update_fn, carry)

        return new_carry, losses


    @partial(jax.jit, static_argnames=("MAX_UPDATES",))
    def run_all_stdc_updates_jit(
        key,
        std_critic_state,
        critic_state,
        buffer,
        n_updates,
        MAX_UPDATES,
    ):
        init = (key, std_critic_state, critic_state, buffer, n_updates)

        # Static loop indices (enable a single compilation)
        steps = jnp.arange(MAX_UPDATES)

        final_carry, losses = jax.lax.scan(one_stdc_update_step, init, steps)

        return final_carry, losses





    ### START TRAINING ###
    if conf.profile:
        import cProfile, pstats

        profiler = cProfile.Profile()
        profiler.enable()

    time_start_init_all = time.time()
    
    # Create random key
    key = jax.random.PRNGKey(seed)  

    # Initialize networks
    actor, critic, std_critic, actor_state, critic_state, std_critic_state = create_networks(conf, seed=seed)  
    save_weights(conf.NNs_path, actor_state.params, N_try, 0)

    # Plot reward function
    if plot_flag:
        plot_fun.plot_traj_from_ICS_jax(jnp.array(conf.init_states_sim), actor.apply, actor_state.params, sub_name=0, steps=conf.NSTEPS, init=0, psd_delta=conf.psd_delta)

    # Initialize step counter
    update_step_counter = 0

    # Initialize Lagrange multipliers and penalty for ALM (if CACTO_ALM is enabled)
    if conf.CACTO_ALM:
        # Initialize Lagrange multipliers and penalty for ALM
        n_constraints = env_TO.constraint_func_wrapped(jnp.zeros(conf.nb_state)).shape[0]
        if HAS_EQ:
            n_constraints += env_TO.eq_band_constraint_func_wrapped(jnp.zeros(conf.nb_state)).shape[0]   # + band of the equalities (actor only)
            
        alm_lambda = jnp.full((n_constraints,), conf.lambda_init)
        alm_eta = jnp.full((n_constraints,), conf.eta_lambda)                  # dual step size of each constraint
        if HAS_EQ:
            n_band = env_TO.eq_band_constraint_func_wrapped(jnp.zeros(conf.nb_state)).shape[0]
            alm_lambda = alm_lambda.at[-n_band:].set(conf.lambda_init_equality)   # the band starts from its own multiplier
            alm_eta = alm_eta.at[-n_band:].set(conf.eta_lambda_equality)          # and has its own dual step size

        alm_rho = jnp.array(conf.rho_init)

    else: 
        # Placeholder values for Lagrange multipliers and penalty (not used if CACTO_ALM is disabled)
        alm_lambda = jnp.zeros((1,))
        alm_rho = jnp.array(0.0)

    # Initialize TO
    start = time.time()
    n_TO_U = conf.EP_UPDATE
    MAX_UPDATES = int(max(conf.UPDATE_LOOPS))

    # Dummy calls to force JIT compilation before the training loop
    jax.block_until_ready(TrOpU.TO_System_Solve(jnp.zeros((n_TO_U, conf.nb_state)), jnp.zeros((n_TO_U, conf.NSTEPS, conf.nb_action)), jnp.ones(n_TO_U), maxiter=conf.maxiter, psd_delta=conf.psd_delta))
    TrOpU.create_TO_ws(jnp.zeros((n_TO_U, conf.nb_state)), actor.apply, actor_state.params, init=update_step_counter)
    if BICS_factor > 0:
        n_TO_B = int(n_TO_U*BICS_factor/conf.quant_maxiter)
        TrOpB.TO_System_Solve(jnp.zeros((n_TO_B, conf.nb_state)), jnp.zeros((n_TO_B, conf.NSTEPS, conf.nb_action)), jnp.ones(n_TO_B), maxiter=conf.maxiter_ws, psd_delta=conf.psd_delta)
        TrOpB.create_TO_ws(jnp.zeros((n_TO_B, conf.nb_state)), actor.apply, actor_state.params, init=1)           
    print(f'Init: TO and warm-start rollout compiled ({time.time()-start:.1f} s)', flush=True)   # NOTE NEW

    # NOTE NEW: progress of the episode, one line per phase (as the original prints: what has just been done and how long it took)
    def print_phase(txt, t0, extra=''):
        """Print the phase just completed, its time from t0 and optional extra info."""
        print(f'  {txt:<24}{time.time()-t0:8.2f} s' + (f'   ({extra})' if extra else ''), flush=True)

    # NOTE NEW: constraint groups and unit for the log (default: a single group with all the actor constraints, no unit)
    log_unit = getattr(env_TO, 'constraint_unit', '')
    log_groups = getattr(env_TO, 'constraint_groups', {'constraints': (0, alm_lambda.shape[0])})

    def group_violation(X):
        """Max violation of each trajectory, per constraint group (n, n_groups). Equalities as [h, -h]: real violation, no band."""
        g = jax.vmap(jax.vmap(env_TO.constraint_func_wrapped))(X)                                           # (n, N+1, n_ineq)
        if HAS_EQ:
            h = jax.vmap(jax.vmap(env_TO.eq_constraint_func_wrapped))(X).reshape(X.shape[0], X.shape[1], -1)   # (n, N+1, n_eq)
            g = jnp.concatenate([g, h, -h], axis=2)                                                         # same order of the actor constraints
        v = jnp.max(jnp.maximum(g, 0.0), axis=1)                                                            # max over the nodes (n, n_constraints)
        return jnp.stack([jnp.max(v[:, a:b], axis=1) for a, b in log_groups.values()], axis=1)

    # NOTE NEW: episode summary, printed at the end of every episode
    def print_episode(sf, viol_TO, viol_ws, cost_TO, nan_TO, critic_losses, actor_losses, g_means, n_updates, alm_lambda, alm_rho):
        """Print the episode summary: TO result, trajectories violating the constraints and training (losses, actor violation, ALM)."""

        print('', flush=True)

        ok = jnp.asarray(sf != 0)                                                                           # solved TO (n_TO,)
        n_TO, n_ok = ok.shape[0], int(ok.sum())

        if not conf.CACTO_ALM:
            print(f'TO:  {n_ok}/{n_TO} solved\n', flush=True)
        else:
            thr = conf.constraints_threshold
            unit, groups = log_unit, log_groups
            names = list(groups.keys())

            # TO: why the failed TO failed (a TO can fail for more than one reason)
            fail_viol = int(jnp.sum(~ok & (jnp.max(viol_TO, axis=1) >= thr)))
            fail_cost = int(jnp.sum(~ok & (cost_TO >= conf.max_cost)))
            fail_nan = int(jnp.sum(~ok & nan_TO))
            print(f'TO:  {n_ok}/{n_TO} solved   (failed: {fail_viol} for constraints, {fail_cost} for cost, {fail_nan} NaN)\n', flush=True)

            # Number of trajectories over the threshold, per group
            w = max(max(len(n) for n in names), 5) + 3                                                      # column width
            print(f'Trajectories violating a constraint (> {thr:g}{" " + unit if unit else ""}):', flush=True)
            print(f'{"":16}' + ''.join(f'{n:>{w}}' for n in names), flush=True)
            for label, v, sel in [('TO solved', viol_TO, ok), ('TO failed', viol_TO, ~ok), ('warm start', viol_ws, jnp.ones_like(ok))]:
                print(f'  {label:14}' + ''.join(f'{int(jnp.sum(sel & (v[:, k] > thr))):>{w}d}' for k in range(len(names))), flush=True)
            print('', flush=True)

        # Training: mean of the first and of the last 10% of the updates (only the first n_updates entries of the scan are real updates)
        if n_updates > 0:
            n_win = max(1, n_updates // 10)
            start_end = lambda l: (jnp.mean(l[:n_win], axis=0), jnp.mean(l[n_updates-n_win:n_updates], axis=0))
            c0, c1 = start_end(critic_losses[:, 0])                                                         # critic_losses: [total, value, gradient]
            a0, a1 = start_end(actor_losses)
            print(f'Training ({n_updates} updates, start -> end):', flush=True)
            print(f'  critic loss        {float(c0):.3g} -> {float(c1):.3g}', flush=True)
            print(f'  actor loss         {float(a0):.3g} -> {float(a1):.3g}', flush=True)

            if conf.CACTO_ALM:
                # Actor violation (one step from the buffer states), max over the constraints of each group
                v0, v1 = start_end(g_means)                                                                 # (n_constraints,)
                labels = list(names)
                if HAS_EQ:
                    # the band of the equalities is the last group
                    labels[-1] += f' (beyond ±{conf.plane_eps:g}{" " + unit if unit else ""})'
                cells = ' | '.join(f'{n} {float(jnp.max(v0[a:b])):.3g} -> {float(jnp.max(v1[a:b])):.3g}' for n, (a, b) in zip(labels, groups.values()))
                print(f'  actor violation    {cells}{"   [" + unit + "]" if unit else ""}', flush=True)

        # Actor ALM: penalty and multipliers, one row per group
        if conf.CACTO_ALM:
            print(f'  ALM       rho {float(alm_rho):.3g}', flush=True)
            wn = max(len(n) for n in names)
            for i, (n, (a, b)) in enumerate(groups.items()):
                head = 'lambda' if i == 0 else ''
                print(f'  {head:10}{n:<{wn}}  ' + ''.join(f'{float(l):7.3g}' for l in alm_lambda[a:b]), flush=True)

    # Start training
    time_start_init = time.time()
    for ep in range(conf.NLOOPS): 
        print(f'\n{"="*20} EPISODE {ep} {"="*20}', flush=True)   # NOTE NEW

        if plot_flag:
            # Plot trajectories with naive warmstart (stabilize controller in conf)
            if ep == 0:
                plot_fun.plot_traj_from_ICS_jax(jnp.array(conf.init_states_sim), actor.apply, actor_state.params, sub_name=0, steps=conf.NSTEPS, init=0, psd_delta=conf.psd_delta) 

        # Create random keys
        key, subkey_create_init, subkey_sample_c, subkey_sample_a, subkey_sample_stdc = jax.random.split(key, 5)
        #NOTE NEW 
        subkey_BICS, subkey_UICS = jax.random.split(subkey_create_init)

        # Create initial states (ICS)
        time_start = time.time()
        if ep > 0 and BICS_factor > 0:
            
            # NOTE: OLD
            # init_rand_state, init_rand_t = create_biased_TO_init(n_TO_B, std_critic_state, actor_state, critic_state, subkey_create_init, factor=10)
            # max_iter = conf.maxiter_ws

            # -------------------------- #
            # NOTE: NEW i do BICS but i addes son random ICS to avoid overfitting and to explore more the state space
            n_TO_BICS = round(n_TO_B * (1- unif_factor))
            n_TO_UICS = n_TO_B - n_TO_BICS

            init_state_BICS, init_BICS_t = create_biased_TO_init(n_TO_BICS, std_critic_state, actor_state, critic_state, subkey_BICS, factor=10)

            init_UICS_state, init_UICS_t = create_unif_TO_init(n_TO_UICS, subkey_UICS)

            init_rand_state = jnp.concatenate([init_state_BICS, init_UICS_state], axis=0)
            init_rand_t = jnp.concatenate([init_BICS_t, init_UICS_t], axis=0)

            max_iter = conf.maxiter_ws

            # -------------------------- # 
        else:
            init_rand_state, init_rand_t = create_unif_TO_init(n_TO_U, subkey_create_init)
            max_iter = conf.maxiter
        if plot_flag:
            # Plot ICS samples
            plot_fun.plot_ICS(jnp.array(init_rand_state), name='ICS_{}'.format(ep))

        # Compute horizon length based on sampled time
        NSTEPS_SH = conf.NSTEPS - jnp.floor(init_rand_t / conf.dt)

        TrOp = TrOpB if (ep > 0 and BICS_factor > 0) else TrOpU

        # Create warmstart for the TO problem
        time_start = time.time()
        X_ws, init_TO_controls, success_init_flag = TrOp.create_TO_ws(init_rand_state, actor.apply, actor_state.params, init=min(1,update_step_counter))   # NOTE NEW: X_ws kept for the log
        jax.block_until_ready(init_TO_controls)                     # NOTE NEW: wait for the result, so that the time is correct
        print_phase('warm start created', time_start)

        # Solve the TO problem
        time_start = time.time()
        TO_states, TO_controls, TO_ee_pos_arr, TO_step_cost, sf, dVdx = TrOp.TO_System_Solve(init_rand_state, init_TO_controls, NSTEPS_SH, maxiter=max_iter, psd_delta=conf.psd_delta)
        jax.block_until_ready(sf)
        print_phase(f'TO solved ({int(jnp.sum(sf != 0))}/{len(sf)})', time_start)

        # NOTE NEW: TO statistics for the log, computed here because postprocess_TO_data deletes TO_states and TO_step_cost (donated buffers)
        if conf.CACTO_ALM:
            viol_TO, viol_ws = group_violation(TO_states), group_violation(X_ws)
        else:
            viol_TO = viol_ws = None                                    # no constraints
        cost_TO = jnp.sum(TO_step_cost, axis=1)
        nan_TO = jnp.any(jnp.isnan(TO_states), axis=(1, 2))
        jax.block_until_ready((viol_TO, viol_ws, cost_TO, nan_TO))     # computed before the postprocess reuses the memory

        # Postprocess TO data
        time_start = time.time()
        state_arr, partial_reward_to_go_arr, state_next_rollout_arr, done_arr, rwrd_arr, RL_ee_pos_arr, dVdx_arr = jax.vmap(TrOp.postprocess_TO_data)(TO_states, TO_step_cost, TO_ee_pos_arr, dVdx)
        jax.block_until_ready(dVdx_arr)
        print_phase('TO data postprocessed', time_start)

        # Filter valid transition (remove unsuccess TO and out of the horizon transitions)
        time_start = time.time()
        success_mask = sf != 0
        indices = jnp.arange(conf.NSTEPS+1)
        valid_mask = indices[None, :] < NSTEPS_SH[:, None]
        mask = success_mask[:, None] & valid_mask
        data = [state_arr[mask].reshape(-1,conf.nb_state), partial_reward_to_go_arr[mask].reshape(-1,1), state_next_rollout_arr[mask].reshape(-1,conf.nb_state), dVdx_arr[mask].reshape(-1,conf.nb_state), done_arr[mask].reshape(-1,1)]
    
        # Update buffer
        buffer = buffer_add(buffer, data)
        jax.block_until_ready(buffer.storage)
        print_phase('data stored in buffer', time_start)

        # Update actor-critic networks
        remaining = conf.NUPDATES - update_step_counter
        n_updates = min(conf.UPDATE_LOOPS[ep], max(remaining, 0))

        t_preup = time.time() 
        if ep > 0:
            offset = update_step_counter
        else:
            offset = 0
        
        # NOTE OLD: run_all_updates_jit returning all the stacked actor params
        # (key, actor_state, critic_state, buffer, _), (critic_losses, actor_losses, actor_state_params) = run_all_updates_jit(key, actor_state, critic_state, buffer, n_updates, MAX_UPDATES=MAX_UPDATES)
        
        # NOTE NEW: run_all_updates_jit takes also the offset and returns only the actor params stored at the save steps
        # I also added the alm_lambda and alm_rho to the carry and return values
        (key, actor_state, critic_state, buffer, _, alm_lambda, alm_rho), (critic_losses, actor_losses, g_means), saved_params = run_all_updates_jit(
            key, actor_state, critic_state, buffer, n_updates, offset, alm_lambda, alm_rho, MAX_UPDATES=MAX_UPDATES)
        update_step_counter += n_updates
        t_ac = time.time() - t_preup
        jax.block_until_ready(alm_rho)
        print_phase('actor-critic updated', t_preup, f'{int(n_updates)} updates, total {int(update_step_counter)}')

        t_s = time.time()
        saved_steps = []                                            # NOTE NEW: update steps of the saved actors (log)
        for s in range(int(n_updates)):
            if (offset+s) % conf.save_interval == 0:
                saved_steps.append(int(offset+s))
                # NOTE OLD: params taken from the stacked array at the step s
                # save_weights(conf.NNs_path, jax.tree.map(lambda x: x[s], actor_state_params), N_try, int(offset+s))
                # NOTE NEW: params taken from the slot of the save buffer corresponding to the step s
                save_weights(conf.NNs_path, jax.tree.map(lambda x: x[s // SAVE_INT], saved_params), N_try, int(offset+s))
                #save_weights(conf.NNs_path,jax.tree_map(lambda x: x[s], actor_state_params), N_try, int(offset+s))
        if saved_steps:
            print_phase('actors saved', t_s, ', '.join(str(k) for k in saved_steps))
        
        # Update std-critic network
        t_stdc = 0 
        if BICS_factor > 0 and update_step_counter < conf.NUPDATES:
            t_s = time.time()
            (key, std_critic_state, critic_state, buffer, _), std_critic_losses = run_all_stdc_updates_jit(key, std_critic_state, critic_state, buffer, n_updates, MAX_UPDATES=MAX_UPDATES)
            t_stdc += time.time()-t_s
            print_phase('std-critic updated', t_s)
    
        if plot_flag:    
            # Plot rollouts and state and control trajectories
            t_s = time.time()

            if system_id == 'ulixarm':
                plot_fun.plot_critic_actor_ulixarm(critic.apply, critic_state.params, actor.apply, actor_state.params, update_step_counter)
                plot_fun.plot_traj_from_ICS_jax(jnp.array(conf.init_states_sim), actor.apply, actor_state.params, sub_name=ep, steps=conf.NSTEPS, maxiter=conf.maxiter, psd_delta=conf.psd_delta)
            else:
                plot_fun.plot_Critic_Value_function(critic.apply, critic_state.params, ep, system_id, name='V')
                plot_fun.plot_traj_from_ICS_jax(jnp.array(conf.init_states_sim), actor.apply, actor_state.params, sub_name=ep, steps=conf.NSTEPS, maxiter=conf.maxiter, psd_delta=conf.psd_delta)
            print_phase('plots saved', t_s)

        # NOTE NEW: total time and episode summary (TO, trajectories violating the constraints, training)
        print(f'  {"episode done":<24}{time.time()-time_start_init:8.0f} s from the start', flush=True)
        print_episode(sf, viol_TO, viol_ws, cost_TO, nan_TO, critic_losses, actor_losses, g_means, int(n_updates), alm_lambda, alm_rho)

        if update_step_counter >= conf.NUPDATES:
            break

    time_end = time.time()
    print('Elapsed time: ', time_end-time_start_init)

    if conf.profile:
        profiler.disable()
        stats = pstats.Stats(profiler).sort_stats('cumtime')
        stats.print_stats()
