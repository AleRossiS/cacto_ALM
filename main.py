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
        print('[init] Evaluation initial states ready (IK on the plane)', flush=True)                         # NOTE NEW: debug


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
        alm_mu: jnp.ndarray,            # Lagrange multipliers of the equalities
        alm_rho: float,                 # AL penalty
        ):
        """Update the actor network parameters."""
        
        # Store current parameters
        actor_state = actor_state.replace(prev_params=actor_state.params)

        # Discrete time update
        tau = actor.apply(actor_state.params, observations) # controls predicted by the actor
        state_next = jax.vmap(env_TO.dynamics_tau_func_wrapped)(observations, tau)
        dcritic_dstate_next = jax.vmap(jax.grad(lambda s: critic.apply(critic_state.params, s).squeeze()))(state_next)[:, None, :]
    
        ddyn_da = jax.vmap(jax.jacrev(env_TO.dynamics_tau_func_wrapped, argnums=1))(observations, tau)/conf.state_norm_arr[:,None]
        
        dcritic_da = (dcritic_dstate_next @ ddyn_da).squeeze()[:, None, :]

        def actor_loss(params):
            # Compute actor loss
            tau = actor.apply(params, observations)
            loss = (dcritic_da @ tau[:, :, None]).squeeze() + jax.vmap(env_TO.cost_tau_func_wrapped)(observations, tau).squeeze()

            g_mean = jnp.zeros_like(alm_lambda)               # placeholders (used if CACTO_ALM / HAS_EQ are off)
            h_mean = jnp.zeros_like(alm_mu)

            if conf.CACTO_ALM:
                # AL terms for the inequalities
                state_next = jax.vmap(env_TO.dynamics_tau_func_wrapped)(observations, tau)
                g = jnp.maximum(0.0, jax.vmap(env_TO.constraint_func_wrapped)(state_next)) # violation

                loss = loss + g @ alm_lambda + 0.5 * alm_rho * jnp.sum(g*g, axis=1) # ALM loss term
                g_mean = jnp.mean(g, axis=0) # mean violation per constraint

                if HAS_EQ:
                    # AL terms for the equalities
                    h = jax.vmap(env_TO.eq_constraint_func_wrapped)(state_next).reshape(observations.shape[0], -1)   # (batch, n_eq)
            
                    loss = loss + h @ alm_mu + 0.5 * alm_rho * jnp.sum(h*h, axis=1)
                    h_mean = jnp.mean(h, axis=0)              # mean (signed) violation per equality

            else:
                g_mean = jnp.zeros_like(alm_lambda) # placeholder for mean violation per constraint (same shape as the multipliers)
 
            return loss.mean(), (g_mean, h_mean) 

        # Compute loss and gradients
        (actor_loss_value, (g_mean, h_mean)), grads = jax.value_and_grad(actor_loss, has_aux=True)(actor_state.params)

        # Apply gradient update
        actor_state = actor_state.apply_gradients(grads=grads)

        return actor_state, actor_loss_value, g_mean, h_mean
    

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
        (key, actor_state, critic_state, buffer, n_updates, saved, offset, alm_lambda, alm_mu, alm_rho) = carry 

        # Mask: whether this step is active
        do_update = step_idx < n_updates

        def do_update_fn(carry):

            # NOTE NEW: carry now includes the ALM multipliers and penalty
            (key, actor_state, critic_state, buffer, n_updates, saved, offset, alm_lambda, alm_mu, alm_rho) = carry

            key, subkey = jax.random.split(key)

            state_b, rtg_b, state_next_b, dVdx_b, d_b, w_b = buffer_sample(buffer, subkey, batch_size=conf.BATCH_SIZE, n_sample=1)

            state_b, state_next_b, rtg_b, dVdx_b, d_b = state_b[0], state_next_b[0], rtg_b[0], dVdx_b[0], d_b[0]

            critic_state, critic_loss = update_critic( critic_state, state_b, state_next_b, rtg_b, dVdx_b, d_b)

            # NOTE NEW: the actor receives the current lambda and rho and returns the mean violation of the minibatch
            actor_state, actor_loss, g_mean, h_mean = update_actor(actor_state, critic_state, state_b, alm_lambda, alm_mu, alm_rho)

            if conf.CACTO_ALM:
                # dual update after every minibatch
                alm_lambda = jnp.clip(alm_lambda + conf.eta_lambda * alm_rho * g_mean, 0.0, conf.lambda_max)   # inequalities: lambda >= 0
                alm_mu = jnp.clip(alm_mu + conf.eta_lambda * alm_rho * h_mean, -conf.lambda_max, conf.lambda_max)  # equalities: free sign (clip between -lambda_max and lambda_max)
                max_viol = jnp.maximum(jnp.max(g_mean), jnp.max(jnp.abs(h_mean)))                              # largest violation
                alm_rho = jnp.where(max_viol > conf.viol_tol, jnp.minimum(conf.rho_growth * alm_rho, conf.rho_max), alm_rho)

            return (key, actor_state, critic_state, buffer, n_updates, saved, offset,alm_lambda, alm_mu, alm_rho), (critic_loss, actor_loss) # NOTE NEW returnoign alm_lambda and alm_rho in the carry

        def skip_update_fn(carry):
            return carry, (jnp.zeros(3), 0.0)   # NOTE NEW: critic loss is now [total, value, gradient]

        new_carry, losses = jax.lax.cond(do_update, do_update_fn, skip_update_fn, carry)
        (key, actor_state, critic_state, buffer, n_updates, saved, offset, alm_lambda, alm_mu, alm_rho) = new_carry # NOTE NEW: returning alm_lambda and alm_rho in the carry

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
        return (key, actor_state, critic_state, buffer, n_updates, saved, offset, alm_lambda, alm_mu, alm_rho), losses

    @partial(jax.jit, static_argnames=("MAX_UPDATES",))
    def run_all_updates_jit(
        key,
        actor_state,
        critic_state,
        buffer,
        n_updates,
        offset,
        alm_lambda,        
        alm_mu,
        alm_rho,           
        MAX_UPDATES,
    ):
        """Run all the updates of one CACTO cycle in a single compiled scan."""
        # Buffer of the actor params to be saved (N_SLOTS copies instead of MAX_UPDATES)
        saved = jax.tree.map(lambda p: jnp.zeros((N_SLOTS,) + p.shape, p.dtype), actor_state.params)

        init = (key, actor_state, critic_state, buffer, n_updates, saved, offset, alm_lambda, alm_mu, alm_rho)

        steps = jnp.arange(MAX_UPDATES)

        final_carry, (critic_losses, actor_losses) = jax.lax.scan(one_update_step, init, steps)

        key, actor_state, critic_state, buffer, n_updates, saved, _, alm_lambda, alm_mu, alm_rho = final_carry 

        # lambda and rho returned so that they persist to the next CACTO cycle
        return (key, actor_state, critic_state, buffer, n_updates, alm_lambda, alm_mu, alm_rho), (critic_losses, actor_losses), saved
    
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
    print(f'[init] Networks created ({time.time()-time_start_init_all:.1f} s from start)', flush=True)   # NOTE NEW: debug

    # Plot reward function
    if plot_flag:
        plot_fun.plot_traj_from_ICS_jax(jnp.array(conf.init_states_sim), actor.apply, actor_state.params, sub_name=0, steps=conf.NSTEPS, init=0, psd_delta=conf.psd_delta)

    # Initialize step counter
    update_step_counter = 0

    # Initialize Lagrange multipliers and penalty for ALM (if CACTO_ALM is enabled)
    if conf.CACTO_ALM:
        # Initialize Lagrange multipliers and penalty for ALM
        n_constraints = env_TO.constraint_func_wrapped(jnp.zeros(conf.nb_state)).shape[0] 
        alm_lambda = jnp.full((n_constraints,), conf.lambda_init)
        alm_rho = jnp.array(conf.rho_init)

    else: 
        # Placeholder values for Lagrange multipliers and penalty (not used if CACTO_ALM is disabled)
        alm_lambda = jnp.zeros((1,))
        alm_rho = jnp.array(0.0)

    # ALM case with equality constraints: initialize Lagrange multipliers for equalities
    if conf.CACTO_ALM and HAS_EQ:
        n_eq = jnp.atleast_1d(env_TO.eq_constraint_func_wrapped(jnp.zeros(conf.nb_state))).shape[0]
        alm_mu = jnp.full((n_eq,), conf.mu_init)
    else:
        alm_mu = jnp.zeros((1,))

    # Initialize TO
    start = time.time()
    n_TO_U = conf.EP_UPDATE
    MAX_UPDATES = int(max(conf.UPDATE_LOOPS))

    # Dummy calls to force JIT compilation before the training loop
    print('[init] Compiling the TO (uniform sampling)...', flush=True)                                # NOTE NEW: debug
    jax.block_until_ready(TrOpU.TO_System_Solve(jnp.zeros((n_TO_U, conf.nb_state)), jnp.zeros((n_TO_U, conf.NSTEPS, conf.nb_action)), jnp.ones(n_TO_U), maxiter=conf.maxiter, psd_delta=conf.psd_delta))
    t_TO_comp = time.time() - start
    print(f'[init] TO compiled and run once: {t_TO_comp:.1f} s', flush=True)                           # NOTE NEW: debug
    TrOpU.create_TO_ws(jnp.zeros((n_TO_U, conf.nb_state)), actor.apply, actor_state.params, init=update_step_counter)
    print(f'[init] Warm-start rollout compiled: {time.time()-start-t_TO_comp:.1f} s', flush=True)       # NOTE NEW: debug
    if BICS_factor > 0:
        n_TO_B = int(n_TO_U*BICS_factor/conf.quant_maxiter)
        TrOpB.TO_System_Solve(jnp.zeros((n_TO_B, conf.nb_state)), jnp.zeros((n_TO_B, conf.NSTEPS, conf.nb_action)), jnp.ones(n_TO_B), maxiter=conf.maxiter_ws, psd_delta=conf.psd_delta)
        TrOpB.create_TO_ws(jnp.zeros((n_TO_B, conf.nb_state)), actor.apply, actor_state.params, init=1)           
    print('Elapsed time TO init: ', time.time()-start)

    # Start training
    time_start_init = time.time()
    for ep in range(conf.NLOOPS): 
        print('#### EPISODE {} ####'.format(ep))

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
        X_ws, init_TO_controls, success_init_flag = TrOp.create_TO_ws(init_rand_state, actor.apply, actor_state.params, init=min(1,update_step_counter))   # NOTE NEW: X_ws kept for the debug print
        print('Create init TO : ', time.time()-time_start)

        # Solve the TO problem
        time_start = time.time()
        TO_states, TO_controls, TO_ee_pos_arr, TO_step_cost, sf, dVdx = TrOp.TO_System_Solve(init_rand_state, init_TO_controls, NSTEPS_SH, maxiter=max_iter, psd_delta=conf.psd_delta)
        print('Solve TO ({:.1f}) : '.format(sum(sf != 0)), time.time()-time_start)

        # NOTE NEW: debug - why the TO fail (cost, constraint violation, NaN) and how much the warm start violates
        if conf.CACTO_ALM:
            def max_violation(X):
                """Max constraint violation of each trajectory (n,): inequalities max(0, g) and |h| of the plane."""
                g = jax.vmap(jax.vmap(env_TO.constraint_func_wrapped))(X)                                  # (n, N+1, n_ineq)
                viol = jnp.max(jnp.maximum(g, 0.0), axis=(1, 2))
                if HAS_EQ:
                    h = jax.vmap(jax.vmap(env_TO.eq_constraint_func_wrapped))(X)                           # (n, N+1)
                    viol = jnp.maximum(viol, jnp.max(jnp.abs(h.reshape(h.shape[0], -1)), axis=1))
                return viol

            def stats(v):
                """'median .. | max ..' of a vector (NaN ignored)."""
                return f'median {float(jnp.nanmedian(v)):<9.3g} max {float(jnp.nanmax(v)):.3g}'

            n_TO = len(sf)
            thr = conf.constraints_threshold
            tot_cost = jnp.sum(TO_step_cost, axis=1)
            viol_TO, viol_ws = max_violation(TO_states), max_violation(X_ws)
            n_nan = int(jnp.sum(jnp.any(jnp.isnan(TO_states), axis=(1, 2))))
            print(f'  [TO] solved {int(jnp.sum(sf != 0))}/{n_TO}  (cost < max_cost: {int(jnp.sum(tot_cost < conf.max_cost))} | '
                  f'viol < {thr:g}: {int(jnp.sum(viol_TO < thr))} | NaN: {n_nan})', flush=True)
            print(f'       cost                   {stats(tot_cost)}', flush=True)
            unit = ' [mm]' if system_id == 'ulixarm' else ''                                               # NOTE NEW: ulixarm constraints are in mm
            print(f'       max viol{unit:5}, TO      {stats(viol_TO)}', flush=True)
            print(f'       max viol{unit:5}, warm st.{stats(viol_ws)}', flush=True)

            # NOTE NEW: debug ulixarm - joint velocities of the successful TO and violation per constraint group (failed TO and warm start)
            if system_id == 'ulixarm':
                def row(v):
                    """Vector printed as fixed-width columns."""
                    return ' '.join(f'{float(a):6.2f}' for a in v)

                ok = jnp.asarray(sf != 0)
                if ok.any():
                    u_abs = jnp.abs(jnp.asarray(TO_controls)[ok])                                          # (n_ok, N, nu)
                    print(f'  [|u| of the solved TO, rad/s]    joints:  ' + ' '.join(f'{f"q{j+1}":>6}' for j in range(conf.nq)), flush=True)
                    print(f'       max                                {row(u_abs.max(axis=(0, 1)))}', flush=True)
                    print(f'       95th percentile                    {row(jnp.percentile(u_abs, 95, axis=(0, 1)))}', flush=True)
                    print(f'       u_max                              {row(conf.u_max)}', flush=True)

                def group_violation(X):
                    """Max violation of each trajectory, per constraint group: dict name -> (n,)."""
                    g = jnp.maximum(jax.vmap(jax.vmap(env_TO.constraint_func_wrapped))(X), 0.0)           # (n, N+1, 15)
                    h = jnp.abs(jax.vmap(jax.vmap(env_TO.eq_constraint_func_wrapped))(X))                # (n, N+1)
                    return {'obstacles': g[:, :, 0:3].max(axis=(1, 2)), 'wrist': g[:, :, 3:5].max(axis=(1, 2)),
                            'joints': g[:, :, 5:].max(axis=(1, 2)), 'plane': h.max(axis=1)}

                if (~ok).any():
                    gv_TO, gv_ws = group_violation(TO_states), group_violation(X_ws)
                    names = list(gv_TO.keys())
                    print(f'  [violation per group]  cell = n. trajectories over {thr:g} mm / median of the max violation [mm]', flush=True)
                    print(f'       {"":24}' + ''.join(f'{n:>18}' for n in names), flush=True)
                    for label, gv, sel in [(f'failed TO ({int((~ok).sum())})', gv_TO, ~ok),
                                           (f'warm start, failed TO', gv_ws, ~ok),
                                           (f'warm start, all ({n_TO})', gv_ws, jnp.ones_like(ok))]:
                        cells = ''.join(f'{f"{int(jnp.sum(gv[n][sel] > thr))} / {float(jnp.median(gv[n][sel])):.3g}":>18}' for n in names)
                        print(f'       {label:24}' + cells, flush=True)

                # NOTE NEW: debug ulixarm - can the solved TO cross an obstacle between two nodes? (constraints checked only at the nodes)
                if ok.any():
                    P_ee = jax.vmap(jax.vmap(env_TO.p_ee_jax_wrapped))(jnp.asarray(TO_states)[ok])               # EE positions (n_ok, N+1, 3)
                    seg_valid = jnp.arange(P_ee.shape[1] - 1)[None, :] < (jnp.asarray(NSTEPS_SH)[ok][:, None] - 1)  # segments inside the horizon
                    step = jnp.linalg.norm(P_ee[:, 1:, :2] - P_ee[:, :-1, :2], axis=2)                          # EE step on the plane (n_ok, N)
                    s_int = jnp.linspace(0.0, 1.0, 11)[1:-1]                                                    # 9 points inside each segment
                    pts = P_ee[:, :-1, None, :] + s_int[None, None, :, None] * (P_ee[:, 1:, None, :] - P_ee[:, :-1, None, :])   # (n_ok, N, 9, 3)
                    ell = jax.vmap(jax.vmap(jax.vmap(env_TO.ellipses_jax)))(pts)                                # (n_ok, N, 9, 3), < 1 inside
                    ell_min = jnp.where(seg_valid, jnp.min(ell, axis=(2, 3)), jnp.inf)                         # deepest point of each segment
                    step_v = jnp.where(seg_valid, step, 0.0)
                    print(f'  [obstacle crossing, solved TO]  EE step on the plane [cm]: max {100*float(jnp.max(step_v)):.2f} | '
                          f'95th perc {100*float(jnp.percentile(step_v[seg_valid], 95)):.2f}', flush=True)
                    # points checked along each straight segment between two nodes (EE path approximated as linear between the nodes)
                    # a chord along a convex border is slightly inside -> two levels: inside (ellipse value < 0.9) and deep inside (< 0.5)
                    for lev, txt in [(0.9, 'inside (ellipse value < 0.9)'), (0.5, 'deep inside (< 0.5)')]:
                        seg_in = ell_min < lev
                        print(f'       TO with a segment {txt:30}: {int(jnp.sum(jnp.any(seg_in, axis=1)))}/{int(ok.sum())} '
                              f'(segments: {int(jnp.sum(seg_in))})', flush=True)

        # Postprocess TO data
        time_start = time.time()
        state_arr, partial_reward_to_go_arr, state_next_rollout_arr, done_arr, rwrd_arr, RL_ee_pos_arr, dVdx_arr = jax.vmap(TrOp.postprocess_TO_data)(TO_states, TO_step_cost, TO_ee_pos_arr, dVdx)
        print('Postprocess TO : ', time.time()-time_start)

        # Filter valid transition (remove unsuccess TO and out of the horizon transitions)
        time_start = time.time()
        success_mask = sf != 0
        indices = jnp.arange(conf.NSTEPS+1)
        valid_mask = indices[None, :] < NSTEPS_SH[:, None]
        mask = success_mask[:, None] & valid_mask
        data = [state_arr[mask].reshape(-1,conf.nb_state), partial_reward_to_go_arr[mask].reshape(-1,1), state_next_rollout_arr[mask].reshape(-1,conf.nb_state), dVdx_arr[mask].reshape(-1,conf.nb_state), done_arr[mask].reshape(-1,1)]
    
        # Update buffer
        buffer = buffer_add(buffer, data)
        print('Store data     : ', time.time()-time_start)

        # NOTE NEW: debug - Sobolev targets of the critic (dV/dx of the TO) added to the buffer in this episode
        if data[3].shape[0] > 0:
            dV_abs = jnp.abs(data[3][:, :conf.nb_state-1])                                                    # |dV/dq| (n_transitions, nq)
            fmt_dv = lambda v: ' '.join(f'{float(a):9.3g}' for a in v)
            print(f'  [dV/dx targets]  {dV_abs.shape[0]} transitions   joints: ' + ' '.join(f'{f"q{j+1}":>9}' for j in range(conf.nb_state-1)), flush=True)
            print(f'       median |dV/dq|                         {fmt_dv(jnp.median(dV_abs, axis=0))}', flush=True)
            print(f'       99th perc |dV/dq|                      {fmt_dv(jnp.percentile(dV_abs, 99, axis=0))}', flush=True)
            print(f'       max |dV/dq|                            {fmt_dv(jnp.max(dV_abs, axis=0))}', flush=True)

            # NOTE NEW: debug ulixarm - which constraint is active where the targets are huge (AL penalty term (mu + rho*g)*grad(g) in the co-state)
            if conf.CACTO_ALM and system_id == 'ulixarm':
                big_thr, act_thr = 1e3, -2.0                                                                  # act_thr [mm]: group active within 2 mm of the border
                big = jnp.max(dV_abs, axis=1) > big_thr                                                       # huge target (n_transitions,)
                g_tr = jax.vmap(env_TO.constraint_func_wrapped)(data[0])                                      # inequalities at the stored states (n, 15)
                h_tr = jnp.abs(jax.vmap(env_TO.eq_constraint_func_wrapped)(data[0])).reshape(-1)              # |plane residual| (n,) [mm]
                act = {'obstacles': jnp.any(g_tr[:, 0:3] > act_thr, axis=1), 'wrist': jnp.any(g_tr[:, 3:5] > act_thr, axis=1),
                       'joints': jnp.any(g_tr[:, 5:] > act_thr, axis=1)}                                      # group active or almost active
                act['no ineq.'] = ~(act['obstacles'] | act['wrist'] | act['joints'])                          # only the plane can give the huge term
                print(f'  [huge dV/dx targets]  |dV/dq| > {big_thr:g}: {int(big.sum())}/{big.shape[0]} transitions   '
                      f'cell = % of transitions with the group active (g > {act_thr:g} mm)', flush=True)
                print(f'       {"":20}' + ''.join(f'{n:>11}' for n in act) + f'{"median |h| [mm]":>17}', flush=True)
                for label, sel in [('huge targets', big), ('other targets', ~big)]:
                    if sel.any():
                        cells = ''.join(f'{100*float(jnp.mean(a[sel])):>10.0f}%' for a in act.values())
                        print(f'       {label:20}' + cells + f'{float(jnp.median(h_tr[sel])):>17.3g}', flush=True)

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
        # I also added the alm_lambda, alm_mu and alm_rho to the carry and return values
        (key, actor_state, critic_state, buffer, _, alm_lambda, alm_mu, alm_rho), (critic_losses, actor_losses), saved_params = run_all_updates_jit(
            key, actor_state, critic_state, buffer, n_updates, offset, alm_lambda, alm_mu, alm_rho, MAX_UPDATES=MAX_UPDATES)
        update_step_counter += n_updates
        t_ac = time.time() - t_preup

        # NOTE NEW: debug - critic and actor losses of this cycle (only the first n_updates entries of the scan are real updates)
        if n_updates > 0:
            n_win = max(1, int(n_updates) // 10)                                                             # window: 10% of the updates
            c_l, a_l = critic_losses[:int(n_updates)], actor_losses[:int(n_updates)]          # c_l: (n_updates, 3) = [total, value, gradient]
            line = lambda l: f'{float(jnp.mean(l[:n_win])):10.4g} -> {float(jnp.mean(l[-n_win:])):10.4g}   ({float(l[-1]):.4g})'
            print(f'  [losses]  {int(n_updates)} updates   mean of the first 10% -> mean of the last 10% (last value)', flush=True)
            print(f'       critic total          {line(c_l[:, 0])}', flush=True)
            print(f'         value term (no w_S) {line(c_l[:, 1])}', flush=True)
            print(f'         gradient term       {line(c_l[:, 2])}', flush=True)
            print(f'       actor                 {line(a_l)}', flush=True)

            # NOTE NEW: debug - V labels of the critic on the whole buffer, after this cycle's updates
            # label = partial cost-to-go (TD(N)) + (1 - done) * V_target(x_next), as in update_critic
            ns_b, n_buf = conf.nb_state, int(buffer.size)
            s_buf = buffer.storage[:n_buf]
            rtg_buf, done_buf = s_buf[:, ns_b], s_buf[:, 3*ns_b+1]
            boot_buf = (1 - done_buf) * critic.apply(critic_state.target_params, s_buf[:, ns_b+1:2*ns_b+1]).reshape(-1)
            lab_buf = rtg_buf + boot_buf
            err_buf = (critic.apply(critic_state.params, s_buf[:, :ns_b]).reshape(-1) - lab_buf)**2           # value error per transition
            fmt_l = lambda v: f'median {float(jnp.median(v)):8.3g} | 99th perc {float(jnp.percentile(v, 99)):8.3g} | max {float(jnp.max(v)):8.3g}'
            print(f'  [V labels]  {n_buf} transitions in the buffer (label = cost-to-go TD(N) + (1-done)*V_target(x_next))', flush=True)
            print(f'       label               {fmt_l(lab_buf)}', flush=True)
            print(f'       cost-to-go part     {fmt_l(rtg_buf)}', flush=True)
            print(f'       bootstrap part      {fmt_l(boot_buf)}   (done: {100*float(jnp.mean(done_buf)):.0f}%)', flush=True)
            for thr in (50, 100, 500):
                big_l = lab_buf > thr
                print(f'       label > {thr:<4}        {int(big_l.sum()):6d} transitions | share of the value error: '
                      f'{100*float(jnp.sum(jnp.where(big_l, err_buf, 0)) / jnp.maximum(jnp.sum(err_buf), 1e-12)):5.1f}%', flush=True)

        if conf.CACTO_ALM:
            # NOTE NEW: multipliers and penalty of the actor AL terms
            fmt = lambda v: ' '.join(f'{float(a):7.2f}' for a in jnp.ravel(v))
            print(f'  [actor ALM] rho {float(alm_rho):.2f}' + (f' | mu (plane) {fmt(alm_mu).strip()}' if HAS_EQ else ''), flush=True)
            if system_id == 'ulixarm':
                nq = conf.nq
                print(f'       lambda obstacles      {fmt(alm_lambda[0:3])}', flush=True)
                print(f'       lambda wrist j4, j5   {fmt(alm_lambda[3:5])}', flush=True)
                print(f'       lambda q_min q1..q{nq}   {fmt(alm_lambda[5:5+nq])}', flush=True)
                print(f'       lambda q_max q1..q{nq}   {fmt(alm_lambda[5+nq:5+2*nq])}', flush=True)
            else:
                print(f'       lambda   {fmt(alm_lambda)}', flush=True)

        t_s = time.time()
        for s in range(int(n_updates)):
            if (offset+s) % conf.save_interval == 0:
                print((offset+s), " : ", t_preup - time_start_init + s*t_ac/n_updates)
                # NOTE OLD: params taken from the stacked array at the step s
                # save_weights(conf.NNs_path, jax.tree.map(lambda x: x[s], actor_state_params), N_try, int(offset+s))
                # NOTE NEW: params taken from the slot of the save buffer corresponding to the step s
                save_weights(conf.NNs_path, jax.tree.map(lambda x: x[s // SAVE_INT], saved_params), N_try, int(offset+s))
                #save_weights(conf.NNs_path,jax.tree_map(lambda x: x[s], actor_state_params), N_try, int(offset+s))
        print('Saving time    : ', time.time()-t_s)
        
        # Update std-critic network
        t_stdc = 0 
        if BICS_factor > 0 and update_step_counter < conf.NUPDATES:
            t_s = time.time()
            (key, std_critic_state, critic_state, buffer, _), std_critic_losses = run_all_stdc_updates_jit(key, std_critic_state, critic_state, buffer, n_updates, MAX_UPDATES=MAX_UPDATES)
            t_stdc += time.time()-t_s
        
        print(ep, 'TO problem solved: {}'.format(jnp.sum(success_mask)), 'ActorCritic time: {:3f} '.format(t_ac), 'STDCritic time: {:3f}'.format(t_stdc))
    
        if plot_flag:    
            # Plot rollouts and state and control trajectories
            print("System: {} - N_try = {}".format(system_id, N_try))

            if system_id == 'ulixarm':
                plot_fun.plot_critic_actor_ulixarm(critic.apply, critic_state.params, actor.apply, actor_state.params, update_step_counter)
                plot_fun.plot_traj_from_ICS_jax(jnp.array(conf.init_states_sim), actor.apply, actor_state.params, sub_name=ep, steps=conf.NSTEPS, maxiter=conf.maxiter, psd_delta=conf.psd_delta)
            else:
                plot_fun.plot_Critic_Value_function(critic.apply, critic_state.params, ep, system_id, name='V')
                plot_fun.plot_traj_from_ICS_jax(jnp.array(conf.init_states_sim), actor.apply, actor_state.params, sub_name=ep, steps=conf.NSTEPS, maxiter=conf.maxiter, psd_delta=conf.psd_delta)

        if update_step_counter >= conf.NUPDATES:
            break

    time_end = time.time()
    print('Elapsed time: ', time_end-time_start_init)
    print('Elapsed time all: ', time_end-time_start_init_all)

    if conf.profile:
        profiler.disable()
        stats = pstats.Stats(profiler).sort_stats('cumtime')
        stats.print_stats()
