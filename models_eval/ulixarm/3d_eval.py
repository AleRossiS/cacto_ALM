import os
import sys
import re 
import argparse

# --- Arguments ---
parser = argparse.ArgumentParser()
parser.add_argument('--test-n', type=int, required=True, help='N_try of the training run')
parser.add_argument('--update', type=str, default=None, help='actor checkpoint (default: the last saved one)')
parser.add_argument('--gpu', type=str, default='', help="GPU index ('' = CPU)")
parser.add_argument('--mode', choices=['to','ws'], default='to', help="to: TO warm-started by the actor | ws: actor rollout only (no TO)")
args = parser.parse_args()

# Environment variables
os.environ['CUDA_VISIBLE_DEVICES'] = ''  #args.gpu                       # '' = CPU, '1' = GPU 1
os.environ['XLA_PYTHON_CLIENT_PREALLOCATE'] = 'false'
os.environ.setdefault('JAX_DEFAULT_MATMUL_PRECISION', 'highest')

# --- Path ---
EVAL_DIR = os.path.dirname(os.path.abspath(__file__))                # models_eval/ulixarm (for saving the outputs)
CACTO_ROOT = os.path.abspath(os.path.join(EVAL_DIR, '..', '..'))     # cacto_ALM folder

if CACTO_ROOT not in sys.path:
    sys.path.insert(0, CACTO_ROOT) 

os.chdir(CACTO_ROOT)                                                 # conf_ulixarm uses paths relative to the cwd (URDF, Results)

import pickle
import numpy as np
import jax
import jax.numpy as jnp
import pinocchio as pin
import matplotlib.pyplot as plt

import meshcat.geometry as g
import meshcat.transformations as tf
import meshcat.animation as ma
from pinocchio.visualize import MeshcatVisualizer
from matplotlib.patches import Ellipse, Wedge

import conf_ulixarm as conf
from environment_TO import UlixArm_CAMS
from TO import TO_JAX
from NN_jax import ActorMLP

jax.config.update("jax_enable_x64", False)


# --- Actor ---
nn_dir = os.path.join(conf.NNs_path, 'N_try_{}'.format(args.test_n))

if args.update is None:
    # Load the last saved actor
    saved = [int(m.group(1)) for f in os.listdir(nn_dir) if (m := re.fullmatch(r'actor_(\d+)\.pkl', f))]
    args.update = str(max(saved))

with open(os.path.join(nn_dir, 'actor_{}.pkl'.format(args.update)), 'rb') as f:
    actor_params = pickle.load(f)

actor = ActorMLP(conf)      # network structure

# --- Environment ---
env = UlixArm_CAMS('running_model', conf)       # FK, dynamics, cost, constraints, IK
TrOp = TO_JAX(env, conf)                        # warm start rollout + constrained iLQR
key = jax.random.PRNGKey(0)                     # random key of the IK (noise on the start posture)

def solve_ocp(p_xy):
    """
    One OCP from the EE position p_xy = [x, y] on the plane.
    args.mode = 'to': actor warm start + constrained iLQR | 'ws': actor rollout only.
    Returns a dict with the trajectory, or None if the IK fails.
    """

    global key

    # 1. IK on the plane: initial joints pos. with the EE in (x, y, z0) and the wrist above the limit
    for _ in range(conf.ik_max_tries):
        key, k = jax.random.split(key)
        Q, succ = env.ik_on_plane_wrapped(jnp.array([p_xy]), k)    # batch of 1 point: Q (1, nq), succ (1,)
        if bool(succ[0]):
            break                                                   # IK found: exit the loop
    else:                                                           # loop ended without break: all the tries failed
        print('IK failed for p_xy = {}'.format(p_xy))
        return None     # IK failed

    x0 = jnp.append(Q[0], 0.0).reshape(1, -1)       # initial state [q, t = 0], shape (1, nb_state)

    # 2. Actor rollout (warm start)
    X_ws, U_ws, _ = TrOp.create_TO_ws(x0, actor.apply, actor_params, init=1)
    cost_ws = float(jnp.sum(jax.vmap(env.cost_tau_func_wrapped)(X_ws[0, :-1], U_ws[0])))   # same running cost of the TO

    #3.a Actor Only -> rollout = traj
    if args.mode == 'ws':
        X, U = X_ws, U_ws
        cost = cost_ws
        success = None                                                                # no TO -> no success flag
    
    # 3b. TO: constrained iLQR warm-started with the actor controls
    else:
        X, U, _, cost_arr, succ, _ = TrOp.TO_System_Solve(
            x0, U_ws, conf.NSTEPS * jnp.ones(1), maxiter=conf.maxiter, psd_delta=conf.psd_delta)
        cost = float(jnp.sum(cost_arr[0]))
        success = bool(succ[0])

    return dict(X=np.array(X[0]),                                           # (NSTEPS+1, nb_state)
                U=np.array(U[0]),                                           # (NSTEPS, na)
                X_ws=np.array(X_ws[0]) if args.mode == 'to' else None,      # actor warm start (only to compare with the TO)
                U_ws=np.array(U_ws[0]) if args.mode == 'to' else None,
                cost=cost,
                cost_ws=cost_ws,                                            # cost of the actor rollout (= cost in mode 'ws')
                success=success,
                p0=np.array(p_xy))                                          # initial EE position (x, y)

# --- Constraint quantities along a trajectory ---
ineq_v = jax.jit(jax.vmap(env.constraint_func_wrapped))     # (n, 15) [mm]: 3 obstacles, 2 wrist, 5 q_min, 5 q_max
fk_v = jax.jit(jax.vmap(env.fk))                            # p_ee (n, 3), z_wrist (n, 2) [m]

def traj_quantities(X):
    """At the nodes of X: obstacle violation [mm] (positive part, 0 = satisfied), EE and wrist heights [m]."""
    g = np.array(ineq_v(jnp.array(X)))
    p_ee, z_wrist = fk_v(jnp.array(X))
    return dict(obs=np.maximum(g[:, 0:3], 0.0),       # (N+1, 3)
                z_wrist=np.array(z_wrist),            # (N+1, 2)
                z_ee=np.array(p_ee[:, 2]))            # (N+1,)


# --- Plotting ---
LAB = 'TO' if args.mode == 'to' else 'actor rollout'       # label of the solid lines

def fig_title(what):
    """Title: what is plotted and which trajectory (TO + dashed warm start, or actor rollout only)."""
    if args.mode == 'to':
        return f'{what}: TO solution (solid) and actor warm start (dashed)'
    return f'{what}: actor rollout (no TO)'

def plot_traj(r):
    """Four figures: joints with limits, controls with bounds, obstacle violations, wrist and EE heights. Warm start dashed (mode 'to')."""
    X, U = r['X'], r['U']
    ws = r['X_ws'] is not None                          # True only in mode 'to'
    t = np.arange(X.shape[0]) * conf.dt                 # node times (N+1,), also the edges of the control steps
    thr = conf.constraints_threshold                    # TO tolerance [mm]

    # Fig. 1: joints with the two bands (light: margin of the TO, dark: beyond the URDF limit)
    fig, axs = plt.subplots(conf.nq, 1, sharex=True, figsize=(10, 11))
    for i, ax in enumerate(axs):
        lo, hi, m = conf.q_min[i], conf.q_max[i], conf.q_margin
        ax.axhspan(lo - 10, lo, color='0.6', label='beyond the URDF joint limit')
        ax.axhspan(lo, lo + m, color='0.85', label=f'TO margin ({m} rad inside the URDF limit)')
        ax.axhspan(hi - m, hi, color='0.85')
        ax.axhspan(hi, hi + 10, color='0.6')
        ax.plot(t, X[:, i], 'C0', label=LAB)
        if ws:
            ax.plot(t, r['X_ws'][:, i], 'C0--', alpha=0.6, label='actor warm start')
        pad = 0.1 * (hi - lo)
        ax.set_ylim(min(lo - pad, X[:, i].min()), max(hi + pad, X[:, i].max()))
        ax.set_ylabel(f'q{i+1} [rad]')
    axs[-1].set_xlabel('t [s]')
    handles, labels = axs[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=len(labels), fontsize=9, frameon=False)
    fig.suptitle(fig_title('Joint positions'))
    fig.tight_layout(rect=[0, 0.03, 1, 1])

    # Fig. 2: controls (constant in each interval -> stairs) with the bound u_max
    fig, axs = plt.subplots(conf.nq, 1, sharex=True, figsize=(10, 11))
    for i, ax in enumerate(axs):
        um = conf.u_max[i]
        ax.axhspan(um, um + 1e3, color='0.6', label=f'beyond the control bound u_max = {um:g} rad/s')
        ax.axhspan(-um - 1e3, -um, color='0.6')
        ax.stairs(U[:, i], t, color='C1', label=LAB)
        if ws:
            ax.stairs(r['U_ws'][:, i], t, color='C1', linestyle='--', alpha=0.6, label='actor warm start')
        lim = 1.2 * max(um, np.abs(U[:, i]).max())
        ax.set_ylim(-lim, lim)
        ax.set_ylabel(f'u{i+1} [rad/s]')
    axs[-1].set_xlabel('t [s]')
    handles, labels = axs[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=len(labels), fontsize=9, frameon=False)
    fig.suptitle(fig_title('Controls (joint velocities)'))
    fig.tight_layout(rect=[0, 0.03, 1, 1])

    qs = traj_quantities(X)
    qs_ws = traj_quantities(r['X_ws']) if ws else None

    # Fig. 3: obstacles (violation = EE penetration, one color per ellipse)
    fig, ax = plt.subplots(1, 1, figsize=(10, 5))
    for j in range(3):
        ax.plot(t, qs['obs'][:, j], f'C{j}', label=f'ellipse {j+1}')
        if ws:
            ax.plot(t, qs_ws['obs'][:, j], f'C{j}--', alpha=0.6)
    ax.axhline(thr, color='r', linestyle=':', label=f'TO tolerance ({thr:g} mm)')
    top = max(qs['obs'].max(), qs_ws['obs'].max() if ws else 0.0)
    ax.set_ylim(0, max(5.0, 1.1 * top))                # readable scale also when there is no violation
    ax.set_ylabel('penetration [mm]  (0 = outside)')
    ax.set_xlabel('t [s]')
    ax.legend(loc='upper right', fontsize=9)
    fig.suptitle(fig_title('EE penetration into the obstacles'))
    fig.tight_layout()

    # Fig. 4: heights of the wrist joints and of the EE [m]
    fig, axs = plt.subplots(2, 1, sharex=True, figsize=(10, 8))
    ax = axs[0]
    ax.axhspan(-10, conf.z_wrist_min, color='0.6', label=f'below the wrist limit z = {conf.z_wrist_min} m')
    for j, name in enumerate(conf.wrist_joints):
        ax.plot(t, qs['z_wrist'][:, j], f'C{j}', label=name)
        if ws:
            ax.plot(t, qs_ws['z_wrist'][:, j], f'C{j}--', alpha=0.6)
    z_all = np.concatenate([qs['z_wrist'].ravel()] + ([qs_ws['z_wrist'].ravel()] if ws else []))
    ax.set_ylim(min(conf.z_wrist_min - 0.02, z_all.min() - 0.01), z_all.max() + 0.02)
    ax.set_ylabel('wrist joint height [m]')
    ax.legend(loc='upper right', fontsize=9)

    ax = axs[1]
    ax.axhspan(conf.z0 - thr / 1e3, conf.z0 + thr / 1e3, color='g', alpha=0.2, label=f'plane z0 = {conf.z0} m ± TO tolerance ({thr:g} mm)')
    ax.axhline(conf.z0, color='g', linewidth=0.8)
    ax.plot(t, qs['z_ee'], 'C0', label=LAB)
    if ws:
        ax.plot(t, qs_ws['z_ee'], 'C0--', alpha=0.6, label='actor warm start')
    ax.set_ylabel('EE height [m]')
    ax.set_xlabel('t [s]')
    ax.legend(loc='upper right', fontsize=9)
    fig.suptitle(fig_title('Wrist and EE heights'))
    fig.tight_layout()


# --- Meshcat viewer ---
URDF_DIR = os.path.join(CACTO_ROOT, 'urdf')      # contains arm.urdf and the mesh package ulixarm_description

def init_viewer():
    """Robot with meshes, reduced as in conf (joint6 locked), loaded in a new meshcat server."""
    full, col, vis = pin.buildModelsFromUrdf(conf.modelPath, package_dirs=[URDF_DIR])
    lock_ids = [full.getJointId(n) for n in conf.locked_joints]
    m_red, (col_red, vis_red) = pin.buildReducedModel(full, [col, vis], lock_ids, conf.q_locked)
    viz = MeshcatVisualizer(m_red, col_red, vis_red)
    viz.initViewer(open=False)
    viz.loadViewerModel()
    print('meshcat:', viz.viewer.url())
    return viz

def draw_scene(viz):
    """Working plane, obstacles as low elliptic columns (table -> wrist limit), target."""
    v = viz.viewer['scene']
    # working plane: thin translucent box at z0
    v['plane'].set_object(g.Box([1.2, 1.2, 0.002]),
                          g.MeshLambertMaterial(color=0x88bb88, opacity=0.3, transparent=True))
    v['plane'].set_transform(tf.translation_matrix([0.3, 0.0, conf.z0]))
    # obstacles: unit cylinder (axis y) -> scaled to the semi-axes and height, rotated to have the axis along z
    h = conf.z_wrist_min
    for j in range(3):
        xc, yc = float(env.XC_j[j]), float(env.YC_j[j])
        a, b = float(env.A_j[j]) / 2, float(env.B_j[j]) / 2
        M = tf.translation_matrix([xc, yc, h / 2]) @ tf.rotation_matrix(np.pi / 2, [1, 0, 0]) @ np.diag([a, h, b, 1.0])
        v[f'obstacle_{j+1}'].set_object(g.Cylinder(1.0, 1.0),
                                        g.MeshLambertMaterial(color=0xcc4444, opacity=0.5, transparent=True))
        v[f'obstacle_{j+1}'].set_transform(M)
    # target
    v['target'].set_object(g.Sphere(0.01), g.MeshLambertMaterial(color=0x22aa22))
    v['target'].set_transform(tf.translation_matrix([conf.x_des, conf.y_des, conf.z0]))

def ee_path(X):
    """EE positions at the nodes, as meshcat wants them: (3, N+1) float32."""
    p_ee, _ = fk_v(jnp.array(X))
    return np.array(p_ee, dtype=np.float32).T

def show_traj(viz, r):
    """EE paths (blue: TO/actor, orange: warm start), start point, robot animation (slider in Open Controls -> Animations)."""
    v = viz.viewer['traj']
    v.delete()                                                          # remove the previous trajectory
    P = ee_path(r['X'])
    v['path'].set_object(g.Line(g.PointsGeometry(P), g.LineBasicMaterial(color=0x1f77b4, linewidth=3)))
    if r['X_ws'] is not None:
        v['path_ws'].set_object(g.Line(g.PointsGeometry(ee_path(r['X_ws'])), g.LineBasicMaterial(color=0xff7f0e, linewidth=2)))
    v['start'].set_object(g.Sphere(0.008), g.MeshLambertMaterial(color=0x1f77b4))
    v['start'].set_transform(tf.translation_matrix(P[:, 0]))

    # animation: one keyframe per node, written by display() into the frame instead of the live viewer
    viz.display(r['X'][0, :conf.nq])
    anim = ma.Animation(default_framerate=round(1 / conf.dt))
    viewer = viz.viewer
    try:
        for k, x in enumerate(r['X']):
            with anim.at_frame(viewer, k) as frame:
                viz.viewer = frame
                viz.display(x[:conf.nq])
    finally:
        viz.viewer = viewer                         # restore the live viewer also if something fails
    viewer.set_animation(anim, play=False)


# --- Interactive top view ---
HELP = """
==================== 3d_eval: interactive top view ====================
  left click on the plane : OCP from that EE position (not inside the obstacles)
  keys 1 .. {n}            : OCP from the evaluation point n. of conf.init_pos_sim (numbers on the map)
  key t                   : constraint plots of the last trajectory (joints, controls, obstacles, heights)
  key x                   : clear the paths on the map
  key Esc                 : quit (closes all the windows)
  map: blue = {lab}{ws}
  meshcat: {url}  (slider: Open Controls -> Animations)
  NOTE: keys work only with the map window selected (click on its title bar, not inside the axes)
  NOTE: zoom/pan of the toolbar must be off to click points
========================================================================\n"""

def inside_obstacle(p):
    """True if the point p = (x, y) is inside one of the ellipses."""
    E = ((p[0] - np.array(env.XC_j)) / (np.array(env.A_j) / 2))**2 + ((p[1] - np.array(env.YC_j)) / (np.array(env.B_j) / 2))**2
    return bool(np.any(E < 1.0))

def run_from(p_xy, ax, state, viz):
    """OCP from p_xy: path on the map, meshcat updated, result printed. The trajectory is kept for the key t."""
    p_xy = [float(p_xy[0]), float(p_xy[1])]
    if inside_obstacle(p_xy):
        print(f'({p_xy[0]:.3f}, {p_xy[1]:.3f}) is inside an obstacle: choose another point')
        return
    print(f'solving from ({p_xy[0]:.3f}, {p_xy[1]:.3f}) ...', flush=True)
    r = solve_ocp(p_xy)
    if r is None:                                       # IK failed (message printed by solve_ocp)
        return
    state['r'] = r
    P = ee_path(r['X'])
    new = ax.plot(P[0], P[1], 'C0', lw=1.5) + ax.plot(P[0, 0], P[1, 0], 'C0o', ms=4)
    if r['X_ws'] is not None:
        Pw = ee_path(r['X_ws'])
        new += ax.plot(Pw[0], Pw[1], 'C1--', lw=1)
    state['artists'] += new
    ax.figure.canvas.draw_idle()
    show_traj(viz, r)
    res = (f'success {r["success"]} | cost {r["cost"]:.3g} (warm start {r["cost_ws"]:.3g})' if args.mode == 'to'
           else f'cost {r["cost"]:.3g}')
    print(f'  {res}  -> meshcat updated, key t for the plots', flush=True)

def top_view(viz):
    """Map of the plane: sampling area, obstacles, target, numbered evaluation points. Mouse and keys connected."""
    fig, ax = plt.subplots(figsize=(7, 7))
    th = np.degrees(conf.TH_MAX)
    ax.add_patch(Wedge((0, 0), conf.R_MAX, -th, th, width=conf.R_MAX - conf.R_MIN, color='0.92', label='sampling area of the training'))
    for j in range(3):
        ax.add_patch(Ellipse((float(env.XC_j[j]), float(env.YC_j[j])), float(env.A_j[j]), float(env.B_j[j]),
                             color='C3', alpha=0.5, label='obstacles' if j == 0 else None))
    ax.plot(conf.x_des, conf.y_des, '*', color='g', ms=14, label='target')
    for n, p in enumerate(conf.init_pos_sim, 1):
        ax.plot(p[0], p[1], 'k.', ms=6)
        ax.annotate(str(n), p, textcoords='offset points', xytext=(4, 4), fontsize=9)
    ax.set_xlim(conf.fig_ax_lim[0])
    ax.set_ylim(conf.fig_ax_lim[1])
    ax.set_aspect('equal')
    ax.set_xlabel('x [m]')
    ax.set_ylabel('y [m]')
    ax.set_title('Click a start point or press 1..{} | '.format(len(conf.init_pos_sim))
                 + ('TO (blue) and actor warm start (orange)' if args.mode == 'to' else 'actor rollout (blue)'))
    ax.legend(loc='upper left', fontsize=8)

    state = {'r': None, 'artists': []}                  # last trajectory and paths drawn on the map

    def on_click(event):
        toolbar_busy = getattr(fig.canvas.toolbar, 'mode', '')          # zoom/pan active -> the click is not a start point
        if event.inaxes is not ax or event.button != 1 or toolbar_busy:
            return
        run_from((event.xdata, event.ydata), ax, state, viz)

    def on_key(event):
        k = event.key
        if k is None:
            return
        if k.isdigit() and 1 <= int(k) <= len(conf.init_pos_sim):
            run_from(conf.init_pos_sim[int(k) - 1], ax, state, viz)
        elif k == 't':
            if state['r'] is None:
                print('no trajectory yet')
                return
            plot_traj(state['r'])
            plt.show(block=False)                       # new figures shown while the map keeps running
        elif k == 'x':
            for a in state['artists']:
                a.remove()
            state['artists'] = []
            fig.canvas.draw_idle()
            print('map cleared')
        elif k == 'escape':
            print('quit')
            plt.close('all')                            # all windows closed -> plt.show() returns and the script ends

    fig.canvas.mpl_connect('button_press_event', on_click)
    fig.canvas.mpl_connect('key_press_event', on_key)
    return ax, state



# --- Main ---
viz = init_viewer()
draw_scene(viz)
ax, state = top_view(viz)
print(HELP.format(n=len(conf.init_pos_sim), lab='TO' if args.mode == 'to' else 'actor rollout',
                  ws=', orange dashed = actor warm start' if args.mode == 'to' else '', url=viz.viewer.url()))
print('first OCP from point 1 (includes the JIT compilation, ~15 s in mode to) ...')
run_from(conf.init_pos_sim[0], ax, state, viz)
plt.show()        # event loop of the map: the script (and meshcat) stays alive until the map is closed