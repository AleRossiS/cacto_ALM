import jax
import casadi
import numpy as np
import jax.numpy as jnp
import pinocchio.casadi as cpin
from jaxadi import convert

from jaxadi._expand import translate as expand_translate   # NOTE NEW

def wrap_convert(f, expand=True):
    """Convert a CasADi function into a JAX-compatible and JIT-compiled function."""
    f_converted = convert(f, translate=expand_translate) if expand else convert(f)    
    f_jitted = jax.jit(f_converted)

    @jax.jit
    def wrapped(*args):
        # Squeeze the first element (CasADi returns a tuple)
        return jnp.squeeze(f_jitted(*args)[0])

    return wrapped

class SingleIntegrator_CAMS:
    def __init__(self, name, conf):
        """
        name : (str) Name of the casadi-model (either 'running' or 'terminal')
        conf : (object) Configuration object containing the following attributes:
            robot :                      (RobotWrapper instance).
            cmodel :                     (Casadi-Pinocchio instance).
            cdata :                      (Casadi-Pinocchio model data).                   
            dt :                         (float) Timestep.
            end_effector_frame_id :      (str) Name of the end effector frame.

            # Cost function parameters
            TARGET_STATE :               (float array) Target position.
            cost_funct_param             (float array) Cost function scale and offset factors.
            soft_max_param :             (float array) Soft parameters array.
            obs_param :                  (float array) Obtacle parameters array.
            cost_weights_running :       (float array) Running cost weights vector.
            cost_weights_terminal :      (float array) Terminal cost weights vector.
            nb_action :                  (int) Dimensionality of the action vector.
            u_max :                      (float array) Maximum magnitude of the action output.
        """

        self.name = name
        self.conf = conf
        
        self.nx = self.conf.nx
        self.nu = self.conf.na

        # Rename reward parameters
        self.offset = self.conf.cost_funct_param[0]
        self.scale = self.conf.cost_funct_param[1]

        self.alpha = self.conf.soft_max_param[0]
        self.alpha2 = self.conf.soft_max_param[1]

        self.XC1 = self.conf.obs_param[0]
        self.YC1 = self.conf.obs_param[1]
        self.XC2 = self.conf.obs_param[2]
        self.YC2 = self.conf.obs_param[3]
        self.XC3 = self.conf.obs_param[4]
        self.YC3 = self.conf.obs_param[5]
        self.A1 = self.conf.obs_param[6]
        self.B1 = self.conf.obs_param[7]
        self.A2 = self.conf.obs_param[8]
        self.B2 = self.conf.obs_param[9]
        self.A3 = self.conf.obs_param[10]
        self.B3 = self.conf.obs_param[11]

        self.x_des = self.conf.TARGET_STATE[0]
        self.y_des = self.conf.TARGET_STATE[1]

        cxt = casadi.SX.sym("x",self.nx+1,1)
        cu = casadi.SX.sym("u",self.nu,1)

        if self.name == 'running_model':
            self.weights = np.copy(self.conf.cost_weights_running)
        elif self.name == 'terminal_model':
            self.weights = np.copy(self.conf.cost_weights_terminal)
        else:
            print("The model can be either 'running_model' or 'terminal_model'")
            import sys
            sys.exit()
        
        self.p_ee = casadi.Function('p_ee', [cxt], [self.get_end_effector_position_fun(cxt)])
        
        self.x_next_tau = casadi.Function('x_next', [cxt, cu], [self.simulate_fun_tau(cxt,cu)])
        self.cost_tau = casadi.Function('cost', [cxt,cu], [self.cost_fun_tau(cxt,cu)])
        self.check_feasible = casadi.Function('check_ICS_feasible', [cxt], [self.check_ICS_feasible(cxt)])
        self.constr_fun = casadi.Function('constraint_fun', [cxt], [self.constraint_fun(cxt)])

        self.p_ee_jax_wrapped = wrap_convert(self.p_ee)
        self.cost_tau_func_wrapped = wrap_convert(self.cost_tau)   
        self.dynamics_tau_func_wrapped = wrap_convert(self.x_next_tau)
        self.constraint_func_wrapped = wrap_convert(self.constr_fun)
            
        self.check_feasible_wrapped = wrap_convert(self.check_feasible)    

    def get_end_effector_position_fun(self, x): 
        """Compute end effector position."""     

        return casadi.vertcat(x[:2],0)
    
    def bound_control_cost(self, action):
        """Compute cost c(u)."""
        u_cost = 0
        for i in range(self.conf.nb_action):
            u_cost += action[i]*action[i] + self.conf.w_b*(action[i]/self.conf.u_max[i])**8

        return u_cost
    
    def cost_fun_tau(self, x, u):
        """Compute cost c(x,u)."""
        p_ee = self.p_ee(x)

        ### Penalties representing the obstacle ###
        ell1_cost = (casadi.log(casadi.exp(self.alpha*-(((p_ee[0]-self.XC1)**2)/((self.A1/2)**2) + ((p_ee[1]-self.YC1)**2)/((self.B1/2)**2) - 1.0)) + 1)/self.alpha)  
        ell2_cost = (casadi.log(casadi.exp(self.alpha*-(((p_ee[0]-self.XC2)**2)/((self.A2/2)**2) + ((p_ee[1]-self.YC2)**2)/((self.B2/2)**2) - 1.0)) + 1)/self.alpha) 
        ell3_cost = (casadi.log(casadi.exp(self.alpha*-(((p_ee[0]-self.XC3)**2)/((self.A3/2)**2) + ((p_ee[1]-self.YC3)**2)/((self.B3/2)**2) - 1.0)) + 1)/self.alpha)

        ### Control effort term ###
        u_cost = self.bound_control_cost(u)

        ### Distence to target term (quadratic term) ###
        dist_cost = (p_ee[0]-self.x_des)**2 + (p_ee[1]-self.y_des)**2

        ### Distence to target term (log valley centered at target) ###      
        peak_rew = casadi.log(casadi.exp(self.alpha2*-(casadi.sqrt((p_ee[0]-self.x_des)**2 +0.1) - 0.1 + casadi.sqrt((p_ee[1]-self.y_des)**2 +0.1) - 0.1 -2*casadi.sqrt(0.1))) + 1)/self.alpha2
        
        ### Terminal cost on final velocity ###
        v_cost = 0
        
        cost = self.scale*(self.weights[0]*dist_cost - self.weights[1]*peak_rew + self.weights[2]*v_cost + self.weights[3]*ell1_cost + self.weights[4]*ell2_cost + self.weights[5]*ell3_cost + self.weights[6]*u_cost - self.offset)
 
        return cost
    
    def simulate_fun_tau(self, x, u):
        """Integrate dynamics."""
        a = u
        x_next = x + self.conf.dt*casadi.vertcat(a, 1)
        
        return x_next
    
    def check_ICS_feasible(self, x):
        """Check if ICS is feasible."""
        p_ee = self.p_ee(x)
        
        ellipses = casadi.vertcat(
        ((p_ee[0] - self.conf.XC1) ** 2) / ((self.conf.A1 / 2) ** 2) + ((p_ee[1] - self.conf.YC1) ** 2) / ((self.conf.B1 / 2) ** 2),
        ((p_ee[0] - self.conf.XC2) ** 2) / ((self.conf.A2 / 2) ** 2) + ((p_ee[1] - self.conf.YC2) ** 2) / ((self.conf.B2 / 2) ** 2),
        ((p_ee[0] - self.conf.XC3) ** 2) / ((self.conf.A3 / 2) ** 2) + ((p_ee[1] - self.conf.YC3) ** 2) / ((self.conf.B3 / 2) ** 2),
        )

        feasible_flags = casadi.mmin(ellipses) > 1

        return feasible_flags  

    def constraint_fun(self, x):
        """Compute constraint function g(x) for obstacle avoidance."""
        p_ee = self.p_ee(x)

        # Compute constraints violation
        # c(x) = 1 - ( (x-xc)^2 / a^2 + (y-yc)^2 / b^2 )
        # c_j(x) <= 0 outside obstacle j (feasible), > 0 inside
        
        ellipses = casadi.vertcat(
        1 - (((p_ee[0] - self.conf.XC1) ** 2) / ((self.conf.A1 / 2) ** 2) + ((p_ee[1] - self.conf.YC1) ** 2) / ((self.conf.B1 / 2) ** 2)),
        1- (((p_ee[0] - self.conf.XC2) ** 2) / ((self.conf.A2 / 2) ** 2) + ((p_ee[1] - self.conf.YC2) ** 2) / ((self.conf.B2 / 2) ** 2)),
        1 - (((p_ee[0] - self.conf.XC3) ** 2) / ((self.conf.A3 / 2) ** 2) + ((p_ee[1] - self.conf.YC3) ** 2) / ((self.conf.B3 / 2) ** 2)),
        )

        return ellipses  # Return the constraint values 


class DoubleIntegrator_CAMS:
    def __init__(self, name, conf):
        """
        name : (str) Name of the casadi-model (either 'running' or 'terminal')
        conf : (object) Configuration object containing the following attributes:
            robot :                      (RobotWrapper instance).
            cmodel :                     (Casadi-Pinocchio instance).
            cdata :                      (Casadi-Pinocchio model data).                   
            dt :                         (float) Timestep.
            end_effector_frame_id :      (str) Name of the end effector frame.

            # Cost function parameters
            TARGET_STATE :               (float array) Target position.
            cost_funct_param             (float array) Cost function scale and offset factors.
            soft_max_param :             (float array) Soft parameters array.
            obs_param :                  (float array) Obtacle parameters array.
            cost_weights_running :       (float array) Running cost weights vector.
            cost_weights_terminal :      (float array) Terminal cost weights vector.
            nb_action :                  (int) Dimensionality of the action vector.
            u_max :                      (float array) Maximum magnitude of the action output.
        """

        self.name = name
        self.conf = conf
        
        self.nq = self.conf.cmodel.nq
        self.nv = self.conf.cmodel.nv
        self.nx = self.nq+self.nv
        self.nu = self.conf.cmodel.nv

        # Rename reward parameters
        self.offset = self.conf.cost_funct_param[0]
        self.scale = self.conf.cost_funct_param[1]

        self.alpha = self.conf.soft_max_param[0]
        self.alpha2 = self.conf.soft_max_param[1]

        self.XC1 = self.conf.obs_param[0]
        self.YC1 = self.conf.obs_param[1]
        self.XC2 = self.conf.obs_param[2]
        self.YC2 = self.conf.obs_param[3]
        self.XC3 = self.conf.obs_param[4]
        self.YC3 = self.conf.obs_param[5]
        self.A1 = self.conf.obs_param[6]
        self.B1 = self.conf.obs_param[7]
        self.A2 = self.conf.obs_param[8]
        self.B2 = self.conf.obs_param[9]
        self.A3 = self.conf.obs_param[10]
        self.B3 = self.conf.obs_param[11]

        self.x_des = self.conf.TARGET_STATE[0]
        self.y_des = self.conf.TARGET_STATE[1]

        cxt = casadi.SX.sym("x",self.conf.nb_state,1)
        cu = casadi.SX.sym("u",self.conf.nb_action,1)


        if self.name == 'running_model':
            self.weights = np.copy(self.conf.cost_weights_running)
        elif self.name == 'terminal_model':
            self.weights = np.copy(self.conf.cost_weights_terminal)
        else:
            print("The model can be either 'running_model' or 'terminal_model'")
            import sys
            sys.exit()

        cpin.framesForwardKinematics(self.conf.cmodel, self.conf.cdata,cxt[:self.nq])
        self.rnea = casadi.Function('rnea', [cxt, cu], [cpin.rnea(self.conf.cmodel, self.conf.cdata, cxt[:self.conf.nq], cxt[self.conf.nq:-1], cu)])
        self.p_ee = casadi.Function('p_ee', [cxt], [self.conf.cdata.oMf[self.conf.robot.model.getFrameId(self.conf.end_effector_frame_id)].translation]) #self.get_end_effector_position_fun(cx)])#
        self.cost = casadi.Function('cost', [cxt,cu], [self.cost_fun(cxt, cu)])
        self.cost_tau = casadi.Function('cost', [cxt,cu], [self.cost_fun_tau(cxt,cu)])
        self.x_next = casadi.Function('x_next', [cxt, cu], [self.simulate_fun(cxt,cu)])
        self.x_next_tau = casadi.Function('aba', [cxt, cu], [self.simulate_fun_tau(cxt,cu)])
        self.get_u_from_tau = casadi.Function('get_u_from_tau', [cxt, cu], [self.get_u_from_tau_fun(cxt,cu)])
        self.check_feasible = casadi.Function('check_ICS_feasible', [cxt], [self.check_ICS_feasible(cxt)])        
        
        self.p_ee_jax_wrapped = wrap_convert(self.p_ee)
        self.cost_func_wrapped = wrap_convert(self.cost)
        self.cost_tau_func_wrapped = wrap_convert(self.cost_tau)   
        self.dynamics_func_wrapped = wrap_convert(self.x_next)
        self.dynamics_tau_func_wrapped = wrap_convert(self.x_next_tau)
        self.get_u_from_tau_func_wrapped = wrap_convert(self.get_u_from_tau)
            
        self.check_feasible_wrapped = wrap_convert(self.check_feasible)    

    def bound_control_cost(self, action):
        """Compute cost c(u)."""
        u_cost = 0
        for i in range(self.conf.nb_action):
            u_cost += action[i]*action[i] + self.conf.w_b*(action[i]/self.conf.u_max[i])**8

        return u_cost
    
    def cost_fun_x(self, x):
        """Compute cost c(x)."""
        cpin.framesForwardKinematics(self.conf.cmodel, self.conf.cdata,x[:self.nq])
        p_ee = self.p_ee(x)

        ### Penalties representing the obstacle ###
        ell1_cost = (casadi.log(casadi.exp(self.alpha*-(((p_ee[0]-self.XC1)**2)/((self.A1/2)**2) + ((p_ee[1]-self.YC1)**2)/((self.B1/2)**2) - 1.0)) + 1)/self.alpha)  
        ell2_cost = (casadi.log(casadi.exp(self.alpha*-(((p_ee[0]-self.XC2)**2)/((self.A2/2)**2) + ((p_ee[1]-self.YC2)**2)/((self.B2/2)**2) - 1.0)) + 1)/self.alpha) 
        ell3_cost = (casadi.log(casadi.exp(self.alpha*-(((p_ee[0]-self.XC3)**2)/((self.A3/2)**2) + ((p_ee[1]-self.YC3)**2)/((self.B3/2)**2) - 1.0)) + 1)/self.alpha)

        ### Distence to target term (quadratic term) ###
        dist_cost = (p_ee[0]-self.x_des)**2 + (p_ee[1]-self.y_des)**2

        ### Distence to target term (log valley centered at target) ###      
        peak_rew = casadi.log(casadi.exp(self.alpha2*-(casadi.sqrt((p_ee[0]-self.x_des)**2 +0.1) - 0.1 + casadi.sqrt((p_ee[1]-self.y_des)**2 +0.1) - 0.1 -2*casadi.sqrt(0.1))) + 1)/self.alpha2
        
        ### Terminal cost on final velocity ###
        v_cost = 0
        
        cost = self.scale*(self.weights[0]*dist_cost - self.weights[1]*peak_rew + self.weights[2]*v_cost + self.weights[3]*ell1_cost + self.weights[4]*ell2_cost + self.weights[5]*ell3_cost - self.offset)
 
        return cost

    def cost_fun(self, x, u):
        """Compute cost c(x,u) (inverse dynamics)."""
        cpin.framesForwardKinematics(self.conf.cmodel, self.conf.cdata,x[:self.nq])
    
        ### Control effort term ###
        u_cost = self.scale*(self.weights[6]*self.bound_control_cost(self.rnea(x,u)))
        x_cost = self.cost_fun_x(x)
        cost = u_cost + x_cost
 
        return cost
    
    def cost_fun_tau(self, x, u):
        """Compute cost"""
        u_cost = self.scale*(self.weights[6]*self.bound_control_cost(u))
        x_cost = self.cost_fun_x(x)
        cost = u_cost + x_cost
 
        return cost
    
    def simulate_fun(self, x, u):
        """Integrate dynamics (inverse dynamics)."""
        a = u
        x_next = x + self.conf.dt*casadi.vertcat(x[self.nq:-1], a, 1)
        
        return x_next

    def get_u_from_tau_fun(self, x, u):
        """Compute accelerations from torques"""
        cpin.framesForwardKinematics(self.conf.cmodel, self.conf.cdata, x[:self.nq])
        M = cpin.crba(self.conf.cmodel, self.conf.cdata, x[:self.nq])
        tau_rnea = cpin.rnea(self.conf.cmodel, self.conf.cdata, x[:self.nq], x[self.nq:-1], casadi.SX.zeros(self.nq))    
        a = casadi.solve(M, u - tau_rnea)
        
        return a
    
    def simulate_fun_tau(self, x, u):
        """Integrate dynamics."""
        a = self.get_u_from_tau_fun(x, u)
        
        x_next = x + self.conf.dt*casadi.vertcat(x[self.nq:-1], a, 1)
        
        return x_next
    
    def check_ICS_feasible(self, x):
        """Check if ICS is feasible"""
        cpin.framesForwardKinematics(self.conf.cmodel, self.conf.cdata,x[:self.nq])
        p_ee = self.p_ee(x)
        
        ellipses = casadi.vertcat(
        ((p_ee[0] - self.conf.XC1) ** 2) / ((self.conf.A1 / 2) ** 2) + ((p_ee[1] - self.conf.YC1) ** 2) / ((self.conf.B1 / 2) ** 2),
        ((p_ee[0] - self.conf.XC2) ** 2) / ((self.conf.A2 / 2) ** 2) + ((p_ee[1] - self.conf.YC2) ** 2) / ((self.conf.B2 / 2) ** 2),
        ((p_ee[0] - self.conf.XC3) ** 2) / ((self.conf.A3 / 2) ** 2) + ((p_ee[1] - self.conf.YC3) ** 2) / ((self.conf.B3 / 2) ** 2),
        )

        feasible_flags = casadi.mmin(ellipses) > 1

        return feasible_flags  

class Reacher_CAMS:
    def __init__(self, name, conf):
        """
        name : (str) Name of the casadi-model (either 'running' or 'terminal')
        conf : (object) Configuration object containing the following attributes:
            robot :                      (RobotWrapper instance).
            cmodel :                     (Casadi-Pinocchio instance).
            cdata :                      (Casadi-Pinocchio model data).                   
            dt :                         (float) Timestep.
            end_effector_frame_id :      (str) Name of the end effector frame.

            # Cost function parameters
            cost_funct_param             (float array) Cost function scale and offset factors.
            cost_weights_running :       (float array) Running cost weights vector.
            cost_weights_terminal :      (float array) Terminal cost weights vector.
            nb_action :                  (int) Dimensionality of the action vector.
            u_max :                      (float array) Maximum magnitude of the action output.
        """

        self.name = name
        self.conf = conf
        
        # Rename reward parameters
        self.offset = self.conf.cost_funct_param[0]
        self.scale = self.conf.cost_funct_param[1]
        
        cxt = casadi.SX.sym("x",self.conf.nb_state,1)
        cu = casadi.SX.sym("u",self.conf.nb_action,1)
        p = casadi.SX.sym("u",2,1)

        if self.name == 'running_model':
            self.weights = np.copy(self.conf.cost_weights_running)
        elif self.name == 'terminal_model':
            self.weights = np.copy(self.conf.cost_weights_terminal)
        else:
            print("The model can be either 'running_model' or 'terminal_model'")
            import sys
            sys.exit()

        cpin.framesForwardKinematics(self.conf.cmodel, self.conf.cdata,cxt[:2])
        self.rnea = casadi.Function('rnea', [cxt, cu], [cpin.rnea(self.conf.cmodel, self.conf.cdata, cxt[:2], cxt[2:4], cu)])
        self.p_ee = casadi.Function('p_ee', [cxt], [self.get_end_effector_position(cxt)])
                
        self.x_next = casadi.Function('x_next', [cxt, cu], [self.simulate_fun(cxt,cu)])
        self.x_next_tau = casadi.Function('aba', [cxt, cu], [self.simulate_fun_tau(cxt,cu)])
        self.cost = casadi.Function('cost', [cxt,cu], [self.cost_fun(cxt,cu)])
        self.cost_tau = casadi.Function('cost', [cxt,cu], [self.cost_fun_tau(cxt,cu)])
        self.get_u_from_tau = casadi.Function('get_u_from_tau', [cxt, cu], [self.get_u_from_tau_fun(cxt,cu)])
        self.check_feasible = casadi.Function('check_ICS_feasible', [cxt], [self.check_ICS_feasible(cxt)])

        self.p_ee_jax_wrapped = wrap_convert(self.p_ee)
        self.cost_func_wrapped = wrap_convert(self.cost)
        self.cost_tau_func_wrapped = wrap_convert(self.cost_tau)       
        self.dynamics_func_wrapped = wrap_convert(self.x_next)
        self.dynamics_tau_func_wrapped = wrap_convert(self.x_next_tau)
        self.get_u_from_tau_func_wrapped = wrap_convert(self.get_u_from_tau)
        self.check_feasible_wrapped = wrap_convert(self.check_feasible)  

    def get_end_effector_position(self, x):
        cpin.framesForwardKinematics(self.conf.cmodel, self.conf.cdata,x[:self.conf.nq])
        return self.conf.cdata.oMf[self.conf.robot.model.getFrameId(self.conf.end_effector_frame_id)].translation

    def simulate_fun(self, x, u):
        """Integrate dynamics."""
        a = u

        x_next = casadi.SX(self.conf.nb_state,1)
        x_next[0] = x[0] + self.conf.dt*x[2]
        x_next[1] = x[1] + self.conf.dt*x[3]
        x_next[2] = x[2] + self.conf.dt*a[0]
        x_next[3] = x[3] + self.conf.dt*a[1]
        x_next[4] = x[4]
        x_next[5] = x[5]
        x_next[-1] = x[-1] + self.conf.dt

        distance_tip_target = self.p_ee(x_next)[:2]-x[4:6]
        x_next[6:8] = distance_tip_target

        x_next = x + self.conf.dt*casadi.vertcat(x[self.conf.nq:self.conf.nx], a, 1e-16*x[4:6], (-x[6:8]+distance_tip_target)/self.conf.dt,1)

        return x_next

    def get_u_from_tau_fun(self, x, u):
        """Integrate dynamics"""
        cpin.framesForwardKinematics(self.conf.cmodel, self.conf.cdata, x[:2])
        M = cpin.crba(self.conf.cmodel, self.conf.cdata, x[:2])
        tau_rnea = cpin.rnea(self.conf.cmodel, self.conf.cdata, x[:2], x[2:4], casadi.SX.zeros(2))    
        a = casadi.solve(M, u - tau_rnea)
        
        return a
    
    def simulate_fun_tau(self, x, u):
        """Integrate dynamics"""
        a = self.get_u_from_tau_fun(x,u)
        
        x_next = casadi.SX(self.conf.nb_state,1)
        x_next[0] = x[0] + self.conf.dt*x[2]
        x_next[1] = x[1] + self.conf.dt*x[3]
        x_next[2] = x[2] + self.conf.dt*a[0]
        x_next[3] = x[3] + self.conf.dt*a[1]
        x_next[4] = x[4]
        x_next[5] = x[5]
        x_next[-1] = x[-1] + self.conf.dt

        distance_tip_target = self.p_ee(x_next)[:2]-x_next[4:6]
        x_next[6:8] = distance_tip_target

        x_next = x + self.conf.dt*casadi.vertcat(x[self.conf.nq:self.conf.nx], a, 1e-16*x[4:6], (-x[6:8]+distance_tip_target)/self.conf.dt,1)
        
        return x_next
    
    def bound_control_cost(self, action):
        """Compute cost c(u)."""
        u_cost = 0
        for i in range(self.conf.nb_action):
            u_cost += action[i]*action[i]/(15*self.scale*self.weights[6])
        return u_cost
    
    def cost_fun_x(self, x): 
        """Compute cost c(x)."""
        cost = casadi.sum1((x[6:8])**2)
        
        return cost
    
    def cost_fun(self, x, u):
        """Compute cost c(x,u) (inverse dynamics)."""
        u_cost = self.scale*(self.weights[6]*self.bound_control_cost(self.rnea(x,u)))
        x_cost = self.cost_fun_x(x)
        cost = u_cost + x_cost
 
        return cost
    
    def cost_fun_tau(self, x, u):
        """Compute cost c(x,u)."""
        u_cost = self.scale*(self.weights[6]*self.bound_control_cost(u))
        x_cost = self.cost_fun_x(x)
        cost = u_cost + x_cost
 
        return cost
    
    def check_ICS_feasible(self, x):
        """Check if ICS is feasible"""

        return 1    
    
class Car_CAMS:
    def __init__(self, name, conf):
        """
        name : (str) Name of the casadi-model (either 'running' or 'terminal')
        conf : (object) Configuration object containing the following attributes:           
            dt :                         (float) Timestep.

            # Cost function parameters
            TARGET_STATE :               (float array) Target position.
            cost_funct_param             (float array) Cost function scale and offset factors.
            soft_max_param :             (float array) Soft parameters array.
            obs_param :                  (float array) Obtacle parameters array.
            cost_weights_running :       (float array) Running cost weights vector.
            cost_weights_terminal :      (float array) Terminal cost weights vector.
            nb_action :                  (int) Dimensionality of the action vector.
            u_max :                      (float array) Maximum magnitude of the action output.
        """

        self.name = name
        self.conf = conf
        
        # Rename reward parameters
        self.offset = self.conf.cost_funct_param[0]
        self.scale = self.conf.cost_funct_param[1]

        self.alpha = self.conf.soft_max_param[0]
        self.alpha2 = self.conf.soft_max_param[1]

        self.XC1 = self.conf.obs_param[0]
        self.YC1 = self.conf.obs_param[1]
        self.XC2 = self.conf.obs_param[2]
        self.YC2 = self.conf.obs_param[3]
        self.XC3 = self.conf.obs_param[4]
        self.YC3 = self.conf.obs_param[5]
        self.A1 = self.conf.obs_param[6]
        self.B1 = self.conf.obs_param[7]
        self.A2 = self.conf.obs_param[8]
        self.B2 = self.conf.obs_param[9]
        self.A3 = self.conf.obs_param[10]
        self.B3 = self.conf.obs_param[11]

        self.x_des = self.conf.TARGET_STATE[0]
        self.y_des = self.conf.TARGET_STATE[1]

        cxt = casadi.SX.sym("x",self.conf.nb_state,1)
        cu = casadi.SX.sym("u",self.conf.nb_action,1)

        if self.name == 'running_model':
            self.weights = np.copy(self.conf.cost_weights_running)
        elif self.name == 'terminal_model':
            self.weights = np.copy(self.conf.cost_weights_terminal)
        else:
            print("The model can be either 'running_model' or 'terminal_model'")
            import sys
            sys.exit()

        self.p_ee = casadi.Function('p_ee', [cxt], [self.get_end_effector_position_fun(cxt)])
        
        self.x_next_tau = casadi.Function('aba', [cxt, cu], [self.simulate_fun(cxt,cu)])
        self.cost_tau = casadi.Function('cost', [cxt,cu], [self.cost_fun(cxt,cu)])
        self.check_feasible = casadi.Function('check_ICS_feasible', [cxt], [self.check_ICS_feasible(cxt)])

        self.p_ee_jax_wrapped = wrap_convert(self.p_ee)
        self.cost_tau_func_wrapped = wrap_convert(self.cost_tau)       
        self.dynamics_tau_func_wrapped = wrap_convert(self.x_next_tau)
        self.check_feasible_wrapped = wrap_convert(self.check_feasible)  

    def get_end_effector_position_fun(self, x):        
        """Compute end effector position."""
        return casadi.vertcat(x[:2], 0)
    
    def bound_control_cost(self, action):
        """Compute cost c(u)."""
        u_cost = 0
        for i in range(self.conf.nb_action):
            u_cost += action[i]*action[i] + self.conf.w_b*(action[i]/self.conf.u_max[i])**8

        return u_cost
    
    def cost_fun_x(self, x):
        """Compute cost c(x)."""
        p_ee = self.p_ee(x)
        x = x[:-1]
        ### Penalties representing the obstacle ###
        ell1_cost = (np.log(np.exp(self.alpha*-(((p_ee[0]-self.XC1)**2)/((self.A1/2)**2) + ((p_ee[1]-self.YC1)**2)/((self.B1/2)**2) - 1.0)) + 1)/self.alpha)  
        ell2_cost = (np.log(np.exp(self.alpha*-(((p_ee[0]-self.XC2)**2)/((self.A2/2)**2) + ((p_ee[1]-self.YC2)**2)/((self.B2/2)**2) - 1.0)) + 1)/self.alpha) 
        ell3_cost = (np.log(np.exp(self.alpha*-(((p_ee[0]-self.XC3)**2)/((self.A3/2)**2) + ((p_ee[1]-self.YC3)**2)/((self.B3/2)**2) - 1.0)) + 1)/self.alpha)

        ### Distence to target term (quadratic term) ###
        dist_cost = (p_ee[0]-self.x_des)**2 + (p_ee[1]-self.y_des)**2

        ### Distence to target term (log valley centered at target) ###      
        peak_rew = np.log(np.exp(self.alpha2*-(np.sqrt((p_ee[0]-self.x_des)**2 +0.1) - 0.1 + np.sqrt((p_ee[1]-self.y_des)**2 +0.1) - 0.1 -2*np.sqrt(0.1))) + 1)/self.alpha2
        
        cost = self.scale*(self.weights[0]*dist_cost - self.weights[1]*peak_rew + self.weights[3]*ell1_cost + self.weights[4]*ell2_cost + self.weights[5]*ell3_cost - self.offset)
 
        return cost
    
    def cost_fun(self, x, u):
        """Compute cost c(x,u)."""
        u_cost = self.scale*(self.weights[6]*self.bound_control_cost(u))
        x_cost = self.cost_fun_x(x)
        cost = u_cost + x_cost
 
        return cost
    
    def simulate_fun(self, x, u):
        """Integrate dynamics."""
        dt2_over_2 = (self.conf.dt*self.conf.dt)/2

        c = x[2]
        s = x[3]

        x0 = x[0] + self.conf.dt*x[4]*c + dt2_over_2*x[5]*c
        x1 = x[1] + self.conf.dt*x[4]*s + dt2_over_2*x[5]*s
        x2 = x[2] - self.conf.dt * s * u[0]
        x3 = x[3] + self.conf.dt * c * u[0]
        norm = casadi.sqrt(x2**2 + x3**2)
        x2 /= norm
        x3 /= norm
        x4 = x[4] + self.conf.dt*x[5]
        x5 = x[5] + self.conf.dt*u[1]
        x6 = x[6] + self.conf.dt

        x_next = casadi.vertcat(x0, x1, x2, x3, x4, x5, x6)

        return x_next

    def check_ICS_feasible(self, x):
        """Check if ICS is feasible"""
        p_ee = self.p_ee(x)
        
        ellipses = casadi.vertcat(
        ((p_ee[0] - self.conf.XC1) ** 2) / ((self.conf.A1 / 2) ** 2) + ((p_ee[1] - self.conf.YC1) ** 2) / ((self.conf.B1 / 2) ** 2),
        ((p_ee[0] - self.conf.XC2) ** 2) / ((self.conf.A2 / 2) ** 2) + ((p_ee[1] - self.conf.YC2) ** 2) / ((self.conf.B2 / 2) ** 2),
        ((p_ee[0] - self.conf.XC3) ** 2) / ((self.conf.A3 / 2) ** 2) + ((p_ee[1] - self.conf.YC3) ** 2) / ((self.conf.B3 / 2) ** 2),
        )

        feasible_flags = casadi.mmin(ellipses) > 1

        return feasible_flags  

class Manipulator_CAMS:
    def __init__(self, name, conf):
        """
        name : (str) Name of the casadi-model (either 'running' or 'terminal')
        conf : (object) Configuration object containing the following attributes:
            robot :                      (RobotWrapper instance).
            cmodel :                     (Casadi-Pinocchio instance).
            cdata :                      (Casadi-Pinocchio model data).                   
            dt :                         (float) Timestep.
            end_effector_frame_id :      (str) Name of the end effector frame.

            # Cost function parameters
            TARGET_STATE :               (float array) Target position.
            cost_funct_param             (float array) Cost function scale and offset factors.
            soft_max_param :             (float array) Soft parameters array.
            obs_param :                  (float array) Obtacle parameters array.
            cost_weights_running :       (float array) Running cost weights vector.
            cost_weights_terminal :      (float array) Terminal cost weights vector.
            nb_action :                  (int) Dimensionality of the action vector.
            u_max :                      (float array) Maximum magnitude of the action output.
        """

        self.name = name
        self.conf = conf
        
        self.nq = self.conf.cmodel.nq
        self.nv = self.conf.cmodel.nv
        self.nx = self.nq+self.nv
        self.nu = self.conf.cmodel.nv

        # Rename reward parameters
        self.offset = self.conf.cost_funct_param[0]
        self.scale = self.conf.cost_funct_param[1]

        self.alpha = self.conf.soft_max_param[0]
        self.alpha2 = self.conf.soft_max_param[1]

        self.XC1 = self.conf.obs_param[0]
        self.YC1 = self.conf.obs_param[1]
        self.XC2 = self.conf.obs_param[2]
        self.YC2 = self.conf.obs_param[3]
        self.XC3 = self.conf.obs_param[4]
        self.YC3 = self.conf.obs_param[5]
        self.A1 = self.conf.obs_param[6]
        self.B1 = self.conf.obs_param[7]
        self.A2 = self.conf.obs_param[8]
        self.B2 = self.conf.obs_param[9]
        self.A3 = self.conf.obs_param[10]
        self.B3 = self.conf.obs_param[11]

        self.x_des = self.conf.TARGET_STATE[0]
        self.y_des = self.conf.TARGET_STATE[1]

        cxt = casadi.SX.sym("x",self.conf.nb_state,1)
        cu = casadi.SX.sym("u",self.conf.nb_action,1)

        if self.name == 'running_model':
            self.weights = np.copy(self.conf.cost_weights_running)
        elif self.name == 'terminal_model':
            self.weights = np.copy(self.conf.cost_weights_terminal)
        else:
            print("The model can be either 'running_model' or 'terminal_model'")
            import sys
            sys.exit()

        cpin.framesForwardKinematics(self.conf.cmodel, self.conf.cdata,cxt[:self.nq])
        self.rnea = casadi.Function('rnea', [cxt, cu], [cpin.rnea(self.conf.cmodel, self.conf.cdata, cxt[:self.conf.nq], cxt[self.conf.nq:-1], cu)])
        self.p_ee = casadi.Function('p_ee', [cxt], [self.conf.cdata.oMf[self.conf.robot.model.getFrameId(self.conf.end_effector_frame_id)].translation]) #self.get_end_effector_position_fun(cx)])#
        self.cost = casadi.Function('cost', [cxt,cu], [self.cost_fun(cxt, cu)])
        self.cost_tau = casadi.Function('cost', [cxt,cu], [self.cost_fun_tau(cxt,cu)])
        self.x_next = casadi.Function('x_next', [cxt, cu], [self.simulate_fun(cxt,cu)])
        self.get_u_from_tau = casadi.Function('get_u_from_tau', [cxt, cu], [self.get_u_from_tau_fun(cxt,cu)])
        self.x_next_tau = casadi.Function('aba', [cxt, cu], [self.simulate_fun_tau(cxt,cu)])
        self.check_feasible = casadi.Function('check_ICS_feasible', [cxt], [self.check_ICS_feasible(cxt)])

        self.p_ee_jax = jax.jit(convert(self.p_ee))

        self.p_ee_jax_wrapped = wrap_convert(self.p_ee)
        self.cost_func_wrapped = wrap_convert(self.cost)
        self.cost_tau_func_wrapped = wrap_convert(self.cost_tau)       
        self.dynamics_func_wrapped = wrap_convert(self.x_next)
        self.dynamics_tau_func_wrapped = wrap_convert(self.x_next_tau)
        self.get_u_from_tau_func_wrapped = wrap_convert(self.get_u_from_tau)
        self.check_feasible_wrapped = wrap_convert(self.check_feasible)    

    def bound_control_cost(self, action):
        """Compute cost c(u)."""
        u_cost = 0
        for i in range(self.conf.nb_action):
            u_cost += action[i]*action[i] + self.conf.w_b*(action[i]/self.conf.u_max[i])**6

        return u_cost
    
    def cost_fun_x(self, x):
        """Compute cost c(x)."""
        cpin.framesForwardKinematics(self.conf.cmodel, self.conf.cdata,x[:self.nq])

        p_ee = self.p_ee(x)
        x = x[:-1]
        ### Penalties representing the obstacle ###
        ell1_cost = (np.log(np.exp(self.alpha*-(((p_ee[0]-self.XC1)**2)/((self.A1/2)**2) + ((p_ee[1]-self.YC1)**2)/((self.B1/2)**2) - 1.0)) + 1)/self.alpha)  
        ell2_cost = (np.log(np.exp(self.alpha*-(((p_ee[0]-self.XC2)**2)/((self.A2/2)**2) + ((p_ee[1]-self.YC2)**2)/((self.B2/2)**2) - 1.0)) + 1)/self.alpha) 
        ell3_cost = (np.log(np.exp(self.alpha*-(((p_ee[0]-self.XC3)**2)/((self.A3/2)**2) + ((p_ee[1]-self.YC3)**2)/((self.B3/2)**2) - 1.0)) + 1)/self.alpha)

        ### Distence to target term (quadratic term) ###
        dist_cost = (p_ee[0]-self.x_des)**2 + (p_ee[1]-self.y_des)**2

        ### Distence to target term (log valley centered at target) ###      
        peak_rew = np.log(np.exp(self.alpha2*-(np.sqrt((p_ee[0]-self.x_des)**2 +0.1) - 0.1 + np.sqrt((p_ee[1]-self.y_des)**2 +0.1) - 0.1 -2*np.sqrt(0.1))) + 1)/self.alpha2
        
        ### Terminal cost on final velocity ###
        v_cost = 0
        
        cost = self.scale*(self.weights[0]*dist_cost - self.weights[1]*peak_rew + self.weights[2]*v_cost + self.weights[3]*ell1_cost + self.weights[4]*ell2_cost + self.weights[5]*ell3_cost - self.offset)
 
        return cost
    
    def cost_fun(self, x, u):
        """Compute cost c(x,u) (inverse dynamics)."""
        cpin.framesForwardKinematics(self.conf.cmodel, self.conf.cdata,x[:self.nq])
    
        u_cost = self.scale*(self.weights[6]*self.bound_control_cost(self.rnea(x,u)))
        x_cost = self.cost_fun_x(x)
        cost = u_cost + x_cost
 
        return cost
    
    def cost_fun_tau(self, x, u):
        """Compute cost."""
        u_cost = self.scale*(self.weights[6]*self.bound_control_cost(u))
        x_cost = self.cost_fun_x(x)
        cost = u_cost + x_cost
 
        return cost
    
    def simulate_fun(self, x, u):
        """Integrate dynamics (inverse dynamics)."""
        a = u

        x_next = x + self.conf.dt*casadi.vertcat(x[self.nq:-1], a, 1)
        
        return x_next
    
    def get_u_from_tau_fun(self, x, u):
        """Compute acceleration given tau."""
        cpin.framesForwardKinematics(self.conf.cmodel, self.conf.cdata,x[:self.nq])
        M = cpin.crba(self.conf.cmodel, self.conf.cdata, x[:self.nq])
        tau_rnea = cpin.rnea(self.conf.cmodel, self.conf.cdata, x[:self.nq], x[self.nq:-1], casadi.SX.zeros(self.nq))    
        a = casadi.solve(M, u - tau_rnea)
        
        return a
    
    def simulate_fun_tau(self, x, u):
        """Integrate dynamics."""
        a = self.get_u_from_tau_fun(x, u)

        x_next = x + self.conf.dt*casadi.vertcat(x[self.nq:-1], a, 1)
        
        return x_next
    
    def check_ICS_feasible(self, x):
        """Check if ICS is feasible."""
        cpin.framesForwardKinematics(self.conf.cmodel, self.conf.cdata,x[:self.nq])
        p_ee = self.p_ee(x)
        
        ellipses = casadi.vertcat(
        ((p_ee[0] - self.conf.XC1) ** 2) / ((self.conf.A1 / 2) ** 2) + ((p_ee[1] - self.conf.YC1) ** 2) / ((self.conf.B1 / 2) ** 2),
        ((p_ee[0] - self.conf.XC2) ** 2) / ((self.conf.A2 / 2) ** 2) + ((p_ee[1] - self.conf.YC2) ** 2) / ((self.conf.B2 / 2) ** 2),
        ((p_ee[0] - self.conf.XC3) ** 2) / ((self.conf.A3 / 2) ** 2) + ((p_ee[1] - self.conf.YC3) ** 2) / ((self.conf.B3 / 2) ** 2),
        )

        feasible_flags = casadi.mmin(ellipses) > 1

        return feasible_flags    

class AlienGo_CAMS:
    def __init__(self, name, conf):
        '''
        :name :                                 (str) Name of the casadi-model (either 'running' or 'terminal')

        :input conf :                           (Configuration file)

            :param robot :                      (RobotWrapper instance) 
            :param cmodel :                     (Casadi-Pinocchio instance)
            :param cdata :                      (Casadi-Pinocchio model data)
            :param dt :                         (float) Timestep
            :param end_effector_frame_id :      (str) Name of EE-frame

            # Cost function parameters
            :param TARGET_STATE :               (float array) Target position
            :param cost_funct_param             (float array) Cost function scale and offset factors
            :param soft_max_param :             (float array) Soft parameters array
            :param obs_param :                  (float array) Obtacle parameters array
            :param cost_weights_running :       (float array) Running cost weights vector
            :param cost_weights_terminal :      (float array) Terminal cost weights vector
        '''
        self.name = name
        self.conf = conf

        self.x_des = self.conf.TARGET_STATE[0]
        self.y_des = self.conf.TARGET_STATE[1]

        cxt = casadi.SX.sym("x",self.conf.nb_state,1)
        cu = casadi.SX.sym("u",self.conf.nb_action,1)

        self.p_ee = casadi.Function('p_ee', [cxt], [self.get_end_effector_position_fun(cxt)])
        self.cost_tau = casadi.Function('cost', [cxt,cu], [self.cost_fun(cxt, cu)])
        self.x_next_tau = casadi.Function('x_next', [cxt, cu], [self.simulate_fun(cxt,cu)])
        self.check_feasible = casadi.Function('check_ICS_feasible', [cxt], [self.check_ICS_feasible(cxt)])
        
        self.p_ee_jax_wrapped = wrap_convert(self.p_ee)
        self.cost_tau_func_wrapped = wrap_convert(self.cost_tau)
        self.dynamics_tau_func_wrapped = wrap_convert(self.x_next_tau)
        self.check_feasible_wrapped = wrap_convert(self.check_feasible)    

    def get_end_effector_position_fun(self, x):
        ''' Compute end effector position '''
        p_ee = casadi.SX(3,1)
        p_ee[0] = x[4]
        p_ee[1] = x[5]
        p_ee[2] = 0
        
        return p_ee

    def bound_control_cost(self, action):
        """Compute cost c(u)."""
        running_cost_p  = self.conf.wp*casadi.sumsqr(action[:4])  
        running_cost_a  = self.conf.wa*(action[4]**2)            
        running_cost_dt = self.conf.wdt*(action[5]**2)           
        u_cost = running_cost_p + running_cost_a + running_cost_dt
        for i in range(action.shape[0]):
            u_cost += self.conf.w_b*(action[i]/(self.conf.u_max[i]*0.9))**8

        return u_cost
    
    def cost_fun(self, x, u):
        """Compute cost."""
        delta_p_next, a, dt = u[:4], (u[4] + 0.5), (u[5] + self.conf.dt_delta)

        delta_p = x[:4]
        x_CoM = x[4:6]
        dx_CoM = x[6:8]
        obstacle_state = x[8:10]
        wall_state = x[10:14]

        running_cost_c = self.conf.wc*2*casadi.log(casadi.sumsqr(x_CoM-self.conf.TARGET_STATE)+1)
        running_cost_dc = self.conf.wdc*casadi.sumsqr(dx_CoM)

        peak_rew = self.conf.w_peak*casadi.log(casadi.exp(self.conf.alpha_peak*-(casadi.sqrt((x_CoM[0]-self.conf.TARGET_STATE[0])**2 +0.1) - 0.1 + casadi.sqrt((x_CoM[1]--self.conf.TARGET_STATE[1])**2 +0.1) - 0.1 -2*casadi.sqrt(0.1))) + 1)/self.conf.alpha_peak

        running_dx_CoM_bound_cost = self.conf.w_b*((dx_CoM[0]/self.conf.vx_max)**8+(dx_CoM[1]/self.conf.vy_max)**8)

        # Cost on feet position distance with respect to hips
        R = casadi.SX_eye(2)

        hip_pos_0 = x_CoM + casadi.mtimes(R, self.conf.hip_0)
        hip_pos_1 = x_CoM + casadi.mtimes(R, self.conf.hip_1)
        hip_pos_2 = x_CoM + casadi.mtimes(R, self.conf.hip_2)
        hip_pos_3 = x_CoM + casadi.mtimes(R, self.conf.hip_3)
        hip_pos_list = [hip_pos_0, hip_pos_1, hip_pos_2, hip_pos_3]

        hip_ps_mid_0 = x_CoM + casadi.mtimes(R, self.conf.hip_mid_0)
        hip_ps_mid_1 = x_CoM + casadi.mtimes(R, self.conf.hip_mid_1)
        hip_ps_mid_2 = x_CoM + casadi.mtimes(R, self.conf.hip_mid_2)
        hip_ps_mid_3 = x_CoM + casadi.mtimes(R, self.conf.hip_mid_3)
        hip_ps_mid_list = [hip_ps_mid_0, hip_ps_mid_1, hip_ps_mid_2, hip_ps_mid_3]
        check_pos = hip_pos_list + hip_ps_mid_list

        running_cost_obs = 0
        for i in range(4):
            running_cost_obs += self.conf.w_obs*(casadi.log(casadi.exp(self.conf.alpha_obs*- (((check_pos[i][0]-obstacle_state[0])**4)/((self.conf.A5/2)**4) + ((check_pos[i][1]-obstacle_state[1])**4)/((self.conf.B5/2)**4) - 1.0)) + 1)/self.conf.alpha_obs) 
            running_cost_obs += self.conf.w_wall*(casadi.log(casadi.exp(self.conf.alpha_obs*-(((check_pos[i][0]-                  wall_state[0])**4)/((                 self.conf.A1/2)**4) + ((check_pos[i][1]-(wall_state[1]+wall_state[3])/2)**4)/(((wall_state[1]-wall_state[3])/2)**4) - 1.0)) + 1)/self.conf.alpha_obs)
            running_cost_obs += self.conf.w_wall*(casadi.log(casadi.exp(self.conf.alpha_obs*-(((check_pos[i][0]-(wall_state[0]+wall_state[2])/2)**4)/(((wall_state[0]-wall_state[2])/2)**4) + ((check_pos[i][1]-                  wall_state[1])**4)/((                 self.conf.B2/2)**4) - 1.0)) + 1)/self.conf.alpha_obs)
            running_cost_obs += self.conf.w_wall*(casadi.log(casadi.exp(self.conf.alpha_obs*-(((check_pos[i][0]-                  wall_state[2])**4)/((                 self.conf.A3/2)**4) + ((check_pos[i][1]-(wall_state[1]+wall_state[3])/2)**4)/(((wall_state[1]-wall_state[3])/2)**4) - 1.0)) + 1)/self.conf.alpha_obs)
            running_cost_obs += self.conf.w_wall*(casadi.log(casadi.exp(self.conf.alpha_obs*-(((check_pos[i][0]-(wall_state[0]+wall_state[2])/2)**4)/(((wall_state[0]-wall_state[2])/2)**4) + ((check_pos[i][1]-                  wall_state[3])**4)/((                 self.conf.B4/2)**4) - 1.0)) + 1)/self.conf.alpha_obs)

        u_cost = self.bound_control_cost(u)

        xy_foot_0, xy_foot_1 = self.get_foot_positions(x)
        cop = xy_foot_0 + a * (xy_foot_1 - xy_foot_0)
        ddx_CoM = self.conf.w**2 * (x_CoM - cop)

        cost = running_cost_c + running_cost_dc  + running_dx_CoM_bound_cost - peak_rew + running_cost_obs + u_cost + (ddx_CoM[0]**2 + ddx_CoM[1]**2)

        return self.conf.scale_cost_fun*cost
    
    def get_foot_positions(self, x):
        """Compute feet positions."""
        delta_p = x[:4]
        x_CoM = x[4:6]

        gait_idx = (1 - casadi.cos(casadi.pi * x[-1] / 1)) / 2
        gait_0 = casadi.SX([self.conf.lx_hip, -self.conf.ly_hip])*gait_idx + casadi.SX([ self.conf.lx_hip,  self.conf.ly_hip])*(1-gait_idx)
        gait_1 = casadi.SX([-self.conf.lx_hip, self.conf.ly_hip])*gait_idx + casadi.SX([-self.conf.lx_hip, -self.conf.ly_hip])*(1-gait_idx)
        
        # Cost on feet position distance with respect to hips
        R = casadi.SX_eye(2)

        # Apply rotation to gait offsets
        rotated_gait_0 = R @ (gait_0 - delta_p[:2])
        rotated_gait_1 = R @ (gait_1 - delta_p[2:])

        # Compute hip positions
        hip_pos_0 = x_CoM + rotated_gait_0
        hip_pos_1 = x_CoM + rotated_gait_1

        # Compute the foot positions
        xy_foot_0 = hip_pos_0 
        xy_foot_1 = hip_pos_1 

        return xy_foot_0, xy_foot_1
    
    def simulate_fun(self, x, u):
        """Integrate dynamics."""
        delta_p_next, a, dt = u[:4], (u[4] + 0.5), (u[5] + self.conf.dt_delta)

        delta_p = x[:4]
        x_CoM = x[4:6]
        dx_CoM = x[6:8]
        obstacle_state = x[8:10]
        wall_state = x[10:14]

        xy_foot_0, xy_foot_1 = self.get_foot_positions(x)

        R = casadi.SX_eye(2)

        dx_CoM = R @ dx_CoM

        cop = xy_foot_0 + a * (xy_foot_1 - xy_foot_0)

        # Handle cosh and sinh for both single and batched inputs
        ch, sh = casadi.cosh(self.conf.w * dt), casadi.sinh(self.conf.w * dt)

        x_CoM_next = ch * x_CoM + sh * dx_CoM / self.conf.w + (1 - ch) * cop

        # Compute the next state
        fix_dim = casadi.SX([1, 1])*1e-8
        x_next = casadi.vertcat(
            fix_dim + delta_p_next[:2],
            fix_dim + delta_p_next[2:],
            ch * x_CoM + sh * dx_CoM / self.conf.w + (1 - ch) * cop,
            self.conf.w*sh*x_CoM + ch * dx_CoM - self.conf.w * sh * cop,
            fix_dim + obstacle_state,
            fix_dim + wall_state[:2],
            fix_dim + wall_state[2:],
            ((x_CoM_next[0]-obstacle_state[0])**2 + (x_CoM_next[1]-obstacle_state[1])**2)**0.5,
            ((x_CoM_next[0])**2 + (x_CoM_next[1])**2)**0.5,
            x[-1] + 1.000
        )

        return x_next
    
    def check_ICS_feasible(self, x):
        """Check if ICS is feasible."""
        p_ee = self.p_ee(x)

        delta_p = x[:4]
        x_CoM = x[4:6]
        dx_CoM = x[6:8]
        obstacle_state = x[8:10]
        wall_state = x[10:14]

        # Cost on feet position distance with respect to hips
        R = casadi.SX_eye(2)

        hip_pos_0 = x_CoM + casadi.mtimes(R, self.conf.hip_0)
        hip_pos_1 = x_CoM + casadi.mtimes(R, self.conf.hip_1)
        hip_pos_2 = x_CoM + casadi.mtimes(R, self.conf.hip_2)
        hip_pos_3 = x_CoM + casadi.mtimes(R, self.conf.hip_3)
        hip_pos_list = [hip_pos_0, hip_pos_1, hip_pos_2, hip_pos_3]

        hip_ps_mid_0 = x_CoM + casadi.mtimes(R, self.conf.hip_mid_0)
        hip_ps_mid_1 = x_CoM + casadi.mtimes(R, self.conf.hip_mid_1)
        hip_ps_mid_2 = x_CoM + casadi.mtimes(R, self.conf.hip_mid_2)
        hip_ps_mid_3 = x_CoM + casadi.mtimes(R, self.conf.hip_mid_3)
        hip_ps_mid_list = [hip_ps_mid_0, hip_ps_mid_1, hip_ps_mid_2, hip_ps_mid_3]
        check_pos = hip_pos_list + hip_ps_mid_list
        
        ellipses = ((p_ee[0] - obstacle_state[0]) ** 2) / ((self.conf.A5 / 2) ** 2) + ((p_ee[1] - obstacle_state[1]) ** 2) / ((self.conf.B5 / 2) ** 2)

        for i in range(4):
            ellipses = casadi.vertcat(ellipses,
            ((check_pos[i][0]-obstacle_state[0])**2)/((self.conf.A5/2)**2) + ((check_pos[i][1]-obstacle_state[1])**2)/((self.conf.B5/2)**2),
            ((check_pos[i][0]-                  wall_state[0])**2)/((                 self.conf.A1/2)**2) + ((check_pos[i][1]-(wall_state[1]+wall_state[3])/2)**2)/(((wall_state[1]-wall_state[3])/2)**2),
            ((check_pos[i][0]-(wall_state[0]+wall_state[2])/2)**2)/(((wall_state[0]-wall_state[2])/2)**2) + ((check_pos[i][1]-                  wall_state[1])**2)/((                 self.conf.B2/2)**2),
            ((check_pos[i][0]-                  wall_state[2])**2)/((                 self.conf.A3/2)**2) + ((check_pos[i][1]-(wall_state[1]+wall_state[3])/2)**2)/(((wall_state[1]-wall_state[3])/2)**2),
            ((check_pos[i][0]-(wall_state[0]+wall_state[2])/2)**2)/(((wall_state[0]-wall_state[2])/2)**2) + ((check_pos[i][1]-                  wall_state[3])**2)/((                 self.conf.B4/2)**2)
            )  
        feasible_flags = casadi.mmin(ellipses) > 1

        return feasible_flags   


class UlixArm_CAMS:
    def __init__(self, name, conf):

        self.name = name
        self.conf = conf

        self.nq = self.conf.nq      # number of active joints (5)
        self.nu = self.conf.na      # number of controls (joint velocities)

        # Cost function parameters
        self.offset = self.conf.cost_funct_param[0]
        self.scale = self.conf.cost_funct_param[1]
        self.alpha_obs = self.conf.soft_max_param[0]          # soft abs coefficient (obstacle)
        self.alpha_peak = self.conf.soft_max_param[1]         # soft abs coefficient (peak)
        self.weights = np.copy(self.conf.cost_weights_running) # [w_d, w_peak, w_ob, w_q, w_z, w_u]

        # Obstacles: 3 ellipses (centers and full axes), as JAX arrays
        self.XC_j = jnp.array(self.conf.obs_param[0:6:2])     # [XC1, XC2, XC3]
        self.YC_j = jnp.array(self.conf.obs_param[1:6:2])     # [YC1, YC2, YC3]
        self.A_j = jnp.array(self.conf.obs_param[6:12:2])     # [A1, A2, A3]
        self.B_j = jnp.array(self.conf.obs_param[7:12:2])     # [B1, B2, B3]

        self.x_des = self.conf.TARGET_STATE[0]
        self.y_des = self.conf.TARGET_STATE[1]

        # Data of the kinematic chain for the FK in JAX (read from the pinocchio model, i.e. from the URDF)
        model = self.conf.robot_model
        ee_id = model.getFrameId(self.conf.end_effector_frame_id)                       # frame id of the EE
        wrist_ids = [model.getJointId(n) for n in self.conf.wrist_joints]                # joint ids of the wrist

        self.M_joints = [jnp.array(model.jointPlacements[i].homogeneous) for i in range(1, model.njoints)] # joint placements with q = 0 (list of 4x4 matrices)

        signs = [] # signs of the joint axes (1 or -1)
        for i in range(1, model.njoints):
            if model.joints[i].shortname() == 'JointModelRZ':
                signs.append(1.0)
            else:
                signs.append(float(model.joints[i].extract().axis[2]))
        self.joint_signs = jnp.array(signs)

        self.M_ee = jnp.array(model.frames[ee_id].placement.homogeneous)  # end-effector placement (4x4 matrix) wrt joint 5
        self.wrist_idx = [j - 1 for j in wrist_ids]                         # position of the wrist joints in the list 0T_1 .. 0T_nq

        # JAX functions with the names used by main.py, TO.py and plot_utils.py
        self.p_ee_jax_wrapped = jax.jit(lambda x: self.fk(x)[0])
        self.dynamics_tau_func_wrapped = jax.jit(self.dynamics_jax)
        self.cost_tau_func_wrapped = jax.jit(self.cost_jax)
        self.check_feasible_wrapped = jax.jit(self.check_feasible_jax)
        self.constraint_func_wrapped = jax.jit(self.ineq_constraint_jax)       # inequalities (name used by main.py and TO.py)
        self.eq_constraint_func_wrapped = jax.jit(self.eq_constraint_jax)      # equality (plane)
        self.eq_band_constraint_func_wrapped = jax.jit(self.eq_band_constraint_jax)  # plane as band (two inequalities), only for the actor ALM
        self.ik_on_plane_wrapped = jax.jit(self.ik_on_plane_fun, static_argnames=("n_iter",))

        # Constraint groups for the log of main.py: name -> (first, last+1) index in the actor constraints (15 inequalities + 2 of the plane band)
        nq = self.nq
        self.constraint_groups = {'obstacles': (0, 3), 'wrist': (3, 5), 'q_min': (5, 5+nq), 'q_max': (5+nq, 5+2*nq), 'plane': (5+2*nq, 7+2*nq)}
        self.constraint_unit = 'mm'                                         # unit of the constraints (log only)

    
    @staticmethod
    def rot_z(theta):
        """4x4 homogeneous rotation of theta around the z axis."""
        c, s = jnp.cos(theta), jnp.sin(theta)
        return jnp.array([[c,  -s,  0.0, 0.0],
                          [s,   c,  0.0, 0.0],
                          [0.0, 0.0, 1.0, 0.0],
                          [0.0, 0.0, 0.0, 1.0]])

    
    def fk(self, x):
        """Forward kinematics: EE position and wrist heigth from the joints (JAX)."""
        q = jnp.ravel(x[:self.nq])  # Joint positions
        T = jnp.eye(4)              # 0T_0 = I -> world frame
        
        T_joints = []               # 0T_1 .. 0T_nq
        for i in range (self.nq):
            T = T @ self.M_joints[i] @ self.rot_z(self.joint_signs[i] * q[i])
            T_joints.append(T)
        
        p_ee = (T @ self.M_ee)[:3, 3]  # EE position in world frame
        z_wrist =    jnp.stack([T_joints[k][2, 3] for k in self.wrist_idx])  # z of the wrist joints (2,)

        return p_ee, z_wrist

    
    def ellipses_jax(self, p_ee):
        """Normalized ellipse functions (3,): < 1 inside, = 1 on the border, > 1 outside."""
        return ((p_ee[0] - self.XC_j) / (self.A_j / 2))**2 + ((p_ee[1] - self.YC_j) / (self.B_j / 2))**2
        

    def dynamics_jax(self, x, u, *args):
        """First-order Euler integration: q+ = q + dt*u, t+ = t + dt. (*args: iLQR also passes the time step)"""
        return jnp.ravel(x) + self.conf.dt * jnp.concatenate([jnp.ravel(u), jnp.ones(1)])


    def cost_jax(self, x, u):
        """Running cost c(x, u)."""
        x, u = jnp.ravel(x), jnp.ravel(u)
        q = x[:self.nq]
        p_ee, z_wrist = self.fk(x)
        dx, dy = p_ee[0] - self.x_des, p_ee[1] - self.y_des
        eps = self.conf.eps_peak

        # Distance to target (quadratic) and peak reward (log valley centered at the target)
        dist_cost = dx**2 + dy**2
        soft_abs = jnp.sqrt(dx**2 + eps) - jnp.sqrt(eps) + jnp.sqrt(dy**2 + eps) - jnp.sqrt(eps)
        peak_rew = jax.nn.softplus(-self.alpha_peak * soft_abs) / self.alpha_peak

        # Obstacle penalties (3 ellipses) (NO ALM only: w_ob = 0 with ALM)
        obs_cost = jnp.sum(jax.nn.softplus(-self.alpha_obs * (self.ellipses_jax(p_ee) - 1.0)) / self.alpha_obs)

        # Joint and wrist limits, plane constraint (NO ALM only: w_q = 0 and w_z = 0 with ALM)
        joints_cost = jnp.sum(((q - self.conf.q_center) / self.conf.q_range)**8)
        wrist_cost = jnp.sum(jax.nn.softplus(-self.alpha_obs * (z_wrist / self.conf.z_wrist_min - 1.0)) / self.alpha_obs)
        
        h, t = p_ee[2] - self.conf.z0, self.conf.t_plane            # distance from the plane and Huber threshold [m]
        plane_cost = 2 * t**2 * (jnp.sqrt(1 + (h / t)**2) - 1)      # pseudo-Huber: ~ h^2 near the plane, ~ 2t|h| far from it

        # Control cost: effort + barrier on the velocity limits
        u_cost = jnp.sum(u**2 + self.conf.w_b * (u / self.conf.u_max)**8)

        # --- Total cost ---
        w = self.weights
        return self.scale * (w[0] * dist_cost - w[1] * peak_rew + w[2] * obs_cost + w[3] * (joints_cost + wrist_cost)
                             + w[4] * plane_cost + w[5] * u_cost - self.offset)


    def check_feasible_jax(self, x):
        """1.0 if the EE is outside all the ellipses, else 0.0."""
        p_ee, _ = self.fk(x)
        return (jnp.min(self.ellipses_jax(p_ee)) > 1).astype(jnp.float32)


    def ineq_constraint_jax(self, x):
        """Inequalities g(x) <= 0: 3 obstacles + 2 wrist + 2*nq joint limits (15,)."""
        q = jnp.ravel(x)[:self.nq]
        p_ee, z_wrist = self.fk(x)

        # Obstacles: [m], delta = (1 - E) / ||grad E|| (> 0 inside, < 0 outside)
        E = self.ellipses_jax(p_ee)                                        
        dE_dx = 2 * (p_ee[0] - self.XC_j) / (self.A_j / 2)**2
        dE_dy = 2 * (p_ee[1] - self.YC_j) / (self.B_j / 2)**2
        grad_E = jnp.sqrt(dE_dx**2 + dE_dy**2 + 1.0)            # +1 [1/m^2]: avoids /0
        g_obs = (1.0 - E) / grad_E                                 

        # Wrist [m] (<= 0 above)
        g_wrist = (self.conf.z_wrist_min - z_wrist)       

        # Joint limits [m] (rad are converted in m by an empirical rule)   
        g_low = self.conf.l_c * (self.conf.q_min + self.conf.q_margin - q)         
        g_up = self.conf.l_c * (q - self.conf.q_max + self.conf.q_margin)
        
        # Return all the inequalities convrted in [mm]
        return 1e3 * jnp.concatenate([g_obs, g_wrist, g_low, g_up])


    def eq_constraint_jax(self, x):
        """Equality h(x) = 0: EE on the plane (normalized by l_z)."""
        p_ee, _ = self.fk(x)    # [m]
        return 1e3 * (p_ee[2] - self.conf.z0)    # [mm]

    def eq_band_constraint_jax(self, x):
        """Plane equality as band |h| <= plane_eps, i.e. two inequalities (2,) [mm]: h - eps <= 0 (EE above), -h - eps <= 0 (EE below). Used only by the actor ALM."""
        h = self.eq_constraint_jax(x)                       # [mm], signed
        eps = self.conf.plane_eps
        return jnp.array([h - eps, -h - eps])


    # Pinocchio-based IK on the working plane (JAX)
    def ik_on_plane_fun(self, p_xy, key, n_iter=50, damping=1e-4, tol=1e-3):
        """
        Batched IK (JAX) on the working plane.
        Input:  p_xy (n, 2), one (x, y) point per row; key, random key for the noise on the start postures.
        Output: Q (n, nq), joint configurations that put the EE at (x, y, z0);
                success (n,), True if the IK converged (error < tol) and both wrist joints are above z_wrist_min.
        """
        n = p_xy.shape[0]

        # joint limits with margin
        q_lo = jnp.array(self.conf.q_min + self.conf.q_margin)                           
        q_hi = jnp.array(self.conf.q_max - self.conf.q_margin)
        
        p_des = jnp.concatenate([p_xy, jnp.full((n, 1), self.conf.z0)], axis=1)     # desired EE positions (n, 3)

        # Start postures of the IK 
        q1_start = jnp.arctan2(p_xy[:, 1], p_xy[:, 0])[:, None]                   # Initial q1 (n, 1) 
        q2_q5_start = jnp.tile(jnp.array(self.conf.q_ik_nominal[1:]), (n, 1)) # Initial q2, q3, q4, q5 (n, 4)    
        q_start = jnp.concatenate([q1_start, q2_q5_start], axis=1)                        
        noise = self.conf.ik_noise * jax.random.normal(key, q_start.shape)                
        q0 = jnp.clip(q_start + noise, q_lo, q_hi)                                        

        def p_of_q(q):
            """EE position from the joints (time = 0, not used by the kinematics)."""
            return self.fk(jnp.append(q, 0.0))[0]

        def solve_one(q, p):
            """Damped least squares IK of a single point, fixed number of iterations."""
            def step(_, q):
                e = p - p_of_q(q)                                                        # position error
                J = jax.jacfwd(p_of_q)(q)                                                # EE Jacobian (3, nq)
                dq = J.T @ jnp.linalg.solve(J @ J.T + damping * jnp.eye(3), e)           # damped pseudo-inverse step
                return jnp.clip(q + dq, q_lo, q_hi)                                      # stay within the limits
            return jax.lax.fori_loop(0, n_iter, step, q)

        Q = jax.vmap(solve_one)(q0, p_des)                                               # all the IKs together

        # Success: small final error and wrist above the table
        err = jnp.linalg.norm(jax.vmap(p_of_q)(Q) - p_des, axis=1)
        z_wrist = jax.vmap(lambda q: self.fk(jnp.append(q, 0.0))[1])(Q)                 # (n, 2)   # (n, 2)
        success = (err < tol) & (jnp.min(z_wrist, axis=1) > self.conf.z_wrist_min)
        return Q, success