"""
Muscle actuator model
"""
import numpy as np

from .specs import MuscleSpec


class Muscle:
    def __init__(self, spec: MuscleSpec, cfg: dict, dt: float):
        self.name       = spec.name
        self.F_max      = spec.F_max
        self.l_opt      = spec.l_opt
        self.l_slack    = spec.l_slack
        self.v_max      = spec.v_max
        self.dt         = dt

        m = cfg["muscle"]
        self.w          = m["W"]
        self.eps_ref    = m["EPS_REF"]
        self.N          = m["N"]
        self.K          = m["K_HILL"]
        self.tau        = m["TAU"]
        self.eps_be     = m["EPS_BE"]

        self.l_ce       = self.l_opt
        self.act        = 0.01
        self.stim0      = 0.01  

    def force_length_relationship_CE(self, l_ce):
        w = self.w
        l_opt = self.l_opt
        c = np.log(0.05) 

        f_l = np.exp(c*np.abs((l_ce - l_opt) / (l_opt*w))**3)     
        return f_l

    def force_velocity_relationship_CE(self, v_ce):
        v_max = self.v_max
        K = self.K
        N = self.N

        if v_ce <= 0:
            f_v = (v_max + v_ce) / (v_max - K * v_ce)   

        else:
            f_v = N  + (N-1)*(( - v_max + v_ce)/(7.56*K*v_ce + v_max))

        return f_v
    
    def force_length_relationship_SEE(self, l_see):
        l_slack = self.l_slack
        eps = (l_see - l_slack)/l_slack

        eps_ref = self.eps_ref 

        if eps > 0:
            f_see = (eps/eps_ref)**2
        else:
            f_see = 0

        return f_see
    
    def force_length_relationship_PE(self, l_ce):
        l_opt = self.l_opt

        if l_ce > l_opt:
            f_pe = ((l_ce/l_opt - 1) / self.w)**2
        else:
            f_pe = 0
        return f_pe

    def force_length_relationship_be(self, l_ce):
        l_opt = self.l_opt
        w = self.w
        eps_be = self.eps_be
        l_min = l_opt - w*l_opt

        if l_ce < l_min:
            f_be = ((l_min - l_ce)/(eps_be*l_opt))**2
        else:
            f_be = 0
        return f_be
    
    def inverse_force_velocity_CE(self, f_v):
        v_max = self.v_max
        K = self.K
        N = self.N

        if f_v <= 1:
            v_ce = v_max * (f_v - 1) / (1 + K * f_v)    
        elif (f_v > 1)   and (f_v <= N):
            v_ce = (((f_v - 1) * v_max) / (N - 1- 7.56*K*(f_v - N)))
        else:
            v_ce = v_max*(1 + 0.01*(f_v - N))
        return v_ce
    
    def get_activation_derivative(self, act, stim):
        return (stim - act) / self.tau
    
    def get_muscle_dynamics(self, l_ce, act, l_m):        
        """
        Computes the muscle force based on current muscle state and activation.
        This function calculates derivatives without mutating state.

        f_m = f_see_norm * self.F_max_iso
        f_ce = f_see_norm - f_pe_norm

        we calculate v_ce here and return f_see and v_ce. f_see is the muscle force (or basically f_m).
        """
        l_see = l_m - l_ce
        f_see_norm = self.force_length_relationship_SEE(l_see)
        f_pe_norm = self.force_length_relationship_PE(l_ce)

        f_l_ce_norm = self.force_length_relationship_CE(l_ce)
        f_be_norm = self.force_length_relationship_be(l_ce)

        f_ce = (f_see_norm - f_pe_norm + f_be_norm) * self.F_max

        if f_ce < 0:
            f_ce = 0

        denom = act * f_l_ce_norm * self.F_max
        if denom < 1e-6:
            f_v = 1 
        else:
            f_v = f_ce / denom 
        v_ce = self.inverse_force_velocity_CE(f_v)
        f_m = f_see_norm * self.F_max

        return f_m, v_ce 

    def get_muscle_force(self, l_ce, act, l_m):
        f, _ = self.get_muscle_dynamics(l_ce, act, l_m)
        return f
        

#this is the muscle class with the model that resembles the 2010 paper
class Muscle2010:
    def __init__(self, spec: MuscleSpec, cfg: dict, dt: float):
        self.name       = spec.name
        self.F_max      = spec.F_max
        self.l_opt      = spec.l_opt
        self.l_slack    = spec.l_slack
        self.v_max      = spec.v_max
        self.dt         = dt

        m = cfg["muscle"]
        self.w          = m["W"]
        self.eps_ref    = m["EPS_REF"]
        self.N          = m["N"]
        self.K          = m["K_HILL"]
        self.tau        = m["TAU"]
        self.eps_be     = m["EPS_BE"]

        self.l_ce       = self.l_opt
        self.act        = 0.01
        self.stim0      = 0.01  

    def force_length_relationship_CE(self, l_ce):
        w = self.w
        l_opt = self.l_opt
        c = np.log(0.05) 

        f_l = np.exp(c*np.abs((l_ce - l_opt) / (l_opt*w))**3)     
        return f_l

    # def force_velocity_relationship_CE(self, v_ce):
    #     v_max = self.v_max
    #     K = self.K
    #     N = self.N

    #     if v_ce <= 0:
    #         f_v = (v_max + v_ce) / (v_max - K * v_ce)   

    #     else:
    #         f_v = N  + (N-1)*(( - v_max + v_ce)/(7.56*K*v_ce + v_max))

    #     return f_v
    
    def force_length_relationship_SEE(self, l_see):
        l_slack = self.l_slack
        eps = (l_see - l_slack)/l_slack

        eps_ref = self.eps_ref 

        if eps > 0:
            f_see = (eps/eps_ref)**2
        else:
            f_see = 0

        return f_see
    
    #this corresponds to F_pe* 
    def force_length_relationship_PE(self, l_ce):
        l_opt = self.l_opt

        if l_ce > l_opt:
            f_pe = ((l_ce/l_opt - 1) / self.w)**2
        else:
            f_pe = 0
        return f_pe

    def force_length_relationship_be(self, l_ce):
        l_opt = self.l_opt
        w = self.w
        eps_be = self.eps_be
        l_min = l_opt - w*l_opt

        if l_ce < l_min:
            f_be = ((l_min - l_ce)/(eps_be*l_opt))**2
        else:
            f_be = 0
        return f_be
    
    def inverse_force_velocity_CE(self, f_v):
        v_max = self.v_max
        K = self.K
        N = self.N

        if f_v <= 1:
            v_ce = v_max * (f_v - 1) / (1 + K * f_v)    
        elif (f_v > 1)   and (f_v <= N):
            v_ce = (((f_v - 1) * v_max) / (N - 1- 7.56*K*(f_v - N)))
        else:
            v_ce = v_max*(1 + 0.01*(f_v - N))
        return v_ce
    
    def get_activation_derivative(self, act, stim):
        return (stim - act) / self.tau
    
    def get_muscle_dynamics(self, l_ce, act, l_m):        
        """
        Computes the muscle force based on current muscle state and activation.
        This function calculates derivatives without mutating state.

        f_m = f_see_norm * self.F_max_iso
        f_ce = f_see_norm - f_pe_norm

        we calculate v_ce here and return f_see and v_ce. f_see is the muscle force (or basically f_m).
        """
        l_see = l_m - l_ce
        f_see_norm = self.force_length_relationship_SEE(l_see)
        f_pe_norm = self.force_length_relationship_PE(l_ce)

        f_l_ce_norm = self.force_length_relationship_CE(l_ce)
        f_be_norm = self.force_length_relationship_be(l_ce)

        f_ce = (f_see_norm + f_be_norm)

        if f_ce < 0:
            f_ce = 0

        denom = act * f_l_ce_norm + f_pe_norm
        if denom < 1e-6:
            f_v = 1 
        else:
            f_v = f_ce / denom 
        v_ce = self.inverse_force_velocity_CE(f_v)
        f_m = f_see_norm * self.F_max

        return f_m, v_ce 

    def get_muscle_force(self, l_ce, act, l_m):
        f, _ = self.get_muscle_dynamics(l_ce, act, l_m)
        return f
        

   
        
