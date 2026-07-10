import numpy as np

def simulate_mutarotation(k1: float, k_minus1: float, s0: float, s_eq: float, total_time: float, steps: int):
    """
    Simulates the kinetics of glucose mutarotation using differential equations.
    Based on classical physical chemistry kinetics integrated into the GNN pipeline.
    
    Parameters:
    - k1: Forward rate constant (alpha -> beta)
    - k_minus1: Backward rate constant (beta -> alpha)
    - s0: Initial optical rotation angle at t=0
    - s_eq: Equilibrium optical rotation angle
    - total_time: Total simulation time in minutes
    - steps: Number of time increments for the solver
    """
    time_grid = np.linspace(0, total_time, steps)
    k_obs = k1 + k_minus1
    
    # Analytical solution based on the physical chemistry framework
    rotation_angles = s_eq + (s0 - s_eq) * np.exp(-k_obs * time_grid)
    
    # Extract linear log-relaxation for kinetic constant evaluation: ln(S(t) - S_eq)
    # Filter to avoid log of negative/zero numbers due to numerical precision
    valid_indices = rotation_angles > s_eq
    log_relaxation = np.log(rotation_angles[valid_indices] - s_eq)
    log_time = time_grid[valid_indices]
    
    return time_grid, rotation_angles, log_time, log_relaxation