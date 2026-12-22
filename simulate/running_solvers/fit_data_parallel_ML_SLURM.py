import random as rand
import numpy as np
import copy
from mpi4py import MPI
from scipy.special import gammaln
import time as timer
import os
import sys
import json
import matplotlib.pyplot as plt

from simulate.helper_funcs import *
from simulate.rules import *
from simulate.simulate import *
from simulate.working_params import *
from simulate.data import *

# ==========================================================================================================================
# ==========================================================================================================================
# ==========================================================================================================================

start = timer.perf_counter()

# -------------------------------------------------------
# Load site data first so initial population matches site
# -------------------------------------------------------
site_name = os.environ.get("SITE_NAME")
if not site_name:
    raise ValueError("Error: SITE_NAME environment variable not set.")

if site_name in globals():
    data = globals()[site_name]()
else:
    raise ValueError(f"Error: Function {site_name} not found in simulate.data")

# Set initial population from first survey
init_tri = data[0]["Tri_Hi"]
init_misc = data[0]["Misc_Hi"]

tricolor_num = init_tri
bigbrown_num = init_misc
if bigbrown_num > 0: print("miscellaneous population counts assumed to be big brown bats -- please adjust if invalid assumption")

# -------------------------
# set up initial population
# -------------------------
Hi_list = [[tricolor_num, list(tricolor_values())], [bigbrown_num, list(bigbrown_values())]]
alpha_inf, beta_inf, delta, T_inf, sigma_res, k_imm, theta_imm, res_gain, shed = disease_params()

time = 3650 
disp_r = 10 # ONLY USED FOR DATA FITTING

frac_infected = 0

# Static parameters that do not get optimized
FIXED_PARAMS = {
    "alpha_inf": alpha_inf,
    "beta_inf": beta_inf,
    "delta": delta,
    "T_inf": T_inf,
    "sigma_res": sigma_res,
    "k_imm": k_imm,
    "theta_imm": theta_imm,
    "res_gain": res_gain,
    "shed": shed,
}

# Parameters to Optimize (Search Space)
BOUNDS = {
    "T_seasonal": (40.0, 80.0),
    "win_length": (120.0, 240.0),
    "win_start": (200.0, 350.0),
    "lambda_win": (0, 0.00001),
    "lambda_sum": (0.0001, 0.0004),
    "disp_r": (0.01, 100),
}

PARAM_KEYS = list(BOUNDS.keys())
NUM_DIMS = len(PARAM_KEYS)

def array_to_params(arr):
    params = copy.deepcopy(FIXED_PARAMS)
    for i, key in enumerate(PARAM_KEYS):
        params[key] = arr[i]
    return params

# ==========================================================================================================================
# ==========================================================================================================================
# ==========================================================================================================================

def loss(parameters, runs=5):
    losses = []
    r = parameters["disp_r"]

    if not np.isfinite(r) or r <= 0:
        return np.inf

    for _ in range(runs):
        sim = simulate(
            make_initial_state(Hi_list, frac_infected),
            steps=max(obs_times) + 1,
            parameters=parameters,
            Print=False
        )

        nll = 0.0

        for i, t in enumerate(obs_times):
            pred = float(sim["Hi"][t])
            obs = int(obs_Hi[i])

            if not np.isfinite(pred):
                return np.inf

            pred = max(pred, 1e-12)

            ll = (
                gammaln(obs + r)
                - gammaln(obs + 1)
                - gammaln(r)
                + r * (np.log(r) - np.log(r + pred))
                + obs * (np.log(pred) - np.log(r + pred))
            )

            if not np.isfinite(ll):
                return np.inf

            nll -= ll

        losses.append(nll)

    return np.mean(losses)

# ---------------------------
# MPI-Parallelized PSO Engine
# ---------------------------

def main(site_name, output_dir):
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()

    # PSO Hyperparameters
    num_particles = max(size * 4, 40)
    max_iterations = 1000
    w = 0.7298   
    c1 = 1.49618 
    c2 = 1.49618 

    # stopping criteria
    patience = 30         
    min_delta = 1e-3      
    
    # 9:40hrs bc Slurm kills at 10hrs
    MAX_RUNTIME_SECONDS = (9 * 3600) + (40 * 60) 

    best_loss = float('inf')
    best_params = None
    no_improve_counter = 0

    if rank == 0:
        positions = np.zeros((num_particles, NUM_DIMS))
        velocities = np.zeros((num_particles, NUM_DIMS))
        
        for i, key in enumerate(PARAM_KEYS):
            lower, upper = BOUNDS[key]
            positions[:, i] = np.random.uniform(lower, upper, num_particles)
            velocities[:, i] = np.random.uniform(-0.1*(upper-lower), 0.1*(upper-lower), num_particles)
            
        pbests = np.copy(positions)
        pbest_scores = np.full(num_particles, np.inf)
        
        gbest = np.copy(positions[0])
        gbest_score = np.inf
        
        print(f"Starting MPI Parallel PSO for site: {site_name}")
        print(f"Particles: {num_particles}, Nodes: {size}, Max Iterations: {max_iterations}...\n")
    else:
        positions = None

    for it in range(max_iterations):
        w = 0.9 - ((0.9 - 0.4) * (it / max_iterations))
        positions = comm.bcast(positions, root=0)
        
        local_results = []
        for i in range(rank, num_particles, size):
            params = array_to_params(positions[i])
            particle_loss = loss(params)
            local_results.append((i, particle_loss))
            
        gathered_results = comm.gather(local_results, root=0)
        stop_flag = False 

        if rank == 0:
            for res_list in gathered_results:
                for i, score in res_list:
                    if score < pbest_scores[i]:
                        pbest_scores[i] = score
                        pbests[i] = np.copy(positions[i])
                        
                    if score < gbest_score:
                        gbest_score = score
                        gbest = np.copy(positions[i])

            if best_loss - gbest_score > min_delta:
                best_loss = gbest_score
                best_params = array_to_params(gbest)
                no_improve_counter = 0  
            else:
                no_improve_counter += 1
            
            print(f"Iteration {it+1:3d}/{max_iterations} | Best Loss: {gbest_score:.4f} | Best Params: {array_to_params(gbest)}")
            
            # stopping criteria
            elapsed_time = timer.perf_counter() - start
            if no_improve_counter >= patience:
                print(f"\n[EARLY STOPPING] Loss failed to improve by > {min_delta} for {patience} iterations.")
                stop_flag = True
            elif elapsed_time > MAX_RUNTIME_SECONDS:
                print(f"\n[TIME LIMIT APPROACHING] Elapsed time ({elapsed_time/3600:.2f} hrs) near Slurm limit. Terminating early to save results...")
                stop_flag = True

        # Synchronize stopping decision across all ranks
        stop_flag = comm.bcast(stop_flag, root=0)
        if stop_flag:
            break

        if rank == 0:
            for i in range(num_particles):
                r1 = np.random.rand(NUM_DIMS)
                r2 = np.random.rand(NUM_DIMS)
                                
                velocities[i] = (w * velocities[i] + 
                                 c1 * r1 * (pbests[i] - positions[i]) + 
                                 c2 * r2 * (gbest - positions[i]))
                
                positions[i] += velocities[i]
                
                for j, key in enumerate(PARAM_KEYS):
                    lower, upper = BOUNDS[key]
                    if positions[i][j] < lower:
                        positions[i][j] = lower
                        velocities[i][j] *= -0.5
                    elif positions[i][j] > upper:
                        positions[i][j] = upper
                        velocities[i][j] *= -0.5
                        
                mutation_rate = 0.05 
                if np.random.rand() < mutation_rate:
                    for j, key in enumerate(PARAM_KEYS):
                        lower, upper = BOUNDS[key]
                        positions[i][j] = np.random.uniform(lower, upper)
                        velocities[i][j] = np.random.uniform(-0.1*(upper-lower), 0.1*(upper-lower))
                        
    # -----------------------
    # Finish and Save Results
    # -----------------------
    if rank == 0:
        best_final_params = array_to_params(gbest)
        end = timer.perf_counter()
        elapsed_seconds = end - start
        
        json_params = {k: float(v) for k, v in best_final_params.items()}
        
        print("\n=============================================")
        print(f"OPTIMIZATION COMPLETE FOR SITE: {site_name}")
        print(f"WALL-CLOCK TIME: {elapsed_seconds:.2f} seconds")
        print(f"GLOBAL BEST LOSS: {gbest_score:.4f}")
        print(f"GLOBAL BEST PARAMS: {json_params}")
        print("=============================================\n")

        # Write the parameters and loss to json
        results_data = {
            "site_name": site_name,
            "best_loss": float(gbest_score),
            "wall_clock_seconds": elapsed_seconds,
            "initial_tricolor": int(tricolor_num),
            "initial_bigbrown": int(bigbrown_num),
            "initial_infected": int(frac_infected),
            "best_params": json_params
        }
        
        json_path = os.path.join(output_dir, f"{site_name}_results.json")
        with open(json_path, "w") as f:
            json.dump(results_data, f, indent=4)
            
        print(f"[SAVED] Parameter data saved successfully to:\n{json_path}")

        # Re-simulate + save plot (covers full site timeline + 1 trailing year)
        plot_steps = max(obs_times) + 365
        best_sim = simulate(make_initial_state(Hi_list, frac_infected), steps=plot_steps, parameters=best_final_params, Print=False)
        fig_path = os.path.join(output_dir, f"{site_name}_fit.png")
        
        plot_history_highlights(best_sim, 
                                best_final_params['win_length'], 
                                best_final_params['win_start'], 
                                best_final_params['T_seasonal'], 
                                sample=[obs_times, obs_Hi])
                                
        plt.savefig(fig_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"[SAVED] Plot saved successfully to:\n{fig_path}\n")


if __name__ == "__main__":

    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()

    output_dir = "."
    obs_package = None

    if rank == 0:
        output_dir = os.environ.get("SIM_OUTPUT_DIR", ".")
        print(f"Dataset targeted: {site_name}")
        print(f"Output directory mapped: {output_dir}")
        print(f"Initial Hi_list: {Hi_list}, Initial In: {frac_infected}")
            
        obs_package = []
        START_YEAR = data[0]["year"]
        for d in data:
            t = d["day"] + 365 * (d["year"] - START_YEAR)
            obs_package.append((t, d["Tri_Hi"] + d["Misc_Hi"], d["In"]))

    output_dir = comm.bcast(output_dir, root=0)
    obs_package = comm.bcast(obs_package, root=0)

    # Unpack identically
    obs_times = [item[0] for item in obs_package]
    obs_Hi = [item[1] for item in obs_package]
    obs_In = [item[2] for item in obs_package]

    # Run execution loop passing in site routing context
    main(site_name, output_dir)