import random as rand
import numpy as np

from simulate.helper_funcs import *
from simulate.rules import *
from simulate.simulate import *
from simulate.working_params import *

import os

OUTPUT_DIR = os.environ.get('SIM_OUTPUT_DIR', '.')
FIGURES_DIR = os.path.join(OUTPUT_DIR, 'results_and_data')

# ==========================================================================================================================
# ==========================================================================================================================
# ==========================================================================================================================

avg_over = 20

def sample_params():
    return {
        "alpha_inf": alpha_inf,
        "beta_inf": beta_inf,
        "delta": delta,
        "T_inf": T_inf,
        "T_seasonal": T_seasonal,
        "win_length": win_length,
        "win_start": win_start,
        "lambda_win": lambda_win,
        "lambda_sum": lambda_sum,
        "res_gain": res_gain,
        "shed": shed,
        "sigma_res": sigma_res,
        "k_imm": k_imm,
        "theta_imm": theta_imm,
    }

# ==========================================================================================================================
# ==========================================================================================================================
# ==========================================================================================================================

# -------------------------
# set up initial population
# -------------------------

tricolor_num = 100
bigbrown_num = 0
Hi_list = [[tricolor_num, list(tricolor_values())], [bigbrown_num, list(bigbrown_values())]]
alpha_inf, beta_inf, delta, T_inf, sigma_res, k_imm, theta_imm, res_gain, shed = disease_params()

# --------
# settings
# --------
T_seasonal, win_length, win_start, lambda_sum, lambda_win = NorthMidwest()
time = 365*20 # total days

frac_infected = 0

# ==========================================================================================================================
# ==========================================================================================================================
# ==========================================================================================================================

# initialize accumulators
history_avg = {
    "Hi": np.zeros(time),
    "Ot": np.zeros(time),
    "In": np.zeros(time),
    "Im": np.zeros(time),
    "De": np.zeros(time),
}

def main():
    parameters = sample_params()

    for i in range(avg_over):
        history = simulate(make_initial_state(Hi_list, frac_infected), steps=time, parameters=parameters)

        for key in history_avg:
            history_avg[key] += np.array(history[key])

    # divide by number of runs for avg
    for key in history_avg:
        history_avg[key] /= avg_over    

    plot_history_highlights(history_avg, win_length, win_start, T_seasonal)

if __name__ == "__main__":
    main()