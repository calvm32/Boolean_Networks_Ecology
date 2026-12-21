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
alpha_inf, beta_inf, delta, T_inf, sigma_res, k_imm, theta_imm, res_gain, delta = default_system_params()

frac_infected = 0

# --------
# settings
# --------
T_seasonal, win_length, win_start, lambda_sum, lambda_win = NorthMidwest()
time = 365*20 # total days

# ==========================================================================================================================
# ==========================================================================================================================
# ==========================================================================================================================

def main():
    parameters = sample_params()

    history = simulate(make_initial_state(Hi_list, frac_infected), steps=time, parameters=parameters)

    print(history.get("SC_per_index_case", 0) / frac_infected) if frac_infected > 0 else print("none infected")
    plot_history_highlights(history, win_length, win_start, T_seasonal)

if __name__ == "__main__":
    main()