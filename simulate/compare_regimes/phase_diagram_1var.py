import random as rand
import numpy as np
import matplotlib.pyplot as plt

from simulate.helper_funcs import *
from simulate.rules import *
from simulate.simulate import *
from simulate.working_params import *

import os

OUTPUT_DIR = os.environ.get('SIM_OUTPUT_DIR', '.')
FIGURES_DIR = os.path.join(OUTPUT_DIR, 'results_and_data')

# publication-grade theme style
from simulate.style_config import *
apply_publication_style()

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

# ----------------------
# phase diagram settings
# ----------------------
T_seasonal, win_length, win_start, lambda_sum, lambda_win = NorthMidwest()

times_list = [365, 3*365, 10*365, 20*365]
num_params = 2^8

frac_infected = 0

# outbreak severity: alpha_inf
param_change = "alpha_inf"
parameters_list = np.linspace(1,8,num_params)
NAME_APPEND = "infalpha_Tinf_NMW"

totals_list = []

# ==========================================================================================================================
# ==========================================================================================================================
# ==========================================================================================================================


def main():
    parameters = sample_params()
    totals_list = []

    for val in parameters_list:
        parameters[param_change] = float(val)
        history = simulate(make_initial_state(Hi_list, frac_infected), steps=times_list[-1], parameters=parameters, Print=False)
        total = np.array(history["Hi"]) + np.array(history["Ot"]) + np.array(history["In"]) + np.array(history["Im"])
        totals_list.append(total)

    for i, time in enumerate(times_list):
        year = time // 365
        totals_at_time = [total[time-1] for total in totals_list]
        
        fig, ax = plt.subplots(figsize=(5.5, 4.2))
        
        ax.plot(parameters_list, totals_at_time, color=COLORS["Hi"], marker='o', markersize=3.5, linewidth=1.8)
        ax.set_xlabel(r"Parameter: $\alpha_{\mathrm{inf}}$")
        ax.set_ylabel(f"Population at Day {time}")
        ax.yaxis.set_major_locator(ticker.MaxNLocator(integer=True))
        ax.set_title(f"Time Horizon: Year {year}", fontweight='bold')
        ax.grid(True, alpha=0.5)

        out_path = os.path.join(FIGURES_DIR, f'phase_diagram_1var_{NAME_APPEND}_yr{year}.pdf')
        fig.savefig(out_path, bbox_inches='tight', pad_inches=0.1)
        plt.close(fig)

if __name__ == "__main__":
    main()