import random as rand
import numpy as np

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

# -----------------
# invasion settings
# -----------------
T_seasonal, win_length, win_start, lambda_sum, lambda_win = NorthMidwest()
delta = 0.05

time = 365*20 # total days
init_fractions = [0.01, 0.05, 0.10, 0.25]
NAME_APPEND = "delta0.05_NMW"

# ==========================================================================================================================
# ==========================================================================================================================
# ==========================================================================================================================

# initialize accumulators
history_avg_zeros = {
    "Hi": np.zeros(time),
    "Ot": np.zeros(time),
    "In": np.zeros(time),
    "Im": np.zeros(time),
    "De": np.zeros(time),
}

def main():
    parameters = sample_params()
    cmap = plt.colormaps["OrRd"].resampled(len(init_fractions) + 2)
    
    # Pre-run simulation data gathering across fractions
    prevalence_runs = []
    persistence_runs = []
    t = np.arange(time)

    for idx, frac in enumerate(init_fractions):
        history_avg = {key: np.zeros(time, dtype=float) for key in ("Hi", "Ot", "In", "Im", "De")}

        for i in range(avg_over):
            history = simulate(make_initial_state(Hi_list, frac), steps=time, parameters=parameters, Print=False)
            for key in history_avg:
                history_avg[key] += np.array(history[key])

        for key in history_avg:
            history_avg[key] /= avg_over   
        
        m = compute_metrics(history_avg, Hi_list, int(tricolor_num * frac))
        prevalence_runs.append((frac, m["_P"]))
        persistence_runs.append((frac, m["_S"]))

    # 1. Disease Prevalence Figure
    fig1, ax1 = plt.subplots(figsize=(6.0, 4.2))
    for idx, (frac, p_data) in enumerate(prevalence_runs):
        color = cmap(idx + 2)
        ax1.plot(t, p_data, color=color, linewidth=1.6, label=f"{int(frac*100)}% Initial Infection")
    ax1.set_title(r"Disease Prevalence $P(t)$", fontweight='bold')
    ax1.set_xlabel("Time Step (Days)")
    ax1.set_ylabel("Prevalence Ratio")
    ax1.legend(frameon=True, facecolor='white', edgecolor='#cccccc', framealpha=0.9, fontsize=8)
    ax1.grid(True, alpha=0.5)
    fig1.savefig(os.path.join(FIGURES_DIR, f'invasion_prevalence_{NAME_APPEND}.pdf'), bbox_inches="tight", pad_inches=0.1)
    plt.close(fig1)

    # 2. Population Persistence Figure
    fig2, ax2 = plt.subplots(figsize=(6.0, 4.2))
    for idx, (frac, s_data) in enumerate(persistence_runs):
        color = cmap(idx + 2)
        ax2.plot(t, s_data, color=color, linewidth=1.6, label=f"{int(frac*100)}% Initial Infection")
    ax2.set_title(r"Population Persistence $S(t)$", fontweight='bold')
    ax2.set_xlabel("Time Step (Days)")
    ax2.set_ylabel("Persistence Ratio")
    ax2.legend(frameon=True, facecolor='white', edgecolor='#cccccc', framealpha=0.9, fontsize=8)
    ax2.grid(True, alpha=0.5)
    fig2.savefig(os.path.join(FIGURES_DIR, f'invasion_persistence_{NAME_APPEND}.pdf'), bbox_inches="tight", pad_inches=0.1)
    plt.close(fig2)

if __name__ == "__main__":
    main()