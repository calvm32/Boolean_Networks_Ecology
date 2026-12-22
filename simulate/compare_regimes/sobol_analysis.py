from SALib.sample import sobol as sobol_sample
from SALib.analyze import sobol
import pandas as pd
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

avg_over = 10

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

# -----------------------
# sobol analysis settings
# -----------------------
T_seasonal, win_length, win_start, lambda_sum, lambda_win = NorthMidwest()
NAME_APPEND = "NMW"

time = 365*20  # total days (20 years)

frac_infected = 0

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
    # ensure folder to save in exists
    os.makedirs(FIGURES_DIR, exist_ok=True)

    problem = {
        "num_vars": 8,
        # Formatted cleanly to match LaTeX parameter standards
        "names": [
            r"$\alpha_{\mathrm{inf}}$", r"$\beta_{\mathrm{inf}}$", r"$\delta$",
            r"$T_{\mathrm{inf}}$", r"$\sigma_{\mathrm{res}}$", r"$r_{\mathrm{gain}}$", r"$k_{\mathrm{imm}}$",
            r"$\theta_{\mathrm{imm}}$"
        ],
        "bounds": [
            [1, 5],
            [2, 10],
            [0.005, 0.05],
            [10, 40],
            [0, 0.8],
            [0, 1],
            [0.1, 10],
            [0, 30],
        ],
    }

    num_samples = 2**12 #2**12 for large runs
    param_values = sobol_sample.sample(problem, num_samples, calc_second_order=False)

    Y_Pmax = np.zeros(len(param_values))
    Y_Sfinal = np.zeros(len(param_values))
    Y_Mfinal = np.zeros(len(param_values))
    Y_SCperIC = np.zeros(len(param_values))

    parameters = sample_params()

    for i, row in enumerate(param_values):
        for name, val in zip(problem["names"], row):
            # map back parameter dictionary keys correctly
            raw_keys = ["alpha_inf", "beta_inf", "delta", "T_inf", "sigma_res", "res_gain", "k_imm", "theta_imm"]
            for r_key, p_name in zip(raw_keys, problem["names"]):
                if p_name == name:
                    parameters[r_key] = max(1.0, val) if r_key == "alpha_inf" else val

        history_avg = history_avg_zeros.copy()
        for j in range(avg_over):
            history = simulate(make_initial_state(Hi_list, frac_infected), time, parameters, False)
            for key in history_avg:
                history_avg[key] += np.array(history[key])

        for key in history_avg:
            history_avg[key] /= avg_over   

        history_avg["SC"] = history["SC"] 

        m = compute_metrics(history_avg, Hi_list, frac_infected)
        Y_Pmax[i]   = m["P_max"]
        Y_Sfinal[i] = m["S_final"]
        Y_Mfinal[i] = m["M_final"]
        Y_SCperIC[i]     = m["SC_per_index_case"]

        if i % 10 == 0:
            print(f"Sobol run {i}/{len(param_values)}")

    Si_P = sobol.analyze(problem, Y_Pmax, calc_second_order=False, print_to_console=False)
    Si_S = sobol.analyze(problem, Y_Sfinal, calc_second_order=False, print_to_console=False)
    Si_M = sobol.analyze(problem, Y_Mfinal, calc_second_order=False, print_to_console=False)
    Si_SCperIC = sobol.analyze(problem, Y_SCperIC, calc_second_order=False, print_to_console=False)

    sobol_data = {
        "Parameter": [n.replace('$', '').replace('\\', '') for n in problem["names"]],
        "SCperIC_S1": Si_SCperIC["S1"], "SCperIC_S1_conf": Si_SCperIC["S1_conf"],
        "SCperIC_ST": Si_SCperIC["ST"], "SCperIC_ST_conf": Si_SCperIC["ST_conf"],
        "Pmax_S1": Si_P["S1"], "Pmax_S1_conf": Si_P["S1_conf"],
        "Pmax_ST": Si_P["ST"], "Pmax_ST_conf": Si_P["ST_conf"],
        "Sfinal_S1": Si_S["S1"], "Sfinal_S1_conf": Si_S["S1_conf"],
        "Sfinal_ST": Si_S["ST"], "Sfinal_ST_conf": Si_S["ST_conf"],
        "Mfinal_S1": Si_M["S1"], "Mfinal_S1_conf": Si_M["S1_conf"],
        "Mfinal_ST": Si_M["ST"], "Mfinal_ST_conf": Si_M["ST_conf"],
    }
    
    df_sobol = pd.DataFrame(sobol_data)
    csv_path = os.path.join(FIGURES_DIR, "sobol_analysis_data.csv")
    df_sobol.to_csv(csv_path, index=False)

    def plot_single_sobol(Si, problem, title, filename):
        names = problem["names"]
        x = np.arange(len(names))
        width = 0.38
        
        fig, ax = plt.subplots(figsize=(6.5, 4.5))
        
        ax.bar(x - width/2, Si["S1"], width, label=r"First-order ($S_1$)",
               color=COLORS["Sobol_S1"], yerr=Si["S1_conf"], capsize=3, error_kw={"lw":0.8, "color":"#333333"})
        ax.bar(x + width/2, Si["ST"], width, label=r"Total-order ($S_T$)",
               color=COLORS["Sobol_ST"], yerr=Si["ST_conf"], capsize=3, error_kw={"lw":0.8, "color":"#333333"})
        
        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=25, ha="right", fontsize=9)
        ax.set_ylabel("Sobol Sensitivity Index")
        ax.set_title(title, fontweight='bold')
        ax.legend(frameon=True, facecolor='white', edgecolor='#cccccc', fontsize=8)
        ax.set_ylim(0, 1.05)
        ax.grid(axis="y", alpha=0.5)

        out_path = os.path.join(FIGURES_DIR, filename)
        fig.savefig(out_path, bbox_inches="tight", pad_inches=0.1)
        plt.close(fig)

    plot_single_sobol(Si_SCperIC, problem, r"Sensitivity: Secondary Cases per Initial Infection", f'sobol_SCperIC_{NAME_APPEND}.pdf')
    plot_single_sobol(Si_P, problem, r"Sensitivity: Peak Prevalence ($P_{\max}$)", f'sobol_Pmax_{NAME_APPEND}.pdf')
    plot_single_sobol(Si_S, problem, r"Sensitivity: Final Persistence ($S_{\text{final}}$)", f'sobol_Sfinal_{NAME_APPEND}.pdf')
    plot_single_sobol(Si_M, problem, r"Sensitivity: Final Mortality ($M_{\text{final}}$)", f'sobol_Mfinal_{NAME_APPEND}.pdf')
    

if __name__ == "__main__":
    main()
