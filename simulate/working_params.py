# ------------------------------------------
# INFORMATION ABOUT PARAMETERS + BASIC SETUP
# ------------------------------------------

# ------------------------------------------
# set up initial population based on species
# ------------------------------------------

def tricolor_values():
    tricolor_cluster_sizeMIN = 1
    tricolor_cluster_sizeMAX = 2
    tricolor_T_TBD = 4.1
    tricolor_T_AD = 88.5/1440

    return (tricolor_cluster_sizeMIN, tricolor_cluster_sizeMAX, tricolor_T_TBD, tricolor_T_AD)

def bigbrown_values():
    bigbrown_cluster_sizeMIN = 1
    bigbrown_cluster_sizeMAX = 9
    bigbrown_T_TBD = 3.3
    bigbrown_T_AD = 5/24

    return (bigbrown_cluster_sizeMIN, bigbrown_cluster_sizeMAX, bigbrown_T_TBD, bigbrown_T_AD)

# ----------------------------
# disease-governing parameters
# ----------------------------

def disease_params():
    # INFECTION PATHWAYS
    alpha_inf, beta_inf = 5, 2                  # infected variables for beta distribution
                                                # chance a hibernating bat gets infected (given that PD is on) on any given day
                                                # low: alpha = 1, beta = 10
                                                # moderate: alpha = 2, beta = 5
                                                # high: alpha = 5, beta = 2

    delta = 0.05                                # P. destructans decay rate, considered in [0.005, 0.03]
    shed = 0.5                                  # spore units shed per infected bat per day, considered in [0,1] (1.0 = old behaviour)

    # DEATH OR RECOVERY PATHWAYS
    T_inf = 30                                  # approximate time in dayseach bat spends infirm before recovering or dying, 
                                                # considered in [10, 40]

    # -----------------
    # types of immunity
    # -----------------

    sigma_res = 0.2                             # hereditary resistance of newborn, corresp. w/ rand.normalvariate(0, X)
    k_imm, theta_imm = 1, 1                     # number of days spent in recovery before re-infection is possible
                                                # corresp. w/ Gamma(k_imm, theta_imm)
    res_gain = 0.02                             # resistance AFTER recovery

    return alpha_inf, beta_inf, delta, T_inf, sigma_res, k_imm, theta_imm, res_gain, shed

# -----------------------------
# location-dependent parameters
# -----------------------------

def NorthMidwest():
    T_seasonal = 63
    win_length = 172
    win_start = 288
    lambda_sum = 0.000305
    lambda_win = 0.000006

    return T_seasonal, win_length, win_start, lambda_sum, lambda_win

def SouthMidwest():
    T_seasonal = 55
    win_length = 160
    win_start = 280
    lambda_sum = 0.000325
    lambda_win = 0.000005
    
    return T_seasonal, win_length, win_start, lambda_sum, lambda_win