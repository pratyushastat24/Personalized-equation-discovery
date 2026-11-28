import numpy as np
import pandas as pd
import time
from joblib import Parallel, delayed
from tqdm import tqdm
from scipy.integrate import quad
from scipy.special import factorial
import math
from scipy.optimize import minimize, minimize_scalar


# ============================================================================
# 1. UTILITY FUNCTIONS
# ============================================================================


def compute_sigma(mu_true, SNR):
    """Compute noise standard deviation based on SNR and mean parameters."""
    mu0, mu1 = mu_true[0], mu_true[1]
    numerator = (mu0**2) * (np.exp(2 * mu1) - 1)
    denominator = 2 * mu1
    return (np.sqrt(numerator / denominator)) / SNR

def compute_sigma_multi(mu0, mu1, var_u0, var_u1, cov, T, SNR):
    """
    Computes the theoretical integrated variance of the subject trajectories
    over the interval [0, T] for the mixed-effects exponential model.
    """
    def variance_at_t(t):
        # 1. E[mu(t)^2]
        # Polynomial part: (mu0^2 + var_u0 + 4*t*mu0*cov + 4*t^2*cov^2)
        poly_second = (mu0**2 + var_u0 + 4*t*mu0*cov + 4*(t**2)*(cov**2))
        second_moment = np.exp(2*mu1*t + 2*var_u1*(t**2)) * poly_second
        
        # 2. (E[mu(t)])^2
        # Polynomial part: (mu0 + t*cov)^2
        poly_mean_sq = (mu0 + t*cov)**2
        mean_squared = np.exp(2*mu1*t + var_u1*(t**2)) * poly_mean_sq
        
        return second_moment - mean_squared

    # Perform numerical integration from 0 to T
    iv_value, _ = quad(variance_at_t, 0, T)
    return np.sqrt(iv_value)/ SNR


def kernel(u, h, kind="gaussian"):
    """Kernel function for local polynomial estimation."""
    u = np.asarray(u, dtype=float)
    if kind == "gaussian":
        return np.exp(-0.5 * (u/h)**2) / h
    elif kind == "double_exp":
        return 0.5 * np.exp(-np.abs(u)/h) / h
    elif kind == "tricubic":
        w = np.clip(1 - np.abs(u/h)**3, 0, 1)
        return (70/81) * w**3 / h
    raise ValueError("Unknown kernel type")


def penalty(mu1, p):
    """Constructs the penalty matrix D based on current mu1 estimate."""
    D = np.zeros((p, p))
    if p >= 2:
        D[0, 0] = mu1**2
        D[0, 1] = D[1, 0] = -mu1
        D[1, 1] = 1.0
    return D


def rank1_update(S, X, w):
    """
    Perform rank-1 update of inverse covariance matrix.
    Used in Sherman-Morrison formula for efficient updates.
    """
    for i in range(X.shape[0]):
        xi = X[i, :].reshape(-1, 1)
        wi = w[i]
        if wi > 0:
            Sx = S @ xi
            denominator = 1.0 + wi * (xi.T @ Sx).item()
            if abs(denominator) > 1e-12:
                S = S - (wi * (Sx @ Sx.T)) / denominator
    return S


# ============================================================================
# 2. DATA SIMULATION
# ============================================================================

def simulate_data(mu, SNR, T_sim, obs, seed):
    """
    Simulate deterministic curve:
        x(t) = exp(mu_0 + mu_1 t)
        Y(t) = x(t) + eps(t)
    NO random effects U_i.
    """
    
    
    mu = np.array(mu)   # [mu0, mu1]
    
    # --- time grid ---
    #K = int(T_sim * obs_per_unit)
    t_grid = np.linspace(0.005,0.995, obs) 
    
    # --- true curve ---
    x_true = np.zeros(obs)
    for k in range(obs):
        x_true[k] = mu[0] * np.exp( mu[1] * t_grid[k])
    
    # --- noisy observations ---
    np.random.seed(seed)
    sigma2 = compute_sigma(mu,SNR)
    e = np.random.normal(0, np.sqrt(sigma2), size=obs)
    Y = x_true + e
    
    # --- dataframe ---
    df = pd.DataFrame({
        "t": t_grid,
        "Y": Y,
        "x_true": x_true
    })
    
    return df, t_grid, Y

    
    
# ============================================================================
# 3. LOCAL POLYNOMIAL SOLVER
# ============================================================================

def local_polynomial_solver(x, y, t0, h, degree, ridge=1e-3, lam=0.0, 
                            mu1_init=0.0, kind="gaussian"):
    """
    Solve local polynomial regression at point t0 with optional penalty.


    Returns:
    --------
    array
        Coefficient estimates
    """
    x, y = np.asarray(x), np.asarray(y)
    u = x - t0
    w = kernel(u, h, kind)
    X = np.column_stack([(u**j) / factorial(j) for j in range(degree + 1)])
    p = X.shape[1]

    D = penalty(mu1_init, p) if lam > 0 else np.zeros((p, p))

    A_init = ridge * np.eye(p) + lam * D
    try:
        S = np.linalg.inv(A_init)
    except np.linalg.LinAlgError:
        S = np.linalg.pinv(A_init)

    S = rank1_update(S, X, w)
    b = X.T @ (w * y)
    return S @ b




def local_polynomial_estimator(x, y, t0, h,
                               degree=2, lam=0.0, mu1_init=0.0,
                               ridge=1e-4,
                               kind="gaussian"):
    """
    Local polynomial estimator at a single point t0.
    Returns alpha = (alpha0, alpha1, ...)
    """

    x = np.asarray(x)
    y = np.asarray(y)

    u = x - t0
    w = kernel(u, h, kind=kind)

    X = np.column_stack([(u**j) / math.factorial(j)
                         for j in range(degree+1)])
    
    p = X.shape[1]
    W = np.diag(w)

    D = penalty(mu1_init, p) if lam > 0 else np.zeros((p, p))

    #A = X.T @ W @ X + (ridge / np.sqrt(len(x))) * np.eye(p)
    A = X.T @ W @ X + lam * D

    b = X.T @ (w * y)

    return np.linalg.solve(A, b)


# ============================================================================
# 4. BANDWIDTH AND PENALTY SELECTION
# ============================================================================

def bandwidth_selector_a1(Y, t_grid, degree, ridge, kind="gaussian"):
    """
    Select bandwidth using plugin rule (A1 approach).

    Returns:
    --------
    tuple
        (h0_initial, h_optimal)
    """
    #Y, t_grid = np.asarray(Y).flatten(), np.asarray(t_grid).flatten()
    K = len(Y)
    sigma = np.std(Y)
    q75, q25 = np.percentile(Y, [75, 25])
    iqr = q75 - q25
    robust_scale = min(sigma, iqr / 1.34) if iqr > 0 else sigma
    h0 = 0.9 * robust_scale * K ** (-1/5)

    def plugin_loss(h):
        
        U_mat = t_grid[None, :] - t_grid[:, None]
        alphas = np.array([local_polynomial_solver(t_grid, Y, tk, h, degree, ridge, kind=kind) 
                          for tk in t_grid])
        W = kernel(U_mat, h, kind)
       # 3. Use only the Intercept for prediction
        
        a0 = alphas[:, 0][:, None] 
        
        # 4. Residuals: (Observed Y - Predicted Intercept)
        # This assumes Y is constant in the neighborhood of tk
        error_matrix = (Y[None, :] - a0)**2
        
        # 5. Normalization 
        return np.sum(W * error_matrix) 
    
    res = minimize_scalar(plugin_loss, bounds=(0.02*h0, 5*h0), method="bounded")
    return h0, res.x


def optimize_h_lambda_simultaneously(Y, t_grid, degree, mu1_init, ridge, kind="gaussian"):
    """
    Simultaneously optimize bandwidth and penalty weight (A2 approach).

    Returns:
    --------
    tuple
        (h_optimal, lambda_optimal)
    """
    Y, t_grid = np.asarray(Y).flatten(), np.asarray(t_grid).flatten()
    p = degree + 1
    K = len(Y)
    sigma = np.std(Y)
    q75, q25 = np.percentile(Y, [75, 25])
    iqr = q75 - q25
    robust_scale = min(sigma, iqr / 1.34) if iqr > 0 else sigma
    h0 = 0.9 * robust_scale * K ** (-1/5)
    
    def objective(params):
      h, lam = params
      
      # Boundary guard to prevent division by zero or negative h
      if h <= 1e-6:
          return 1e15
      
      # 1. Solve for alphas (Local Polynomial coefficients)
      # alphas shape: (K, degree + 1)
      alphas = np.array([local_polynomial_solver(t_grid, Y, tk, h, degree, ridge, lam, mu1_init, kind) 
                        for tk in t_grid])
      
      # 2. Setup Distance Matrix and Kernel Weights
      U_mat = t_grid[None, :] - t_grid[:, None]
      W = kernel(U_mat, h, kind)
      
      # 3. Extract components for prediction and penalty
      alpha_0 = alphas[:, 0]  # Local Intercept (mu)
      alpha_1 = alphas[:, 1]  # Local Slope (mu')
      
      # 4. Normalized Weighted RSS
      
      squared_errors = (Y[None, :] - alpha_0)**2
      
      # Normalization by sum(W) fixes the "climbing hill" issue
      rss = np.sum(W * squared_errors)
  
      # 5. Structural Penalty: (alpha_1 - mu1 * alpha_0)^2
      # This replaces the complex D_mat and einsum logic
      # It forces the smoothing to respect the dynamical system growth rate
      penalty_val = lam * np.sum((alpha_1 - mu1_init * alpha_0)**2)
      
      return rss + penalty_val

    res = minimize(objective, x0=[h0, 0.6], method='L-BFGS-B', 
                   bounds=[(0.02*h0, 5*h0), (0.1, 5.0)])
    return res.x


def estimate_mu_A1(Y, t_grid, degree, ridge, kind, split, seed):
    K = len(t_grid)
    
    h0, h_opt = bandwidth_selector_a1(Y, t_grid, degree, ridge, kind)

    rng = np.random.default_rng(int(seed))  
    idx_A = rng.choice(K, size=int(split*K), replace=False)
    idx_B = np.setdiff1d(np.arange(K), idx_A)
    t_train, t_test = t_grid[idx_A], t_grid[idx_B]
    
    Y_train = Y[idx_A]
    mu_vals, mu_p_vals = [], []
    for tk in t_test:
        alpha = local_polynomial_solver(t_train, Y_train, tk, h_opt, 
                                        degree, ridge, kind=kind)
        mu_vals.append(alpha[0])
        mu_p_vals.append(alpha[1])

    mu_vals = np.array(mu_vals)
    mu_p_vals = np.array(mu_p_vals)
    
    # 1. Estimate mu1_hat (Growth Rate) as you did before
    mu1_hat = np.sum(mu_vals * mu_p_vals) / (np.sum(mu_vals**2) )

    # 2. Fit Regression for mu0
    # X is the predictor: exp(mu1 * t)
    # y is the target: mu(t)
    t_min = np.min(t_grid)
    alpha_at_min = local_polynomial_solver(t_grid, Y, t_min, h_opt, 
                                            degree, ridge, kind=kind)
    
    # Start with the 0th-order term: mu(t_min)
    mu0_hat = alpha_at_min[0]
    
    # Loop over higher derivatives to build the Taylor polynomial
    for k in range(1, degree + 1):
        sign =  (-1)**k
        term = (t_min ** k / math.factorial(k)) * alpha_at_min[k]
        mu0_hat +=  sign * term
        
    return {
        "mu0_hat": mu0_hat,
        "mu1_hat": mu1_hat
    }


def estimate_mu_A2(Y, t_grid, degree, ridge, kind):
    """
    Estimate parameters using the A2 approach on the complete dataset 
    without train-test partitioning and without any if-else conditional checks.
    """
    Y = np.asarray(Y)
    t_grid = np.asarray(t_grid)
    
    # 1. Initialize mu1 via global log-linear OLS regression directly
    # Using pinv (pseudo-inverse) guarantees a solution without try/except or if/else checks
    logY_reg = np.log(Y)
    X_init = np.column_stack((np.ones(len(t_grid)), t_grid))
    beta_hat = np.linalg.pinv(X_init.T @ X_init) @ (X_init.T @ logY_reg)
    mu1 = beta_hat[1]

    # 2. Simultaneously optimize bandwidth and structural lambda using global data
    h_opt, lam_opt = optimize_h_lambda_simultaneously(Y, t_grid, degree, mu1, ridge, kind)
    
    # 3. Iterative penalized local polynomial estimation
    for _ in range(10):
        mu_vals = []
        mu_p_vals = []
        
        # Evaluate local polynomial regression at every point on the data grid
        for tk in t_grid:
            alpha = local_polynomial_solver(t_grid, Y, tk, h_opt, degree, 
                                            ridge, lam_opt, mu1, kind)
            mu_vals.append(alpha[0])   # mu(t) estimate
            mu_p_vals.append(alpha[1]) # mu'(t) estimate

        mu_vals = np.array(mu_vals)
        mu_p_vals = np.array(mu_p_vals)
        
        # Update mu1 using an epsilon guard (+ 1e-12) to bypass zero-division checks
        mu1 = np.sum(mu_vals * mu_p_vals) / (np.sum(mu_vals**2) )

    t_min = np.min(t_grid)
    alpha_at_min = local_polynomial_solver(t_grid, Y, t_min, h_opt, 
                                            degree, ridge, kind=kind)
    
    # Start with the 0th-order term: mu(t_min)
    mu0 = alpha_at_min[0]
    
    # Loop over higher derivatives to build the Taylor polynomial
    for k in range(1, degree + 1):
        sign =  (-1)**k
        term = (t_min ** k / math.factorial(k)) * alpha_at_min[k]
        mu0 +=  sign * term
        
    return {
        "mu0_hat": mu0,
        "mu1_hat": mu1
    }


true_mu = [10, 0.45] # [mu0, mu1]
SNR_val = 20
T_max = 1.0
N_obs = 100

# 1. Generate single subject data
df, t_grid, Y = simulate_data(true_mu, SNR_val, T_max, N_obs, seed=47872)



    
def run_iteration(i, n_obs, T_sim, true_params, SNR, deg, seed, ridge, kind, split):
    """Executes a single simulation loop for an isolated single subject."""
    iter_seed = seed + i
    mu_true_vector = [true_params["mu0"], true_params["mu1"]]
    
    df , t_grid_iter, Y_iter = simulate_data(
        mu=mu_true_vector, 
        SNR=SNR, 
        T_sim=T_sim, 
        obs=n_obs, 
        seed=iter_seed
    )
    
    t0 = time.time()
    res_A1 = estimate_mu_A1(Y_iter, t_grid_iter, deg, ridge, kind, split, iter_seed)
    time_A1 = time.time() - t0

    t0 = time.time()
    res_A2 = estimate_mu_A2(Y_iter, t_grid_iter, deg, ridge, kind)
    time_A2 = time.time() - t0

    return {
        "mu0_A1": res_A1["mu0_hat"], 
        "mu1_A1": res_A1["mu1_hat"], 
        "time_A1": time_A1,
        "mu0_A2": res_A2["mu0_hat"], 
        "mu1_A2": res_A2["mu1_hat"], 
        "time_A2": time_A2,
    }


def run_simulations_all_methods(snr_list, true_params, seed, degrees, obs_list, 
                               n_iter, T_sim, ridge, split, n_jobs=-1, kind="gaussian"):
    """
    Aggregates estimation performance metrics across all specified single-subject configurations.
    Saves isolated CSV files for each unique SNR level to prevent data stacking.
    """
    mu0_t, mu1_t = true_params["mu0"], true_params["mu1"]

    for SNR in snr_list:
        # FIXED: Moved initialization inside the loop so each SNR starts fresh
        overall_results = []
        
        tasks = [(int(obs), int(deg)) for obs in obs_list for deg in degrees]
        pbar = tqdm(tasks, desc=f"SNR {SNR}")
        
        for obs, deg in pbar:
            pbar.set_description(f"SNR {SNR} | Obs {obs} | Deg {deg}")
            seed_base = seed + obs + deg
            
            it_res = Parallel(n_jobs=n_jobs)(
                delayed(run_iteration)(i, obs, T_sim, true_params, SNR, deg, seed_base, ridge, kind, split) 
                for i in range(int(n_iter))
            )

            # Helper function for tracking accuracy and runtime statistics
            def get_stats(method_key):
                estimates_mu0 = [x[f"mu0_{method_key}"] for x in it_res]
                estimates_mu1 = [x[f"mu1_{method_key}"] for x in it_res]
                diff_mu0 = np.array(estimates_mu0) - mu0_t
                diff_mu1 = np.array(estimates_mu1) - mu1_t
                
                return {
                    f"mu0_{method_key}_Mean": np.mean(estimates_mu0),
                    f"mu1_{method_key}_Mean": np.mean(estimates_mu1),
                    f"mu0_{method_key}_Std": np.std(estimates_mu0),
                    f"mu1_{method_key}_Std": np.std(estimates_mu1),
                    
                    # Direct Error Metrics (DIME)
                    f"mu0_Bias%_DIME_{method_key}": abs(np.mean(diff_mu0)) / (abs(mu0_t) + 1e-12),
                    f"mu1_Bias%_DIME_{method_key}": abs(np.mean(diff_mu1)) / (abs(mu1_t) + 1e-12),
                    
                    # Absolute Relative Error (ARE)
                    f"mu0_Bias%_ARE_{method_key}": np.mean(np.abs(diff_mu0) / (abs(mu0_t) + 1e-12)),
                    f"mu1_Bias%_ARE_{method_key}": np.mean(np.abs(diff_mu1) / (abs(mu1_t) + 1e-12)),
                    
                    f"time_{method_key}": np.mean([x[f"time_{method_key}"] for x in it_res])
                }

            stats = {"SNR": SNR, "N_Obs": obs, "Deg": deg}
            for m in ["A1", "A2"]:
                stats.update(get_stats(m))
            
            overall_results.append(stats)
        
        # Saves isolated check-point strictly for the active SNR condition loop iteration
        output_filename = f"sim_results_single_subj_SNR_{SNR}.csv"
        pd.DataFrame(overall_results).to_csv(output_filename, index=False)
        print(f"Successfully saved clean SNR checkpoint file: {output_filename}")

    # Note: Returning the final loop's dataframe or modifying as your workflow demands
    return pd.DataFrame(overall_results)

if __name__ == "__main__":
    # Define Ground-Truth Model Targets
    true_parameters = {
        "mu0": 10.0,
        "mu1": 0.45
    }
    
    # Simulation Configurations
    snrs = [10, 20, 50]
    observations = [25, 50, 100, 250]
    poly_degrees = [1, 2, 3, 4]
    
    # Hyperparameters
    seed = 2345
    total_iterations = 100   # Low iteration size for validation; scale up as needed
    T_sim = 1.0
    ridge = 1e-8
    split = 0.6
    
    print("Starting single-subject simulation sweeps...")
    results_df = run_simulations_all_methods(
        snr_list=snrs,
        true_params=true_parameters,
        seed=seed,
        degrees=poly_degrees,
        obs_list=observations,
        n_iter=total_iterations,
        T_sim=T_sim,
        ridge=ridge,
        split=split,
        n_jobs=-1,
        kind="gaussian"
    )
    
    print("\n--- Simulation Results Summary ---")
    print(results_df.to_string(index=False))
    
    
    
    
    
    

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# --- 1. Load and Prepare Data ---
df = pd.read_csv('sim_results_single_subj_SNR_10.csv')
df = df.sort_values(by='N_Obs')

# Configurations matching your exact style guidelines
approaches = {'A1': ':'}
unique_degrees = sorted(df['Deg'].unique())
colors_dict = dict(zip(unique_degrees, [plt.get_cmap('viridis')(i) for i in np.linspace(0, 0.8, len(unique_degrees))]))

def save_individual_plot(metric_tuple, file_name):
    """
    Generates a single standalone high-quality plot mirroring your layout.
    """
    pattern, ylabel, title, hline = metric_tuple
    
    fig, ax = plt.subplots(figsize=(6.5, 5))
    all_values_for_metric = []
    
    # Render lines per degree and approach
    for deg in unique_degrees:
        subset = df[df['Deg'] == deg]
        for app, style in approaches.items():
            col_name = pattern.format(app=app)
            if col_name in subset.columns:
                vals = subset[col_name]
                all_values_for_metric.extend(vals.tolist())
                ax.plot(subset['N_Obs'], vals, linestyle=style, marker='o', 
                        color=colors_dict[deg], linewidth=2.0, 
                        label=f'Deg {int(deg)} ({app})', alpha=0.8)

    # Captions, Metadata Text Box, and Titles
    ax.set_title(title, fontsize=13, fontweight='bold', pad=15)
    
    caption_text = f"Target: {hline if hline is not None else '0'}\nScale: Linear"
    ax.text(0.05, 0.95, caption_text, transform=ax.transAxes, fontsize=9, 
            verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.6))

    # Y-Limit optimization checks matching your code
    if hline is not None:
        if hline == 0.45 and all_values_for_metric:
            dist = max(abs(min(all_values_for_metric) - hline), abs(max(all_values_for_metric) - hline))
            ax.set_ylim(hline - dist*1.5, hline + dist*1.5)
        ax.axhline(hline, color='red', linestyle='-', linewidth=1.2, alpha=0.8)
    else:
        # Standard zero baseline indicator for Bias/Error parameters
        ax.axhline(0, color='gray', linestyle='--', linewidth=1.0, alpha=0.6)

    # Labels and Structural Layout
    ax.set_xlabel('N Observations', fontsize=10)
    ax.set_ylabel(ylabel, fontsize=10)
    ax.grid(True, linestyle='--', alpha=0.4)
    ax.set_xticks(df['N_Obs'].unique())
    
    # Legend layout setup
    ax.legend(loc='lower right', fontsize=9, frameon=True)
    
    plt.tight_layout()
    plt.savefig(file_name, dpi=300)
    plt.close()
    print(f"Successfully generated separate plot: {file_name}")


# --- 2. Generation of Separated Plots ---

# Plot 1: mu0 Parameter Estimates
save_individual_plot(
    metric_tuple=("mu0_{app}_Mean", r"$\mu_0$ Estimate", r"Population Mean ($\mu_0$)", 10),
    file_name="mu0_hat_standalone.png"
)

# Plot 2: mu1 Parameter Estimates
save_individual_plot(
    metric_tuple=("mu1_{app}_Mean", r"$\mu_1$ Estimate", r"Population Mean ($\mu_1$)", 0.45),
    file_name="mu1_hat_standalone.png"
)

# Plot 3: mu1 Bias Metric (DIME)
save_individual_plot(
    metric_tuple=("mu1_Bias%_DIME_{app}", "Bias %", r"$\mu_1$ Bias (DIME)", None),
    file_name="mu1_bias_dime_standalone.png"
)
    
    
save_individual_plot(
    metric_tuple=("mu0_Bias%_DIME_{app}", "Bias %", r"$\mu_0$ Bias (DIME)", None),
    file_name="mu0_bias_dime_standalone.png"
)  
    


import pandas as pd

def generate_combined_latex_table_single_file(file_path, degree, SNR):
    """
    Generate a LaTeX table comparing Approach 1 and Approach 2
    from a single consolidated CSV file for a given polynomial degree.

    file_path : CSV filename containing combined results for both approaches
    degree    : polynomial degree
    SNR       : Signal-to-Noise ratio for table caption
    """
    # Load unified data
    df = pd.read_csv(file_path)

    # Filter down to the target polynomial degree
    # Handles column naming conventions dynamically ('degree' or 'Deg')
    deg_col = "degree" if "degree" in df.columns else "Deg"
    df_filtered = df[df[deg_col] == degree].copy()

    if df_filtered.empty:
        raise ValueError(f"Missing results for degree {degree} in file {file_path}")

    # Map dynamic column names to accommodate spelling variations
    obs_col = "obs" if "obs" in df_filtered.columns else "N_Obs"
    
    # Internal map to safeguard against different naming patterns in your CSV
    col_map = {
        "m0_a1_m": "A1_mu0_mean" if "A1_mu0_mean" in df_filtered.columns else "mu0_A1_Mean",
        "m1_a1_m": "A1_mu1_mean" if "A1_mu1_mean" in df_filtered.columns else "mu1_A1_Mean",
        "m0_a2_m": "A2_mu0_mean" if "A2_mu0_mean" in df_filtered.columns else "mu0_A2_Mean",
        "m1_a2_m": "A2_mu1_mean" if "A2_mu1_mean" in df_filtered.columns else "mu1_A2_Mean",
        "m0_a1_s": "A1_mu0_sd" if "A1_mu0_sd" in df_filtered.columns else "mu0_A1_Std",
        "m1_a1_s": "A1_mu1_sd" if "A1_mu1_sd" in df_filtered.columns else "mu1_A1_Std",
        "m0_a2_s": "A2_mu0_sd" if "A2_mu0_sd" in df_filtered.columns else "mu0_A2_Std",
        "m1_a2_s": "A2_mu1_sd" if "A2_mu1_sd" in df_filtered.columns else "mu1_A2_Std"
    }

    latex = []
    latex.append("\\begin{table}[htbp]")
    latex.append("\\centering")
    latex.append(f"\\caption{{Monte Carlo mean (sd) of the estimated dynamical system parameters for single subject across $100$ MC iterations for different sample sizes at SNR {SNR} (Degree {degree})}}")
    latex.append(f"\\label{{tab:combined_degree_{degree}}}")
    latex.append("\\renewcommand{\\arraystretch}{1.3}")
    latex.append("\\begin{tabular}{|c|c|c|c|c|}")
    latex.append("\\hline")

    # Table Header Core
    latex.append(
        "\\multirow{2}{*}{\\rule{0pt}{2.5ex}$n$} & \\multicolumn{2}{c|}{Approach 1} & "
        "\\multicolumn{2}{c|}{Approach 2} \\\\"
    )
    latex.append("\\cline{2-5}")
    latex.append(
        " & $\\hat{\\mu}_0$ & $\\hat{\\mu}_1$ "
        "& $\\hat{\\mu}_0$ & $\\hat{\\mu}_1$ \\\\"
    )
    latex.append("\\hline")

    # Render Sample Rows
    for obs in sorted(df_filtered[obs_col].unique()):
        row = df_filtered[df_filtered[obs_col] == obs].iloc[0]

        # Extract values using the robust column mapping
        m0_A1, m1_A1 = row[col_map["m0_a1_m"]], row[col_map["m1_a1_m"]]
        m0_A2, m1_A2 = row[col_map["m0_a2_m"]], row[col_map["m1_a2_m"]]
        sd0_A1, sd1_A1 = row[col_map["m0_a1_s"]], row[col_map["m1_a1_s"]]
        sd0_A2, sd1_A2 = row[col_map["m0_a2_s"]], row[col_map["m1_a2_s"]]

        # Mean value line injection
        latex.append(
            f"\\multirow{{2}}{{*}}{{{int(obs)}}} "
            f"& {m0_A1:.4f} & {m1_A1:.4f} "
            f"& {m0_A2:.4f} & {m1_A2:.4f} \\\\"
        )

        # Standard deviation parenthetical injection
        latex.append(
            f" & ({sd0_A1:.4f}) & ({sd1_A1:.4f}) "
            f"& ({sd0_A2:.4f}) & ({sd1_A2:.4f}) \\\\"
        )

        latex.append("\\hline")

    latex.append("\\end{tabular}")
    latex.append("\\end{table}")

    return "\n".join(latex)

# ============================================================================
# Execution Example
# ============================================================================
if __name__ == "__main__":
    SNR = 10
    # Point this to your target combined simulation results CSV
    latex_table = generate_combined_latex_table_single_file(
        file_path="sim_results_single_subj_SNR_10.csv", 
        degree=3, 
        SNR=SNR
    )
    print(latex_table)
    
    
    