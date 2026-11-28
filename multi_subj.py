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



def simulate_mixed_data(
    mu0,
    mu1,
    var_u0,
    var_u1,
    corr_u01,
    n_subjects,
    n_obs,
    T,
    SNR,
    seed,
    lambda_penalty=0.01   # λ multiplier
):
    """
    Simulate exponential mixed-effects model with additive Gaussian noise.

    If Y becomes negative, replace with:
        Y = lambda_penalty * exp(mu0)

    This keeps scale consistent with the model.
    """

    rng = np.random.default_rng(seed)

    # --- covariance matrix ---
    cov_u01 = corr_u01 * np.sqrt(var_u0 * var_u1)
    Sigma = np.array([
        [var_u0, cov_u01],
        [cov_u01, var_u1]
    ])

    # --- random effects ---
    U = rng.multivariate_normal(
        mean=[0.0, 0.0],
        cov=Sigma,
        size=n_subjects
    )

    rows = []

    mu_true = [mu0, mu1]
    sigma_eps = compute_sigma_multi(mu0, mu1, var_u0, var_u1, cov_u01, T, SNR)

    # model-based penalty level
    penalty_value = lambda_penalty * np.exp(mu0)

    for i in range(n_subjects):

        u0, u1 = U[i]

        
        #t_grid = np.concatenate(([0.0], np.sort(rng.uniform(0, T, size=n_obs - 1))))
        
        
        t_grid = np.linspace(0.005,0.995, n_obs) 

        
        x_true = (mu0 + u0) * np.exp( (mu1 + u1) * t_grid)

        # Additive Gaussian noise
        noise = rng.normal(0, sigma_eps, size=n_obs)
        Y = x_true + noise

        # ----------------------------
        # Apply model-based penalty
        # ----------------------------
        negative_mask = Y <= 0
        if np.any(negative_mask):
            Y[negative_mask] = penalty_value

        for j in range(n_obs):
            rows.append({
                "id": i,
                "t": t_grid[j],
                "Y": Y[j],
                "x_true": x_true[j],
                "u0": u0,
                "u1": u1
            })

    df = pd.DataFrame(rows)

    return df
    

    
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
    
    res = minimize_scalar(plugin_loss, bounds=(0.002*h0, 0.01*h0), method="bounded")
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
                   bounds=[(0.002*h0, 0.01*h0), (0.1, 5.0)])
    return res.x


def estimate_mu_A1(Y, t_grid, h_opt, degree, ridge, kind, split, seed):
    K = len(t_grid)
    
    rng = np.random.default_rng(int(seed))  
    idx_A = rng.choice(K, size=int(split*K), replace=False)
    idx_B = np.setdiff1d(np.arange(K), idx_A)
    t_test = t_grid[idx_B]

    mu_vals, mu_p_vals = [], []
    for tk in t_test:
        alpha = local_polynomial_solver(t_grid[idx_A], Y[idx_A], tk, h_opt, 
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
    #X_reg = np.exp(mu1_hat * t_test)
    
    
    #mu0_hat = np.mean(mu_vals/ X_reg)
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


def estimate_mu_A2(Y, t_grid, h_opt, lam_opt, degree, mu1_init, ridge, kind):
    """
    Estimate parameters using A2 approach (iterative penalized estimation).


    Returns:
    --------
    dict
        Dictionary with mu0_hat and mu1_hat
    """
    mu1 = mu1_init
    for _ in range(10):
        mu_vals, mu_p_vals = [], []
        for tk in t_grid:
            alpha = local_polynomial_solver(t_grid, Y, tk, h_opt, degree, 
                                           ridge, lam_opt, mu1, kind)
            mu_vals.append(alpha[0])
            mu_p_vals.append(alpha[1])

        mu_vals = np.array(mu_vals)
        mu_p_vals = np.array(mu_p_vals)
        mu1 = np.sum(mu_vals * mu_p_vals) / (np.sum(mu_vals**2) )

    #X_reg = np.exp(mu1 * t_grid)
    
    
    #mu0 = np.mean(mu_vals/ X_reg)
    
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


def estimate_parameters_A1(df, degree, ridge, kind, split, seed):
    """
    Estimate subject-specific parameters sequentially.
    Parallelism is handled by the outer iteration loop.
    """
    # Bandwidth selection on pooled data
    #h0, h_opt = bandwidth_selector_a1(df["Y"].values, df["t"].values, degree, ridge, kind)

    # Use mean curve for bandwidth selection to increase speed and stability
    t_grid = np.sort(df["t"].unique())
    
    # 2. Calculate the mean Y at each of those time points
    y_mean = df.groupby("t")["Y"].mean().values

    # 3. Bandwidth selection using the population mean curve
    _, h_opt = bandwidth_selector_a1(y_mean, t_grid, degree, ridge, kind)
    
    ids = df["id"].unique()

    # Simple sequential list comprehension (No joblib overhead)
    res = [
        estimate_mu_A1(
            df[df["id"] == sid]["Y"].values,
            df[df["id"] == sid]["t"].values,
            h_opt,
            degree,
            ridge,
            kind,
            split,
            seed
        ) for sid in ids
    ]

    m0 = np.array([r["mu0_hat"] for r in res])
    m1 = np.array([r["mu1_hat"] for r in res])

    return {
        "mu0_hat": np.mean(m0),
        "mu0_SD": np.std(m0),
        "mu1_hat": np.mean(m1),
        "mu1_SD": np.std(m1),
        "Sigma_hat": np.cov(m0, m1)
    }


def estimate_parameters_A2(df, degree, ridge, kind):
    """
    Estimate subject-specific parameters sequentially using the mean curve
    for global parameter optimization.
    """
    # 1. Extract the shared time grid and calculate population mean Y
    # Grouping by 't' ensures y_mean aligns with sorted unique time points
    t_grid = np.sort(df["t"].unique())
    y_mean = df.groupby("t")["Y"].mean().values

    # 2. Initial log-linear fit for mu1 starting value
    mu1_start = np.polyfit(t_grid, np.log(y_mean.clip(min=1e-8)), 1)[0]
    
    # 3. Simultaneous optimization of h and lambda using the mean curve
    # This is much faster than using pooled data
    h_opt, lam_opt = optimize_h_lambda_simultaneously(
        y_mean, t_grid, degree, mu1_start, ridge, kind
    )

    # 4. Estimate parameters for each subject sequentially
    ids = df["id"].unique()
    res = [
        estimate_mu_A2(
            df[df["id"] == sid]["Y"].values,
            df[df["id"] == sid]["t"].values,      # Optimized: pass the shared grid directly
            h_opt,
            lam_opt,
            degree,
            mu1_start,
            ridge,
            kind
        ) for sid in ids
    ]

    # 5. Aggregate results
    m0 = np.array([r["mu0_hat"] for r in res])
    m1 = np.array([r["mu1_hat"] for r in res])

    return {
        "mu0_i":m0,
        "mu1_i":m1,
        "mu0_hat": np.mean(m0),
        "mu0_SD": np.std(m0),
        "mu1_hat": np.mean(m1),
        "mu1_SD": np.std(m1),
        "Sigma_hat": np.cov(m0, m1)
    }


"""
def calculate_scaled_frob(Sigma_hat, true_params):

    Sigma_true = np.array([
        [true_params["sigma0"], true_params["cov"]],
        [true_params["cov"], true_params["sigma1"]]
    ])

    eig_h = np.linalg.eigvalsh(Sigma_hat)
    eig_t = np.linalg.eigvalsh(Sigma_true)

    scale = np.min(eig_t) / (np.max(eig_h))
    return  scale * np.linalg.norm(Sigma_hat - Sigma_true, ord="fro")
"""

def calculate_frob_variants(Sigma_hat, true_params):
    """
    Calculates package-based unscaled and scaled Frobenius norms cleanly without conditions.
    """
    Sigma_true = np.array([
        [true_params["sigma0"], true_params["cov"]],
        [true_params["cov"], true_params["sigma1"]]
    ])

    eig_h = np.linalg.eigvalsh(Sigma_hat)
    eig_t = np.linalg.eigvalsh(Sigma_true)

    # Vectorized scale factor calculation (adding eps to avoid absolute zero division boundaries)
    scale = np.min(eig_t) / (np.max(eig_h))
    frob_unscaled = np.linalg.norm(Sigma_hat - Sigma_true, ord="fro")
    
    return frob_unscaled, (scale * frob_unscaled), scale


"""
def run_iteration(i, n_subjects, n_obs, T_sim, true_params, SNR, deg, seed, ridge, kind, split):
    # 1. Simulate data for this specific iteration
    iter_seed = seed + i
    df_iter = simulate_mixed_data(
        mu0=true_params["mu0"], mu1=true_params["mu1"], 
        var_u0=true_params["sigma0"], var_u1=true_params["sigma1"], 
        corr_u01=true_params["corr"],
        n_subjects=n_subjects, n_obs=n_obs, T=T_sim, 
        SNR=SNR, seed=iter_seed
    )
    
    # 2. Timing the estimation approaches directly to avoid KeyErrors
    t0 = time.time()
    res_A1 = estimate_parameters_A1(df_iter, deg, ridge, kind, split, seed)
    time_A1 = time.time() - t0

    t0 = time.time()
    res_A2 = estimate_parameters_A2(df_iter, deg, ridge, kind)
    time_A2 = time.time() - t0


    # Function to extract Sigma components
    def get_sigma_elements(res_dict):
        S = res_dict["Sigma_hat"]
        return {
            "v0": S[0, 0], # Variance of mu0 (sigma0^2)
            "v1": S[1, 1], # Variance of mu1 (sigma1^2)
            "cov01": S[0, 1] # Covariance mu0, mu1
            
        }

    s1 = get_sigma_elements(res_A1)
    s2 = get_sigma_elements(res_A2)

    return {
        # A1 results
        "mu0_A1": res_A1["mu0_hat"], "mu1_A1": res_A1["mu1_hat"], 
        "mu0_std_A1": res_A1["mu0_SD"], "mu1_std_A1": res_A1["mu1_SD"],
        "v0_A1": s1["v0"], "v1_A1": s1["v1"], "cov_A1": s1["cov01"],
        "frob_A1": calculate_scaled_frob(res_A1["Sigma_hat"], true_params),
        "time_A1": time_A1,

        # A2 results
        "mu0_A2": res_A2["mu0_hat"], "mu1_A2": res_A2["mu1_hat"],
        "mu0_std_A2": res_A2["mu0_SD"], "mu1_std_A2": res_A2["mu1_SD"],
        "v0_A2": s2["v0"], "v1_A2": s2["v1"], "cov_A2": s2["cov01"],
        "frob_A2": calculate_scaled_frob(res_A2["Sigma_hat"], true_params),
        "time_A2": time_A2,

       
    }
    

def run_simulations_all_methods(snr_list, true_params, seed, degrees, obs_list, 
                               n_subjects, n_iter, T_sim, ridge, 
                               split, n_jobs=-1, kind="gaussian"):
    
    mu0_t, mu1_t = true_params["mu0"], true_params["mu1"]
    v0_t, v1_t, cov_t = true_params["sigma0"], true_params["sigma1"], true_params["cov"]

    for SNR in snr_list:
        overall_results = []
        
        tasks = [(int(obs), int(deg)) for obs in obs_list for deg in degrees]
        
        # Outer progress bar for the overall SNR progress
        pbar = tqdm(tasks, desc=f"SNR {SNR}")
        
        for obs, deg in pbar:
            # Update the description dynamically to show current Obs and Degree
            pbar.set_description(f"SNR {SNR} | Obs {obs} | Deg {deg}")
            
            seed_base = seed + obs + deg
            
            # Parallel execution
            # Note: We remove tqdm from here to keep the console clean
            it_res = Parallel(n_jobs=n_jobs)(
                delayed(run_iteration)(i, n_subjects, obs, T_sim, true_params, SNR, deg, seed_base, ridge, kind, split) 
                for i in range(int(n_iter))
            )

            # Helper function for statistics
            # Inside run_simulations_all_methods, update get_stats:
            def get_stats(method_key):
                estimates_mu0 = [x[f"mu0_{method_key}"] for x in it_res]
                estimates_mu1 = [x[f"mu1_{method_key}"] for x in it_res]
                diff_mu0 = np.array(estimates_mu0) - mu0_t
                diff_mu1 = np.array(estimates_mu1) - mu1_t
                
                # New Sigma component aggregations
                v0_list = [x[f"v0_{method_key}"] for x in it_res]
                v1_list = [x[f"v1_{method_key}"] for x in it_res]
                cov_list = [x[f"cov_{method_key}"] for x in it_res]
                diff_v0 = np.array(v0_list) - v0_t
                diff_v1 = np.array(v1_list) - v1_t
                diff_cov = np.array(cov_list) - cov_t
                
                frob = diff_v0**2 + diff_v1**2 + (2 * diff_cov**2)
                
                return {
                    f"mu0_{method_key}_Mean": np.mean(estimates_mu0),
                    f"mu1_{method_key}_Mean": np.mean(estimates_mu1),
                    f"mu0_{method_key}_Std": np.mean([x[f"mu0_std_{method_key}"] for x in it_res]),
                    f"mu1_{method_key}_Std": np.mean([x[f"mu1_std_{method_key}"] for x in it_res]),
                    
                    f"Frob_Mean_manual{method_key}": np.mean(frob),

                    f"Frob_Mean_{method_key}": np.mean([x[f"frob_{method_key}"] for x in it_res]),

                    # Output Sigma values separately
                    f"Var_u0_{method_key}": np.mean(v0_list),
                    f"Var_u1_{method_key}": np.mean(v1_list),
                    f"Cov_u01_{method_key}": np.mean(cov_list),
                    
                    # You can still compute Bias for the variances if you want
                    f"Var_u0_Bias%_DIME_{method_key}": abs(np.mean(diff_v0))/ abs(v0_t),
                    f"Var_u1_Bias%_DIME_{method_key}": abs(np.mean(diff_v1))/ abs(v1_t),
                    f"cov_Bias%_DIME_{method_key}": abs(np.mean(diff_cov))/ abs(cov_t),
                    f"mu0_Bias%_DIME_{method_key}": abs(np.mean(diff_mu0)) / abs(mu0_t),
                    f"mu1_Bias%_DIME_{method_key}": abs(np.mean(diff_mu1)) / abs(mu1_t),
                    
                    f"mu0_Bias%_ARE_{method_key}": np.mean(np.abs(diff_mu0) / abs(mu0_t)),
                    f"mu1_Bias%_ARE_{method_key}": np.mean(np.abs(diff_mu1) / abs(mu1_t)),
                    f"Var_u0_Bias%_ARE_{method_key}": np.mean(np.abs(diff_v0))/ abs(v0_t),
                    f"Var_u1_Bias%_ARE_{method_key}": np.mean(np.abs(diff_v1))/ abs(v1_t),
                    f"cov_Bias%_ARE_{method_key}": np.mean(np.abs(diff_cov))/ abs(cov_t),
                    
                    f"Time_{method_key}": np.mean([x[f"time_{method_key}"] for x in it_res])
                }

            stats = {"SNR": SNR, "N_Obs": obs, "Deg": deg}
            for m in ["A1", "A2"]:
                stats.update(get_stats(m))
            
            overall_results.append(stats)
        
        # Save check-point per SNR
        pd.DataFrame(overall_results).to_csv(f"sim_results_SNR_{SNR}.csv", index=False)

    return pd.DataFrame(overall_results)



"""

def run_iteration(i, n_subjects, n_obs, T_sim, true_params, SNR, deg, seed, ridge, kind, split):
    """
    Executes a single Monte Carlo simulation iteration block.
    Generates data, fits both approaches, tracks execution times, 
    and bundles raw covariance matrices.
    """
    # 1. Establish deterministic iteration-specific replication seed
    iter_seed = seed + i
    
    # 2. Simulate mixed-effects population dataset
    df_iter = simulate_mixed_data(
        mu0=true_params["mu0"], 
        mu1=true_params["mu1"], 
        var_u0=true_params["sigma0"], 
        var_u1=true_params["sigma1"], 
        corr_u01=true_params["corr"],
        n_subjects=n_subjects, 
        n_obs=n_obs, 
        T=T_sim, 
        SNR=SNR, 
        seed=iter_seed
    )
    
    # 3. Fit Approach 1 (Split/Regularized Framework) + Time Execution
    t0 = time.time()
    res_A1 = estimate_parameters_A1(df_iter, deg, ridge, kind, split, iter_seed)
    time_A1 = time.time() - t0

    # 4. Fit Approach 2 (Full Sample Framework) + Time Execution
    t0 = time.time()
    res_A2 = estimate_parameters_A2(df_iter, deg, ridge, kind)
    time_A2 = time.time() - t0

    # 5. Extract raw matrices to allow direct matrix operations upstream
    Sigma_hat_A1 = res_A1["Sigma_hat"]
    Sigma_hat_A2 = res_A2["Sigma_hat"]

    # 6. Bundle results into a flat return dictionary
    return {
        # --- Approach 1 Outputs ---
        "mu0_A1": res_A1["mu0_hat"], 
        "mu1_A1": res_A1["mu1_hat"], 
        "mu0_std_A1": res_A1["mu0_SD"], 
        "mu1_std_A1": res_A1["mu1_SD"],
        "v0_A1": Sigma_hat_A1[0, 0], 
        "v1_A1": Sigma_hat_A1[1, 1], 
        "cov_A1": Sigma_hat_A1[0, 1],
        "Sigma_hat_A1": Sigma_hat_A1,      # Passed explicitly for Frob_Func calculations
        "time_A1": time_A1,

        # --- Approach 2 Outputs ---
        "mu0_A2": res_A2["mu0_hat"], 
        "mu1_A2": res_A2["mu1_hat"],
        "mu0_std_A2": res_A2["mu0_SD"], 
        "mu1_std_A2": res_A2["mu1_SD"],
        "v0_A2": Sigma_hat_A2[0, 0], 
        "v1_A2": Sigma_hat_A2[1, 1], 
        "cov_A2": Sigma_hat_A2[0, 1],
        "Sigma_hat_A2": Sigma_hat_A2,      # Passed explicitly for Frob_Func calculations
        "time_A2": time_A2
    }



def run_simulations_all_methods(snr_list, true_params, seed, degrees, obs_list, 
                               n_subjects, n_iter, T_sim, ridge, 
                               split, n_jobs=-1, kind="gaussian"):
    """
    Aggregates metrics across configurations and isolates output files per SNR.
    Contains zero if/else condition branches for maximum execution speed.
    """
    mu0_t, mu1_t = true_params["mu0"], true_params["mu1"]
    v0_t, v1_t, cov_t = true_params["sigma0"], true_params["sigma1"], true_params["cov"]

    for SNR in snr_list:
        overall_results = []
        tasks = [(int(obs), int(deg)) for obs in obs_list for deg in degrees]
        pbar = tqdm(tasks, desc=f"SNR {SNR}")
        
        for obs, deg in pbar:
            pbar.set_description(f"SNR {SNR} | Obs {obs} | Deg {deg}")
            seed_base = seed + obs + deg
            
            it_res = Parallel(n_jobs=n_jobs)(
                delayed(run_iteration)(i, n_subjects, obs, T_sim, true_params, SNR, deg, seed_base, ridge, kind, split) 
                for i in range(int(n_iter))
            )

            def get_stats(method_key):
                estimates_mu0 = [x[f"mu0_{method_key}"] for x in it_res]
                estimates_mu1 = [x[f"mu1_{method_key}"] for x in it_res]
                diff_mu0 = np.array(estimates_mu0) - mu0_t
                diff_mu1 = np.array(estimates_mu1) - mu1_t
                
                v0_list = [x[f"v0_{method_key}"] for x in it_res]
                v1_list = [x[f"v1_{method_key}"] for x in it_res]
                cov_list = [x[f"cov_{method_key}"] for x in it_res]
                
                diff_v0 = np.array(v0_list) - v0_t
                diff_v1 = np.array(v1_list) - v1_t
                diff_cov = np.array(cov_list) - cov_t
                
                # Variant 1: Manual Matrix Space Error - Unscaled
                frob_manual_unscaled = np.sqrt(diff_v0**2 + diff_v1**2 + (2 * diff_cov**2))
                
                # Vectorized collection of functional metrics from the iterations
                pkg_metrics = [calculate_frob_variants(x[f"Sigma_hat_{method_key}"], true_params) for x in it_res]
                frob_pkg_unscaled = np.array([m[0] for m in pkg_metrics])
                frob_pkg_scaled = np.array([m[1] for m in pkg_metrics])
                scales = np.array([m[2] for m in pkg_metrics])

                # Variant 2: Manual Matrix Space Error - Scaled
                frob_manual_scaled = frob_manual_unscaled * scales
                
                return {
                    f"mu0_{method_key}_Mean": np.mean(estimates_mu0),
                    f"mu1_{method_key}_Mean": np.mean(estimates_mu1),
                    f"mu0_{method_key}_Std": np.mean([x[f"mu0_std_{method_key}"] for x in it_res]),
                    f"mu1_{method_key}_Std": np.mean([x[f"mu1_std_{method_key}"] for x in it_res]),
                    
                    # Logged 4-Matrix Structural Elements
                    f"Frob_Manual_Unscaled_{method_key}": np.mean(frob_manual_unscaled),
                    f"Frob_Manual_Scaled_{method_key}": np.mean(frob_manual_scaled),
                    f"Frob_Func_Unscaled_{method_key}": np.mean(frob_pkg_unscaled),
                    f"Frob_Func_Scaled_{method_key}": np.mean(frob_pkg_scaled),

                    f"Var_u0_{method_key}": np.mean(v0_list),
                    f"Var_u1_{method_key}": np.mean(v1_list),
                    f"Cov_u01_{method_key}": np.mean(cov_list),
                    
                    # Direct Error Metrics (DIME)
                    f"Var_u0_Bias%_DIME_{method_key}": abs(np.mean(diff_v0)) / abs(v0_t),
                    f"Var_u1_Bias%_DIME_{method_key}": abs(np.mean(diff_v1)) / abs(v1_t),
                    f"cov_Bias%_DIME_{method_key}": abs(np.mean(diff_cov)) / abs(cov_t),
                    f"mu0_Bias%_DIME_{method_key}": abs(np.mean(diff_mu0)) / abs(mu0_t),
                    f"mu1_Bias%_DIME_{method_key}": abs(np.mean(diff_mu1)) / abs(mu1_t),
                    
                    # Absolute Relative Error (ARE)
                    f"mu0_Bias%_ARE_{method_key}": np.mean(np.abs(diff_mu0) / abs(mu0_t)),
                    f"mu1_Bias%_ARE_{method_key}": np.mean(np.abs(diff_mu1) / abs(mu1_t)),
                    f"Var_u0_Bias%_ARE_{method_key}": np.mean(np.abs(diff_v0)) / abs(v0_t),
                    f"Var_u1_Bias%_ARE_{method_key}": np.mean(np.abs(diff_v1)) / abs(v1_t),
                    f"cov_Bias%_ARE_{method_key}": np.mean(np.abs(diff_cov)) / abs(cov_t),
                    
                    f"Time_{method_key}": np.mean([x[f"time_{method_key}"] for x in it_res])
                }

            stats = {"SNR": SNR, "N_Obs": obs, "Deg": deg}
            for m in ["A1", "A2"]:
                stats.update(get_stats(m))
            
            overall_results.append(stats)
        
        pd.DataFrame(overall_results).to_csv(f"sim_results_SNR_{SNR}.csv", index=False)

    return pd.DataFrame(overall_results)





def run_simulations_subjects_and_observations(snr_list, true_params, seed, degrees, 
                                             subject_list, obs_list, n_iter, T_sim, 
                                             ridge, split, n_jobs=-1, kind="gaussian"):
    """
    Runs Monte Carlo simulation loops tracking convergence behavior over a combined grid
    of varying subject sizes, varying observation lengths, and polynomial degrees.
    Isolates and outputs individual CSV files for each unique SNR level tracking 
    all 4 Frobenius norm variations.
    """
    mu0_t, mu1_t = true_params["mu0"], true_params["mu1"]
    v0_t, v1_t, cov_t = true_params["sigma0"], true_params["sigma1"], true_params["cov"]

    for SNR in snr_list:
        # Re-initialized inside the loop so each SNR file tracks clean isolated records
        overall_results = []
        
        # Build 3D execution space coordinate map matrix layout
        tasks = [
            (int(n_subjs), int(obs), int(deg)) 
            for n_subjs in subject_list 
            for obs in obs_list 
            for deg in degrees
        ]
        
        pbar = tqdm(tasks, desc=f"SNR {SNR}")
        
        for n_subjs, obs, deg in pbar:
            # Update terminal diagnostics seamlessly across all loop indicators
            pbar.set_description(f"SNR {SNR} | Subjs {n_subjs} | Obs {obs} | Deg {deg}")
            
            # Anchor distinct deterministic offsets keeping seeds non-overlapping
            seed_base = seed + n_subjs + obs + deg
            
            # Fire concurrent iteration instances tracking current parameter constraints
            it_res = Parallel(n_jobs=n_jobs)(
                delayed(run_iteration)(i, n_subjs, obs, T_sim, true_params, SNR, deg, seed_base, ridge, kind, split) 
                for i in range(int(n_iter))
            )

            # Execution analytics collection block
            def get_stats(method_key):
                estimates_mu0 = [x[f"mu0_{method_key}"] for x in it_res]
                estimates_mu1 = [x[f"mu1_{method_key}"] for x in it_res]
                diff_mu0 = np.array(estimates_mu0) - mu0_t
                diff_mu1 = np.array(estimates_mu1) - mu1_t
                
                v0_list = [x[f"v0_{method_key}"] for x in it_res]
                v1_list = [x[f"v1_{method_key}"] for x in it_res]
                cov_list = [x[f"cov_{method_key}"] for x in it_res]
                diff_v0 = np.array(v0_list) - v0_t
                diff_v1 = np.array(v1_list) - v1_t
                diff_cov = np.array(cov_list) - cov_t
                
                # Variant 1: Manual Matrix Space Error - Unscaled
                frob_manual_unscaled = np.sqrt(diff_v0**2 + diff_v1**2 + (2 * diff_cov**2))
                
                # Vectorized collection of functional metrics from the iterations
                pkg_metrics = [calculate_frob_variants(x[f"Sigma_hat_{method_key}"], true_params) for x in it_res]
                frob_pkg_unscaled = np.array([m[0] for m in pkg_metrics])
                frob_pkg_scaled = np.array([m[1] for m in pkg_metrics])
                scales = np.array([m[2] for m in pkg_metrics])

                # Variant 2: Manual Matrix Space Error - Scaled
                frob_manual_scaled = frob_manual_unscaled * scales
                
                return {
                    f"mu0_{method_key}_Mean": np.mean(estimates_mu0),
                    f"mu1_{method_key}_Mean": np.mean(estimates_mu1),
                    f"mu0_{method_key}_Std": np.mean([x[f"mu0_std_{method_key}"] for x in it_res]),
                    f"mu1_{method_key}_Std": np.mean([x[f"mu1_std_{method_key}"] for x in it_res]),
                    
                    # Logged 4-Matrix Structural Elements
                    f"Frob_Manual_Unscaled_{method_key}": np.mean(frob_manual_unscaled),
                    f"Frob_Manual_Scaled_{method_key}": np.mean(frob_manual_scaled),
                    f"Frob_Func_Unscaled_{method_key}": np.mean(frob_pkg_unscaled),
                    f"Frob_Func_Scaled_{method_key}": np.mean(frob_pkg_scaled),

                    f"Var_u0_{method_key}": np.mean(v0_list),
                    f"Var_u1_{method_key}": np.mean(v1_list),
                    f"Cov_u01_{method_key}": np.mean(cov_list),
                    
                    # Absolute Relative Bias (DIME) Tracking
                    f"Var_u0_Bias%_DIME_{method_key}": abs(np.mean(diff_v0)) / abs(v0_t),
                    f"Var_u1_Bias%_DIME_{method_key}": abs(np.mean(diff_v1)) / abs(v1_t),
                    f"cov_Bias%_DIME_{method_key}": abs(np.mean(diff_cov)) / abs(cov_t),
                    f"mu0_Bias%_DIME_{method_key}": abs(np.mean(diff_mu0)) / abs(mu0_t),
                    f"mu1_Bias%_DIME_{method_key}": abs(np.mean(diff_mu1)) / abs(mu1_t),
                    
                    # Average Relative Error (ARE) Tracking
                    f"mu0_Bias%_ARE_{method_key}": np.mean(np.abs(diff_mu0) / abs(mu0_t)),
                    f"mu1_Bias%_ARE_{method_key}": np.mean(np.abs(diff_mu1) / abs(mu1_t)),
                    f"Var_u0_Bias%_ARE_{method_key}": np.mean(np.abs(diff_v0)) / abs(v0_t),
                    f"Var_u1_Bias%_ARE_{method_key}": np.mean(np.abs(diff_v1)) / abs(v1_t),
                    f"cov_Bias%_ARE_{method_key}": np.mean(np.abs(diff_cov)) / abs(cov_t),
                    
                    f"Time_{method_key}": np.mean([x[f"time_{method_key}"] for x in it_res])
                }

            # Administrative frame tracks both varying dimensions simultaneously
            stats = {"SNR": SNR, "N_Subjects": n_subjs, "N_Obs": obs, "Deg": deg}
            for m in ["A1", "A2"]:
                stats.update(get_stats(m))
            
            overall_results.append(stats)
        
        # Save checkpoints safely identifying the comprehensive multidimensional runs per SNR group
        pd.DataFrame(overall_results).to_csv(f"sim_results_grid_SNR_{SNR}_synthetic_data.csv", index=False)

    return pd.DataFrame(overall_results)



"""
# Configuration details

true_values = {
    "mu0": 10.0, "mu1": 0.45, 
    "sigma0": 2.25, "sigma1": 0.0025, "corr": -0.25,  "cov": -0.25*1.5*0.05
}


# --- 2. Configure the Simulation Grid Space ---
# Expanding variables across both subject sample counts and time-series observations
snr_conditions = [20]              # Signal-to-Noise Ratio levels to evaluate
polynomial_degrees = [ 2]            # Basis function degrees to test
subjects = [ 30]         # Shifting sizes of subject populations (N_Subjects)
observation_lengths = [25, 50, 100, 250]  # Shifting timepoints per subject (N_Obs)

# Execution structural hyperparameters
T_sim = 1.0                    # Total continuous simulation time window (T_sim)
ridge = 1e-6            # Ridge penalty structural tuning scalar
split = 0.6               # Data split ratio for split-sample approaches
seed = 2026                # Anchor seed for replication protocol

# --- 3. Run the Execution Framework ---
#print("Initializing Grid Simulation Pipeline...")
#print(f"Total Conditions: {len(snr_conditions)} SNRs × {len(subjects)} Subject Sizes × {len(observation_lengths)} Obs Lengths × {len(polynomial_degrees)} Degrees")

df_results = run_simulations_subjects_and_observations(
    snr_list=snr_conditions,
    true_params=true_values,
    seed=seed,
    degrees=polynomial_degrees,
    subject_list=subjects,
    obs_list=observation_lengths,
    n_iter=100,
    T_sim=T_sim,
    ridge=ridge,
    split=split,
    n_jobs=-1,              # Utilizing all available CPU cores via Joblib
    kind="gaussian"
)

# --- 4. Display Summary Matrix ---
print("\nSimulation Complete! Final Aggregated Framework Metrics:")
print(df_results[['SNR', 'N_Subjects', 'N_Obs', 'Deg', 'Frob_Mean_manualA1', 'Frob_Mean_manualA2']].head(10))

"""

# Configuration

true_values = {
    "mu0": 10.0, "mu1": 0.45, 
    "sigma0": 2.25, "sigma1": 0.0025, "corr": -0.25,  "cov": -0.25*1.5*0.05
}


# Run Experiment
final_df = run_simulations_all_methods(
    snr_list=[10, 20, 50],
    true_params=true_values,
    seed = 2026,
    degrees=[1, 2, 3, 4],
    obs_list=[25, 50, 100, 250],
    n_subjects=30,
    n_iter=100,
    T_sim = 1,
    ridge = 1e-8,
    split = 0.6
)


print("Simulations complete. Results saved to CSV.")



"""
df = df_scaled
# This will likely be < 1.0 now!
results_a2 = estimate_parameters_A2(df = df_scaled, degree = 2, ridge=1e-6, kind="gaussian")
results_a1 = estimate_parameters_A1(df_scaled, 2, 1e-8, "gaussian", 0.6, 146)
results_a3 = estimate_parameters_A3(df_scaled, 2, 1456, 0.6, 1e-8,  "gaussian", 0.45)





import pandas as pd
import matplotlib.pyplot as plt

# 1. Load the grid simulation data
df_grid = pd.read_csv('sim_results_grid_SNR_20_varying_subj.csv')

# 2. Initialize a clean side-by-side 1x2 panel figure
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

# --- Panel 1: Unscaled Frobenius Norm Comparison ---
ax1.plot(df_grid['N_Subjects'], df_grid['Frob_Func_Unscaled_A1'], 
         marker='o', linestyle=':', color='tab:blue', linewidth=2, label='Approach 1 (A1)')
ax1.plot(df_grid['N_Subjects'], df_grid['Frob_Func_Unscaled_A2'], 
         marker='s', linestyle='-', color='tab:orange', linewidth=2, label='Approach 2 (A2)')

ax1.set_xlabel('Number of Subjects', fontsize=12)
ax1.set_ylabel('Frobenius Norm Value', fontsize=12)
ax1.set_title('Unscaled Frobenius Norm', fontsize=13, fontweight='bold', pad=10)
ax1.set_xticks(df_grid['N_Subjects'].unique())
ax1.grid(True, linestyle='--', alpha=0.5)
ax1.legend(fontsize=11, loc='best')

# --- Panel 2: Scaled Frobenius Norm Comparison ---
ax2.plot(df_grid['N_Subjects'], df_grid['Frob_Func_Scaled_A1'], 
         marker='o', linestyle=':', color='tab:green', linewidth=2, label='Approach 1 (A1)')
ax2.plot(df_grid['N_Subjects'], df_grid['Frob_Func_Scaled_A2'], 
         marker='s', linestyle='-', color='tab:orange', linewidth=2, label='Approach 2 (A2)')

ax2.set_xlabel('Number of Subjects', fontsize=12)
ax2.set_ylabel('Frobenius Norm Value', fontsize=12)
ax2.set_title('Scaled Frobenius Norm', fontsize=13, fontweight='bold', pad=10)
ax2.set_xticks(df_grid['N_Subjects'].unique())
ax2.grid(True, linestyle='--', alpha=0.5)
ax2.legend(fontsize=11, loc='best')

# 3. Fine-tune layout geometry and export image
plt.tight_layout()
plt.savefig('frobenius_norm_comparison.png', dpi=300)
plt.close()







import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# --- 1. Load and Prepare Data ---
df = pd.read_csv('sim_results_grid_SNR_10.csv')

# Since N_Obs is fixed at 100 here, we sort and plot against varying subjects
df = df.sort_values(by='N_Subjects')

# --- 2. Configuration ---
metrics = [
    ("mu1_{app}_Mean", r"$\mu_1$ Estimate", r"Population Mean ($\mu_1$)", 0.45),
    ("Frob_Func_Unscaled_{app}", "Frobenius Norm", "Covariance Matrix Error", None),
    ("Time_{app}", "Time (s)", "Computational Runtime", None),
    ("mu1_Bias%_ARE_{app}", "ARE %", r"$\mu_1$ Accuracy (ARE)", None),
    ("mu1_Bias%_DIME_{app}", "Bias %", r"$\mu_1$ Bias (DIME)", None),
    ("Var_u0_Bias%_ARE_{app}", "ARE %", r"Var($u_0$) Accuracy", None),
    ("Var_u0_Bias%_DIME_{app}", "Bias %", r"Var($u_0$) Bias", None),
    ("Var_u1_Bias%_ARE_{app}", "ARE %", r"Var($u_1$) Accuracy", None),
    ("Var_u1_Bias%_DIME_{app}", "Bias %", r"Var($u_1$) Bias", None),
    ("cov_Bias%_ARE_{app}", "ARE %", "Covariance Accuracy", None),
    ("cov_Bias%_DIME_{app}", "Bias %", "Covariance Bias", None)
]

# Track Approach 1 (Dotted) vs Approach 2 (Solid)
approaches = {'A1': ':', 'A2': '-'}
unique_degrees = sorted(df['Deg'].unique())

# Distinct color palette mapped to polynomial order degrees
colors_dict = dict(zip(unique_degrees, [plt.get_cmap('viridis')(i) for i in np.linspace(0, 0.8, len(unique_degrees))]))

# --- 3. Visualization Mapping ---
# Creates a 4x3 grid yielding 12 subplots (11 active, 1 removed)
fig, axes = plt.subplots(4, 3, figsize=(16, 18), sharex=True)
axes = axes.flatten()

for i, (pattern, ylabel, title, hline) in enumerate(metrics):
    ax = axes[i]
    all_values_for_metric = []
    
    for deg in unique_degrees:
        subset = df[df['Deg'] == deg]
        for app, style in approaches.items():
            col_name = pattern.format(app=app)
            if col_name in subset.columns:
                vals = subset[col_name]
                all_values_for_metric.extend(vals.tolist())
                ax.plot(
                    subset['N_Subjects'], 
                    vals, 
                    linestyle=style, 
                    marker='o' if app == 'A1' else 's', # Differentiate methods via marker shape
                    color=colors_dict[deg], 
                    linewidth=2.0, 
                    label=f'Deg {int(deg)} ({app})', 
                    alpha=0.8
                )

    # Captions and Titles
    ax.set_title(title, fontsize=13, fontweight='bold', pad=12)
    ax.set_ylabel(ylabel, fontsize=10)
    ax.grid(True, linestyle='--', alpha=0.4)
    
    # Target reference lines implementation
    if hline is not None:
        if hline == 0.45 and all_values_for_metric:
            dist = max(abs(min(all_values_for_metric) - hline), abs(max(all_values_for_metric) - hline))
            ax.set_ylim(hline - dist*1.5, hline + dist*1.5)
        ax.axhline(hline, color='red', linestyle='-', linewidth=1.2, alpha=0.8)

# --- 4. Subplot Layout Polishing ---
# Force active bottom labels and tick values to show correctly
for idx in [8, 9, 10]:
    axes[idx].set_xlabel('Number of Subjects', fontsize=11, fontweight='semibold')
    axes[idx].set_xticks(df['N_Subjects'].unique())
    axes[idx].tick_params(labelbottom=True)

# Delete the unused 12th subplot block for a clean layout
fig.delaxes(axes[11])

plt.tight_layout()
plt.subplots_adjust(bottom=0.08, hspace=0.25, wspace=0.25) 

# --- 5. Global Legend Generation ---
handles, labels = axes[0].get_legend_handles_labels()
unique_labels = dict(zip(labels, handles))

fig.legend(
    unique_labels.values(), 
    unique_labels.keys(), 
    loc='lower center', 
    ncol=8, 
    fontsize=11, 
    frameon=True,
    facecolor='white',
    framealpha=0.9
)

plt.savefig('metrics_plot.png', dpi=300)
plt.show()








import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# --- 1. Load and Prepare Data ---
# Make sure 'sim_results_grid_SNR_10.csv' is in the same directory as this script
df = pd.read_csv('sim_results_grid_SNR_50.csv')

# Since N_Obs is fixed at 100, we sort by varying subjects
df = df.sort_values(by='N_Subjects')

# --- 2. Configuration ---
metrics = [
    ("mu1_{app}_Mean", r"Monte carlo estimate of $\hat{\mu_1}$", r"Population Mean ($\mu_1$)", 0.45),
    ("Frob_Func_Unscaled_{app}", "Frobenius Norm", "Covariance Matrix Error", None),
    ("Frob_Func_Scaled_{app}", "Monte carlo mean of E", "Covariance Matrix Error", None),
    ("Time_{app}", "Time (s)", "Computational Runtime", None),
    ("mu1_Bias%_ARE_{app}", "ARE %", r"$\mu_1$ Accuracy (ARE)", None),
    ("mu1_Bias%_DIME_{app}", "Bias %", r"$\mu_1$ Bias (DIME)", None),
    ("Var_u0_Bias%_ARE_{app}", "ARE %", r"Var($u_0$) Accuracy", None),
    ("Var_u0_Bias%_DIME_{app}", "Bias %", r"Var($u_0$) Bias", None),
    ("Var_u1_Bias%_ARE_{app}", "ARE %", r"Var($u_1$) Accuracy", None),
    ("Var_u1_Bias%_DIME_{app}", "Bias %", r"Var($u_1$) Bias", None),
    ("cov_Bias%_ARE_{app}", "ARE %", "Covariance Accuracy", None),
    ("cov_Bias%_DIME_{app}", "Bias %", "Covariance Bias", None)
]

# Track Approach 1 (Dotted) vs Approach 2 (Solid)
approaches = {'A1': ':', 'A2': '-'}
unique_degrees = sorted(df['Deg'].unique())

# Distinct color palette mapped to polynomial order degrees
colors_dict = dict(zip(unique_degrees, [plt.get_cmap('tab10')(i) for i in range(len(unique_degrees))]))

# --- 3. Generate and Save Each Plot Separately ---
for pattern, ylabel, title, hline in metrics:
    fig, ax = plt.subplots(figsize=(8, 6))
    all_values_for_metric = []
    
    for deg in unique_degrees:
        subset = df[df['Deg'] == deg]
        for app, style in approaches.items():
            col_name = pattern.format(app=app)
            
            # Check if the column exists in the dataset before plotting
            if col_name in subset.columns:
                vals = subset[col_name]
                all_values_for_metric.extend(vals.tolist())
                ax.plot(
                    subset['N_Subjects'], 
                    vals, 
                    linestyle=style, 
                    marker='o' if app == 'A1' else 's', # Circle for A1, Square for A2
                    color=colors_dict[deg], 
                    linewidth=2.0, 
                    label=f'Deg {int(deg)} ({app})', 
                    alpha=0.8
                )

    # Captions and Titles
    #ax.set_title(title, fontsize=14, fontweight='bold', pad=15)
    ax.set_ylabel(ylabel, fontsize=12)
    ax.set_xlabel('Number of Subjects', fontsize=12)
    ax.set_xticks(df['N_Subjects'].unique())
    ax.grid(True, linestyle='--', alpha=0.4)
    
    # Target reference lines implementation
    if hline is not None:
        if hline == 0.45 and all_values_for_metric:
            dist = max(abs(min(all_values_for_metric) - hline), abs(max(all_values_for_metric) - hline))
            # Set y-limits to symmetrically enclose the target line
            ax.set_ylim(hline - dist * 1.5, hline + dist * 1.5)
        ax.axhline(hline, color='red', linestyle='-', linewidth=1.2, alpha=0.8)

    # Add legend to each plot
    ax.legend(loc='best', ncol=2, fontsize=10, frameon=True, facecolor='white', framealpha=0.9)

    plt.tight_layout()
    
    # Create a safe filename (e.g., removing {app} and % signs)
    safe_filename = pattern.replace("_{app}", "").replace("%", "pct")
    filename = f'{safe_filename}_plot_SNR_50.png'
    
    # Save the figure
    plt.savefig(filename, dpi=300)
    plt.close() # Close figure to free up system memory
    
    print(f"Saved: {filename}")

print("All plots have been generated and saved successfully!")

"""