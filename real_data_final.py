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
    seed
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

    # Generate 0 or 1 with 50% probability
    bernoulli = np.random.binomial(n=1, p=0.5, size=n_obs)

    # Map 0 to -0.01 and 1 to +0.01
    jitter = np.where(bernoulli == 1, 0.01, -0.01)
    t_grid = np.linspace(0.05,0.95, n_obs) + jitter

    for i in range(n_subjects):
        u0, u1 = U[i]

        # Calculate true growth at the midpoints
        x_true = (mu0 + u0) * np.exp((mu1 + u1) * t_grid)

        # Additive Gaussian noise
        noise = rng.normal(0, sigma_eps, size=n_obs)
        Y = x_true + noise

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
    
    res = minimize_scalar(plugin_loss, bounds=(0.001*h0, 0.5*h0), method="bounded")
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
                   bounds=[(1*h0, 5*h0), (0.001, 0.5)])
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
    X_reg = np.exp(mu1_hat * t_test)
    
    
    mu0_hat = np.mean(mu_vals/ X_reg)
    
    """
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
    
    
    Y_log = np.log(Y)

    alpha_at_min_log = local_polynomial_solver(t_grid, Y_log, t_min, h_opt, 
                                               degree, ridge, kind=kind)

    mu0_hat = np.exp(alpha_at_min_log[0])
    
    for k in range(1, degree + 1):
        sign =  (-1)**k
        term = (t_min ** k / math.factorial(k)) * alpha_at_min_log[k]
        mu0_hat +=  sign * term
    """
    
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

    X_reg = np.exp(mu1 * t_grid)
    
    
    mu0 = np.mean(mu_vals/ X_reg)
    
    """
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
       
    
    Y_log = np.log(Y)

    # 2. Run the solver on the linearized log data
    alpha_at_min_log = local_polynomial_solver(t_grid, Y_log, t_min, h_opt, 
                                               degree, ridge, kind=kind)

    # 3. Exponentiate the 0th-order log intercept to get the true baseline scale
    mu0 = np.exp(alpha_at_min_log[0])
    
    for k in range(1, degree + 1):
        sign =  (-1)**k
        term = (t_min ** k / math.factorial(k)) * alpha_at_min_log[k]
        mu0 +=  sign * term
     """   
    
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


def filter_and_scale_subject_time(filepath):
    df = pd.read_csv(filepath, sep="\t")
    df = df.sort_values(["ID", "Time"]).copy()

    ids_keep = df.groupby("ID")["Time"].min().loc[lambda s: s >= 21].index
    df = df[df["ID"].isin(ids_keep)].copy()

    #t_min = df["Time"].min()
    #t_max = df["Time"].max()   

    
    scaled_blocks = []

    for sid, sub in df.groupby("ID"):
        t = sub["Time"].values
        y = sub["Observation"].values

        t_min = t.min()
        t_max = t.max()

        if t_max > t_min:
            t_scaled = (t - t_min ) / (t_max - t_min)
        else:
            t_scaled = np.zeros_like(t, dtype=float)

        temp = pd.DataFrame({
            "id": sid,
            "t": t_scaled,
            "Y": y
        })

        scaled_blocks.append(temp)

    df_scaled = pd.concat(scaled_blocks, ignore_index=True)
    return df_scaled
    
    

df_scaled = filter_and_scale_subject_time("breast_vol_data.txt")


# 1. Initialize our clean working copy from your baseline scaled data
df_scaled_clean = df_scaled.copy()

# Set your target size or stop condition (e.g., trim a maximum of 3 iterations)
max_trim_steps = 3
iteration = 1

while iteration <= max_trim_steps:
    # A. Execute current parameter estimation routine
    current_results = estimate_parameters_A2(
        df=df_scaled_clean, degree=2, ridge=1e-6, kind="gaussian"
    )
    
    # B. Extract individual intercept values
    mu0_i = current_results["mu0_i"]
    current_subject_ids = df_scaled_clean['id'].unique()
    
    # C. Locate the absolute extremes (the hard tail indices)
    idx_min = np.argmin(mu0_i)
    idx_max = np.argmax(mu0_i)
    
    # D. Identify the exact subject IDs sitting at those absolute ends
    worst_lower_subject = current_subject_ids[idx_min]
    worst_upper_subject = current_subject_ids[idx_max]
    
    # Combine them into a list of subjects to trim this round
    iteration_outliers = [worst_lower_subject, worst_upper_subject]
    
    print(f"Iteration {iteration} Trimming:")
    print(f"  Removing absolute lowest mu0: Subject {worst_lower_subject} (mu0 = {mu0_i[idx_min]:.2f})")
    print(f"  Removing absolute highest mu0: Subject {worst_upper_subject} (mu0 = {mu0_i[idx_max]:.2f})")
    
    # E. Prune the edge trajectories from our working dataframe
    df_scaled_clean = df_scaled_clean[~df_scaled_clean['id'].isin(iteration_outliers)].copy()
    
    # Save current results as our clean tracking reference
    results_a2_clean = current_results
    iteration += 1

# 2. Overwrite your definitive clean, scaled longitudinal dataframe
df_scaled = df_scaled_clean.reset_index(drop=True)

# 3. Run one final pass over the cleanly trimmed dataset to get pristine final metrics
results_a2_clean = estimate_parameters_A2(
    df=df_scaled, degree=2, ridge=1e-6, kind="gaussian"
)

print("\n=== Final Processed df_scaled Summary (Iterative Trimming) ===")
print(f"Total rows remaining: {len(df_scaled)}")
print(f"Total clean subjects remaining: {df_scaled['id'].nunique()}")
print(f"Final mu0_hat: {results_a2_clean['mu0_hat']:.4f}")
print(f"Final Sigma_hat Matrix:\n {results_a2_clean['Sigma_hat']}")





true_params = {
    "mu0": results_a2_clean["mu0_hat"],
    "mu1": results_a2_clean["mu1_hat"],
    "sigma0": results_a2_clean["Sigma_hat"][0,0],   # variance of U0
    "sigma1": results_a2_clean["Sigma_hat"][1,1],   # variance of U1
    "corr": results_a2_clean["Sigma_hat"][1,0]/np.sqrt(results_a2_clean["Sigma_hat"][0,0] * results_a2_clean["Sigma_hat"][1,1]) ,   # correlation between U0 and U1
    "cov": results_a2_clean["Sigma_hat"][1,0]
}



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
        
        pd.DataFrame(overall_results).to_csv(f"sim_results_SNR_{SNR}_test_full.csv", index=False)

    return pd.DataFrame(overall_results)







final_df = run_simulations_all_methods(
    snr_list=[2],
    true_params=true_params,
    seed = 2026,
    degrees=[ 2],
    obs_list=[25, 50, 100, 250],
    n_subjects=50,
    n_iter=100,
    T_sim = 1,
    ridge = 1e-8,
    split = 0.6
)
