"""
two_factor.py
=============
Schwartz Two-Factor Model for Natural Gas Prices.

Model specification:
    ln(S) = χ + ξ

    dχ = −κχ dt + σ_χ dW_χ          (short-term deviation, mean-reverts to 0)
    dξ = (μ_ξ − λ_ξ) dt + σ_ξ dW_ξ  (long-term equilibrium, slow drift)
    Corr(dW_χ, dW_ξ) = ρ

Where:
    χ   = short-term deviation factor (fast mean-reverting)
    ξ   = long-term equilibrium factor (slow drift)
    κ   = speed of mean reversion of χ
    μ_ξ = risk-neutral drift of long-term factor
    λ_ξ = market price of long-term risk
    σ_χ = volatility of short-term factor
    σ_ξ = volatility of long-term factor
    ρ   = correlation between factors

State space representation (for Kalman filter):
    Observation: ln(F(t,T)) = A(T-t) + e^{-κ(T-t)} χ_t + ξ_t + ε_t
    Transition:  [χ, ξ]_t = F [χ, ξ]_{t-1} + Q^{1/2} η_t

Calibration: Kalman filter MLE on futures curve observations.

Reference:
    Schwartz, E. & Smith, J.E. (2000). Short-Term Variations and
    Long-Term Dynamics in Commodity Prices. Management Science, 46(7).

Usage:
    from models.two_factor import TwoFactorModel
    model = TwoFactorModel()
    model.fit(futures_df)
    paths = model.simulate(S0=3.0, chi0=0.0, xi0=1.1, N=10000, T=252)
    curve = model.forward_curve(chi=0.1, xi=1.05, maturities=[1,3,6,12])
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy.optimize import minimize
from scipy.linalg import cholesky
from scipy.stats import norm, probplot
from statsmodels.graphics.tsaplots import plot_acf
import warnings
warnings.filterwarnings("ignore")


class TwoFactorModel:
    """
    Schwartz-Smith Two-Factor commodity price model.

    Separates spot price dynamics into:
    - χ: short-term deviation (mean-reverts to 0 with speed κ)
    - ξ: long-term equilibrium (drifts slowly, drives far curve)

    The spot price is S(t) = exp(χ(t) + ξ(t)).

    Calibration uses the Kalman filter on futures curve observations,
    which allows extraction of the unobservable factors χ and ξ from
    observable futures prices at multiple maturities.

    Key insight: because χ mean-reverts, its contribution to futures
    prices decays as exp(-κ(T-t)) → 0 for long maturities. Long-dated
    forwards are therefore almost entirely driven by ξ. This generates
    the empirical pattern that near-term vol >> long-term vol.

    Attributes
    ----------
    kappa    : float  Speed of χ mean reversion
    mu_xi    : float  Risk-neutral drift of long-term factor
    sigma_chi: float  Volatility of short-term factor
    sigma_xi : float  Volatility of long-term factor
    rho      : float  Correlation between factors
    lambda_xi: float  Market price of long-term risk
    chi_filtered : pd.Series  Kalman-filtered short-term factor path
    xi_filtered  : pd.Series  Kalman-filtered long-term factor path
    """

    def __init__(self):
        # Model parameters
        self.kappa     = None
        self.mu_xi     = None
        self.sigma_chi = None
        self.sigma_xi  = None
        self.rho       = None
        self.lambda_xi = None

        # Kalman filter outputs
        self.chi_filtered    = None
        self.xi_filtered     = None
        self.innovations     = None
        self.filtered_states = None

        # Fit metadata
        self.log_likelihood  = None
        self.aic             = None
        self.bic             = None
        self.is_fitted       = False
        self._maturities     = None
        self._n_obs          = None
        self._dt             = 1 / 252

    # ------------------------------------------------------------------ #
    #  PRIVATE: MODEL MATHEMATICS                                          #
    # ------------------------------------------------------------------ #

    def _A(self, tau, mu_xi=None, kappa=None, sigma_chi=None,
           sigma_xi=None, rho=None, lambda_xi=None):
        """
        Deterministic drift adjustment A(τ) in the futures pricing formula.

        ln F(t, t+τ) = A(τ) + e^{-κτ} χ_t + ξ_t

        A(τ) captures the risk premium and convexity correction terms
        that arise from Ito's lemma when moving from the physical to
        risk-neutral measure.

        A(τ) = (μ_ξ - λ_ξ)τ
               - (1 - e^{-κτ})/κ * λ_χ        [λ_χ = 0 assumed]
               + (1/2) * [ σ_χ²(1-e^{-2κτ})/(2κ)
                          + σ_ξ²τ
                          + 2ρσ_χσ_ξ(1-e^{-κτ})/κ ]

        Parameters
        ----------
        tau : float or np.ndarray, time to maturity in years

        Returns
        -------
        float or np.ndarray : A(τ) values
        """
        # Use instance params if not provided
        mu_xi     = self.mu_xi     if mu_xi     is None else mu_xi
        kappa     = self.kappa     if kappa     is None else kappa
        sigma_chi = self.sigma_chi if sigma_chi is None else sigma_chi
        sigma_xi  = self.sigma_xi  if sigma_xi  is None else sigma_xi
        rho       = self.rho       if rho       is None else rho
        lambda_xi = self.lambda_xi if lambda_xi is None else lambda_xi

        tau = np.atleast_1d(np.array(tau, dtype=float))

        A = (
            (mu_xi - lambda_xi) * tau
            + 0.5 * sigma_chi**2 * (1 - np.exp(-2 * kappa * tau)) / (2 * kappa)
            + 0.5 * sigma_xi**2 * tau
            + rho * sigma_chi * sigma_xi * (1 - np.exp(-kappa * tau)) / kappa
        )
        return A if len(A) > 1 else float(A[0])

    def _build_state_space(self, params):
        """
        Build Kalman filter state space matrices from parameter vector.

        State vector: x_t = [χ_t, ξ_t]' (2×1)
        Observation:  y_t = H_t x_t + A_t + ε_t  (n_maturities×1)
        Transition:   x_t = F x_{t-1} + η_t

        Parameters
        ----------
        params : list [kappa, mu_xi, sigma_chi, sigma_xi, rho, lambda_xi]

        Returns
        -------
        F : 2×2 state transition matrix
        Q : 2×2 process noise covariance
        R : n×n observation noise covariance (diagonal)
        """
        kappa, mu_xi, sigma_chi, sigma_xi, rho, lambda_xi = params
        dt = self._dt

        # State transition matrix
        # χ decays exponentially, ξ drifts with trend
        F = np.array([
            [np.exp(-kappa * dt),  0.0],
            [0.0,                  1.0]
        ])

        # Process noise covariance (exact discrete-time)
        var_chi = (sigma_chi**2 / (2 * kappa)) * (1 - np.exp(-2 * kappa * dt))
        var_xi  = sigma_xi**2 * dt
        cov_chi_xi = rho * sigma_chi * sigma_xi * (
            1 - np.exp(-kappa * dt)
        ) / kappa

        Q = np.array([
            [var_chi,    cov_chi_xi],
            [cov_chi_xi, var_xi    ]
        ])

        return F, Q

    def _build_observation_matrix(self, taus, kappa):
        """
        Build observation matrix H for given maturities.

        ln F(t,T) = A(τ) + e^{-κτ} χ_t + ξ_t
                  = [e^{-κτ}, 1] [χ_t, ξ_t]' + A(τ)

        So H_t = [[e^{-κτ_1}, 1],
                  [e^{-κτ_2}, 1],
                  ...            ]

        Parameters
        ----------
        taus  : np.ndarray of maturities in years
        kappa : float

        Returns
        -------
        H : (n_maturities × 2) observation matrix
        """
        H = np.column_stack([
            np.exp(-kappa * taus),
            np.ones(len(taus))
        ])
        return H

    def _kalman_filter(self, params, obs_matrix, R_diag=None):
        """
        Run the Kalman filter and return the total log-likelihood.

        The Kalman filter recursion:
            Predict:  x̂_{t|t-1} = F x̂_{t-1|t-1} + b
                      P_{t|t-1}  = F P_{t-1|t-1} F' + Q
            Update:   v_t = y_t - H x̂_{t|t-1} - A_t   (innovation)
                      S_t = H P_{t|t-1} H' + R          (innovation cov)
                      K_t = P_{t|t-1} H' S_t^{-1}       (Kalman gain)
                      x̂_{t|t} = x̂_{t|t-1} + K_t v_t
                      P_{t|t}  = (I - K_t H) P_{t|t-1}

        Parameters
        ----------
        params     : list of model parameters
        obs_matrix : np.ndarray (T × n_maturities) of log futures prices
        R_diag     : float, observation noise std (estimated if None)

        Returns
        -------
        total_ll   : float, total log-likelihood
        chi_path   : np.ndarray of filtered χ estimates
        xi_path    : np.ndarray of filtered ξ estimates
        innovations: np.ndarray of (T × n_maturities) innovations
        """
        kappa, mu_xi, sigma_chi, sigma_xi, rho, lambda_xi = params

        # Parameter bound checks
        if (kappa <= 1e-4 or sigma_chi <= 1e-4 or sigma_xi <= 1e-4
                or abs(rho) >= 0.999):
            return -1e10, None, None, None

        T, n_mat     = obs_matrix.shape
        taus         = self._maturities
        F, Q         = self._build_state_space(params)
        H            = self._build_observation_matrix(taus, kappa)

        # Observation noise covariance (homoskedastic diagonal)
        obs_noise_var = 0.001 if R_diag is None else R_diag
        R             = np.eye(n_mat) * obs_noise_var

        # Drift vector for state (ξ drift component)
        b = np.array([0.0, (mu_xi - lambda_xi) * self._dt])

        # Initialise filter
        # Prior: χ ~ N(0, var_chi_stationary), ξ ~ N(log(S0), 1)
        x_hat      = np.array([0.0, np.mean(obs_matrix[0])])
        var_chi_ss = sigma_chi**2 / (2 * kappa)
        P          = np.array([[var_chi_ss, 0.0],
                               [0.0,        1.0]])

        total_ll   = 0.0
        chi_path   = np.zeros(T)
        xi_path    = np.zeros(T)
        innov_arr  = np.zeros((T, n_mat))

        for t in range(T):
            y_t = obs_matrix[t]                       # observed log futures

            # Deterministic A(τ) adjustment
            A_t = self._A(
                taus, mu_xi=mu_xi, kappa=kappa,
                sigma_chi=sigma_chi, sigma_xi=sigma_xi,
                rho=rho, lambda_xi=lambda_xi
            )

            # ── Predict ─────────────────────────────────────────────────
            x_pred = F @ x_hat + b
            P_pred = F @ P @ F.T + Q

            # ── Innovation ──────────────────────────────────────────────
            y_hat  = H @ x_pred + np.atleast_1d(A_t)
            v_t    = y_t - y_hat                      # innovation
            S_t    = H @ P_pred @ H.T + R             # innovation covariance

            # ── Log-likelihood contribution ─────────────────────────────
            try:
                sign, log_det = np.linalg.slogdet(S_t)
                if sign <= 0:
                    return -1e10, None, None, None

                S_inv    = np.linalg.inv(S_t)
                ll_t     = -0.5 * (
                    n_mat * np.log(2 * np.pi)
                    + log_det
                    + float(v_t @ S_inv @ v_t)
                )
                total_ll += ll_t

            except np.linalg.LinAlgError:
                return -1e10, None, None, None

            # ── Update ──────────────────────────────────────────────────
            K_t   = P_pred @ H.T @ S_inv             # Kalman gain
            x_hat = x_pred + K_t @ v_t
            P     = (np.eye(2) - K_t @ H) @ P_pred  # Joseph form

            # Store filtered states
            chi_path[t]   = x_hat[0]
            xi_path[t]    = x_hat[1]
            innov_arr[t]  = v_t

        return total_ll, chi_path, xi_path, innov_arr

    def _negative_ll(self, params, obs_matrix):
        """Wrapper returning negative log-likelihood for minimisation."""
        ll, _, _, _ = self._kalman_filter(params, obs_matrix)
        return -ll

    # ------------------------------------------------------------------ #
    #  PUBLIC: FIT                                                         #
    # ------------------------------------------------------------------ #

    def fit(self, futures_df, maturities_months=None, verbose=True):
        """
        Calibrate the two-factor model via Kalman filter MLE.

        The calibration finds parameters [κ, μ_ξ, σ_χ, σ_ξ, ρ, λ_ξ]
        that maximise the likelihood of observing the futures curve
        history in futures_df.

        Parameters
        ----------
        futures_df        : pd.DataFrame with DatetimeIndex
                            Columns should be futures prices at different
                            maturities (e.g. futures_m1, futures_m2, ...)
        maturities_months : list of int, maturity of each column in months
                            Default: [1, 2, 3, 4] for M1-M4 contracts
        verbose           : bool, print calibration results

        Returns
        -------
        self : fitted TwoFactorModel instance
        """
        # ── Setup ────────────────────────────────────────────────────────
        if maturities_months is None:
            maturities_months = [1, 2, 3, 4]

        # Select futures columns — use what is available
        mat_cols = []
        for m in maturities_months:
            col = f"futures_m{m}"
            if col in futures_df.columns:
                mat_cols.append(col)

        if len(mat_cols) < 2:
            raise ValueError(
                "Need at least 2 futures maturities to calibrate. "
                f"Found: {mat_cols}"
            )

        if verbose:
            print(f"Calibrating on {len(mat_cols)} maturities: {mat_cols}")

        # Maturities in years
        self._maturities = np.array(maturities_months[:len(mat_cols)]) / 12.0

        # Build log-futures observation matrix
        df_clean   = futures_df[mat_cols].dropna()
        obs_matrix = np.log(df_clean.values)          # shape (T, n_mat)
        T, n_mat   = obs_matrix.shape
        self._n_obs = T

        if verbose:
            print(f"Observations: {T} days from "
                  f"{df_clean.index[0].date()} to {df_clean.index[-1].date()}")

        # ── Multi-start optimisation ─────────────────────────────────────
        # The Kalman filter likelihood surface has multiple local maxima.
        # We run from several starting points and keep the best solution.
        init_configs = [
            # [kappa, mu_xi, sigma_chi, sigma_xi, rho,  lambda_xi]
            [2.0,  0.02,  0.40, 0.15,  0.30,  0.01],
            [1.0,  0.01,  0.50, 0.20,  0.10,  0.00],
            [3.0,  0.00,  0.35, 0.12,  0.50,  0.02],
            [5.0,  0.03,  0.60, 0.18, -0.10,  0.01],
            [1.5, -0.01,  0.45, 0.25,  0.20, -0.01],
        ]

        bounds = [
            (0.05,  20.0),    # kappa
            (-0.20,  0.20),   # mu_xi
            (0.01,   2.00),   # sigma_chi
            (0.01,   1.00),   # sigma_xi
            (-0.98,  0.98),   # rho
            (-0.50,  0.50),   # lambda_xi
        ]

        best_ll     = -np.inf
        best_result = None
        best_params = None

        if verbose:
            print("\nRunning multi-start optimisation...")

        for i, x0 in enumerate(init_configs):
            try:
                result = minimize(
                    self._negative_ll,
                    x0      = x0,
                    args    = (obs_matrix,),
                    method  = "L-BFGS-B",
                    bounds  = bounds,
                    options = {
                        "maxiter": 2000,
                        "ftol":    1e-12,
                        "gtol":    1e-8,
                    }
                )

                if result.success or result.fun < -best_ll:
                    ll = -result.fun
                    if ll > best_ll:
                        best_ll     = ll
                        best_result = result
                        best_params = result.x

                if verbose:
                    print(f"  Start {i+1}: LL = {-result.fun:.2f} "
                          f"({'best' if result.x is best_params else ''})")

            except Exception as e:
                if verbose:
                    print(f"  Start {i+1}: failed ({e})")
                continue

        if best_params is None:
            raise RuntimeError(
                "Optimisation failed from all starting points. "
                "Check that futures_df contains valid price data."
            )

        # ── Store fitted parameters ──────────────────────────────────────
        (self.kappa, self.mu_xi, self.sigma_chi,
         self.sigma_xi, self.rho, self.lambda_xi) = best_params

        # ── Run Kalman filter one final time at optimal params ───────────
        ll, chi_path, xi_path, innovations = self._kalman_filter(
            best_params, obs_matrix
        )

        self.log_likelihood  = ll
        self.chi_filtered    = pd.Series(
            chi_path, index=df_clean.index, name="chi"
        )
        self.xi_filtered     = pd.Series(
            xi_path, index=df_clean.index, name="xi"
        )
        self.innovations     = pd.DataFrame(
            innovations, index=df_clean.index,
            columns=[f"innov_m{m}" for m in maturities_months[:len(mat_cols)]]
        )

        # ── Information criteria ─────────────────────────────────────────
        n_params       = 6
        self.aic       = 2 * n_params - 2 * self.log_likelihood
        self.bic       = n_params * np.log(T * n_mat) - 2 * self.log_likelihood

        self.is_fitted = True

        if verbose:
            self._print_calibration_report()

        return self

    # ------------------------------------------------------------------ #
    #  PUBLIC: FORWARD CURVE                                               #
    # ------------------------------------------------------------------ #

    def forward_curve(self, chi, xi, maturities_months=None,
                      return_df=True):
        """
        Generate model-implied futures prices for given factor values.

        The theoretical futures price under the two-factor model:
            ln F(t, t+τ) = A(τ) + e^{-κτ} χ + ξ

        This is the risk-neutral expected log spot price at maturity τ,
        adjusted for the convexity correction A(τ).

        Parameters
        ----------
        chi               : float, current short-term factor value
        xi                : float, current long-term factor value
        maturities_months : list of int, maturities to price (months)
                            Default: 1 through 24 months
        return_df         : bool, return DataFrame if True else dict

        Returns
        -------
        pd.DataFrame or dict with maturity (months) and futures price
        """
        if not self.is_fitted:
            raise RuntimeError("Model not fitted. Call fit() first.")

        if maturities_months is None:
            maturities_months = list(range(1, 25))

        taus   = np.array(maturities_months) / 12.0
        A_vals = self._A(taus)

        log_F  = A_vals + np.exp(-self.kappa * taus) * chi + xi
        F_vals = np.exp(log_F)

        if return_df:
            return pd.DataFrame({
                "maturity_months": maturities_months,
                "maturity_years":  taus,
                "A_tau":           A_vals,
                "log_futures":     log_F,
                "futures_price":   F_vals,
                "chi_contribution": np.exp(-self.kappa * taus) * chi,
                "xi_contribution":  xi * np.ones(len(taus)),
            }).set_index("maturity_months")
        else:
            return dict(zip(maturities_months, F_vals))

    def implied_spot(self, chi, xi):
        """
        Compute implied spot price from factor values.
        S(t) = exp(χ(t) + ξ(t))
        """
        return np.exp(chi + xi)

    # ------------------------------------------------------------------ #
    #  PUBLIC: SIMULATE                                                    #
    # ------------------------------------------------------------------ #

    def simulate(self, S0, chi0=None, xi0=None, N=10000, T=252,
                 seed=None, return_factors=False):
        """
        Simulate N price paths over T trading days.

        Uses the exact discrete-time solution of the two-factor model.
        Correlated Brownian increments are generated via Cholesky
        decomposition of the factor covariance matrix.

        Parameters
        ----------
        S0             : float, initial spot price ($/MMBtu)
        chi0           : float, initial short-term factor
                         (estimated from last Kalman state if None)
        xi0            : float, initial long-term factor
                         (estimated from last Kalman state if None)
        N              : int, number of simulation paths
        T              : int, number of trading days
        seed           : int, random seed
        return_factors : bool, also return chi and xi paths if True

        Returns
        -------
        paths : np.ndarray (T, N), simulated spot price paths
        dates : pd.DatetimeIndex
        If return_factors=True, also returns:
        chi_paths : np.ndarray (T, N)
        xi_paths  : np.ndarray (T, N)
        """
        if not self.is_fitted:
            raise RuntimeError("Model not fitted. Call fit() first.")

        if seed is not None:
            np.random.seed(seed)

        # Initial factor values — use last Kalman filter estimate if not given
        if chi0 is None:
            chi0 = float(self.chi_filtered.iloc[-1])
        if xi0 is None:
            xi0  = float(self.xi_filtered.iloc[-1])

        # Cross-check: log(S0) should approximately equal chi0 + xi0
        log_S0      = np.log(S0)
        implied_log = chi0 + xi0
        if abs(log_S0 - implied_log) > 0.5:
            print(f"  Warning: log(S0)={log_S0:.3f} vs chi0+xi0={implied_log:.3f}. "
                  f"Consider adjusting initial factors.")

        dt     = self._dt
        kappa  = self.kappa
        mu_xi  = self.mu_xi
        sig_c  = self.sigma_chi
        sig_x  = self.sigma_xi
        rho    = self.rho
        lam    = self.lambda_xi

        # Precompute discrete-time step constants
        exp_k      = np.exp(-kappa * dt)
        var_chi    = (sig_c**2 / (2 * kappa)) * (1 - np.exp(-2 * kappa * dt))
        var_xi     = sig_x**2 * dt
        cov_cx     = rho * sig_c * sig_x * (1 - np.exp(-kappa * dt)) / kappa

        # Cholesky decomposition for correlated noise
        cov_matrix = np.array([
            [var_chi, cov_cx],
            [cov_cx,  var_xi]
        ])

        # Add small jitter for numerical stability
        cov_matrix += np.eye(2) * 1e-12

        try:
            L = cholesky(cov_matrix, lower=True)
        except Exception:
            # Fallback if Cholesky fails (non-PD matrix)
            L = np.linalg.cholesky(cov_matrix + np.eye(2) * 1e-8)

        # Initialise factor paths
        chi_paths = np.zeros((T, N))
        xi_paths  = np.zeros((T, N))
        chi_paths[0] = chi0
        xi_paths[0]  = xi0

        # Drift of ξ under risk-neutral measure
        xi_drift = (mu_xi - lam) * dt

        # Simulate factor paths
        for t in range(1, T):
            Z = np.random.standard_normal((2, N))   # independent N(0,1)
            W = L @ Z                                # correlated noise

            chi_paths[t] = chi_paths[t-1] * exp_k + W[0]
            xi_paths[t]  = xi_paths[t-1] + xi_drift + W[1]

        # Spot price: S(t) = exp(χ(t) + ξ(t))
        paths = np.exp(chi_paths + xi_paths)

        # Build date index
        dates = pd.bdate_range(
            start  = pd.Timestamp.today(),
            periods= T
        )

        if return_factors:
            return paths, dates, chi_paths, xi_paths

        return paths, dates

    # ------------------------------------------------------------------ #
    #  PUBLIC: DIAGNOSTICS AND PLOTS                                       #
    # ------------------------------------------------------------------ #

    def _print_calibration_report(self):
        """Print formatted calibration summary."""
        hl_days  = np.log(2) / self.kappa * 252
        hl_weeks = hl_days / 5

        print("\n" + "=" * 58)
        print("  TWO-FACTOR MODEL CALIBRATION REPORT")
        print("=" * 58)
        print(f"\n  Short-term factor (χ):")
        print(f"    κ (kappa):        {self.kappa:.4f}  (annual)")
        print(f"    σ_χ:              {self.sigma_chi:.4f}  "
              f"({self.sigma_chi*100:.1f}% annual vol)")
        print(f"    Half-life:        {hl_days:.1f} trading days  "
              f"({hl_weeks:.1f} weeks)")
        print(f"\n  Long-term factor (ξ):")
        print(f"    μ_ξ (drift):      {self.mu_xi:.4f}  (annual)")
        print(f"    σ_ξ:              {self.sigma_xi:.4f}  "
              f"({self.sigma_xi*100:.1f}% annual vol)")
        print(f"    λ_ξ (risk prem):  {self.lambda_xi:.4f}")
        print(f"\n  Joint:")
        print(f"    ρ (correlation):  {self.rho:.4f}")
        print(f"\n  Implied spot vol (at τ→0):")
        spot_vol = np.sqrt(self.sigma_chi**2 + self.sigma_xi**2
                           + 2 * self.rho * self.sigma_chi * self.sigma_xi)
        print(f"    σ_spot:           {spot_vol:.4f}  "
              f"({spot_vol*100:.1f}%)")
        print(f"\n  Model Fit:")
        print(f"    Log-likelihood:   {self.log_likelihood:.2f}")
        print(f"    AIC:              {self.aic:.2f}")
        print(f"    BIC:              {self.bic:.2f}")
        print(f"    N observations:   {self._n_obs:,}")
        print("=" * 58)

    def plot_diagnostics(self, figsize=(18, 16), save_path=None):
        """
        Comprehensive diagnostic plots — 8 panels.

        Panels:
        1. Filtered χ path (short-term factor)
        2. Filtered ξ path (long-term factor)
        3. Implied spot price vs actual
        4. Model-implied forward curve shape (current)
        5. Innovations for M1 contract
        6. Innovations for M4 contract
        7. ACF of M1 innovations
        8. Factor correlation scatter

        Parameters
        ----------
        figsize   : tuple
        save_path : str or None
        """
        if not self.is_fitted:
            raise RuntimeError("Model not fitted. Call fit() first.")

        fig = plt.figure(figsize=figsize)
        gs  = gridspec.GridSpec(4, 2, figure=fig, hspace=0.45, wspace=0.3)

        chi = self.chi_filtered
        xi  = self.xi_filtered

        # ── Panel 1: Filtered χ (short-term factor) ──────────────────────
        ax1 = fig.add_subplot(gs[0, 0])
        ax1.plot(chi.index, chi.values,
                 color="steelblue", linewidth=0.7)
        ax1.axhline(0, color="red", linewidth=0.8, linestyle="--")
        ax1.fill_between(chi.index, chi.values, 0,
                         where=(chi.values > 0),
                         alpha=0.2, color="coral", label="Above mean")
        ax1.fill_between(chi.index, chi.values, 0,
                         where=(chi.values < 0),
                         alpha=0.2, color="steelblue", label="Below mean")
        ax1.set_title("Filtered Short-Term Factor χ(t)\n"
                      "(weather shocks, storage draws — mean reverts to 0)",
                      fontsize=10, fontweight="bold")
        ax1.set_ylabel("χ")
        ax1.legend(fontsize=8)

        # ── Panel 2: Filtered ξ (long-term factor) ───────────────────────
        ax2 = fig.add_subplot(gs[0, 1])
        ax2.plot(xi.index, xi.values,
                 color="coral", linewidth=0.8)
        ax2.set_title("Filtered Long-Term Factor ξ(t)\n"
                      "(structural equilibrium — drifts slowly)",
                      fontsize=10, fontweight="bold")
        ax2.set_ylabel("ξ")

        # Annotate implied equilibrium price
        xi_recent = xi.iloc[-1]
        eq_price  = np.exp(xi_recent)
        ax2.axhline(xi_recent, color="darkred", linewidth=0.8,
                    linestyle=":", alpha=0.7)
        ax2.text(0.02, 0.92,
                 f"Current ξ = {xi_recent:.3f}\n"
                 f"Implied eq. price = ${eq_price:.2f}",
                 transform=ax2.transAxes, fontsize=8,
                 bbox=dict(boxstyle="round", facecolor="lightyellow",
                           edgecolor="gray", alpha=0.8))

        # ── Panel 3: Implied spot vs actual ──────────────────────────────
        ax3 = fig.add_subplot(gs[1, :])
        implied_spot = np.exp(chi.values + xi.values)
        ax3.plot(chi.index, implied_spot,
                 color="coral", linewidth=0.8,
                 label="Model implied spot (exp(χ+ξ))", alpha=0.9)
        ax3.set_title("Model-Implied Spot Price vs Factors\n"
                      "S(t) = exp(χ(t) + ξ(t))",
                      fontsize=10, fontweight="bold")
        ax3.set_ylabel("$/MMBtu")
        ax3.legend(fontsize=9, loc="upper left")

        # Decompose contributions
        ax3_twin = ax3.twinx()
        ax3_twin.plot(chi.index, chi.values,
                      color="steelblue", linewidth=0.5,
                      alpha=0.5, linestyle="--", label="χ (short-term)")
        ax3_twin.set_ylabel("Factor value", color="steelblue")
        ax3_twin.tick_params(axis="y", labelcolor="steelblue")

        # ── Panel 4: Forward curve shape ─────────────────────────────────
        ax4 = fig.add_subplot(gs[2, 0])

        # Current curve
        chi_now = float(chi.iloc[-1])
        xi_now  = float(xi.iloc[-1])
        curve_now = self.forward_curve(chi_now, xi_now,
                                       maturities_months=list(range(1, 25)))

        # Stressed curves (cold snap = high chi)
        curve_stress = self.forward_curve(
            chi_now + 0.3, xi_now,
            maturities_months=list(range(1, 25))
        )
        curve_glut = self.forward_curve(
            chi_now - 0.3, xi_now,
            maturities_months=list(range(1, 25))
        )

        ax4.plot(curve_now.index, curve_now["futures_price"],
                 color="steelblue", linewidth=2, label="Current", marker="o",
                 markersize=3)
        ax4.plot(curve_stress.index, curve_stress["futures_price"],
                 color="coral", linewidth=1.5, linestyle="--",
                 label="Stress (χ+0.3)", alpha=0.8)
        ax4.plot(curve_glut.index, curve_glut["futures_price"],
                 color="green", linewidth=1.5, linestyle="--",
                 label="Glut (χ-0.3)", alpha=0.8)
        ax4.set_title("Model-Implied Forward Curve\n"
                      "(current vs stressed χ scenarios)",
                      fontsize=10, fontweight="bold")
        ax4.set_xlabel("Maturity (months)")
        ax4.set_ylabel("Futures price ($/MMBtu)")
        ax4.legend(fontsize=8)

        # ── Panel 5: Factor volatility term structure ─────────────────────
        ax5 = fig.add_subplot(gs[2, 1])
        taus     = np.linspace(1/12, 3, 100)  # 1 month to 3 years
        var_F    = (self.sigma_chi**2 * np.exp(-2 * self.kappa * taus)
                    + self.sigma_xi**2
                    + 2 * self.rho * self.sigma_chi * self.sigma_xi
                    * np.exp(-self.kappa * taus))
        vol_F    = np.sqrt(var_F)

        ax5.plot(taus * 12, vol_F * 100,
                 color="steelblue", linewidth=2)
        ax5.axhline(self.sigma_xi * 100, color="coral",
                    linewidth=1, linestyle="--",
                    label=f"Long-run vol (σ_ξ = {self.sigma_xi*100:.1f}%)")
        ax5.set_title("Implied Volatility Term Structure\n"
                      "(near-term vol >> long-term vol — key model feature)",
                      fontsize=10, fontweight="bold")
        ax5.set_xlabel("Maturity (months)")
        ax5.set_ylabel("Implied vol (%)")
        ax5.legend(fontsize=8)

        # ── Panel 6: Innovation diagnostics ──────────────────────────────
        ax6 = fig.add_subplot(gs[3, 0])
        if "innov_m1" in self.innovations.columns:
            innov_m1 = self.innovations["innov_m1"].dropna()
            innov_std = innov_m1 / innov_m1.std()
            ax6.plot(innov_m1.index, innov_std.values,
                     color="steelblue", linewidth=0.5, alpha=0.8)
            ax6.axhline(0,  color="black", linewidth=0.8)
            ax6.axhline(2,  color="red",   linewidth=0.6,
                        linestyle="--", alpha=0.7)
            ax6.axhline(-2, color="red",   linewidth=0.6,
                        linestyle="--", alpha=0.7)
            ax6.set_title("Standardised Innovations — M1 Contract\n"
                          "(should be iid N(0,1) if model fits well)",
                          fontsize=10, fontweight="bold")
            ax6.set_ylabel("Std innovation")

        # ── Panel 7: ACF of innovations ──────────────────────────────────
        ax7 = fig.add_subplot(gs[3, 1])
        if "innov_m1" in self.innovations.columns:
            innov_vals = self.innovations["innov_m1"].dropna().values
            plot_acf(innov_vals, ax=ax7, lags=30, alpha=0.05,
                     color="steelblue",
                     vlines_kwargs={"colors": "steelblue"})
            ax7.set_title("ACF of M1 Innovations\n"
                          "(no significant lags = Kalman filter is well-specified)",
                          fontsize=10, fontweight="bold")
            ax7.set_xlabel("Lag (days)")

        plt.suptitle(
            f"Two-Factor Model Diagnostics  |  "
            f"κ={self.kappa:.3f}  "
            f"σ_χ={self.sigma_chi:.3f}  "
            f"σ_ξ={self.sigma_xi:.3f}  "
            f"ρ={self.rho:.3f}  "
            f"AIC={self.aic:.1f}",
            fontsize=12, fontweight="bold", y=1.01
        )

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
            print(f"Diagnostics saved to {save_path}")

        plt.show()

    def plot_simulation(self, S0, N_display=100, T=252,
                        chi0=None, xi0=None,
                        actual_prices=None,
                        figsize=(14, 10), save_path=None):
        """
        Plot simulated price paths and factor decomposition.

        Parameters
        ----------
        S0            : float, starting spot price
        N_display     : int, paths shown on chart (cosmetic)
        T             : int, simulation horizon in trading days
        chi0, xi0     : float, initial factor values (None = last filtered)
        actual_prices : pd.Series, overlay actual prices
        figsize       : tuple
        save_path     : str or None
        """
        if not self.is_fitted:
            raise RuntimeError("Model not fitted. Call fit() first.")

        paths, dates, chi_p, xi_p = self.simulate(
            S0=S0, chi0=chi0, xi0=xi0,
            N=10000, T=T, seed=42,
            return_factors=True
        )

        pct_5  = np.percentile(paths, 5,  axis=1)
        pct_25 = np.percentile(paths, 25, axis=1)
        pct_50 = np.percentile(paths, 50, axis=1)
        pct_75 = np.percentile(paths, 75, axis=1)
        pct_95 = np.percentile(paths, 95, axis=1)

        fig, axes = plt.subplots(2, 1, figsize=figsize)

        # ── Price fan chart ───────────────────────────────────────────────
        ax = axes[0]
        idx = np.random.choice(10000, size=min(N_display, 10000),
                               replace=False)
        for i in idx:
            ax.plot(dates, paths[:, i], alpha=0.03,
                    linewidth=0.4, color="steelblue")

        ax.fill_between(dates, pct_5,  pct_95,
                        alpha=0.15, color="steelblue", label="90% CI")
        ax.fill_between(dates, pct_25, pct_75,
                        alpha=0.25, color="steelblue", label="50% CI")
        ax.plot(dates, pct_50, color="navy",
                linewidth=1.5, label="Median")

        if actual_prices is not None:
            ax.plot(actual_prices.index, actual_prices.values,
                    color="red", linewidth=1.2,
                    label="Actual", zorder=5)

        ax.axhline(S0, color="gray", linewidth=0.8,
                   linestyle=":", label=f"S0=${S0:.2f}")
        ax.set_title("Two-Factor Model — Simulated Price Paths (N=10,000)",
                     fontsize=11, fontweight="bold")
        ax.set_ylabel("$/MMBtu")
        ax.legend(fontsize=9, loc="upper left")

        # ── Factor paths (median) ─────────────────────────────────────────
        ax2 = axes[1]
        chi_med = np.median(chi_p, axis=1)
        xi_med  = np.median(xi_p,  axis=1)

        ax2.plot(dates, chi_med, color="steelblue",
                 linewidth=1.5, label="χ median (short-term)")
        ax2.plot(dates, xi_med, color="coral",
                 linewidth=1.5, label="ξ median (long-term)")
        ax2.axhline(0, color="gray", linewidth=0.6, linestyle="--")
        ax2.set_title("Simulated Factor Paths (median of 10,000 paths)",
                      fontsize=11, fontweight="bold")
        ax2.set_ylabel("Factor value")
        ax2.legend(fontsize=9)

        plt.suptitle("Two-Factor Model Simulation",
                     fontsize=13, fontweight="bold")
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
            print(f"Simulation plot saved to {save_path}")

        plt.show()

    def summary(self):
        """
        Return dictionary of all parameters and fit statistics.
        Used in model comparison table in notebook 03.
        """
        if not self.is_fitted:
            raise RuntimeError("Model not fitted. Call fit() first.")

        hl_days = np.log(2) / self.kappa * 252
        spot_vol = np.sqrt(
            self.sigma_chi**2 + self.sigma_xi**2
            + 2 * self.rho * self.sigma_chi * self.sigma_xi
        )

        return {
            "model":            "Two-Factor Schwartz-Smith",
            "kappa":            self.kappa,
            "mu_xi":            self.mu_xi,
            "sigma_chi":        self.sigma_chi,
            "sigma_xi":         self.sigma_xi,
            "rho":              self.rho,
            "lambda_xi":        self.lambda_xi,
            "half_life_days":   hl_days,
            "implied_spot_vol": spot_vol,
            "log_likelihood":   self.log_likelihood,
            "aic":              self.aic,
            "bic":              self.bic,
            "n_obs":            self._n_obs,
        }


# ------------------------------------------------------------------ #
#  STANDALONE TEST                                                     #
# ------------------------------------------------------------------ #

if __name__ == "__main__":
    """
    Quick test on synthetic two-factor data.
    In your workflow, import TwoFactorModel into notebook 03.
    """
    print("Testing TwoFactorModel on synthetic data...")

    np.random.seed(42)
    T       = 1260    # 5 years
    dt      = 1 / 252
    kappa   = 2.0
    mu_xi   = 0.02
    sig_c   = 0.45
    sig_x   = 0.15
    rho     = 0.30
    lam     = 0.01

    chi = np.zeros(T)
    xi  = np.zeros(T)
    xi[0] = np.log(3.0)

    exp_k    = np.exp(-kappa * dt)
    var_chi  = (sig_c**2 / (2*kappa)) * (1 - np.exp(-2*kappa*dt))
    var_xi   = sig_x**2 * dt
    cov_cx   = rho * sig_c * sig_x * (1-np.exp(-kappa*dt)) / kappa
    cov_mat  = np.array([[var_chi, cov_cx], [cov_cx, var_xi]])
    L        = np.linalg.cholesky(cov_mat)

    for t in range(1, T):
        Z      = L @ np.random.standard_normal(2)
        chi[t] = chi[t-1] * exp_k + Z[0]
        xi[t]  = xi[t-1] + (mu_xi - lam) * dt + Z[1]

    S = np.exp(chi + xi)

    # Build synthetic futures curve (M1-M4)
    dates = pd.bdate_range(start="2019-01-01", periods=T)
    taus  = np.array([1, 2, 3, 4]) / 12.0
    model_temp = TwoFactorModel()
    model_temp.kappa     = kappa
    model_temp.mu_xi     = mu_xi
    model_temp.sigma_chi = sig_c
    model_temp.sigma_xi  = sig_x
    model_temp.rho       = rho
    model_temp.lambda_xi = lam
    model_temp._maturities = taus

    futures_data = {}
    for i, (m, tau) in enumerate(zip([1,2,3,4], taus)):
        A_tau = model_temp._A(tau)
        log_F = A_tau + np.exp(-kappa * tau) * chi + xi
        futures_data[f"futures_m{m}"] = np.exp(log_F)

    futures_df = pd.DataFrame(futures_data, index=dates)

    # Fit model
    model = TwoFactorModel()
    model.fit(futures_df)

    print(f"\nTrue  kappa={kappa:.3f}  |  Estimated: {model.kappa:.3f}")
    print(f"True  sigma_chi={sig_c:.3f}  |  Estimated: {model.sigma_chi:.3f}")
    print(f"True  sigma_xi={sig_x:.3f}  |  Estimated: {model.sigma_xi:.3f}")
    print(f"True  rho={rho:.3f}  |  Estimated: {model.rho:.3f}")

    # Forward curve
    chi_now = float(model.chi_filtered.iloc[-1])
    xi_now  = float(model.xi_filtered.iloc[-1])
    curve   = model.forward_curve(chi_now, xi_now,
                                   maturities_months=[1,3,6,12,24])
    print("\nImplied forward curve:")
    print(curve[["futures_price"]].to_string())

    print("\nSummary:")
    for k, v in model.summary().items():
        print(f"  {k}: {v}")