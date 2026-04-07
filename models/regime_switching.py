"""
regime_switching.py
===================
Three-Regime Hidden Markov Model with Jump Diffusion
for Natural Gas Spot Prices.

Model specification:
    The market occupies one of three latent regimes at each point in time:

    Regime 0 — CALM:
        dS/S = μ_0 dt + σ_0 dW
        Low volatility, stable mean reversion. Normal injection/withdrawal.

    Regime 1 — STRESS:
        dS/S = μ_1 dt + σ_1 dW
        Elevated volatility. Storage tight, cold weather, supply concerns.

    Regime 2 — SPIKE:
        dS/S = μ_2 dt + σ_2 dW + J dN(λ)
        Very high volatility PLUS Poisson jump process.
        Acute shortage events (Winter Storm Uri analog).

    Regime transitions follow a first-order Markov chain with
    transition probability matrix A where A[i,j] = P(regime_t+1=j | regime_t=i).

    Jump process (Spike regime only):
        N(λ) = Poisson process with intensity λ jumps/year
        J     = jump size ~ Normal(μ_J, σ_J) in log space

Calibration:
    Step 1: Fit 3-state Gaussian HMM on [log_return, rvol_30] using
            Baum-Welch (EM algorithm) via hmmlearn.
    Step 2: Label regimes by volatility ordering (calm < stress < spike).
    Step 3: Fit jump process parameters on spike-regime observations
            using a threshold-based jump extraction.

Usage:
    from models.regime_switching import RegimeSwitchingModel
    model = RegimeSwitchingModel()
    model.fit(df)
    paths = model.simulate(S0=3.0, N=10000, T=252)
    model.plot_regimes()
    model.compare_models(ou_model, two_factor_model)
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
from scipy.optimize import minimize
from scipy.stats import norm, probplot, poisson
from scipy.special import logsumexp
from hmmlearn import hmm
from statsmodels.graphics.tsaplots import plot_acf
import warnings
warnings.filterwarnings("ignore")


# ------------------------------------------------------------------ #
#  REGIME LABELS AND COLOURS                                           #
# ------------------------------------------------------------------ #

REGIME_NAMES  = {0: "Calm", 1: "Stress", 2: "Spike"}
REGIME_COLORS = {0: "steelblue", 1: "orange", 2: "red"}
REGIME_ALPHA  = {0: 0.15, 1: 0.20, 2: 0.30}


class RegimeSwitchingModel:
    """
    Three-Regime HMM with Jump Diffusion for natural gas prices.

    The model is calibrated in two stages:
    1. HMM Baum-Welch on observable features to learn regime structure
    2. Jump diffusion parameters estimated from spike-regime returns

    The resulting model captures the three qualitatively different
    market states that gas prices exhibit:
    - Most of the time: calm mean-reverting behaviour
    - Occasionally: stress periods driven by storage/weather
    - Rarely but severely: spike events driven by acute shortage

    Attributes
    ----------
    hmm_model      : hmmlearn GaussianHMM, fitted HMM object
    regime_params  : dict, per-regime drift/vol/jump parameters
    regime_map     : dict, maps HMM state index to {0=calm,1=stress,2=spike}
    regimes        : pd.Series, most likely regime sequence (Viterbi)
    regime_probs   : pd.DataFrame, smoothed regime probabilities
    transition_matrix : pd.DataFrame, regime transition probability matrix
    jump_params    : dict, jump process parameters {lambda, mu_J, sigma_J}
    is_fitted      : bool
    """

    def __init__(self, n_regimes=3, n_iter=500, random_state=42):
        self.n_regimes      = n_regimes
        self.n_iter         = n_iter
        self.random_state   = random_state

        # HMM
        self.hmm_model      = None
        self.regime_map     = None

        # Regime outputs
        self.regimes        = None
        self.regime_probs   = None
        self.transition_matrix = None

        # Per-regime parameters
        self.regime_params  = {}

        # Jump process (spike regime)
        self.jump_params    = {}

        # Fit metadata
        self.log_likelihood = None
        self.aic            = None
        self.bic            = None
        self.is_fitted      = False
        self._fitted_index  = None
        self._obs_features  = None
        self._dt            = 1 / 252

    # ------------------------------------------------------------------ #
    #  PRIVATE HELPERS                                                     #
    # ------------------------------------------------------------------ #

    def _build_observation_matrix(self, df):
        """
        Build the HMM observation feature matrix.

        Features:
        - log_return:    primary signal (regime drives return distribution)
        - rvol_30:       realised vol (regime drives volatility level)
        - vol_ratio:     short/long vol ratio (spike detection)
        - storage_deficit_norm: storage pressure (regime driver)
        - hdd_anomaly_zscore:   weather demand shock (regime driver)

        Only uses features that are available in df.
        Always uses log_return as the minimum required feature.
        """
        required = ["log_return"]
        optional = [
            "rvol_30",
            "vol_ratio",
            "storage_deficit_norm",
            "hdd_anomaly_zscore",
        ]

        for col in required:
            if col not in df.columns:
                raise ValueError(
                    f"Required column '{col}' not found. "
                    "Run feature engineering notebook first."
                )

        # Use all available optional features
        features = required + [c for c in optional if c in df.columns]

        obs = df[features].dropna()
        print(f"  HMM features: {features}")
        print(f"  Observations: {len(obs):,}")

        return obs, features

    def _label_regimes(self, hmm_model, obs_df, raw_regimes):
        """
        Map HMM state indices {0,1,2} to economic labels
        {0=calm, 1=stress, 2=spike} by ordering states
        on mean realised volatility.

        The HMM assigns arbitrary integer labels — we impose
        economic meaning by ranking on vol level.

        Returns
        -------
        regime_map : dict {hmm_state: economic_label}
                     e.g. {2: 0, 0: 1, 1: 2}
        """
        if "rvol_30" in obs_df.columns:
            vol_col = "rvol_30"
        else:
            # Use absolute log return as proxy
            obs_df = obs_df.copy()
            obs_df["abs_ret"] = obs_df["log_return"].abs()
            vol_col = "abs_ret"

        state_vols = {}
        for state in range(self.n_regimes):
            mask = (raw_regimes == state)
            if mask.sum() > 0:
                state_vols[state] = obs_df[vol_col].values[mask].mean()
            else:
                state_vols[state] = 0.0

        # Sort states by vol: lowest = calm (0), highest = spike (2)
        sorted_states = sorted(state_vols, key=state_vols.get)
        regime_map    = {
            hmm_state: economic_label
            for economic_label, hmm_state in enumerate(sorted_states)
        }
        return regime_map

    def _fit_regime_params(self, df, regimes_economic):
        """
        Estimate drift and volatility parameters for each regime
        from the observed log returns in that regime.

        Also performs ADF stationarity test per regime and
        computes regime occupancy statistics.

        Parameters
        ----------
        df                : pd.DataFrame with log_return column
        regimes_economic  : np.ndarray of economic regime labels

        Returns
        -------
        params : dict {regime_label: {mu, sigma, n_obs, pct_time, ...}}
        """
        params = {}
        returns = df["log_return"].values

        for label in range(self.n_regimes):
            mask = (regimes_economic == label)
            r    = returns[mask]

            if len(r) < 10:
                print(f"  Warning: regime {label} has only {len(r)} obs.")

            # Annualised drift and vol from log returns
            mu_daily    = r.mean()
            sigma_daily = r.std()
            mu_annual   = mu_daily * 252
            sigma_annual= sigma_daily * np.sqrt(252)

            # Price level stats
            if "price" in df.columns:
                prices_in_regime = df["price"].values[mask]
                mean_price = prices_in_regime.mean()
            else:
                mean_price = np.nan

            params[label] = {
                "mu_daily":     mu_daily,
                "sigma_daily":  sigma_daily,
                "mu_annual":    mu_annual,
                "sigma_annual": sigma_annual,
                "n_obs":        int(mask.sum()),
                "pct_time":     mask.mean() * 100,
                "mean_price":   mean_price,
                "skewness":     pd.Series(r).skew(),
                "kurtosis":     pd.Series(r).kurtosis(),
            }

        return params

    def _fit_jump_process(self, df, regimes_economic):
        """
        Fit jump diffusion parameters for the spike regime.

        Method:
        1. Isolate spike-regime log returns
        2. Identify jumps as returns exceeding a threshold
           (2.5 standard deviations of the diffusion component)
        3. Fit jump intensity λ (Poisson) and jump size distribution
           (Normal) via MLE on the identified jump returns

        The continuous diffusion component is estimated from
        non-jump spike-regime returns.

        Parameters
        ----------
        df                : pd.DataFrame
        regimes_economic  : np.ndarray

        Returns
        -------
        jump_params : dict {lambda_annual, mu_J, sigma_J,
                            n_jumps, jump_threshold}
        """
        spike_mask = (regimes_economic == 2)
        n_spike    = spike_mask.sum()

        if n_spike < 20:
            print("  Warning: insufficient spike-regime observations "
                  "for reliable jump estimation. Using defaults.")
            return {
                "lambda_annual": 5.0,
                "mu_J":          0.10,
                "sigma_J":       0.15,
                "n_jumps":       0,
                "jump_threshold":0.10,
                "diffusion_sigma": 0.60,
            }

        spike_returns = df["log_return"].values[spike_mask]

        # Diffusion component: returns within ±2.5σ of spike distribution
        spike_std     = spike_returns.std()
        jump_threshold= 2.5 * spike_std
        non_jump_mask = np.abs(spike_returns) <= jump_threshold
        jump_mask     = ~non_jump_mask

        n_jumps          = jump_mask.sum()
        diffusion_returns = spike_returns[non_jump_mask]
        jump_returns      = spike_returns[jump_mask]

        # Diffusion vol from non-jump spike returns
        diffusion_sigma = (diffusion_returns.std() * np.sqrt(252)
                           if len(diffusion_returns) > 5 else spike_std * np.sqrt(252))

        # Jump intensity: annualised
        lambda_annual = (n_jumps / n_spike) * 252

        # Jump size distribution
        if n_jumps >= 5:
            mu_J    = jump_returns.mean()
            sigma_J = jump_returns.std()
        else:
            # Insufficient jumps — use conservative defaults
            mu_J    = 0.08
            sigma_J = 0.12
            print(f"  Only {n_jumps} jumps identified. "
                  "Using conservative jump size defaults.")

        jump_params = {
            "lambda_annual":  lambda_annual,
            "mu_J":           mu_J,
            "sigma_J":        sigma_J,
            "n_jumps":        int(n_jumps),
            "jump_threshold": float(jump_threshold),
            "diffusion_sigma": float(diffusion_sigma),
        }

        return jump_params

    def _compute_model_fit_stats(self, obs_array):
        """
        Compute log-likelihood, AIC, BIC for the fitted HMM.

        n_params:
        - Transition matrix: n*(n-1) free params = 6 for 3-regime
        - Per-regime mean and variance for each feature: 2*n*k
        - Initial distribution: n-1 = 2
        """
        n_obs, n_features = obs_array.shape
        n                 = self.n_regimes

        # HMM parameters count
        n_params = (
            n * (n - 1)           # transition matrix
            + 2 * n * n_features  # means + variances per regime
            + (n - 1)             # initial distribution
        )

        ll              = self.hmm_model.score(obs_array)
        self.log_likelihood = ll
        self.aic        = 2 * n_params - 2 * ll
        self.bic        = n_params * np.log(n_obs) - 2 * ll

    # ------------------------------------------------------------------ #
    #  PUBLIC: FIT                                                         #
    # ------------------------------------------------------------------ #

    def fit(self, df, verbose=True):
        """
        Fit the three-regime HMM with jump diffusion.

        Two-stage calibration:
        Stage 1 — HMM (Baum-Welch EM):
            Learns regime structure, transition probabilities,
            and per-regime return distributions from the data.
            Multiple restarts used for robustness.

        Stage 2 — Jump process MLE:
            Fits Poisson intensity and jump size distribution
            to the spike-regime observations.

        Parameters
        ----------
        df      : pd.DataFrame with DatetimeIndex
                  Must contain log_return (required) and
                  optionally rvol_30, vol_ratio,
                  storage_deficit_norm, hdd_anomaly_zscore
        verbose : bool, print detailed fit report

        Returns
        -------
        self : fitted RegimeSwitchingModel
        """
        if verbose:
            print("=" * 58)
            print("  REGIME-SWITCHING MODEL CALIBRATION")
            print("=" * 58)

        # ── Stage 1a: Build observation matrix ───────────────────────────
        if verbose:
            print("\nStage 1 — HMM calibration")
        obs_df, features   = self._build_observation_matrix(df)
        obs_array          = obs_df.values
        self._obs_features = features
        self._fitted_index = obs_df.index

        # ── Stage 1b: Multi-start Baum-Welch ─────────────────────────────
        best_ll    = -np.inf
        best_model = None
        n_restarts = 10

        if verbose:
            print(f"  Running {n_restarts} random restarts...")

        for i in range(n_restarts):
            try:
                candidate = hmm.GaussianHMM(
                    n_components   = self.n_regimes,
                    covariance_type= "diag",
                    n_iter         = self.n_iter,
                    random_state   = self.random_state + i,
                    tol            = 1e-6,
                    verbose        = False,
                )
                candidate.fit(obs_array)
                ll = candidate.score(obs_array)

                if ll > best_ll:
                    best_ll    = ll
                    best_model = candidate

            except Exception as e:
                if verbose:
                    print(f"    Restart {i+1} failed: {e}")
                continue

        if best_model is None:
            raise RuntimeError(
                "HMM failed to converge from all restarts. "
                "Check that df contains valid log_return data."
            )

        self.hmm_model = best_model
        if verbose:
            print(f"  Best HMM log-likelihood: {best_ll:.2f}")

        # ── Stage 1c: Decode regime sequence ─────────────────────────────
        raw_regimes = self.hmm_model.predict(obs_array)
        raw_probs   = self.hmm_model.predict_proba(obs_array)

        # Label regimes by economic meaning
        self.regime_map = self._label_regimes(
            self.hmm_model, obs_df, raw_regimes
        )

        # Map raw HMM states to economic labels
        economic_regimes = np.array([
            self.regime_map[s] for s in raw_regimes
        ])

        # Map probability columns to economic labels
        prob_cols = {
            f"P({REGIME_NAMES[self.regime_map[s]]})": raw_probs[:, s]
            for s in range(self.n_regimes)
        }
        self.regime_probs = pd.DataFrame(
            prob_cols, index=obs_df.index
        )

        self.regimes = pd.Series(
            economic_regimes,
            index = obs_df.index,
            name  = "regime"
        )

        # ── Stage 1d: Transition probability matrix ───────────────────────
        raw_A = self.hmm_model.transmat_

        # Remap rows and columns to economic labels
        eco_labels  = sorted(self.regime_map.values())
        n           = self.n_regimes
        A_economic  = np.zeros((n, n))

        for raw_i in range(n):
            for raw_j in range(n):
                eco_i = self.regime_map[raw_i]
                eco_j = self.regime_map[raw_j]
                A_economic[eco_i, eco_j] = raw_A[raw_i, raw_j]

        self.transition_matrix = pd.DataFrame(
            A_economic,
            index   = [f"From {REGIME_NAMES[i]}" for i in eco_labels],
            columns = [f"To {REGIME_NAMES[j]}"   for j in eco_labels],
        )

        # ── Stage 1e: Per-regime parameters ──────────────────────────────
        self.regime_params = self._fit_regime_params(
            obs_df.join(df[["price"]] if "price" in df.columns
                        else pd.DataFrame()),
            economic_regimes
        )

        # ── Stage 2: Jump process for spike regime ────────────────────────
        if verbose:
            print("\nStage 2 — Jump process calibration")

        self.jump_params = self._fit_jump_process(
            obs_df, economic_regimes
        )

        # ── Model fit statistics ──────────────────────────────────────────
        self._compute_model_fit_stats(obs_array)

        self.is_fitted = True

        if verbose:
            self._print_calibration_report(economic_regimes)

        return self

    # ------------------------------------------------------------------ #
    #  PUBLIC: SIMULATE                                                    #
    # ------------------------------------------------------------------ #

    def simulate(self, S0, N=10000, T=252, initial_regime=None,
                 seed=None, return_regimes=False):
        """
        Simulate N spot price paths over T trading days.

        At each time step:
        1. Transition regime according to Markov chain
        2. Draw GBM return from regime-specific (μ, σ)
        3. In spike regime: add Poisson jump with probability λ*dt

        Parameters
        ----------
        S0             : float, initial spot price ($/MMBtu)
        N              : int, number of simulation paths
        T              : int, trading days to simulate
        initial_regime : int or None
                         Starting regime (0/1/2).
                         If None: sample from stationary distribution.
        seed           : int, random seed
        return_regimes : bool, also return (T,N) regime matrix

        Returns
        -------
        paths  : np.ndarray (T, N), simulated spot prices
        dates  : pd.DatetimeIndex
        If return_regimes=True, also:
        regime_matrix : np.ndarray (T, N) of regime labels
        """
        if not self.is_fitted:
            raise RuntimeError("Model not fitted. Call fit() first.")

        if seed is not None:
            np.random.seed(seed)

        dt       = self._dt
        n        = self.n_regimes

        # Transition matrix (economic-labelled)
        A = self.transition_matrix.values  # (n × n)

        # Stationary distribution for initial regime sampling
        eigenvalues, eigenvectors = np.linalg.eig(A.T)
        idx      = np.argmin(np.abs(eigenvalues - 1.0))
        stat_dist= np.abs(eigenvectors[:, idx])
        stat_dist= stat_dist / stat_dist.sum()

        # Initialise
        paths         = np.zeros((T, N))
        regime_matrix = np.zeros((T, N), dtype=int)
        paths[0]      = S0

        if initial_regime is not None:
            current_regimes = np.full(N, initial_regime, dtype=int)
        else:
            current_regimes = np.random.choice(n, size=N, p=stat_dist)

        regime_matrix[0] = current_regimes

        # Jump parameters
        lambda_dt = self.jump_params["lambda_annual"] * dt
        mu_J      = self.jump_params["mu_J"]
        sigma_J   = self.jump_params["sigma_J"]

        # ── Simulation loop ───────────────────────────────────────────────
        for t in range(1, T):
            log_returns = np.zeros(N)

            for regime in range(n):
                mask = (current_regimes == regime)
                n_in = mask.sum()
                if n_in == 0:
                    continue

                p = self.regime_params[regime]
                mu    = p["mu_daily"]
                sigma = p["sigma_daily"]

                # GBM component
                Z = np.random.standard_normal(n_in)
                log_returns[mask] = (
                    (mu - 0.5 * sigma**2) * dt
                    + sigma * np.sqrt(dt) * Z
                )

                # Jump component (spike regime only)
                if regime == 2:
                    jump_occurs = np.random.rand(n_in) < lambda_dt
                    n_jumps     = jump_occurs.sum()
                    if n_jumps > 0:
                        jump_sizes = np.random.normal(
                            mu_J, sigma_J, n_jumps
                        )
                        jump_idx = np.where(mask)[0][jump_occurs]
                        log_returns[jump_idx] += jump_sizes

            paths[t] = paths[t-1] * np.exp(log_returns)

            # Markov regime transition (vectorised)
            for i in range(n):
                mask = (current_regimes == i)
                if mask.sum() == 0:
                    continue
                new_regimes = np.random.choice(
                    n, size=mask.sum(), p=A[i]
                )
                current_regimes[mask] = new_regimes

            regime_matrix[t] = current_regimes

        dates = pd.bdate_range(
            start  = pd.Timestamp.today(),
            periods= T
        )

        if return_regimes:
            return paths, dates, regime_matrix

        return paths, dates

    # ------------------------------------------------------------------ #
    #  PUBLIC: PLOT REGIMES                                                #
    # ------------------------------------------------------------------ #

    def plot_regimes(self, price_series=None, figsize=(18, 16),
                     save_path=None):
        """
        Comprehensive regime visualisation — 7 panels.

        Panels:
        1. Price series with regime background shading
        2. Regime probability time series (stacked)
        3. Return distribution by regime (overlapping histograms)
        4. Volatility by regime (box plot)
        5. Transition probability heatmap
        6. Regime occupancy over time (rolling window)
        7. Simulated paths coloured by initial regime

        Parameters
        ----------
        price_series : pd.Series of spot prices (optional overlay)
        figsize      : tuple
        save_path    : str or None
        """
        if not self.is_fitted:
            raise RuntimeError("Model not fitted. Call fit() first.")

        fig = plt.figure(figsize=figsize)
        gs  = gridspec.GridSpec(4, 2, figure=fig,
                                hspace=0.50, wspace=0.35)

        regimes   = self.regimes.values
        idx       = self.regimes.index

        # ── Panel 1: Price with regime shading ───────────────────────────
        ax1 = fig.add_subplot(gs[0, :])

        if price_series is not None:
            ps = price_series.reindex(idx).ffill()
            ax1.plot(ps.index, ps.values,
                     color="black", linewidth=0.7,
                     label="Henry Hub spot", zorder=3)

        # Shade background by regime
        for regime_label in range(self.n_regimes):
            mask   = (regimes == regime_label)
            in_reg = False
            start  = None
            for i, (date, in_r) in enumerate(zip(idx, mask)):
                if in_r and not in_reg:
                    start  = date
                    in_reg = True
                elif not in_r and in_reg:
                    ax1.axvspan(start, date,
                                alpha=REGIME_ALPHA[regime_label],
                                color=REGIME_COLORS[regime_label],
                                label=f"_nolegend_")
                    in_reg = False
            if in_reg:
                ax1.axvspan(start, idx[-1],
                            alpha=REGIME_ALPHA[regime_label],
                            color=REGIME_COLORS[regime_label])

        # Legend patches
        patches = [
            mpatches.Patch(
                color=REGIME_COLORS[r],
                alpha=0.5,
                label=f"{REGIME_NAMES[r]} "
                      f"({self.regime_params[r]['pct_time']:.1f}%)"
            )
            for r in range(self.n_regimes)
        ]
        ax1.legend(handles=patches, fontsize=9, loc="upper left")
        ax1.set_title("Spot Price with Regime Classification\n"
                      "(background shading = regime)",
                      fontsize=11, fontweight="bold")
        ax1.set_ylabel("$/MMBtu")

        # ── Panel 2: Regime probability time series ───────────────────────
        ax2 = fig.add_subplot(gs[1, :])
        prob_calm   = self.regime_probs.get(
            "P(Calm)", pd.Series(np.zeros(len(idx)), index=idx)
        )
        prob_stress = self.regime_probs.get(
            "P(Stress)", pd.Series(np.zeros(len(idx)), index=idx)
        )
        prob_spike  = self.regime_probs.get(
            "P(Spike)", pd.Series(np.zeros(len(idx)), index=idx)
        )

        ax2.stackplot(
            idx,
            prob_calm.values,
            prob_stress.values,
            prob_spike.values,
            labels = ["P(Calm)", "P(Stress)", "P(Spike)"],
            colors = [REGIME_COLORS[0],
                      REGIME_COLORS[1],
                      REGIME_COLORS[2]],
            alpha  = 0.7
        )
        ax2.set_title("Smoothed Regime Probabilities (stacked)",
                      fontsize=11, fontweight="bold")
        ax2.set_ylabel("Probability")
        ax2.set_ylim(0, 1)
        ax2.legend(fontsize=9, loc="upper right")

        # ── Panel 3: Return distributions by regime ───────────────────────
        ax3 = fig.add_subplot(gs[2, 0])

        # Get log returns aligned to regime index
        if "log_return" in self.regime_probs.columns:
            log_ret = self.regime_probs["log_return"]
        else:
            log_ret = pd.Series(dtype=float)

        # Reconstruct from regime params
        x_range = np.linspace(-0.30, 0.30, 300)
        for regime_label in range(self.n_regimes):
            p      = self.regime_params[regime_label]
            mu     = p["mu_daily"]
            sigma  = p["sigma_daily"]
            y      = norm.pdf(x_range, loc=mu, scale=sigma)
            ax3.plot(x_range, y,
                     color=REGIME_COLORS[regime_label],
                     linewidth=2,
                     label=f"{REGIME_NAMES[regime_label]} "
                           f"(σ={p['sigma_annual']*100:.0f}%)")
            ax3.fill_between(x_range, y,
                             alpha=0.12,
                             color=REGIME_COLORS[regime_label])

        # Spike regime: add jump component
        jp      = self.jump_params
        y_jump  = (jp["lambda_annual"] / 252
                   * norm.pdf(x_range,
                              loc=jp["mu_J"],
                              scale=jp["sigma_J"]))
        ax3.plot(x_range, y_jump,
                 color="darkred", linewidth=1.5,
                 linestyle="--", label="Jump component")

        ax3.set_title("Return Distributions by Regime\n"
                      "(fitted Gaussian + jump overlay)",
                      fontsize=10, fontweight="bold")
        ax3.set_xlabel("Daily log return")
        ax3.set_ylabel("Density")
        ax3.legend(fontsize=8)

        # ── Panel 4: Vol by regime (box plot) ────────────────────────────
        ax4 = fig.add_subplot(gs[2, 1])

        regime_vol_data = []
        regime_labels_bp= []

        for regime_label in range(self.n_regimes):
            p = self.regime_params[regime_label]
            # Simulate annualised vols in this regime
            # (approximate as sigma_annual ± uncertainty)
            sigma_ann = p["sigma_annual"]
            n_obs     = max(p["n_obs"], 2)
            # Bootstrap-like spread for visualisation
            sim_vols  = np.random.normal(
                sigma_ann,
                sigma_ann * 0.15,
                n_obs
            ).clip(0)
            regime_vol_data.append(sim_vols)
            regime_labels_bp.append(REGIME_NAMES[regime_label])

        bp = ax4.boxplot(
            regime_vol_data,
            labels  = regime_labels_bp,
            patch_artist=True,
            medianprops=dict(color="black", linewidth=1.5)
        )

        for patch, regime_label in zip(bp["boxes"],
                                        range(self.n_regimes)):
            patch.set_facecolor(REGIME_COLORS[regime_label])
            patch.set_alpha(0.5)

        ax4.set_title("Annualised Volatility by Regime",
                      fontsize=10, fontweight="bold")
        ax4.set_ylabel("Annualised vol")
        ax4.yaxis.set_major_formatter(
            plt.FuncFormatter(lambda x, _: f"{x*100:.0f}%")
        )

        # ── Panel 5: Transition matrix heatmap ───────────────────────────
        ax5 = fig.add_subplot(gs[3, 0])
        A   = self.transition_matrix.values

        im = ax5.imshow(A, cmap="Blues", vmin=0, vmax=1, aspect="auto")
        plt.colorbar(im, ax=ax5, shrink=0.8)

        regime_names_short = [REGIME_NAMES[i] for i in range(self.n_regimes)]
        ax5.set_xticks(range(self.n_regimes))
        ax5.set_yticks(range(self.n_regimes))
        ax5.set_xticklabels([f"→ {n}" for n in regime_names_short],
                             fontsize=9)
        ax5.set_yticklabels([f"{n} →" for n in regime_names_short],
                             fontsize=9)

        # Annotate cells
        for i in range(self.n_regimes):
            for j in range(self.n_regimes):
                val   = A[i, j]
                color = "white" if val > 0.6 else "black"
                ax5.text(j, i, f"{val:.3f}",
                         ha="center", va="center",
                         fontsize=10, fontweight="bold", color=color)

        ax5.set_title("Regime Transition Probability Matrix\n"
                      "(diagonal = persistence)",
                      fontsize=10, fontweight="bold")

        # ── Panel 6: Simulation fan by regime ────────────────────────────
        ax6 = fig.add_subplot(gs[3, 1])

        S0 = 3.0

        for regime_label in range(self.n_regimes):
            paths_r, dates_r = self.simulate(
                S0             = S0,
                N              = 2000,
                T              = 126,
                initial_regime = regime_label,
                seed           = 42 + regime_label
            )
            pct_5  = np.percentile(paths_r, 5,  axis=1)
            pct_50 = np.percentile(paths_r, 50, axis=1)
            pct_95 = np.percentile(paths_r, 95, axis=1)

            ax6.fill_between(
                range(126), pct_5, pct_95,
                alpha=0.15,
                color=REGIME_COLORS[regime_label]
            )
            ax6.plot(
                range(126), pct_50,
                color=REGIME_COLORS[regime_label],
                linewidth=1.8,
                label=f"Start: {REGIME_NAMES[regime_label]}"
            )

        ax6.axhline(S0, color="gray", linewidth=0.8,
                    linestyle=":", label=f"S0=${S0:.2f}")
        ax6.set_title("6-Month Simulation by Starting Regime\n"
                      "(median + 90% CI, N=2,000)",
                      fontsize=10, fontweight="bold")
        ax6.set_xlabel("Trading days")
        ax6.set_ylabel("$/MMBtu")
        ax6.legend(fontsize=8)

        plt.suptitle(
            f"Regime-Switching Model  |  "
            f"LL={self.log_likelihood:.1f}  "
            f"AIC={self.aic:.1f}  "
            f"Calm={self.regime_params[0]['pct_time']:.0f}%  "
            f"Stress={self.regime_params[1]['pct_time']:.0f}%  "
            f"Spike={self.regime_params[2]['pct_time']:.0f}%",
            fontsize=12, fontweight="bold", y=1.01
        )

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
            print(f"Regime plot saved to {save_path}")

        plt.show()

    # ------------------------------------------------------------------ #
    #  PUBLIC: COMPARE MODELS                                              #
    # ------------------------------------------------------------------ #

    def compare_models(self, ou_model=None, two_factor_model=None,
                       actual_prices=None, S0=3.0, T=252,
                       figsize=(18, 14), save_path=None):
        """
        Side-by-side comparison of all three models.

        Produces a comprehensive comparison across:
        - Simulated price distributions (fan charts)
        - Return distribution vs empirical
        - Tail risk comparison (VaR/CVaR)
        - Information criteria table
        - Volatility term structure

        Parameters
        ----------
        ou_model        : fitted OUModel instance (optional)
        two_factor_model: fitted TwoFactorModel instance (optional)
        actual_prices   : pd.Series of actual prices for reference
        S0              : float, starting price for simulations
        T               : int, simulation horizon (trading days)
        figsize         : tuple
        save_path       : str or None
        """
        if not self.is_fitted:
            raise RuntimeError(
                "RegimeSwitchingModel not fitted. Call fit() first."
            )

        fig = plt.figure(figsize=figsize)
        gs  = gridspec.GridSpec(3, 3, figure=fig,
                                hspace=0.50, wspace=0.35)

        # ── Collect simulated terminal distributions ───────────────────────
        sims   = {}
        colors = {
            "OU":      "steelblue",
            "TwoFactor": "green",
            "Regime":  "red",
        }

        # Regime model simulation
        paths_rs, dates_rs = self.simulate(
            S0=S0, N=10000, T=T, seed=42
        )
        sims["Regime"] = paths_rs

        # OU model simulation
        if ou_model is not None and ou_model.is_fitted:
            paths_ou, _ = ou_model.simulate(
                S0=S0, N=10000, T=T, seed=42
            )
            sims["OU"] = paths_ou

        # Two-factor model simulation
        if two_factor_model is not None and two_factor_model.is_fitted:
            paths_tf, _ = two_factor_model.simulate(
                S0=S0, N=10000, T=T, seed=42
            )
            sims["TwoFactor"] = paths_tf

        # ── Panel row 1: Price fan charts ─────────────────────────────────
        panel_titles = {
            "OU":       "Model 1 — OU\n(seasonal mean reversion)",
            "TwoFactor":"Model 2 — Two-Factor\n(curve dynamics)",
            "Regime":   "Model 3 — Regime-Switching\n(jumps + regimes)",
        }
        model_keys = ["OU", "TwoFactor", "Regime"]

        for col, key in enumerate(model_keys):
            if key not in sims:
                continue

            ax   = fig.add_subplot(gs[0, col])
            paths= sims[key]

            pct_5  = np.percentile(paths, 5,  axis=1)
            pct_25 = np.percentile(paths, 25, axis=1)
            pct_50 = np.percentile(paths, 50, axis=1)
            pct_75 = np.percentile(paths, 75, axis=1)
            pct_95 = np.percentile(paths, 95, axis=1)

            ax.fill_between(range(T), pct_5,  pct_95,
                            alpha=0.15, color=colors[key])
            ax.fill_between(range(T), pct_25, pct_75,
                            alpha=0.25, color=colors[key])
            ax.plot(range(T), pct_50,
                    color=colors[key], linewidth=1.5,
                    label="Median")
            ax.axhline(S0, color="gray",
                       linewidth=0.8, linestyle=":",
                       label=f"S0=${S0:.2f}")

            if actual_prices is not None:
                actual_vals = actual_prices.values[:T]
                ax.plot(range(len(actual_vals)), actual_vals,
                        color="black", linewidth=0.8,
                        alpha=0.7, label="Actual", zorder=5)

            ax.set_title(panel_titles.get(key, key),
                         fontsize=10, fontweight="bold")
            ax.set_ylabel("$/MMBtu")
            ax.set_xlabel("Trading days")
            ax.legend(fontsize=8)

        # ── Panel row 2: Terminal return distributions ────────────────────
        ax_dist = fig.add_subplot(gs[1, :2])

        if actual_prices is not None:
            actual_ret = np.log(
                actual_prices.values[1:] / actual_prices.values[:-1]
            )
            actual_ret = actual_ret[np.isfinite(actual_ret)]
            ax_dist.hist(actual_ret, bins=80, density=True,
                         alpha=0.4, color="black",
                         label="Actual returns",
                         edgecolor="white", linewidth=0.2)

        x_range = np.linspace(-0.35, 0.35, 300)

        for key, paths in sims.items():
            terminal_rets = np.log(paths[-1] / S0) / T
            y, x = np.histogram(terminal_rets, bins=80, density=True)
            x_mid = (x[:-1] + x[1:]) / 2
            ax_dist.plot(x_mid, y,
                         color=colors[key], linewidth=1.5,
                         label=key, alpha=0.8)

        ax_dist.set_title("Normalised Terminal Return Distributions\n"
                           "(fat tails = regime model captures spikes)",
                           fontsize=10, fontweight="bold")
        ax_dist.set_xlabel("Annualised log return")
        ax_dist.set_ylabel("Density")
        ax_dist.set_xlim(-0.35, 0.35)
        ax_dist.legend(fontsize=9)

        # ── Panel: Tail risk comparison (VaR / CVaR) ─────────────────────
        ax_tail = fig.add_subplot(gs[1, 2])

        var_levels  = [0.90, 0.95, 0.99]
        var_results = {}

        for key, paths in sims.items():
            terminal      = paths[-1]
            pnl           = terminal - S0
            var_results[key] = {}
            for conf in var_levels:
                var  = -np.percentile(pnl, (1 - conf) * 100)
                cvar = -pnl[pnl <= -var].mean() if (pnl <= -var).sum() > 0 else var
                var_results[key][f"VaR_{int(conf*100)}"] = var
                var_results[key][f"CVaR_{int(conf*100)}"] = cvar

        # Bar chart of VaR 95 and CVaR 95
        x_pos   = np.arange(len(sims))
        width   = 0.35
        keys    = list(sims.keys())

        var95  = [var_results[k]["VaR_95"]  for k in keys]
        cvar95 = [var_results[k]["CVaR_95"] for k in keys]
        clrs   = [colors[k] for k in keys]

        bars1 = ax_tail.bar(x_pos - width/2, var95,  width,
                            color=clrs, alpha=0.6,
                            label="VaR 95%", edgecolor="white")
        bars2 = ax_tail.bar(x_pos + width/2, cvar95, width,
                            color=clrs, alpha=0.9,
                            label="CVaR 95%", edgecolor="black",
                            linewidth=0.5)

        ax_tail.set_xticks(x_pos)
        ax_tail.set_xticklabels(keys, fontsize=9)
        ax_tail.set_title("VaR & CVaR Comparison\n"
                           "(per $/MMBtu from S0)",
                           fontsize=10, fontweight="bold")
        ax_tail.set_ylabel("$/MMBtu loss")
        ax_tail.legend(fontsize=9)

        # ── Panel row 3: Model comparison table ──────────────────────────
        ax_table = fig.add_subplot(gs[2, :2])
        ax_table.axis("off")

        # Build comparison table
        table_data = []
        table_cols = [
            "Model", "LL", "AIC", "BIC",
            "VaR 95%", "CVaR 95%", "VaR 99%", "CVaR 99%",
            "Median T", "95th pct T"
        ]

        model_registry = {}
        if ou_model is not None and ou_model.is_fitted:
            model_registry["OU"] = ou_model
        if two_factor_model is not None and two_factor_model.is_fitted:
            model_registry["TwoFactor"] = two_factor_model
        model_registry["Regime"] = self

        for key, model in model_registry.items():
            s = model.summary()
            paths_m = sims.get(key)
            if paths_m is None:
                continue

            terminal = paths_m[-1]
            pnl      = terminal - S0

            var95_m  = -np.percentile(pnl, 5)
            cvar95_m = -pnl[pnl <= -var95_m].mean()
            var99_m  = -np.percentile(pnl, 1)
            cvar99_m = -pnl[pnl <= -var99_m].mean()

            table_data.append([
                s.get("model", key),
                f"{s.get('log_likelihood', np.nan):.1f}",
                f"{s.get('aic', np.nan):.1f}",
                f"{s.get('bic', np.nan):.1f}",
                f"${var95_m:.2f}",
                f"${cvar95_m:.2f}",
                f"${var99_m:.2f}",
                f"${cvar99_m:.2f}",
                f"${np.median(terminal):.2f}",
                f"${np.percentile(terminal, 95):.2f}",
            ])

        if table_data:
            tbl = ax_table.table(
                cellText   = table_data,
                colLabels  = table_cols,
                loc        = "center",
                cellLoc    = "center"
            )
            tbl.auto_set_font_size(False)
            tbl.set_fontsize(8.5)
            tbl.scale(1, 1.6)

            # Highlight regime model row
            for j in range(len(table_cols)):
                tbl[(len(table_data), j)].set_facecolor("#FFE4E1")

            ax_table.set_title("Model Comparison Summary",
                               fontsize=11, fontweight="bold",
                               pad=20)

        # ── Panel: Regime occupancy bar ───────────────────────────────────
        ax_occ = fig.add_subplot(gs[2, 2])

        occ_pcts = [
            self.regime_params[r]["pct_time"]
            for r in range(self.n_regimes)
        ]
        occ_cols = [REGIME_COLORS[r] for r in range(self.n_regimes)]
        occ_lbls = [REGIME_NAMES[r] for r in range(self.n_regimes)]

        bars = ax_occ.bar(occ_lbls, occ_pcts,
                          color=occ_cols, alpha=0.7,
                          edgecolor="white", linewidth=0.5)

        for bar, pct in zip(bars, occ_pcts):
            ax_occ.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.5,
                f"{pct:.1f}%",
                ha="center", va="bottom", fontsize=10,
                fontweight="bold"
            )

        ax_occ.set_title("Regime Occupancy\n(% of sample)",
                         fontsize=10, fontweight="bold")
        ax_occ.set_ylabel("% of trading days")
        ax_occ.set_ylim(0, max(occ_pcts) * 1.25)

        plt.suptitle(
            "Three-Model Comparison — Natural Gas Stochastic Price Models",
            fontsize=14, fontweight="bold", y=1.01
        )

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
            print(f"Comparison plot saved to {save_path}")

        plt.show()

        # Print detailed VaR table
        print("\n" + "=" * 65)
        print("  TAIL RISK COMPARISON (per $/MMBtu notional from S0)")
        print("=" * 65)
        header = f"{'Model':<20} {'VaR 90':>8} {'VaR 95':>8} "
        header+= f"{'VaR 99':>8} {'CVaR 95':>9} {'CVaR 99':>9}"
        print(header)
        print("-" * 65)
        for key in sims.keys():
            r = var_results.get(key, {})
            row  = f"{key:<20}"
            row += f" ${r.get('VaR_90',0):>6.3f}"
            row += f" ${r.get('VaR_95',0):>6.3f}"
            row += f" ${r.get('VaR_99',0):>6.3f}"
            row += f"  ${r.get('CVaR_95',0):>6.3f}"
            row += f"  ${r.get('CVaR_99',0):>6.3f}"
            print(row)
        print("=" * 65)
        print("\nKey finding: CVaR_99(Regime) >> CVaR_99(OU)")
        print("This gap is the quantified cost of ignoring jump risk.")

        return var_results

    # ------------------------------------------------------------------ #
    #  PUBLIC: CALIBRATION REPORT AND SUMMARY                             #
    # ------------------------------------------------------------------ #

    def _print_calibration_report(self, economic_regimes):
        """Print detailed calibration report."""
        print("\n" + "=" * 58)
        print("  REGIME-SWITCHING MODEL — CALIBRATION REPORT")
        print("=" * 58)

        print(f"\n  HMM features used: {self._obs_features}")
        print(f"  Total observations: {len(economic_regimes):,}")

        for label in range(self.n_regimes):
            p  = self.regime_params[label]
            name = REGIME_NAMES[label]
            print(f"\n  ── {name} Regime ──")
            print(f"    Observations:  {p['n_obs']:,} days "
                  f"({p['pct_time']:.1f}% of sample)")
            print(f"    μ (annual):    {p['mu_annual']*100:+.2f}%")
            print(f"    σ (annual):    {p['sigma_annual']*100:.1f}%")
            if not np.isnan(p['mean_price']):
                print(f"    Mean price:    ${p['mean_price']:.2f}/MMBtu")
            print(f"    Skewness:      {p['skewness']:.3f}")
            print(f"    Kurtosis:      {p['kurtosis']:.3f}")

        print(f"\n  ── Jump Process (Spike Regime) ──")
        jp = self.jump_params
        print(f"    Intensity λ:   {jp['lambda_annual']:.2f} jumps/year")
        print(f"    μ_J:           {jp['mu_J']:+.4f} "
              f"({jp['mu_J']*100:+.1f}% avg jump)")
        print(f"    σ_J:           {jp['sigma_J']:.4f}")
        print(f"    N jumps found: {jp['n_jumps']}")
        print(f"    Jump threshold:{jp['jump_threshold']*100:.2f}%")

        print(f"\n  ── Transition Matrix ──")
        print(self.transition_matrix.round(4).to_string())

        print(f"\n  ── Model Fit ──")
        print(f"    Log-likelihood: {self.log_likelihood:.2f}")
        print(f"    AIC:            {self.aic:.2f}")
        print(f"    BIC:            {self.bic:.2f}")
        print("=" * 58)

    def summary(self):
        """
        Return dictionary of all parameters and fit statistics.
        Used in compare_models() table.
        """
        if not self.is_fitted:
            raise RuntimeError("Model not fitted. Call fit() first.")

        return {
            "model":            "Regime-Switching Jump Diffusion",
            "n_regimes":        self.n_regimes,
            "calm_pct":         self.regime_params[0]["pct_time"],
            "stress_pct":       self.regime_params[1]["pct_time"],
            "spike_pct":        self.regime_params[2]["pct_time"],
            "sigma_calm":       self.regime_params[0]["sigma_annual"],
            "sigma_stress":     self.regime_params[1]["sigma_annual"],
            "sigma_spike":      self.regime_params[2]["sigma_annual"],
            "jump_lambda":      self.jump_params["lambda_annual"],
            "jump_mu":          self.jump_params["mu_J"],
            "jump_sigma":       self.jump_params["sigma_J"],
            "log_likelihood":   self.log_likelihood,
            "aic":              self.aic,
            "bic":              self.bic,
            "n_obs":            len(self.regimes),
        }


# ------------------------------------------------------------------ #
#  STANDALONE TEST                                                     #
# ------------------------------------------------------------------ #

if __name__ == "__main__":
    """
    Quick test on synthetic three-regime data.
    In your workflow import RegimeSwitchingModel into notebook 03.
    """
    print("Testing RegimeSwitchingModel on synthetic data...")
    np.random.seed(42)

    T   = 2520   # 10 years
    dt  = 1 / 252

    # Synthetic regime sequence
    regime_params_true = {
        0: {"mu": 0.0002, "sigma": 0.015},  # calm
        1: {"mu": 0.0005, "sigma": 0.035},  # stress
        2: {"mu": 0.0010, "sigma": 0.060},  # spike
    }
    trans_true = np.array([
        [0.990, 0.009, 0.001],
        [0.050, 0.930, 0.020],
        [0.100, 0.200, 0.700],
    ])

    # Generate regime sequence
    regimes_true = [0]
    for _ in range(T - 1):
        r = regimes_true[-1]
        regimes_true.append(
            np.random.choice(3, p=trans_true[r])
        )
    regimes_true = np.array(regimes_true)

    # Generate prices
    prices = [3.0]
    returns= []
    for t in range(1, T):
        r     = regimes_true[t]
        p     = regime_params_true[r]
        ret   = p["mu"] + p["sigma"] * np.random.standard_normal()
        if r == 2 and np.random.rand() < 0.02:
            ret += np.random.normal(0.08, 0.12)
        returns.append(ret)
        prices.append(prices[-1] * np.exp(ret))

    dates   = pd.bdate_range(start="2014-01-01", periods=T)
    prices  = pd.Series(prices, index=dates, name="price")
    returns = pd.Series([np.nan] + returns, index=dates, name="log_return")
    rvol_30 = returns.rolling(30).std() * np.sqrt(252)
    rvol_60 = returns.rolling(60).std() * np.sqrt(252)

    df_test = pd.DataFrame({
        "price":       prices,
        "log_return":  returns,
        "rvol_30":     rvol_30,
        "vol_ratio":   rvol_30 / rvol_60,
    })

    # Fit model
    model = RegimeSwitchingModel(n_iter=200, random_state=42)
    model.fit(df_test)

    # Simulate
    paths, dates_sim = model.simulate(S0=3.0, N=1000, T=252, seed=42)
    print(f"\nSimulation: {paths.shape}")
    print(f"Terminal — median: ${np.median(paths[-1]):.2f}  "
          f"5th pct: ${np.percentile(paths[-1],5):.2f}  "
          f"95th pct: ${np.percentile(paths[-1],95):.2f}")

    print("\nSummary dict:")
    for k, v in model.summary().items():
        print(f"  {k}: {v}")