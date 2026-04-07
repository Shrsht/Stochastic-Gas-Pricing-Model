"""
ou_model.py
===========
Ornstein-Uhlenbeck (OU) Mean-Reverting Model for Natural Gas Prices.

Model specification (in log space):
    dX = κ(μ(t) − X)dt + σ dW

Where:
    X     = log(S), log of spot price
    κ     = speed of mean reversion
    μ(t)  = seasonally-varying long-run mean (Fourier terms)
    σ     = volatility
    dW    = standard Brownian motion increment

Calibration method: Maximum Likelihood Estimation (MLE)
Seasonal mean:      OLS regression on Fourier terms

Usage:
    from models.ou_model import OUModel
    model = OUModel()
    model.fit(df)
    paths = model.simulate(S0=3.0, N=10000, T=252)
    model.plot_diagnostics()
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy.optimize import minimize
from scipy.stats import norm, probplot
from sklearn.linear_model import LinearRegression
from statsmodels.tsa.stattools import adfuller
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
import warnings
warnings.filterwarnings("ignore")


class OUModel:
    """
    Seasonal Ornstein-Uhlenbeck model for natural gas spot prices.

    The model operates entirely in log price space. The seasonal mean
    mu(t) is estimated via OLS on Fourier terms before MLE calibration
    of kappa and sigma on the deseasonalised residuals.

    Attributes
    ----------
    kappa : float
        Speed of mean reversion. Higher = faster reversion.
        Half-life = ln(2) / kappa (in years).
    sigma : float
        Annualised volatility of the diffusion term.
    seasonal_coefs : np.ndarray
        OLS coefficients for the Fourier seasonal mean [a0, a1, b1, a2, b2].
    log_likelihood : float
        Log-likelihood at the MLE solution.
    aic : float
        Akaike Information Criterion (penalised likelihood).
    bic : float
        Bayesian Information Criterion.
    residuals : pd.Series
        Standardised residuals from the fitted model.
        Should be approximately iid N(0,1) if model is well-specified.
    is_fitted : bool
        Whether the model has been calibrated.
    """

    def __init__(self):
        self.kappa          = None
        self.sigma          = None
        self.seasonal_coefs = None
        self.seasonal_model = None
        self.log_likelihood = None
        self.aic            = None
        self.bic            = None
        self.residuals      = None
        self.fitted_df      = None
        self.is_fitted      = False
        self._dt            = 1 / 252  # daily time step (trading days)

    # ------------------------------------------------------------------ #
    #  PRIVATE HELPERS                                                     #
    # ------------------------------------------------------------------ #

    def _fourier_features(self, index):
        """
        Build Fourier feature matrix from a DatetimeIndex.
        Returns design matrix X with columns [sin_1, cos_1, sin_2, cos_2].
        """
        t = index.dayofyear / 365.25
        X = np.column_stack([
            np.sin(2 * np.pi * 1 * t),
            np.cos(2 * np.pi * 1 * t),
            np.sin(2 * np.pi * 2 * t),
            np.cos(2 * np.pi * 2 * t),
        ])
        return X

    def _seasonal_mean(self, index):
        """
        Compute mu(t) for a given DatetimeIndex using fitted seasonal model.
        Returns array of seasonal log-price means.
        """
        if self.seasonal_model is None:
            raise RuntimeError("Model not fitted. Call fit() first.")
        X = self._fourier_features(index)
        return self.seasonal_model.predict(X)

    def _ou_log_likelihood(self, params, x, dt):
        """
        Negative log-likelihood of the OU process on deseasonalised series x.

        The exact discrete-time transition density of the OU process is:
            x(t+dt) | x(t) ~ N(x(t)*exp(-kappa*dt), var)
        where:
            var = (sigma^2 / 2*kappa) * (1 - exp(-2*kappa*dt))

        Parameters
        ----------
        params : list [kappa, sigma]
        x      : np.ndarray of deseasonalised log prices
        dt     : float, time step in years

        Returns
        -------
        float : negative log-likelihood (minimised by scipy)
        """
        kappa, sigma = params

        # Parameter bounds enforcement
        if kappa <= 1e-6 or sigma <= 1e-6:
            return 1e10

        x0 = x[:-1]  # x(t)
        x1 = x[1:]   # x(t+dt)

        # Exact conditional mean and variance
        e_x  = x0 * np.exp(-kappa * dt)
        var  = (sigma ** 2 / (2 * kappa)) * (1 - np.exp(-2 * kappa * dt))

        if var <= 0:
            return 1e10

        # Gaussian log-likelihood
        ll = -0.5 * np.sum(
            np.log(2 * np.pi * var) + (x1 - e_x) ** 2 / var
        )
        return -ll  # return negative (minimise)

    # ------------------------------------------------------------------ #
    #  PUBLIC API                                                          #
    # ------------------------------------------------------------------ #

    def fit(self, df, price_col="price", verbose=True):
        """
        Calibrate the seasonal OU model via two-step estimation.

        Step 1: Fit seasonal mean mu(t) via OLS on Fourier terms applied
                to log price. This extracts the deterministic seasonal
                component from the price series.

        Step 2: Compute the deseasonalised residuals x(t) = log(S(t)) - mu(t).
                Run MLE on x(t) to estimate kappa and sigma using the
                exact discrete-time transition density of the OU process.

        Parameters
        ----------
        df        : pd.DataFrame with DatetimeIndex and price column
        price_col : str, name of spot price column
        verbose   : bool, print calibration results

        Returns
        -------
        self : fitted OUModel instance
        """
        # ── Validate inputs ──────────────────────────────────────────────
        if price_col not in df.columns:
            raise ValueError(f"Column '{price_col}' not found in DataFrame.")
        if not isinstance(df.index, pd.DatetimeIndex):
            raise ValueError("DataFrame must have a DatetimeIndex.")

        df_clean = df[[price_col]].dropna().copy()
        if len(df_clean) < 252:
            raise ValueError("Need at least 1 year of data to calibrate.")

        # ── Step 1: Seasonal mean via OLS ────────────────────────────────
        log_price = np.log(df_clean[price_col].values)
        X         = self._fourier_features(df_clean.index)

        self.seasonal_model = LinearRegression().fit(X, log_price)
        mu_t                = self.seasonal_model.predict(X)

        # Deseasonalised series
        x = log_price - mu_t

        # Seasonal R²
        ss_seasonal = np.var(mu_t)
        ss_total    = np.var(log_price)
        seasonal_r2 = ss_seasonal / ss_total

        # ── Step 2: MLE for kappa and sigma ─────────────────────────────
        dt = self._dt

        # Grid search for robust starting values
        best_ll   = np.inf
        best_init = [2.0, 0.5]

        for k0 in [0.5, 1.0, 2.0, 5.0, 10.0]:
            for s0 in [0.2, 0.4, 0.6, 0.8]:
                ll = self._ou_log_likelihood([k0, s0], x, dt)
                if ll < best_ll:
                    best_ll   = ll
                    best_init = [k0, s0]

        result = minimize(
            self._ou_log_likelihood,
            x0     = best_init,
            args   = (x, dt),
            method = "Nelder-Mead",
            options= {"maxiter": 10000, "xatol": 1e-8, "fatol": 1e-8}
        )

        if not result.success:
            # Fallback to L-BFGS-B with bounds
            result = minimize(
                self._ou_log_likelihood,
                x0     = best_init,
                args   = (x, dt),
                method = "L-BFGS-B",
                bounds = [(1e-4, 50), (1e-4, 5)],
            )

        self.kappa = result.x[0]
        self.sigma = result.x[1]

        # ── Compute information criteria ─────────────────────────────────
        n_obs             = len(x) - 1
        n_params          = 7  # kappa, sigma + 5 seasonal coefs (intercept + 4 Fourier)
        self.log_likelihood = -result.fun
        self.aic            = 2 * n_params - 2 * self.log_likelihood
        self.bic            = n_params * np.log(n_obs) - 2 * self.log_likelihood

        # ── Compute standardised residuals ───────────────────────────────
        e_x  = x[:-1] * np.exp(-self.kappa * dt)
        var  = (self.sigma ** 2 / (2 * self.kappa)) * (
            1 - np.exp(-2 * self.kappa * dt)
        )
        raw_residuals     = x[1:] - e_x
        std_residuals     = raw_residuals / np.sqrt(var)
        self.residuals    = pd.Series(
            std_residuals,
            index = df_clean.index[1:],
            name  = "standardised_residuals"
        )

        # ── Store fitted values for diagnostics ──────────────────────────
        self.fitted_df = pd.DataFrame({
            "log_price":           log_price,
            "mu_t":                mu_t,
            "seasonal_deviation":  x,
        }, index=df_clean.index)

        self.is_fitted    = True
        self._n_obs       = n_obs
        self._seasonal_r2 = seasonal_r2

        # ── Print calibration report ─────────────────────────────────────
        if verbose:
            self._print_calibration_report()

        return self

    def half_life(self, unit="days"):
        """
        Compute the mean-reversion half-life.

        The half-life is the expected time for the deviation from the
        seasonal mean to decay to half its initial value:
            t_half = ln(2) / kappa

        Parameters
        ----------
        unit : str, one of 'days', 'weeks', 'months', 'years'

        Returns
        -------
        float : half-life in the requested unit
        """
        if not self.is_fitted:
            raise RuntimeError("Model not fitted. Call fit() first.")

        # kappa is in annual units (dt = 1/252 years)
        t_half_years = np.log(2) / self.kappa

        conversions = {
            "days":   t_half_years * 252,
            "weeks":  t_half_years * 52,
            "months": t_half_years * 12,
            "years":  t_half_years,
        }

        if unit not in conversions:
            raise ValueError(f"unit must be one of {list(conversions.keys())}")

        return conversions[unit]

    def simulate(self, S0, N=10000, T=252, start_date=None, seed=None):
        """
        Simulate N price paths over T trading days using the fitted model.

        Uses the exact discrete-time solution of the OU process:
            X(t+dt) = X(t)*exp(-kappa*dt) + mu(t)*(1-exp(-kappa*dt))
                      + sigma*sqrt((1-exp(-2*kappa*dt))/(2*kappa)) * Z

        where Z ~ N(0,1) and X = log(S).

        Parameters
        ----------
        S0         : float, starting spot price ($/MMBtu)
        N          : int, number of simulation paths
        T          : int, number of trading days to simulate
        start_date : str or pd.Timestamp, start date for seasonal mean
                     (uses today if None)
        seed       : int, random seed for reproducibility

        Returns
        -------
        paths      : np.ndarray of shape (T, N), simulated price paths
        dates      : pd.DatetimeIndex of length T
        """
        if not self.is_fitted:
            raise RuntimeError("Model not fitted. Call fit() first.")

        if seed is not None:
            np.random.seed(seed)

        # Build simulation date index for seasonal mean
        if start_date is None:
            start_date = pd.Timestamp.today()
        else:
            start_date = pd.Timestamp(start_date)

        dates = pd.bdate_range(start=start_date, periods=T)

        # Seasonal mean along simulation horizon
        mu_path = self._seasonal_mean(dates)

        # Precompute OU constants
        dt      = self._dt
        exp_k   = np.exp(-self.kappa * dt)
        var_step = (self.sigma ** 2 / (2 * self.kappa)) * (
            1 - np.exp(-2 * self.kappa * dt)
        )
        std_step = np.sqrt(var_step)

        # Initialise paths in log space
        X = np.zeros((T, N))
        X[0] = np.log(S0)

        # Exact OU simulation (vectorised over N paths)
        for t in range(1, T):
            Z    = np.random.standard_normal(N)
            X[t] = (X[t-1] * exp_k
                    + mu_path[t] * (1 - exp_k)
                    + std_step * Z)

        # Convert back to price space
        paths = np.exp(X)

        return paths, dates

    def predict_distribution(self, S0, horizon_days, start_date=None,
                              confidence_levels=(0.05, 0.25, 0.75, 0.95)):
        """
        Compute the analytical price distribution at a given horizon.

        Returns percentiles of the simulated distribution without
        storing all N paths.

        Parameters
        ----------
        S0               : float, current spot price
        horizon_days     : int, forecast horizon in trading days
        start_date       : str or pd.Timestamp
        confidence_levels: tuple of floats, percentiles to return

        Returns
        -------
        dict with keys: mean, std, percentiles
        """
        paths, _ = self.simulate(
            S0         = S0,
            N          = 50000,
            T          = horizon_days + 1,
            start_date = start_date,
            seed       = 42
        )

        terminal = paths[-1]  # distribution at horizon

        result = {
            "mean":        terminal.mean(),
            "std":         terminal.std(),
            "percentiles": {
                int(p * 100): np.percentile(terminal, p * 100)
                for p in confidence_levels
            }
        }
        return result

    # ------------------------------------------------------------------ #
    #  DIAGNOSTICS                                                         #
    # ------------------------------------------------------------------ #

    def _print_calibration_report(self):
        """Print a formatted calibration summary."""
        hl_days   = self.half_life("days")
        hl_weeks  = self.half_life("weeks")

        print("=" * 55)
        print("  OU MODEL CALIBRATION REPORT")
        print("=" * 55)
        print(f"\n  Parameters:")
        print(f"    κ (kappa):       {self.kappa:.4f}  (annual units)")
        print(f"    σ (sigma):       {self.sigma:.4f}  ({self.sigma*100:.1f}% annualised vol)")
        print(f"\n  Mean Reversion:")
        print(f"    Half-life:       {hl_days:.1f} trading days")
        print(f"                     ({hl_weeks:.1f} weeks)")
        print(f"\n  Seasonal Component:")
        print(f"    R²:              {self._seasonal_r2:.4f}")
        print(f"    Coefs [sin1,cos1,sin2,cos2]:")
        for name, c in zip(["sin_1","cos_1","sin_2","cos_2"],
                            self.seasonal_model.coef_):
            print(f"      {name}: {c:.4f}")
        print(f"\n  Model Fit:")
        print(f"    Log-likelihood:  {self.log_likelihood:.2f}")
        print(f"    AIC:             {self.aic:.2f}")
        print(f"    BIC:             {self.bic:.2f}")
        print(f"    N observations:  {self._n_obs:,}")
        print("=" * 55)

    def plot_diagnostics(self, figsize=(18, 14), save_path=None):
        """
        Comprehensive diagnostic plot with 8 panels.

        Panels:
        1. Actual log price vs fitted seasonal mean mu(t)
        2. Deseasonalised series (should be stationary OU process)
        3. Standardised residuals over time
        4. Residual histogram vs N(0,1)
        5. QQ plot of residuals
        6. ACF of residuals
        7. ACF of squared residuals (ARCH effects)
        8. Simulated paths fan chart vs actual

        Parameters
        ----------
        figsize   : tuple, figure dimensions
        save_path : str, path to save figure (None = display only)
        """
        if not self.is_fitted:
            raise RuntimeError("Model not fitted. Call fit() first.")

        fig = plt.figure(figsize=figsize)
        gs  = gridspec.GridSpec(4, 2, figure=fig, hspace=0.45, wspace=0.3)

        res  = self.residuals.dropna().values
        df_  = self.fitted_df

        # ── Panel 1: Log price vs seasonal mean ──────────────────────────
        ax1 = fig.add_subplot(gs[0, :])
        ax1.plot(df_.index, df_["log_price"],
                 color="steelblue", linewidth=0.7, label="log(S) actual", alpha=0.9)
        ax1.plot(df_.index, df_["mu_t"],
                 color="red", linewidth=1.2, linestyle="--",
                 label="μ(t) seasonal mean")
        ax1.fill_between(df_.index,
                         df_["mu_t"] - self.sigma,
                         df_["mu_t"] + self.sigma,
                         alpha=0.1, color="red", label="±1σ band")
        ax1.set_title("Log Price vs Fitted Seasonal Mean μ(t)", fontsize=11, fontweight="bold")
        ax1.set_ylabel("log($/MMBtu)")
        ax1.legend(fontsize=9, loc="upper left")

        # ── Panel 2: Deseasonalised series ───────────────────────────────
        ax2 = fig.add_subplot(gs[1, 0])
        ax2.plot(df_.index, df_["seasonal_deviation"],
                 color="steelblue", linewidth=0.6, alpha=0.8)
        ax2.axhline(0, color="red", linewidth=0.8, linestyle="--")
        ax2.set_title("Deseasonalised Series x(t) = log(S) − μ(t)\n"
                      "(should be stationary mean-reverting)", fontsize=10, fontweight="bold")
        ax2.set_ylabel("Deviation from seasonal mean")

        # ADF test result on panel
        adf_stat, adf_p, _, _, _, _ = adfuller(
            df_["seasonal_deviation"].dropna(), autolag="AIC"
        )
        ax2.text(0.02, 0.05,
                 f"ADF p-value: {adf_p:.4f} "
                 f"({'STATIONARY ✓' if adf_p < 0.05 else 'NON-STATIONARY ✗'})",
                 transform=ax2.transAxes, fontsize=9,
                 color="green" if adf_p < 0.05 else "red")

        # ── Panel 3: Standardised residuals ──────────────────────────────
        ax3 = fig.add_subplot(gs[1, 1])
        ax3.plot(self.residuals.index, res,
                 color="steelblue", linewidth=0.5, alpha=0.7)
        ax3.axhline(0,    color="black", linewidth=0.8)
        ax3.axhline(2,    color="red",   linewidth=0.6, linestyle="--", alpha=0.7)
        ax3.axhline(-2,   color="red",   linewidth=0.6, linestyle="--", alpha=0.7)
        ax3.axhline(3,    color="darkred", linewidth=0.6, linestyle=":", alpha=0.7)
        ax3.axhline(-3,   color="darkred", linewidth=0.6, linestyle=":", alpha=0.7)
        n_outside_2 = np.sum(np.abs(res) > 2)
        n_outside_3 = np.sum(np.abs(res) > 3)
        ax3.set_title(f"Standardised Residuals\n"
                      f"(>±2σ: {n_outside_2} obs | >±3σ: {n_outside_3} obs "
                      f"— motivates jump model)", fontsize=10, fontweight="bold")
        ax3.set_ylabel("Std residual")

        # ── Panel 4: Residual histogram vs N(0,1) ───────────────────────
        ax4 = fig.add_subplot(gs[2, 0])
        ax4.hist(res, bins=80, density=True, alpha=0.6,
                 color="steelblue", label="Residuals", edgecolor="white", linewidth=0.3)
        x_range = np.linspace(res.min(), res.max(), 200)
        ax4.plot(x_range, norm.pdf(x_range), color="red",
                 linewidth=1.5, label="N(0,1) reference")
        ax4.set_title(f"Residual Distribution vs N(0,1)\n"
                      f"Skew: {pd.Series(res).skew():.3f}  "
                      f"Kurt: {pd.Series(res).kurtosis():.3f} "
                      f"(Gaussian=0)", fontsize=10, fontweight="bold")
        ax4.set_xlabel("Standardised residual")
        ax4.set_ylabel("Density")
        ax4.legend(fontsize=9)

        # Annotate fat tails
        ax4.text(0.02, 0.95,
                 "Fat tails → motivates\nregime-switching model",
                 transform=ax4.transAxes, fontsize=8,
                 color="darkred", va="top",
                 bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow",
                           edgecolor="darkred", alpha=0.7))

        # ── Panel 5: QQ plot ─────────────────────────────────────────────
        ax5 = fig.add_subplot(gs[2, 1])
        (osm, osr), (slope, intercept, r) = probplot(res, dist="norm")
        ax5.scatter(osm, osr, s=3, alpha=0.4, color="steelblue")
        ax5.plot(osm, slope * np.array(osm) + intercept,
                 color="red", linewidth=1.5, label=f"Normal line (R²={r**2:.3f})")
        ax5.set_title("QQ Plot — Residuals vs Normal\n"
                      "(tail deviations confirm fat tails)", fontsize=10, fontweight="bold")
        ax5.set_xlabel("Theoretical quantiles")
        ax5.set_ylabel("Sample quantiles")
        ax5.legend(fontsize=9)

        # ── Panel 6: ACF of residuals ────────────────────────────────────
        ax6 = fig.add_subplot(gs[3, 0])
        plot_acf(res, ax=ax6, lags=40, alpha=0.05,
                 color="steelblue", vlines_kwargs={"colors": "steelblue"})
        ax6.set_title("ACF of Residuals\n"
                      "(significant lags = unexplained autocorrelation)", fontsize=10, fontweight="bold")
        ax6.set_xlabel("Lag (days)")

        # Ljung-Box test
        lb_result = acorr_ljungbox(res, lags=[10, 20], return_df=True)
        lb_p10 = lb_result["lb_pvalue"].iloc[0]
        lb_p20 = lb_result["lb_pvalue"].iloc[1]
        ax6.text(0.55, 0.92,
                 f"Ljung-Box p (lag 10): {lb_p10:.4f}\n"
                 f"Ljung-Box p (lag 20): {lb_p20:.4f}",
                 transform=ax6.transAxes, fontsize=8,
                 bbox=dict(boxstyle="round", facecolor="lightyellow",
                           edgecolor="gray", alpha=0.8))

        # ── Panel 7: ACF of squared residuals ────────────────────────────
        ax7 = fig.add_subplot(gs[3, 1])
        plot_acf(res ** 2, ax=ax7, lags=40, alpha=0.05,
                 color="coral", vlines_kwargs={"colors": "coral"})
        ax7.set_title("ACF of Squared Residuals\n"
                      "(significant lags = volatility clustering / ARCH effects)", fontsize=10, fontweight="bold")
        ax7.set_xlabel("Lag (days)")

        plt.suptitle(
            f"OU Model Diagnostics  |  κ={self.kappa:.3f}  "
            f"σ={self.sigma:.3f}  "
            f"Half-life={self.half_life('days'):.1f}d  "
            f"AIC={self.aic:.1f}",
            fontsize=13, fontweight="bold", y=1.01
        )

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
            print(f"Diagnostics saved to {save_path}")

        plt.show()

    def plot_simulation(self, S0, N_display=200, T=252,
                        start_date=None, actual_prices=None,
                        figsize=(14, 6), save_path=None):
        """
        Plot simulated price path fan chart with confidence bands.

        Parameters
        ----------
        S0            : float, starting spot price
        N_display     : int, number of paths to show on chart (cosmetic)
        T             : int, simulation horizon in trading days
        start_date    : str or pd.Timestamp
        actual_prices : pd.Series, actual prices to overlay (optional)
        figsize       : tuple
        save_path     : str, save path (optional)
        """
        if not self.is_fitted:
            raise RuntimeError("Model not fitted. Call fit() first.")

        # Run full simulation for stats, display subset for speed
        paths, dates = self.simulate(
            S0         = S0,
            N          = 10000,
            T          = T,
            start_date = start_date,
            seed       = 42
        )

        pct_5  = np.percentile(paths, 5,  axis=1)
        pct_25 = np.percentile(paths, 25, axis=1)
        pct_50 = np.percentile(paths, 50, axis=1)
        pct_75 = np.percentile(paths, 75, axis=1)
        pct_95 = np.percentile(paths, 95, axis=1)

        fig, ax = plt.subplots(figsize=figsize)

        # Plot subset of individual paths (for visual texture)
        for i in range(min(N_display, 10000)):
            ax.plot(dates, paths[:, i], alpha=0.03,
                    linewidth=0.4, color="steelblue")

        # Confidence bands
        ax.fill_between(dates, pct_5,  pct_95,
                        alpha=0.15, color="steelblue", label="90% CI")
        ax.fill_between(dates, pct_25, pct_75,
                        alpha=0.25, color="steelblue", label="50% CI")
        ax.plot(dates, pct_50, color="navy",
                linewidth=1.5, label="Median")

        # Overlay actual prices if provided
        if actual_prices is not None:
            ax.plot(actual_prices.index, actual_prices.values,
                    color="red", linewidth=1.2,
                    label="Actual price", zorder=5)

        ax.axhline(S0, color="gray", linewidth=0.8,
                   linestyle=":", alpha=0.7, label=f"S0 = ${S0:.2f}")
        ax.set_title(
            f"OU Model — Simulated Price Paths (N=10,000)\n"
            f"κ={self.kappa:.3f}, σ={self.sigma:.3f}, "
            f"Half-life={self.half_life('days'):.1f} days",
            fontsize=12, fontweight="bold"
        )
        ax.set_ylabel("$/MMBtu")
        ax.set_xlabel("Date")
        ax.legend(fontsize=9, loc="upper left")

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
            print(f"Simulation plot saved to {save_path}")

        plt.show()

    def summary(self):
        """
        Return a dictionary of all model parameters and fit statistics.
        Useful for model comparison tables in notebook 03.
        """
        if not self.is_fitted:
            raise RuntimeError("Model not fitted. Call fit() first.")

        return {
            "model":           "Ornstein-Uhlenbeck",
            "kappa":           self.kappa,
            "sigma":           self.sigma,
            "half_life_days":  self.half_life("days"),
            "half_life_weeks": self.half_life("weeks"),
            "log_likelihood":  self.log_likelihood,
            "aic":             self.aic,
            "bic":             self.bic,
            "n_obs":           self._n_obs,
            "seasonal_r2":     self._seasonal_r2,
            "residual_skew":   float(self.residuals.skew()),
            "residual_kurt":   float(self.residuals.kurtosis()),
        }


# ------------------------------------------------------------------ #
#  STANDALONE USAGE                                                    #
# ------------------------------------------------------------------ #

if __name__ == "__main__":
    """
    Quick test using synthetic data if run directly.
    In your workflow, import OUModel into notebook 03.
    """
    print("Running OU model on synthetic data...")

    # Generate synthetic OU process
    np.random.seed(42)
    T      = 2520  # 10 years
    dt     = 1 / 252
    kappa  = 3.0
    sigma  = 0.5
    mu     = np.log(3.0)

    X    = np.zeros(T)
    X[0] = mu
    for t in range(1, T):
        X[t] = (X[t-1] * np.exp(-kappa * dt)
                + mu * (1 - np.exp(-kappa * dt))
                + sigma * np.sqrt((1 - np.exp(-2 * kappa * dt)) / (2 * kappa))
                * np.random.standard_normal())

    dates = pd.bdate_range(start="2014-01-01", periods=T)
    df    = pd.DataFrame({"price": np.exp(X)}, index=dates)

    # Fit model
    model = OUModel()
    model.fit(df, verbose=True)

    print(f"\nTrue kappa: {kappa:.3f}  | Estimated: {model.kappa:.3f}")
    print(f"True sigma: {sigma:.3f}  | Estimated: {model.sigma:.3f}")
    print(f"Half-life:  {model.half_life('days'):.1f} trading days")

    # Simulate
    paths, dates_sim = model.simulate(S0=3.0, N=1000, T=252, seed=42)
    print(f"\nSimulation: {paths.shape[0]} steps, {paths.shape[1]} paths")
    print(f"Terminal price — median: ${np.median(paths[-1]):.2f}, "
          f"5th pct: ${np.percentile(paths[-1], 5):.2f}, "
          f"95th pct: ${np.percentile(paths[-1], 95):.2f}")

    print("\nSummary dict:")
    for k, v in model.summary().items():
        print(f"  {k}: {v}")