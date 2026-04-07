"""
model_comparison.py
===================
Formal model comparison framework for the three natural gas
stochastic price models:

    Model 1 — Ornstein-Uhlenbeck (seasonal mean reversion)
    Model 2 — Schwartz Two-Factor (curve dynamics)
    Model 3 — Regime-Switching Jump Diffusion (spikes + regimes)

Metrics computed:
    - Log-likelihood (in-sample fit quality)
    - AIC / BIC (penalised likelihood — balances fit vs complexity)
    - Tail coverage (out-of-sample: what fraction of actual prices
      fall within model's simulated confidence interval)
    - Kolmogorov-Smirnov test (simulated vs empirical return distribution)
    - Tail ratio (CVaR_99 / VaR_99 — fat tail indicator)
    - Regime alignment (for Model 3: do spike regimes align with
      known historical stress events?)

Usage:
    # From notebook 03_model_calibration.ipynb
    import sys
    sys.path.append("..")
    from models.model_comparison import ModelComparison

    mc = ModelComparison(ou_model, two_factor_model, regime_model)
    mc.run(df, S0=3.0)

    # Or run standalone from terminal
    python models/model_comparison.py
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
from scipy.stats import ks_2samp, norm, kurtosis, skew
from scipy.special import ndtri
import warnings
import os
import sys

warnings.filterwarnings("ignore")

# Add parent directory so imports work when run standalone
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.ou_model import OUModel
from models.two_factor import TwoFactorModel
from models.regime_switching import RegimeSwitchingModel


# ------------------------------------------------------------------ #
#  CONSTANTS                                                           #
# ------------------------------------------------------------------ #

MODEL_COLORS = {
    "OU":        "steelblue",
    "Two-Factor":"seagreen",
    "Regime":    "firebrick",
}

MODEL_LABELS = {
    "OU":        "Model 1 — OU",
    "Two-Factor":"Model 2 — Two-Factor",
    "Regime":    "Model 3 — Regime",
}

# Known gas market stress events for regime alignment check
STRESS_EVENTS = {
    "Winter Storm Uri":      ("2021-02-08", "2021-02-19"),
    "COVID demand collapse": ("2020-03-01", "2020-05-31"),
    "2022 LNG export spike": ("2022-06-01", "2022-09-30"),
    "2019 storage deficit":  ("2019-01-01", "2019-03-31"),
    "2014 polar vortex":     ("2014-01-01", "2014-02-28"),
}


# ------------------------------------------------------------------ #
#  MODEL COMPARISON CLASS                                              #
# ------------------------------------------------------------------ #

class ModelComparison:
    """
    Formal comparison framework for the three gas price models.

    Runs a structured evaluation across five dimensions:
    1. In-sample fit      (LL, AIC, BIC)
    2. Return distribution(KS test, moment matching)
    3. Tail risk          (VaR/CVaR at multiple confidence levels)
    4. Predictive coverage(out-of-sample backtesting)
    5. Regime alignment   (Model 3 only)

    Attributes
    ----------
    models    : dict {name: fitted model object}
    results   : dict, computed metrics after run()
    paths     : dict {name: np.ndarray (T, N)} simulated paths
    summary_df: pd.DataFrame, formatted comparison table
    """

    def __init__(self, ou_model=None, two_factor_model=None,
                 regime_model=None):
        self.models = {}
        if ou_model         is not None:
            self.models["OU"]         = ou_model
        if two_factor_model is not None:
            self.models["Two-Factor"] = two_factor_model
        if regime_model     is not None:
            self.models["Regime"]     = regime_model

        self.results    = {}
        self.paths      = {}
        self.summary_df = None
        self._df        = None
        self._S0        = None
        self._T         = None

    # ------------------------------------------------------------------ #
    #  PRIVATE: METRIC COMPUTATIONS                                        #
    # ------------------------------------------------------------------ #

    def _compute_var_cvar(self, terminal_pnl, confidence_levels):
        """
        Compute VaR and CVaR at multiple confidence levels.

        VaR(α) = loss not exceeded with probability α
        CVaR(α) = expected loss given loss exceeds VaR(α)

        Parameters
        ----------
        terminal_pnl     : np.ndarray, P&L at simulation horizon
        confidence_levels: list of float (e.g. [0.90, 0.95, 0.99])

        Returns
        -------
        dict with VaR_{pct} and CVaR_{pct} for each level
        """
        metrics = {}
        for alpha in confidence_levels:
            pct        = int(alpha * 100)
            var_thresh = np.percentile(terminal_pnl, (1 - alpha) * 100)
            var        = -var_thresh

            tail_losses = terminal_pnl[terminal_pnl <= var_thresh]
            cvar        = -tail_losses.mean() if len(tail_losses) > 0 else var

            metrics[f"VaR_{pct}"]  = var
            metrics[f"CVaR_{pct}"] = cvar

        return metrics

    def _compute_tail_coverage(self, paths, actual_prices,
                               confidence=0.90):
        """
        Out-of-sample tail coverage test.

        For each date in the actual price series, check whether the
        actual price falls within the model's simulated confidence
        interval on that day.

        Coverage = fraction of days where actual is inside [lower, upper].
        A well-calibrated model at 90% CI should have ~90% coverage.
        Under-coverage = model underestimates volatility (dangerous).
        Over-coverage  = model is too conservative (costly but safe).

        Parameters
        ----------
        paths         : np.ndarray (T, N)
        actual_prices : pd.Series of actual prices
        confidence    : float, e.g. 0.90 for 90% CI

        Returns
        -------
        coverage      : float, empirical coverage fraction
        coverage_by_month: pd.Series, monthly rolling coverage
        """
        alpha  = (1 - confidence) / 2
        T      = min(paths.shape[0], len(actual_prices))

        lower  = np.percentile(paths[:T], alpha * 100, axis=1)
        upper  = np.percentile(paths[:T], (1 - alpha) * 100, axis=1)
        actual = actual_prices.values[:T]

        inside         = (actual >= lower) & (actual <= upper)
        coverage       = inside.mean()

        return float(coverage), inside

    def _compute_return_distribution_metrics(self, paths, actual_returns):
        """
        Compare simulated return distribution to empirical returns.

        Metrics:
        - KS statistic: distance between empirical CDFs
          (smaller = better match)
        - Moment matching: mean, std, skew, kurtosis comparison
        - Tail ratio: CVaR_99 / VaR_99 (fat tail indicator)
          For Gaussian: ~1.15. For gas: expect 1.5-3.0.
          Model 3 should be highest.

        Parameters
        ----------
        paths          : np.ndarray (T, N)
        actual_returns : np.ndarray of actual log returns

        Returns
        -------
        dict of distribution metrics
        """
        # Simulated daily returns from paths
        # Use log returns from consecutive path steps
        sim_returns = np.log(
            paths[1:] / paths[:-1]
        ).flatten()

        # Remove extreme outliers for KS test stability
        sim_returns = sim_returns[
            np.isfinite(sim_returns) &
            (np.abs(sim_returns) < 2.0)
        ]
        act_returns = actual_returns[
            np.isfinite(actual_returns) &
            (np.abs(actual_returns) < 2.0)
        ]

        # KS test
        ks_stat, ks_p = ks_2samp(
            np.random.choice(sim_returns, size=min(5000, len(sim_returns)),
                             replace=False),
            np.random.choice(act_returns, size=min(5000, len(act_returns)),
                             replace=False)
        )

        # Moment comparison
        metrics = {
            "ks_statistic":  ks_stat,
            "ks_pvalue":     ks_p,
            "sim_mean":      sim_returns.mean() * 252,
            "sim_std":       sim_returns.std()  * np.sqrt(252),
            "sim_skew":      float(skew(sim_returns)),
            "sim_kurtosis":  float(kurtosis(sim_returns)),
            "act_mean":      act_returns.mean() * 252,
            "act_std":       act_returns.std()  * np.sqrt(252),
            "act_skew":      float(skew(act_returns)),
            "act_kurtosis":  float(kurtosis(act_returns)),
        }

        # Tail ratio from terminal P&L
        terminal_pnl = paths[-1] - self._S0
        var_99       = -np.percentile(terminal_pnl, 1)
        tail_losses  = terminal_pnl[terminal_pnl <= -var_99]
        cvar_99      = -tail_losses.mean() if len(tail_losses) > 0 else var_99
        metrics["tail_ratio"] = cvar_99 / var_99 if var_99 > 0 else np.nan

        return metrics

    def _check_regime_alignment(self, regime_model):
        """
        Check whether Model 3 spike regime aligns with known
        historical stress events.

        For each known event, compute the fraction of days classified
        as Stress or Spike regime. Good alignment = model correctly
        identifies historical stress periods without being told about them.

        Parameters
        ----------
        regime_model : fitted RegimeSwitchingModel

        Returns
        -------
        alignment_df : pd.DataFrame with event alignment scores
        """
        if not hasattr(regime_model, "regimes") or regime_model.regimes is None:
            return pd.DataFrame()

        regimes = regime_model.regimes
        rows    = []

        for event_name, (start, end) in STRESS_EVENTS.items():
            try:
                start_ts = pd.Timestamp(start)
                end_ts   = pd.Timestamp(end)

                # Clip to available data range
                start_ts = max(start_ts, regimes.index[0])
                end_ts   = min(end_ts,   regimes.index[-1])

                if start_ts >= end_ts:
                    continue

                event_regimes = regimes.loc[start_ts:end_ts]
                n_days        = len(event_regimes)
                n_stress      = (event_regimes >= 1).sum()
                n_spike       = (event_regimes == 2).sum()
                pct_stress    = n_stress / n_days * 100
                pct_spike     = n_spike  / n_days * 100

                rows.append({
                    "Event":        event_name,
                    "Period":       f"{start} to {end}",
                    "N days":       n_days,
                    "% Stress+Spike": round(pct_stress, 1),
                    "% Pure Spike": round(pct_spike, 1),
                    "Alignment":    "GOOD" if pct_stress > 50 else "WEAK",
                })

            except Exception:
                continue

        return pd.DataFrame(rows)

    # ------------------------------------------------------------------ #
    #  PUBLIC: RUN                                                         #
    # ------------------------------------------------------------------ #

    def run(self, df, S0=None, T=252, N=10000,
            train_end="2020-12-31", seed=42,
            verbose=True):
        """
        Run the full model comparison pipeline.

        Steps:
        1. Split data into train and test sets
        2. Fit all models on train set (or use pre-fitted models)
        3. Simulate N paths of length T from each model
        4. Compute all comparison metrics
        5. Build summary table
        6. Generate all comparison plots

        Parameters
        ----------
        df        : pd.DataFrame, full analytical dataset
        S0        : float, starting price (uses last price if None)
        T         : int, simulation horizon in trading days
        N         : int, simulation paths
        train_end : str, train/test split date
                    Test set starts day after train_end.
                    Winter Storm Uri (Feb 2021) is in test set.
        seed      : int, random seed
        verbose   : bool, print progress

        Returns
        -------
        summary_df : pd.DataFrame, formatted comparison table
        """
        self._df   = df
        self._T    = T
        self._S0   = S0 if S0 is not None else float(df["price"].iloc[-1])

        np.random.seed(seed)

        if verbose:
            print("=" * 62)
            print("  MODEL COMPARISON — NATURAL GAS PRICE MODELS")
            print("=" * 62)
            print(f"\n  S0 = ${self._S0:.2f}/MMBtu")
            print(f"  Simulation: N={N:,} paths, T={T} days")
            print(f"  Train/test split: {train_end}")

        # ── Train/test split ──────────────────────────────────────────────
        train_df = df[df.index <= train_end].copy()
        test_df  = df[df.index >  train_end].copy()

        if verbose:
            print(f"  Train: {len(train_df):,} obs "
                  f"({train_df.index[0].date()} — {train_df.index[-1].date()})")
            print(f"  Test:  {len(test_df):,} obs "
                  f"({test_df.index[0].date()} — {test_df.index[-1].date()})")

        actual_test_prices  = test_df["price"]
        actual_test_returns = test_df["log_return"].dropna().values

        # ── Fit models if not already fitted ─────────────────────────────
        if verbose:
            print("\n  Fitting models on training data...")

        if "OU" in self.models:
            if not self.models["OU"].is_fitted:
                if verbose:
                    print("  Fitting OU model...")
                self.models["OU"].fit(train_df, verbose=False)
            else:
                if verbose:
                    print("  OU model already fitted — using existing.")

        if "Two-Factor" in self.models:
            if not self.models["Two-Factor"].is_fitted:
                if verbose:
                    print("  Fitting Two-Factor model...")
                self.models["Two-Factor"].fit(train_df, verbose=False)
            else:
                if verbose:
                    print("  Two-Factor model already fitted — using existing.")

        if "Regime" in self.models:
            if not self.models["Regime"].is_fitted:
                if verbose:
                    print("  Fitting Regime model...")
                self.models["Regime"].fit(train_df, verbose=False)
            else:
                if verbose:
                    print("  Regime model already fitted — using existing.")

        # ── Simulate paths ────────────────────────────────────────────────
        if verbose:
            print("\n  Simulating paths...")

        for name, model in self.models.items():
            if verbose:
                print(f"    {name}...")
            try:
                if name == "Two-Factor":
                    paths, _ = model.simulate(
                        S0=self._S0, N=N, T=T, seed=seed
                    )
                else:
                    paths, _ = model.simulate(
                        S0=self._S0, N=N, T=T, seed=seed
                    )
                self.paths[name] = paths
            except Exception as e:
                print(f"    Warning: simulation failed for {name}: {e}")
                continue

        # ── Compute metrics ───────────────────────────────────────────────
        if verbose:
            print("\n  Computing metrics...")

        confidence_levels = [0.90, 0.95, 0.99]

        for name, paths in self.paths.items():
            model  = self.models[name]
            s      = model.summary()

            terminal     = paths[-1]
            terminal_pnl = terminal - self._S0

            # VaR / CVaR
            var_cvar = self._compute_var_cvar(
                terminal_pnl, confidence_levels
            )

            # Tail coverage on test set
            cov_T    = min(T, len(actual_test_prices))
            coverage, inside = self._compute_tail_coverage(
                paths, actual_test_prices, confidence=0.90
            )

            # Return distribution metrics
            dist_metrics = self._compute_return_distribution_metrics(
                paths, actual_test_returns
            )

            self.results[name] = {
                # Information criteria
                "log_likelihood": s.get("log_likelihood", np.nan),
                "aic":            s.get("aic",            np.nan),
                "bic":            s.get("bic",            np.nan),
                "n_params":       self._get_n_params(name),

                # Tail risk
                **var_cvar,

                # Coverage
                "coverage_90ci":  coverage,
                "inside_mask":    inside,

                # Distribution metrics
                **dist_metrics,

                # Terminal distribution
                "terminal_median": np.median(terminal),
                "terminal_p5":     np.percentile(terminal, 5),
                "terminal_p95":    np.percentile(terminal, 95),
                "terminal_std":    terminal.std(),
            }

        # ── Regime alignment (Model 3 only) ───────────────────────────────
        if "Regime" in self.models:
            alignment = self._check_regime_alignment(
                self.models["Regime"]
            )
            self.results["Regime"]["regime_alignment"] = alignment

        # ── Build summary table ───────────────────────────────────────────
        self.summary_df = self._build_summary_table()

        if verbose:
            self._print_summary()

        return self.summary_df

    def _get_n_params(self, model_name):
        """Return number of free parameters per model."""
        return {
            "OU":         7,
            "Two-Factor": 6,
            "Regime":     21,
        }.get(model_name, np.nan)

    def _build_summary_table(self):
        """Build formatted comparison DataFrame."""
        rows = []
        for name, r in self.results.items():
            rows.append({
                "Model":              MODEL_LABELS.get(name, name),
                "N params":           r["n_params"],
                "Log-likelihood":     round(r["log_likelihood"], 1),
                "AIC":                round(r["aic"], 1),
                "BIC":                round(r["bic"], 1),
                "VaR 95%":            f"${r['VaR_95']:.3f}",
                "CVaR 95%":           f"${r['CVaR_95']:.3f}",
                "VaR 99%":            f"${r['VaR_99']:.3f}",
                "CVaR 99%":           f"${r['CVaR_99']:.3f}",
                "Tail ratio":         round(r["tail_ratio"], 3),
                "Coverage (90% CI)":  f"{r['coverage_90ci']*100:.1f}%",
                "KS statistic":       round(r["ks_statistic"], 4),
                "KS p-value":         round(r["ks_pvalue"], 4),
                "Sim skew":           round(r["sim_skew"], 3),
                "Sim kurtosis":       round(r["sim_kurtosis"], 3),
                "Terminal median":    f"${r['terminal_median']:.2f}",
                "Terminal 5th pct":   f"${r['terminal_p5']:.2f}",
                "Terminal 95th pct":  f"${r['terminal_p95']:.2f}",
            })

        df = pd.DataFrame(rows).set_index("Model")
        return df

    def _print_summary(self):
        """Print formatted comparison summary to console."""
        print("\n" + "=" * 75)
        print("  MODEL COMPARISON SUMMARY")
        print("=" * 75)

        # Section 1: Information criteria
        print("\n  1. INFORMATION CRITERIA (lower AIC/BIC = better fit per param)")
        print(f"  {'Model':<30} {'LL':>10} {'AIC':>10} "
              f"{'BIC':>10} {'N params':>10}")
        print("  " + "-" * 65)
        for name, r in self.results.items():
            lbl = MODEL_LABELS.get(name, name)
            print(f"  {lbl:<30} "
                  f"{r['log_likelihood']:>10.1f} "
                  f"{r['aic']:>10.1f} "
                  f"{r['bic']:>10.1f} "
                  f"{r['n_params']:>10}")

        # Section 2: Tail risk
        print("\n  2. TAIL RISK (per $/MMBtu from S0, 1-year horizon)")
        print(f"  {'Model':<30} {'VaR 90%':>9} {'VaR 95%':>9} "
              f"{'VaR 99%':>9} {'CVaR 95%':>10} {'CVaR 99%':>10} "
              f"{'Tail ratio':>12}")
        print("  " + "-" * 75)
        for name, r in self.results.items():
            lbl = MODEL_LABELS.get(name, name)
            print(f"  {lbl:<30} "
                  f"${r['VaR_90']:>7.3f} "
                  f"${r['VaR_95']:>7.3f} "
                  f"${r['VaR_99']:>7.3f} "
                  f" ${r['CVaR_95']:>7.3f} "
                  f" ${r['CVaR_99']:>7.3f} "
                  f"  {r['tail_ratio']:>10.3f}")

        # Section 3: Distribution metrics
        print("\n  3. RETURN DISTRIBUTION vs EMPIRICAL")
        print(f"  {'Model':<30} {'KS stat':>9} {'KS p':>8} "
              f"{'Sim skew':>10} {'Sim kurt':>10} "
              f"{'Act skew':>10} {'Act kurt':>10}")
        print("  " + "-" * 80)
        for name, r in self.results.items():
            lbl = MODEL_LABELS.get(name, name)
            print(f"  {lbl:<30} "
                  f"{r['ks_statistic']:>9.4f} "
                  f"{r['ks_pvalue']:>8.4f} "
                  f"{r['sim_skew']:>10.3f} "
                  f"{r['sim_kurtosis']:>10.3f} "
                  f"{r['act_skew']:>10.3f} "
                  f"{r['act_kurtosis']:>10.3f}")

        # Section 4: Coverage
        print("\n  4. OUT-OF-SAMPLE COVERAGE (90% CI — target = 90%)")
        print(f"  {'Model':<30} {'Coverage':>10} {'Assessment':>20}")
        print("  " + "-" * 65)
        for name, r in self.results.items():
            lbl  = MODEL_LABELS.get(name, name)
            cov  = r["coverage_90ci"] * 100
            diff = cov - 90.0
            if abs(diff) < 3:
                assess = "WELL CALIBRATED"
            elif diff < -3:
                assess = "UNDER-COVERS (risky)"
            else:
                assess = "OVER-COVERS (conservative)"
            print(f"  {lbl:<30} {cov:>9.1f}%  {assess:>20}")

        # Section 5: Regime alignment
        if ("Regime" in self.results and
                "regime_alignment" in self.results["Regime"] and
                len(self.results["Regime"]["regime_alignment"]) > 0):
            print("\n  5. REGIME ALIGNMENT — Known Stress Events")
            print("  " + "-" * 65)
            adf = self.results["Regime"]["regime_alignment"]
            print(adf.to_string(index=False))

        # Key findings
        print("\n" + "=" * 75)
        print("  KEY FINDINGS")
        print("=" * 75)
        self._print_key_findings()

    def _print_key_findings(self):
        """Print auto-generated key findings from comparison results."""
        r = self.results

        # Finding 1: Best AIC
        if r:
            aic_vals = {k: v["aic"] for k, v in r.items()
                        if not np.isnan(v.get("aic", np.nan))}
            if aic_vals:
                best_aic = min(aic_vals, key=aic_vals.get)
                worst_aic= max(aic_vals, key=aic_vals.get)
                print(f"\n  1. BEST FIT (AIC): {MODEL_LABELS.get(best_aic, best_aic)}")
                if len(aic_vals) > 1:
                    delta = aic_vals[worst_aic] - aic_vals[best_aic]
                    print(f"     ΔAIC vs worst: {delta:.1f} — "
                          f"{'strong evidence' if delta > 10 else 'moderate evidence'} "
                          f"for {best_aic}")

        # Finding 2: Tail risk gap
        if "OU" in r and "Regime" in r:
            cvar_ou  = r["OU"].get("CVaR_99", np.nan)
            cvar_rs  = r["Regime"].get("CVaR_99", np.nan)
            if not (np.isnan(cvar_ou) or np.isnan(cvar_rs)):
                gap = cvar_rs - cvar_ou
                pct = (gap / cvar_ou * 100) if cvar_ou > 0 else 0
                print(f"\n  2. TAIL RISK GAP (CVaR 99%):")
                print(f"     OU model:     ${cvar_ou:.3f}")
                print(f"     Regime model: ${cvar_rs:.3f}")
                print(f"     Gap:          +${gap:.3f} "
                      f"({pct:.0f}% larger)")
                print(f"     Interpretation: ignoring regime structure")
                print(f"     understates tail risk by ${gap:.3f}/MMBtu")

        # Finding 3: Coverage
        for name, rv in r.items():
            cov = rv.get("coverage_90ci", np.nan)
            if not np.isnan(cov):
                diff = cov * 100 - 90.0
                flag = ("" if abs(diff) < 3
                        else " ← UNDERCOVERAGE WARNING" if diff < 0
                        else " ← conservative")
                print(f"\n  3. {MODEL_LABELS.get(name,name):<30} "
                      f"coverage = {cov*100:.1f}%{flag}")

        # Finding 4: Fat tails
        print(f"\n  4. FAT TAIL EVIDENCE (kurtosis > 3 = fat tails):")
        for name, rv in r.items():
            kurt = rv.get("sim_kurtosis", np.nan)
            if not np.isnan(kurt):
                fat = "FAT TAILS ✓" if kurt > 3 else "near-Gaussian"
                print(f"     {MODEL_LABELS.get(name,name):<35} "
                      f"kurtosis = {kurt:.2f} ({fat})")

        print("\n" + "=" * 75)

    # ------------------------------------------------------------------ #
    #  PUBLIC: PLOTS                                                       #
    # ------------------------------------------------------------------ #

    def plot_all(self, actual_prices=None, figsize=(20, 24),
                 save_path=None):
        """
        Master comparison plot with 10 panels.

        Panels:
        1-3.  Price fan charts (one per model)
        4.    Return distribution overlay
        5.    QQ plots (simulated vs empirical)
        6.    VaR/CVaR comparison bar chart
        7.    Tail ratio comparison
        8.    Coverage by day (rolling)
        9.    AIC/BIC comparison
        10.   Regime alignment timeline (Model 3)

        Parameters
        ----------
        actual_prices : pd.Series (optional)
        figsize       : tuple
        save_path     : str or None
        """
        if not self.results:
            raise RuntimeError("No results. Call run() first.")

        fig = plt.figure(figsize=figsize)
        gs  = gridspec.GridSpec(
            5, 3, figure=fig, hspace=0.55, wspace=0.35
        )

        T      = self._T
        S0     = self._S0
        names  = list(self.paths.keys())

        # ── Row 1: Price fan charts ───────────────────────────────────────
        for col, name in enumerate(names[:3]):
            ax    = fig.add_subplot(gs[0, col])
            paths = self.paths[name]
            clr   = MODEL_COLORS.get(name, "gray")

            pct_5  = np.percentile(paths, 5,  axis=1)
            pct_25 = np.percentile(paths, 25, axis=1)
            pct_50 = np.percentile(paths, 50, axis=1)
            pct_75 = np.percentile(paths, 75, axis=1)
            pct_95 = np.percentile(paths, 95, axis=1)

            ax.fill_between(range(T), pct_5,  pct_95,
                            alpha=0.15, color=clr)
            ax.fill_between(range(T), pct_25, pct_75,
                            alpha=0.25, color=clr)
            ax.plot(range(T), pct_50, color=clr,
                    linewidth=1.8, label="Median")
            ax.axhline(S0, color="gray", linewidth=0.8,
                       linestyle=":", label=f"S0=${S0:.2f}")

            if actual_prices is not None:
                av = actual_prices.values[:T]
                ax.plot(range(len(av)), av,
                        color="black", linewidth=0.8,
                        alpha=0.7, label="Actual", zorder=5)

            ax.set_title(MODEL_LABELS.get(name, name),
                         fontsize=10, fontweight="bold")
            ax.set_ylabel("$/MMBtu")
            ax.set_xlabel("Trading days")
            ax.legend(fontsize=8, loc="upper left")

        # ── Row 2: Return distributions ───────────────────────────────────
        ax_ret = fig.add_subplot(gs[1, :2])

        if actual_prices is not None:
            act_ret = np.log(
                actual_prices.values[1:] / actual_prices.values[:-1]
            )
            act_ret = act_ret[np.isfinite(act_ret)]
            ax_ret.hist(act_ret, bins=100, density=True,
                        alpha=0.35, color="black",
                        label="Actual", edgecolor="white",
                        linewidth=0.2)

        x_range = np.linspace(-0.40, 0.40, 400)
        for name, paths in self.paths.items():
            sim_ret = np.log(paths[1:] / paths[:-1]).flatten()
            sim_ret = sim_ret[
                np.isfinite(sim_ret) & (np.abs(sim_ret) < 0.80)
            ]
            y, x  = np.histogram(sim_ret, bins=200, density=True)
            x_mid = (x[:-1] + x[1:]) / 2
            ax_ret.plot(x_mid, y,
                        color=MODEL_COLORS.get(name, "gray"),
                        linewidth=1.8, label=MODEL_LABELS.get(name, name),
                        alpha=0.85)

        ax_ret.set_title(
            "Return Distribution: Simulated vs Empirical\n"
            "(fat tails in actual → regime model should match best)",
            fontsize=10, fontweight="bold"
        )
        ax_ret.set_xlabel("Daily log return")
        ax_ret.set_ylabel("Density")
        ax_ret.set_xlim(-0.40, 0.40)
        ax_ret.legend(fontsize=9)

        # ── Row 2 right: QQ plot ──────────────────────────────────────────
        ax_qq = fig.add_subplot(gs[1, 2])

        if actual_prices is not None:
            act_ret_sorted = np.sort(act_ret)
            n_act          = len(act_ret_sorted)
            theoretical    = norm.ppf(
                np.linspace(1/(n_act+1), n_act/(n_act+1), n_act)
            )

            for name, paths in self.paths.items():
                sim_ret = np.log(paths[1:] / paths[:-1]).flatten()
                sim_ret = sim_ret[np.isfinite(sim_ret)]
                # Standardise
                sim_std = (sim_ret - sim_ret.mean()) / sim_ret.std()
                sim_sorted = np.sort(
                    np.random.choice(sim_std,
                                     size=min(n_act, len(sim_std)),
                                     replace=False)
                )
                ax_qq.plot(theoretical, sim_sorted,
                           color=MODEL_COLORS.get(name, "gray"),
                           linewidth=1, alpha=0.7,
                           label=MODEL_LABELS.get(name, name))

            # Actual overlay
            act_std    = (act_ret - act_ret.mean()) / act_ret.std()
            act_sorted = np.sort(act_std)
            ax_qq.scatter(theoretical, act_sorted,
                          s=1.5, color="black", alpha=0.3,
                          label="Actual", zorder=5)

        ax_qq.plot([-4, 4], [-4, 4], color="gray",
                   linewidth=1, linestyle="--", label="Normal line")
        ax_qq.set_xlim(-4, 4)
        ax_qq.set_ylim(-4, 4)
        ax_qq.set_title("QQ Plot — Models vs Empirical\n"
                        "(deviation from line = non-Gaussian tails)",
                        fontsize=10, fontweight="bold")
        ax_qq.set_xlabel("Theoretical quantile")
        ax_qq.set_ylabel("Sample quantile")
        ax_qq.legend(fontsize=8)

        # ── Row 3: VaR/CVaR bar chart ────────────────────────────────────
        ax_var = fig.add_subplot(gs[2, :2])

        conf_levels = [90, 95, 99]
        n_models    = len(self.results)
        x_base      = np.arange(len(conf_levels))
        width       = 0.8 / n_models
        offsets     = np.linspace(
            -(n_models-1)*width/2,
             (n_models-1)*width/2,
            n_models
        )

        for i, (name, r) in enumerate(self.results.items()):
            var_vals  = [r.get(f"VaR_{c}",  0) for c in conf_levels]
            cvar_vals = [r.get(f"CVaR_{c}", 0) for c in conf_levels]
            clr       = MODEL_COLORS.get(name, "gray")
            xpos      = x_base + offsets[i]

            ax_var.bar(xpos - width*0.22, var_vals,  width*0.44,
                       color=clr, alpha=0.5,
                       label=f"{MODEL_LABELS.get(name, name)} VaR")
            ax_var.bar(xpos + width*0.22, cvar_vals, width*0.44,
                       color=clr, alpha=0.9,
                       label=f"{MODEL_LABELS.get(name, name)} CVaR",
                       edgecolor="black", linewidth=0.4)

        ax_var.set_xticks(x_base)
        ax_var.set_xticklabels(
            [f"{c}% confidence" for c in conf_levels], fontsize=9
        )
        ax_var.set_title("VaR and CVaR by Confidence Level\n"
                         "(left bar = VaR, right bar = CVaR per level)",
                         fontsize=10, fontweight="bold")
        ax_var.set_ylabel("$/MMBtu loss from S0")
        ax_var.legend(fontsize=7, loc="upper left",
                      ncol=2, framealpha=0.7)

        # ── Row 3 right: Tail ratio ───────────────────────────────────────
        ax_tr = fig.add_subplot(gs[2, 2])

        tr_names = list(self.results.keys())
        tr_vals  = [self.results[n].get("tail_ratio", 0)
                    for n in tr_names]
        tr_clrs  = [MODEL_COLORS.get(n, "gray") for n in tr_names]
        tr_lbls  = [MODEL_LABELS.get(n, n).split("—")[1].strip()
                    for n in tr_names]

        bars = ax_tr.bar(tr_lbls, tr_vals, color=tr_clrs, alpha=0.7,
                          edgecolor="white")
        ax_tr.axhline(1.15, color="gray", linewidth=1,
                      linestyle="--",
                      label="Gaussian benchmark (1.15)")

        for bar, val in zip(bars, tr_vals):
            ax_tr.text(bar.get_x() + bar.get_width()/2,
                       bar.get_height() + 0.01,
                       f"{val:.3f}",
                       ha="center", va="bottom",
                       fontsize=10, fontweight="bold")

        ax_tr.set_title("Tail Ratio (CVaR₉₉ / VaR₉₉)\n"
                        "Gaussian = 1.15  |  Higher = fatter tail",
                        fontsize=10, fontweight="bold")
        ax_tr.set_ylabel("CVaR₉₉ / VaR₉₉")
        ax_tr.legend(fontsize=9)

        # ── Row 4: Rolling coverage ───────────────────────────────────────
        ax_cov = fig.add_subplot(gs[3, :2])

        for name, r in self.results.items():
            inside = r.get("inside_mask")
            if inside is not None and len(inside) > 30:
                inside_s = pd.Series(
                    inside.astype(float),
                    index=self._df.index[
                        self._df.index > "2020-12-31"
                    ][:len(inside)]
                )
                rolling_cov = inside_s.rolling(60).mean() * 100
                ax_cov.plot(
                    rolling_cov.index,
                    rolling_cov.values,
                    color=MODEL_COLORS.get(name, "gray"),
                    linewidth=1.5,
                    label=MODEL_LABELS.get(name, name)
                )

        ax_cov.axhline(90, color="black", linewidth=1,
                       linestyle="--", label="Target: 90%")
        ax_cov.axhline(80, color="red", linewidth=0.8,
                       linestyle=":", alpha=0.7,
                       label="Warning: 80%")
        ax_cov.set_title(
            "Rolling 60-day Coverage (90% CI)\n"
            "(how often actual price falls inside model's CI)",
            fontsize=10, fontweight="bold"
        )
        ax_cov.set_ylabel("Coverage (%)")
        ax_cov.set_ylim(0, 110)
        ax_cov.legend(fontsize=9)

        # ── Row 4 right: AIC/BIC ─────────────────────────────────────────
        ax_ic = fig.add_subplot(gs[3, 2])

        ic_names = list(self.results.keys())
        ic_lbls  = [MODEL_LABELS.get(n, n).split("—")[1].strip()
                    for n in ic_names]
        aic_vals = [self.results[n].get("aic", 0) for n in ic_names]
        bic_vals = [self.results[n].get("bic", 0) for n in ic_names]
        x_ic     = np.arange(len(ic_names))
        w_ic     = 0.35

        ax_ic.bar(x_ic - w_ic/2, aic_vals, w_ic,
                  color=[MODEL_COLORS.get(n, "gray") for n in ic_names],
                  alpha=0.6, label="AIC")
        ax_ic.bar(x_ic + w_ic/2, bic_vals, w_ic,
                  color=[MODEL_COLORS.get(n, "gray") for n in ic_names],
                  alpha=0.9, label="BIC",
                  edgecolor="black", linewidth=0.5)

        ax_ic.set_xticks(x_ic)
        ax_ic.set_xticklabels(ic_lbls, fontsize=9)
        ax_ic.set_title("AIC and BIC\n(lower = better fit per parameter)",
                        fontsize=10, fontweight="bold")
        ax_ic.set_ylabel("Information criterion")
        ax_ic.legend(fontsize=9)

        # ── Row 5: Regime timeline ────────────────────────────────────────
        ax_reg = fig.add_subplot(gs[4, :])

        if "Regime" in self.models and self.models["Regime"].is_fitted:
            rs      = self.models["Regime"]
            regimes = rs.regimes
            idx     = regimes.index

            regime_colors_local = {
                0: "steelblue",
                1: "orange",
                2: "firebrick"
            }
            regime_names_local = {
                0: "Calm", 1: "Stress", 2: "Spike"
            }

            # Price background
            if "price" in self._df.columns:
                px = self._df["price"].reindex(idx).ffill()
                ax_reg.plot(px.index, px.values,
                            color="black", linewidth=0.6,
                            alpha=0.8, zorder=3,
                            label="Henry Hub spot")

            # Regime shading
            for rl in range(3):
                mask   = (regimes.values == rl)
                in_reg = False
                start  = None
                for date, in_r in zip(idx, mask):
                    if in_r and not in_reg:
                        start  = date
                        in_reg = True
                    elif not in_r and in_reg:
                        ax_reg.axvspan(
                            start, date,
                            alpha=0.20,
                            color=regime_colors_local[rl]
                        )
                        in_reg = False
                if in_reg:
                    ax_reg.axvspan(
                        start, idx[-1],
                        alpha=0.20,
                        color=regime_colors_local[rl]
                    )

            # Stress event annotations
            for event, (ev_start, ev_end) in STRESS_EVENTS.items():
                try:
                    ev_ts = pd.Timestamp(ev_start)
                    if idx[0] <= ev_ts <= idx[-1]:
                        ax_reg.axvline(
                            ev_ts, color="darkred",
                            linewidth=1, linestyle="--", alpha=0.6
                        )
                        ax_reg.text(
                            ev_ts, ax_reg.get_ylim()[1] * 0.85,
                            event.replace(" ", "\n"),
                            fontsize=6.5, color="darkred",
                            rotation=90, va="top"
                        )
                except Exception:
                    pass

            # Legend
            patches = [
                mpatches.Patch(
                    color=regime_colors_local[r],
                    alpha=0.5,
                    label=f"{regime_names_local[r]} "
                          f"({rs.regime_params[r]['pct_time']:.0f}%)"
                )
                for r in range(3)
            ]
            ax_reg.legend(handles=patches, fontsize=9,
                          loc="upper left")
            ax_reg.set_title(
                "Model 3 — Regime Classification Timeline\n"
                "(shading = detected regime | "
                "dashed lines = known stress events)",
                fontsize=10, fontweight="bold"
            )
            ax_reg.set_ylabel("$/MMBtu")

        plt.suptitle(
            "Natural Gas Price Model Comparison\n"
            "OU  |  Two-Factor  |  Regime-Switching",
            fontsize=14, fontweight="bold", y=1.005
        )

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
            print(f"\nComparison plot saved to: {save_path}")

        plt.show()

    def save_summary(self, path):
        """Save summary table to CSV."""
        if self.summary_df is None:
            raise RuntimeError("No results. Call run() first.")
        self.summary_df.to_csv(path)
        print(f"Summary table saved to: {path}")


# ------------------------------------------------------------------ #
#  STANDALONE RUNNER                                                   #
# ------------------------------------------------------------------ #

if __name__ == "__main__":
    """
    Standalone execution — loads analytical dataset, fits all three
    models, runs full comparison, saves outputs.

    Run from project root:
        python models/model_comparison.py
    """

    PROCESSED_DIR = "data/processed"
    RAW_DIR       = "data/raw"

    print("Loading analytical dataset...")
    try:
        df = pd.read_parquet(
            os.path.join(PROCESSED_DIR, "analytical_dataset.parquet")
        )
        print(f"  Loaded: {df.shape[0]:,} obs, "
              f"{df.shape[1]} columns")
        print(f"  Date range: {df.index[0].date()} "
              f"to {df.index[-1].date()}")
    except FileNotFoundError:
        print("ERROR: analytical_dataset.parquet not found.")
        print("Run notebooks 01 and 02 first.")
        sys.exit(1)

    # Instantiate models
    ou = OUModel()
    tf = TwoFactorModel()
    rs = RegimeSwitchingModel(n_iter=500, random_state=42)

    # Build comparison framework
    mc = ModelComparison(
        ou_model         = ou,
        two_factor_model = tf,
        regime_model     = rs,
    )

    # Run full comparison
    S0  = float(df["price"].iloc[-1])
    summary = mc.run(
        df         = df,
        S0         = S0,
        T          = 252,
        N          = 10000,
        train_end  = "2020-12-31",
        seed       = 42,
        verbose    = True,
    )

    # Save outputs
    mc.save_summary(
        os.path.join(PROCESSED_DIR, "model_comparison_summary.csv")
    )

    mc.plot_all(
        actual_prices = df["price"].iloc[-504:],
        save_path     = os.path.join(RAW_DIR, "model_comparison.png")
    )

    # Save simulated paths for Phase 3
    print("\nSaving simulated paths for Phase 3 risk engine...")
    np.savez(
        os.path.join(PROCESSED_DIR, "simulated_paths.npz"),
        paths_ou      = mc.paths.get("OU",         np.array([])),
        paths_tf      = mc.paths.get("Two-Factor",  np.array([])),
        paths_rs      = mc.paths.get("Regime",      np.array([])),
        S0            = np.array([S0]),
    )

    print("\nPhase 2 complete.")
    print(f"Outputs saved to {PROCESSED_DIR}/ and {RAW_DIR}/")
    print("\nSummary table:")
    print(summary.T.to_string())