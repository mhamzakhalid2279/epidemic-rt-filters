"""
experiments.py -- every experiment and figure of the analysis.
Run:  python experiments.py          (about 3-5 minutes on a laptop)
Outputs: figures/*.png and results/*.csv
"""
from __future__ import annotations

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.dates import DateFormatter, MonthLocator

import rtfilters as rf

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "figures"); RES = os.path.join(HERE, "results")
os.makedirs(FIG, exist_ok=True); os.makedirs(RES, exist_ok=True)

# ---- fixed categorical palette (one colour per method, never re-assigned) ----
COL = {"Cori": "#257de0", "KF": "#f47230", "EKF": "#00b894",
       "UKF": "#f2a600", "PF-Gauss": "#ee7fac", "PF": "#6a4ce2"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight",
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False,
    "lines.linewidth": 1.6, "legend.frameon": False,
})

TRAIN_SEEDS = range(1000, 1010)      # used ONLY for tuning
TEST_SEEDS = range(0, 50)            # used ONLY for evaluation
Q_GRID = [0.01, 0.02, 0.035, 0.05, 0.08, 0.12]
TAU_GRID = [3, 5, 7, 10, 14]
K_ASSUMED = 15.0


def save(fig, name):
    fig.savefig(os.path.join(FIG, name)); plt.close(fig)


# ============================================================================
# E1. Hyper-parameter tuning on training simulations (Q-tuning study)
# ============================================================================
def tuning():
    rows = []
    sims = [rf.simulate(s) for s in TRAIN_SEEDS]
    for m in rf.METHODS:
        grid = TAU_GRID if m == "Cori" else Q_GRID
        for v in grid:
            for s, d in zip(TRAIN_SEEDS, sims):
                kw = dict(tau=v) if m == "Cori" else dict(q_r=v)
                if m.startswith("PF"):
                    kw["n"] = 1500
                r = rf.run_method(m, d["y"], k_obs=K_ASSUMED, seed=s, **kw)
                mt = rf.metrics(r, d["R"])
                rows.append(dict(method=m, param=v, seed=s, **mt))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RES, "tuning_raw.csv"), index=False)
    summ = df.groupby(["method", "param"])[["RMSE", "Coverage", "NEES"]].mean().reset_index()
    best = summ.loc[summ.groupby("method")["RMSE"].idxmin()].set_index("method")
    best.to_csv(os.path.join(RES, "tuning_best.csv"))
    fig_tuning(summ)
    return best


# ============================================================================
# E2. Monte-Carlo evaluation on the baseline scenario
# ============================================================================
def fig_tuning(summ):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
    for m in rf.METHODS[1:]:
        s = summ[summ.method == m]
        axes[0].plot(s.param, s.RMSE, "-o", ms=4, color=COL[m], label=m)
        axes[1].plot(s.param, s.Coverage, "-o", ms=4, color=COL[m], label=m)
    axes[0].set(xscale="log", xlabel=r"process noise $q_r$ (sd of daily change in log $R_t$)",
                ylabel="RMSE of $R_t$", title="(a) Accuracy vs. process noise")
    axes[1].axhline(0.95, color=INK2, ls="--", lw=1)
    axes[1].text(0.06, 0.88, "nominal 95%", color=INK2, fontsize=8)
    axes[1].set(xscale="log", xlabel=r"process noise $q_r$", ylabel="95% interval coverage",
                title="(b) Calibration vs. process noise")
    axes[0].legend(ncol=2, fontsize=8)
    save(fig, "fig03_tuning.png")


def params_for(best, m):
    p = best.loc[m, "param"]
    return dict(tau=int(p)) if m == "Cori" else dict(q_r=float(p))


def monte_carlo(best, scenario_kw=None, filter_kw=None, seeds=TEST_SEEDS, tag="baseline",
                k_assumed=K_ASSUMED, methods=None):
    scenario_kw = scenario_kw or {}; filter_kw = filter_kw or {}
    rows = []
    for s in seeds:
        d = rf.simulate(s, **scenario_kw)
        for m in (methods or rf.METHODS):
            pm = params_for(best, m if m in best.index else "PF")
            r = rf.run_method(m, d["y"], k_obs=k_assumed, seed=s, **pm, **filter_kw)
            rows.append(dict(scenario=tag, method=m, seed=s, **rf.metrics(r, d["R"])))
    return pd.DataFrame(rows)


def fig_example(best, seed=3):
    d = rf.simulate(seed)
    t = np.arange(len(d["R"]))
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(9, 5), sharex=True,
                                  gridspec_kw=dict(height_ratios=[1, 1], hspace=0.3))
    ax.bar(t, d["y"], color="#9dc8f7", width=1.0)
    ax.set(ylabel="daily reported cases", title="(a) One simulated epidemic: reported cases (log scale)")
    ax.set_yscale("log")
    ax2.plot(t, d["R"], color=INK, lw=2)
    ax2.axhline(1, color=INK2, ls=":", lw=1)
    for x, lab in [(35, "lockdown"), (80, "easing"), (170, "new variant")]:
        for a in (ax, ax2):
            a.axvline(x, color=INK2, lw=0.8, ls="--")
        ax2.text(x + 2, 2.05, lab, fontsize=8, color=INK2)
    ax2.set(xlabel="day", ylabel="true $R_t$", ylim=(0.5, 2.2),
            title="(b) Ground-truth reproduction number (scenario design)")
    save(fig, "fig01_scenario.png")

    fig, axes = plt.subplots(3, 2, figsize=(9.5, 7.2), sharex=True, sharey=True)
    for ax, m in zip(axes.ravel(), rf.METHODS):
        r = rf.run_method(m, d["y"], k_obs=K_ASSUMED, seed=seed, **params_for(best, m))
        mt = rf.metrics(r, d["R"])
        ax.fill_between(t, r["R_lo"], r["R_hi"], color=COL[m], alpha=0.25, lw=0)
        ax.plot(t, r["R_mean"], color=COL[m], lw=1.6)
        ax.plot(t, d["R"], color=INK, lw=1.2, ls="--")
        ax.axhline(1, color=INK2, ls=":", lw=0.8)
        ax.set_title(f"{m}   RMSE {mt['RMSE']:.3f} · coverage {mt['Coverage']:.0%}")
        ax.set_ylim(0, 3.2)
    axes[0, 0].plot([], [], color=INK, ls="--", label="true $R_t$"); axes[0, 0].legend(loc="upper right", fontsize=8)
    for a in axes[:, 0]: a.set_ylabel("$R_t$")
    for a in axes[-1]: a.set_xlabel("day")
    fig.suptitle("Posterior mean and 95% interval of $R_t$ for each method (same simulated epidemic)", y=1.0)
    fig.tight_layout()
    save(fig, "fig02_example_estimates.png")


def fig_mc(df):
    order = rf.METHODS
    fig, axs = plt.subplots(2, 3, figsize=(11, 6.4))
    axes = axs.ravel()[:5]; axs.ravel()[5].remove()
    data = [df[df.method == m].RMSE.values for m in order]
    bp = axes[0].boxplot(data, patch_artist=True, widths=0.6, medianprops=dict(color=INK))
    for patch, m in zip(bp["boxes"], order):
        patch.set_facecolor(COL[m]); patch.set_alpha(0.6); patch.set_edgecolor(INK2)
    axes[0].set(title="(a) RMSE of $R_t$", ylabel="RMSE")
    agg = df.groupby("method").agg(Coverage=("Coverage", "mean"), NEES=("NEES", "median"),
                                   delay=("delay_lockdown", "median"),
                                   fa=("FalseAlarm", "mean")).loc[order]
    x = np.arange(len(order))
    axes[1].bar(x, agg.Coverage, color=[COL[m] for m in order], width=0.6)
    axes[1].axhline(0.95, color=INK, ls="--", lw=1)
    axes[1].set(title="(b) 95% interval coverage", ylim=(0, 1.05))
    axes[2].bar(x, agg.NEES, color=[COL[m] for m in order], width=0.6)
    axes[2].axhline(1, color=INK, ls="--", lw=1); axes[2].set_yscale("log")
    axes[2].set(title="(c) median NEES (ideal = 1)")
    axes[3].bar(x, agg.delay, color=[COL[m] for m in order], width=0.6)
    axes[3].set(title="(d) days to detect lockdown\n[P($R_t$<1) > 0.95]", ylabel="days")
    axes[4].bar(x, agg.fa * 100, color=[COL[m] for m in order], width=0.6)
    axes[4].set(title="(e) false alarms: % of days confidently" + chr(10) + "wrong about R>1 vs R<1", ylabel="% of days")
    axes[4].set_ylim(0, agg.fa.max() * 100 * 1.2)
    for i, v in enumerate(agg.fa * 100): axes[4].text(i, v + 0.3, f"{v:.1f}", ha="center", fontsize=7, color=INK)
    for a in axes:
        a.set_xticks(x if a is not axes[0] else x + 1)
        a.set_xticklabels(order, rotation=40, ha="right")
    for i, v in enumerate(agg.Coverage): axes[1].text(i, v + 0.02, f"{v:.0%}", ha="center", fontsize=7, color=INK)
    for i, v in enumerate(agg.NEES): axes[2].text(i, v * 1.15, f"{v:.2g}", ha="center", fontsize=7, color=INK)
    for i, v in enumerate(agg.delay): axes[3].text(i, v + 0.3, f"{v:.0f}", ha="center", fontsize=7, color=INK)
    fig.tight_layout()
    save(fig, "fig04_monte_carlo.png")


def fig_particles(best, seed=3):
    d = rf.simulate(seed)
    days = (33, 36, 38, 45)
    r = rf.pf(d["y"], q_r=params_for(best, "PF")["q_r"], k_obs=K_ASSUMED, seed=seed, n=5000,
              snapshot_days=days)
    fig, axes = plt.subplots(1, len(days), figsize=(10, 2.5), sharey=True)
    for ax, dd in zip(axes, days):
        xs, w = r["snapshots"][dd]
        ax.hist(np.exp(xs), bins=np.linspace(0.3, 3.0, 60), weights=w, color=COL["PF"], alpha=0.8)
        ax.axvline(d["R"][dd], color=INK, ls="--", lw=1.2)
        ax.set(title=f"day {dd}" + (" (before lockdown)" if dd < 35 else f" (+{dd-35} d)"), xlabel="$R_t$")
    axes[0].set_ylabel("posterior weight")
    axes[-1].plot([], [], color=INK, ls="--", label="true $R_t$"); axes[-1].legend(fontsize=8)
    fig.suptitle("Particle-filter posterior of $R_t$ around the lockdown: the belief splits (bimodal) and then jumps", y=1.04)
    save(fig, "fig06_pf_posterior_snapshots.png")


# ============================================================================
# E3. Stress tests (model mis-specification)
# ============================================================================
def stress(best):
    T = 250
    rho_drop = np.where(np.arange(T) < 120, 0.3, 0.15)
    wk = np.array([1.15, 1.10, 1.05, 1.0, 0.95, 0.85, 0.90])
    scen = {
        "Baseline": {},
        "Over-dispersed reports (k=3), filters assume k=15": dict(k_obs=3.0),
        "Over-dispersed reports (k=3), filters assume k=3": dict(k_obs=3.0),
        "Weekday reporting cycle": dict(weekday=wk),
        "Testing capacity halves (day 120)": dict(rho=rho_drop),
        "Generation-interval mismatch (7 d vs 5 d)": dict(gamma_true=1 / 7),
        "Low counts (rho = 1%)": dict(rho=0.01),
    }
    dfs = [monte_carlo(best, kw, seeds=range(0, 30), tag=name,
                       k_assumed=3.0 if "assume k=3" in name else K_ASSUMED) for name, kw in scen.items()]
    df = pd.concat(dfs)
    df.to_csv(os.path.join(RES, "stress_raw.csv"), index=False)
    piv = df.groupby(["scenario", "method"]).RMSE.mean().unstack()[rf.METHODS].loc[list(scen)]
    cov = df.groupby(["scenario", "method"]).Coverage.mean().unstack()[rf.METHODS].loc[list(scen)]
    piv.to_csv(os.path.join(RES, "stress_rmse.csv")); cov.to_csv(os.path.join(RES, "stress_coverage.csv"))

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for ax, tab, title, cmap, fmt in [(axes[0], piv, "mean RMSE of $R_t$ (lower is better)", "Blues", "{:.3f}"),
                                      (axes[1], cov, "95% interval coverage (darker = further from 95%)", "Blues", "{:.0%}")]:
        vals = tab.values if tab is piv else -np.abs(tab.values - 0.95)
        im = ax.imshow(vals if tab is piv else -vals, cmap=cmap, aspect="auto")
        ax.set_xticks(range(tab.shape[1])); ax.set_xticklabels(tab.columns, rotation=30, ha="right")
        ax.set_yticks(range(tab.shape[0])); ax.set_yticklabels(tab.index if ax is axes[0] else [])
        ax.grid(False); ax.set_title(title)
        for i in range(tab.shape[0]):
            for j in range(tab.shape[1]):
                v = tab.values[i, j]
                shade = (im.norm(vals[i, j] if tab is piv else -vals[i, j]))
                ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=7.5,
                        color="white" if shade > 0.6 else INK)
    fig.tight_layout()
    save(fig, "fig05_stress_tests.png")
    return piv, cov


# ============================================================================
# E3b. Ablation: which particle-filter ingredient helps?
# ============================================================================
def ablation(best):
    variants = ["UKF", "PF-Gauss", "PF-Jump", "PF"]
    rows = []
    for tag, kw in [("Baseline", {}), ("Over-dispersed (k=3)", dict(k_obs=3.0))]:
        df = monte_carlo(best, kw, seeds=range(0, 30), tag=tag, methods=variants)
        rows.append(df)
    df = pd.concat(rows)
    tab = df.groupby(["scenario", "method"])[["RMSE", "Coverage", "delay_lockdown"]].mean().unstack(0)
    tab = tab.loc[variants]
    tab.to_csv(os.path.join(RES, "ablation.csv"))
    return tab


# ============================================================================
# E4. Computational trade-off: number of particles
# ============================================================================
def particles(best):
    rows = []
    for n in [100, 300, 1000, 3000, 10000]:
        for s in range(20):
            d = rf.simulate(s)
            r = rf.run_method("PF", d["y"], k_obs=K_ASSUMED, seed=s, n=n, **params_for(best, "PF"))
            rows.append(dict(n=n, seed=s, **rf.metrics(r, d["R"])))
    df = pd.DataFrame(rows); df.to_csv(os.path.join(RES, "particles.csv"), index=False)
    agg = df.groupby("n")[["RMSE", "Coverage", "runtime"]].mean()
    ref = {m: None for m in ["EKF", "UKF"]}
    for m in ref:
        rt = [rf.run_method(m, rf.simulate(s)["y"], **params_for(best, m))["runtime"] for s in range(10)]
        ref[m] = np.mean(rt)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3))
    axes[0].plot(agg.index, agg.RMSE, "-o", color=COL["PF"], ms=5)
    axes[0].set(xscale="log", xlabel="number of particles", ylabel="RMSE of $R_t$", title="(a) Accuracy")
    axes[1].plot(agg.index, agg.runtime * 1000, "-o", color=COL["PF"], ms=5, label="PF")
    for m in ref:
        axes[1].axhline(ref[m] * 1000, color=COL[m], ls="--", lw=1.2)
        axes[1].text(110, ref[m] * 1000 * 1.15, f"{m} ({ref[m]*1000:.0f} ms)", color=INK, fontsize=8)
    axes[1].set(xscale="log", yscale="log", xlabel="number of particles",
                ylabel="runtime per 250-day series (ms)", title="(b) Cost")
    fig.tight_layout(); save(fig, "fig07_particles_tradeoff.png")
    return agg, ref


# ============================================================================
# E5. Real data: Pakistan, JHU CSSE daily confirmed cases
# ============================================================================
EVENTS = [("2020-03-24", "national lockdown"), ("2020-05-09", "lockdown eased"),
          ("2020-05-24", "Eid ul-Fitr"), ("2020-11-26", "schools closed"),
          ("2021-05-08", "Eid lockdown"), ("2021-07-15", "Delta wave (approx.)")]


def load_pakistan(start="2020-03-10", end="2021-12-31"):
    raw = pd.read_csv(os.path.join(HERE, "data", "jhu_confirmed_global.csv"))
    p = raw[(raw["Country/Region"] == "Pakistan") & raw["Province/State"].isna()].iloc[0, 4:]
    p.index = pd.to_datetime(p.index, format="%m/%d/%y")
    new = p.astype(float).diff().clip(lower=0)
    return new[start:end]


def dispersion_mle(y):
    """Maximum-likelihood estimate of the NegBin dispersion k, taking the centred
    7-day mean as the local expected count:  k_hat = argmax_k sum_t log NB(y_t | mu_t, k)."""
    from scipy.optimize import minimize_scalar
    mu = y.rolling(7, center=True).mean()
    ok = (y > 0) & mu.notna() & (mu > 20)
    nll = lambda lk: -rf.negbin_logpmf(y[ok].values, mu[ok].values, np.exp(lk)).sum()
    return float(np.exp(minimize_scalar(nll, bounds=(-2, 8), method="bounded").x))


def redistribute_gaps(y):
    """A run of zero-report days followed by a 'catch-up' report is a reporting
    artefact: spread the catch-up count evenly over the gap and the catch-up day."""
    v = y.values.astype(float).copy(); i = 0
    while i < len(v):
        if v[i] == 0:
            j = i
            while j < len(v) and v[j] == 0:
                j += 1
            if j < len(v):
                v[i:j + 1] = v[j] / (j - i + 1)
            i = j + 1
        else:
            i += 1
    return pd.Series(v, index=y.index), int((y == 0).sum())


def weekday_factors(y):
    mu = y.rolling(7, center=True).mean()
    ratio = (y / mu)[(y > 0) & (mu > 50)]
    f = ratio.groupby(ratio.index.dayofweek).median()
    return f / f.mean()


def pakistan(best):
    y_raw = load_pakistan()
    y, n_gaps = redistribute_gaps(y_raw)
    k_hat = dispersion_mle(y)
    wf = weekday_factors(y)
    y_arr = (y / wf.loc[y.index.dayofweek].values).round().values
    t = y.index
    res = {}
    for m in rf.METHODS:
        kw = params_for(best, m)
        if m.startswith("PF"):
            kw.update(n=5000)
        res[m] = rf.run_method(m, y_arr, k_obs=k_hat, seed=1, **kw)
    # one-step-ahead predictive check (filters only)
    rows = []
    z = np.log(y_arr)
    ok = np.isfinite(z); ok[:14] = False
    for m in ["KF", "EKF", "UKF", "PF-Gauss", "PF"]:
        r = res[m]
        inside = (z[ok] >= r["pred_lo"][ok]) & (z[ok] <= r["pred_hi"][ok])
        width = np.mean(r["pred_hi"][ok] - r["pred_lo"][ok])
        mape = np.median(np.abs(np.exp(r["pred_med"][ok]) - y_arr[ok]) / y_arr[ok])
        rows.append(dict(method=m, coverage90=inside.mean(), mean_log_width=width,
                         median_abs_pct_error=mape, runtime_s=r["runtime"]))
    pred = pd.DataFrame(rows).set_index("method")
    pred.to_csv(os.path.join(RES, "pakistan_predictive.csv"))
    out = pd.DataFrame({f"{m}_{k}": res[m][k] for m in rf.METHODS for k in ("R_mean", "R_lo", "R_hi", "p_below1")},
                       index=t)
    out.insert(0, "cases_raw", y_raw.values); out.insert(1, "cases_model_input", y_arr)
    out.to_csv(os.path.join(RES, "pakistan_rt.csv"))

    # ---- main figure
    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True,
                             gridspec_kw=dict(height_ratios=[1.1, 2, 0.9]))
    axes[0].bar(t, y_raw.values, color="#9dc8f7", width=1.0)
    axes[0].plot(t, y.rolling(7, center=True).mean(), color="#1757ac", lw=1.3)
    axes[0].set(ylabel="daily cases", title="(a) Pakistan: daily confirmed COVID-19 cases (bars) and 7-day mean (line)")
    for m, lw in [("Cori", 1.1), ("EKF", 1.1), ("PF", 1.8)]:
        r = res[m]
        axes[1].fill_between(t, r["R_lo"], r["R_hi"], color=COL[m], alpha=0.18 if m == "PF" else 0.12, lw=0)
        axes[1].plot(t, r["R_mean"], color=COL[m], lw=lw, label=m)
    axes[1].axhline(1, color=INK, lw=1, ls=":")
    axes[1].set(ylim=(0.4, 2.6), ylabel="$R_t$",
                title="(b) Estimated reproduction number with 95% intervals (real-time, uses data up to each day)")
    axes[1].legend(loc="upper right", ncol=3)
    axes[2].plot(t, res["PF"]["p_below1"], color=COL["PF"], lw=1.4)
    axes[2].fill_between(t, 0, 1, where=res["PF"]["p_below1"] > 0.95, color=COL["PF"], alpha=0.12, lw=0,
                         transform=axes[2].get_xaxis_transform())
    axes[2].set(ylim=(0, 1), ylabel="P($R_t$<1)", title="(c) Particle filter: probability the epidemic is shrinking (shaded: > 95%)")
    for ax in axes:
        for dte, lab in EVENTS:
            ax.axvline(pd.Timestamp(dte), color=INK2, lw=0.7, ls="--")
    for dte, lab in EVENTS:
        axes[1].text(pd.Timestamp(dte) + pd.Timedelta(days=3), 2.5, lab, rotation=90, va="top", fontsize=7.5, color=INK2)
    axes[2].xaxis.set_major_locator(MonthLocator(interval=2))
    axes[2].xaxis.set_major_formatter(DateFormatter("%b\n%Y"))
    fig.tight_layout(); save(fig, "fig08_pakistan_rt.png")

    # ---- small multiples: every method on the real data
    fig, axes = plt.subplots(3, 2, figsize=(10, 6.5), sharex=True, sharey=True)
    for ax, m in zip(axes.ravel(), rf.METHODS):
        r = res[m]
        ax.fill_between(t, r["R_lo"], r["R_hi"], color=COL[m], alpha=0.25, lw=0)
        ax.plot(t, r["R_mean"], color=COL[m], lw=1.3)
        ax.axhline(1, color=INK, ls=":", lw=0.8)
        ax.set_title(m); ax.set_ylim(0.4, 2.6)
        ax.xaxis.set_major_locator(MonthLocator(interval=4)); ax.xaxis.set_major_formatter(DateFormatter("%b %y"))
    fig.suptitle("Pakistan $R_t$: all six estimators side by side", y=1.0)
    fig.tight_layout(); save(fig, "fig09_pakistan_all_methods.png")

    # ---- weekday + dispersion diagnostics
    fig, axes = plt.subplots(1, 2, figsize=(9, 2.8))
    axes[0].bar(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"], wf.values, color="#257de0", width=0.6)
    axes[0].axhline(1, color=INK, lw=1, ls=":")
    axes[0].set(title="(a) Weekday reporting factor (median ratio to 7-day mean)", ylim=(0.6, 1.3))
    mu = y.rolling(7, center=True).mean(); okk = (y > 0) & (mu > 50)
    axes[1].scatter(mu[okk], (y[okk] - mu[okk]) ** 2, s=6, color="#257de0", alpha=0.5, label="days")
    xs = np.logspace(np.log10(50), np.log10(mu.max()), 50)
    axes[1].plot(xs, xs + xs ** 2 / k_hat, color=INK, lw=1.5, label=f"NegBin, MLE k = {k_hat:.1f}")
    axes[1].plot(xs, xs, color=INK2, lw=1.2, ls="--", label="Poisson (Var = mean)")
    axes[1].set(xscale="log", yscale="log", xlabel="7-day mean", ylabel="squared deviation from 7-day mean",
                title="(b) Over-dispersion: variance grows like mean$^2$")
    axes[1].legend(fontsize=8)
    fig.tight_layout(); save(fig, "fig10_pakistan_diagnostics.png")
    return dict(k_hat=k_hat, n_gaps=n_gaps, weekday=wf, predictive=pred, res=res, y=y)


if __name__ == "__main__":
    import time
    t0 = time.time()
    best = tuning(); print("tuned parameters:\n", best, f"\n[{time.time()-t0:.0f}s]")
    fig_example(best); fig_particles(best)
    mc = monte_carlo(best); mc.to_csv(os.path.join(RES, "mc_baseline_raw.csv"), index=False)
    summ = mc.groupby("method")[["RMSE", "Coverage", "NEES", "FalseAlarm", "delay_lockdown", "runtime"]].agg(["mean", "std"]).loc[rf.METHODS]
    summ.to_csv(os.path.join(RES, "mc_baseline_summary.csv")); print(summ.round(3), f"\n[{time.time()-t0:.0f}s]")
    fig_mc(mc)
    piv, cov = stress(best); print(piv.round(3)); print(cov.round(2), f"\n[{time.time()-t0:.0f}s]")
    ab = ablation(best); print(ab.round(3))
    agg, ref = particles(best); print(agg.round(4), ref)
    pk = pakistan(best); print("k_hat", pk["k_hat"], "gap days", pk["n_gaps"]); print(pk["weekday"].round(3)); print(pk["predictive"].round(3))
    print(f"done in {time.time()-t0:.0f}s")
