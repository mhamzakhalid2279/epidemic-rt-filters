"""
rtfilters.py  --  real-time R_t estimation library
"From Conjugate Priors to Particle Filters: Tracking the Time-Varying
 Reproduction Number (R_t) of COVID-19 in Pakistan"

Contents
--------
1. Model constants and the discrete SIR / renewal state-space model
2. Ground-truth simulator (scenarios with lockdown / variant regime shifts)
3. Estimators
     - cori      : Cori et al. (2013) conjugate Gamma-Poisson estimator (Category II baseline)
     - kf_growth : linear Kalman filter on log-cases with a local-linear-trend model (Category III)
     - ekf       : Extended Kalman filter on the non-linear SIR state-space model (Category IV)
     - ukf       : Unscented Kalman filter (augmented sigma points) on the same model
     - pf        : bootstrap particle filter, exact negative-binomial likelihood,
                   optional heavy-tailed "jump" process noise for regime shifts
4. Evaluation metrics (RMSE, 95% coverage, NEES, detection delay, runtime)

Every estimator returns a dict with the same keys so they can be compared
on equal terms:
    R_mean, R_lo, R_hi   posterior mean and 95% interval of R_t   (length T)
    R_var                posterior variance of R_t
    p_below1             P(R_t < 1 | data so far)
    (filters also return one-step-ahead predictive intervals for log cases)

State-space model used by EKF / UKF / PF (all quantities per day)
-----------------------------------------------------------------
    x_t = [l_t, r_t],   l_t = log I_t (infectious pool),  r_t = log R_t
    r_t = r_{t-1} + eta_t                                  (random walk on log R)
    l_t = l_{t-1} + g(r_t) + eps_t,  g(r) = log(1 - gamma + gamma e^r)
    new infections  C_t = gamma e^{r_t} I_{t-1}
    expected cases  mu_t = C_t  =>  log mu_t = h(x_t) = log(gamma) + l_t + r_t - g(r_t)
    observed cases  y_t ~ NegBin(mean mu_t, dispersion k)
The reporting fraction rho is not identifiable separately from I_t; it is
absorbed into l_t (I is measured in "reported-case units"). R_t is unaffected.
"""
from __future__ import annotations

import time
import numpy as np
from scipy import stats
from scipy.special import gammaln

# ----------------------------------------------------------------------------
# 1. Model helpers
# ----------------------------------------------------------------------------
GAMMA = 0.2          # recovery rate -> mean generation interval 1/gamma = 5 days
K_MAX = 40           # truncation of the generation-interval kernel


def gen_weights(gamma: float = GAMMA, kmax: int = K_MAX) -> np.ndarray:
    """Discrete SIR generation-interval weights w_s = gamma (1-gamma)^(s-1), s = 1..kmax."""
    s = np.arange(1, kmax + 1)
    w = gamma * (1 - gamma) ** (s - 1)
    return w / w.sum()


def g(r, gamma=GAMMA):
    """Daily log-growth of the infectious pool given log R:  log(1 - gamma + gamma e^r)."""
    return np.logaddexp(np.log1p(-gamma), np.log(gamma) + r)


def dg(r, gamma=GAMMA):
    """Derivative g'(r) = gamma e^r / (1 - gamma + gamma e^r)  (needed for the EKF Jacobian)."""
    return np.exp(np.log(gamma) + r - g(r, gamma))


def h(l, r, gamma=GAMMA):
    """Measurement function: log expected cases."""
    return np.log(gamma) + l + r - g(r, gamma)


def negbin_logpmf(y, mu, k):
    """Negative-binomial log pmf parameterised by mean mu and dispersion k (Var = mu + mu^2/k)."""
    mu = np.maximum(mu, 1e-12)
    return (gammaln(y + k) - gammaln(k) - gammaln(y + 1)
            + k * np.log(k / (k + mu)) + y * np.log(mu / (k + mu)))


def negbin_sample(rng, mu, k):
    """Draw NegBin(mean mu, dispersion k) via the Gamma-Poisson mixture."""
    lam = rng.gamma(shape=k, scale=np.maximum(mu, 1e-12) / k)
    return rng.poisson(lam)


# ----------------------------------------------------------------------------
# 2. Ground-truth simulator
# ----------------------------------------------------------------------------
def scenario_R(T: int = 250) -> np.ndarray:
    """Piece-wise R_t that mimics a real epidemic wave sequence.
         0-34   uncontrolled spread            R = 2.0
        35-79   abrupt lockdown                R = 0.75   (sudden regime shift)
        80-139  gradual easing                 R : 0.75 -> 1.25
       140-169  plateau                        R = 1.25
       170-189  new variant arrives (abrupt)   R = 1.6    (sudden regime shift)
       190-249  behavioural response           R : 1.6 -> 0.8
    """
    R = np.empty(T)
    R[:35] = 2.0
    R[35:80] = 0.75
    R[80:140] = np.linspace(0.75, 1.25, 60)
    R[140:170] = 1.25
    R[170:190] = 1.6
    R[190:] = np.linspace(1.6, 0.8, T - 190)
    return R


def simulate(seed: int, T: int = 250, R=None, gamma_true: float = GAMMA,
             I0: float = 40.0, rho=0.3, k_obs: float = 15.0, weekday=None):
    """Stochastic discrete SIR with Poisson infections and NegBin reporting.

    rho may be a scalar or a length-T array (time-varying ascertainment);
    weekday is an optional length-7 multiplicative reporting pattern.
    Returns dict(R, C (true infections), I (true infectious pool), y (reported cases)).
    """
    rng = np.random.default_rng(seed)
    R = scenario_R(T) if R is None else np.asarray(R)
    rho = np.broadcast_to(np.asarray(rho, float), (T,))
    I_prev, C, I, y = I0, np.zeros(T), np.zeros(T), np.zeros(T)
    for t in range(T):
        C[t] = rng.poisson(gamma_true * R[t] * I_prev)
        I[t] = (1 - gamma_true) * I_prev + C[t]
        mu = rho[t] * C[t] * (weekday[t % 7] if weekday is not None else 1.0)
        y[t] = negbin_sample(rng, mu, k_obs) if mu > 0 else 0
        I_prev = I[t]
    return dict(R=R, C=C, I=I, y=y)


# ----------------------------------------------------------------------------
# 3a. Cori et al. (2013) -- conjugate Gamma-Poisson estimator
# ----------------------------------------------------------------------------
def cori(y, tau: int = 7, a_prior: float = 1.0, b_prior: float = 5.0, gamma=GAMMA):
    """Instantaneous R_t from the renewal equation  y_t ~ Poisson(R * Lambda_t),
    Lambda_t = sum_s w_s y_{t-s}, with R constant over a window of tau days.
    Gamma(shape=a, scale=b) prior is conjugate -> posterior Gamma(a + sum y, 1/(1/b + sum Lambda)).
    NaNs in y (missing days) are linearly interpolated first."""
    y = np.asarray(y, float)
    if np.isnan(y).any():
        idx = np.arange(len(y)); ok = ~np.isnan(y)
        y = np.interp(idx, idx[ok], y[ok])
    T, w = len(y), gen_weights(gamma)
    Lam = np.array([np.dot(w[:min(t, K_MAX)], y[t - 1::-1][:min(t, K_MAX)]) if t > 0 else 0.0
                    for t in range(T)])
    out = {k: np.full(T, np.nan) for k in ("R_mean", "R_lo", "R_hi", "R_var", "p_below1")}
    for t in range(1, T):
        s = slice(max(1, t - tau + 1), t + 1)
        shape = a_prior + y[s].sum()
        scale = 1.0 / (1.0 / b_prior + Lam[s].sum())
        dist = stats.gamma(shape, scale=scale)
        out["R_mean"][t] = shape * scale
        out["R_var"][t] = shape * scale ** 2
        out["R_lo"][t], out["R_hi"][t] = dist.ppf([0.025, 0.975])
        out["p_below1"][t] = dist.cdf(1.0)
    return out


# ----------------------------------------------------------------------------
# helpers shared by the Gaussian filters
# ----------------------------------------------------------------------------
def _obs(y, k_obs):
    """Gaussian approximation of the NegBin observation in log space (delta method):
       z = log y,  Var(z) ~= 1/mu + 1/k.  Zero / missing counts are treated as missing."""
    y = np.asarray(y, float)
    valid = np.isfinite(y) & (y > 0)
    z = np.where(valid, np.log(np.where(valid, y, 1.0)), np.nan)
    Rm = 1.0 / np.where(valid, y, 1.0) + 1.0 / k_obs
    return z, Rm, valid


def _init(y):
    """Common, weakly-informative prior for all filters."""
    y = np.asarray(y, float)
    first = y[np.isfinite(y) & (y > 0)][0]
    l0 = np.log(first / GAMMA)        # level so that h(x0) ~ log(first case count)
    return np.array([l0, np.log(1.5)]), np.diag([1.0, 0.5 ** 2])


def _lognormal_summary(m, P, out, t):
    """R = exp(r) with r ~ N(m, P): moments, 95% interval, P(R<1)."""
    s = np.sqrt(P)
    out["R_mean"][t] = np.exp(m + P / 2)
    out["R_var"][t] = (np.exp(P) - 1) * np.exp(2 * m + P)
    out["R_lo"][t], out["R_hi"][t] = np.exp(m - 1.96 * s), np.exp(m + 1.96 * s)
    out["p_below1"][t] = stats.norm.cdf(-m / s)


def _empty(T):
    keys = ("R_mean", "R_lo", "R_hi", "R_var", "p_below1", "pred_lo", "pred_hi", "pred_med")
    return {k: np.full(T, np.nan) for k in keys}


# ----------------------------------------------------------------------------
# 3b. Linear Kalman filter (local linear trend on log cases)
# ----------------------------------------------------------------------------
def kf_growth(y, q_r: float = 0.05, q_l: float = 0.05, k_obs: float = 15.0, gamma=GAMMA):
    """State s_t = [c_t, a_t]: c = log expected cases, a = daily growth rate.
        c_t = c_{t-1} + a_{t-1} + e1,   a_t = a_{t-1} + e2,   z_t = c_t + v
    Purely linear -> the textbook Kalman filter is exact for this model.
    R_t is recovered from the SIR growth relation  e^a = 1 - gamma + gamma R
    =>  R = 1 + (e^a - 1)/gamma   (monotone, so intervals transform exactly)."""
    z, Rm, valid = _obs(y, k_obs)
    T = len(z)
    F = np.array([[1.0, 1.0], [0.0, 1.0]])
    H = np.array([[1.0, 0.0]])
    Q = np.diag([q_l ** 2, (gamma * q_r) ** 2])     # growth-rate noise matched to log-R noise
    m = np.array([z[valid][0], 0.0]); P = np.diag([1.0, 0.1 ** 2])
    out = _empty(T)
    toR = lambda a: 1 + (np.exp(a) - 1) / gamma
    for t in range(T):
        if t > 0:
            m = F @ m; P = F @ P @ F.T + Q
        S = (H @ P @ H.T)[0, 0] + Rm[t]
        out["pred_med"][t] = m[0]
        out["pred_lo"][t], out["pred_hi"][t] = m[0] - 1.645 * np.sqrt(S), m[0] + 1.645 * np.sqrt(S)
        if valid[t]:
            K = (P @ H.T) / S
            m = m + (K * (z[t] - m[0])).ravel()
            I_KH = np.eye(2) - K @ H
            P = I_KH @ P @ I_KH.T + K @ K.T * Rm[t]       # Joseph form
        a, sa = m[1], np.sqrt(P[1, 1])
        out["R_mean"][t] = toR(a)
        out["R_var"][t] = (np.exp(a) / gamma) ** 2 * P[1, 1]
        out["R_lo"][t], out["R_hi"][t] = toR(a - 1.96 * sa), toR(a + 1.96 * sa)
        out["p_below1"][t] = stats.norm.cdf(-a / sa)
    return out


# ----------------------------------------------------------------------------
# 3c. Extended Kalman filter
# ----------------------------------------------------------------------------
def ekf(y, q_r: float = 0.05, q_l: float = 0.05, k_obs: float = 15.0, gamma=GAMMA):
    """EKF on x = [l, r].
       f(x) = [l + g(r), r]            F = df/dx = [[1, g'(r)], [0, 1]]
       noise enters as l + g(r + eta) + eps  ->  L = [[1, g'(r)], [0, 1]],  Q_x = L diag(q_l^2, q_r^2) L^T
       h(x) = log gamma + l + r - g(r)  H = dh/dx = [1, 1 - g'(r)]"""
    z, Rm, valid = _obs(y, k_obs)
    T = len(z)
    m, P = _init(y)
    Qn = np.diag([q_l ** 2, q_r ** 2])
    out = _empty(T)
    for t in range(T):
        if t > 0:
            gp = dg(m[1], gamma)
            F = np.array([[1.0, gp], [0.0, 1.0]])
            m = np.array([m[0] + g(m[1], gamma), m[1]])
            P = F @ P @ F.T + F @ Qn @ F.T               # L == F for this model
        gp = dg(m[1], gamma)
        Hj = np.array([[1.0, 1.0 - gp]])
        zhat = h(m[0], m[1], gamma)
        S = (Hj @ P @ Hj.T)[0, 0] + Rm[t]
        out["pred_med"][t] = zhat
        out["pred_lo"][t], out["pred_hi"][t] = zhat - 1.645 * np.sqrt(S), zhat + 1.645 * np.sqrt(S)
        if valid[t]:
            K = (P @ Hj.T) / S
            m = m + (K * (z[t] - zhat)).ravel()
            I_KH = np.eye(2) - K @ Hj
            P = I_KH @ P @ I_KH.T + K @ K.T * Rm[t]
        _lognormal_summary(m[1], P[1, 1], out, t)
    return out


# ----------------------------------------------------------------------------
# 3d. Unscented Kalman filter (augmented state for the process noise)
# ----------------------------------------------------------------------------
def _sigma(m, P, alpha=1.0, beta=2.0, kappa=None):
    n = len(m)
    kappa = 3.0 - n if kappa is None else kappa
    lam = alpha ** 2 * (n + kappa) - n
    Ls = np.linalg.cholesky((n + lam) * (P + 1e-12 * np.eye(n)))
    X = np.vstack([m, m + Ls.T, m - Ls.T])
    Wm = np.full(2 * n + 1, 0.5 / (n + lam)); Wc = Wm.copy()
    Wm[0] = lam / (n + lam); Wc[0] = Wm[0] + (1 - alpha ** 2 + beta)
    return X, Wm, Wc


def ukf(y, q_r: float = 0.05, q_l: float = 0.05, k_obs: float = 15.0, gamma=GAMMA):
    """UKF: sigma points are pushed through the exact non-linear f and h
    (no Jacobians). The prediction uses the augmented state [l, r, eps, eta] so the
    non-linear way eta enters g(r + eta) is captured."""
    z, Rm, valid = _obs(y, k_obs)
    T = len(z)
    m, P = _init(y)
    out = _empty(T)
    for t in range(T):
        if t > 0:
            ma = np.r_[m, 0.0, 0.0]
            Pa = np.zeros((4, 4)); Pa[:2, :2] = P; Pa[2, 2] = q_l ** 2; Pa[3, 3] = q_r ** 2
            Xa, Wm, Wc = _sigma(ma, Pa)
            r_new = Xa[:, 1] + Xa[:, 3]
            Xp = np.column_stack([Xa[:, 0] + g(r_new, gamma) + Xa[:, 2], r_new])
            m = Wm @ Xp
            d = Xp - m
            P = (Wc[:, None] * d).T @ d
        X, Wm, Wc = _sigma(m, P)
        Z = h(X[:, 0], X[:, 1], gamma)
        zhat = Wm @ Z
        S = Wc @ (Z - zhat) ** 2 + Rm[t]
        Pxz = (Wc[:, None] * (X - m)).T @ (Z - zhat)
        out["pred_med"][t] = zhat
        out["pred_lo"][t], out["pred_hi"][t] = zhat - 1.645 * np.sqrt(S), zhat + 1.645 * np.sqrt(S)
        if valid[t]:
            K = Pxz / S
            m = m + K * (z[t] - zhat)
            P = P - np.outer(K, K) * S
            P = 0.5 * (P + P.T)
        _lognormal_summary(m[1], P[1, 1], out, t)
    return out


# ----------------------------------------------------------------------------
# 3e. Bootstrap particle filter
# ----------------------------------------------------------------------------
def pf(y, q_r: float = 0.05, q_l: float = 0.05, k_obs: float = 15.0, gamma=GAMMA,
       n: int = 3000, p_jump: float = 0.03, sd_jump: float = 0.5, seed: int = 0,
       snapshot_days=(), missing_zero: bool = False,
       p_outlier: float = 0.0, k_outlier: float = 1.0):
    """Sequential importance resampling.
       predict : eta ~ (1-p) N(0, q_r^2) + p N(0, sd_jump^2)   (heavy-tailed -> can jump)
       weight  : exact NegBin(y_t | exp(h(x)), k) likelihood on the raw counts
                 (zeros are informative, unlike the log-space Gaussian filters)
       resample: systematic resampling when ESS < n/2
    Set p_jump = 0 for the purely Gaussian random-walk ablation ("PF-Gauss").
    missing_zero=True treats y=0 as a reporting gap (used for real data).
    p_outlier > 0 uses a contaminated (robust) likelihood
        p(y|x) = (1-p) NegBin(y | mu, k) + p NegBin(y | mu, k_outlier)
    so a single anomalous day is explained as an outlier instead of a jump in R."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y, float)
    T = len(y)
    m0, P0 = _init(y)
    X = rng.multivariate_normal(m0, P0, size=n)
    logw = np.zeros(n)
    out = _empty(T)
    out["ess"] = np.full(T, np.nan)
    snaps = {}
    for t in range(T):
        if t > 0:
            jump = rng.random(n) < p_jump
            eta = np.where(jump, rng.normal(0, sd_jump, n), rng.normal(0, q_r, n))
            X[:, 1] = X[:, 1] + eta
            X[:, 0] = X[:, 0] + g(X[:, 1], gamma) + rng.normal(0, q_l, n)
        # one-step-ahead predictive interval for log cases (before seeing y_t)
        w = np.exp(logw - logw.max()); w /= w.sum()
        idx = rng.choice(n, size=2000, p=w)
        ysim = negbin_sample(rng, np.exp(h(X[idx, 0], X[idx, 1], gamma)), k_obs)
        lq = np.log(np.maximum(np.quantile(ysim, [0.05, 0.5, 0.95]), 0.5))
        out["pred_lo"][t], out["pred_med"][t], out["pred_hi"][t] = lq
        # update
        obs_ok = np.isfinite(y[t]) and not (missing_zero and y[t] == 0)
        if obs_ok:
            mu = np.exp(h(X[:, 0], X[:, 1], gamma))
            ll = negbin_logpmf(y[t], mu, k_obs)
            if p_outlier > 0:
                ll = np.logaddexp(np.log1p(-p_outlier) + ll,
                                  np.log(p_outlier) + negbin_logpmf(y[t], mu, k_outlier))
            logw = logw + ll
        w = np.exp(logw - logw.max()); w /= w.sum()
        ess = 1.0 / np.sum(w ** 2)
        out["ess"][t] = ess
        R = np.exp(X[:, 1])
        mean = np.sum(w * R)
        out["R_mean"][t] = mean
        out["R_var"][t] = np.sum(w * (R - mean) ** 2)
        order = np.argsort(R); cw = np.cumsum(w[order])
        out["R_lo"][t] = R[order][np.searchsorted(cw, 0.025)]
        out["R_hi"][t] = R[order][min(np.searchsorted(cw, 0.975), n - 1)]
        out["p_below1"][t] = np.sum(w[R < 1])
        if t in snapshot_days:
            snaps[t] = (X[:, 1].copy(), w.copy())
        if ess < n / 2:                                   # systematic resampling
            u = (rng.random() + np.arange(n)) / n
            j = np.minimum(np.searchsorted(np.cumsum(w), u), n - 1)
            X = X[j]; logw = np.zeros(n)
    out["snapshots"] = snaps
    return out


# ----------------------------------------------------------------------------
# registry so experiments can loop over methods uniformly
# ----------------------------------------------------------------------------
def run_method(name, y, q_r=0.05, k_obs=15.0, gamma=GAMMA, seed=0, tau=7, **kw):
    t0 = time.perf_counter()
    if name == "Cori":
        res = cori(y, tau=tau, gamma=gamma)
    elif name == "KF":
        res = kf_growth(y, q_r=q_r, k_obs=k_obs, gamma=gamma)
    elif name == "EKF":
        res = ekf(y, q_r=q_r, k_obs=k_obs, gamma=gamma)
    elif name == "UKF":
        res = ukf(y, q_r=q_r, k_obs=k_obs, gamma=gamma)
    elif name == "PF-Gauss":
        res = pf(y, q_r=q_r, k_obs=k_obs, gamma=gamma, seed=seed, p_jump=0.0, **kw)
    elif name == "PF-Jump":
        res = pf(y, q_r=q_r, k_obs=k_obs, gamma=gamma, seed=seed, **kw)
    elif name == "PF":
        kw.setdefault("p_outlier", 0.05)
        res = pf(y, q_r=q_r, k_obs=k_obs, gamma=gamma, seed=seed, **kw)
    else:
        raise ValueError(name)
    res["runtime"] = time.perf_counter() - t0
    return res


METHODS = ["Cori", "KF", "EKF", "UKF", "PF-Gauss", "PF"]


# ----------------------------------------------------------------------------
# 4. Metrics
# ----------------------------------------------------------------------------
def metrics(res, R_true, burn: int = 10, events=((35, "lockdown"),)):
    """RMSE, 95% coverage, mean NEES on R, and detection delay:
    days after an event at which P(R<1) first exceeds 0.95 (NaN if never within 40 days)."""
    s = slice(burn, None)
    err = res["R_mean"][s] - R_true[s]
    ok = np.isfinite(err)
    rmse = np.sqrt(np.mean(err[ok] ** 2))
    cover = np.mean((R_true[s] >= res["R_lo"][s]) & (R_true[s] <= res["R_hi"][s]))
    nees = np.mean(err[ok] ** 2 / np.maximum(res["R_var"][s][ok], 1e-12))
    # false alarm: confidently wrong about the sign of (R - 1) -- the decision policymakers act on
    p, Rt = res["p_below1"][s], R_true[s]
    wrong = ((Rt > 1.05) & (p > 0.95)) | ((Rt < 0.95) & (p < 0.05))
    out = dict(RMSE=rmse, Coverage=cover, NEES=nees, FalseAlarm=np.mean(wrong),
               runtime=res.get("runtime", np.nan))
    for day, name in events:
        p = res["p_below1"][day:day + 40]
        hit = np.where(p > 0.95)[0]
        out[f"delay_{name}"] = hit[0] if len(hit) else np.nan
    return out
