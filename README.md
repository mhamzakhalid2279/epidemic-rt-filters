# epidemic-rt-filters

**Real-time estimation of an epidemic's reproduction number (Rₜ) with Bayesian filters: from conjugate priors to particle filters, applied to COVID-19 in Pakistan.**

Rₜ is the average number of people each infected person goes on to infect. Above 1 an outbreak grows; below 1 it shrinks. It cannot be measured directly: it has to be inferred from daily case reports that are noisy, delayed and sometimes missing. This project compares five estimators on the same problem and asks two questions:

- Which one detects a change, such as a lockdown taking effect, fastest?
- Which one is honest about its uncertainty?

![Real-time Rₜ for Pakistan](figures/fig08_pakistan_rt.png)

## Methods

Every method is implemented from scratch with NumPy and SciPy, on one state-space model: a discrete SIR / renewal process with negative-binomial reporting noise.

| Method | Idea |
|---|---|
| Cori et al. | Gamma–Poisson conjugate update over a sliding window (the standard public-health tool) |
| Kalman filter | Local linear trend on log cases |
| Extended Kalman filter | Linearises the non-linear model with Jacobians |
| Unscented Kalman filter | Propagates sigma points through the non-linearity |
| Particle filter | Bootstrap filter with jump noise for sudden regime changes and a robust (contaminated) likelihood for outlier days |

## Results

The methods were tuned on 10 training epidemics and evaluated on 50 separate simulated epidemics with a known true Rₜ.

| Method | RMSE | 95% coverage | False alarms | Days to detect lockdown |
|---|---|---|---|---|
| Cori | 0.144 | 34.5% | 3.2% | 5.0 |
| KF | 0.139 | 98.5% | 0.9% | 12.5 |
| EKF | 0.138 | 97.4% | 1.0% | 10.3 |
| UKF | 0.137 | 97.5% | 0.9% | 9.7 |
| **Particle filter** | **0.122** | **98.8%** | **0.2%** | 5.5 |

- **The standard method is overconfident.** Its 95% intervals contained the true Rₜ only about a third of the time.
- **The particle filter was the most accurate and best calibrated.** It also confirmed lockdowns 4–7 days faster than the Kalman filters, with the fewest false alarms.
- **Linearisation was not the bottleneck.** The EKF and UKF perform almost identically. The real limit is the Gaussian belief, which cannot represent a sudden regime shift.
- **Stress tests show where each method breaks:**
  - With very noisy reports, the particle filter degrades the most. Estimating the noise level from the data fixes this.
  - When testing capacity falls, every method shows a false drop in Rₜ.

**Pakistan, March 2020 – December 2021** (662 days, 1.30 million cases):

- The particle filter's one-day-ahead 90% forecast intervals contained 94.3% of the observed counts, the best of all filters.
- It flagged the Delta wave as growing on 11 July 2021, about three weeks before cases peaked on 2 August.

## Repository

| Path | What it is |
|---|---|
| `rtfilters.py` | The library: simulator, the five estimators, evaluation metrics |
| `experiments.py` | All experiments: tuning, Monte Carlo, stress tests, ablation, particle count, Pakistan |
| `Rt_Pakistan_Analysis.ipynb` | Step-by-step walkthrough with results and figures (already executed) |
| `data/` | JHU CSSE global confirmed-case time series |
| `figures/` | All figures |
| `results/` | All result tables (CSV) and the log of the full run |

## Run it

Requires Python 3.10 or later.

```
pip install -r requirements.txt
python experiments.py
```

This reruns everything and rewrites `figures/` and `results/`. It takes about 6 minutes on a laptop.

All randomness uses fixed seeds: tuning uses seeds 1000–1009 and evaluation uses seeds 0–49. A rerun gives the same numbers; runtimes vary by machine.

## Data

Johns Hopkins University CSSE COVID-19 Data Repository, `time_series_covid19_confirmed_global.csv` (CC BY 4.0).

The data were prepared in three steps:

- Zero-report gaps were redistributed over the gap and its catch-up day.
- Weekday reporting effects were removed.
- The dispersion parameter was estimated by maximum likelihood.

## License

The code is released under the [MIT License](LICENSE). The JHU CSSE data in `data/` keeps its own CC BY 4.0 license.
