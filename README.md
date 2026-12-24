# CosChaos: code and data

Code, stored results and generators for the article

*CosChaos: removing the truncation barrier of Wiener chaos solvers for fractional Brownian motion*
(E. Ahmed, M. A. El-Beltagy, A. Etman, S. M. Elnady).

The solver computes means, covariances, distributions and event probabilities of stochastic differential equations driven
by fractional Brownian motion with Hurst index 0 < H < 1, in the Wick-Ito-Skorohod or the pathwise calculus, from one
deterministic system of ordinary differential equations. All inputs are synthetic.

## Quick start

    pip install -r requirements.txt
    python example.py

`example.py` solves a stochastic logistic equation for H = 0.1 and prints means and standard deviations at eight times.

    from coschaos import ExpDrift, StraightSolver
    f = ExpDrift([0.5], [[-0.01]], [[1.0]])            # growth rate 0.5 - 0.01 exp(S), S = log X
    s = StraightSolver(f, [0.05], [log(0.5)], H=0.1, T=20.0, J=(33, 17, 0), theta=0)
    mean, cov = s.solve(output_times, 6).moments()     # theta = 0: Wick-Ito-Skorohod, theta = 1: pathwise

`J = (J1, J2, J3)` are the numbers of modes for the terms of degree one, two and three. The last argument of `solve` is the
number of Runge-Kutta steps between output times.

## Contents

| Folder or file | Content |
|---|---|
| `coschaos/` | the solver (`solver.py`), noise tables (`noise.py`), saturating drifts (`special.py`), path sampler and control variate (`sampler.py`), standard expansion used for comparison (`direct.py`) |
| `tests/` | tests of the formulas, the statements of the article and the quoted numbers |
| `experiments/` | one script per experiment, and the generators of all numbers, tables and figures |
| `results/` | stored results (JSON); timings are from one core of an Intel Core i7-10750H |
| `data/` | reference runs with 2^20 paths from release v1.3.1 of the repository, unchanged, used as an independent check |

## Reproduce the article from the stored results (about one minute)

    python -m pytest -q tests
    cd experiments
    python make_numbers.py            # every number of the text, with assertions -> results/numbers.json
    python make_tables.py ../out      # every table
    python figures.py 2 3 4 ../out    # data figures (Figure 1 is a diagram and is part of the LaTeX source)

The figures of the article use the authors' layout package. Without it, `figures.py` draws the same data with
`figstyle.py`, so that only the placement of labels differs.

## Repeat the computations

| Script | Result | Article |
|---|---|---|
| `run_refs.sh` (`e1_references.py`) | references for 20 cases | Appendix E, Supplement S4 |
| `e15_euler.py <model> <H>` | time-step error of the Euler comparator | Section 6.4 |
| `e2_accuracy.py <model> <H> ...` | accuracy for all Hurst indices | Table 1, Supplement S3 |
| `e3_orders.py <H>`, `e10_kernel.py` | barrier and its removal | Figure 2a,b |
| `e4_strong.py <H>` | order of the root-mean-square error | Figure 2c |
| `run_cost.sh` (`e6_cost.py`) | times; run on an idle machine | Table 2, Figure 3, Supplement S5 |
| `run_random.sh` (`e13_random.py`) | criterion over independent randomisations | Table 2, Supplement S5 |
| `e7_event.py` | probability of an event | Section 6.5 |
| `e5_saturating.py <g>`, `e9_correction.py <g>`, `e12_strong_noise.py <g>`, `e14_trajectory.py` | predator-prey model, strong noise | Figure 4, Sections 6.6 and 6.7, Supplement S6 |
| `e8_control.py` | variance reduction of the control variate | Section 4.4 |

The references take about half an hour of processor time in total, and the other experiments take minutes each.

## Scope

The solver is a low-degree expansion in the noise intensity. In the predator-prey model of the article the covariance error
of degree two is 0.5% at intensity 0.05, 5% at 0.1 and 59% at 0.2. Use `coschaos.sampler.reference` to estimate the
remaining error by sampling, and use the path sampler directly for stronger noise.
