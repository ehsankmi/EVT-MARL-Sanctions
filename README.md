# EVT-MARL-Sanctions

Research prototype: tail-risk-aware multi-agent learning under heavy-tailed shocks, with real USD/IRR exchange-rate data from a sanctioned economy.

**Status: preliminary.** The code is a small prototype. The numbers in the accompanying preprint come from earlier versions of these scripts; an end-to-end reproduction script (`reproduce.py`) is still to be added and tested. Please treat results as preliminary until then.

## What this repository contains

- `app/main.py` - illustrative Streamlit dashboard (see note below).
- `core/network_sim.py` - network and shock generator used by the dashboard.
- `src/agents.py` - `FirmAgent` with tabular Q-learning (15 states, 3 exposure actions).
- `src/evt_utils.py` - peaks-over-threshold GPD fit, closed-form CVaR, fragility-index helper.
- `phase3_baseline.py` - risk-neutral baseline (10 agents, bootstrapped real shocks).
- `phase4_risk_aware.py` - risk-neutral versus risk-aware (penalised) agents, with lambda annealing and interaction channels.
- `phase5_stress_test.py` - replay of real crisis windows with scaled shocks and a fragility-index sweep.
- `data/sanctions_events.csv` - 21 hand-compiled sanctions events (2012-2025) with a subjective severity score.
- `data/README.md` - how to download the exchange-rate and TEDPIX data.

**Two code lines.** The experiments reported in the preprint use `src/` and the `phase*.py` scripts, which have no network/graph layer: agents interact only through a shared shock, a liquidity-cost term and a bankruptcy-contagion rule.

The `app/` and `core/` folders contain a separate, illustrative dashboard (Streamlit) of heavy-tailed shocks on a random scale-free network: each agent receives an independent Pareto shock and fails if it exceeds its capacity, with an optional spillover rule that passes load to neighbours. **It is not the MARL experiment** and does not use the real data or reproduce the preprint's results. It was developed with AI assistance (Gemini, then edited with Claude). Run it with `streamlit run app/main.py`.
## Model in brief

- Reward (risk-aware): return minus `lambda1 * CVaR(individual)` minus `lambda2 * systemic term`.
- The individual CVaR is extrapolated from a GPD fit to the shock-loss tail and scaled by the action's exposure.
- **The systemic term is a heuristic proxy** (2.5 times the positive part of the mean loss across surviving agents that day), not an estimated CVaR of a network loss.
- Exposure is long in USD/IRR: large depreciation days are gains, sharp negative returns are the adverse direction.

## Preliminary findings (five seeds, tabular learner)

- Exchange-rate returns are heavy-tailed (excess kurtosis 17.4; GPD shape about 0.11 on absolute returns).
- The tail penalty mainly reduces the **variability** of a fragility index across training runs (SD 0.07 versus 1.60); the means do not differ significantly.
- A first estimator of the index was unstable across seeds and was replaced.
- The risk-aware advantage appears in a replay window with sudden jumps (2018) but not in a trend-like window (2025); this is based on one training seed.

## Limitations

Tabular Q-learning, ten agents, hand-set exposure parameters, i.i.d. bootstrap shocks, five seeds, no formal tests, heuristic systemic term, no systematic literature review.

## Data

- USD/IRR: community archive of bonbast.com data (see `data/README.md`).
- TEDPIX: `pytse-client` (see `data/README.md`).
- Sanctions events: OFAC, Iran Primer, Congressional Research Service, EU Council.

## Related work

- Davar, Godin, Garrido (2024), arXiv:2406.15612.
- Somayaji NS et al. (2024), arXiv:2308.13011.
- Shen et al., RiskQ (2023), arXiv:2311.01753.

## AI assistance

An AI assistant (Claude, Anthropic) was used to help write and debug code, run analyses and draft text. The author is responsible for the content.

## Contact

Ehsan Karimi, e.karimi@ut.ac.ir
