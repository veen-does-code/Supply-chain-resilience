# Energy Supply Route Risk Monitor

[![CI](https://github.com/veen-does-code/Supply-chain-resilience/actions/workflows/ci.yml/badge.svg)](https://github.com/veen-does-code/Supply-chain-resilience/actions/workflows/ci.yml)
![Python 3.11](https://img.shields.io/badge/python-3.11-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

![Dashboard overview](docs/overview.png)

A route-based, current-risk dashboard for energy-shipping corridors, built on
live GDELT event and news data. Built for Problem Statement 1
(AI-Driven Energy Supply Chain Resilience for Import-Dependent Economies).

## What this does — and doesn't — do

- It calculates a **current** risk score (0–100) for a modeled shipping
  route, based on real-time geopolitical event data and news sentiment.
- It deploys an **experimental next-snapshot forecast** after three live
  observations have been collected for the selected route. It is displayed
  separately from current risk and labeled as a planning signal, not a
  validated operational forecast (see the Method tab).
- Routes are modeled through a **fixed table of major maritime chokepoints**
  (Strait of Hormuz, Suez Canal, Strait of Malacca, Bab-el-Mandeb, Bosphorus,
  Strait of Gibraltar, Panama Canal, Cape of Good Hope), not real-time vessel
  tracking or precise geospatial pathfinding. This is a deliberate,
  documented simplification appropriate for a hackathon timeline — see
  `routes.py`.

## How the score is calculated

For each chokepoint on the modeled route:

- **Event risk** = 60% × `goldstein_risk_component` + 40% × `tone_risk`,
  computed per GDELT event and aggregated weighted by `NumMentions`.
  - `goldstein_risk_component` maps `GoldsteinScale` (−10 conflict .. +10
    cooperation) linearly to 1..0.
  - `tone_risk` maps `AvgTone` through a logistic curve,
    `1 / (1 + exp(tone / 3))`: neutral tone → 0.5, −3 → 0.73, −10 → 0.97.
    Real GDELT tone sits within roughly ±10, so a linear ±100 scale left
    tone almost constant. The curve never clips, so −40 still scores higher
    than −10.
- **Sentiment risk** = mean of `(1 − VADER compound) / 2` over recent
  articles matching the chokepoint's search terms.
- **Chokepoint composite** = 60% Event risk + 40% Sentiment risk. If one
  source has no usable data, its weight goes to the other source; it is
  **not** filled with a neutral value. A chokepoint with neither is excluded.
- **Route score** = the **highest** chokepoint composite (weakest link),
  because one disrupted chokepoint can block the whole route. The route mean
  and the chokepoint driving the score are shown for context. With partial
  coverage the route score is a lower bound.
- **Category**: thresholds are calibrated from the bundled historical daily
  series (`historical_events.csv`): MEDIUM from its median, HIGH from its
  85th percentile (currently 62.5 and 71.4). HIGH therefore means "unusually
  high compared with the recorded baseline".

### Correction record

- An early version clipped `AvgTone` to ±10, which collapsed distinct
  values (−40 and −10 scored the same). That gave **57.82/100** on the
  bundled Iran/Hormuz data.
- The next version scaled linearly over ±100, which gave **52.49/100**.
  But it squashed real tones into a ~0.46–0.59 risk band, so tone barely
  affected the score.
- The current logistic mapping fixes both problems. Together with
  calibrated thresholds, weakest-link routing, weight redistribution,
  headline relevance filtering and the domain sentiment lexicon, the bundled
  Hormuz snapshot now scores about **62.2/100**, just below the calibrated
  MEDIUM line (62.5). Compare it with the calibrated thresholds, not with the
  old fixed 25/50 cut-offs. Update any slides that cite 57.82 or 52.49.

## Experimental forecast

An earlier experiment trained Logistic and Linear Regression on ~64 days of
engineered features. Neither beat its baseline (55.56% vs 46.15% accuracy;
1.32 vs 2.39 MAE), and the training series used a different formula from the
live score.

The live app (`ml_forecast.py`) therefore uses only methods that learn from
the series being forecast: persistence, EWMA and a one-lag linear
autoregression. Each is backtested walk-forward on the historical daily
event-risk series, built with the same formula as the live score, and the
lowest-error method is deployed. Persistence is always a candidate, so a
model is only used if it beats it. EWMA currently wins (MAE 5.16 vs 6.05
for persistence). The forecast appears after three live observations of a
route. It is labelled experimental and kept separate from the current-risk
score.

## Adaptive Procurement Orchestrator

The "Procurement Orchestrator" tab implements the brief's direction to
*"rank alternative crude sources and logistics routes for procurement
teams to act on within hours."* For the selected destination it scores
every modeled **origin × routing** option, such as Persian Gulf → Europe
via Suez vs via the Cape of Good Hope. Each option goes through the
**identical** `route_scoring.score_route()` pipeline, and options are ranked
by current modeled risk. Cape diversions are labelled with their sourced
transit penalty (~10–16 days vs Suez). Pairs with more than one routing
also get a **Routing** selector in the sidebar.

The tab ranks **modeled current risk only**, not cost, contract lead time,
refinery compatibility, or the real-world feasibility of switching
suppliers. Options with incomplete event/article data are shown as
insufficient coverage, not treated as risk-free or ranked against complete
routes. Open-ocean corridors with no modeled chokepoint are listed but not
ranked.

### Coverage guardrail

A chokepoint can be scored from events alone or articles alone when one
current source is temporarily unavailable; the missing component is neutral,
not zero. However, procurement comparisons are only made when every modeled
chokepoint has a current score. Partial values remain visible as monitoring
signals, but they are not ranked against routes with different coverage.
This prevents a misleading tie when two routes both contain the same lone
observed chokepoint.

## Supply Chain Digital Twin

The dashboard's **Digital Twin** tab presents the selected energy corridor as
an interactive geospatial network: representative origin/destination hubs,
the ordered maritime chokepoints, and their current risk state. Users can
choose a chokepoint and continuously adjust a disruption severity slider to
stress-test the corridor. The twin immediately shows the resulting modeled
route-risk change, the bypass option and the extra transit time, using
sourced reroute delays (see `DISRUPTION_PROFILES` in `digital_twin.py`).

Every mapped chokepoint is shown with a finite current-risk value. Valid local
event and sentiment observations are used whenever present; malformed numeric
values are handled as neutral rather than leaking `NaN` into the interface. If
a route chokepoint has no usable local snapshot, the map explicitly falls
back to the current route-average risk for visual continuity.
Its tooltip labels this as a route-average fallback, so it is never confused
with a local current observation.

This is deliberately a transparent what-if simulation: its route line is the
same fixed heuristic used by `routes.py`, and it uses the current calculated
risk at the selected chokepoint to weight the simulated disruption. It is not
AIS vessel tracking, precise geospatial routing, a forecast, or a shipping
instruction.

## Strategic Reserve Optimisation Agent

The **Strategic Reserve** tab solves a small **linear program**
(`scipy.optimize.linprog`, HiGHS) for the day-by-day reserve drawdown under
the risk scenario currently set in the Digital Twin. All quantities are in
days of normal import demand.

- **Objective:** minimise shortfall. Shortfall beyond 10% of daily demand
  (more than demand restraint can absorb) costs 5× more, and a penalty on
  the worst single day spreads a limited reserve to cap the worst days
  instead of spending it greedily on the first ones.
- **Constraints:** a user-set daily release-rate limit, and a protected
  safety floor that is never breached.

With a 2-day usable reserve against the maximum stress profile, the LP's
worst-day shortfall is ~23% of demand, vs 45% for a greedy schedule.

The supply gap is an illustrative stress profile derived from the current
Digital Twin risk (zero at the calibrated MEDIUM threshold, up to 45% of
demand at risk 100). It is not a real demand or supply forecast. Inventory
quality, refinery constraints, contracts, and physical logistics are outside
this model.

## Files

| File | Purpose |
|---|---|
| `app.py` | Streamlit entry point: sidebar, data loading, route scoring, tab layout |
| `ui/` | One module per dashboard tab (`overview`, `twin`, `reserve`, `orchestrator`, `evidence`, `trend`, `method`) plus the shared `RouteContext` |
| `live_gdelt.py` | Live GDELT fetching (HTTPS, retries, connectivity check), with cache and legacy-snapshot fallbacks |
| `risk_model.py` | Risk normalization and composite scoring formula |
| `routes.py` | Chokepoint table (location radius, country codes, headline terms), route variants (incl. Cape diversions), alternative-origin lookup |
| `route_scoring.py` | Shared per-route scoring used by both the primary route view and the Procurement Orchestrator |
| `digital_twin.py` | Geospatial network rendering and transparent what-if scenario calculation |
| `reserve_optimizer.py` | Linear-program strategic reserve drawdown (scipy/HiGHS) |
| `history_store.py` | Persistent per-route risk history (SQLite in `.gdelt_cache/`) |
| `ml_forecast.py` | Backtest-gated next-snapshot forecast after three route observations |
| `requirements.txt` | Python dependencies |

### Which events and articles count toward a chokepoint

- **Events** are selected by *where they happened*, not who was involved.
  An event with a precise GDELT location counts when it falls within the
  chokepoint's radius (e.g. 300 km for Hormuz, 100 km for Suez so Cairo
  news is excluded). A country-level event counts when its country is one
  of the chokepoint's countries. Events with no location (older files) fall
  back to actor country codes.
- **Live events** cover a rolling **24-hour** window of 15-minute GDELT
  exports (96 files) rather than a single file. Each export is cached on
  disk after its first download, so a refresh only fetches new files.
- **Articles** count only if the headline names the chokepoint area
  (e.g. "Hormuz", "Iran", "UAE" for Hormuz). That removes stories like
  domestic fuel-price notices. Syndicated copies of the same story are
  counted once. Sentiment uses VADER with a small shipping and conflict
  lexicon ("blockade", "standstill", "seized", "reroute", "resumes", …),
  because stock VADER scores headlines like "Hormuz shipping near
  standstill" as neutral. Cached and bundled articles are rescored the
  same way.
- The bundled `iran_events.csv` was collected with an Iran-centric query.
  It is filtered like any other source, but used for Hormuz only, since it
  is a biased sample everywhere else.

## Data reliability

Live data is fetched on each explicit refresh (or app load). New exports
are downloaded and earlier ones in the 24-hour window come from the
per-file cache. If live fetching fails, the fallback order is:

1. **Cache** — the most recent successfully-fetched data, saved locally
   after every successful live fetch.
2. **Legacy snapshot** — the bundled `iran_events.csv` / `gdelt_sentiment.csv`
   files, if present, for a Hormuz-only route. These are validated against
   the expected schema before use; a mismatched file is treated as
   unavailable (logged, not surfaced as a crash) so the app degrades
   gracefully rather than failing on a raw exception.

A manual "Use offline/cached data" toggle is available in the sidebar for
demoing on unreliable venue wifi without gambling on a live fetch mid-demo.

No raw exception text or stack traces are ever shown in the UI — failures
are logged internally and surfaced as short, calm status messages.

## Known limitations

- **Trend history is stored locally.** Observations are saved to a SQLite
  file in `.gdelt_cache/`, so they survive refreshes and restarts on the
  same machine. Hosts with ephemeral disks (e.g. Streamlit Community Cloud)
  lose them on restart. The bundled `historical_events.csv` is used for
  threshold calibration and forecast backtesting, not shown as a route
  trend.
- **The chokepoint route table covers a fixed set of region pairs.** An
  unsupported pair shows a clear message rather than guessing; a supported
  pair with no major chokepoint (e.g. trans-Pacific) also shows a clear,
  distinct message rather than being confused with "unsupported."
- **Legacy fallback data only covers the Hormuz chokepoint.** Other
  chokepoints have no offline fallback if live data is unavailable and no
  cache exists yet from a prior successful fetch.

## Running it

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Python 3.11 is the tested version (see `.python-version`). Streamlit ≥ 1.50
requires Python 3.10+.

The first live load downloads ~24 hours of GDELT exports (~96 small files)
and may take 20–60 seconds. Later refreshes only fetch new files. For a demo
on unreliable Wi-Fi, use the **Use offline/cached data** toggle.

### Tests

```bash
pip install pytest ruff
pytest -q
ruff check --select E9,F63,F7,F82 .
```

CI runs both on every push and pull request (`.github/workflows/ci.yml`).

### Deploying to Streamlit Community Cloud

1. Push to GitHub, then go to share.streamlit.io → **Create app**.
2. Choose this repo, branch `main`, main file `app.py`, and Python 3.11
   under **Advanced settings**.
3. No secrets are needed: GDELT is public.

The local cache and route history live in `.gdelt_cache/`, which Community
Cloud clears whenever the app restarts.
