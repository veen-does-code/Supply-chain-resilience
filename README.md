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

- **Event risk** = 40% Goldstein + 25% tone + 35% **conflict indicator**
  per GDELT event, averaged weighted by `NumMentions`.
  - Goldstein (−10 conflict .. +10 cooperation) maps linearly to 1..0.
  - Tone uses a logistic curve, `1 / (1 + exp(tone / 3))`. Real GDELT tone
    sits within roughly ±10, and the curve never clips.
  - The conflict indicator is 1 for QuadClass 3–4 (verbal or material
    conflict). Goldstein scores the event *type*, and during a crisis most
    coverage is talks and statements, which Goldstein reads as cooperative.
    The conflict share catches what Goldstein misses.
- **Sentiment risk** = mean of `(1 − VADER compound) / 2` over relevant
  headlines (see below).
- **Coverage anomaly** measures how far today's share of all GDELT events
  at this chokepoint sits above the chokepoint's own baseline. It's net of
  shifts common to every chokepoint that day; global GDELT volume roughly
  halves at weekends, for example. 0 means normal, 100 means +3 SD.
- **Chokepoint composite** = 50% event + 30% sentiment + 20% anomaly. A
  component with no usable data has its weight redistributed instead of
  being filled with a neutral value. A chokepoint with no data is excluded.
- **Route score** = the **highest** chokepoint composite (weakest link),
  because one disrupted chokepoint can block the whole route. The route mean
  and the driving chokepoint are shown for context. With partial coverage
  the route score is a lower bound.
- **Uncertainty**: every score has a 90% range from a bootstrap over its
  events and articles. The route range uses the weakest link draw by draw.
  Sample sizes are shown next to every score.
- **Categories** are calibrated on the pooled daily history of all eight
  chokepoints (`data/chokepoint_daily.csv`): MEDIUM from the median, HIGH
  from the 85th percentile (currently **33.5** and **45.0**). They're pooled
  rather than per-chokepoint so a chokepoint in a months-long crisis isn't
  re-normalised into looking "normal". The history has no article
  sentiment, so the thresholds are set on event + anomaly scores.

### Daily history

`scripts/build_history.py` turns GDELT 1.0 daily Event exports into
`data/chokepoint_daily.csv`: per chokepoint per day, the event count, global
event count, and mention-weighted Goldstein, tone and conflict components.
It uses the same `filter_events()` as the live app. The bundled history
covers **1–20 August 2026** (20 days × 8 chokepoints). It powers the coverage
baselines, threshold calibration, the forecast backtest, the validation
below and the replay snapshot. Extend it with:

```bash
python scripts/build_history.py --download --start 2026-06-01 --end 2026-07-31
```

More days give better baselines. The current 20 days fall inside the 2026
Hormuz crisis, so Hormuz's own baseline is a crisis baseline.

### Correction record

- An early version clipped `AvgTone` to ±10 (**57.82** on the bundled
  Iran/Hormuz data). A later linear ±100 version (**52.49**) squashed real
  tones into a ~0.46–0.59 band.
- The logistic tone curve, weakest-link routing and relevance filtering then
  gave **62.2**, which was still LOW, because Goldstein reads crisis-era talks
  as cooperative.
- With the conflict indicator and history-calibrated thresholds, the same
  bundled blockade snapshot scores **56.7 (90% range 53.2–59.6): HIGH**. Its
  event risk alone (52.0) is above the HIGH line, so the category does not
  depend on sentiment. Update any slides that cite 57.82, 52.49 or 62.2.

## Experimental forecast

An earlier experiment trained Logistic and Linear Regression on ~64 days of
engineered features. Neither beat its baseline (55.56% vs 46.15% accuracy;
1.32 vs 2.39 MAE), and the training series used a different formula from the
live score.

The live app (`ml_forecast.py`) therefore uses only methods that learn from
the series being forecast: persistence, EWMA and a one-lag linear
autoregression. Each is backtested walk-forward on every chokepoint's daily
history, scored with the same formula as the live score, and the
lowest-error method is deployed. Persistence is always a candidate, so a
model is only used if it beats it. AR(1) currently wins narrowly (MAE 4.70
vs 4.75 for EWMA and 5.47 for persistence). Until a route has the 8
observations AR(1) needs, the next-best method (EWMA) is used. The forecast appears after three live observations of a
route. It is labelled experimental and kept separate from the current-risk
score.

## Evidence tab

For each chokepoint, the **Evidence** tab lists the events with the largest
share of its mention-weighted event risk: CAMEO event type, actors, QuadClass,
Goldstein, tone, mentions and a source link. Below them are the headlines
behind the sentiment score. Together they show *why* a score is what it is.

## Validation: does the score track reality?

The **Validation** tab (and `validation.py`) runs three checks on the
bundled daily history, scored with the live formula. The window is only 20
days, so these results are indicative, and each comes with a p-value or a
sample size.

![Event study](docs/event_study.png)

1. **Event study (Strait of Hormuz).** Five vessel attacks between 3 and
   17 Aug 2026 are listed with sources in `data/incidents.csv`. On attack
   days plus one day for reporting, Hormuz averages **39.7**
   vs **36.1** on other days (**+3.6**,
   permutation p = 0.13). The rise comes mainly from the coverage
   anomaly (+11.2). Event risk alone barely moves
   (+0.6), because the whole window sits inside an
   ongoing crisis. Hormuz is above the other chokepoints' median on
   70% of days (mean rank 3.8 of 8). It usually
   ranks below Bab-el-Mandeb, where Yemen-related events carry an even higher
   conflict share.
2. **Market check (Brent).** Hormuz's daily score correlates with Brent's
   same-day absolute move at **r = 0.56** (p = 0.06,
   n = 14 trading days). With the *next* day's move the correlation is
   r = -0.01. The score moves with the market, but there's no
   evidence that it leads it. Brent: EIA daily spot prices via the
   datasets/oil-prices project (`data/brent_daily.csv`).
3. **Weight sensitivity.** With each weight at ×0.8 and ×1.2 (thresholds
   recalibrated each time), at least **94%** of chokepoint-days
   keep their category, daily rankings stay at **ρ ≥ 0.977**,
   and no score moves by more than 3.8 points. The sentiment
   weight, which the history can't test, is checked on the current route in
   the tab.

To strengthen these results, extend the history (`scripts/build_history.py
--download …`), add incidents to `data/incidents.csv`, and run
`python scripts/plot_validation.py` to redraw the chart.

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

**Risk vs transit time.** Each option also shows approximate one-way
transit days, computed along a hand-built sea-lane graph (`transit.py`: ports,
chokepoints and offshore waypoints) at 14 knots. That speed reproduces the
EIA's voyage times for Persian Gulf → Amsterdam-Rotterdam-Antwerp: ~19 days
via Suez and ~35 via the Cape. A scatter chart marks the **Pareto-efficient**
options, where nothing else is both lower-risk and faster. The
recommendation states the trade-off, e.g. "LOW risk, +16.2 days of transit".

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

**Defaults use India's published reserve position**, in days of crude demand:

| Preset | Days | Basis |
|---|---|---|
| India SPR, current fill (default) | ~6.1 | ISPRL held ~3.372 MMT, ~64% of 5.33 MMT capacity (Rajya Sabha reply, Mar 2026) |
| India SPR, full capacity | 9.5 | Visakhapatnam 1.33 + Mangaluru 1.5 + Padur 2.5 MMT ≈ 39 million barrels |
| SPR + oil companies' stocks | 74 | National storage incl. OMCs' 64.5 days (Ministry of Petroleum and Natural Gas) |

Days convert to barrels at India's ~4.93 mb/d of crude imports (June 2026,
Kpler). The release-rate limit is an assumption, not a published figure.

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

## Demo replay mode

The sidebar toggle **Replay a saved crisis day** loads the bundled snapshot
of 18 Aug 2026 (`data/replay/`). That was the day after a fatal strike on a
vessel at Hormuz. Every chokepoint has data that day, so the demo reliably
shows Persian Gulf → Europe via Suez as **HIGH (48.5)**, driven by
Bab-el-Mandeb. The Orchestrator then recommends a LOW-risk Cape option and
states its transit-time cost. None of this depends on venue Wi-Fi or on
the day's news. Replayed scores are never added to the trend history. Save
another day with `scripts/build_history.py --replay-date YYYY-MM-DD`.

## Alerts

`scripts/run_alerts.py` scores every route in `alerts.json` with the
dashboard's pipeline. It sends one message when any route's category
**rises** (LOW→MEDIUM/HIGH, MEDIUM→HIGH) since the last run. The first run
only records a baseline. `.github/workflows/alerts.yml` runs it hourly on
GitHub Actions and keeps state in the Actions cache.

Configure delivery with repository secrets (Settings → Secrets and
variables → Actions):

- **Telegram:** `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID`
- **Email:** `SMTP_HOST`, `SMTP_PORT`, `SMTP_USER`, `SMTP_PASSWORD`,
  `ALERT_EMAIL_TO`, `ALERT_EMAIL_FROM`

With no secrets it's a dry run that prints to the log. Locally:

```bash
python scripts/run_alerts.py --offline
```

## Files

| File | Purpose |
|---|---|
| `app.py` | Streamlit entry point: sidebar, data loading, route scoring, tab layout |
| `ui/` | One module per dashboard tab (`overview`, `twin`, `reserve`, `orchestrator`, `evidence`, `trend`, `validation`, `method`) plus the shared `RouteContext` |
| `live_gdelt.py` | Live GDELT fetching (HTTPS, retries, connectivity check), with cache and legacy-snapshot fallbacks |
| `risk_model.py` | Scoring formula, coverage anomaly, calibration, bootstrap intervals, driving-event evidence |
| `validation.py`, `ui/validation.py`, `scripts/plot_validation.py` | Event study, Brent comparison, weight sensitivity |
| `data/incidents.csv`, `data/brent_daily.csv` | Sourced Hormuz incidents; EIA Brent daily prices |
| `history_builder.py`, `scripts/build_history.py` | Build per-chokepoint daily history from GDELT 1.0 daily exports |
| `data/chokepoint_daily.csv` | Bundled daily history (1–20 Aug 2026) |
| `routes.py` | Chokepoint table (location radius, country codes, headline terms), route variants (incl. Cape diversions), alternative-origin lookup |
| `route_scoring.py` | Shared per-route scoring with per-snapshot caching of chokepoint filtering and anomalies |
| `digital_twin.py` | Geospatial network rendering and transparent what-if scenario calculation |
| `reserve_optimizer.py` | Linear-program strategic reserve drawdown (scipy/HiGHS) |
| `transit.py` | Sea-lane graph, transit days per origin × routing, Pareto front |
| `alerts.py`, `scripts/run_alerts.py`, `alerts.json` | Threshold alerts (Telegram/email) for watched routes |
| `data/replay/` | Saved crisis day for demo replay mode |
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
`tests/test_app.py` is an offline Streamlit smoke test: it loads the app on
the bundled snapshot and in replay mode and checks that every tab renders
without exceptions. Set `ENERGY_RISK_OFFLINE=1` to start the app with the
offline toggle on.

### Deploying to Streamlit Community Cloud

1. Push to GitHub, then go to share.streamlit.io → **Create app**.
2. Choose this repo, branch `main`, main file `app.py`, and Python 3.11
   under **Advanced settings**.
3. No secrets are needed: GDELT is public.

The local cache and route history live in `.gdelt_cache/`, which Community
Cloud clears whenever the app restarts.
