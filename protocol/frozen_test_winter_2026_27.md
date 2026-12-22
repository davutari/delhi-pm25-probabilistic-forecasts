# Frozen test of the calibrated early-warning chain, winter 2026-27

Protocol of the out-of-sample test named in the Letter "Limits to probabilistic early warning of PM2.5 in Delhi".
Written and fixed on 19 December 2026. When it was fixed, no station data, forecast, reanalysis or fire data of
the issue or target days of the test window had been retrieved. The project's last retrievals were:

- station data from OpenAQ on 15 and 16 December 2026;
- CAMS forecasts on 15 to 17 December 2026.

These covered target days up to 15 December 2026, scored in supplementary section S2 of the Letter.

## 1. Purpose

The test has two aims:

1. To score once the warning chain of the Letter on days that played no part in its design, selection or analysis.
2. To test out of sample its central finding: for models trained on reanalysis, the forecast meteorology limits the
   continuous ranked probability score (CRPS).

## 2. What is frozen

Everything below is used exactly as in the Letter, with the code of the repository at the commit that adds this
file. Nothing is refitted, retuned or reselected.

### Learner

- LightGBM-log with 19 quantile levels tau_k = k/20.
- 600 trees of 15 leaves, learning rate 0.03, row and column subsampling 0.8.
- Quantiles averaged over seeds 0 and 1, sorted and exponentiated.
- The predictors of src/exp_main.py.
- The models of 2026, fitted on the target days of 2018 to 2025, serve for the whole window. Unlike the annual
  refit of Algorithm 1, there is no refit at the turn of the year. A mid-winter refit would mix the Kaggle
  compilation and the OpenAQ mirror of the station data.

### Calibration

- The CQR offsets of 2026, from the IFS-driven forecasts of 2025.
- ACI with eta = 0.01 at all three lead times, updated after each target day by equation (2) of the Letter.
- The chain runs from issue day 30 September 2026 onwards, so that the ACI offsets are carried through the autumn.
  Only the window below is scored.

### Warning rule

- Warn when P(C > c) >= p*_c,h.
- For 120 µg m-3: p* = 0.35, 0.30 and 0.35 at h = 1, 2 and 3.
- For 250 µg m-3: p* = 0.40, 0.30 and 0.40.
- These are the values of table S3, chosen on 2021 to 2023 with ERA5.

### Joint forecasts

- The Gaussian copula with the correlation matrix used for the 2026 forecasts with IFS.
- 1000 draws, seed 0.

### Inputs

- **Station data.** Hourly PM2.5 and the other pollutants and station meteorology of the CPCB stations of Delhi,
  processed by the rules of section 2.1:
  - at least 18 valid hours make a station-day;
  - at least 10 station-days make a city-day.
- **IFS forecasts.** Archived 0.25 degree forecasts of the ECMWF IFS from the Open-Meteo previous-runs API, with the
  issue-time rule of section 2.3: each hour takes the latest run initialised up to 06 UTC of day D, or for the
  afternoon hours the runs of D-1.
- **Boundary-layer height.** From the emulator of supplementary section S3.
- **Fires.** The median of the same day of year in 2017 to 2023, as for all target days after 2025 in the Letter.

## 3. Window

- Issue days D from 20 December 2026 to 25 February 2027, each forecasting D+1, D+2 and D+3. This makes 68 issue
  days and target days from 21 December 2026 to 28 February 2027.
- This file's SHA-256 was entered in the project's run ledger on 19 December 2026. A public time stamp is to follow
  before the first issue time, 18:30 UTC on 20 December 2026. If the public time stamp is later, the window opens
  with the first issue day after the date of the time stamp; nothing else changes.

## 4. Data retrieval

All inputs and observations of the window are retrieved in one pass after 7 March 2027, once ERA5 covers the
window. Station data come from the source that covers the larger share of station-hours of the window:

- the CPCB compilation used by the Letter, if it has been extended by then; or
- the OpenAQ mirror used in supplementary section S2.

The checksums of all retrieved files are recorded.

## 5. Scores and hypotheses

The primary score is the mean CRPS of equation (4), 19 quantiles, of the chain with IFS forecasts available at
issue, at each lead time.

### H1, the central finding

Hypothesis: ERA5 of the days D to D+h in place of the IFS forecasts lowers the mean CRPS of the chain two and three
days ahead. The models and calibration are frozen as above and the ACI offsets run separately for each meteorology.

- **Test.** One-sided Diebold-Mariano test on the daily loss differences, with a Bartlett-weighted variance at lag
  h+6 and the correction of Harvey et al (1997), as in the Letter. Holm adjustment over h = 2 and 3; level 0.05.
- **Estimate.** The relative change of the mean CRPS, with a 95% percentile interval from 2000 moving-block
  bootstrap resamples of issue days. Blocks are 7 days long; seed 0. One winter holds too few calendar months for
  the month resampling of the Letter.
- **Outcome.** Supported if both adjusted tests reject, partly supported if one does, not supported otherwise.

### H2, confirmation of skill

Hypothesis: the chain has a lower mean CRPS than persistence at each lead time.

- **Test.** One-sided Diebold-Mariano test as for H1, with Holm adjustment over the three leads.

### Descriptive scores

These are reported with the same bootstrap intervals and carry no hypothesis:

- **Probabilistic scores.** CRPS skill against dressed persistence and climatology, defined as in the Letter; the
  coverage of the central 80% and 90% intervals; the Brier score and its skill over climatology for 120 and
  250 µg m-3.
- **Warning scores.** Hits, misses and false alarms of the warnings at p*, with POD, FAR and CSI, and the
  warning frequency, beside those of persistence and of climatology at its validation level.
- **Run event.** Three consecutive days above 250 µg m-3 after the issue day: the observed count; the mean
  probability under independence and under the copula, and their ratio to the observed frequency; the Brier
  scores.

From 2018-19 to 2025-26, 21 December to 28 February held 4 to 23 severe days a winter, 7 to 9 in most winters. The severe-day and run
scores will therefore be uncertain, and no claim is attached to them.

## 6. Reporting

- All scores of section 5 are reported whatever their outcome. They go in an addendum to the repository and, while
  the Letter is under review or after publication, to the journal.
- A deviation from this protocol, such as a missing input, a changed data source or a failed run, is written down
  with its reason before any score of the window is computed.

## 7. Scripts

The repository at the commit that adds this file:

- **Data:** src/fetch_era5_openmeteo.py, src/sprint/fetch_ifs_clean.py, src/sprint/fetch_openaq.py and
  src/build_daily.py.
- **Forecasts:** src/exp_main.py, src/revision/build_ifs_clean_leads.py and src/revision/exp_clean.py.
- **Scoring:** src/analyze_main.py, src/revision/warn_scores.py, src/revision/resample.py,
  src/revision/dm_robust.py and src/exp_episodes.py.

A scoring script for the window, scoring only the scores of section 5, will be added before the data are
retrieved.
