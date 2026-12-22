# Limits to probabilistic early warning of PM2.5 in Delhi

Code for the letter "Limits to probabilistic early warning of PM2.5 in Delhi" (Davut Ari, Bitlis Eren
University), prepared for Environmental Research Letters. It proposes a calibrated early-warning chain for the daily
city-mean PM2.5 of Delhi one to three days ahead: LightGBM quantile regression of log PM2.5 (LightGBM-log) for 19
quantiles, conformalised quantile regression with adaptive conformal tracking, warning levels selected on the
validation years and a Gaussian copula that joins the three lead days into forecasts of multi-day episodes. The
chain is compared with persistence, climatology, a quantile regression forest, a CNN-BiLSTM with attention, TiDE and
the published operational systems, and three limits of its warnings are tested: the learner, with eighteen hybrid
and fusion candidates screened on the validation years, the winner tested once (supplementary section S2); the
physics, with a box-model prior, VentBox-CQR, that learns a ventilation-normalised emission index, and with
back-trajectory footprints of upwind fires and emissions (supplementary section S1); and the meteorology, with the
same forecasts made with ERA5 and with archived IFS forecasts of the target day.

Every number, table and figure of the letter and its supplement is written by the scripts below from the result
files; nothing is typed by hand.

## Data

All inputs are public. They are not redistributed here; the fetch scripts download them.

| Input | Source | Script |
|---|---|---|
| Hourly station PM2.5, other pollutants and station meteorology, 37 Delhi stations | Central Pollution Control Board, compiled at https://www.kaggle.com/datasets/yug201/delhi-air-quality-cpcb-hourly-2010-2026 (download the station-year CSV files into `data/raw/delhi_cpcb`) | `src/build_panel.py` |
| Hourly ERA5 surface fields, four 0.25 degree cells over Delhi | Open-Meteo historical weather API | `src/fetch_era5_openmeteo.py` |
| Archived ECMWF IFS 0.25 degree forecasts at lead days 1 to 3, from March 2024 | Open-Meteo previous-runs API | `src/fetch_nwp_previous_runs.py` |
| MODIS collection 6.1 active fires, India | NASA FIRMS country files | `src/fetch_firms.py` |
| MODIS and VIIRS S-NPP active fires, India and Pakistan | NASA FIRMS country files, https://firms.modaps.eosdis.nasa.gov/data/country/ | `src/fetch_firms_country.py` |
| Hourly 100 m wind, precipitation and boundary-layer height of ERA5 and 100 m wind and precipitation of archived IFS forecasts on a 2 degree grid over 22-34 N and 68-88 E, October to February | Open-Meteo historical weather and previous-runs APIs | `src/fetch_wind_grid.py` |
| EDGAR v8.1 total PM2.5 emissions of 2022, 0.1 degree | EDGARv8.1 air pollutant website, https://edgar.jrc.ec.europa.eu/dataset_ap81 (file `v8.1_FT2022_AP_PM2.5_2022_TOTALS.zip` into `data/raw/edgar`) | read by `src/footprint.py` |

## Pipeline

Run every script from the repository root with `python -I`; paths are passed as arguments.

1. Build the inputs in `data/interim` with `build_panel.py`, `fetch_era5_openmeteo.py`, `blh_emulator.py` (fills
   the boundary-layer height missing from the ERA5 archive in January to June 2024 and derives it for the IFS
   forecasts), `build_daily.py`, `fetch_nwp_previous_runs.py`, `build_nwp_daily.py` and `fetch_firms.py`; the
   docstring of each script names its inputs and outputs.
2. Select the transform parameters for each lead time with CMA-ES on the validation years 2021 to 2023:
   `src/exp_tune.py <h> level 1 8 10` for h = 1, 2, 3, giving `results/tune/best_theta_h{h}_level_fire1.json`.
3. Rolling-origin main run, 2020 to September 2026: `src/exp_main.py level 1` for the tree learners and
   `src/exp_dl.py 1` for the networks, giving `results/main/raw_*.parquet`.
4. Calibration and scores: `src/analyze_main.py`, giving `metrics.csv`, `tests.csv` (VentBox-CQR against each
   learner), `etas.json`, `warning_levels.json` and the calibrated tables `cal_*.parquet` in `results/main`; then
   `src/tests_chain.py`, giving `tests_chain.csv`, the same tests with LightGBM-log, the learner of the chain, first.
5. Published evaluation windows: `src/compare_external.py`, with the published values in
   `literature/notes/benchmarks_external.csv`, each traced to the table and page of its source.
6. Loss under forecast meteorology: `src/diag_vpath.py` and `src/exp_vcal.py`.
7. Ablation, one seed: `src/exp_ablation.py`, giving `results/ablation`.
8. Tables and figures: `src/make_tables.py`, `src/fig_schematic.py`, `src/fig_data.py`, `src/fig_results.py`, written to
   `manuscript/tables` and `manuscript/figures`.
9. Run times on an idle machine: `src/time_one_year.py 2`.
10. Joint forecasts of the three lead days: `src/exp_episodes.py <learner> cqr_aci` for `log`, `vbox` and `qrf`,
    giving `results/episodes`.
11. Back-trajectory footprints, supplementary section S1: fetch the inputs with `src/fetch_wind_grid.py` and
    `src/fetch_firms_country.py`, build the features with `src/footprint.py build modis` and
    `src/footprint.py build viirs-snpp`, screen them on the validation years with
    `src/exp_footprint.py val log,log_fp` and `src/exp_footprint.py val log_fpv,log_fps`, select the variant with
    `src/select_footprint.py` and test it with `src/exp_footprint.py test log,log_fps`, giving
    `results/footprint_val` and `results/footprint_test`. The rules of each stage were written down before its run.
12. `src/exp_mondrian.py` checks a Mondrian variant of the calibration, by season or by forecast level, on the
    validation years, giving `results/mondrian` and `results/mondrian_level`; neither met its adoption rule, as the
    supplement reports.
13. Hybrid and fusion candidates, supplementary section S2: `src/smoke_refit.py base0,c7a,c7b,c8,c9,c10,c11,c12,c13,c14`
    refits LightGBM-log with seed 0 and with each refit candidate, `src/smoke_post.py c1,c2,c3,c4,c5,c6` post-processes
    the stored forecasts, `src/smoke_learners.py c15,c16,c17,c18,c19,c20` runs the new learners and the two mechanism
    checks, `src/smoke_score.py` scores the refits, `src/smoke_c1_tune.py` runs the optimisation layer of the passing
    candidate, `src/smoke_test_c1.py` tests the winner once and `src/smoke_table.py` writes table S7, giving
    `results/smoke`. Shared code is in `src/smoke_lib.py`. The rules of each stage were written down before its run.
14. Diagnostics: `src/diag_record_episode.py` (ventilation percentiles and fire detections of the record episode of
    November 2024, `results/main/record_episode.json`), `src/diag_winter_coverage.py` (coverage and severe-day
    probability of the chain by season, `results/main/seasonal_coverage.json`) and `src/time_c1.py` (run time of the
    combination of supplementary section S2, `results/smoke/timing_c1.json`).

## Frozen test, winter 2026-27

`protocol/frozen_test_winter_2026_27.md` fixes a test of the chain on forecasts issued from 23 December 2026 to 25
February 2027, scored once after 7 March 2027. The protocol is public since 21 December 2026, 20:45 UTC, at
https://github.com/davutari/delhi-pm25-frozen-test-protocol. The commit that adds the file here freezes the code:

- **Data:** `src/fetch_era5_openmeteo.py`, `src/revision/fetch_ifs_series.py`, `src/sprint/fetch_ifs_clean.py`,
  `src/sprint/fetch_openaq.py`, `src/sprint/fetch_openaq_more.py`, `src/sprint/build_city_ext.py`, `src/build_daily.py`.
- **Forecasts:** `src/exp_main.py`, `src/revision/build_ifs_clean_leads.py`, `src/revision/exp_clean.py`.
- **Scoring:** `src/analyze_main.py`, `src/revision/references.py`, `src/revision/warn_scores.py`,
  `src/revision/resample.py`, `src/revision/dm_robust.py`, `src/exp_episodes.py`.
- **Settings:** `etas.json`, `warning_levels.json` and `episodes/corr_log_cqr_aci.json` in `results/revision/hw`.
- **Models:** the fitted models of 2026 are too large for the repository; `protocol/models_2026_sha256.txt` holds their
  checksums. Fitted again with the settings of these scripts, the learner reproduced the stored forecasts bit for bit.

The scripts hold the date ranges of the letter, which end on 16 December 2026 at the latest. For the test these ranges
are extended to cover the window, and the models of 2026 also serve its target days in 2027. Apart from the scoring
script that section 7 of the protocol announces, any other change of the code is a deviation in the sense of its
section 6.

## Results included

The summaries behind the tables and figures are included, so the numbers of the letter can be checked without
rerunning the pipeline: `results/main` (scores of every learner, lead time, meteorology and period in `metrics.csv`,
Diebold-Mariano tests in `tests.csv`, the selected adaptive steps and warning levels, the published evaluation
windows in `external_windows.csv`, the analyses of the loss under forecast meteorology, and the diagnostics of the
record episode and of seasonal calibration), `results/ablation`,
the selected parameters in `results/tune`, the emulator skill in `results/blh_emulator.json`, the run times in
`results/timing_one_year.json`, the joint episode forecasts in `results/episodes` and the footprint screening and
test in `results/footprint_val` and `results/footprint_test`, the Mondrian calibration variants in
`results/mondrian` and `results/mondrian_level`, and the screen of hybrid and fusion candidates with the test of its
winner and the run time of the combination in `results/smoke`. The per-forecast outputs (`*.parquet`) are not included; the pipeline rewrites them.

## Environment

Python 3.10.4 with lightgbm 4.7.0, scikit-learn 1.7.2, quantile-forest 1.4.2, torch 2.14.1 (CPU), numpy 2.2.6,
pandas 2.3.3, cma 4.6.0 and optuna 5.0.0. All runs used the central processor of a laptop with an Intel Core i7-5700HQ processor,
eight logical cores and 16 GB of memory; its graphics processor was not used.
