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

The scripts below write the tables and figures of the letter and its supplement from the result files; the numbers in
the text come from the same files.

## Layout

- `src`: the inputs, the learners, their calibration and the main run, with ERA5 and with IFS forecasts that include
  runs disseminated up to 6 h after the issue; the footprints and the screen of hybrid candidates. `common.py`,
  `experiment.py` and `figstyle.py` hold shared code. `exp_day1.py`, `exp_day2.py`, `quick_daily_summary.py` and
  `quicklook_h.py` are early looks at the data and the first variants; no table or figure uses their output.
- `src/revision`: the scores of the letter, with the IFS runs available at the issue time, 18:30 UTC, in
  `results/revision/hw`, and the other choices of runs beside it.
- `src/revision2`: the further analyses of the letter and the supplement, and the final tables and figures.
- `src/sprint`: the hybrid with CAMS forecasts of supplementary section S2 and the station record from OpenAQ.

The folders keep their working names because the frozen test below refers to them.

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
| ECMWF IFS 0.25 degree forecasts as the plain and the previous-day series, from which the runs available at issue are taken | Open-Meteo previous-runs API | `src/revision/fetch_ifs_series.py`, `src/sprint/fetch_ifs_clean.py` |
| 100 m wind and precipitation of the IFS runs available at issue, same 2 degree grid | Open-Meteo previous-runs API | `src/sprint/fetch_wind_grid_clean.py` |
| CAMS global forecasts of PM2.5, 00 UTC runs | Copernicus Atmosphere Data Store, with an account and the accepted licence | `src/sprint/fetch_cams.py` |
| Hourly data of the 37 stations after September 2026 | OpenAQ v3, with an account | `src/sprint/fetch_openaq.py`, `src/sprint/fetch_openaq_more.py` |
| Rules of the national air quality index | Central Pollution Control Board, *National Air Quality Index*, CUPS/82/2014-15; save the PDF under the path given in the script, which stores its checksum | `src/revision2/aqi_reconstruct.py` |

## Pipeline

Run every script from the repository root with `python -I`; paths are passed as arguments. Steps 1 to 14 are the main
run, steps 15 to 20 the scores and analyses of the letter with the IFS runs available at issue, and step 21 writes the
tables and figures.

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
8. Tables and figures of the main run: `src/make_tables.py` and `src/fig_results.py`, written to `manuscript/tables` and
   `manuscript/figures`; step 21 replaces those that the letter shows with the runs available at issue.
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
15. IFS runs available at issue: `src/revision/fetch_ifs_series.py`, `src/revision/check_run_provenance.py`, which finds
    the run behind every hour of the series (`results/revision/run_provenance.json`), and
    `src/revision/build_ifs_clean_leads.py`.
16. Forecasts with these inputs: `src/revision/exp_clean.py` for the tree learners and `src/revision/exp_clean_dl.py`
    for the networks. They refit the learners on the same training data and write four settings to `results/revision`:
    `hw`, the setting of the letter; `cons`, only runs of the day before the issue; `hw_era5d`, as `hw` with ERA5 on
    the issue day; `la_era5d`, ERA5 on the issue day and, for the later days, runs disseminated up to 6 h after the issue.
17. Scores: `src/analyze_main.py results/revision/<setting>` for each setting. For `results/revision/hw` also
    - `src/revision/references.py results/revision/hw`: climatology, persistence and dressed persistence;
    - `src/revision/warn_scores.py` and `src/revision/dm_robust.py`, both with the arguments `results/revision/hw
      first=results/main cons=results/revision/cons hw_era5d=results/revision/hw_era5d
      la_era5d=results/revision/la_era5d`: warnings, paired contrasts and their dependence on the lag of the test;
    - `src/exp_episodes.py <learner> cqr_aci results/revision/hw` for `log`, `vbox` and `qrf`: multi-day episodes;
    - `src/diag_vpath.py results/revision/hw` and `src/exp_vcal.py results/revision/hw`: loss under forecast meteorology;
    - `src/revision/exp_clean_ablation.py hw` and `src/revision/fire_retest.py hw`: ablation;
    - `src/revision/exp_clean_c1.py hw`: test of the winner of the screen of step 13;
    - `src/revision/extra_checks.py results/revision/hw`, `src/revision/misc_checks.py results/revision/hw` and
      `src/revision/numbers_sheet.py`: performance diagram, episodes, ventilation, fire data, network, and one sheet of
      the scores.
18. Hybrid with CAMS forecasts, supplementary section S2, in `results/sprint`: `src/sprint/build_cams_daily.py`,
    `src/sprint/footprint_clean.py`, `src/sprint/check_openaq_overlap.py` and `src/sprint/build_city_ext.py` build the
    inputs, `src/sprint/exp_cams.py val log,log_cams,log_camsr` and `src/sprint/exp_cams.py val log_camsr_fp` screen the
    variants on the validation years, `src/sprint/exp_cams.py confirm log,log_camsr_fp` issues the forecasts of the
    winner and `src/sprint/analyse_confirm.py log_camsr_fp` scores them.
19. Delay of the station feed, table S11, in `results/revision2/latency`, with the scripts of `src/revision2` in this order:
    `rev25_inputs.py`, `rev25_refit.py harness <models>`, `rev25_harness.py`, `rev25_refit.py variants <models>`,
    `rev25_score.py`, `rev25_aware.py fit <lead>` for the leads 1 to 3, `rev25_aware.py score` and `rev25_table.py`, where
    `<models>` is `results/revision2/latency/models`.
20. Further analyses, from the stored forecasts, in `results/revision2`; every script writes one file of the same or a
    similar name to `contrasts/parts` or `details/parts`:

    | Scripts of `src/revision2` | Content |
    |---|---|
    | `mf_harness.py`, `sf_harness.py` | the code of this folder reproduces the stored scores of step 17 |
    | `mf_ordering.py`, `mf_cams.py`, `sf_t11_hybrid_warnings.py` | meteorology against learners and hybrids, CRPS and warnings |
    | `mf_intervals.py` | intervals of the severe-day scores and of the episodes under other resampling schemes |
    | `mf_levels.py`, `mf_rev11.py` | warning levels, warning frequency and the counts at the three-day lead |
    | `mf_onsets.py`, `sf_t6_record.py` | first days of severe runs; persistence in the record episode of November 2024 |
    | `sf_t1_tuned_persistence.py` | persistence with a threshold chosen on the validation years |
    | `sf_t2_copulas.py`, `sf_t3_runs.py` | three consecutive severe days: copulas, rescaled marginals, sampling error |
    | `sf_t4_by_year.py`, `sf_t10_season.py` | calibration by test year; severe-day warnings by season |
    | `sf_t5_screen.py` | screen of the station values, by the rules of `details/t5_screen_protocol.txt` |
    | `sf_t7_details.py`, `sf_t8_inputs.py`, `sf_t9_blh.py`, `slope_v1.py` | test sample, runs and missing inputs, boundary-layer emulator, slope on ventilation |
    | `aqi_reconstruct.py` | national air quality index from the station records |

    `mf_core.py`, `mf_warn.py`, `mf_contrasts.py`, `sf_lib.py`, `sf_episodes.py` and `rev25_lib.py` hold shared code.
21. Tables and figures of the letter, in this order of the scripts where a row names several:

    | Item | Script |
    |---|---|
    | Figure 1 | `src/fig_schematic.py results/revision/hw` |
    | Figure 2 | `src/fig_data.py` |
    | Tables 1, S1, S3, S4, S5 and S9 | `src/revision/make_tables_rev.py results/revision/hw manuscript/tables 1`, `src/revision2/tables_r2.py` |
    | Table S8 | `src/revision/make_tables_rev.py`, as above |
    | Table S2 | `src/make_tables.py` |
    | Table S6 | `src/make_tables.py`, `src/revision2/captions_r2.py` |
    | Table S7 | `src/smoke_table.py`, `src/revision2/captions_r2.py`, `src/revision2/tables_r2.py` |
    | Table S10 | `src/revision2/aqi_reconstruct.py`, `src/revision2/captions_r2.py` |
    | Table S11 | `src/revision2/rev25_table.py` |
    | Table S12 | `src/revision2/sf_t10_season.py` |
    | Figures 3, 6 and S1 | `src/revision/fig_revision.py`, after the tables |
    | Figure 4 | `src/revision/fig_calibration.py results/revision/hw` |
    | Figure 5 | `src/revision2/sf_fig4_case_r2.py` |
    | Figure 7 | `src/revision2/fig_performance_r2.py` |

    `src/make_tables.py` comes first, because `src/revision/make_tables_rev.py` replaces some of its tables, and
    `src/revision2/captions_r2.py` before `src/revision2/tables_r2.py`.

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
winner and the run time of the combination in `results/smoke`.

The scores of the letter are in `results/revision/hw`: `metrics.csv` and `tests.csv` as above, `references.csv` (skill
against climatology and persistence), `warn_scores.csv` (warnings), `contrasts.csv` and `dm_robust.csv` (paired
contrasts), `brier_decomposition.csv`, `calibration_stats.json` (figure 4), `tradeoff.csv` (figure 7), `episodes`,
`joint_episodes.json`, `ablation` and the checks of step 17; `cons`, `hw_era5d` and `la_era5d` hold the scores of the other
settings. `results/revision2` holds the parts of steps 19 and 20 and `results/sprint` the scores of step 18. In the names of
the contrasts, `first` is the main run in `results/main`.

Two specifications written down before their runs are copied byte for byte, with labels of the project notes:
`results/revision2/details/t5_screen_protocol.txt` and `results/revision2/latency/aware_spec.txt`. The checksum in the second is that
of `rev25_aware.py` before its title, usage lines and one stored label were put in plain words for this repository; the
specification in it is unchanged.

The per-forecast outputs (`*.parquet`) are not included; the pipeline rewrites them.

## Environment

Python 3.10.4 with lightgbm 4.7.0, scikit-learn 1.7.2, quantile-forest 1.4.2, torch 2.14.1 (CPU), numpy 2.2.6,
pandas 2.3.3, cma 4.6.0 and optuna 5.0.0; `requirements.txt` lists every package. All runs used the central processor of a laptop with an Intel Core i7-5700HQ processor,
eight logical cores and 16 GB of memory; its graphics processor was not used.
