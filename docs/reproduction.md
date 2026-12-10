# Reproducing the Low Carbon London analysis

Run the commands from the repository root with the Python environment in the [README](../README.md). Write new results to `work/` to keep the released report tables available for comparison. Several scripts read those tables to validate the event calendar and reproduce earlier stages of the analysis. The released figures and PDF can be read without data access.

## Inputs

- Obtain the CSV release of [UK Data Service SN 7857](https://doi.org/10.5255/UKDA-SN-7857-2) and save its ZIP as `data/raw/UKDA-7857-csv.zip`. The loader expects the two consumption tables, the dynamic tariff schedule and the two survey tables. Keep the original ZIP layout.
- For the regular-peak figure, obtain the 2012 and 2013 [NESO historic demand series](https://www.neso.energy/data-portal/historic-demand-data) and save the annual files as `data/raw/neso/2012.csv` and `data/raw/neso/2013.csv`.
- The tariff comparison uses £0.14228/kWh as the flat rate. Cost calculations cover energy charges. The code treats meter timestamps as the end of the half-hour in GMT, converts to London time for event windows and interpolates enclosed gaps of one or two readings.

## Prepare inputs and estimate bill savings

```bash
mkdir -p work/{cache,recent,contrastive,event,figures}
python scripts/prepare_ukds_inputs.py

python scripts/evaluate_ukds_annual_repricing_intervals.py > work/annual-repricing-intervals.json
python scripts/evaluate_ukds_simple_did_repricing.py > work/simple-did-repricing.json
python scripts/plot_ukds_annual_repricing.py \
  --plot work/figures/same-profile-tariff-boxplot.png \
  --comparison-plot work/figures/comparison-group-repricing.png \
  --dynamic-plot work/figures/dynamic-group-repricing.png
```

The preparation script recreates the monthly cost and survey tables and the feature blocks used in the report. It also exposes `--stage tables` and `--stage profiles` for separate runs.

## Rebuild event and feature inputs

```bash
python scripts/read_peak_profiles.py . work/cache
python scripts/evaluate_ukds_recent_week_cnn.py \
  --project . --cache work/cache --destination work/recent

python scripts/prepare_ukds_contrastive_validation.py \
  --prepared work/recent --cache work/cache --destination work/contrastive
python scripts/prepare_ukds_event_only.py \
  --previous work/contrastive/fold-inputs.npz --output work/event

python scripts/evaluate_ukds_six_profile_checks.py \
  --prepared work/event --cache work/cache --output work/profile-retrieval-forecast.json
```

The 2013 analyses use historical consumption through December 2012. The December 2012 forecasting check constructs its handcrafted profile only through 30 September and fits the day-type dictionary on each training fold.

## Effects, sensitivity and uplift

```bash
python scripts/evaluate_ukds_ate_outcomes.py \
  --fold-inputs work/recent/fold-inputs.npz --output work/ate-outcome-comparison.json
python scripts/evaluate_ukds_event_only_ate.py --prepared work/event --mode main
python scripts/evaluate_ukds_event_only_ate.py --prepared work/event --mode timing
python scripts/evaluate_ukds_ate_feature_sensitivity.py \
  --fold-inputs work/event/fold-inputs.npz --output work/ate-feature-sensitivity.json
python scripts/evaluate_ukds_ate_overlap.py --prepared work/event --output work/ate-overlap.json
python scripts/evaluate_ukds_reference_window_did.py \
  --fold-inputs work/recent/fold-inputs.npz --representation handcrafted \
  --output work/reference-window-did-handcrafted.json
python scripts/evaluate_ukds_aligned_reference_did.py --output work/aligned-reference-did.json
python scripts/evaluate_ukds_att_sensitivity.py --output work/att-sensitivity.json
python scripts/evaluate_ukds_date_placebo.py --event-only \
  --plot work/figures/event-only-date-placebo.png > work/event-only-date-placebo.json

python scripts/evaluate_ukds_uplift_widths.py --prepared work/event --validation-only \
  --output work/event/feature-validation-uplift.json
python scripts/evaluate_ukds_combined_feature_validation.py --prepared work/event \
  --output work/combined-feature-validation.json
python scripts/evaluate_ukds_report_uplift.py --prepared work/event --output work/report-uplift.json
python scripts/plot_ukds_report_uplift.py work/report-uplift.json work/figures
```

### Supplementary figures

```bash
python scripts/plot_ukds_report_regular_peaks.py --output work/figures/report-regular-peaks.png
python scripts/evaluate_ukds_cm_cnn_trajectory.py --project . \
  --data work/cm-inputs.npz --output work/cm-event-only-trajectory.json --event-only
```

For verification, we regenerated the input tables from the licensed CSV release and matched the report’s annual repricing, bill DiD and aligned quiet-hour DiD. We reran the uplift comparison and AIPW feature sensitivity on the original fold inputs. The boosted replays used XGBoost 3.2.0 with scikit-learn 1.3.0, and the causal-forest comparison used EconML 0.16.0.

The report uses a fixed calendar and a household-level bootstrap conditional on the fitted models. Library and hardware differences can change refitted neural weights and tree fits. The original scripts retain checks against the saved analysis outputs, including checks that may be sensitive to those differences. Earlier exploratory entry points are kept alongside the final analysis code.

## Build the PDF

The editable Markdown report and the matching typeset XeLaTeX source are both included. To reproduce the PDF layout, install XeLaTeX with the KOMA-Script packages and the Avenir Next fonts used by the report. The generated PDF is already included for other systems.

```bash
mkdir -p work/latex
(
  cd docs
  xelatex -interaction=nonstopmode -halt-on-error -output-directory=../work/latex london-tariff-report.tex
  xelatex -interaction=nonstopmode -halt-on-error -output-directory=../work/latex london-tariff-report.tex
)
cp work/latex/london-tariff-report.pdf output/pdf/london-tariff-report.pdf
```
