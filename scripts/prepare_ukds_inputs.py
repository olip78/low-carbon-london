"""Rebuild local trial inputs from a licensed UKDS 7857 CSV archive."""
import argparse
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from build_ukds_daily_features import HALF_HOUR, interpolate_short_gaps, load_window


FLAT_RATE = 0.14228
START = pd.Timestamp("2013-01-01")
MID = pd.Timestamp("2013-07-01")
END = pd.Timestamp("2014-01-01")
PAD = 3 * HALF_HOUR
CENTRAL = {"Gas", "Oil", "No central heating", "Electric (including storage heaters)",
           "Solid fuel (for example wood, coal)", "Other central heating"}
WATER = {
    "Hot water storage tank with gas boiler - used for both central heating and hot water",
    "Gas boiler (without hot water storage tank) - used for both central heating and hot water ('combi' boiler)",
    "Hot water storage tank with electric immersion heater",
    "Hot water storage tank with gas boiler - used for hot water only",
    "Gas boiler (without hot water storage tank) - used for hot water only",
}


def table(archive, name):
    member, = [path for path in archive.namelist() if path.endswith(f"/data_tables/{name}.csv")]
    return member


def read_survey(archive):
    with archive.open(table(archive, "survey_answers")) as raw:
        answers = pd.read_csv(raw, dtype="string", keep_default_na=False).set_index("Household_id")
    answers = answers.apply(lambda column: column.str.strip()).replace("", pd.NA)
    repeats = answers.loc[answers.index.duplicated(keep=False)]
    if (repeats.groupby(level=0).nunique() > 1).any().any():
        raise ValueError("Conflicting non-empty answers for repeated survey IDs")
    answers = answers.groupby(level=0).first()
    with archive.open(table(archive, "survey_questions")) as raw:
        questions = pd.read_csv(raw, usecols=["Question_id", "Survey"])
    features = pd.DataFrame(index=answers.index)
    features["has_appliance_block"] = answers.loc[:, questions.loc[questions["Survey"].eq("appliance"), "Question_id"]].notna().any(axis=1)
    dwelling = answers[["Q235", "Q236", "Q237"]]
    features["dwelling_type"] = dwelling.bfill(axis=1).iloc[:, 0].where(dwelling.notna().sum(axis=1) == 1)
    features["central_heat_single_option"] = answers["Q246"].where(answers["Q246"].isin(CENTRAL))
    features["water_heating_single_option"] = answers["Q248"].where(answers["Q248"].isin(WATER))
    frequency = answers["Q234"]
    features["work_from_home_frequency"] = frequency.where(
        frequency.isin(["Never", "Occasionally", "Most/all weekdays", "About half the time"])
    )
    age = answers[[f"Q{i}" for i in range(222, 230)]]
    lower = age.apply(lambda col: pd.to_numeric(col.str.extract(r"^(\d+)", expand=False)))
    known = lower.notna().sum(axis=1)
    features["listed_known_ages"] = known.where(known > 0)
    features["listed_under18"] = lower.lt(18).sum(axis=1).where(known > 0)
    features["listed_age65plus"] = lower.ge(65).sum(axis=1).where(known > 0)
    return answers, features


def month_totals(archive, tariff):
    months, groups = [], []
    for group in ("D", "N"):
        member = table(archive, f"consumption_{group.lower()}")
        group_index = None
        for start, end in ((START, MID), (MID, END)):
            padded = pd.date_range(max(START, start - PAD) + HALF_HOUR, min(END, end + PAD), freq=HALF_HOUR)
            ids, readings = load_window(archive, member, padded)
            ids = pd.Index(ids, name="Household_id")
            if group_index is not None and not ids.equals(group_index):
                raise ValueError("Meter columns changed within the tariff group")
            group_index = ids
            window = (padded > start) & (padded <= end)
            observed = np.isfinite(readings[window])
            interpolate_short_gaps(readings)
            dates = padded[window]
            dynamic_rates = tariff.reindex(dates).to_numpy()
            if not np.isfinite(dynamic_rates).all():
                raise ValueError("Missing or invalid rates for a 2013 meter interval")
            rates = dynamic_rates if group == "D" else np.full(len(dates), FLAT_RATE)
            use = readings[window]
            keys = (dates - HALF_HOUR).strftime("%Y-%m")
            for month in keys.unique():
                selected = keys == month
                values = use[selected]
                valid = np.isfinite(values)
                expected = int(selected.sum())
                observed_count = observed[selected].sum(axis=0)
                usable_count = valid.sum(axis=0)
                energy = np.nansum(values, axis=0)
                cost = rates[selected] @ np.nan_to_num(values, nan=0.0)
                months.append(pd.DataFrame({
                    "group": group,
                    "month": month,
                    "expected_slots": expected,
                    "observed_slots": observed_count,
                    "interpolated_slots": usable_count - observed_count,
                    "missing_slots": expected - usable_count,
                    "missing_high_calendar_slots": (~valid[dynamic_rates[selected] == 0.672]).sum(axis=0),
                    "kwh_available": np.where(usable_count > 0, energy, np.nan),
                    "cost_gbp_available": np.where(usable_count > 0, cost, np.nan),
                    "cost_gbp_complete": np.where(usable_count == expected, cost, np.nan),
                    "flat_cost_same_profile_gbp_complete": np.where(usable_count == expected, FLAT_RATE * energy, np.nan),
                }, index=ids))
            del readings, use, observed, values
        groups.append(pd.DataFrame({"group": group}, index=group_index))
    return pd.concat(months).sort_index(), pd.concat(groups, verify_integrity=True).sort_index()


def build_tables(project):
    destination = project / "data/processed/ukds-7857"
    destination.mkdir(parents=True, exist_ok=True)
    with ZipFile(project / "data/raw/UKDA-7857-csv.zip") as archive:
        with archive.open(table(archive, "tariff_d")) as raw:
            tariff = pd.read_csv(raw, parse_dates=["GMT"]).rename(columns={"GMT": "gmt_end"})
        answers, survey_features = read_survey(archive)
        monthly, groups = month_totals(archive, tariff.set_index("gmt_end")["Price"])
    homes = groups.join(survey_features, validate="one_to_one")
    homes["has_appliance_block"] = homes["has_appliance_block"].eq(True)
    homes.to_csv(destination / "households.csv")
    monthly.to_parquet(destination / "household_month.parquet")
    answers.to_parquet(destination / "survey_answers_by_code.parquet")
    tariff.to_csv(destination / "tariff_intervals.csv", index=False)


def build_profiles(project):
    from build_ukds_daily_features import END as BASE_END
    from build_ukds_daily_features import START as BASE_START
    from build_ukds_daily_features import build_features, iter_household_profiles
    from build_ukds_weekly_flexibility import summarize
    from evaluate_ukds_day_types import encode, fit_dictionary, load_day_shapes
    from evaluate_ukds_harmonics import feature_frame as harmonics
    from evaluate_ukds_hourly_profiles import hourly_features
    from evaluate_ukds_weekend_ratios import feature_frame as ratios
    from evaluate_ukds_weekly_stability import feature_frame as stability
    from threadpoolctl import threadpool_limits

    destination = project / "data/processed/ukds-7857"
    build_features(project, 0.1).to_csv(destination / "baseline_daily_features.csv", float_format="%.10g")
    flexibility = [summarize(*group) for group in iter_household_profiles(project, BASE_START, BASE_END)]
    pd.concat(flexibility, verify_integrity=True).sort_index().to_parquet(
        destination / "baseline_weekly_flexibility.parquet",
    )
    for suffix, compute in (("hourly_features", hourly_features), ("weekend_weekday_ratios", ratios),
                            ("weekly_stability", stability), ("harmonics", harmonics)):
        compute(project).to_parquet(destination / f"baseline_{suffix}.parquet")
        print(f"Built {suffix}.", flush=True)
    ids, shapes, weekend = load_day_shapes(project)
    with threadpool_limits(limits=2):
        model = fit_dictionary(shapes, np.arange(len(ids)))
        features, _, _ = encode(model, shapes, weekend, ids)
    features.sort_index().to_parquet(destination / "baseline_day_types.parquet")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--stage", choices=("tables", "profiles", "all"), default="all")
    args = parser.parse_args()
    if args.stage in ("tables", "all"):
        build_tables(args.project)
        print("Built local tariff, survey and monthly consumption tables.", flush=True)
    if args.stage in ("profiles", "all"):
        build_profiles(args.project)
