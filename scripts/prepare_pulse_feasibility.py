"""Prepare an observed, treatment-resolved table for pulse feasibility tests.

This is same-day reconstruction, not an advance forecast. No estimator is fitted.
Inputs are the read-only review exports created on 2026-10-17. Only the small
FieldSites worksheet is opened from the source workbook. IDs are retained for
grouping/provenance but excluded from the declared predictor list.

Run: python scripts/prepare_pulse_feasibility.py
"""
from __future__ import annotations

import hashlib
import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REVIEW = ROOT / "results" / "review_20261017"
OUT = ROOT / "results" / "pulse_feasibility_20261017"
KEY = ["SiteID", "Exp Unit ID", "Treatment ID"]
TARGET = "N2O gN/ha/d"
STATIC = ["Latitude decimal deg", "Longitude decimal deg", "Elevation m", "MAP mm", "MAT degC"]
WX = ["Temp Max degC", "Temp Min degC", "Precip mm/d"]
WINDOWS = (3, 7, 14, 30)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def crop_group(value) -> str:
    text = str(value).lower()
    for pattern, group in [("zea", "corn"), ("glycine", "soy"), ("tritic", "wheat"), ("hordeum", "barley"), ("pisum", "pea"), ("medicago", "alfalfa"), ("panicum", "perennial"), ("miscanthus", "perennial"), ("prairie", "perennial"), ("andropogon", "perennial"), ("range", "grass"), ("pasture", "grass"), ("fallow", "fallow"), ("sorghum", "sorghum")]:
        if pattern in text:
            return group
    return "other"


def static_table():
    wb = openpyxl.load_workbook(ROOT / "01_原始数据" / "natres.xlsx", read_only=True, data_only=True)
    iterator = wb["FieldSites"].iter_rows(values_only=True)
    header = next(iterator)
    fs = pd.DataFrame.from_records(iterator, columns=header)
    wb.close()
    for col in STATIC:
        fs[col] = pd.to_numeric(fs[col], errors="coerce").replace([-999, -9999], np.nan)
    # -1 is not globally treated as missing: it can be a legitimate coordinate.
    out = fs.groupby("SiteID")[STATIC + ["State/Province", "City"]].first().reset_index()
    distinct = fs.groupby("SiteID")[STATIC].nunique()
    return out, distinct.gt(1).sum().to_dict()


def weather_table():
    source = pd.read_csv(REVIEW / "weather_site_day_source_means.csv", parse_dates=["Date"])
    if source.duplicated(["SiteID", "Date"]).any():
        raise ValueError("Reviewed weather source has duplicate site-day rows")
    parts = []
    for site, frame in source.groupby("SiteID"):
        frame = frame.sort_values("Date").set_index("Date").asfreq("D")
        frame["SiteID"] = site
        for col in WX:
            frame[col] = pd.to_numeric(frame[col], errors="coerce").replace([-999, -9999, 9999], np.nan)
        frame.loc[frame["Precip mm/d"] < 0, "Precip mm/d"] = np.nan
        frame["Tmean"] = (frame[WX[0]] + frame[WX[1]]) / 2
        both_t = frame[WX[0]].notna() & frame[WX[1]].notna()
        freeze_crossing = ((frame[WX[1]] < 0) & (frame[WX[0]] > 0)).astype(float).where(both_t)
        for n in WINDOWS:
            frame[f"P{n}"] = frame[WX[2]].rolling(n, min_periods=n).sum()
            frame[f"T{n}"] = frame.Tmean.rolling(n, min_periods=n).mean()
            frame[f"FT{n}"] = freeze_crossing.rolling(n, min_periods=n).sum()
            frame[f"P{n}_n_available"] = frame[WX[2]].rolling(n, min_periods=1).count()
            frame[f"T{n}_n_available"] = frame.Tmean.rolling(n, min_periods=1).count()
        parts.append(frame.reset_index())
    return pd.concat(parts, ignore_index=True), len(source)


def nitrogen_features(table):
    raw = pd.read_csv(REVIEW / "positive_N_management_records.csv", parse_dates=["Date"])
    before = len(raw)
    raw = raw.drop_duplicates().copy()
    raw.Date = raw.Date.dt.normalize()
    raw["N"] = pd.to_numeric(raw["Total N Amount kgN/ha"], errors="coerce")
    raw = raw[raw.N.gt(0) & raw.Date.notna()].copy()
    daily = raw.groupby(KEY + ["Date"], dropna=False).agg(
        N_day=("N", "sum"), source_N_rows=("N", "size"),
        n_amendment_types=("Amend Type", "nunique"),
    ).reset_index().sort_values(KEY + ["Date"])
    daily.to_csv(OUT / "exact_key_N_daily_events.csv", index=False, encoding="utf-8-sig", date_format="%Y-%m-%d")
    event_lookup = {key: group for key, group in daily.groupby(KEY)}
    result = table.copy()
    numeric_cols = ["days_since_N", "last_N", "N30", "N90", "N365", "source_N_event_count", "source_N_distinct_dates", "last_N_source_rows"]
    for col in numeric_cols:
        result[col] = np.nan
    result["has_known_N_history"] = False
    result["N_history_status"] = "unknown_no_exact_compound_key_past_positive_N_record"
    matched_keys = 0
    for key, indices in result.groupby(KEY).groups.items():
        events = event_lookup.get(key)
        if events is None:
            continue
        matched_keys += 1
        # Prefix sums and searchsorted use only events at or before each row date.
        event_days = events.Date.to_numpy(dtype="datetime64[D]")
        query_days = result.loc[indices, "Date"].to_numpy(dtype="datetime64[D]")
        right = np.searchsorted(event_days, query_days, side="right")
        known = right > 0
        valid_indices = np.asarray(indices)[known]
        if not len(valid_indices):
            continue
        rr = right[known]
        query = query_days[known]
        amounts = events.N_day.to_numpy(dtype=float)
        source_count = events.source_N_rows.to_numpy(dtype=float)
        amount_prefix = np.r_[0., np.cumsum(amounts)]
        count_prefix = np.r_[0., np.cumsum(source_count)]
        result.loc[valid_indices, "days_since_N"] = (query - event_days[rr - 1]).astype("timedelta64[D]").astype(int)
        result.loc[valid_indices, "last_N"] = amounts[rr - 1]
        result.loc[valid_indices, "source_N_event_count"] = count_prefix[rr]
        result.loc[valid_indices, "source_N_distinct_dates"] = rr
        result.loc[valid_indices, "last_N_source_rows"] = source_count[rr - 1]
        for n in (30, 90, 365):
            # Exactly n calendar dates, t-(n-1) through t inclusive.
            left = np.searchsorted(event_days, query - np.timedelta64(n - 1, "D"), side="left")
            result.loc[valid_indices, f"N{n}"] = amount_prefix[rr] - amount_prefix[left]
        result.loc[valid_indices, "has_known_N_history"] = True
        result.loc[valid_indices, "N_history_status"] = "past_positive_N_record_exact_Site_EU_Treatment_only_not_complete_log"
    info = {
        "raw_positive_N_rows": before,
        "exact_duplicate_rows_removed": before - len(raw),
        "deduplicated_positive_N_rows": len(raw),
        "compound_key_day_N_events": len(daily),
        "compound_key_days_with_multiple_source_records": int(daily.source_N_rows.gt(1).sum()),
        "candidate_keys_with_any_exact_N_event": matched_keys,
        "model_rows_with_known_past_positive_N_record": int(result.has_known_N_history.sum()),
        "model_rows_without_known_past_positive_N_record": int((~result.has_known_N_history).sum()),
        "N_window_definition": "N30/N90/N365 cover exactly 30/90/365 calendar dates ending at t inclusive; unknown until an exact-key past positive-N record exists. This does not establish a complete N history.",
        "same_day_multiple_source_records": "Sum only within SiteID + Exp Unit ID + Treatment ID + Date after exact-row deduplication; source_N_rows is retained. No cross-EU or Treatment fallback.",
    }
    return result, info


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    candidate_path = REVIEW / "observed_treatment_day_candidate.csv"
    key_path = REVIEW / "treatment_day_key_validation.csv"
    data = pd.read_csv(candidate_path, parse_dates=["Date"])
    keys = pd.read_csv(key_path)
    keys = keys[keys.ExperUnits_exact_compound_key.eq(True)][KEY].drop_duplicates()
    before = len(data)
    data = data.merge(keys, on=KEY, how="inner", validate="many_to_one")
    if data.duplicated(KEY + ["Date"]).any():
        raise ValueError("Candidate model table is not unique at the compound-key-day level")
    data = data.sort_values(KEY + ["Date"]).reset_index(drop=True)
    static, static_ambiguities = static_table()
    data = data.merge(static, on="SiteID", how="left", validate="many_to_one")
    weather, weather_source_rows = weather_table()
    data = data.merge(weather, on=["SiteID", "Date"], how="left", validate="many_to_one")
    data, nitrogen_info = nitrogen_features(data)
    loc = pd.read_csv(ROOT / "results" / "pilot" / "site_location_clusters.csv")
    data = data.merge(loc.rename(columns={"location": "location_group"}), on="SiteID", how="left", validate="many_to_one")
    if data.location_group.isna().any():
        raise ValueError("Every diagnostic row must have the existing location mapping")
    data["year"] = data.Date.dt.year
    data["doy"] = data.Date.dt.dayofyear
    data["doy_sin"] = np.sin(2 * np.pi * (data.doy - 1) / 365.25)
    data["doy_cos"] = np.cos(2 * np.pi * (data.doy - 1) / 365.25)
    data["crop_group"] = data.Crop.map(crop_group)
    y = pd.to_numeric(data[TARGET], errors="raise").to_numpy(dtype=float)
    data["slog_y"] = np.sign(y) * np.log1p(np.abs(y))
    labels = []
    for threshold in (2, 5, 10):
        name = f"hot_ge_{threshold}"
        data[name] = (y >= threshold).astype("int8")
        labels.append(name)
    data["diagnostic_task"] = "same_day_reconstruction_weather_through_t_not_advance_forecast"
    data["table_status"] = "feasibility_diagnostic_not_final_training_data"
    # This whitelist is the training interface; never select all numeric columns.
    weather_features = WX + ["Tmean"] + [name for n in WINDOWS for name in (f"P{n}", f"T{n}", f"FT{n}")]
    nitrogen_features_list = ["days_since_N", "last_N", "N30", "N90", "N365", "has_known_N_history", "source_N_event_count"]
    feature_columns = STATIC + weather_features + ["doy_sin", "doy_cos", "crop_group"] + nitrogen_features_list
    data.to_csv(OUT / "model_table.csv", index=False, encoding="utf-8-sig", date_format="%Y-%m-%dT%H:%M:%S")
    data.to_parquet(OUT / "model_table.parquet", index=False)
    versions = {"python": platform.python_version(), "pandas": pd.__version__, "numpy": np.__version__, "openpyxl": openpyxl.__version__}
    info = {
        "created_at_UTC": datetime.now(timezone.utc).isoformat(),
        "user_date_timezone": "2026-10-17 Pacific/Auckland",
        "task": "diagnostic same-day reconstruction, not advance forecasting",
        "versions": versions,
        "input_candidate_rows": before,
        "excluded_rows_unmatched_ExperUnits_compound_key": before - len(data),
        "retained_rows": len(data),
        "retained_compound_keys": int(data.groupby(KEY).ngroups),
        "n_sites": int(data.SiteID.nunique()),
        "n_location_groups": int(data.location_group.nunique()),
        "feature_columns": feature_columns,
        "numeric_feature_columns": [c for c in feature_columns if c != "crop_group"],
        "categorical_feature_columns": ["crop_group"],
        "target_column": TARGET,
        "transformed_target_column": "slog_y",
        "classification_label_columns": labels,
        "group_column": "location_group",
        "identity_columns_excluded_from_predictors": KEY + ["Date", "location_group"],
        "other_target_and_provenance_columns_not_predictors": [c for c in data.columns if c not in feature_columns],
        "positive_label_prevalences": {c: float(data[c].mean()) for c in labels},
        "feature_missing_counts": {c: int(data[c].isna().sum()) for c in feature_columns},
        "static_multiple_nonmissing_values_by_field_number_of_sites": static_ambiguities,
        "weather_source_site_day_rows": weather_source_rows,
        "weather_rolling_definition": "Complete daily calendar reindex per site; rolling windows 3,7,14,30 have min_periods equal to window length and include current day. FT is an air-temperature crossing proxy Tmin<0<Tmax, with missing Tmin/Tmax retained as unknown.",
        "weather_quality_limit": "The reviewed site-day source averaged original same-site dates and did not preserve original Bad Value Flag/station/field IDs. Original audit found 1833 rows flagged -999 and 2083 duplicate site-days; their field/station semantics remain unverified. No observed target was interpolated. This table is diagnostic only.",
        "nitrogen": nitrogen_info,
        "location_definition": "Existing pilot single-linkage coordinate clusters at 50 km; reused without claiming independently verified research locations.",
        "remaining_limitations": ["835 matched compound keys are not proof of independent physical replicates.", "ExperUnits start/end dates are incomplete/inconsistent; this diagnostic does not drop observations by those dates.", "N logs can be incomplete; absence is unknown, not a zero-N control.", "All imputation, encoding, scaling, selection, threshold tuning and calibration must be fitted inside outer training groups.", "Fixed 2/5/10 g N ha^-1 d^-1 targets are prespecified absolute exceedance definitions, not proven agronomic hot-moment thresholds."],
        "input_sha256": {str(p.relative_to(ROOT)): sha256(p) for p in [candidate_path, key_path, REVIEW / "weather_site_day_source_means.csv", REVIEW / "positive_N_management_records.csv", ROOT / "results" / "pilot" / "site_location_clusters.csv"]},
        "output_sha256": {name: sha256(OUT / name) for name in ["model_table.csv", "model_table.parquet", "exact_key_N_daily_events.csv"]},
    }
    (OUT / "feature_preparation.json").write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({key: info[key] for key in ["retained_rows", "retained_compound_keys", "n_sites", "n_location_groups", "positive_label_prevalences", "nitrogen"]}, indent=2))


if __name__ == "__main__":
    main()
