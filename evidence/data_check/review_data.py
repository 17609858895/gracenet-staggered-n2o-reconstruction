"""Read-only audit and observed EU-day export for the 2026-10-17 review.

Run from any directory: python evidence/data_check/review_data.py
Raw workbook and pilot code are never modified. Worksheet iteration is read-only;
only selected columns are retained in memory. No fitted model is claimed here.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
XLSX = ROOT / "01_原始数据" / "natres.xlsx"
OUT = ROOT / "results" / "review_20261017"
EVIDENCE = ROOT / "evidence" / "data_check"
KEY = ["SiteID", "Exp Unit ID", "Date"]
Y = "N2O gN/ha/d"


def load_sheet(wb, name, keep=None):
    rows = wb[name].iter_rows(values_only=True)
    head = list(next(rows))
    inds = [i for i, c in enumerate(head) if c is not None and (keep is None or c in keep)]
    return pd.DataFrame.from_records((tuple(r[i] for i in inds) for r in rows), columns=[head[i] for i in inds])


def scalar(v):
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return float(v)
    if isinstance(v, (pd.Timestamp,)):
        return str(v)
    raise TypeError(type(v).__name__)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    wb = openpyxl.load_workbook(XLSX, read_only=True, data_only=True)
    summary = {"source_sha256": hashlib.sha256(XLSX.read_bytes()).hexdigest(),
               "workbook_dimensions": {s.title: [s.max_row - 1, s.max_column] for s in wb.worksheets}}
    g = load_sheet(wb, "MeasGHGFlux")
    print("Read MeasGHGFlux", len(g), flush=True)
    w = load_sheet(wb, "WeatherDaily")
    print("Read WeatherDaily", len(w), flush=True)
    fs = load_sheet(wb, "FieldSites")
    a = load_sheet(wb, "MgtAmendments")
    comments = load_sheet(wb, "AllCellComments")
    cites = load_sheet(wb, "Citations")
    phys = load_sheet(wb, "MeasSoilPhys", ["SiteID", "Exp Unit ID", "Date", "Upper cm", "Lower cm", "Bulk Density g/cm3", "Model if simulated "])
    wb.close()

    g["source_xlsx_row"] = np.arange(len(g)) + 2
    g["Date"] = pd.to_datetime(g["Date"], errors="coerce").dt.normalize()
    gnum = [Y, "N2O Interp=0 Obs=1", "CO2 gC/ha/d", "CO2 Interp=0 Obs=1", "CH4 gC/ha/d", "CH4 Interp=0 Obs=1", "Air Temp degC", "Soil Temp degC", "Soil Moisture % vol", "Soil Moisture Depth cm"]
    for c in gnum:
        g[c] = pd.to_numeric(g[c], errors="coerce")
    m = g[(g["N2O Interp=0 Obs=1"] == 1) & g[Y].notna()].copy()
    summary.update(raw_flux_rows=len(g), observed_N2O_rows=len(m), observed_missing_date=int(m.Date.isna().sum()), observed_missing_eu=int(m["Exp Unit ID"].isna().sum()))
    # Auxiliary gases must each satisfy their own observation flag.
    for gas, unit in [("CO2", "gC/ha/d"), ("CH4", "gC/ha/d")]:
        c, flag = f"{gas} {unit}", f"{gas} Interp=0 Obs=1"
        summary[f"N2Oobs_with_{gas}_nonobs_nonmissing"] = int((m[c].notna() & m[flag].ne(1)).sum())
        m.loc[m[flag].ne(1), c] = np.nan
    agg = {c: "mean" for c in [Y, "CO2 gC/ha/d", "CH4 gC/ha/d", "Air Temp degC", "Soil Temp degC", "Soil Moisture % vol", "Soil Moisture Depth cm"]}
    agg.update({"Treatment ID": "first", "Crop": "first", "Chamber Placement": "nunique", "source_xlsx_row": ["size", "min", "max"]})
    e = m.groupby(KEY, dropna=False).agg(agg)
    e.columns = [f"{x}_{y}" if x == "source_xlsx_row" else x for x, y in e.columns]
    e = e.reset_index().rename(columns={"Chamber Placement": "n_chamber_placements", "source_xlsx_row_size": "n_raw_N2O_observations", "source_xlsx_row_min": "source_row_first", "source_xlsx_row_max": "source_row_last"})
    variants = m.groupby(KEY)[["Treatment ID", "Crop", "Soil Moisture Depth cm"]].nunique()
    summary["EU_days_multiple_treatments"] = int(variants["Treatment ID"].gt(1).sum())
    summary["EU_days_multiple_crops"] = int(variants["Crop"].gt(1).sum())
    summary["EU_days_multiple_soil_moisture_depths"] = int(variants["Soil Moisture Depth cm"].gt(1).sum())
    variants.loc[variants.gt(1).any(axis=1)].to_csv(OUT / "EU_day_key_ambiguities.csv", encoding="utf-8-sig")

    wc = ["Temp Max degC", "Temp Min degC", "Precip mm/d"]
    w["Date"] = pd.to_datetime(w["Weather Date"], errors="coerce").dt.normalize()
    summary["weather_bad_value_flags"] = {str(k): int(v) for k, v in w["Bad Value Flag"].value_counts(dropna=False).items()}
    for c in wc:
        w[c] = pd.to_numeric(w[c], errors="coerce")
    summary["weather_sentinel_counts"] = {c: int(w[c].isin([-999, -9999, 9999]).sum()) for c in wc}
    summary["weather_negative_precip_rows"] = int(w["Precip mm/d"].lt(0).sum())
    summary["weather_duplicate_site_dates"] = int(w.duplicated(["SiteID", "Date"]).sum())
    badweather = w[w[wc].isin([-999, -9999, 9999]).any(axis=1) | w["Precip mm/d"].lt(0)]
    badweather.to_csv(OUT / "weather_values_requiring_review.csv", index=False, encoding="utf-8-sig")
    # Keep source day means. Export missingness; never interpolate a target.
    ww = w.groupby(["SiteID", "Date"])[wc].mean().reset_index()
    weather_parts = []
    for s, frame in ww.groupby("SiteID"):
        frame = frame.sort_values("Date").set_index("Date").asfreq("D")
        frame["SiteID"] = s
        p = frame["Precip mm/d"]
        frame["P7_partial"] = p.rolling(7, min_periods=1).sum()
        frame["P7"] = p.rolling(7, min_periods=7).sum()
        frame["P7_n_nonmissing_days"] = p.rolling(7, min_periods=1).count()
        frame["P7_past_only"] = p.shift(1).rolling(7, min_periods=7).sum()
        known = frame[wc[0]].notna() & frame[wc[1]].notna()
        ft = ((frame[wc[1]] < 0) & (frame[wc[0]] > 0)).astype(float).where(known)
        frame["FT14"] = ft.rolling(14, min_periods=14).sum()
        frame["FT14_partial"] = ft.rolling(14, min_periods=1).sum()
        frame["FT14_past_only"] = ft.shift(1).rolling(14, min_periods=14).sum()
        frame["Tmean"] = (frame[wc[0]] + frame[wc[1]]) / 2
        weather_parts.append(frame.reset_index())
    ww = pd.concat(weather_parts, ignore_index=True)
    e = e.merge(ww, on=["SiteID", "Date"], how="left", validate="many_to_one")
    static_cols = ["State/Province", "City", "Latitude decimal deg", "Longitude decimal deg", "Elevation m", "MAP mm", "MAT degC"]
    site = fs.groupby("SiteID")[static_cols].first().reset_index()
    e = e.merge(site, on="SiteID", how="left", validate="many_to_one")
    e["year"] = e.Date.dt.year
    e["day_of_year"] = e.Date.dt.dayofyear
    e["N2O_target_source"] = "observed_only_EU_day_arithmetic_mean"
    e["soil_moisture_quantity"] = "volumetric_water_content_percent_not_WFPS"
    e = e.sort_values(KEY).reset_index(drop=True)
    a["Date"] = pd.to_datetime(a.Date, errors="coerce").dt.normalize()
    a["N"] = pd.to_numeric(a["Total N Amount kgN/ha"], errors="coerce")
    ne = a[a.N.gt(0) & a.Date.notna()].copy()
    ev_eu = {k: v.sort_values("Date") for k,v in ne.groupby(KEY[:2])}
    ev_tr = {k: v.sort_values("Date") for k,v in ne.groupby(["SiteID", "Treatment ID"])}
    for c in ["days_since_N", "last_N", "N30", "N90", "N365"]:
        e[c] = np.nan
    e["N_event_match_rule"] = "no_positive_N_record_not_confirmed_zeroN"
    fallback_rows = 0
    fallback_eus = 0
    for (s, eu), ix in e.groupby(KEY[:2]).groups.items():
        ev = ev_eu.get((s,eu))
        rule = "exact_EU_positive_N_record"
        if ev is None:
            ev = ev_tr.get((s, e.loc[ix[0],"Treatment ID"]))
            rule = "treatment_fallback_requires_validation"
            if ev is not None:
                fallback_rows += len(ix)
                fallback_eus += 1
        if ev is None:
            continue
        e.loc[ix,"N_event_match_rule"] = rule
        for i in ix:
            previous = ev[ev.Date <= e.loc[i,"Date"]]
            if previous.empty:
                continue
            delta = (e.loc[i,"Date"] - previous.Date).dt.days
            e.loc[i,"days_since_N"] = delta.iloc[-1]
            e.loc[i,"last_N"] = previous.N.iloc[-1]
            for period in [30,90,365]:
                e.loc[i,f"N{period}"] = previous.loc[delta<=period,"N"].sum()
    summary["pilot_treatment_fallback_EU_days"] = fallback_rows
    summary["pilot_treatment_fallback_EUs"] = fallback_eus
    e.to_csv(OUT / "observed_eu_day.csv", index=False, encoding="utf-8-sig", date_format="%Y-%m-%d")
    try:
        e.to_parquet(OUT / "observed_eu_day.parquet", index=False)
        summary["parquet_saved"] = True
    except ImportError:
        summary["parquet_saved"] = False

    summary.update(n_EU_days=len(e), n_sites=int(e.SiteID.nunique()), n_EUs=int(e.groupby(KEY[:2]).ngroups), date_min=str(e.Date.min().date()), date_max=str(e.Date.max().date()), negative_EU_day_fluxes=int(e[Y].lt(0).sum()))
    eu_year = e.groupby(KEY[:2] + ["year"]).agg(n=("Date", "size"), first=("Date", "min"), last=("Date", "max"), raw_n=("n_raw_N2O_observations", "sum"))
    eu_year["span_days"] = (eu_year["last"] - eu_year["first"]).dt.days
    eu_year["span_fraction_of_calendar_year"] = eu_year.span_days / 365.25
    eu_year.to_csv(OUT / "observed_eu_year_coverage.csv", encoding="utf-8-sig")
    summary["EU_year_span_quantiles"] = eu_year.span_days.quantile([0, .1, .5, .9, 1]).to_dict()
    gaps = e.groupby(KEY[:2])["Date"].diff().dt.days
    summary["EU_measurement_gap_quantiles_days"] = gaps.quantile([0, .1, .5, .9, .99, 1]).to_dict()
    summary["EU_days_with_soil_moisture"] = int(e["Soil Moisture % vol"].notna().sum())
    summary["soil_moisture_value_range"] = [float(e["Soil Moisture % vol"].min()), float(e["Soil Moisture % vol"].max())]
    summary["soil_moisture_depth_values"] = {str(k): int(v) for k, v in m["Soil Moisture Depth cm"].value_counts(dropna=False).items()}
    for c in ["Bulk Density g/cm3"]:
        phys[c] = pd.to_numeric(phys[c], errors="coerce")
    summary["bulk_density_rows"] = int(phys["Bulk Density g/cm3"].notna().sum())
    summary["bulk_density_sites_with_N2O"] = sorted(set(phys.loc[phys["Bulk Density g/cm3"].notna(), "SiteID"]) & set(e.SiteID))
    summary["bulk_density_simulation_flag_values"] = {str(k): int(v) for k,v in phys["Model if simulated "].value_counts(dropna=False).items()}

    ey = e.groupby(KEY[:2] + ["year"])[Y]
    n = ey.transform("size")
    median = ey.transform("median")
    threshold = 3 * median.clip(lower=.5)
    hot = e[Y].ge(threshold) & e[Y].ge(5)
    q90 = ey.transform(lambda x: x.quantile(.9))
    ok = n.ge(20)
    top = e[Y].ge(q90) & ok
    positive = e[Y].clip(lower=0)
    summary["pilot_hot_reproduced"] = {"measured_day_fraction": float(hot.mean()), "share_of_unweighted_positive_measured_flux_sum": float(positive[hot].sum()/positive.sum()), "top90_share_of_unweighted_positive_measured_flux_sum": float(positive[top].sum()/positive[ok].sum()), "top90_actual_measured_day_fraction_due_to_ties": float(top.sum()/ok.sum()), "n_EU_years_ge20obs": int(e.loc[ok].groupby(KEY[:2]+["year"]).ngroups)}
    # Only a retrospective descriptor, explicitly segregated from model inputs.
    retros = e[KEY + [Y, "year"]].copy()
    retros["retrospective_EU_year_median"] = median
    retros["retrospective_hot_threshold"] = np.maximum(threshold, 5)
    retros["retrospective_hot"] = hot.astype(int)
    retros["retrospective_q90"] = q90
    retros["top_decile_in_EU_year_ge20obs"] = top.astype(int)
    retros.to_csv(OUT / "retrospective_descriptors_not_forecast_labels.csv", index=False, encoding="utf-8-sig", date_format="%Y-%m-%d")
    srows = []
    for s, sub in e.groupby("SiteID"):
        sel = e.SiteID.eq(s)
        ss = positive[sel].sum()
        srows.append({"SiteID": s, "n_EU_days": len(sub), "n_EUs": int(sub["Exp Unit ID"].nunique()), "positive_flux_sum_unweighted": float(ss), "retrospective_hot_day_fraction": float(hot[sel].mean()), "retrospective_hot_positive_flux_sum_share": float(positive[sel & hot].sum()/ss) if ss else np.nan, "median_flux": float(sub[Y].median()), "min_flux": float(sub[Y].min()), "share_at_min": float(np.isclose(sub[Y],sub[Y].min()).mean()), "weather_Tmax_coverage": float(sub[wc[0]].notna().mean()), "weather_precip_coverage": float(sub[wc[2]].notna().mean()), "soil_moisture_coverage": float(sub["Soil Moisture % vol"].notna().mean()), "latitude": sub["Latitude decimal deg"].iloc[0], "longitude": sub["Longitude decimal deg"].iloc[0], "state": sub["State/Province"].iloc[0]})
    pd.DataFrame(srows).to_csv(OUT / "observed_site_summary.csv", index=False, encoding="utf-8-sig")

    a["Date"] = pd.to_datetime(a.Date, errors="coerce").dt.normalize()
    a["N"] = pd.to_numeric(a["Total N Amount kgN/ha"], errors="coerce")
    ne = a[a.N.gt(0) & a.Date.notna()].copy()
    summary["N_event_raw_positive_rows"] = len(ne)
    summary["N_event_exact_duplicate_positive_rows"] = int(ne.duplicated().sum())
    summary["N_event_no_EU_rows"] = int(ne["Exp Unit ID"].isna().sum())
    summary["N_event_no_Treatment_rows"] = int(ne["Treatment ID"].isna().sum())
    both = ne.groupby(KEY[:2] + ["Date"]).size()
    summary["same_EU_date_multiple_N_records"] = int(both.gt(1).sum())
    summary["zeroN_requires_complete_management_record_not_absence"] = True

    # Inspect source comments/citations for the claimed Morris censoring mechanism.
    morris = m[m.SiteID.isin(["MNMOCC", "MNMOFS"])]
    summary["morris_raw_N2O_flag_counts"] = {str(k): int(v) for k,v in g.loc[g.SiteID.isin(["MNMOCC","MNMOFS"]),"N2O Interp=0 Obs=1"].value_counts(dropna=False).items()}
    for name, df in [("allcellcomments", comments), ("citations", cites)]:
        mask = df.astype(str).apply(lambda col: col.str.contains("MNMOCC|MNMOFS|9.12|detection|censor|quantification|Morris", case=False, regex=True)).any(axis=1)
        df.loc[mask].to_csv(OUT / f"morris_{name}_matches.csv", index=False, encoding="utf-8-sig")
        summary[f"morris_{name}_matches"] = int(mask.sum())
    morris.groupby(["SiteID", "N2O gN/ha/d"]).size().rename("n_raw_observations").to_csv(OUT / "morris_value_frequencies.csv", encoding="utf-8-sig")

    # Annual-EF eligibility is span >=120d, not full-year coverage.
    ef_eligible = eu_year[(eu_year.n >=15) & (eu_year.span_days >=120)]
    summary["pilot_EF_eligible_span_days_quantiles"] = ef_eligible.span_days.quantile([0,.1,.5,.9,1]).to_dict()
    summary["pilot_EF_eligible_n_EU_years"] = len(ef_eligible)
    summary["pilot_EF_eligible_fraction_span_lt300d"] = float(ef_eligible.span_days.lt(300).mean())
    summary["pilot_thinning_dense_EU_years"] = int(((eu_year.n>=60)&(eu_year.span_days>=150)).sum())
    with (OUT / "data_review_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False, default=scalar)
    print(json.dumps(summary, indent=2, ensure_ascii=False, default=scalar), flush=True)


if __name__ == "__main__":
    main()
