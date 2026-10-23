"""Supplementary read-only checks; run after review_data.py.

Exports complete raw site-day weather and positive-N management records for
descriptive plotting, plus exact pilot-control matching and thinning visit counts.
No training and no modification of original data or pilot script.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd

from review_data import ROOT, OUT, KEY, Y, load_sheet, scalar


def main():
    e = pd.read_csv(OUT / "observed_eu_day.csv", parse_dates=["Date"])
    wb = openpyxl.load_workbook(ROOT / "01_原始数据" / "natres.xlsx", read_only=True, data_only=True)
    a = load_sheet(wb, "MgtAmendments")
    w = load_sheet(wb, "WeatherDaily", ["SiteID", "Weather Date", "Temp Max degC", "Temp Min degC", "Precip mm/d", "Bad Value Flag"])
    treatments = load_sheet(wb, "Treatments")
    wb.close()
    spec = importlib.util.spec_from_file_location("pilot_readonly", ROOT / "scripts" / "pilot_feasibility.py")
    pilot = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pilot)
    a.Date = pd.to_datetime(a.Date, errors="coerce").dt.normalize()
    a["N"] = pd.to_numeric(a["Total N Amount kgN/ha"], errors="coerce")
    ne = a[a.N.gt(0)&a.Date.notna()].copy()
    ne.to_csv(OUT / "positive_N_management_records.csv", index=False, encoding="utf-8-sig", date_format="%Y-%m-%d")
    treatments[treatments.SiteID.isin(e.SiteID.unique())].to_csv(OUT / "N2O_site_treatment_descriptions.csv", index=False, encoding="utf-8-sig")
    w["Date"] = pd.to_datetime(w["Weather Date"], errors="coerce").dt.normalize()
    wc = ["Temp Max degC", "Temp Min degC", "Precip mm/d"]
    for c in wc:
        w[c] = pd.to_numeric(w[c], errors="coerce")
    ww = w.groupby(["SiteID","Date"])[wc].mean().reset_index()
    ww[ww.SiteID.isin(e.SiteID.unique())].to_csv(OUT / "weather_site_day_source_means.csv", index=False, encoding="utf-8-sig", date_format="%Y-%m-%d")

    # Actual number of distinct observations in the pilot's nominal k visits.
    e["yr"] = e.Date.dt.year
    grp = e.groupby(KEY[:2]+["yr"]).agg(n=("Date","size"), first=("Date","min"), last=("Date","max"))
    grp["span"] = (grp["last"]-grp["first"]).dt.days
    dense = grp[(grp.n>=60)&(grp.span>=150)].reset_index()
    rng = np.random.default_rng(0)
    counts=[]
    for r in dense.itertuples(index=False):
        for k in (6,10,15,20,30):
            for rep in range(20):
                idx=np.unique(np.r_[0,np.sort(rng.choice(r.n,k,replace=False)),r.n-1])
                counts.append((r.SiteID,r[1],r.yr,k,rep,len(idx)))
    visits=pd.DataFrame(counts,columns=["SiteID","Exp Unit ID","year","nominal_k","replicate","actual_unique_measurement_days"])
    visits.to_csv(OUT / "pilot_thinning_actual_visit_counts.csv",index=False,encoding="utf-8-sig")
    vr = visits.groupby("nominal_k")["actual_unique_measurement_days"].agg(["min","max","mean"])
    vr.to_csv(OUT / "pilot_thinning_visit_count_summary.csv",encoding="utf-8-sig")

    # Match the pilot's EF-eligible seasons and quantify unmatched periods.
    e["cropg"] = e.Crop.map(pilot.crop_group).astype("category").cat.codes
    ne["yr"] = ne.Date.dt.year
    ny = ne.groupby(KEY[:2]+["yr"]).N.sum()
    rows=[]
    for (s,eu,y),df in e.groupby(KEY[:2]+["yr"]):
        df=df.sort_values("Date")
        t=(df.Date-df.Date.min()).dt.days.to_numpy()
        if len(df)<15 or t.max()<120:
            continue
        integral=np.trapz(df[Y].to_numpy(),t)/1000
        rows.append((s,eu,y,integral,df.cropg.iloc[0],df.Date.min(),df.Date.max(),int(t.max()),len(df),float(df["Precip mm/d"].sum())))
    seasons=pd.DataFrame(rows,columns=["SiteID","Exp Unit ID","yr","cum_kgNha_observed_window","cropg","first","last","span_days","n_observed_days","pilot_Psum_measured_days_only"])
    seasons=seasons.set_index(KEY[:2]+["yr"]).join(ny.rename("N_input_in_calendar_year"),how="left").reset_index()
    seasons["pilot_assumed_zeroN"] = seasons.N_input_in_calendar_year.isna()
    seasons["pilot_N"] = seasons.N_input_in_calendar_year.fillna(0)
    weather_idx=ww.set_index(["SiteID","Date"])
    fullP=[]
    for r in seasons.itertuples(index=False):
        daily=weather_idx.loc[r.SiteID].reindex(pd.date_range(r.first,r.last))
        fullP.append((float(daily["Precip mm/d"].sum()),int(daily["Precip mm/d"].notna().sum())))
    seasons[["observed_window_Psum_available_weather_days","window_weather_precip_n_days"]]=pd.DataFrame(fullP,index=seasons.index)
    seasons.to_csv(OUT / "pilot_EF_season_eligibility.csv",index=False,encoding="utf-8-sig",date_format="%Y-%m-%d")
    pairs=[]
    for (s,y,crop),df in seasons.groupby(["SiteID","yr","cropg"]):
        controls=df[df.pilot_N==0]
        fertilized=df[df.pilot_N>0]
        if controls.empty or fertilized.empty:
            continue
        for f in fertilized.itertuples(index=False):
            identical=((controls["first"]==f.first)&(controls["last"]==f.last)).all()
            overlap_first=max([f.first]+controls["first"].tolist())
            overlap_last=min([f.last]+controls["last"].tolist())
            pairs.append((s,f[1],y,crop,len(controls),f.first,f.last,f.span_days,bool(identical),int((overlap_last-overlap_first).days),float(controls.cum_kgNha_observed_window.mean()),float((f.cum_kgNha_observed_window-controls.cum_kgNha_observed_window.mean())/f.pilot_N)))
    pairs=pd.DataFrame(pairs,columns=["SiteID","fertilized_EU","year","cropg","n_pilot_zeroN_controls","fert_first","fert_last","fert_span","all_control_windows_identical","common_overlap_days","control_mean_integral_kgNha","pilot_EF_fraction"])
    pairs.to_csv(OUT / "pilot_EF_pair_window_audit.csv",index=False,encoding="utf-8-sig",date_format="%Y-%m-%d")
    summary={"nominal_vs_actual_visits": vr.to_dict(orient="index"),"pilot_EF_pairs_reproduced":len(pairs),"EF_pairs_with_nonidentical_control_windows":int((~pairs.all_control_windows_identical).sum()),"EF_pair_fert_span_quantiles":pairs.fert_span.quantile([0,.1,.5,.9,1]).to_dict(),"pilot_zeroN_control_seasons_without_positive_N_event":int(seasons.pilot_assumed_zeroN.sum()),"paired_control_status_requires_manual_treatment_and_management_confirmation":True}
    # Quantify treatment fallback over-count: an EU with no event may borrow all
    # positive-N rows of every EU assigned the same Treatment ID.
    fallback=[]
    ev_eu={k:v for k,v in ne.groupby(KEY[:2])}
    ev_tr={k:v for k,v in ne.groupby(["SiteID","Treatment ID"])}
    for (s,eu),df in e.groupby(KEY[:2]):
        if (s,eu) in ev_eu:
            continue
        tr=df["Treatment ID"].iloc[0]
        ev=ev_tr.get((s,tr))
        if ev is None:
            continue
        perdate=ev.groupby("Date").agg(n_rows=("N","size"),n_source_EUs=("Exp Unit ID","nunique"),N_sum=("N","sum"),N_mean=("N","mean"))
        fallback.append({"SiteID":s,"Exp Unit ID":eu,"Treatment ID":tr,"n_borrowed_positive_N_rows":len(ev),"n_distinct_source_EUs":int(ev["Exp Unit ID"].nunique()),"n_dates_repeated_across_source_EUs":int(perdate.n_source_EUs.gt(1).sum()),"maximum_date_N_sum_to_row_mean_ratio":float((perdate.N_sum/perdate.N_mean).max())})
    fallback=pd.DataFrame(fallback)
    fallback.to_csv(OUT / "pilot_treatment_fallback_audit.csv",index=False,encoding="utf-8-sig")
    summary["treatment_fallback_EUs"]=len(fallback)
    summary["treatment_fallback_EUs_borrowing_multiple_source_EUs"]=int(fallback.n_distinct_source_EUs.gt(1).sum()) if len(fallback) else 0
    (OUT/"event_budget_review_summary.json").write_text(json.dumps(summary,indent=2,ensure_ascii=False,default=scalar),encoding="utf-8")
    print(json.dumps(summary,indent=2,ensure_ascii=False,default=scalar))


if __name__=="__main__":
    main()
