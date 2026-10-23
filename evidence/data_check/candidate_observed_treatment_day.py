"""Observed treatment-resolved daily target candidate; no feature fitting.

Run after review_data.py. This separates different Treatment IDs that the pilot
averaged under reused EU identifiers. It is a candidate resolution requiring
ExperUnits/Treatments/management-key validation, not verified physical replicates.
"""
import json
from pathlib import Path
import numpy as np
import openpyxl
import pandas as pd

from review_data import ROOT, OUT, Y, load_sheet


def main():
    wb=openpyxl.load_workbook(ROOT/"01_原始数据"/"natres.xlsx",read_only=True,data_only=True)
    keep=["SiteID","Exp Unit ID","Treatment ID","Date","Crop","Chamber Placement",Y,"N2O Interp=0 Obs=1","Soil Temp degC","Soil Moisture % vol","Soil Moisture Depth cm"]
    g=load_sheet(wb,"MeasGHGFlux",keep)
    wb.close()
    g["source_xlsx_row"]=np.arange(len(g))+2
    for c in [Y,"N2O Interp=0 Obs=1","Soil Temp degC","Soil Moisture % vol","Soil Moisture Depth cm"]:
        g[c]=pd.to_numeric(g[c],errors="coerce")
    g["source_datetime"]=pd.to_datetime(g.Date,errors="coerce")
    g["Date"]=g.source_datetime.dt.normalize()
    m=g[g["N2O Interp=0 Obs=1"].eq(1)&g[Y].notna()].copy()
    key=["SiteID","Exp Unit ID","Treatment ID","Date"]
    e=m.groupby(key,dropna=False).agg(N2O_observed_mean=(Y,"mean"),N2O_observed_min=(Y,"min"),N2O_observed_max=(Y,"max"),n_raw_N2O_observations=(Y,"size"),Crop=("Crop","first"),n_crop_values=("Crop","nunique"),n_chamber_placements=("Chamber Placement","nunique"),n_soil_moisture_depths=("Soil Moisture Depth cm","nunique"),soil_moisture_percent_volume=("Soil Moisture % vol","mean"),soil_moisture_depth_cm=("Soil Moisture Depth cm","mean"),soil_temp_degC=("Soil Temp degC","mean"),source_row_first=("source_xlsx_row","min"),source_row_last=("source_xlsx_row","max"),source_time_first=("source_datetime","min"),source_time_last=("source_datetime","max")).reset_index().rename(columns={"N2O_observed_mean":Y})
    crop_values=m.groupby(key,dropna=False).Crop.agg(lambda s:" | ".join(sorted(set(s.dropna().astype(str)))))
    e=e.merge(crop_values.rename("crop_values_in_source").reset_index(),on=key,how="left",validate="one_to_one")
    e["target_source"]="observed_N2O_flag1_only_arithmetic_mean"
    e["analysis_unit_status"]="treatment_resolved_candidate_pending_ExperUnits_validation"
    e.to_csv(OUT/"observed_treatment_day_candidate.csv",index=False,encoding="utf-8-sig",date_format="%Y-%m-%dT%H:%M:%S")
    e.to_parquet(OUT/"observed_treatment_day_candidate.parquet",index=False)
    summary={"observed_raw_N2O_rows":len(m),"candidate_treatment_days":len(e),"sites":int(e.SiteID.nunique()),"nominal_EU_ids":int(e.groupby(["SiteID","Exp Unit ID"]).ngroups),"candidate_site_EU_treatment_keys":int(e.groupby(key[:3],dropna=False).ngroups),"candidate_rows_missing_treatment":int(e["Treatment ID"].isna().sum()),"candidate_treatment_days_multiple_Crop_values":int(e.n_crop_values.gt(1).sum()),"candidate_treatment_days_multiple_moisture_depths":int(e.n_soil_moisture_depths.gt(1).sum()),"source_row_counts_preserved":int(e.n_raw_N2O_observations.sum())==len(m)}
    (OUT/"treatment_day_candidate_summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    e[e.n_crop_values.gt(1)].to_csv(OUT/"treatment_day_candidate_crop_ambiguities.csv",index=False,encoding="utf-8-sig",date_format="%Y-%m-%d")
    print(json.dumps(summary,indent=2))


if __name__=="__main__":
    main()
