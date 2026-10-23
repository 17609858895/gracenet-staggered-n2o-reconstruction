"""Validate treatment-resolved candidate keys against the source ExperUnits tab."""
import json
import openpyxl
import pandas as pd
from review_data import ROOT, OUT, load_sheet


def main():
    wb=openpyxl.load_workbook(ROOT/"01_原始数据"/"natres.xlsx",read_only=True,data_only=True)
    x=load_sheet(wb,"ExperUnits")
    wb.close()
    x.to_csv(OUT/"ExperUnits_source.csv",index=False,encoding="utf-8-sig",date_format="%Y-%m-%d")
    c=pd.read_csv(OUT/"observed_treatment_day_candidate.csv",parse_dates=["Date"])
    key=["SiteID","Exp Unit ID","Treatment ID"]
    ck=c.groupby(key,dropna=False).agg(n_candidate_days=("Date","size"),first_observation=("Date","min"),last_observation=("Date","max")).reset_index()
    x["Start Date"]=pd.to_datetime(x["Start Date"],errors="coerce")
    x["End Date"]=pd.to_datetime(x["End Date"],errors="coerce")
    ck=ck.merge(x[key+["Start Date","End Date"]].assign(ExperUnits_exact_compound_key=True),on=key,how="left",validate="one_to_one")
    ck["ExperUnits_exact_compound_key"]=ck.ExperUnits_exact_compound_key.eq(True)
    dates_available=ck["Start Date"].notna()&ck["End Date"].notna()
    ck["observation_span_inside_metadata_dates"]=((ck.first_observation>=ck["Start Date"])&(ck.last_observation<=ck["End Date"])).astype("boolean").where(dates_available)
    ck.to_csv(OUT/"treatment_day_key_validation.csv",index=False,encoding="utf-8-sig",date_format="%Y-%m-%d")
    ck[~ck.ExperUnits_exact_compound_key].to_csv(OUT/"treatment_day_unmatched_ExperUnits_keys.csv",index=False,encoding="utf-8-sig",date_format="%Y-%m-%d")
    summary={"candidate_compound_keys":len(ck),"exact_keys_in_ExperUnits":int(ck.ExperUnits_exact_compound_key.sum()),"unmatched_keys":int((~ck.ExperUnits_exact_compound_key).sum()),"candidate_days_in_unmatched_keys":int(ck.loc[~ck.ExperUnits_exact_compound_key,"n_candidate_days"].sum()),"source_duplicate_compound_keys":int(x.duplicated(key).sum()),"source_nominal_EU_labels_mapped_to_multiple_treatments":int(x.groupby(key[:2])["Treatment ID"].nunique().gt(1).sum()),"matched_keys_with_both_metadata_dates":int((ck.ExperUnits_exact_compound_key&dates_available).sum()),"matched_keys_with_missing_start_date":int((ck.ExperUnits_exact_compound_key&ck["Start Date"].isna()).sum()),"matched_keys_with_missing_end_date":int((ck.ExperUnits_exact_compound_key&ck["End Date"].isna()).sum()),"matched_keys_outside_available_metadata_dates":int((ck.ExperUnits_exact_compound_key&~ck.observation_span_inside_metadata_dates).sum())}
    (OUT/"candidate_key_validation_summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    print(json.dumps(summary,indent=2))


if __name__=="__main__":
    main()
