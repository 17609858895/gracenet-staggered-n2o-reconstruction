"""Recheck the exploratory correlation's scale and environment-fix invariance."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/cross_unit_design_20261017_r2'
cols=['SiteID','Exp Unit ID','Treatment ID','Date','N2O gN/ha/d','location_group']
d=pd.read_csv(ROOT/'results/pulse_feasibility_20261017/model_table.csv',usecols=cols,parse_dates=['Date'])
d=d[~d.SiteID.isin(['MNMOCC','MNMOFS'])].copy()
d['z']=np.sign(d['N2O gN/ha/d'])*np.log1p(abs(d['N2O gN/ha/d']))
d['n']=d.groupby(['SiteID','Date']).z.transform('size');d=d[d.n>=3].copy()
g=d.groupby(['SiteID','Date'])
d['loo']=(g.z.transform('sum')-d.z)/(d.n-1)
d['loo_raw']=(g['N2O gN/ha/d'].transform('sum')-d['N2O gN/ha/d'])/(d.n-1)
r=float(np.corrcoef(d.z,d.loo)[0,1])
old=json.loads((ROOT/'results/process_state_20261017/cross_plot_synchrony_summary.json').read_text())
assert abs(old['pooled_r_loo']-r)<1e-12
by=d.groupby('location_group').apply(lambda a:pd.Series(dict(raw_r=np.corrcoef(a['N2O gN/ha/d'],a.loo_raw)[0,1],signedlog_r=np.corrcoef(a.z,a.loo)[0,1])),include_groups=False)
by.to_csv(OUT/'exploratory_synchrony_scale_check.csv')
audit=dict(original_recomputed=True,rows=len(d),pooled_signedlog_r=r,
           pooled_raw_r=float(np.corrcoef(d['N2O gN/ha/d'],d.loo_raw)[0,1]),
           location_median_raw_r=float(by.raw_r.median()),offset_uses_unselected_target_labels=True)
(OUT/'exploratory_synchrony_check.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
changes=[]
for loc in [1,2]:
    for model in ['IndependentGP','JointGP']:
        a=json.loads((ROOT/f'results/cross_unit_design_20261017/outer_{loc}/{model}_parameters.json').read_text())
        b=json.loads((OUT/f'outer_{loc}/{model}_parameters.json').read_text())
        delta=max(abs(a[k]-b[k]) for k in a)
        assert delta==0
        changes.append(dict(location=loc,model=model,max_absolute_parameter_difference=delta))
(OUT/'environment_fix_verification.json').write_text(json.dumps(changes,indent=2),encoding='utf-8')
print(json.dumps(audit,indent=2))
