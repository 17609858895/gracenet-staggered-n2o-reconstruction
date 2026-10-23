"""Independent budget arithmetic, export metadata and source-summary packaging."""
from pathlib import Path
import os,json,hashlib,zipfile
os.environ['MKL_THREADING_LAYER']='SEQUENTIAL'
import numpy as np
import pandas as pd
from PIL import Image
import fitz
ROOT=Path(__file__).resolve().parents[1]
R=ROOT/'results/cross_unit_design_20261017_r2'
F=ROOT/'figures/cross_unit_design_20261017/Fig04_Cross_unit_design'

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    d=pd.read_parquet(R/'data.parquet');w={};reference={}
    for unit,g in d.groupby('unit'):
        g=g.sort_values('Date');t=(g.Date-g.Date.min()).dt.days.to_numpy();dt=np.diff(t);a=np.zeros(len(g));a[:-1]+=dt/2;a[1:]+=dt/2
        w.update(zip(g.row_id,a));reference[unit]=float(a@g['N2O gN/ha/d'].to_numpy())
    truth=d.set_index('row_id')['N2O gN/ha/d'];reports=[]
    for loc in sorted(d.location_group.unique()):
        dest=R/f'outer_{loc}';q=pd.read_parquet(dest/'query_predictions.parquet');r=pd.read_parquet(dest/'runs.parquet')
        assert np.array_equal(q.observed.to_numpy(),truth.loc[q.row_id].to_numpy())
        assert np.allclose(q.pred_raw,np.sign(q.pred_slog)*np.expm1(abs(q.pred_slog)))
        q['weighted_difference']=q.row_id.map(w)*(q.pred_raw-q.observed)
        keys=['unit','rep','schedule','method']
        b=q.groupby(keys).weighted_difference.sum().rename('query_budget_difference').reset_index()
        z=r.merge(b,on=keys,validate='one_to_one');assert len(z)==len(r)
        expected=z.unit.map(reference)+z.query_budget_difference
        delta=float(np.max(np.abs(z.pred_budget-expected)))
        assert np.allclose(z.pred_budget,expected,rtol=1e-11,atol=1e-8)
        assert np.allclose(z.reference_budget,z.unit.map(reference),rtol=1e-12)
        reports.append(dict(location=int(loc),rows=len(q),max_budget_reconstruction_error=delta,passed=True))
    (R/'budget_truth_audit.json').write_text(json.dumps(reports,indent=2),encoding='utf-8')
    qa=F/'qa';qa.mkdir(exist_ok=True);exports=[]
    for p in list(F.glob('*.png'))+list((F/'subfigures').glob('*.png')):
        with Image.open(p) as im:
            assert im.info.get('Author')=='CHONG LIU'
            dpi=im.info['dpi'];assert abs(dpi[0]-600)<.1 and abs(dpi[1]-600)<.1
            exports.append(dict(path=str(p.relative_to(ROOT)),format='PNG',author=im.info['Author'],size=im.size,dpi=dpi))
    for p in list(F.glob('*.pdf'))+list((F/'subfigures').glob('*.pdf')):
        with fitz.open(p) as doc:
            assert doc.metadata['author']=='CHONG LIU' and doc.metadata['creator']=='CHONG LIU'
            assert len(doc)==1
            doc[0].get_pixmap(matrix=fitz.Matrix(1.5,1.5)).save(qa/(p.stem+'_pdf_preview.png'))
            exports.append(dict(path=str(p.relative_to(ROOT)),format='PDF',author=doc.metadata['author'],creator=doc.metadata['creator'],pages=len(doc)))
    assert len(exports)==10
    (R/'export_metadata_audit.json').write_text(json.dumps(exports,indent=2),encoding='utf-8')
    # Save all source code and compact result artifacts; full query parquets stay in the project.
    sources=[ROOT/'scripts'/name for name in ['benchmark_cross_unit_design.py','summarize_cross_unit_design.py','check_cross_unit_inputs.py','plot_cross_unit_design.py','build_cross_unit_report.py','audit_cross_unit_exports.py','benchmark_learned_event_gp.py','generate_review_figures.py']]
    sources += [ROOT/'scripts/vendor/ml_publication_style.py',ROOT/'scripts/vendor/scientific_palettes.py']
    files=[p for p in sources if p.exists()]
    files += [p for p in R.glob('*') if p.is_file() and p.suffix in ['.json','.csv','.md'] and p.name!='archive_summary.json']
    files += list(F.glob('*.png'))+list(F.glob('*.pdf'))+list(F.glob('*.md'))+list(F.glob('*.json'))+list(F.glob('*.csv'))
    files += list((F/'subfigures').glob('*.png'))+list((F/'subfigures').glob('*.pdf'))
    files += [ROOT/'evidence/cross_unit_design_20261017.md',ROOT/'04_论文设计/论文框架_v4_补充_跨单元错开测定实测_20261017.md',ROOT/'results/cross_unit_design_20261017/FAILED_RUNTIME.md']
    for p in R.glob('outer_*'):
        files += [f for f in p.iterdir() if f.is_file() and f.suffix in ['.json','.csv','.pt']]
    (R/'code_sha256.json').write_text(json.dumps({str(p.relative_to(ROOT)):sha(p) for p in sources if p.exists()},indent=2),encoding='utf-8')
    archive=ROOT/'跨单元错开测定_代码与摘要结果_20261017.zip'
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in sorted(set(files)):z.write(p,p.relative_to(ROOT))
        z.writestr('PACKAGE_README.txt','Source and summary package only. Full observed data, HGB priors, nested OOF caches and all query predictions remain in the original project. See the result README for dependencies and commands. No previous framework or failed trial was deleted.\n')
    with zipfile.ZipFile(archive) as z:assert z.testzip() is None
    (R/'archive_summary.json').write_text(json.dumps(dict(path=str(archive),bytes=archive.stat().st_size,sha256=sha(archive),files=len(set(files)),full_prediction_files_in_original_project=True),ensure_ascii=False,indent=2),encoding='utf-8')
    print('Budget and truth checks passed for all 7 folds; 5 PNG/5 PDF metadata verified; archive CRC passed.')
    print(archive)

if __name__=='__main__':main()
