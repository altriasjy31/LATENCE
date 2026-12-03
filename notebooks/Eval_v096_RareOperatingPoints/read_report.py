"""Summarize measured points and macro-precision-constrained recall from a v096 report ZIP."""
import argparse
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
import tempfile
import zipfile


def project(archive, out):
    if out.exists():
        raise FileExistsError(f'Choose a new directory: {out}')
    with zipfile.ZipFile(archive) as z:
        runs=[s for s in z.namelist() if Path(s).name=='run.json']
        if len(runs)!=1:
            raise ValueError('Provide a ZIP containing exactly one server run')
        prefix=Path(runs[0]).parent
        manifest=json.loads(z.read(runs[0]))
        if manifest.get('schema')!='v096_rare_beta_v1' or manifest.get('protocol')!='full_fixed':
            raise ValueError('Expected v096 RareBeta full_fixed report')
        def read(name):
            data=z.read(str(prefix/name))
            if name.endswith('.gz'):
                data=gzip.decompress(data)
            return list(csv.DictReader(io.StringIO(data.decode('utf-8-sig')),delimiter='\t'))
        grouped=read('Fig2_primary.tsv')
        src=read('fbeta_thresholds.tsv.gz')
    results,ranges=[],[]
    for row in grouped:
        if row['group']!='rare' or int(row['min_test_positive'])!=1:
            continue
        key={k:row[k] for k in ('protocol','task','method')}
        curve=[r for r in src if all(r[k]==v for k,v in key.items()) and r['group']=='rare'
               and float(r['beta'])==1 and int(r['min_test_positive'])==1]
        curve.sort(key=lambda r:float(r['threshold']))
        if [float(r['threshold']) for r in curve]!=[i/1000 for i in range(1001)]:
            raise ValueError(f'Incomplete F1 grid at {key}')
        n=int(row['n_eligible_go'])
        if any(int(r['n_eligible_go'])!=n for r in curve):
            raise ValueError(f'GO count mismatch at {key}')
        def number(r,k):
            return float(r[k]) if n else None
        best=max(curve,key=lambda r:float(r['macro_fbeta_pct'])) if n else {}
        if n:
            peak_idx=round(float(row['threshold'])*1000)
            if (not 0<=peak_idx<=1000 or float(curve[peak_idx]['threshold'])!=float(row['threshold'])
                    or abs(number(curve[peak_idx],'macro_fbeta_pct')-number(best,'macro_fbeta_pct'))>1e-8
                    or abs(number(best,'macro_fbeta_pct')-float(row['macro_fmax_pct']))>1e-8):
                raise ValueError(f'Peak does not match stored v096 summary at {key}')
        results.append(dict(**key,n_rare=n,rare_macro_ap_pct=row['macro_ap_pct'],**{
            f'rare_f1_at_{label}_pct':number(curve[i],'macro_fbeta_pct') for i,label in
            [(500,'0_5'),(100,'0_1'),(10,'0_01'),(1,'0_001'),(0,'0')]},
            rare_macro_fmax_pct=row['macro_fmax_pct'],first_peak_t=row['threshold']))
        for floor in (5,10,20):
            eligible=[r for r in curve if n and float(r['macro_precision_pct'])>=floor]
            point=max(eligible,key=lambda r:float(r['macro_recall_pct'])) if eligible else None
            ranges.append(dict(**key,n_rare=n,precision_floor_pct=floor,threshold=point['threshold'] if point else None,
                    attained_macro_precision_pct=point['macro_precision_pct'] if point else None,
                    max_macro_recall_pct=point['macro_recall_pct'] if point else None))
    if not results:
        raise ValueError('Report has no completed Rare groups')
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage=Path(tmp)/'summary'
        stage.mkdir()
        for name,rows in [('rare_threshold_check.tsv',results),('rare_recall_at_precision.tsv',ranges)]:
            with (stage/name).open('w',encoding='utf-8',newline='') as stream:
                writer=csv.DictWriter(stream,fieldnames=rows[0].keys(),delimiter='\t',lineterminator='\n')
                writer.writeheader()
                for r in rows:
                    writer.writerow({k:'NA' if v is None else v for k,v in r.items()})
        info={'source_archive':archive.name,'sha256':hashlib.sha256(archive.read_bytes()).hexdigest(),
              'run':str(prefix),'grid':'0:0.001:1; score > t; first maximum', 'metric_units':'percent'}
        (stage/'source.json').write_text(json.dumps(info,indent=2)+'\n')
        stage.rename(out)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--zip',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    project(args.zip,args.out)
