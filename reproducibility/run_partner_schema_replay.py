"""Replay public partner schemas on invented respondents, with explicit data tiers.

The default 20-second budget exercises the existing short-table route. Longer
runs use the unchanged competition entry point; optional foundation weights
must be available locally. This script does not contact a competition service.
"""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

HERE=Path(__file__).resolve().parent


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--official-repo',type=Path,required=True,help='SituatedEvals/public checkout')
    parser.add_argument('--public-benchmarks',type=Path,help='Also replay the 62 public human items')
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--seconds',type=float,default=20,help='Per-survey inference budget; default uses short-table route')
    parser.add_argument('--seed',type=int,default=0)
    parser.add_argument('--threads',type=int,default=2)
    parser.add_argument('--dataset',choices=['unhcr','world_bank','unicef','anes2020','nhanes2011_adults','recs2020'],help=argparse.SUPPRESS)
    args=parser.parse_args()
    if args.seconds<=0 or args.threads<1:parser.error('Positive seconds and threads are required')
    if args.dataset:
        return worker(args)
    args.out.mkdir(parents=True,exist_ok=True)
    names=['unhcr','world_bank','unicef']
    if args.public_benchmarks:names+=['anes2020','nhanes2011_adults','recs2020']
    for name in names:
        command=[sys.executable,str(Path(__file__).resolve()),'--official-repo',str(args.official_repo.resolve()),
            '--out',str(args.out.resolve()),'--seconds',str(args.seconds),'--seed',str(args.seed),
            '--threads',str(args.threads),'--dataset',name]
        if args.public_benchmarks:command+=['--public-benchmarks',str(args.public_benchmarks.resolve())]
        with (args.out/(name+'.log')).open('w') as log:
            subprocess.run(command,check=True,stdout=log,stderr=log,
                env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1'),timeout=max(180,args.seconds+120))
    rows=[json.loads((args.out/(n+'.json')).read_text()) for n in names]
    assert sum(r['items'] for r in rows if r['data_source_tier']=='synthetic_partner_schema_sandbox')==301
    if args.public_benchmarks:assert sum(r['items'] for r in rows if r['data_source_tier']=='public_human_microdata')==62
    summary=dict(seed=args.seed,per_survey_budget_seconds=args.seconds,rows=rows,
        note='These are local offline results. Synthetic partner-schema respondents are invented and are not hidden partner microdata.')
    (args.out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps([{k:v for k,v in r.items() if k not in ('item_results','diagnostics')} for r in rows],indent=2))


def worker(args):
    os.environ.update(SB_V157_TOTAL_SECONDS=str(args.seconds),SIMULACRA_THREADS=str(args.threads),
        OMP_NUM_THREADS=str(args.threads),OPENBLAS_NUM_THREADS=str(args.threads),MKL_NUM_THREADS=str(args.threads))
    sys.dont_write_bytecode=True
    import numpy as np
    import pandas as pd
    sys.path.insert(0,str(args.official_repo.resolve()))
    from make_sandbox import make_sandbox,assign_roles,load_config,load_schema,options_for
    # Only generator and schema APIs are imported. No hosted scorer is called.
    name=args.dataset
    if name in ('unhcr','world_bank','unicef'):
        config=load_config(str(args.official_repo/'config.yml'))
        schema=load_schema(str(args.official_repo/'data'/(name+'.json')),config)
        raw=assign_roles(schema,make_sandbox(schema,config,seed=args.seed))
        tier='synthetic_partner_schema_sandbox'
    else:
        folder=args.public_benchmarks/name
        schema=json.loads((folder/'schema.json').read_text())
        raw=pd.read_parquet(folder/'respondents.parquet')
        manifest=json.loads((HERE/'public_surveys_manifest.json').read_text())
        entry=next(d for d in manifest['datasets'] if d['dataset']==name)
        for filename,key in [('schema.json','schema_sha256'),('respondents.parquet','parquet_sha256')]:
            if hashlib.sha256((folder/filename).read_bytes()).hexdigest()!=entry[key]:raise ValueError('Public input hash mismatch')
        tier='public_human_microdata'
    targets=[n for n,v in schema['items'].items() if v['class']=='PREDICT']
    shown=raw.loc[raw.role.isin(['TRAIN','DEV'])].copy()
    hidden=raw.loc[raw.role=='TEST'].copy()
    frame=pd.concat([shown,hidden],ignore_index=True).astype(object)
    frame=frame[['respondent_id']+[n for n,v in schema['items'].items() if v['class'] in ('GIVEN','PREDICT')]]
    frame.loc[len(shown):,targets]=np.nan
    sys.path.insert(0,str(HERE.parent))
    import main as engine
    import time
    engine._START=time.monotonic()
    engine._DONE={213,76,12}-{len(targets)}
    # Call predict directly so scoring and diagnostics never use different runs.
    began=time.monotonic();vectors=engine.predict(frame,schema);wall=time.monotonic()-began
    report=engine.LAST_REPORT
    item_nll={n:[] for n in targets};pos=0;valid=True
    for _,row in hidden.iterrows():
        for n in targets:
            opts=options_for(schema,n);p=np.asarray(vectors[pos],float);pos+=1
            valid=valid and p.shape==(len(opts),) and np.isfinite(p).all() and (p>=0).all() and abs(p.sum()-1)<1e-6
            y=opts.index(str(row[n]));value=.001+(1-len(opts)*.001)*p[y]
            item_nll[n].append(-float(np.log(value)))
    if pos!=len(vectors) or not valid:raise ValueError('Invalid output contract')
    rows=[dict(dataset=name,item=n,data_source_tier=tier,nll=float(np.mean(v)),query_rows=len(v)) for n,v in item_nll.items()]
    result=dict(dataset=name,data_source_tier=tier,items=len(targets),rows=len(raw),query_rows=len(hidden),
        mean_item_nll=float(np.mean([r['nll'] for r in rows])),wall_seconds=wall,
        output_contract_valid=bool(valid),full_pipeline_completed=False if report.get('coverage',{}).get('entry_strategy')=='visible_gates_then_crossfit_tables' else None,
        coverage=report.get('coverage',{}),item_results=rows,
        input_provenance=dict(generator='SituatedEvals/public make_sandbox',seed=args.seed) if tier.startswith('synthetic') else dict(manifest='public_surveys_manifest.json'))
    (args.out/(name+'.json')).write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':main()
