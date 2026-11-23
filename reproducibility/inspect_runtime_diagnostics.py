"""Observe main.predict and validate output independently of completion flags."""
import argparse
import json
import os
from pathlib import Path
import resource
import sys
import time
import numpy as np


def inspect(frame, schema, expected_arms=('tabpfn','kumo'), expected_folds=5, expected_components=()):
    """Call predict without changing source files or replacing inference functions.

    Completion is unknown (null) when per-stage completion evidence is absent.
    A listed expected arm must have all requested folds on every target.
    Components are coverage keys whose completion the caller requires; presence
    is recorded, while values remain visible for independent interpretation.
    """
    sys.dont_write_bytecode=True
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
    began=time.monotonic();exception=None;vectors=None;main=None
    try:
        import main
        main.LAST_REPORT={}
        vectors=main.predict(frame,schema)
    except Exception as exc:
        exception=type(exc).__name__
    elapsed=time.monotonic()-began
    report=getattr(main,'LAST_REPORT',{}) if main is not None else {}
    coverage=report.get('coverage',{})
    targets=[n for n,v in schema['items'].items() if v['class']=='PREDICT']
    order=[n for n,v in schema['items'].items() if v['class'] in ('GIVEN','PREDICT')]
    expected=[]
    for _,row in frame[order].iterrows():
        for name in order:
            if __import__('pandas').isna(row[name]):
                rec=schema['items'][name]
                expected.append(len(rec['values'])+int(bool(rec.get('gate'))))
    valid=isinstance(vectors,(list,tuple)) and len(vectors)==len(expected)
    if valid:
        for v,k in zip(vectors,expected):
            a=np.asarray(v,float)
            if a.shape!=(k,) or not np.isfinite(a).all() or (a<0).any() or abs(float(a.sum())-1)>1e-6:
                valid=False;break
    arm_folds=coverage.get('arm_folds_by_item',{})
    arms={a:dict(items_with_expected_folds=sum(arm_folds.get(n,{}).get(a)==expected_folds for n in targets),
                 expected_items=len(targets)) for a in expected_arms}
    missing=[a for a,v in arms.items() if v['items_with_expected_folds']!=v['expected_items']]
    missing_components=[c for c in expected_components if c not in coverage]
    evidence=(coverage.get('full_pipeline_completed') is True and bool(arm_folds))
    full=False if exception or not valid or ((arm_folds or coverage.get('entry_strategy') == 'visible_gates_then_crossfit_tables') and missing) else (True if evidence and not missing_components else None)
    completed=list(coverage.get('completed_components') or [])
    if coverage.get('short_table_items') == len(targets):completed.append('short_table_predictions')
    if valid:completed.append('output_contract_validation')
    # No synthetic success is inferred from top-level done/passed flags.
    return dict(output_contract_valid=bool(valid),full_pipeline_completed=full,
        completion_scope=dict(expected_arms=list(expected_arms),expected_folds=expected_folds,
            expected_component_coverage_keys=list(expected_components),missing_arms=missing,
            missing_component_evidence=missing_components,
            note='A null value means the report cannot prove complete execution. Coverage-key presence alone does not prove that every internal stage completed.'),
        completed_components=completed,
        reported_component_keys=sorted(coverage),folds_completed=coverage.get('folds_completed',{}),
        arms_covered=arms,wall_seconds=elapsed,
        peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(1024**2 if sys.platform=='darwin' else 1024),
        peak_rss_scope='Process lifetime high-water RSS; includes imports, excludes subprocesses',
        exception_type=exception,exception_scope='Escaping exceptions only; exceptions caught internally by the inference code cannot be recovered by this wrapper',
        query_cells_expected=len(expected),query_vectors_returned=len(vectors) if vectors is not None else None,
        reported_contract_flags={k:report.get(k) for k in ('state','reason','passed','runtime_healthy')},coverage=coverage)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--frame',type=Path,help='Input parquet with held-out cells already blanked')
    parser.add_argument('--schema',type=Path)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--smoke',action='store_true',help='Use a tiny invented categorical survey and the existing short-table time budget')
    parser.add_argument('--expected-arm',action='append',default=None)
    parser.add_argument('--expected-component',action='append',default=[])
    args=parser.parse_args()
    import pandas as pd
    if args.smoke:
        os.environ['SB_V157_TOTAL_SECONDS']='10'
        os.environ['SIMULACRA_THREADS']='2'
        rng=np.random.default_rng(20261114);n=120
        schema={'dataset':{'n_rows':n,'version':'1.0','description':'Small synthetic runtime example'},
            'gated_value':'NA_GATED','split':{'n_train':80,'n_dev':10,'n_test':30},
            'items':{'x':{'class':'GIVEN','values':['a','b'],'gate':None},
                     'y':{'class':'PREDICT','values':['no','yes'],'gate':None}}}
        frame=pd.DataFrame({'respondent_id':['r'+str(i) for i in range(n)],
            'x':rng.choice(['a','b'],n),'y':rng.choice(['no','yes'],n).astype(object)})
        frame.loc[90:,'y']=np.nan
        sys.dont_write_bytecode=True
        sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
        import main as inference
        inference._START=time.monotonic()
        inference._DONE={213,76,12}
    else:
        if not args.frame or not args.schema:parser.error('Supply --frame and --schema, or --smoke')
        schema=json.loads(args.schema.read_text());frame=pd.read_parquet(args.frame)
    result=inspect(frame,schema,tuple(args.expected_arm or ['tabpfn','kumo']),expected_components=tuple(args.expected_component))
    if args.smoke:result['data_source_tier']='synthetic_partner_schema_sandbox_example'
    args.out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='coverage'},indent=2))
    return 0 if result['output_contract_valid'] else 1


if __name__=='__main__':sys.exit(main())
