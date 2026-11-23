"""Measure toolkit ratios and finite-population CI coverage on 62 public items.

Predictors use GIVEN columns only. Five-fold TRAIN predictions supply a fixed
OOF readout. A model fitted only on TRAIN supplies predictions for DEV+TEST.
Monte Carlo label draws are confined to DEV+TEST, independent of model fitting.
No response records or probability tables are written to the summary.
"""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys
os.environ.setdefault('OMP_NUM_THREADS', '2')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '2')
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from sklearn.ensemble import HistGradientBoostingClassifier
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from toolkit.survey_routing import ppi_categorical_ci

SEED = 20261114
HERE = Path(__file__).resolve().parent


def stats(values):
    a = np.asarray(values, float)
    a = a[np.isfinite(a)]
    return dict(count=int(a.size), mean=float(a.mean()) if a.size else None,
                median=float(np.median(a)) if a.size else None,
                min=float(a.min()) if a.size else None, max=float(a.max()) if a.size else None,
                below_one=int((a < 1 - 1e-12).sum()))


def lambda_hat(y, p, u, n_est=None):
    n = len(y) if n_est is None else n_est
    cov = ((y-y.mean(0))*(p-p.mean(0))).sum(0)/(len(y)-1)
    den = p.var(0, ddof=1) + n/len(u)*u.var(0, ddof=1)
    return np.where(den > 1e-15, np.clip(cov/np.maximum(den, 1e-15), 0, 1), 0)


def interval(y, p, u, lam):
    est = y.mean(0) + lam*(u.mean(0)-p.mean(0))
    var = (y-lam*p).var(0, ddof=1)/len(y) + lam**2*u.var(0, ddof=1)/len(u)
    return est, np.sqrt(np.maximum(var, 0))


def measure(codes, p, u, lam=None):
    y = np.eye(p.shape[1])[codes]
    sh = np.sqrt(y.var(0, ddof=1)/len(y))
    lam = lambda_hat(y, p, u) if lam is None else lam
    est, se = interval(y,p,u,lam)
    # 0/0 is undefined. A zero human SE with positive PPI SE has raw
    # ratio zero and remains included. All categories enter coverage.
    ok = se > 1e-15
    raw = np.full_like(se,np.nan); width=raw.copy()
    raw[ok] = (sh[ok]/se[ok])**2
    width_ok = sh > 1e-15
    width[width_ok] = se[width_ok]/sh[width_ok]
    te, lo, hi, tm = ppi_categorical_ci(codes,p,u)
    if lam is not None and np.allclose(lam,lambda_hat(y,p,u),atol=0,rtol=0):
        np.testing.assert_allclose(est,te,atol=2e-14)
        np.testing.assert_allclose(se,(hi-lo)/3.92,atol=2e-14)
        np.testing.assert_allclose(tm[ok],np.maximum(raw[ok],1),atol=2e-12)
    return dict(est=est,se=se,sh=sh,raw=raw,width=width,toolkit=tm,y=y)


def fit_predict(x,y,train,test,k):
    p = np.zeros((len(test),k))
    if len(np.unique(y[train])) == 1:
        p[:,y[train][0]]=1
    else:
        model=HistGradientBoostingClassifier(max_iter=60,max_leaf_nodes=7,
            l2_regularization=10,learning_rate=.1,min_samples_leaf=30,
            early_stopping=False,random_state=SEED)
        model.fit(x[train],y[train])
        p[:,model.classes_.astype(int)] = model.predict_proba(x[test])
    return p


def finite_mean(values):
    a=np.asarray(values,float);a=a[np.isfinite(a)]
    return float(a.mean()) if len(a) else None


def aggregate(rows, field):
    values=[r[field] for r in rows]
    return stats(values)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--benchmarks',type=Path)
    parser.add_argument('--self-check',action='store_true')
    parser.add_argument('--out',type=Path,default=HERE/'public_ppi_audit_summary.json')
    parser.add_argument('--trials',type=int,default=200)
    parser.add_argument('--labeled',type=int,default=300)
    parser.add_argument('--check-summary',type=Path,help='Require exact agreement with an earlier numerical summary')
    args=parser.parse_args()
    if args.self_check:
        p=np.array([[.1,.9],[.8,.2],[.4,.6],[.9,.1]])
        test=measure(np.zeros(4,dtype=int),p,p,np.ones(2))
        assert np.all(test['raw']==0), 'Zero human variance with positive PPI variance must have raw ratio zero'
        same=measure(np.array([0,1,0,1]),p,p)
        assert np.all(same['raw']>=1-1e-12)
        print('PPI algebra and zero-variance checks passed')
        return
    if args.benchmarks is None:parser.error('--benchmarks is required unless --self-check is used')
    if args.trials < 1 or args.labeled < 4 or args.labeled % 2:
        parser.error('Use positive trials and an even labeled count >=4')
    manifest=json.loads((HERE/'public_surveys_manifest.json').read_text())
    datasets={};all_fixed=[];all_mc=[];item_count=0
    for ds in manifest['datasets']:
        name=ds['dataset'];folder=args.benchmarks/name
        for f,key in [('schema.json','schema_sha256'),('respondents.parquet','parquet_sha256')]:
            if hashlib.sha256((folder/f).read_bytes()).hexdigest()!=ds[key]:
                raise ValueError('Benchmark hash mismatch: '+name+'/'+f)
        schema=json.loads((folder/'schema.json').read_text());frame=pd.read_parquet(folder/'respondents.parquet')
        given=[c for c,v in schema['items'].items() if v['class']=='GIVEN']
        targets=[c for c,v in schema['items'].items() if v['class']=='PREDICT']
        x=np.column_stack([pd.Categorical(frame[c],categories=schema['items'][c]['values']).codes for c in given])
        train=np.flatnonzero(frame.role.to_numpy()=='TRAIN');pool=np.flatnonzero(frame.role.to_numpy()!='TRAIN')
        if len(pool)<=args.labeled:raise ValueError('Not enough held-out public respondents')
        folds=list(KFold(5,shuffle=True,random_state=SEED).split(train))
        draws=[np.random.default_rng(SEED+b).permutation(len(pool)) for b in range(args.trials)]
        fixed=[];mc=[];items=[]
        for target in targets:
            options=list(schema['items'][target]['values'])
            if schema['items'][target].get('gate'):options.append(schema['gated_value'])
            y=pd.Categorical(frame[target],categories=options).codes.astype(int)
            if (y<0).any():raise ValueError('Unmapped response category')
            k=len(options);oof=np.zeros((len(train),k))
            for tr,va in folds:oof[va]=fit_predict(x,y,train[tr],train[va],k)
            pred=fit_predict(x,y,train,pool,k)
            # Fixed readout: seed-selected 300 OOF training labels; DEV+TEST predictions.
            selected=np.random.default_rng(SEED).permutation(len(train))[:args.labeled]
            f=measure(y[train[selected]],oof[selected],pred)
            fr=dict(dataset=name,item=target,data_source_tier='public_human_microdata',
                clipped_multiplier=float(np.mean(f['toolkit'])),
                raw_multiplier=finite_mean(f['raw']),ci_width_ratio=finite_mean(f['width']),
                raw_categories_below_one=int(np.sum(f['raw']<1-1e-12)),
                undefined_ratio_categories=int(np.isnan(f['raw']).sum()))
            fixed.append(fr)
            per_item=[]
            full_truth=np.eye(k)[y].mean(0);known=np.eye(k)[y[train]].sum(0)/len(y);weight=len(pool)/len(y)
            for b,order in enumerate(draws):
                lab,unl=order[:args.labeled],order[args.labeled:]
                yy=y[pool[lab]];pl=pred[lab];pu=pred[unl]
                same=measure(yy,pl,pu)
                # Honest half-sample: lambda uses first 150 labels, the estimator
                # and its variance use the independent other 150. Compare all
                # three methods at that same evaluation-label count below.
                a,c=lab[:args.labeled//2],lab[args.labeled//2:]
                tuned=lambda_hat(np.eye(k)[y[pool[a]]],pred[a],pu,len(c))
                split=measure(y[pool[c]],pred[c],pu,tuned)
                matched=measure(y[pool[c]],pred[c],pu)
                def coverage(est,se):
                    point=known+weight*est;err=1.96*weight*se
                    return int(np.sum(np.abs(point-full_truth)<=err+1e-14))
                row=dict(dataset=name,item=target,trial=b,data_source_tier='public_human_microdata',categories=k,
                    clipped_multiplier=float(np.mean(same['toolkit'])),raw_multiplier=finite_mean(same['raw']),
                    ci_width_ratio=finite_mean(same['width']),split_raw_multiplier=finite_mean(split['raw']),
                    matched_same_raw_multiplier=finite_mean(matched['raw']),
                    raw_categories_below_one=int(np.sum(same['raw']<1-1e-12)),
                    split_raw_categories_below_one=int(np.sum(split['raw']<1-1e-12)),
                    undefined_raw_categories=int(np.isnan(same['raw']).sum()),
                    undefined_split_raw_categories=int(np.isnan(split['raw']).sum()),
                    human_covered=coverage(same['y'].mean(0),same['sh']),same_covered=coverage(same['est'],same['se']),
                    human_half_covered=coverage(matched['y'].mean(0),matched['sh']),
                    same_half_covered=coverage(matched['est'],matched['se']),split_covered=coverage(split['est'],split['se']))
                per_item.append(row);mc.append(row)
            items.append(dict(fixed=fr,monte_carlo=summarize_mc(per_item)))
            item_count+=1
            print(name,target,'completed',flush=True)
        datasets[name]=dict(rows=len(frame),training_rows=len(train),evaluation_pool_rows=len(pool),items=len(targets),
            fixed=summarize_fixed(fixed),monte_carlo=summarize_mc(mc),item_results=items)
        all_fixed.extend(fixed);all_mc.extend(mc)
    assert item_count==62
    out=dict(data_source_tier='public_human_microdata',seed=SEED,trials=args.trials,labeled=args.labeled,
        split_lambda_labels=args.labeled//2,split_evaluation_labels=args.labeled//2,total_items=item_count,
        predictor='GIVEN-only HistGradientBoostingClassifier; 60 iterations, 7 leaves, l2=10, min_leaf=30; five TRAIN folds plus TRAIN-only refit',
        fixed_readout='Seed-selected TRAIN OOF labels; DEV+TEST predictions. Descriptive plug-in diagnostic, not the coverage experiment.',
        monte_carlo_protocol='SRS without replacement from DEV+TEST; remaining pool is unlabeled. Model fitted on disjoint TRAIN only. Lambda tuning half and estimation half are disjoint. Same-sample and human half-sample comparators use the same estimation half.',
        estimand='Unweighted full-survey finite-population category shares. Known TRAIN category totals plus DEV+TEST estimates weighted by pool fraction. No survey design weights or finite-population variance correction.',
        aggregation='Equal categories within each item, then equal items; Monte Carlo averages equal item-trial cells. Coverage pools all category-trial cells; per-survey results are also provided. Raw ratios with zero PPI SE are undefined and excluded; a zero human SE with positive PPI SE has ratio zero and is included. Width ratios with zero human SE are undefined; coverage includes all declared categories.',
        statistical_scope='Normal pointwise 95% intervals, not simultaneous intervals. Coverage is empirical for these finite public tables and this predictor. Training and lambda tuning labels are additional resources; fixed OOF diagnostics do not establish coverage or budget savings. Split estimates use 150 evaluation labels by default; do not compare their widths directly with n=300 estimates.',
        historical_readme_values=dict(recs_peak_multiplier=1.36,anes_mean_multiplier=1.05,status='Historical rounded readouts; original sampling and prediction recipe was not preserved with the toolkit. These values are not asserted as reproduced by this experiment.'),
        environment={p:importlib.metadata.version(p) for p in ['numpy','pandas','pyarrow','scikit-learn','scipy']},
        overall=dict(fixed=summarize_fixed(all_fixed),monte_carlo=summarize_mc(all_mc)),datasets=datasets)
    if args.check_summary:
        prior=json.loads(args.check_summary.read_text())
        assert prior==out,'Numerical summary differs'
    args.out.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    print(json.dumps(out['overall'],indent=2))


def summarize_fixed(rows):
    return dict(items=len(rows),clipped_multiplier=aggregate(rows,'clipped_multiplier'),
        raw_multiplier=aggregate(rows,'raw_multiplier'),ci_width_ratio=aggregate(rows,'ci_width_ratio'),
        items_raw_below_one=sum(r['raw_multiplier'] is not None and r['raw_multiplier']<1-1e-12 for r in rows),
        categories_raw_below_one=sum(r['raw_categories_below_one'] for r in rows),
        undefined_ratio_categories=sum(r['undefined_ratio_categories'] for r in rows))


def summarize_mc(rows):
    n=sum(r['categories'] for r in rows)
    return dict(item_trials=len(rows),category_trials=n,
        clipped_multiplier=aggregate(rows,'clipped_multiplier'),raw_multiplier=aggregate(rows,'raw_multiplier'),
        ci_width_ratio=aggregate(rows,'ci_width_ratio'),split_raw_multiplier=aggregate(rows,'split_raw_multiplier'),
        matched_same_raw_multiplier=aggregate(rows,'matched_same_raw_multiplier'),
        item_trials_raw_below_one=sum(r['raw_multiplier'] is not None and r['raw_multiplier']<1-1e-12 for r in rows),
        categories_raw_below_one=sum(r['raw_categories_below_one'] for r in rows),
        split_categories_raw_below_one=sum(r['split_raw_categories_below_one'] for r in rows),
        undefined_raw_category_trials=sum(r['undefined_raw_categories'] for r in rows),
        undefined_split_raw_category_trials=sum(r['undefined_split_raw_categories'] for r in rows),
        coverage={key:dict(covered=sum(r[key] for r in rows),total=n,rate=sum(r[key] for r in rows)/n)
                  for key in ['human_covered','same_covered','human_half_covered','same_half_covered','split_covered']})


if __name__=='__main__':main()
