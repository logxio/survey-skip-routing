"""Rebuild the 62 public questionnaire targets from hash-verified R data files."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import numpy as np
import pandas as pd
import pyreadr
SEED = 20261114
MANIFEST = json.loads(Path(__file__).with_name('public_surveys_manifest.json').read_text())
OUT = RAW = None

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(name):
    return next(iter(pyreadr.read_r(str(RAW / name)).values())).reset_index(drop=True)


def numeric(series):
    def value(v):
        if pd.isna(v):
            return 'No response'
        return str(int(v)) if float(v).is_integer() else str(v)
    return series.map(value)


def band(series, bins, labels):
    return pd.cut(pd.to_numeric(series), bins=bins, labels=labels, right=False).astype(object).fillna('No response')


def deliver(name, source, given, predict, gates, questions, meta, transforms=None,
            unknown_parent_values=None):
    """Only source-defined skip codes become NA_GATED; item nonresponse stays explicit."""
    df = source[given + predict].copy()
    transforms = transforms or {}
    unknown_parent_values = unknown_parent_values or {}
    for c in df:
        if c in transforms:
            df[c] = transforms[c](df[c])
        elif pd.api.types.is_numeric_dtype(df[c]):
            df[c] = numeric(df[c])
        else:
            df[c] = df[c].astype(object).where(df[c].notna(), 'No response').astype(str)
    audits = {}
    for c, gate in gates.items():
        unknown = df[gate['parent']].isin(unknown_parent_values.get(gate['parent'], []))
        closed = ~df[gate['parent']].isin(gate['observed_if']) & ~unknown
        # Preserve the raw survey answers and show any inconsistent substantive response.
        skip = df[c].isin(['-1', '-2', 'No response'])
        explicit_nonresponse = df[c].astype(str).str.startswith('-')
        conflicts = int((closed & ~skip & ~explicit_nonresponse).sum())
        if conflicts:
            raise ValueError(f'{name}.{c}: {conflicts} substantive answers outside source gate')
        audits[c] = {'closed_rows': int(closed.sum()), 'substantive_conflicts': conflicts,
                     'open_nonresponse_rows': int((~closed & skip).sum()),
                     'closed_explicit_nonresponse_preserved': int((closed & ~skip & explicit_nonresponse).sum())}
        if unknown_parent_values:
            audits[c]['unknown_eligibility_rows'] = int(unknown.sum())
            audits[c]['strict_gate_exceptions'] = int((unknown & (df[c] != 'NA_GATED')).sum())
        df.loc[closed & skip, c] = 'NA_GATED'
    items = {}
    for c in df:
        vals = sorted(set(df[c]) - {'NA_GATED'})
        if not vals:
            raise ValueError(f'empty questionnaire item {c}')
        items[c] = {'question': questions.get(c, c), 'class': 'GIVEN' if c in given else 'PREDICT',
                    'values': vals, 'gate': gates.get(c)}
    n = len(df)
    train = int(n * .75)
    dev = int(n * .075)
    roles = np.full(n, 'TEST', dtype=object)
    order = np.random.default_rng(SEED).permutation(n)
    roles[order[:train]] = 'TRAIN'
    roles[order[train:train+dev]] = 'DEV'
    df.insert(0, 'role', roles)
    # Fresh random row IDs contain no original key, ordering, weight or label.
    ids = np.random.default_rng(SEED + 1).permutation(n)
    df.insert(0, 'respondent_id', [f'r{x:07d}' for x in ids])
    schema = {'dataset': {'n_rows': n, 'version': '1.0', 'description': meta['description']},
              'gated_value': 'NA_GATED', 'items': items,
              'split': {'n_train': train, 'n_dev': dev, 'n_test': n-train-dev}}
    dest = OUT / name
    dest.mkdir(exist_ok=True)
    df.to_parquet(dest / 'respondents.parquet', index=False)
    (dest / 'schema.json').write_text(json.dumps(schema, ensure_ascii=False, indent=2)+'\n')
    assert len(df) == n and not df.isna().any().any()
    expected = next(d for d in MANIFEST['datasets'] if d['dataset'] == name)
    for filename, field in [('schema.json', 'schema_sha256'), ('respondents.parquet', 'parquet_sha256')]:
        if sha(dest / filename) != expected[field]:
            raise ValueError(f'{name}/{filename}: output hash mismatch; use the pinned build environment')
    result = dict(meta, dataset=name, rows=n, given=len(given), predict=len(predict),
                  split=schema['split'], split_seed=SEED, gate_audit=audits,
                  schema_sha256=sha(dest / 'schema.json'), parquet_sha256=sha(dest / 'respondents.parquet'),
                  source_sha256=sha(RAW / meta['source_file']), transformations={k:'fixed questionnaire banding' for k in transforms})
    result['explicit_nonresponse_and_native_negative_categories'] = {
        c: {str(v): int(count) for v,count in df[c].value_counts().items()
            if str(v) == 'No response' or str(v).startswith('-')}
        for c in given + predict}
    result['publisher_imputation_flag_1_counts'] = {
        c: int((source['Z'+c] == 1).sum()) for c in given+predict if 'Z'+c in source}
    if unknown_parent_values:
        result['unknown_parent_values'] = unknown_parent_values
        result['unknown_eligibility_rows'] = {c:a['unknown_eligibility_rows'] for c,a in audits.items()}
        result['strict_gate_exceptions'] = {c:a['strict_gate_exceptions'] for c,a in audits.items()}
        result['unknown_eligibility_note'] = ('A parent No response leaves eligibility unknown. '
            'The child retains its original No response rather than NA_GATED. '
            'Only an explicit substantive negative parent answer establishes a closed structural gate. '
            'The schema still states the true Yes eligibility condition; unknown eligibility is reported '
            'as a strict gate exception rather than asserted to be a structural skip.')
    (dest / 'manifest.json').write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps({'dataset':name,'rows':n,'predict':len(predict),'gates':len(gates),'output_hashes_verified':True}), flush=True)
    return result


def anes():
    df = read('anes_2020.rda')
    # Two mode-specific wordings of the same 2016 turnout question become one
    # source-backed answer, avoiding a duplicated target and mirror skip signal.
    assert ((df.V201101 == -1) ^ (df.V201102 == -1)).all()
    df['Voted2016'] = df.V201101.where(df.V201101 != -1, df.V201102)
    given = ['AgeGroup', 'Education', 'RaceEth', 'Gender', 'Income7']
    predict = ['V201006','V201023','V201024','V201028','V201029','Voted2016','V201103',
               'V201228','V201229','V201230','V201233','V201237','V202051','V202066','V202072','V202073']
    gates = {'V201229': {'parent':'V201228','observed_if':['1','2']},
             'V201230': {'parent':'V201228','observed_if':['0','3','5','-4','-8','-9']},
             'V202073': {'parent':'V202072','observed_if':['1']},
             'V201103': {'parent':'Voted2016','observed_if':['1']}}
    questions = dict(zip(predict, [
        'Interest in following campaigns','Confirmation of early vote in November 2020',
        'Manner of early vote','Did respondent vote for president before pre-election interview',
        'Early presidential vote choice','Voted for president in 2016, combined alternative wordings',
        'Recall of 2016 presidential vote choice',
        'Party identification','Strength of Democratic or Republican identification',
        'Party leaning among respondents without major-party identification',
        'Frequency of trusting government','Frequency people can be trusted',
        'Post-election registration status','Post-election turnout question',
        'Post-election voted for president','Post-election presidential vote choice']))
    return deliver('anes2020', df, given, predict, gates, questions, {
        'description':'ANES 2020 public respondents completing pre and post election interviews. Political interest, trust, party identification and voting. Raw instrument items only; administrative weights, IDs and duplicate summary targets excluded.',
        'domain':'politics and social trust', 'source_file':'anes_2020.rda',
        'source_url':'https://github.com/tidy-survey-r/srvyrexploR/blob/main/data/anes_2020.rda',
        'original_url':'https://electionstudies.org/data-center/2020-time-series-study/',
        'license':'CC BY 4.0', 'license_url':'https://github.com/tidy-survey-r/srvyrexploR/blob/main/DESCRIPTION',
        'permission_evidence':'The public statistical package explicitly licenses its data supplement CC BY 4.0 and states permission to distribute ANES data was obtained.',
        'gate_evidence_url':'https://electionstudies.org/wp-content/uploads/2021/07/anes_timeseries_2020_questionnaire_20210719.pdf',
        'gate_evidence':'V201229 asks strength only of Democratic or Republican identifiers. V201230 asks leaning of all other identifiers. V202073 asks presidential choice only when V202072 is yes. V201103 asks 2016 presidential choice after turnout. V201101 and V201102 are combined alternative wordings, with exactly one applicable answer per respondent. Source -1 is inapplicable. Other negative answer codes remain distinct explicit response categories.',
        'sampling':'All 7453 source respondents. The original package restricts to pre and post interview completers. No outcome dependent sample selection by this benchmark.'})


def nhanes():
    df = read('NHANESraw.rda')
    df = df[(df.SurveyYr == '2011_12') & df.Age.between(20,59)].reset_index(drop=True)
    df['AgeBand'] = band(df.Age, [20,30,40,50,60], ['20 to29','30 to39','40 to49','50 to59'])
    given = ['AgeBand','Sex','Race1','Education','MaritalStatus','HHIncome','HomeOwn']
    predict = ['Work','Diabetes','HealthGen','DaysPhysHlthBad','DaysMentHlthBad','LittleInterest','Depressed',
               'SleepHrsNight','SleepTrouble','PhysActive','PhysActiveDays','TVHrsDay','CompHrsDay',
               'Alcohol12PlusYr','Smoke100','SmokeNow','Marijuana','RegularMarij','HardDrugs','SexEver','SameSex','SexAge']
    gates = {'SmokeNow': {'parent':'Smoke100','observed_if':['Yes']},
             'RegularMarij': {'parent':'Marijuana','observed_if':['Yes']},
             'SexAge': {'parent':'SexEver','observed_if':['Yes']}}
    transforms = {
        'DaysPhysHlthBad': lambda s:band(s, [-.5,.5,5.5,15.5,31], ['0','1 to5','6 to15','16 to30']),
        'DaysMentHlthBad': lambda s:band(s, [-.5,.5,5.5,15.5,31], ['0','1 to5','6 to15','16 to30']),
        'SexAge': lambda s:band(s, [0,15,18,21,26,100], ['under15','15 to17','18 to20','21 to25','26 plus'])}
    return deliver('nhanes2011_adults', df, given, predict, gates, {}, {
        'description':'NHANES 2011 to2012 public raw respondents aged20 to59. Health, sleep, activity, tobacco, substance and sexual behavior questionnaire. Uses unique original respondents rather than the resampled NHANES teaching table.',
        'domain':'health and lifestyle', 'source_file':'NHANESraw.rda',
        'source_url':'https://github.com/cran/NHANES/blob/master/data/NHANESraw.rda',
        'original_url':'https://wwwn.cdc.gov/nchs/nhanes/continuousnhanes/default.aspx?BeginYear=2011',
        'license':'GPL (>= 2), public CDC microdata', 'license_url':'https://github.com/cran/NHANES/blob/master/DESCRIPTION',
        'gate_evidence_url':'https://github.com/cran/NHANES/blob/master/man/NHANES.Rd',
        'gate_evidence':'The NHANES package explicitly says SmokeNow is asked only after Smoke100 Yes. RegularMarij follows ever marijuana use and SexAge follows ever sexual activity. Eligibility age20 to59 is fixed for the full population and all selected target modules. Missing data within open gates remain No response.',
        'sampling':'All independent source respondents in cycle2011_12 aged20 to59, selected on given demographics before splitting. No respondent resampling or generated survey answers.'}, transforms,
        unknown_parent_values={'Smoke100':['No response'], 'Marijuana':['No response'], 'SexEver':['No response']})


def recs():
    df = read('recs_2020_raw.rda')
    # Fixed random respondent subset, selected without looking at any questionnaire answer.
    df = df.iloc[np.random.default_rng(SEED).permutation(len(df))[:10000]].reset_index(drop=True)
    df['AgeBand'] = band(df.HHAGE, [0,30,40,50,60,70,200], ['under30','30 to39','40 to49','50 to59','60 to69','70 plus'])
    given = ['AgeBand','HHSEX','EDUCATION','HOUSEHOLDER_RACE','MONEYPY','NHSLDMEM','REGIONC','UATYP10']
    predict = ['DISHWASH','DWASHUSE','DWCYCLE','AGEDW','CWASHER','TOPFRONT','WASHLOAD','WASHTEMP',
               'DRYER','DRYRUSE','AGECDRYER','TELLWORK','TELLDAYS','TLDESKTOP','TLLAPTOP',
               'AIRCOND','HEATHOME','NUMMEAL','USECOFFEE','SCALEB','SCALEG','SCALEE','PAYHELP','ENERGYASST']
    gates = {}
    for c in ['DWASHUSE','AGEDW','DWCYCLE']:
        gates[c] = {'parent':'DISHWASH','observed_if':['1']}
    for c in ['TOPFRONT','WASHLOAD','WASHTEMP']:
        gates[c] = {'parent':'CWASHER','observed_if':['1']}
    for c in ['DRYRUSE','AGECDRYER']:
        gates[c] = {'parent':'DRYER','observed_if':['1']}
    for c in ['TELLDAYS','TLDESKTOP','TLLAPTOP']:
        gates[c] = {'parent':'TELLWORK','observed_if':['1']}
    gates['PAYHELP'] = {'parent':'SCALEE','observed_if':['1','2','3']}
    return deliver('recs2020', df, given, predict, gates, {}, {
        'description':'RECS 2020 real household questionnaire. Demographic and regional baseline predicts appliance use, energy behavior, working from home and energy insecurity. Original questionnaire skips are retained. Utility consumption estimates, replicate weights and imputation flags are excluded.',
        'domain':'household energy and behavior', 'source_file':'recs_2020_raw.rda',
        'source_data_note':'These are EIA published household microdata including publisher-imputed answers. Native Z item flags identify imputation and are counted in the manifest but are excluded from all model features. There is no explicit No response level in the selected published items. Native -2 Not applicable remains a source response inside an open documented gate; closed documented gates map it to NA_GATED. The data are real survey records, not an un-imputed raw response export.',
        'source_url':'https://github.com/tidy-survey-r/srvyrexploR/blob/main/data/recs_2020_raw.rda',
        'original_url':'https://www.eia.gov/consumption/residential/data/2020/index.php?view=microdata',
        'license':'CC BY 4.0', 'license_url':'https://github.com/tidy-survey-r/srvyrexploR/blob/main/DESCRIPTION',
        'gate_evidence_url':'https://www.eia.gov/consumption/residential/data/2020/index.php?view=microdata',
        'gate_evidence':'Published source code -2 is Not applicable. Official EIA-457A pages37 to41 ask dishwasher, clothes washer and dryer batteries only when the appliance exists. DWCYCLE uses DISHWASH=1 exactly as the questionnaire states, and additional source -2 values inside this gate are preserved. Pages51 to52 ask telework equipment and days only when TELLWORK=1. Page103 asks PAYHELP only after a disconnection notice (SCALEE in1,2,3). All gates are checked against every selected row before writing.',
        'sampling':'Fixed seed20261114 simple random sample without replacement of10000 of18496 original households. Selection is independent of answers and roles.'})



def main():
    global OUT, RAW
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw-dir', type=Path, help='Existing public .rda directory; missing files are downloaded with curl')
    parser.add_argument('--out', type=Path, required=True, help='New output directory')
    parser.add_argument('--dataset', choices=['all','anes','nhanes','recs'], default='all')
    args = parser.parse_args()
    OUT = args.out
    OUT.mkdir(parents=True, exist_ok=True)
    RAW = args.raw_dir or OUT / 'raw'
    RAW.mkdir(parents=True, exist_ok=True)
    names = {'anes':'anes2020', 'nhanes':'nhanes2011_adults', 'recs':'recs2020'}
    selected = [d for d in MANIFEST['datasets'] if args.dataset == 'all' or d['dataset'] == names[args.dataset]]
    for d in selected:
        p = RAW / d['source_file']
        if not p.exists():
            url = d['source_url'].replace('github.com/', 'raw.githubusercontent.com/').replace('/blob/', '/')
            subprocess.run(['curl','--fail','--location','--retry','3','--output',str(p),url], check=True)
        if sha(p) != d['source_sha256']:
            raise ValueError('Source SHA256 mismatch: ' + p.name)
        if (OUT / d['dataset']).exists():
            raise FileExistsError('Refusing to overwrite an existing dataset directory')
    results=[]
    for name,fn in [('anes',anes),('nhanes',nhanes),('recs',recs)]:
        if args.dataset in ('all',name): results.append(fn())
    (OUT / 'build_summary.json').write_text(json.dumps({'seed':SEED,'datasets':results}, indent=2)+'\n')

if __name__ == '__main__':
    main()
