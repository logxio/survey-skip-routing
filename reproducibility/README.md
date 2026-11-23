# Reproduce the survey routing results

Verify the submitted inference files, rebuild 62 public questionnaire targets, measure prediction-powered interval coverage, and replay the public partner schemas on invented respondents.

## Three distinct sources of results

| Tier | Records and targets | Interpretation |
| --- | --- | --- |
| `public_human_microdata` | ANES 2020: 7,453 respondents / 16 targets; RECS 2020: 10,000 / 24; NHANES 2011: 3,769 / 22 | Public human survey records, with the source-specific missingness and eligibility rules in the data manifest. |
| `synthetic_partner_schema_sandbox` | UNHCR: 213 targets; UNICEF: 12; World Bank: 76 | Invented practice respondents based on public partner schemas. These are **not hidden partner microdata**. |
| `official_hidden_competition` | Previously reported Test submission #1059644 | Overall skill 0.4856790266; UNHCR / UNICEF / World Bank: 0.8780828303 / 0.3417955115 / 0.2371587379. These leaderboard values are separate from local NLL and PPI measurements. |

All commands below run from the repository root. Store generated data and run outputs outside this repository. No respondent records are included in this directory.

## Verify submission identity

[submission_1059644_manifest.json](submission_1059644_manifest.json) lists the exact sizes and SHA256 hashes of all 195 inference/config members shared with the submitted archive. The archive has 196 members: its minimal README differs from this repository's documentation. The preserved history starts at `d0dbfe4cbe5e59f87525579c6d6dede819dfbaad`, followed by README formatting commit `388b63a5370e6f6be78dc7b4b3529b2bd03aab60`.

```bash
python3 reproducibility/verify_manifest.py
python3 reproducibility/verify_manifest.py --zip ../v160_final_3600s.zip
```

The verifier uses only the Python standard library. Its optional archive check verifies the whole-archive digest, all 196 member names, all 195 shared byte sequences, and the archive README's exact size and digest. A newly zipped working tree has a different README and ZIP metadata and therefore is not the original archive.

## Rebuild public human benchmarks

Use Python 3.13.14 and the pinned dependencies for byte-for-byte parquet reproduction:

```bash
python3 -m venv ../survey-reproduction-env
../survey-reproduction-env/bin/python -m pip install -r reproducibility/requirements.txt
../survey-reproduction-env/bin/python reproducibility/build_public_benchmarks.py --out ../public-benchmarks
```

For an existing source download directory:

```bash
../survey-reproduction-env/bin/python reproducibility/build_public_benchmarks.py --raw-dir ../public-r-data --out ../public-benchmarks
```

[public_surveys_manifest.json](public_surveys_manifest.json) supplies source URLs, licensing and attribution links, gate rules, source hashes, schema hashes and parquet hashes. The builder downloads through `curl` when necessary and verifies every input before parsing it. Each parquet contains TRAIN/DEV/TEST roles, with fixed seed 20261114; it is one role-annotated table per survey. Output verification includes exact serialization hashes and refuses existing dataset directories. Package and serializer versions affect parquet bytes.

ANES and RECS are distributed through the CC BY 4.0 data supplement of [srvyrexploR](https://github.com/tidy-survey-r/srvyrexploR); retain its attribution and source-license terms when redistributing derived data. NHANES is read from the GPL (>=2) [NHANES package](https://github.com/cran/NHANES), based on public CDC records; package and source-data licensing remain distinct. RECS includes publisher-imputed answers, and its imputation flags are excluded from model features. Open-gate item nonresponse remains a response category. Unknown NHANES parent eligibility remains unknown rather than becoming a structural skip.

## Run the public PPI experiment

```bash
../survey-reproduction-env/bin/python reproducibility/run_public_ppi_audit.py --benchmarks ../public-benchmarks --trials 200 --labeled 300 --out ../public-ppi-summary.json
```

[public_ppi_audit_summary.json](public_ppi_audit_summary.json) records the measured predictor, sampling protocol, software versions, all 62 item summaries, clipped toolkit ratios, raw variance ratios, interval widths, and empirical coverage. The script checks its algebra against the unchanged toolkit on every same-sample calculation. `--check-summary reproducibility/public_ppi_audit_summary.json` additionally requires exact agreement with the saved summary in the pinned environment.

Five-fold TRAIN predictions provide a descriptive OOF readout. The coverage experiment uses a separate TRAIN-only refit to predict DEV+TEST, then repeatedly draws 300 labels from that held-out pool. Split-sample lambda uses 150 tuning labels and the other 150 for estimation, with human-only and same-sample comparators on those same 150 estimation labels. The 300-label comparisons are reported separately. These normal intervals estimate unweighted finite-table shares, with known TRAIN totals added back; they are not estimates for a survey-weighted national population. Read [the methodology notes](METHODOLOGY_AND_AUDIT_NOTES.md) before translating ratios into interview budgets.

## Replay partner schemas and inspect execution

Install the full inference requirements from the repository's `requirements.txt` in a separate inference environment. The pinned data-analysis environment alone is not the full competition stack. Obtain the public starter checkout through its normal Git clone; no competition service access is needed.

```bash
python3 reproducibility/run_partner_schema_replay.py --official-repo ../public --out ../partner-replay --seconds 20
python3 reproducibility/run_partner_schema_replay.py --official-repo ../public --public-benchmarks ../public-benchmarks --out ../six-survey-replay --seconds 20
python3 reproducibility/inspect_runtime_diagnostics.py --smoke --out ../runtime-smoke.json
python3 reproducibility/inspect_runtime_diagnostics.py --frame ../masked-frame.parquet --schema ../schema.json --out ../runtime-diagnostics.json
```

The replay uses `make_sandbox`, then `assign_roles`, from [SituatedEvals/public](https://github.com/SituatedEvals/public). Every survey and item result has a `data_source_tier`. It masks TEST outcomes before calling `main.predict`; scoring labels stay outside the predictor. Separate subprocesses isolate each survey's clocks and module state. The default short budget tests the existing short-table route. Longer `--seconds` values exercise the scheduled pipeline; foundation runs also require the local pinned model weights. A 20-second CPU replay does not reproduce an H100 ablation table.

[offline_audit_reference.json](offline_audit_reference.json) provides historical H100 NLL and calibration replay measurements, separated by data tier, with source-result digests. Cached calibration ablations, fresh entry-point replays, and the official hidden leaderboard remain separate measurements. The historical synthetic proxy recipe differs from a fresh default `make_sandbox` sample.

The diagnostic wrapper validates vector counts, category dimensions, finiteness, nonnegativity and simplex normalization. It reports coverage, completed component evidence, fold counts, requested-arm coverage, wall time, process peak RSS and escaping exception type. `full_pipeline_completed` is false when known evidence contradicts the requested scope and null when evidence is insufficient. Internally caught exceptions are not observable as escaping exceptions. A top-level `done` flag alone establishes neither arm completion nor five-fold coverage.
