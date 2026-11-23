# Methodology and audit notes

This release separates inference-file identity, public-data statistical experiments, synthetic schema replays, and the previously reported hidden leaderboard. Each answers a different reproducibility question.

## Archive and code identity

The submitted `v160_final_3600s.zip` has SHA256 `cad9c0d7ab6ff7d3e72c7e4ed9b4fe8e8a1aede8394be7a2f3b3f9dc07d57dca`.

All 195 inference/config members are byte-for-byte identical. The single differing member is `README.md`: the submitted version has 10549 bytes and SHA256 `bea5e8fda9eeb6a0377838c9a9247e3e6cbcfa46985db3b9eab7f67c134c5d2b`, while the public repository supplies expanded documentation.

[The submission manifest](submission_1059644_manifest.json) enumerates the 195 shared inference/config members by path, byte size and SHA256. [verify_manifest.py](verify_manifest.py) checks those members against the repository and optionally checks the complete original ZIP, its 196-member set and its README. LICENSE, the two overview assets, the toolkit and this directory are public-only additions.

The paper-cited root commit `d0dbfe4cbe5e59f87525579c6d6dede819dfbaad` and its README MathJax follow-up `388b63a5370e6f6be78dc7b4b3529b2bd03aab60` are retained. A newly assembled source ZIP preserves inference content but does not reconstruct the original documentation bytes or ZIP metadata.

## PPI++ statistical scope and empirical results

The categorical estimator in [toolkit/survey_routing.py, lines 61-130](../toolkit/survey_routing.py#L61-L130) estimates a separate lambda for each category from the same labeled observations used in the bias correction. Its lambda is constrained to [0,1]. Its displayed effective-sample multiplier applies `maximum((SE_human / SE_PPI)**2, 1.0)` and returns 1 for zero estimated PPI standard error. The confidence-interval widths themselves are not floored. Consequently, the displayed minimum is a convention rather than a finite-sample precision guarantee. Estimating the coefficient from outcomes also means that exact finite-sample unbiasedness cannot be inferred from the fixed-coefficient control-variate identity.

For the same-sample plug-in variance, the selected lambda minimizes the quadratic variance estimate over [0,1], which includes lambda=0. Raw same-sample ratios at or above one therefore follow from this optimization, even without the display floor. This algebra is not a statement about repeated-sampling coverage. Split-sample tuning can produce raw ratios below one on its independent estimation sample.

### Reproducible prediction and sampling protocol

The experiment uses all 62 public human targets with the source hashes, eligibility rules and seed in [public_surveys_manifest.json](public_surveys_manifest.json). A GIVEN-only histogram gradient classifier supplies five-fold TRAIN OOF predictions. Its fully specified parameters and library versions are recorded in [public_ppi_audit_summary.json](public_ppi_audit_summary.json). A fixed, seeded selection of 300 OOF labels supplies the descriptive toolkit readout. It is not a test of interval coverage.

For coverage, a separate classifier fit uses TRAIN labels only and predicts DEV+TEST. Each of 200 independent seeded permutations selects 300 labels without replacement from that held-out pool; its remaining rows supply the unlabeled predictions. This model never uses the evaluation-pool outcomes in training or model selection. The full-survey finite-table estimand equals known TRAIN totals plus the appropriately weighted estimate for DEV+TEST. It is unweighted and does not estimate a design-weighted national population.

Split-sample lambda is estimated from the first 150 selected labels, using the variance scale for an estimation sample of 150, and applied to the disjoint other 150. Human-only and same-sample comparators use those same 150 estimation labels. The full 300-label comparisons are reported separately. Both training labels and tuning labels are resources additional to the split estimator's 150 evaluation labels. Ratios of standard errors do not account for the cost of acquiring the TRAIN data.

| Survey | Fixed clipped / raw item-mean multiplier | Fixed mean CI width ratio | 300-label human / same-sample coverage | 150-label human / same-sample / split coverage |
| --- | ---: | ---: | ---: | ---: |
| anes2020 | 1.027483120 / 1.041555066 | 0.980648508 | 81.0663% / 81.0816% | 74.3265% / 74.2500% / 74.3878% |
| nhanes2011_adults | 1.033130187 / 1.037073844 | 0.982285480 | 94.7596% / 94.6442% | 91.1106% / 90.7885% / 90.8990% |
| recs2020 | 1.109052181 / 1.110993112 | 0.952094101 | 85.9371% / 86.0723% | 81.0126% / 81.1321% / 81.2704% |

The fixed 62-item clipped multiplier has mean 1.061062038579, median 1.042230552655, minimum 1.000000000000 and maximum 1.354080977422. The raw item-mean ratios have mean 1.066844198621, median 1.047556178865, minimum 1.000000000000 and maximum 1.354080977422; 0 of 62 items have raw means below one. The fixed mean width ratio is 0.970176050227. The raw and clipped means have different category denominators: 71 undefined raw categories are excluded, whereas the toolkit assigns them its displayed convention.

Across 12,400 item-trials at n=300, the same-sample raw item-mean ratio has mean 1.063334114669, median 1.040156676238, minimum 1.000000000000 and maximum 1.581806719016; 0 item-trials are below one. The split-sample raw ratio has mean 1.040149042102, median 1.032702584258, minimum 0.000000000000 and maximum 1.678764621393; 2252 defined item-trials are below one. The matched 150-label same-sample raw mean is 1.074164205724. Split-sample raw ratios below one therefore occur in this experiment.

The coverage denominator is 72,200 category-trials. At n=300, human-only coverage is 62927/72200 (87.156510%) and same-sample PPI coverage is 62949/72200 (87.186981%). At the matched 150 estimation labels, human-only / same-sample / split coverage is 82.106648% / 82.045706% / 82.175900%. These measured rates are below the nominal 95%, including for human-only normal intervals.

The summary includes equal-item means, medians, minima and maxima; per-survey results; counts below one; and all 62 item summaries. It aggregates categories equally within each item, then items equally. Coverage pools category-by-trial indicators and is pointwise rather than simultaneous. Raw ratios with zero PPI standard error are undefined and excluded from raw averages. A zero human standard error with positive PPI standard error gives raw ratio zero and remains included. Width ratios with zero human standard error are undefined. All categories remain in coverage denominators. The toolkit's own zero-error convention is retained in its clipped readout. Normal intervals use z=1.96, without a finite-population variance correction, and retain endpoints outside [0,1]. Rare-category undercoverage and randomness in estimated coefficients are visible in the empirical coverage, rather than removed from the denominator. Trials share a fixed fitted model and fixed public table; category indicators are dependent, so category-trial counts are not independent binomial sample sizes.

The earlier rounded RECS peak 1.36x and ANES mean 1.05x did not ship with an exact prediction/sampling recipe. The current summary identifies those values as historical and supplies a separate fully specified experiment. The README's current numerical claims use the latter experiment. The preserved overview illustrations retain their historical annotations. None of these measurements implies a universal absence of precision loss or verified fieldwork savings at a fixed coverage target. Coverage and raw variance ratios should be assessed together before using `interview_budget_plan`.

## Batch operations, matching, priors and the rule boundary

### Batch dependence and enabled switches

[engine_v64/finite_pop_raking.py](../engine_v64/finite_pop_raking.py) contains capacity balancing built from whole-batch X GIVEN wave counts. Its `Capacity` constructor counts anonymous covariate signatures in both waves. Its groupwise raking computes constraints for a query group and projects the joint `p[rest]` block onto those constraints. When enabled, these operations depend on batch size and composition; they are not independent row-by-row predictions.

The preserved file explicitly sets `CAPACITY_ENABLED=False`, `RAKING_ENABLED=False` and `CONSENSUS_ENABLED=False`. The corresponding `Capacity` construction is conditional in `engine_v64/cross_round.py`. This release documents the implemented operations without asserting that these disabled branches executed in the submitted run. The enabled calibration code also includes groupwise query projection in `engine_v64/propagate_structural_gates.py`; the pipeline should therefore be treated as batch-transductive. A one-row call is not generally interchangeable with a complete survey-batch call.

### Anonymous cross-wave correspondence

[engine_v64/main.py](../engine_v64/main.py#L1491) contains a guarded call to `twin_identity.exact_pairs`. The routine compares raw GIVEN covariates, excluding wave, and forms opposite-wave anonymous row correspondences for signatures unique within each wave. The preserved switch `V79_K2=False` disables this exact-pair branch, and `cross_round` is in the engine's disabled set. Related matching/coupling code includes Sinkhorn margin matching in `engine_v64/propagate_structural_gates.py`; that routine couples predicted parent category distributions and is not an external identity lookup. Exact-pair matching and Sinkhorn category coupling are distinct mechanisms, so an enabled category-coupling operation does not establish that exact-pair matching ran.

These implementations use anonymous GIVEN covariates within the supplied matrix and visible outcomes for calibration. They contain no external identity table, assign no names or external personal identifiers, and perform no external individual identity resolution. An anonymous signature correspondence is a modeling hypothesis rather than proof that two rows represent the same person or household. This description does not convert an implemented but disabled branch into an executed one.

### Public aggregate priors

[survey_prior_data.py](../survey_prior_data.py) and the survey-specific copies store aggregate probabilities from published first-party survey reports. These are aggregate report quantities, distinct from respondent-level records. The numerical tables are bundled with the inference source and read locally; their use requires zero runtime network access. The submission manifest binds these prior tables to the archive's bytes. Report percentages may use weights or different denominators and are model inputs rather than exact hidden response counts.

### Published wording

The [competition website rules](https://simulacrabench.org/#rules), read on 2026-11-23, state: “Code can train on the visible rows of the matrix before predicting.” The [public starter README](https://github.com/SituatedEvals/public/blob/main/README.md) states that there is no runtime training hook and that training must happen offline. These are different descriptions of runtime fitting. The submitted predictor fits on supplied visible rows and uses batch-level GIVEN statistics, following the website's visible-row description. This document records the implementation and wording difference; it does not assert an organizer adjudication. No hidden partner microdata is used in the scripts or distributed with this release.

## Output contract and execution completeness

The assignment to `LAST_REPORT` at [engine_v64/main.py:1939](../engine_v64/main.py#L1939), and analogous assignments in sibling engines, sets `state="done"`, `reason="complete"`, `passed=True` and `runtime_healthy=True` after constructing per-query probability vectors. In this implementation those flags describe the valid-simplex output contract. They do not prove that every optional arm, all five folds or every post-processing stage completed.

Timeouts and caught exceptions can lead the engine to use the latest safe cached predictions or marginal predictions. Partially completed work is not equivalent to complete model coverage. The top-level flags do not distinguish those execution histories, and an exception caught inside the engine does not escape to a caller.

[inspect_runtime_diagnostics.py](inspect_runtime_diagnostics.py) calls the unchanged `main.predict(frame, schema)` and independently checks vector count, dimensions, finite values, nonnegativity and normalization. It exposes `LAST_REPORT["coverage"]`, fold reports, per-item arm counts and explicitly observed component evidence. Process peak RSS is a lifetime high-water mark, not the H100 reference's process-tree PSS. Wall time includes imports performed by the wrapper. `exception_type` records escaping exceptions only; a null value does not establish that the engine caught no exceptions internally.

`output_contract_valid` and `full_pipeline_completed` are separate fields. Known short-table execution is incomplete with respect to the default TabPFN/Kumo five-fold scope even when every output is valid. Where stage evidence is missing, completeness is null rather than inferred from the contract flags. The wrapper leaves all inference source files unchanged.
