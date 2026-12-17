# Release hardening and cross-dataset validation

## Current release status

**Not approved for production.** The detector remains an offline research/academic prototype. A mixed CIC-IDS2017 + CIC-IDS2018 experiment previously improved attack recall on separate captures, but CIC-IDS2017 false-positive rate remained above the 1% release target. The latest completed workflow calibrates one global threshold on independent labelled calibration captures and evaluates separate untouched holdouts. The December 17, 2026 results still fail multiple release gates; no production approval is claimed. Do not deploy it to block traffic or make unattended security decisions.

## Cross-dataset experiment

The `release_pipeline.py` utility trains on CIC-IDS2017 and CIC-IDS2018 training captures and evaluates the model on separate captures. Its zero-shot threshold is selected only from an internal training split. Repeat `--calibration-dataset NAME=FOLDER` for each independent labelled calibration domain. The pipeline selects the maximum of the per-domain thresholds, each chosen to meet the 1% calibration FPR budget. Calibration captures must be separate from training and final test captures. Reports retain zero-shot and calibrated metrics; threshold adaptation is not zero-shot generalization.

Install dependencies and prepare data folders:

```text
data/
  cicids2017_train/       # CIC-IDS2017 training captures only
  cicids2017_calibration/ # labelled independent calibration capture(s), not used for fitting/final metrics
  cicids2017_holdout/     # untouched capture(s), never used for fitting or calibration
  cicids2018_train/       # separate CIC-IDS2018 training capture(s)
  cicids2018_calibration/ # labelled independent calibration capture(s), not used for fitting/final metrics
  cicids2018_holdout/     # untouched CIC-IDS2018 capture(s)
  unsw_nb15_holdout/      # optional independent dataset
```

Run the experiment:

```bash
python release_pipeline.py train-evaluate \
  --train-dir data/cicids2017_train \
  --test-dataset CIC-IDS2017=data/cicids2017_holdout \
  --test-dataset CIC-IDS2018=data/cicids2018_holdout \
  --test-dataset UNSW-NB15=data/unsw_nb15_holdout \
  --calibration-dataset CIC-IDS2017-calibration=data/cicids2017_calibration \\
  --calibration-dataset CIC-IDS2018-calibration=data/cicids2018_calibration \
  --artifact artifacts/intrusion_model.joblib \
  --report reports/release_evaluation.json
```

Repeat `--test-dataset NAME=FOLDER` for every independent dataset. Each CSV must contain a `Label` or `Class` column; use `--label-column` when a dataset uses a different name. UNSW-NB15 files with numeric `label` values (0=benign, 1=attack) are handled explicitly; when `attack_cat` is present it is retained for per-category reporting and excluded from model features. Other datasets with numeric targets must be checked against their source documentation before evaluation. Feature columns are aligned to the training schema; absent target features become missing and are imputed by the training-fitted pipeline. Numeric features use median imputation; categorical fields use most-frequent imputation and one-hot encoding with unknown-category handling. Identifier columns such as `id`, IP addresses, and timestamps are excluded. This is a baseline harmonization strategy, not proof that semantically different features are equivalent. Confirm feature definitions/units before interpreting results.

The report includes zero-shot and calibrated binary metrics, confusion matrices, per-attack-label counts, missed detections, per-category recall, feature-schema coverage, class-conditional score quantiles, and descriptive threshold operating points. It also emits explicit pass/fail results for recall, false-positive-rate, category, additional-dataset, and operational-readiness gates. Operational security/reliability remains failed until separately validated in the intended deployment environment. The automated operational workflow currently covers synthetic offline CSV latency, load, concurrency, and malformed-input recovery only. CodeQL and dependency auditing are useful static checks, not proof of secure live ingestion, authentication, authorization, network isolation, alert delivery, secrets handling, sustained availability, or incident recovery. The calibration set must be a distinct labelled capture; do not reuse it as a test set. A calibrated result is target-domain threshold adaptation, not zero-shot generalization. Attack labels are preserved for reporting while the model remains binary (Benign vs Attack). It does not provide reliable multiclass attack-family classification.

## Model persistence and offline inference

The training command writes a versioned joblib bundle containing the fitted preprocessing/model pipeline, ordered feature names, threshold, and training metadata. Only load artifacts you created or otherwise trust: joblib uses Python object deserialization.

Run local CSV inference:

```bash
python release_pipeline.py infer \
  --artifact artifacts/intrusion_model.joblib \
  --input data/new_flows.csv \
  --output predictions.csv \
  --alerts-jsonl reports/alerts.jsonl
```

The optional alert log is local JSONL and records row number, score, and threshold; it deliberately omits raw flow fields. Training and evaluation are restricted to local CSV files capped at 8 GiB per file and deterministically sampled to at most 100,000 rows per file. Offline inference streams the entire input CSV in bounded chunks, so it does not silently truncate a file at the training sample limit. This is **not** live packet capture, a network listener, an alert-delivery service, or automated response. Integrate only with a separately reviewed, authenticated flow exporter and a monitored alert transport before any deployment.

## Additional independent datasets

Recommended external validation sources:
- CIC-IDS2018: cross-year CIC dataset; retain a complete capture/day as an untouched test set.
- UNSW-NB15: different collection environment and feature schema; map features deliberately and document excluded/incompatible fields.
- CSE-CIC-IDS2018 / other independently collected flow datasets may be used as further stress tests where licensing and access permit.

Do not combine rows from the same capture across train and test. Do not tune thresholds on any holdout dataset. Record exact source URLs, dataset versions, file hashes, sample counts, feature mappings, and sampling seeds with each benchmark. The pipeline streams each CSV in 25,000-row chunks and keeps a deterministic uniform random-key sample of up to 100,000 rows per file (seed 42), avoiding the bias of taking only the first rows. Individual CSV files up to 8 GiB are accepted. Each evaluation report records source/evaluated row counts and sampling method. The SHA-256 hashes of source files should be retained in the benchmark provenance artifact.

## Release gates (proposed minimums; not yet demonstrated)

A release candidate must satisfy every gate on frozen, independently held-out data:

| Gate | Minimum |
|---|---:|
| Attack recall, CIC-IDS2017 capture holdout | >= 95% |
| Attack recall, CIC-IDS2018 holdout | >= 90% |
| Attack recall, each attack category with >= 100 examples | >= 85% |
| False-positive rate on benign traffic, each dataset | <= 1% |
| Independent datasets | The same candidate model must be evaluated on CIC-IDS2017 + CIC-IDS2018 + at least one additional dataset with documented feature harmonization |
| Reproducibility | same pinned environment/config produces equivalent metrics and artifact metadata |
| Inference | schema validation, missing/extra feature handling, full-file chunked inference, a 25,000-row latency smoke test, and atomic-output failure-recovery tests |
| Operational security | authenticated ingestion, encryption in transit/at rest as applicable, access controls, audit logs, retention policy |
| Reliability | load/latency targets, backpressure, restart/recovery, malformed input, disk-full and dependency-failure tests |

Report confidence intervals and sample counts, not just point estimates. If a category has fewer than 100 examples, report it separately and do not claim it passed the category gate. These are proposed project gates, not an industry certification or guarantee of security.

## Live deployment is a separate milestone

Do not enable packet capture or automated blocking as part of this offline release. Before live ingestion, specify the exporter/protocol, authentication, TLS, schema/version validation, rate limits, queue bounds, privacy/retention controls, alert destination, deduplication, and incident ownership. Test failure recovery and load in an isolated environment. Start in passive shadow mode and require human review of alerts.

## Benchmark interpretation

A high ROC-AUC does not compensate for poor recall at the deployed threshold. Publish precision, recall, F1, false-positive rate, confusion matrix, per-family recall, confidence intervals, and missed-attack counts for each independent dataset. Never tune on the test set to meet the release gates.

## Automated CIC-IDS2018 benchmark workflow

The `.github/workflows/cross-dataset-benchmark.yml` workflow downloads two CIC-IDS2017 training captures, a separate CIC-IDS2017 holdout, and two distinct CIC-IDS2018 daily captures from the official CIC AWS open-data bucket. It first evaluates a CIC-IDS2017-only baseline, then trains a mixed model using the CIC-IDS2017 training captures plus the Friday 16 February CIC-IDS2018 capture, and tests both models on untouched CIC-IDS2017 Friday and CIC-IDS2018 Wednesday 14 February captures. It also runs a separate UNSW-NB15 official train/test benchmark. All source hashes, reports, and model artifacts are uploaded as a GitHub Actions artifact. Trigger it from Actions → Cross-dataset intrusion benchmark → Run workflow, or through its pull-request path filter.

The CIC-IDS2018 CSV collection is approximately 6.4 GiB in total, so the workflow intentionally selects one documented daily capture rather than mirroring the entire dataset or placing datasets in Git history. The selected capture is a cross-dataset stress test, not full-dataset coverage. For full CIC-IDS2018 coverage, run the same pipeline against all processed daily CSV files on a machine with sufficient storage and time.

The workflow uses a pinned public mirror of the UNSW-NB15 train/test partitions because GitHub-hosted runners received HTTP 403 from the official SharePoint download endpoint (the official folder is publicly viewable/downloadable in a browser). It verifies both file SHA-256 hashes and the documented row counts, records the original [UNSW research dataset page](https://research.unsw.edu.au/projects/unsw-nb15-dataset) plus the exact mirror revision, and trains/tests a separate UNSW-NB15 model. This validates the pipeline and numeric-label/category handling on a third dataset. It is a within-UNSW train/test result, not evidence that a CIC-trained model transfers to UNSW; feature semantics differ substantially and must not be treated as interchangeable. The mirror is a convenience copy, not the canonical data host.


## Follow-up calibration and attack-family experiment

The December 17 benchmark exposed calibration-domain shift on the CIC-IDS2017 Friday DDoS holdout and weak UNSW-NB15 Fuzzers recall. The follow-up experiment therefore:
- Adds the separate CIC-IDS2017 Friday-morning capture to calibration alongside Thursday WebAttacks. Friday-afternoon DDoS remains the untouched holdout.
- Splits the official UNSW-NB15 training partition into a stratified model-training subset and a separate calibration subset. The official UNSW test partition remains untouched.
- Enables attack-family-balanced sample weights for UNSW training so the Fuzzers family is not represented only through the binary attack class.
- Records each domain's selected calibration threshold in the report. Calibration remains threshold-only; it does not fit the model or inspect the final holdout.

These are controlled experiments, not presumed fixes. The next workflow run must establish whether Fuzzers recall improves without exceeding the 1% FPR limit. If the category-balanced model still fails, investigate feature semantics and category score distributions before making another modelling change.

## December 17 cross-dataset benchmark outcome

The completed GitHub Actions run [#50043863769](https://github.com/ErSalman7634/ML-Network-Intrusion-Ditector/actions/runs/50043863769) passed its automation steps and uploaded reproducible reports/models, but it did **not** pass release gates. The mixed CIC-IDS2017 + CIC-IDS2018 model achieved:

| Holdout | Attack recall | False-positive rate | Accuracy | Feature coverage |
|---|---:|---:|---:|---:|
| CIC-IDS2017 Friday DDoS capture | 64.84% | 0.65% | 79.42% | 60.18% |
| CIC-IDS2018 Wednesday capture | 100.00% | 86.75% | 44.74% | 33.82% |

The CIC-IDS2018 model caught the sampled attacks only by flagging most benign traffic. CIC-IDS2017 recall also remained below its 95% target. The capture schemas were substantially incomplete relative to the training schema (45 missing features in both holdouts), so these results are not acceptable evidence of cross-dataset generalization. The separate UNSW-NB15 train/test run evaluated all 82,332 test rows and achieved 99.99% attack recall, 42.65% false-positive rate, and 80.83% accuracy; it validates the pipeline on UNSW's own feature schema, not transfer from CIC.

A 90% minimum feature-schema-coverage release gate has now been added. These results fail that gate as well as the recall/FPR gates. The PR remains a research hardening change, not a production release. The next modelling milestone is explicit, semantically verified CICFlowMeter feature harmonization and retraining—not lowering the alert threshold.


## December 17 follow-up diagnosis and corrective run

The completed run [#50116756941](https://github.com/ErSalman7634/ML-Network-Intrusion-Ditector/actions/runs/50116756941) reported these mixed-model holdout metrics: CIC-IDS2017 attack recall 99.94% / FPR 3.63%; CIC-IDS2018 recall 100.00% / FPR 0.28%. Both captures had 100% feature-name coverage, but that is not semantic equivalence. CIC-IDS2017 benign score quantiles show a long high-score tail (99th percentile 0.1313) compared with its calibration-selected threshold 0.0549. The holdout operating-point diagnostics show that raising the threshold to 0.15 would bring its FPR below 1% while retaining 99.88% recall on that capture, but the same global threshold reduces CIC-IDS2018 recall to 75.17%. This is evidence of cross-capture score-distribution shift, not a safe global-threshold fix. The final holdout operating points are diagnostic evidence only and must not be used for tuning.

The UNSW report showed Fuzzers recall 56.40% (2,643/6,062 missed) and FPR 8.96%. Its calibration score diagnostics need to be inspected alongside training-family counts before another modelling change. Code review also found a data-isolation defect in the previous workflow: it created an 80/20 official-training/model-calibration split but mistakenly pointed `--train-dir` at the original full training directory. The calibration partition therefore overlapped model fitting. The workflow has now been corrected to train only from `data/unsw_nb15_train_model`, leaving `data/unsw_nb15_calibration` independent. The final official UNSW test partition remains untouched.

The pipeline now records calibration benign/attack score quantiles, per-family calibration recall and score quantiles, calibration FPR/recall at the selected threshold, and actual training attack-family counts. These diagnostics are designed to guide the next model experiment using training/calibration data only. The follow-up run must be used to assess the corrected split; previous UNSW metrics are not a valid independent-calibration result. Release gates remain unchanged: FPR <= 1%, CIC-IDS2017 recall >= 95%, CIC-IDS2018 recall >= 90%, and >= 85% recall for each attack family with at least 100 holdout examples.


## December 17 targeted calibration and UNSW Fuzzers experiment

The corrected benchmark report showed that pooled CIC calibration allowed a single large capture to mask a higher-scoring benign tail in another capture. Calibration now computes an independent 1% FPR-constrained threshold for every calibration CSV and uses the maximum within that named domain. The report records each capture's threshold, benign/attack counts, calibration FPR, and attack recall. This uses calibration captures only; no final holdout score or label selects a threshold.

The UNSW category-balanced training experiment now applies a 3x multiplier to the Fuzzers family after equal aggregate family weighting. This is a targeted hypothesis because Fuzzers calibration recall remained low (34.20%) despite 10,384 training rows. The calibration threshold remains selected from the separate calibration partition. This multiplier is experimental, not a claim of improved holdout performance. The untouched official UNSW test partition remains evaluation-only.

Release gates are unchanged. The next workflow result must demonstrate whether the targeted weighting improves Fuzzers calibration and holdout recall while keeping FPR <= 1%. CIC per-capture calibration must also be assessed on untouched holdouts; if the capture shift persists, do not tune from those holdouts.


## December 17, 2026 latest benchmark — run #50122268514

The latest completed cross-dataset workflow [#50122268514](https://github.com/ErSalman7634/ML-Network-Intrusion-Ditector/actions/runs/50122268514) completed all automation steps and uploaded its evidence, but **the release gates failed**. The report is in the `intrusion-cross-dataset-benchmark` artifact.

| Evaluation | Attack recall | False-positive rate | Required |
|---|---:|---:|---|
| Mixed CIC-IDS2017 + CIC-IDS2018 model, CIC-IDS2017 holdout | 0.00% | 0.0046% | Recall >=95%; FPR <=1% |
| Mixed CIC-IDS2017 + CIC-IDS2018 model, CIC-IDS2018 holdout | 0.00% | 0.00% | Recall >=90%; FPR <=1% |
| Separate UNSW-NB15 model, official test partition | 88.20% overall | 3.86% | FPR <=1%; each attack family >=85% |

The mixed-model calibration selected threshold `0.9986100607920686`. CIC-IDS2017 Friday-morning calibration selected that threshold because its maximum benign score was an extreme outlier; at that threshold its calibration attack recall was 0%. The Thursday WebAttacks calibration capture independently selected `0.05492255486047369` and achieved 96% calibration recall at 0.83% FPR. CIC-IDS2018 calibration selected `0.05096611276395036` and achieved 53.62% calibration recall at 0.94% FPR. Taking the maximum across capture-specific thresholds is therefore excessively conservative and collapses holdout recall. Do not tune against the untouched holdout; redesign calibration using independent, representative captures and report per-capture operating points.

The separate UNSW-NB15 evaluation achieved 39.81% Fuzzers recall (2,413 detected / 6,062; 3,649 missed), below the 85% family gate. The 3x Fuzzers sample-weight experiment did not fix this. Overall UNSW false-positive rate was 3.86%. The CIC-IDS2017-only baseline also failed its recall target (67.17% recall at 0.676% FPR). A successful Actions conclusion means the benchmark executed successfully, not that the model passed.

Feature schema coverage was 100% for the mixed-model holdouts, so the dominant issue in this run is not missing columns alone. Score calibration/domain shift and class/category discrimination remain unresolved. High ROC-AUC and diagnostic holdout thresholds do not override deployed-threshold recall/FPR gates.

**Decision:** PR #17 remains open and unmerged; `main` remains at `ed1be34807b361b187d07354328b4d2829a36201`. Do not release this model for production or enable automatic blocking. Next model work must use training-internal validation and independent calibration data, with final holdouts kept sealed.
