# Production architecture and release gate

## Current status

This repository is an evaluated academic prototype, not a production network intrusion detection service. The independent CIC-IDS2017 capture evaluation currently reports 64.09% attack recall, 99.31% precision, and 20,333 missed attacks out of 56,620 attacks. That miss rate is a release blocker. Passing unit tests or GitHub Actions does not change this assessment.

## Target deployment architecture

1. **Telemetry collection:** ingest flow records from a supported sensor such as Zeek or an approved NetFlow/IPFIX exporter. Do not run packet capture with elevated privileges inside the model process.
2. **Schema and quality gateway:** authenticate producers, validate required fields and units, reject malformed or out-of-range records, attach event time and source identity, and quarantine invalid data.
3. **Feature pipeline:** version the feature schema and preprocessing transformations. Prevent training-serving skew by reusing the same tested transformation code.
4. **Inference service:** load a signed/versioned model artifact, expose a bounded internal API, apply explicit timeouts and resource limits, and return prediction, calibrated score, model version, and feature-schema version.
5. **Alert pipeline:** send detections to a durable queue/SIEM adapter with deduplication, severity policy, evidence, and trace IDs. Human review is required before any containment action.
6. **Observability:** record latency, throughput, error rate, score distribution, drift indicators, alert volume, and reviewed false positives/negatives. Protect logs from storing credentials or unnecessary packet payloads.
7. **Operations:** deploy in a restricted network segment, use TLS and workload identity, rotate secrets, pin dependencies, back up model/configuration artifacts, and document rollback to the previous model.

## Safety boundary

Initial deployment must be **offline or shadow-only**. Do not automatically block traffic or modify firewall rules. A later active-response phase requires separately approved policy controls, rate limits, an emergency disable switch, audit trails, and measured false-positive impact.

## Required release evidence

- Independent, chronological and cross-network evaluation; never tune thresholds on the final holdout.
- Recall and precision broken down by attack family, plus false positives per million benign flows.
- A documented operating point approved by the security owner; report the recall/false-positive trade-off, not accuracy alone.
- Repeated-seed confidence intervals, calibration, drift tests, and evaluation on a second dataset or environment.
- Tests for missing columns, duplicate columns, NaN/Inf, extreme values, schema changes, malformed records, and large batches.
- Load/soak tests for expected throughput, p95/p99 latency, memory, CPU, and graceful overload.
- API authentication/authorization, TLS, secret handling, dependency audit, static analysis, and incident/rollback runbooks.

## Current blockers

- Attack recall remains 64.09%; the beta=10 threshold experiment did not change the independent threshold or metrics and was rejected.
- No verified production sensor ingestion, authenticated inference API, durable alert delivery, or SIEM integration.
- No production load, drift, operational failover, or incident-response validation.

Do not promote this repository to production until every release-evidence item is measured and reviewed.
