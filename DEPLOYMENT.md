# Passive deployment profile (initial integration)

## Selected default target

Because no actual host or exporter was supplied, this repository uses a conservative reference profile, not a claim about the user's infrastructure:

- Host OS: Ubuntu Server 24.04 LTS (64-bit), dedicated VM or sensor host.
- Ingestion: HTTPS POST from a trusted flow exporter/adapter using CICFlowMeter-compatible feature names and units.
- Alert destination: HTTPS webhook with HMAC-SHA256 request signing; local JSONL spool is retained as the durable first write.
- Mode: passive detection only. No packet blocking, firewall changes, or automated response.

### Important schema constraint

The model was trained on CICFlowMeter-style flow features. Raw Zeek `conn.log` records are **not** interchangeable with that schema. Do not point Zeek JSON directly at this endpoint. A separately validated adapter must map and unit-test every feature semantically (including direction, duration, byte/packet counters, and missing-value conventions) before sending records. The endpoint rejects unknown feature names and fills absent model features with null for the model's fitted preprocessing; schema coverage must still be measured before use.

## Service interface

Run only with a trusted model artifact produced by this repository. Joblib artifacts can execute code when deserialized; never load an artifact from an untrusted source. Ingest authentication now supports named producer principals with unique bearer credentials and an explicit `flows:write` authorization scope; unknown credentials receive 401 and authenticated principals without the required scope receive 403. Legacy single-token mode remains for compatibility and should be replaced with per-producer principals before a pilot.

Required environment:
- `FLOWAI_INGEST_PRINCIPALS`: JSON map of producer identities to unique random bearer tokens (32+ characters) and explicit scopes, for example `{"sensor-a":{"token":"<secret>","scopes":["flows:write"]}}`. Each producer has a separately revocable credential. The legacy `FLOWAI_INGEST_TOKEN` is accepted only as a single-principal compatibility fallback.
- `FLOWAI_WEBHOOK_SECRET`: random HMAC secret, at least 32 characters, if webhook delivery is enabled.
- `FLOWAI_WEBHOOK_URL`: HTTPS webhook endpoint, optional.
- `FLOWAI_TLS_CERT` and `FLOWAI_TLS_KEY`: TLS certificate/key paths for non-loopback binding.

Example:

```bash
export FLOWAI_INGEST_TOKEN="$(openssl rand -hex 32)"
export FLOWAI_WEBHOOK_SECRET="$(openssl rand -hex 32)"
export FLOWAI_WEBHOOK_URL="https://siem.example.invalid/flow-alerts"
export FLOWAI_TLS_CERT="/etc/flowai/tls/fullchain.pem"
export FLOWAI_TLS_KEY="/etc/flowai/tls/privkey.pem"
python live_service.py --artifact artifacts/intrusion_model.joblib --host 0.0.0.0 --port 8443
```

Send a JSON request to `POST /v1/flows` with `Authorization: Bearer <token>` and `Content-Type: application/json`:

```json
{"flows":[{"Destination Port":443,"Flow Bytes/s":1200.0}]}
```

Each request is limited to 1 MiB and 100 flows. The service has a bounded concurrency gate. Only attack alerts are written to the local JSONL spool (file mode 0600); raw flow records are not copied into alert events. Webhook alerts include an `X-FlowAI-Signature: sha256=...` HMAC and `Idempotency-Key`.

## Operational limitations requiring real environment validation

- Webhook delivery is synchronous and bounded by a short request timeout. Failures remain in the local spool and are counted in the response; this initial service does not implement an automatic retry worker or guaranteed remote delivery. Monitor delivery-failure counts and build/validate a replay process before relying on the SIEM.
- Protect the spool with encrypted storage, disk monitoring, retention controls, backups, and restricted service-account permissions.
- Put the service behind a hardened reverse proxy or private network, restrict source IPs, rotate secrets, and use a secrets manager. Do not expose the endpoint directly to the public internet.
- Configure a systemd unit, non-root account, firewall rules, resource limits, log rotation, monitoring, and alerting before a pilot.
- Test certificate rotation, token rotation, replay/duplicate handling, webhook outage, DNS failure, disk-full, process restart, queue/backpressure behavior, sustained soak, and recovery on the actual hardware.
- The included unit tests validate service primitives only. They do not validate a real exporter, TLS deployment, real SIEM, production hardware, adversarial traffic, or availability.
- Start with a time-boxed passive shadow pilot and human review. Never enable automatic blocking from this model.

## Release gate remains separate

The cross-dataset run #50111823501 did not pass: CIC-IDS2017 holdout false-positive rate was 3.63% (target <=1%); CIC-IDS2018 was 0.28%. CIC attack recall was 99.94% and 100%, respectively, with 100% reported feature coverage. The mixed model report also marks the additional-independent-dataset and operational-security gates as failed. The separate UNSW-NB15 run is a within-UNSW benchmark, not cross-dataset transfer evidence.

This integration does not change the model release status. Do not deploy for production decisions until model-quality gates and the real deployment tests above pass.


## Deployment preparation for a user-supplied host (not yet deployed)

The actual target host has not been identified or made accessible. The following is a host-neutral preparation checklist; it is not evidence of a live deployment. Adapt service management, firewall, secret storage, and monitoring to the selected provider/OS.

1. Provision a dedicated, supported 64-bit Linux host or VM in a private network. Do not expose the ingestion port directly to the public internet.
2. Create a non-root service account and a dedicated application directory. Install the repository's pinned Python dependencies in an isolated virtual environment; do not run from a developer account.
3. Transfer the reviewed application code and a trusted, checksum-verified model artifact. Joblib files must be treated as executable trusted input.
4. Configure the bearer token, optional webhook HMAC secret, webhook URL, and TLS certificate/key through the host's secret manager or protected environment file. Never commit secrets or paste them into chat.
5. Configure the service under the host's supervisor (for Linux, systemd), with restart policy, least privilege, resource limits, protected logs, and a private spool directory. Restrict ingress to the approved flow producer and egress to the alert destination.
6. Validate TLS, authentication failures, token rotation, request-size and batch limits, schema rejection, alert signatures, duplicate/idempotency behavior, webhook outage, spool permissions, disk-full behavior, restart recovery, and delivery replay.
7. Run an isolated synthetic test, then a passive shadow pilot with a known-good flow exporter. Measure sustained throughput, p50/p95/p99 latency, CPU/memory/disk, queue/backpressure, packet/flow loss upstream, and recovery after host/network failures.
8. Keep alerting passive and human-reviewed. Do not enable traffic blocking or automated response.

Before a real test, the owner must supply the host/provider and OS, an authorized deployment route (for example SSH through a controlled session or an approved deployment agent), the flow exporter and exact feature schema/version, and the alert destination. Provide access through the platform's secure connection mechanism; do not send passwords, private keys, API tokens, or webhook secrets in this conversation. If any of these are unavailable, only offline checks can be claimed.

The service consumes already-aggregated CICFlowMeter-compatible flow JSON. It does not capture raw packets and does not convert arbitrary Zeek `conn.log` or NetFlow/IPFIX records. A validated exporter/adapter is a prerequisite. The current webhook sender is synchronous; failures are left in the local spool and require monitored replay. A durable retry worker and end-to-end SIEM delivery guarantee are not implemented.
