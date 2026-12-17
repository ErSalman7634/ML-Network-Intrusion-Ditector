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

Run only with a trusted model artifact produced by this repository. Joblib artifacts can execute code when deserialized; never load an artifact from an untrusted source.

Required environment:
- `FLOWAI_INGEST_TOKEN`: random bearer secret, at least 32 characters.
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
