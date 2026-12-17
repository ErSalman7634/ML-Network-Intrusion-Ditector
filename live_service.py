"""Passive HTTPS flow-scoring service for trusted CICFlowMeter-compatible producers.

This service scores already-aggregated flow records; it does not capture packets,
block traffic, or translate Zeek conn.log fields into CICFlowMeter features.
"""
from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import os
from pathlib import Path
import secrets
import ssl
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.error import URLError
from urllib.request import Request, urlopen
from uuid import uuid4

import joblib
import pandas as pd

MAX_BODY_BYTES = 1_048_576
MAX_BATCH_ROWS = 100
MAX_WORKERS = 8


def _required_env(name: str) -> str:
    value = os.environ.get(name, "")
    if len(value) < 32:
        raise RuntimeError(f"{name} must be set to a random secret of at least 32 characters")
    return value


def _validate_record(record, feature_names):
    if not isinstance(record, dict):
        raise ValueError("Each flow must be a JSON object")
    if not record:
        raise ValueError("Flow record cannot be empty")
    if any(not isinstance(k, str) for k in record):
        raise ValueError("Feature names must be strings")
    unknown = set(record) - set(feature_names)
    if unknown:
        raise ValueError("Unknown features: " + ", ".join(sorted(unknown)[:10]))
    return {name: record.get(name) for name in feature_names}


def score_batch(bundle, records):
    if not isinstance(records, list) or not 1 <= len(records) <= MAX_BATCH_ROWS:
        raise ValueError(f"flows must contain 1 to {MAX_BATCH_ROWS} records")
    names = bundle.get("feature_names")
    if not isinstance(names, list) or not names:
        raise ValueError("Model artifact has no feature schema")
    rows = [_validate_record(row, names) for row in records]
    frame = pd.DataFrame(rows, columns=names)
    scores = bundle["model"].predict_proba(frame)[:, 1]
    threshold = float(bundle["threshold"])
    now = time.time()
    return [
        {
            "event_id": str(uuid4()),
            "timestamp_unix": now,
            "prediction": "attack" if float(score) >= threshold else "benign",
            "score": float(score),
            "threshold": threshold,
        }
        for score in scores
    ]


def append_alerts(path: Path, alerts):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    try:
        with os.fdopen(fd, "a", encoding="utf-8") as stream:
            for alert in alerts:
                stream.write(json.dumps(alert, separators=(",", ":"), allow_nan=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
    except Exception:
        raise


def deliver_webhook(url: str, secret: str, alert: dict, timeout: float = 3.0):
    if not url.startswith("https://"):
        raise ValueError("Alert webhook must use HTTPS")
    body = json.dumps(alert, separators=(",", ":"), allow_nan=False).encode()
    signature = hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()
    request = Request(
        url, data=body, method="POST",
        headers={
            "Content-Type": "application/json",
            "X-FlowAI-Signature": "sha256=" + signature,
            "Idempotency-Key": alert["event_id"],
        },
    )
    with urlopen(request, timeout=timeout) as response:
        if not 200 <= response.status < 300:
            raise URLError(f"Webhook returned HTTP {response.status}")


def load_ingest_principals():
    """Load per-producer bearer credentials and explicit endpoint scopes.

    FLOWAI_INGEST_PRINCIPALS is a JSON object keyed by principal name:
    {"sensor-a":{"token":"<32+ chars>","scopes":["flows:write"]}}
    The single-token variable remains as a compatibility-only default principal.
    """
    configured = os.environ.get("FLOWAI_INGEST_PRINCIPALS", "")
    if not configured:
        token = os.environ.get("FLOWAI_INGEST_TOKEN", "")
        if len(token) < 32:
            raise RuntimeError(
                "Set FLOWAI_INGEST_PRINCIPALS or a legacy FLOWAI_INGEST_TOKEN "
                "with a random secret of at least 32 characters"
            )
        return {"default": {"token": token, "scopes": frozenset({"flows:write"})}}
    try:
        raw = json.loads(configured)
    except json.JSONDecodeError as exc:
        raise RuntimeError("FLOWAI_INGEST_PRINCIPALS must be valid JSON") from exc
    if not isinstance(raw, dict) or not raw:
        raise RuntimeError("FLOWAI_INGEST_PRINCIPALS must be a non-empty JSON object")
    principals = {}
    seen_tokens = set()
    for name, entry in raw.items():
        if not isinstance(name, str) or not name or not isinstance(entry, dict):
            raise RuntimeError("Each ingest principal must have a non-empty name and object config")
        token = entry.get("token")
        scopes = entry.get("scopes")
        if not isinstance(token, str) or len(token) < 32:
            raise RuntimeError(f"Ingest principal {name!r} requires a 32+ character token")
        if token in seen_tokens:
            raise RuntimeError("Each ingest principal must use a unique bearer token")
        if not isinstance(scopes, list) or not scopes or not all(isinstance(v, str) for v in scopes):
            raise RuntimeError(f"Ingest principal {name!r} requires a non-empty scopes list")
        if set(scopes) - {"flows:write"}:
            raise RuntimeError(f"Ingest principal {name!r} has an unsupported scope")
        seen_tokens.add(token)
        principals[name] = {"token": token, "scopes": frozenset(scopes)}
    return principals


def authorize_request(authorization_header, principals, required_scope="flows:write"):
    """Return (principal_name, HTTP status) for an authenticated, authorized producer."""
    supplied = authorization_header.removeprefix("Bearer ").strip() if authorization_header.startswith("Bearer ") else ""
    if not supplied:
        return None, 401
    for name, principal in principals.items():
        if hmac.compare_digest(supplied, principal["token"]):
            return (name, 202) if required_scope in principal["scopes"] else (name, 403)
    return None, 401


def build_handler(bundle, principals, alert_path, webhook_url, webhook_secret):
    semaphore = threading.BoundedSemaphore(MAX_WORKERS)

    class Handler(BaseHTTPRequestHandler):
        server_version = "FlowAI/1.0"

        def setup(self):
            super().setup()
            # Bound slow headers and bodies so stalled clients cannot hold a worker indefinitely.
            self.connection.settimeout(10.0)

        def log_message(self, fmt, *args):
            # Avoid logging authorization headers or flow contents.
            print("flow-service:", fmt % args)

        def _reply(self, status, payload):
            body = json.dumps(payload, allow_nan=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            if self.path != "/v1/flows":
                return self._reply(404, {"error": "not found"})
            principal, auth_status = authorize_request(
                self.headers.get("Authorization", ""), principals
            )
            if auth_status == 401:
                return self._reply(401, {"error": "unauthorized"})
            if auth_status == 403:
                return self._reply(403, {"error": "forbidden"})
            if self.headers.get("Content-Type", "").split(";")[0].lower() != "application/json":
                return self._reply(415, {"error": "application/json required"})
            try:
                length = int(self.headers.get("Content-Length", "-1"))
            except ValueError:
                length = -1
            if length < 2 or length > MAX_BODY_BYTES:
                return self._reply(413, {"error": "invalid or oversized body"})
            if not semaphore.acquire(blocking=False):
                return self._reply(503, {"error": "busy; retry with backoff"})
            try:
                raw = self.rfile.read(length)
                if len(raw) != length:
                    return self._reply(400, {"error": "incomplete request body"})
                try:
                    payload = json.loads(raw)
                    alerts = score_batch(bundle, payload.get("flows") if isinstance(payload, dict) else None)
                except (ValueError, TypeError, json.JSONDecodeError) as exc:
                    return self._reply(400, {"error": str(exc)[:240]})
                try:
                    append_alerts(alert_path, [a for a in alerts if a["prediction"] == "attack"])
                except OSError:
                    return self._reply(503, {"error": "durable local alert spool unavailable"})
                delivery_failures = 0
                if webhook_url:
                    for alert in alerts:
                        if alert["prediction"] == "attack":
                            try:
                                deliver_webhook(webhook_url, webhook_secret, alert)
                            except Exception:
                                delivery_failures += 1
                return self._reply(202, {
                    "accepted": len(alerts),
                    "alerts": sum(a["prediction"] == "attack" for a in alerts),
                    "webhook_delivery_failures": delivery_failures,
                    "delivery_note": "All attack alerts are durably spooled locally; failed webhooks require monitored replay.",
                })
            finally:
                semaphore.release()

    return Handler


def main():
    parser = argparse.ArgumentParser(description="Passive HTTPS flow scoring and alert service")
    parser.add_argument("--artifact", required=True)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8443)
    parser.add_argument("--alerts", default="var/alerts.jsonl")
    parser.add_argument("--webhook-url", default=os.environ.get("FLOWAI_WEBHOOK_URL", ""))
    parser.add_argument("--cert", default=os.environ.get("FLOWAI_TLS_CERT", ""))
    parser.add_argument("--key", default=os.environ.get("FLOWAI_TLS_KEY", ""))
    args = parser.parse_args()

    principals = load_ingest_principals()
    webhook_secret = os.environ.get("FLOWAI_WEBHOOK_SECRET", "")
    if args.webhook_url and len(webhook_secret) < 32:
        raise RuntimeError("FLOWAI_WEBHOOK_SECRET must be at least 32 characters when webhook is enabled")
    if not args.webhook_url:
        webhook_secret = ""
    # Never deserialize a model artifact supplied by an untrusted party.
    bundle = joblib.load(args.artifact)
    if args.host not in {"127.0.0.1", "::1", "localhost"} and not (args.cert and args.key):
        raise RuntimeError("TLS certificate and key are required for non-loopback binds")
    server = ThreadingHTTPServer((args.host, args.port), build_handler(
        bundle, principals, Path(args.alerts), args.webhook_url, webhook_secret
    ))
    server.daemon_threads = True
    if args.cert and args.key:
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.minimum_version = ssl.TLSVersion.TLSv1_2
        context.load_cert_chain(args.cert, args.key)
        server.socket = context.wrap_socket(server.socket, server_side=True)
    print(f"FlowAI passive service listening on {args.host}:{args.port}")
    try:
        server.serve_forever()
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
