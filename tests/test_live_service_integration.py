import hashlib
import hmac
import json
import os
from pathlib import Path
import socket
import ssl
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression


class WebhookState:
    def __init__(self):
        self.secret = "test-webhook-secret-" + "w" * 40
        self.received = []
        self.fail = False
        self.lock = threading.Lock()


class TestWebhookHandler(BaseHTTPRequestHandler):
    state = None

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length)
        supplied = self.headers.get("X-FlowAI-Signature", "")
        expected = "sha256=" + hmac.new(
            self.state.secret.encode(), body, hashlib.sha256
        ).hexdigest()
        if not hmac.compare_digest(supplied, expected):
            self.send_response(401)
            self.end_headers()
            return
        with self.state.lock:
            self.state.received.append((json.loads(body), self.headers.get("Idempotency-Key")))
            fail = self.state.fail
        self.send_response(503 if fail else 204)
        self.end_headers()

    def log_message(self, *_):
        pass


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


class LiveServiceEndToEnd(unittest.TestCase):
    def test_exporter_to_https_service_to_signed_webhook(self):
        repo = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as temp:
            work = Path(temp)
            cert, key = work / "cert.pem", work / "key.pem"
            subprocess.run([
                "openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes",
                "-keyout", str(key), "-out", str(cert), "-days", "1",
                "-subj", "/CN=localhost",
                "-addext", "subjectAltName=DNS:localhost,IP:127.0.0.1",
            ], check=True, capture_output=True)

            # Deterministic test-only model; no production data or credentials.
            x = np.array([[53, 0], [80, 0.1], [443, 10000], [8080, 12000]])
            y = np.array([0, 0, 1, 1])
            model = LogisticRegression(random_state=7).fit(x, y)
            artifact = work / "test-model.joblib"
            joblib.dump({
                "model": model,
                "feature_names": ["Destination Port", "Flow Bytes/s"],
                "threshold": 0.5,
            }, artifact)

            state = WebhookState()
            TestWebhookHandler.state = state
            webhook = HTTPServer(("127.0.0.1", 0), TestWebhookHandler)
            webhook_port = webhook.server_address[1]
            webhook_context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            webhook_context.load_cert_chain(str(cert), str(key))
            webhook.socket = webhook_context.wrap_socket(webhook.socket, server_side=True)
            webhook_thread = threading.Thread(target=webhook.serve_forever, daemon=True)
            webhook_thread.start()

            service_port = free_port()
            token = "test-ingest-token-" + "t" * 40
            env = os.environ.copy()
            env.update({
                "FLOWAI_INGEST_TOKEN": token,
                "FLOWAI_WEBHOOK_SECRET": state.secret,
                "PYTHONUNBUFFERED": "1",
                "SSL_CERT_FILE": str(cert),
            })
            alerts = work / "alerts.jsonl"
            process = subprocess.Popen([
                sys.executable, str(repo / "live_service.py"),
                "--artifact", str(artifact),
                "--host", "127.0.0.1",
                "--port", str(service_port),
                "--alerts", str(alerts),
                "--webhook-url", f"https://127.0.0.1:{webhook_port}/alerts",
                "--cert", str(cert), "--key", str(key),
            ], cwd=repo, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)

            client_tls = ssl._create_unverified_context()
            endpoint = f"https://127.0.0.1:{service_port}/v1/flows"

            def send(token_value, feature_value):
                payload = json.dumps({"flows": [{
                    "Destination Port": 443 if feature_value > 1 else 53,
                    "Flow Bytes/s": feature_value
                }]}).encode()
                request = Request(endpoint, data=payload, method="POST", headers={
                    "Authorization": "Bearer " + token_value,
                    "Content-Type": "application/json",
                })
                return urlopen(request, context=client_tls, timeout=4)

            try:
                # Wait for the TLS listener, then assert authentication is enforced.
                deadline = time.time() + 20
                unauthorized = False
                while time.time() < deadline and process.poll() is None:
                    try:
                        send("wrong-token", 10)
                    except HTTPError as exc:
                        if exc.code == 401:
                            unauthorized = True
                            break
                    except Exception:
                        time.sleep(0.2)
                self.assertTrue(unauthorized, "service did not become ready or did not reject bad token")

                with send(token, 10000) as response:
                    self.assertEqual(response.status, 202)
                    result = json.loads(response.read())
                self.assertEqual(result["accepted"], 1)
                self.assertEqual(result["alerts"], 1)
                self.assertEqual(result["webhook_delivery_failures"], 0)

                deadline = time.time() + 5
                while time.time() < deadline:
                    with state.lock:
                        if state.received:
                            break
                    time.sleep(0.05)
                with state.lock:
                    self.assertEqual(len(state.received), 1)
                    event, idem = state.received[0]
                self.assertEqual(event["prediction"], "attack")
                self.assertEqual(idem, event["event_id"])

                # Simulate an unavailable webhook: request remains accepted and
                # the alert is durably spooled for monitored replay.
                with state.lock:
                    state.fail = True
                with send(token, 10000) as response:
                    failed_delivery = json.loads(response.read())
                self.assertEqual(failed_delivery["webhook_delivery_failures"], 1)
                spool = [json.loads(line) for line in alerts.read_text().splitlines()]
                self.assertEqual(len(spool), 2)
                self.assertTrue(all(item["prediction"] == "attack" for item in spool))
            finally:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5)
                webhook.shutdown()
                webhook.server_close()


if __name__ == "__main__":
    unittest.main()
