"""Unit and HTTP integration tests for REST serving and Prometheus/JSON observability."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import threading
import unittest
import urllib.error
import urllib.request

from churn_predictor.benchmark import _open_url
from churn_predictor.cli import build_parser
from churn_predictor.config import TrainingConfig
from churn_predictor.data import generate_synthetic_churn_dataset
from churn_predictor.metrics import InferenceMetricsRegistry
from churn_predictor.predict import ChurnPredictor
from churn_predictor.serving import ChurnServingApp, create_http_server
from churn_predictor.train import train_and_evaluate


def _sample_customer(customer_id: str = "CUST-101", *, high_risk: bool = True) -> dict[str, object]:
    if high_risk:
        return {
            "customer_id": customer_id,
            "tenure_months": 2,
            "monthly_charges": 108.0,
            "total_charges": 216.0,
            "support_tickets_90d": 5,
            "avg_weekly_usage_hours": 1.5,
            "late_payments_12m": 3,
            "contract_type": "month_to_month",
            "payment_method": "electronic_check",
            "subscription_tier": "premium",
            "has_tech_support": "no",
        }
    return {
        "customer_id": customer_id,
        "tenure_months": 48,
        "monthly_charges": 42.0,
        "total_charges": 2016.0,
        "support_tickets_90d": 0,
        "avg_weekly_usage_hours": 14.0,
        "late_payments_12m": 0,
        "contract_type": "two_year",
        "payment_method": "credit_card",
        "subscription_tier": "standard",
        "has_tech_support": "yes",
    }


def _http_request(
    url: str,
    *,
    method: str = "GET",
    payload: dict[str, object] | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, str], str]:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    req_headers = dict(headers or {})
    if data is not None and "Content-Type" not in req_headers:
        req_headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, method=method, headers=req_headers)
    try:
        with _open_url(req, timeout=5) as resp:
            return resp.status, dict(resp.headers), resp.read().decode("utf-8")
    except urllib.error.HTTPError as err:
        return err.code, dict(err.headers), err.read().decode("utf-8")


class TestServingAndMetrics(unittest.TestCase):
    def test_metrics_registry_prometheus_and_json_snapshot(self) -> None:
        ticks = iter([100.0, 112.5, 115.0])
        registry = InferenceMetricsRegistry(clock_fn=lambda: next(ticks))

        registry.record_request(method="POST", path="/predict", status_code=200, latency_ms=4.2)
        registry.record_request(method="POST", path="/predict/batch", status_code=200, latency_ms=18.5)
        registry.record_request(method="POST", path="/predict", status_code=422, latency_ms=1.1)
        registry.record_error("validation")
        registry.record_predictions(
            [
                {"predicted_churn": 1, "risk_tier": "high", "churn_probability": 0.85},
                {"predicted_churn": 0, "risk_tier": "low", "churn_probability": 0.15},
            ],
            is_batch=True,
        )

        snapshot = registry.snapshot()
        self.assertEqual(snapshot["uptime_seconds"], 12.5)
        self.assertEqual(snapshot["total_requests"], 3)
        self.assertEqual(snapshot["predictions_total"], 2)
        self.assertEqual(snapshot["predicted_churn_counts"], {"retained": 1, "churn": 1})
        self.assertEqual(snapshot["risk_tiers"], {"low": 1, "medium": 0, "high": 1})
        self.assertEqual(snapshot["batch_requests_total"], 1)
        self.assertEqual(snapshot["avg_batch_size"], 2.0)
        self.assertEqual(snapshot["errors"], {"validation": 1, "internal": 0})
        self.assertAlmostEqual(snapshot["mean_predicted_probability"], 0.5, places=4)
        self.assertEqual(snapshot["latency_ms"]["count"], 3)
        self.assertGreater(snapshot["latency_ms"]["p95"], 10.0)

        prom_text = registry.render_prometheus(model_name="logistic_regression")
        self.assertIn("# TYPE churn_http_requests_total counter", prom_text)
        self.assertIn('churn_http_requests_total{method="POST",path="/predict",status="200"} 1', prom_text)
        self.assertIn('churn_predictions_total{model="logistic_regression",label="churn"} 1', prom_text)
        self.assertIn('churn_risk_tier_predictions_total{model="logistic_regression",tier="high"} 1', prom_text)
        self.assertIn('churn_inference_request_duration_ms_bucket{le="+Inf"} 3', prom_text)

    def test_live_http_server_inference_and_observability_endpoints(self) -> None:
        df = generate_synthetic_churn_dataset(n_samples=140, seed=7)
        with tempfile.TemporaryDirectory() as tmpdir:
            artifact = Path(tmpdir) / "churn.joblib"
            train_and_evaluate(
                df,
                config=TrainingConfig(model_name="logistic_regression", cv_folds=3, random_state=7),
                artifact_path=artifact,
            )
            predictor = ChurnPredictor.from_artifact(artifact)
            server, _ = create_http_server(predictor, host="127.0.0.1", port=0, max_batch_size=10)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()

            try:
                base_url = f"http://127.0.0.1:{server.server_address[1]}"

                status, _, health_raw = _http_request(f"{base_url}/health")
                self.assertEqual(status, 200)
                health = json.loads(health_raw)
                self.assertEqual(health["status"], "ok")
                self.assertEqual(health["model"]["model_name"], "logistic_regression")
                self.assertEqual(health["model"]["schema_version"], 2)

                status, _, ready_raw = _http_request(f"{base_url}/ready")
                self.assertEqual(status, 200)
                self.assertEqual(json.loads(ready_raw)["status"], "ready")

                status, _, single_raw = _http_request(
                    f"{base_url}/predict",
                    method="POST",
                    payload=_sample_customer("CUST-1", high_risk=True),
                )
                self.assertEqual(status, 200)
                single_body = json.loads(single_raw)
                self.assertEqual(single_body["prediction"]["customer_id"], "CUST-1")
                self.assertIn(single_body["prediction"]["risk_tier"], {"medium", "high"})

                status, _, wrapped_raw = _http_request(
                    f"{base_url}/predict",
                    method="POST",
                    payload={
                        "record": _sample_customer("CUST-2", high_risk=False),
                        "threshold": 0.4,
                    },
                )
                self.assertEqual(status, 200)
                wrapped_body = json.loads(wrapped_raw)
                self.assertEqual(wrapped_body["decision_threshold"], 0.4)
                self.assertEqual(wrapped_body["prediction"]["customer_id"], "CUST-2")

                status, _, batch_raw = _http_request(
                    f"{base_url}/predict/batch",
                    method="POST",
                    payload={
                        "records": [
                            _sample_customer("CUST-3", high_risk=True),
                            _sample_customer("CUST-4", high_risk=False),
                            _sample_customer("CUST-5", high_risk=True),
                        ]
                    },
                )
                self.assertEqual(status, 200)
                batch_body = json.loads(batch_raw)
                self.assertEqual(batch_body["count"], 3)
                self.assertEqual(
                    batch_body["summary"]["predicted_churn_count"] + batch_body["summary"]["retained_count"],
                    3,
                )

                status, headers, prom_raw = _http_request(f"{base_url}/metrics")
                self.assertEqual(status, 200)
                self.assertIn("text/plain", headers.get("Content-Type", ""))
                self.assertIn("churn_service_uptime_seconds", prom_raw)
                self.assertIn('churn_batch_requests_total{model="logistic_regression"} 1', prom_raw)

                status, headers, metrics_json_raw = _http_request(f"{base_url}/metrics?format=json")
                self.assertEqual(status, 200)
                self.assertIn("application/json", headers.get("Content-Type", ""))
                metrics_json = json.loads(metrics_json_raw)
                self.assertEqual(metrics_json["predictions_total"], 5)
                self.assertEqual(metrics_json["batch_requests_total"], 1)
                self.assertEqual(metrics_json["max_batch_size_seen"], 3)
            finally:
                server.shutdown()
                server.server_close()

    def test_serving_app_error_handling_and_cli_serve_parser(self) -> None:
        df = generate_synthetic_churn_dataset(n_samples=120, seed=11)
        with tempfile.TemporaryDirectory() as tmpdir:
            artifact = Path(tmpdir) / "churn.joblib"
            train_and_evaluate(
                df,
                config=TrainingConfig(model_name="logistic_regression", cv_folds=3, random_state=11),
                artifact_path=artifact,
            )
            predictor = ChurnPredictor.from_artifact(artifact)
            app = ChurnServingApp(predictor, max_batch_size=2, max_payload_bytes=1024)

            code, _, _ = app.handle_request("POST", "/predict", b"{bad json")
            self.assertEqual(code, 400)

            code, _, _ = app.handle_request(
                "POST",
                "/predict",
                json.dumps({"record": _sample_customer(), "threshold": 1.5}).encode("utf-8"),
            )
            self.assertEqual(code, 400)

            invalid_record = _sample_customer()
            invalid_record["monthly_charges"] = -12.0
            code, _, body = app.handle_request(
                "POST",
                "/predict",
                json.dumps(invalid_record).encode("utf-8"),
            )
            self.assertEqual(code, 422)
            self.assertIn("negative", body.decode("utf-8"))

            code, _, _ = app.handle_request(
                "POST",
                "/predict/batch",
                json.dumps(
                    {
                        "records": [
                            _sample_customer("C1"),
                            _sample_customer("C2"),
                            _sample_customer("C3"),
                        ]
                    }
                ).encode("utf-8"),
            )
            self.assertEqual(code, 413)

            code, headers, _ = app.handle_request("GET", "/predict")
            self.assertEqual(code, 405)
            self.assertEqual(headers.get("Allow"), "POST")

            code, _, _ = app.handle_request("GET", "/unknown")
            self.assertEqual(code, 404)

            _, _, metrics_raw = app.handle_request("GET", "/metrics?format=json")
            metrics = json.loads(metrics_raw.decode("utf-8"))
            self.assertEqual(metrics["errors"]["validation"], 4)

        parser = build_parser()
        args = parser.parse_args(
            ["serve", "--artifact", "artifacts/best.joblib", "--host", "0.0.0.0", "--port", "9090"]
        )
        self.assertEqual(args.command, "serve")
        self.assertEqual(args.port, 9090)


if __name__ == "__main__":
    unittest.main()
