"""Unit and live HTTP integration tests for serving load benchmarks."""

from __future__ import annotations

import contextlib
import io
import json
import os
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

from churn_predictor.benchmark import benchmark_http_endpoint, render_benchmark_markdown
from churn_predictor.cli import build_parser, main
from churn_predictor.config import TrainingConfig
from churn_predictor.data import generate_synthetic_churn_dataset
from churn_predictor.predict import ChurnPredictor
from churn_predictor.serving import create_http_server
from churn_predictor.train import train_and_evaluate


class TestServingBenchmark(unittest.TestCase):
    def test_benchmark_validation_errors(self) -> None:
        with self.assertRaises(ValueError):
            benchmark_http_endpoint("ftp://127.0.0.1:8000")
        with self.assertRaises(ValueError):
            benchmark_http_endpoint("http://127.0.0.1:8000", requests_count=0)
        with self.assertRaises(ValueError):
            benchmark_http_endpoint("http://127.0.0.1:8000", concurrency=0)
        with self.assertRaises(ValueError):
            benchmark_http_endpoint("http://127.0.0.1:8000", mode="invalid")
        with self.assertRaises(ValueError):
            benchmark_http_endpoint("http://127.0.0.1:8000", batch_size=0)

    def test_live_http_benchmark_single_batch_and_cli(self) -> None:
        df = generate_synthetic_churn_dataset(n_samples=140, seed=19)
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            artifact = tmp_path / "churn.joblib"
            train_and_evaluate(
                df,
                config=TrainingConfig(model_name="logistic_regression", cv_folds=3, random_state=19),
                artifact_path=artifact,
            )
            predictor = ChurnPredictor.from_artifact(artifact)
            server, _ = create_http_server(predictor, host="127.0.0.1", port=0, max_batch_size=50)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()

            try:
                base_url = f"http://127.0.0.1:{server.server_address[1]}"

                single_report = benchmark_http_endpoint(
                    base_url,
                    requests_count=12,
                    concurrency=4,
                    mode="single",
                    seed=19,
                )
                self.assertEqual(single_report.succeeded, 12)
                self.assertEqual(single_report.failed, 0)
                self.assertEqual(single_report.error_rate, 0.0)
                self.assertGreater(single_report.throughput_rps, 0.0)
                self.assertLessEqual(single_report.latency_ms["p50"], single_report.latency_ms["p95"])
                self.assertLessEqual(single_report.latency_ms["p95"], single_report.latency_ms["max"])
                self.assertEqual(single_report.server_metrics.get("predictions_total"), 12)

                md = render_benchmark_markdown(single_report)
                self.assertIn("# Customer Churn Serving Benchmark", md)
                self.assertIn("## Server Metrics Snapshot", md)

                out_path = tmp_path / "reports" / "bench.md"
                stdout = io.StringIO()
                with contextlib.redirect_stdout(stdout):
                    exit_code = main(
                        [
                            "benchmark",
                            "--url",
                            base_url,
                            "--requests",
                            "6",
                            "--concurrency",
                            "2",
                            "--mode",
                            "batch",
                            "--batch-size",
                            "5",
                            "--format",
                            "markdown",
                            "--output",
                            str(out_path),
                        ]
                    )
                self.assertEqual(exit_code, 0)
                self.assertTrue(out_path.exists())
                written = out_path.read_text(encoding="utf-8")
                self.assertIn("`batch` (batch_size=5)", written)
                self.assertIn("`6/6` succeeded", written)

                json_stdout = io.StringIO()
                with contextlib.redirect_stdout(json_stdout):
                    exit_code_json = main(
                        [
                            "benchmark",
                            "--url",
                            base_url,
                            "--requests",
                            "4",
                            "--concurrency",
                            "2",
                            "--mode",
                            "single",
                        ]
                    )
                self.assertEqual(exit_code_json, 0)
                parsed = json.loads(json_stdout.getvalue())
                self.assertEqual(parsed["succeeded"], 4)
                self.assertEqual(parsed["server_metrics"]["predictions_total"], 46)
            finally:
                server.shutdown()
                server.server_close()

        parser = build_parser()
        args = parser.parse_args(
            ["benchmark", "--url", "http://127.0.0.1:9000", "--requests", "20", "--mode", "batch"]
        )
        self.assertEqual(args.command, "benchmark")
        self.assertEqual(args.requests, 20)
        self.assertEqual(args.mode, "batch")

    def test_benchmark_bypasses_ambient_http_proxy_for_loopback(self) -> None:
        df = generate_synthetic_churn_dataset(n_samples=120, seed=7)
        with tempfile.TemporaryDirectory() as tmpdir:
            artifact = Path(tmpdir) / "churn.joblib"
            train_and_evaluate(
                df,
                config=TrainingConfig(model_name="logistic_regression", cv_folds=3, random_state=7),
                artifact_path=artifact,
            )
            predictor = ChurnPredictor.from_artifact(artifact)
            server, _ = create_http_server(predictor, host="127.0.0.1", port=0)
            threading.Thread(target=server.serve_forever, daemon=True).start()
            try:
                base_url = f"http://127.0.0.1:{server.server_address[1]}"
                with patch.dict(os.environ, {"HTTP_PROXY": "http://127.0.0.1:1", "NO_PROXY": ""}):
                    report = benchmark_http_endpoint(
                        base_url,
                        requests_count=2,
                        concurrency=2,
                        mode="single",
                        seed=7,
                    )
                self.assertEqual(report.succeeded, 2)
                self.assertEqual(report.failed, 0)
            finally:
                server.shutdown()
                server.server_close()


if __name__ == "__main__":
    unittest.main()
