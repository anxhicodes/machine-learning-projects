"""Thread-safe JSON and Prometheus metrics registry for churn model serving."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Sequence
import math
import threading
import time
from typing import Any

DEFAULT_LATENCY_BUCKETS_MS: tuple[float, ...] = (
    5.0,
    10.0,
    25.0,
    50.0,
    100.0,
    250.0,
    500.0,
    1000.0,
)


def _prom_escape(value: str) -> str:
    """Escape label values according to Prometheus text exposition rules."""
    return value.replace("\\", "\\\\").replace("\n", "\\n").replace('"', '\\"')


def _percentile(sorted_values: list[float], pct: float) -> float:
    """Compute linear-interpolated percentile from an already-sorted non-empty list."""
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return sorted_values[0]
    rank = (pct / 100.0) * (len(sorted_values) - 1)
    lower = math.floor(rank)
    upper = math.ceil(rank)
    if lower == upper:
        return sorted_values[lower]
    fraction = rank - lower
    return sorted_values[lower] + fraction * (sorted_values[upper] - sorted_values[lower])


class InferenceMetricsRegistry:
    """Tracks HTTP request counts, latencies, error rates, and prediction distributions."""

    def __init__(
        self,
        *,
        latency_buckets_ms: tuple[float, ...] = DEFAULT_LATENCY_BUCKETS_MS,
        clock_fn: Callable[[], float] = time.monotonic,
        max_latency_samples: int = 2048,
    ) -> None:
        self._lock = threading.Lock()
        self._clock_fn = clock_fn
        self._started_at = clock_fn()
        self._latency_buckets_ms = tuple(sorted(latency_buckets_ms))
        self._bucket_counts: dict[float, int] = {bound: 0 for bound in self._latency_buckets_ms}
        self._latency_count = 0
        self._latency_sum_ms = 0.0
        self._latency_max_ms = 0.0
        self._latency_samples: deque[float] = deque(maxlen=max_latency_samples)

        self._requests_total: dict[tuple[str, str, int], int] = {}
        self._predictions_total = 0
        self._churn_counts: dict[int, int] = {0: 0, 1: 0}
        self._risk_tier_counts: dict[str, int] = {"low": 0, "medium": 0, "high": 0}
        self._batch_requests_total = 0
        self._batch_size_sum = 0
        self._max_batch_size_seen = 0
        self._probability_sum = 0.0
        self._validation_errors_total = 0
        self._internal_errors_total = 0

    def record_request(
        self,
        *,
        method: str,
        path: str,
        status_code: int,
        latency_ms: float,
    ) -> None:
        """Record an HTTP request outcome and observe its execution latency."""
        bounded_latency = max(0.0, float(latency_ms))
        key = (method.upper(), path, int(status_code))
        with self._lock:
            self._requests_total[key] = self._requests_total.get(key, 0) + 1
            self._latency_count += 1
            self._latency_sum_ms += bounded_latency
            self._latency_max_ms = max(self._latency_max_ms, bounded_latency)
            self._latency_samples.append(bounded_latency)
            for bound in self._latency_buckets_ms:
                if bounded_latency <= bound:
                    self._bucket_counts[bound] += 1

    def record_predictions(
        self,
        predictions: Sequence[dict[str, Any]],
        *,
        is_batch: bool = False,
    ) -> None:
        """Record scored customer prediction statistics for drift and tier monitoring."""
        count = len(predictions)
        if count == 0:
            return
        with self._lock:
            self._predictions_total += count
            if is_batch:
                self._batch_requests_total += 1
                self._batch_size_sum += count
                self._max_batch_size_seen = max(self._max_batch_size_seen, count)

            for item in predictions:
                label = 1 if int(item.get("predicted_churn", 0)) == 1 else 0
                self._churn_counts[label] = self._churn_counts.get(label, 0) + 1

                tier = str(item.get("risk_tier", "low")).lower()
                self._risk_tier_counts[tier] = self._risk_tier_counts.get(tier, 0) + 1

                self._probability_sum += float(item.get("churn_probability", 0.0))

    def record_error(self, kind: str) -> None:
        """Increment validation or internal error counters."""
        with self._lock:
            if kind == "validation":
                self._validation_errors_total += 1
            else:
                self._internal_errors_total += 1

    def snapshot(self) -> dict[str, Any]:
        """Return a structured JSON-serializable snapshot of all serving metrics."""
        with self._lock:
            uptime_seconds = max(0.0, self._clock_fn() - self._started_at)
            sorted_latencies = sorted(self._latency_samples)
            avg_latency = (
                self._latency_sum_ms / self._latency_count if self._latency_count > 0 else 0.0
            )
            mean_prob = (
                self._probability_sum / self._predictions_total
                if self._predictions_total > 0
                else 0.0
            )
            avg_batch_size = (
                self._batch_size_sum / self._batch_requests_total
                if self._batch_requests_total > 0
                else 0.0
            )
            requests_by_route = [
                {
                    "method": method,
                    "path": path,
                    "status_code": status_code,
                    "count": count,
                }
                for (method, path, status_code), count in sorted(self._requests_total.items())
            ]
            return {
                "uptime_seconds": round(uptime_seconds, 3),
                "total_requests": sum(self._requests_total.values()),
                "requests_by_route": requests_by_route,
                "predictions_total": self._predictions_total,
                "predicted_churn_counts": {
                    "retained": self._churn_counts.get(0, 0),
                    "churn": self._churn_counts.get(1, 0),
                },
                "risk_tiers": dict(self._risk_tier_counts),
                "mean_predicted_probability": round(mean_prob, 4),
                "batch_requests_total": self._batch_requests_total,
                "avg_batch_size": round(avg_batch_size, 2),
                "max_batch_size_seen": self._max_batch_size_seen,
                "errors": {
                    "validation": self._validation_errors_total,
                    "internal": self._internal_errors_total,
                },
                "latency_ms": {
                    "count": self._latency_count,
                    "sum": round(self._latency_sum_ms, 3),
                    "avg": round(avg_latency, 3),
                    "p50": round(_percentile(sorted_latencies, 50.0), 3),
                    "p95": round(_percentile(sorted_latencies, 95.0), 3),
                    "max": round(self._latency_max_ms, 3),
                },
            }

    def render_prometheus(self, *, model_name: str = "unknown") -> str:
        """Render metrics in Prometheus text exposition format (v0.0.4)."""
        model_label = _prom_escape(model_name)
        with self._lock:
            uptime_seconds = max(0.0, self._clock_fn() - self._started_at)
            mean_prob = (
                self._probability_sum / self._predictions_total
                if self._predictions_total > 0
                else 0.0
            )
            lines: list[str] = [
                "# HELP churn_service_uptime_seconds Seconds since the inference server started.",
                "# TYPE churn_service_uptime_seconds gauge",
                f'churn_service_uptime_seconds{{model="{model_label}"}} {uptime_seconds:.3f}',
                "# HELP churn_http_requests_total Total HTTP requests processed by route and status.",
                "# TYPE churn_http_requests_total counter",
            ]
            for (method, path, status_code), count in sorted(self._requests_total.items()):
                lines.append(
                    f'churn_http_requests_total{{method="{_prom_escape(method)}",'
                    f'path="{_prom_escape(path)}",status="{status_code}"}} {count}'
                )

            lines.extend(
                [
                    "# HELP churn_predictions_total Total customer records scored by predicted label.",
                    "# TYPE churn_predictions_total counter",
                    f'churn_predictions_total{{model="{model_label}",label="retained"}} {self._churn_counts.get(0, 0)}',
                    f'churn_predictions_total{{model="{model_label}",label="churn"}} {self._churn_counts.get(1, 0)}',
                    "# HELP churn_risk_tier_predictions_total Scored customer predictions by risk tier.",
                    "# TYPE churn_risk_tier_predictions_total counter",
                ]
            )
            for tier in ("low", "medium", "high"):
                lines.append(
                    f'churn_risk_tier_predictions_total{{model="{model_label}",tier="{tier}"}} '
                    f"{self._risk_tier_counts.get(tier, 0)}"
                )

            lines.extend(
                [
                    "# HELP churn_predicted_probability_mean Running mean of predicted churn probabilities.",
                    "# TYPE churn_predicted_probability_mean gauge",
                    f'churn_predicted_probability_mean{{model="{model_label}"}} {mean_prob:.6f}',
                    "# HELP churn_batch_requests_total Total batch scoring requests served.",
                    "# TYPE churn_batch_requests_total counter",
                    f'churn_batch_requests_total{{model="{model_label}"}} {self._batch_requests_total}',
                    "# HELP churn_inference_errors_total Total validation and internal inference errors.",
                    "# TYPE churn_inference_errors_total counter",
                    f'churn_inference_errors_total{{kind="validation"}} {self._validation_errors_total}',
                    f'churn_inference_errors_total{{kind="internal"}} {self._internal_errors_total}',
                    "# HELP churn_inference_request_duration_ms HTTP request duration in milliseconds.",
                    "# TYPE churn_inference_request_duration_ms histogram",
                ]
            )
            for bound in self._latency_buckets_ms:
                lines.append(
                    f'churn_inference_request_duration_ms_bucket{{le="{bound:g}"}} '
                    f"{self._bucket_counts[bound]}"
                )
            lines.extend(
                [
                    f'churn_inference_request_duration_ms_bucket{{le="+Inf"}} {self._latency_count}',
                    f"churn_inference_request_duration_ms_sum {self._latency_sum_ms:.3f}",
                    f"churn_inference_request_duration_ms_count {self._latency_count}",
                ]
            )
            return "\n".join(lines) + "\n"
