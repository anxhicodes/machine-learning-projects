"""Live HTTP load benchmarking utilities for the churn REST inference server."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
import json
import time
from typing import Any
import urllib.error
import urllib.parse
import urllib.request

from .config import ID_COLUMN, REQUIRED_FEATURE_COLUMNS
from .data import generate_synthetic_churn_dataset
from .metrics import _percentile

BENCHMARK_MODES: tuple[str, ...] = ("single", "batch")


@dataclass(frozen=True)
class BenchmarkReport:
    """Summary statistics from a live HTTP inference benchmark run."""

    target_url: str
    mode: str
    total_requests: int
    concurrency: int
    batch_size: int
    succeeded: int
    failed: int
    error_rate: float
    duration_seconds: float
    throughput_rps: float
    latency_ms: dict[str, float]
    server_metrics: dict[str, Any]
    errors: list[str]

    def to_dict(self) -> dict[str, Any]:
        """Serialize the benchmark report into a JSON-compatible dictionary."""
        return asdict(self)


_LOOPBACK_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "localhost", "::1", "0.0.0.0"})


def _open_url(req: urllib.request.Request, *, timeout: float) -> Any:
    """Open a URL, bypassing ambient HTTP proxies for loopback targets."""
    host = (urllib.parse.urlsplit(req.full_url).hostname or "").lower()
    if host in _LOOPBACK_HOSTS:
        return urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req, timeout=timeout)
    return urllib.request.urlopen(req, timeout=timeout)


def _post_json(
    url: str,
    payload: dict[str, Any],
    *,
    timeout_seconds: float,
) -> tuple[bool, float, str | None]:
    """Send a single POST JSON request and return (ok, latency_ms, error_message)."""
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        method="POST",
        headers={"Content-Type": "application/json"},
    )
    started = time.perf_counter()
    try:
        with _open_url(req, timeout=timeout_seconds) as resp:
            resp.read()
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            if 200 <= resp.status < 300:
                return True, elapsed_ms, None
            return False, elapsed_ms, f"HTTP {resp.status}"
    except urllib.error.HTTPError as exc:
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        return False, elapsed_ms, f"HTTP {exc.code}"
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        return False, elapsed_ms, str(exc)


def _fetch_server_metrics(base_url: str, *, timeout_seconds: float) -> dict[str, Any]:
    """Fetch /metrics?format=json from the serving endpoint when available."""
    req = urllib.request.Request(f"{base_url}/metrics?format=json", method="GET")
    try:
        with _open_url(req, timeout=timeout_seconds) as resp:
            if resp.status == 200:
                decoded = json.loads(resp.read().decode("utf-8"))
                if isinstance(decoded, dict):
                    return decoded
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, json.JSONDecodeError, OSError):
        pass
    return {}


def _build_payloads(
    *,
    requests_count: int,
    mode: str,
    batch_size: int,
    seed: int,
) -> list[dict[str, Any]]:
    """Build deterministic customer inference payloads without target labels."""
    needed_rows = max(
        40,
        requests_count * (batch_size if mode == "batch" else 1),
    )
    df = generate_synthetic_churn_dataset(n_samples=needed_rows, seed=seed)
    feature_cols = [ID_COLUMN, *REQUIRED_FEATURE_COLUMNS]
    records: list[dict[str, Any]] = df[feature_cols].to_dict(orient="records")

    if mode == "single":
        return [{"record": records[idx]} for idx in range(requests_count)]

    payloads: list[dict[str, Any]] = []
    for idx in range(requests_count):
        start = idx * batch_size
        payloads.append({"records": records[start : start + batch_size]})
    return payloads


def benchmark_http_endpoint(
    base_url: str,
    *,
    requests_count: int = 40,
    concurrency: int = 4,
    mode: str = "single",
    batch_size: int = 10,
    timeout_seconds: float = 5.0,
    seed: int = 42,
) -> BenchmarkReport:
    """Run a concurrent HTTP benchmark against /predict or /predict/batch."""
    normalized_url = base_url.strip().rstrip("/")
    if not normalized_url.startswith(("http://", "https://")):
        raise ValueError("base_url must start with 'http://' or 'https://'.")
    if requests_count < 1:
        raise ValueError("requests_count must be at least 1.")
    if concurrency < 1:
        raise ValueError("concurrency must be at least 1.")
    if mode not in BENCHMARK_MODES:
        raise ValueError(f"Unsupported benchmark mode '{mode}'. Expected one of {BENCHMARK_MODES}.")
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1.")
    if timeout_seconds <= 0:
        raise ValueError("timeout_seconds must be positive.")

    route = "/predict" if mode == "single" else "/predict/batch"
    target_url = f"{normalized_url}{route}"
    payloads = _build_payloads(
        requests_count=requests_count,
        mode=mode,
        batch_size=batch_size,
        seed=seed,
    )

    started = time.perf_counter()
    workers = min(concurrency, requests_count)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        outcomes = list(
            pool.map(
                lambda payload: _post_json(
                    target_url,
                    payload,
                    timeout_seconds=timeout_seconds,
                ),
                payloads,
            )
        )
    duration_seconds = max(time.perf_counter() - started, 1e-6)

    latencies = sorted(item[1] for item in outcomes)
    succeeded = sum(1 for ok, _, _ in outcomes if ok)
    failed = requests_count - succeeded
    sample_errors = [err for ok, _, err in outcomes if not ok and err is not None][:5]

    latency_summary = {
        "min": round(latencies[0], 3),
        "mean": round(sum(latencies) / len(latencies), 3),
        "p50": round(_percentile(latencies, 50.0), 3),
        "p95": round(_percentile(latencies, 95.0), 3),
        "p99": round(_percentile(latencies, 99.0), 3),
        "max": round(latencies[-1], 3),
    }

    server_metrics = _fetch_server_metrics(normalized_url, timeout_seconds=timeout_seconds)

    return BenchmarkReport(
        target_url=target_url,
        mode=mode,
        total_requests=requests_count,
        concurrency=workers,
        batch_size=batch_size if mode == "batch" else 1,
        succeeded=succeeded,
        failed=failed,
        error_rate=round(failed / requests_count, 4),
        duration_seconds=round(duration_seconds, 4),
        throughput_rps=round(requests_count / duration_seconds, 2),
        latency_ms=latency_summary,
        server_metrics=server_metrics,
        errors=sample_errors,
    )


def render_benchmark_markdown(report: BenchmarkReport) -> str:
    """Format a BenchmarkReport as a concise Markdown summary."""
    lines = [
        "# Customer Churn Serving Benchmark",
        "",
        f"- **Target URL**: `{report.target_url}`",
        f"- **Mode**: `{report.mode}` (batch_size={report.batch_size})",
        f"- **Requests**: `{report.succeeded}/{report.total_requests}` succeeded (`failed={report.failed}`, `error_rate={report.error_rate:.2%}`)",
        f"- **Concurrency**: `{report.concurrency}`",
        f"- **Throughput**: `{report.throughput_rps:.2f} req/s` in `{report.duration_seconds:.4f}s`",
        "",
        "## Client Latency (ms)",
        "",
        "| Min | Mean | P50 | P95 | P99 | Max |",
        "| ---: | ---: | ---: | ---: | ---: | ---: |",
        (
            f"| {report.latency_ms['min']:.3f} | {report.latency_ms['mean']:.3f} | "
            f"{report.latency_ms['p50']:.3f} | {report.latency_ms['p95']:.3f} | "
            f"{report.latency_ms['p99']:.3f} | {report.latency_ms['max']:.3f} |"
        ),
    ]
    if report.server_metrics:
        server_latency = report.server_metrics.get("latency_ms", {})
        lines.extend(
            [
                "",
                "## Server Metrics Snapshot",
                "",
                f"- **Total Server Requests**: `{report.server_metrics.get('total_requests', 0)}`",
                f"- **Predictions Scored**: `{report.server_metrics.get('predictions_total', 0)}`",
                f"- **Server P95 Latency (ms)**: `{server_latency.get('p95', 0.0)}`",
            ]
        )
    if report.errors:
        lines.extend(["", "## Sample Errors", ""])
        for err in report.errors:
            lines.append(f"- `{err}`")
    return "\n".join(lines) + "\n"
