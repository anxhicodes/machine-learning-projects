"""Lightweight REST inference server and observability endpoints for churn models."""

from __future__ import annotations

from collections.abc import Mapping
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import time
from typing import Any
from urllib.parse import parse_qs, urlsplit

import pandas as pd

from .data import SchemaValidationError
from .metrics import InferenceMetricsRegistry
from .predict import ChurnPredictor

PACKAGE_VERSION = "1.2.0"
DEFAULT_MAX_BATCH_SIZE = 1000
DEFAULT_MAX_PAYLOAD_BYTES = 1_048_576


class PayloadTooLargeError(ValueError):
    """Raised when an HTTP request body or batch record count exceeds configured bounds."""


class RequestValidationError(ValueError):
    """Raised when an HTTP inference payload has invalid JSON or parameter types."""


def _json_bytes(payload: dict[str, Any]) -> bytes:
    """Serialize a dictionary payload to UTF-8 JSON bytes."""
    return (json.dumps(payload, indent=2) + "\n").encode("utf-8")


def _summarize_predictions(predictions: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute churn and risk-tier summary counts for a batch response."""
    tier_counts = {"low": 0, "medium": 0, "high": 0}
    churn_count = 0
    for item in predictions:
        if int(item.get("predicted_churn", 0)) == 1:
            churn_count += 1
        tier = str(item.get("risk_tier", "low")).lower()
        tier_counts[tier] = tier_counts.get(tier, 0) + 1
    return {
        "predicted_churn_count": churn_count,
        "retained_count": len(predictions) - churn_count,
        "risk_tiers": tier_counts,
    }


class ChurnServingApp:
    """Framework-agnostic REST router for churn inference, health checks, and metrics."""

    def __init__(
        self,
        predictor: ChurnPredictor,
        *,
        metrics: InferenceMetricsRegistry | None = None,
        max_batch_size: int = DEFAULT_MAX_BATCH_SIZE,
        max_payload_bytes: int = DEFAULT_MAX_PAYLOAD_BYTES,
        version: str = PACKAGE_VERSION,
    ) -> None:
        if max_batch_size < 1:
            raise ValueError("max_batch_size must be at least 1.")
        if max_payload_bytes < 256:
            raise ValueError("max_payload_bytes must be at least 256 bytes.")
        self.predictor = predictor
        self.metrics = metrics or InferenceMetricsRegistry()
        self.max_batch_size = max_batch_size
        self.max_payload_bytes = max_payload_bytes
        self.version = version

    def _parse_json_object(self, body: bytes | None) -> dict[str, Any]:
        if body is None or len(body) == 0:
            raise RequestValidationError("Request body must be a non-empty JSON object.")
        if len(body) > self.max_payload_bytes:
            raise PayloadTooLargeError(
                f"Request body exceeds maximum size of {self.max_payload_bytes} bytes."
            )
        try:
            decoded = json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise RequestValidationError(f"Invalid JSON payload: {exc}") from exc
        if not isinstance(decoded, dict):
            raise RequestValidationError("JSON payload must be an object.")
        return decoded

    @staticmethod
    def _parse_optional_threshold(payload: dict[str, Any]) -> float | None:
        if "threshold" not in payload or payload["threshold"] is None:
            return None
        raw = payload["threshold"]
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            raise RequestValidationError("'threshold' must be a number between 0.0 and 1.0.")
        value = float(raw)
        if not (0.0 <= value <= 1.0):
            raise RequestValidationError("'threshold' must be between 0.0 and 1.0.")
        return value

    def handle_request(
        self,
        method: str,
        target: str,
        body: bytes | None = None,
        headers: Mapping[str, str] | None = None,
    ) -> tuple[int, dict[str, str], bytes]:
        """Dispatch an HTTP request and return (status_code, response_headers, body_bytes)."""
        started = time.perf_counter()
        parsed_url = urlsplit(target)
        path = parsed_url.path or "/"
        query = parse_qs(parsed_url.query)
        upper_method = method.upper()
        norm_headers = {k.lower(): v for k, v in (headers or {}).items()}

        status_code = int(HTTPStatus.OK)
        resp_headers = {"Content-Type": "application/json; charset=utf-8"}
        resp_body = b""

        try:
            if path == "/health":
                if upper_method != "GET":
                    status_code = int(HTTPStatus.METHOD_NOT_ALLOWED)
                    resp_headers["Allow"] = "GET"
                    resp_body = _json_bytes({"error": "Method not allowed. Use GET."})
                else:
                    snap = self.metrics.snapshot()
                    resp_body = _json_bytes(
                        {
                            "status": "ok",
                            "version": self.version,
                            "uptime_seconds": snap["uptime_seconds"],
                            "model": self.predictor.metadata,
                        }
                    )
            elif path == "/ready":
                if upper_method != "GET":
                    status_code = int(HTTPStatus.METHOD_NOT_ALLOWED)
                    resp_headers["Allow"] = "GET"
                    resp_body = _json_bytes({"error": "Method not allowed. Use GET."})
                else:
                    resp_body = _json_bytes(
                        {
                            "status": "ready",
                            "model_name": self.predictor.model_name,
                            "decision_threshold": self.predictor.decision_threshold,
                        }
                    )
            elif path == "/metrics":
                if upper_method != "GET":
                    status_code = int(HTTPStatus.METHOD_NOT_ALLOWED)
                    resp_headers["Allow"] = "GET"
                    resp_body = _json_bytes({"error": "Method not allowed. Use GET."})
                else:
                    requested_format = query.get("format", [""])[0].strip().lower()
                    accept = norm_headers.get("accept", "").lower()
                    wants_json = requested_format == "json" or (
                        requested_format == ""
                        and "application/json" in accept
                        and "text/plain" not in accept
                    )
                    if wants_json:
                        snapshot = self.metrics.snapshot()
                        snapshot["model_name"] = self.predictor.model_name
                        resp_body = _json_bytes(snapshot)
                    else:
                        resp_headers["Content-Type"] = "text/plain; version=0.0.4; charset=utf-8"
                        resp_body = self.metrics.render_prometheus(
                            model_name=self.predictor.model_name
                        ).encode("utf-8")
            elif path == "/predict":
                if upper_method != "POST":
                    status_code = int(HTTPStatus.METHOD_NOT_ALLOWED)
                    resp_headers["Allow"] = "POST"
                    resp_body = _json_bytes({"error": "Method not allowed. Use POST."})
                else:
                    payload = self._parse_json_object(body)
                    threshold = self._parse_optional_threshold(payload)
                    record = payload.get("record", payload)
                    if not isinstance(record, dict):
                        raise RequestValidationError("'record' must be a JSON object.")
                    prediction = self.predictor.predict_record(record, threshold=threshold)
                    self.metrics.record_predictions([prediction], is_batch=False)
                    latency_ms = round((time.perf_counter() - started) * 1000.0, 3)
                    resp_body = _json_bytes(
                        {
                            "model_name": self.predictor.model_name,
                            "decision_threshold": (
                                self.predictor.decision_threshold
                                if threshold is None
                                else threshold
                            ),
                            "prediction": prediction,
                            "latency_ms": latency_ms,
                        }
                    )
            elif path == "/predict/batch":
                if upper_method != "POST":
                    status_code = int(HTTPStatus.METHOD_NOT_ALLOWED)
                    resp_headers["Allow"] = "POST"
                    resp_body = _json_bytes({"error": "Method not allowed. Use POST."})
                else:
                    payload = self._parse_json_object(body)
                    threshold = self._parse_optional_threshold(payload)
                    records = payload.get("records")
                    if not isinstance(records, list) or not records:
                        raise RequestValidationError(
                            "'records' must be a non-empty JSON array of customer objects."
                        )
                    if len(records) > self.max_batch_size:
                        raise PayloadTooLargeError(
                            f"Batch size {len(records)} exceeds max_batch_size={self.max_batch_size}."
                        )
                    if not all(isinstance(row, dict) for row in records):
                        raise RequestValidationError("Every item in 'records' must be a JSON object.")
                    scored = self.predictor.predict_dataframe(
                        pd.DataFrame(records),
                        threshold=threshold,
                    )
                    predictions = scored.to_dict(orient="records")
                    self.metrics.record_predictions(predictions, is_batch=True)
                    latency_ms = round((time.perf_counter() - started) * 1000.0, 3)
                    resp_body = _json_bytes(
                        {
                            "model_name": self.predictor.model_name,
                            "decision_threshold": (
                                self.predictor.decision_threshold
                                if threshold is None
                                else threshold
                            ),
                            "count": len(predictions),
                            "summary": _summarize_predictions(predictions),
                            "predictions": predictions,
                            "latency_ms": latency_ms,
                        }
                    )
            else:
                status_code = int(HTTPStatus.NOT_FOUND)
                resp_body = _json_bytes({"error": f"Route '{path}' not found."})
        except PayloadTooLargeError as exc:
            status_code = int(HTTPStatus.REQUEST_ENTITY_TOO_LARGE)
            self.metrics.record_error("validation")
            resp_body = _json_bytes({"error": str(exc)})
        except SchemaValidationError as exc:
            status_code = int(HTTPStatus.UNPROCESSABLE_ENTITY)
            self.metrics.record_error("validation")
            resp_body = _json_bytes({"error": str(exc)})
        except (RequestValidationError, ValueError) as exc:
            status_code = int(HTTPStatus.BAD_REQUEST)
            self.metrics.record_error("validation")
            resp_body = _json_bytes({"error": str(exc)})
        except Exception:  # pragma: no cover - defensive 500 guard
            status_code = int(HTTPStatus.INTERNAL_SERVER_ERROR)
            self.metrics.record_error("internal")
            resp_body = _json_bytes({"error": "Internal inference server error."})
        finally:
            total_latency_ms = (time.perf_counter() - started) * 1000.0
            self.metrics.record_request(
                method=upper_method,
                path=path,
                status_code=status_code,
                latency_ms=total_latency_ms,
            )

        resp_headers["Content-Length"] = str(len(resp_body))
        return status_code, resp_headers, resp_body


def create_http_server(
    predictor: ChurnPredictor,
    *,
    host: str = "127.0.0.1",
    port: int = 8000,
    max_batch_size: int = DEFAULT_MAX_BATCH_SIZE,
    max_payload_bytes: int = DEFAULT_MAX_PAYLOAD_BYTES,
    metrics: InferenceMetricsRegistry | None = None,
) -> tuple[ThreadingHTTPServer, ChurnServingApp]:
    """Create a multi-threaded stdlib HTTP server wired to ChurnServingApp."""
    app = ChurnServingApp(
        predictor,
        metrics=metrics,
        max_batch_size=max_batch_size,
        max_payload_bytes=max_payload_bytes,
    )

    class _Handler(BaseHTTPRequestHandler):
        def _dispatch(self) -> None:
            content_length_raw = self.headers.get("Content-Length")
            body: bytes | None = None
            if content_length_raw is not None:
                try:
                    content_length = int(content_length_raw)
                except ValueError:
                    content_length = -1
                if content_length < 0:
                    bad = _json_bytes({"error": "Invalid Content-Length header."})
                    self.send_response(int(HTTPStatus.BAD_REQUEST))
                    self.send_header("Content-Type", "application/json; charset=utf-8")
                    self.send_header("Content-Length", str(len(bad)))
                    self.end_headers()
                    self.wfile.write(bad)
                    return
                if content_length > app.max_payload_bytes:
                    too_big = _json_bytes(
                        {"error": f"Request body exceeds maximum size of {app.max_payload_bytes} bytes."}
                    )
                    app.metrics.record_error("validation")
                    self.send_response(int(HTTPStatus.REQUEST_ENTITY_TOO_LARGE))
                    self.send_header("Content-Type", "application/json; charset=utf-8")
                    self.send_header("Content-Length", str(len(too_big)))
                    self.end_headers()
                    self.wfile.write(too_big)
                    return
                body = self.rfile.read(content_length)

            status_code, resp_headers, resp_body = app.handle_request(
                self.command,
                self.path,
                body=body,
                headers=self.headers,
            )
            self.send_response(status_code)
            for key, value in resp_headers.items():
                self.send_header(key, value)
            self.end_headers()
            self.wfile.write(resp_body)

        def do_GET(self) -> None:  # noqa: N802
            self._dispatch()

        def do_POST(self) -> None:  # noqa: N802
            self._dispatch()

        def do_PUT(self) -> None:  # noqa: N802
            self._dispatch()

        def do_PATCH(self) -> None:  # noqa: N802
            self._dispatch()

        def do_DELETE(self) -> None:  # noqa: N802
            self._dispatch()

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

    server = ThreadingHTTPServer((host, port), _Handler)
    return server, app


def create_fastapi_app(
    predictor: ChurnPredictor,
    *,
    max_batch_size: int = DEFAULT_MAX_BATCH_SIZE,
    metrics: InferenceMetricsRegistry | None = None,
) -> Any:
    """Build an optional FastAPI ASGI application backed by ChurnServingApp."""
    try:
        from fastapi import FastAPI, Request, Response
    except ImportError as exc:  # pragma: no cover - optional runtime adapter
        raise RuntimeError(
            "FastAPI is not installed. Run 'churn-predictor serve' for the built-in HTTP server "
            "or install fastapi and uvicorn."
        ) from exc

    serving_app = ChurnServingApp(
        predictor,
        metrics=metrics,
        max_batch_size=max_batch_size,
    )
    api = FastAPI(title="Customer Churn Inference API", version=PACKAGE_VERSION)

    @api.api_route("/{full_path:path}", methods=["GET", "POST", "PUT", "PATCH", "DELETE"])
    async def _proxy(request: Request) -> Response:
        body = await request.body()
        target = request.url.path
        if request.url.query:
            target = f"{target}?{request.url.query}"
        status_code, resp_headers, resp_body = serving_app.handle_request(
            request.method,
            target,
            body=body,
            headers=request.headers,
        )
        content_type = resp_headers.pop("Content-Type", "application/json; charset=utf-8")
        resp_headers.pop("Content-Length", None)
        return Response(
            content=resp_body,
            status_code=status_code,
            headers=resp_headers,
            media_type=content_type,
        )

    return api


def serve_http(
    artifact_path: str,
    *,
    host: str = "127.0.0.1",
    port: int = 8000,
    max_batch_size: int = DEFAULT_MAX_BATCH_SIZE,
) -> None:
    """Load a trained churn artifact and run the blocking REST inference server."""
    predictor = ChurnPredictor.from_artifact(artifact_path)
    server, _ = create_http_server(
        predictor,
        host=host,
        port=port,
        max_batch_size=max_batch_size,
    )
    bound_host, bound_port = server.server_address[:2]
    print(
        f"Serving churn model '{predictor.model_name}' "
        f"(threshold={predictor.decision_threshold:.4f}) at http://{bound_host}:{bound_port}"
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:  # pragma: no cover - interactive shutdown
        pass
    finally:
        server.server_close()
