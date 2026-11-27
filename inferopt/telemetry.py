"""Bounded-label Prometheus metrics and optional OTLP spans."""

import logging
import os

from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from prometheus_client import Counter, Histogram

requests = Counter("inferopt_requests", "Gateway requests", ["mode", "status", "cache"])
latency = Histogram("inferopt_request_duration_seconds", "End-to-end request latency", ["mode"])
tokens = Counter("inferopt_observed_tokens", "Tokens reported by upstream", ["mode", "direction"])
provider_errors = Counter("inferopt_provider_errors", "Failed provider attempts", ["mode"])
logger = logging.getLogger("uvicorn.error")
tracer = trace.get_tracer("inferopt.gateway")


def setup_tracing():
    endpoint = os.getenv("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT")
    if not endpoint:
        return None
    provider = TracerProvider(resource=Resource.create({"service.name": "inferopt-gateway"}))
    provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(endpoint=endpoint)))
    trace.set_tracer_provider(provider)
    return provider
