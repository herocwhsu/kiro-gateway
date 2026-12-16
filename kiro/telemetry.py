# -*- coding: utf-8 -*-
"""Lightweight fail-open usage telemetry for Kiro Gateway.

Records per-request metrics (tokens, Kiro context usage %, Kiro credits, TTFT,
duration, stop reason, errors, client) to:
  1. Structured INFO log line
  2. Append-only JSONL file (USAGE_LOG_FILE, default debug_logs/usage.jsonl)
  3. Optional async Langfuse ingestion (when LANGFUSE_HOST + keys are configured)
"""

import asyncio
import base64
import json
import os
import threading
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Set

import httpx
from loguru import logger

from kiro.pricing import estimate_cost_usd

_FILE_LOCK = threading.Lock()
_PENDING_TASKS: Set[asyncio.Task] = set()
_WRITE_WARNED: Set[str] = set()


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


@dataclass
class UsageEvent:
    endpoint: str
    client: str
    model: str
    stream: bool
    status_code: int
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    input_token_source: str = "estimate"
    context_usage_percentage: Optional[float] = None
    credits_used: Optional[float] = None
    ttft_ms: Optional[float] = None
    duration_ms: float = 0.0
    tool_calls_count: int = 0
    stop_reason: Optional[str] = None
    truncated: bool = False
    error: Optional[str] = None
    account_id: Optional[str] = None
    timestamp: str = field(default_factory=_utc_now_iso)


def infer_client(headers: Mapping[str, str]) -> str:
    lowered = {k.lower(): v for k, v in headers.items()}
    explicit = (lowered.get("x-kiro-client") or "").strip()
    if explicit:
        return explicit[:64]

    x_app = (lowered.get("x-app") or "").strip().lower()
    ua = (lowered.get("user-agent") or "").strip()
    ua_lower = ua.lower()

    if "pi" == x_app or "pi-ai" in ua_lower or "pi-coding-agent" in ua_lower:
        return "pi"
    if "claude-cli" in ua_lower or "claude-code" in ua_lower:
        return "claude-cli"
    if "codex" in ua_lower:
        return "codex"
    if "hermes" in ua_lower:
        return "hermes"
    if "anthropic" in ua_lower:
        return "anthropic-sdk"
    if "openai" in ua_lower:
        return "openai-sdk"
    if "curl/" in ua_lower:
        return "curl"
    if ua:
        return ua.split("/", 1)[0].split(" ", 1)[0][:48]
    return "unknown"


def write_usage_jsonl(event: UsageEvent, log_path: str) -> bool:
    try:
        path = Path(log_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(asdict(event), ensure_ascii=False) + "\n"
        with _FILE_LOCK:
            with path.open("a", encoding="utf-8") as fh:
                fh.write(line)
        return True
    except Exception as exc:
        if log_path not in _WRITE_WARNED:
            _WRITE_WARNED.add(log_path)
            logger.warning(f"[Telemetry] Cannot write usage JSONL ({log_path}): {exc}")
        return False


def _iso_from_dt(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def build_langfuse_batch(event: UsageEvent) -> list[Dict[str, Any]]:
    trace_id = str(uuid.uuid4())
    gen_id = str(uuid.uuid4())
    end_ts = event.timestamp
    try:
        end_dt = datetime.fromisoformat(end_ts.replace("Z", "+00:00"))
    except ValueError:
        end_dt = datetime.now(timezone.utc)
        end_ts = _iso_from_dt(end_dt)

    start_dt = end_dt - timedelta(milliseconds=max(0.0, float(event.duration_ms or 0.0)))
    start_ts = _iso_from_dt(start_dt)

    completion_start_ts: Optional[str] = None
    if event.ttft_ms is not None and event.ttft_ms >= 0:
        ttft_clamped = min(float(event.ttft_ms), max(0.0, float(event.duration_ms or 0.0)))
        completion_start_ts = _iso_from_dt(start_dt + timedelta(milliseconds=ttft_clamped))

    model_name = f"kiro/{event.model}" if event.model and not event.model.startswith("kiro/") else (event.model or "kiro/unknown")
    level = "ERROR" if event.status_code >= 400 or event.error else "DEFAULT"

    tags = [
        "kiro-gateway",
        f"harness:{event.client}",
        f"client:{event.client}",
        f"endpoint:{event.endpoint}",
        f"model:{event.model}",
    ]
    if event.truncated:
        tags.append("truncated")

    total_tokens = event.total_tokens or (event.input_tokens + event.output_tokens)
    cost_usd = estimate_cost_usd(event.model, event.input_tokens, event.output_tokens)
    metadata: Dict[str, Any] = {
        "source": "kiro-gateway",
        "endpoint": event.endpoint,
        "client": event.client,
        "stream": event.stream,
        "status_code": event.status_code,
        "input_tokens": event.input_tokens,
        "output_tokens": event.output_tokens,
        "total_tokens": total_tokens,
        "input_token_source": event.input_token_source,
        "context_usage_percentage": event.context_usage_percentage,
        "credits_used": event.credits_used,
        "ttft_ms": event.ttft_ms,
        "duration_ms": event.duration_ms,
        "tool_calls_count": event.tool_calls_count,
        "stop_reason": event.stop_reason,
        "truncated": event.truncated,
    }
    if cost_usd > 0:
        metadata["cost_usd"] = cost_usd
    if event.account_id:
        metadata["account_id"] = event.account_id
    if event.error:
        metadata["error"] = event.error

    usage_body: Dict[str, Any] = {
        "input": event.input_tokens,
        "output": event.output_tokens,
        "total": total_tokens,
        "unit": "TOKENS",
    }
    if cost_usd > 0:
        usage_body["totalCost"] = cost_usd

    gen_body: Dict[str, Any] = {
        "id": gen_id,
        "traceId": trace_id,
        "name": f"kiro:{event.endpoint}",
        "model": model_name,
        "startTime": start_ts,
        "endTime": end_ts,
        "level": level,
        "usage": usage_body,
        "metadata": metadata,
    }
    if completion_start_ts is not None:
        gen_body["completionStartTime"] = completion_start_ts
    if event.error:
        gen_body["statusMessage"] = event.error[:500]

    trace_body: Dict[str, Any] = {
        "id": trace_id,
        "timestamp": start_ts,
        "name": f"kiro-gateway:{event.client}",
        "tags": tags,
        "metadata": metadata,
    }

    return [
        {"id": str(uuid.uuid4()), "type": "trace-create", "timestamp": start_ts, "body": trace_body},
        {"id": str(uuid.uuid4()), "type": "generation-create", "timestamp": end_ts, "body": gen_body},
    ]


def build_langfuse_otlp(event: UsageEvent) -> Dict[str, Any]:
    """Build an OTLP/HTTP JSON payload for Langfuse v4 /api/public/otel/v1/traces."""
    trace_id = uuid.uuid4().hex
    span_id = uuid.uuid4().hex[:16]
    end_ns = int(datetime.now(timezone.utc).timestamp() * 1_000_000_000)
    dur_ns = int(max(0.0, event.duration_ms) * 1_000_000)
    start_ns = max(0, end_ns - dur_ns)
    model_name = (
        f"kiro/{event.model}"
        if event.model and not event.model.startswith("kiro/")
        else (event.model or "kiro/unknown")
    )
    level = "ERROR" if event.status_code >= 400 or event.error else "DEFAULT"
    cost_usd = estimate_cost_usd(event.model, event.input_tokens, event.output_tokens)
    tags = [
        "kiro-gateway",
        f"harness:{event.client}",
        f"client:{event.client}",
        f"endpoint:{event.endpoint}",
        f"model:{event.model}",
    ]
    if event.truncated:
        tags.append("truncated")

    attrs: list[Dict[str, Any]] = [
        {"key": "langfuse.observation.type", "value": {"stringValue": "generation"}},
        {"key": "langfuse.trace.name", "value": {"stringValue": f"kiro-gateway:{event.client}"}},
        {"key": "langfuse.trace.tags", "value": {"arrayValue": {"values": [{"stringValue": t} for t in tags]}}},
        {"key": "langfuse.observation.model.name", "value": {"stringValue": model_name}},
        {"key": "langfuse.observation.level", "value": {"stringValue": level}},
        {
            "key": "langfuse.observation.usage_details",
            "value": {"stringValue": json.dumps({"input": event.input_tokens, "output": event.output_tokens})},
        },
        {"key": "langfuse.observation.metadata.source", "value": {"stringValue": "kiro-gateway"}},
        {"key": "langfuse.observation.metadata.endpoint", "value": {"stringValue": event.endpoint}},
        {"key": "langfuse.observation.metadata.client", "value": {"stringValue": event.client}},
        {"key": "langfuse.observation.metadata.status_code", "value": {"intValue": str(event.status_code)}},
        {"key": "langfuse.observation.metadata.credits_used", "value": {"doubleValue": float(event.credits_used or 0.0)}},
    ]
    if cost_usd > 0:
        attrs.append({
            "key": "langfuse.observation.cost_details",
            "value": {"stringValue": json.dumps({"total": cost_usd})},
        })
    if event.error:
        attrs.append({"key": "langfuse.observation.metadata.error", "value": {"stringValue": event.error[:500]}})

    return {
        "resourceSpans": [{
            "resource": {"attributes": [{"key": "service.name", "value": {"stringValue": "kiro-gateway"}}]},
            "scopeSpans": [{
                "scope": {"name": "kiro-gateway/telemetry"},
                "spans": [{
                    "traceId": trace_id,
                    "spanId": span_id,
                    "name": f"kiro:{event.endpoint}",
                    "kind": 1,
                    "startTimeUnixNano": str(start_ns),
                    "endTimeUnixNano": str(end_ns),
                    "attributes": attrs,
                }],
            }],
        }]
    }


async def emit_langfuse(
    event: UsageEvent,
    *,
    host: Optional[str] = None,
    public_key: Optional[str] = None,
    secret_key: Optional[str] = None,
    cf_client_id: Optional[str] = None,
    cf_client_secret: Optional[str] = None,
    api_mode: Optional[str] = None,
    skip_clients: Optional[Set[str]] = None,
    timeout: float = 3.0,
) -> bool:
    lf_host = (host if host is not None else (os.getenv("LANGFUSE_HOST") or os.getenv("LANGFUSE_BASE_URL") or "")).strip().rstrip("/")
    lf_pk = (public_key if public_key is not None else os.getenv("LANGFUSE_PUBLIC_KEY", "")).strip()
    lf_sk = (secret_key if secret_key is not None else os.getenv("LANGFUSE_SECRET_KEY", "")).strip()
    lf_cf_id = (cf_client_id if cf_client_id is not None else os.getenv("CF_ACCESS_CLIENT_ID", "")).strip()
    lf_cf_secret = (cf_client_secret if cf_client_secret is not None else os.getenv("CF_ACCESS_CLIENT_SECRET", "")).strip()
    raw_mode = (api_mode if api_mode is not None else os.getenv("LANGFUSE_API_MODE", "ingestion")).strip().lower()
    use_otel = raw_mode in ("otel", "v4")

    if not lf_host or not lf_pk.startswith("pk-lf-") or not lf_sk.startswith("sk-lf-"):
        return False

    if skip_clients is None:
        raw_skip = os.getenv("LANGFUSE_SKIP_CLIENTS", "pi,claude-cli,codex")
        skip_clients = {item.strip().lower() for item in raw_skip.split(",") if item.strip()}

    if event.client.lower() in skip_clients:
        return False

    auth = base64.b64encode(f"{lf_pk}:{lf_sk}".encode("utf-8")).decode("ascii")
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Basic {auth}",
        "User-Agent": "kiro-gateway/1.0",
    }
    if lf_cf_id and lf_cf_secret:
        headers["CF-Access-Client-Id"] = lf_cf_id
        headers["CF-Access-Client-Secret"] = lf_cf_secret

    if use_otel:
        headers["x-langfuse-ingestion-version"] = "4"
        url = f"{lf_host}/api/public/otel/v1/traces"
        payload = build_langfuse_otlp(event)
    else:
        url = f"{lf_host}/api/public/ingestion"
        payload = {"batch": build_langfuse_batch(event)}

    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            resp = await client.post(
                url,
                headers=headers,
                json=payload,
            )
            if resp.status_code < 300:
                return True
            logger.debug(f"[Telemetry] Langfuse ingestion HTTP {resp.status_code}")
            return False
    except Exception as exc:
        logger.debug(f"[Telemetry] Langfuse ingestion skipped ({lf_host}): {exc}")
        return False


def format_usage_log(event: UsageEvent) -> str:
    ctx_str = f"{event.context_usage_percentage:.2f}%" if event.context_usage_percentage is not None else "-"
    credits_str = f"{event.credits_used:.4f}" if event.credits_used is not None else "-"
    ttft_str = f"{event.ttft_ms:.0f}ms" if event.ttft_ms is not None else "-"
    parts = [
        f"endpoint={event.endpoint}",
        f"client={event.client}",
        f"model={event.model}",
        f"status={event.status_code}",
        f"tokens={event.input_tokens}/{event.output_tokens}({event.input_token_source})",
        f"ctx={ctx_str}",
        f"credits={credits_str}",
        f"ttft={ttft_str}",
        f"dur={event.duration_ms:.0f}ms",
        f"tools={event.tool_calls_count}",
        f"stop={event.stop_reason or '-'}",
    ]
    if event.truncated:
        parts.append("truncated=true")
    if event.error:
        parts.append(f"err={event.error[:80]}")
    return "[Usage] " + " ".join(parts)


def record_usage(event: UsageEvent) -> None:
    logger.info(format_usage_log(event))

    if os.getenv("USAGE_LOG_ENABLED", "true").strip().lower() not in ("0", "false", "no", "off"):
        explicit_log_file = os.getenv("USAGE_LOG_FILE", "").strip()
        if explicit_log_file or not os.getenv("PYTEST_CURRENT_TEST"):
            write_usage_jsonl(event, explicit_log_file or "debug_logs/usage.jsonl")

    lf_host = (os.getenv("LANGFUSE_HOST") or os.getenv("LANGFUSE_BASE_URL") or "").strip()
    lf_pk = os.getenv("LANGFUSE_PUBLIC_KEY", "").strip()
    lf_sk = os.getenv("LANGFUSE_SECRET_KEY", "").strip()
    if lf_host and lf_pk.startswith("pk-lf-") and lf_sk.startswith("sk-lf-"):
        try:
            loop = asyncio.get_running_loop()
            task = loop.create_task(emit_langfuse(event))
            _PENDING_TASKS.add(task)
            task.add_done_callback(_PENDING_TASKS.discard)
        except RuntimeError:
            pass


def build_usage_event(
    *,
    endpoint: str,
    headers: Mapping[str, str],
    model: str,
    stream: bool,
    status_code: int,
    duration_ms: float,
    telemetry: Optional[Dict[str, Any]] = None,
    account_id: Optional[str] = None,
    error: Optional[str] = None,
    stop_reason_override: Optional[str] = None,
) -> UsageEvent:
    data = telemetry or {}
    in_tok = int(data.get("input_tokens") or 0)
    out_tok = int(data.get("output_tokens") or 0)
    tot_tok = int(data.get("total_tokens") or (in_tok + out_tok))
    return UsageEvent(
        endpoint=endpoint,
        client=infer_client(headers),
        model=model,
        stream=stream,
        status_code=status_code,
        input_tokens=in_tok,
        output_tokens=out_tok,
        total_tokens=tot_tok,
        input_token_source=str(data.get("input_token_source") or "estimate"),
        context_usage_percentage=data.get("context_usage_percentage"),
        credits_used=data.get("credits_used"),
        ttft_ms=data.get("ttft_ms"),
        duration_ms=round(duration_ms, 1),
        tool_calls_count=int(data.get("tool_calls_count") or 0),
        stop_reason=stop_reason_override or data.get("stop_reason"),
        truncated=bool(data.get("truncated", False)),
        error=error[:200] if error else None,
        account_id=account_id,
    )
