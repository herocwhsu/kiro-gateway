# -*- coding: utf-8 -*-
"""Unit tests for Kiro usage reporting fixes and gateway telemetry."""

import json
from unittest.mock import AsyncMock, Mock, patch

import pytest

from kiro.parsers import AwsEventStreamParser
from kiro.responses_adapter import ResponseStateStore, chat_stream_to_responses
from kiro.models_openai import ChatMessage
from kiro.streaming_anthropic import collect_anthropic_response, stream_kiro_to_anthropic
from kiro.streaming_core import KiroEvent, StreamResult
from kiro.streaming_openai import stream_kiro_to_openai_internal


def _parse_sse_events(chunks):
    parsed = []
    for chunk in chunks:
        for line in chunk.splitlines():
            if line.startswith("data: "):
                data = line.removeprefix("data: ").strip()
                if data and data != "[DONE]":
                    parsed.append(json.loads(data))
    return parsed


@pytest.fixture
def mock_response():
    resp = Mock()
    resp.aclose = AsyncMock()
    return resp


@pytest.fixture
def mock_model_cache():
    cache = Mock()
    cache.get_max_input_tokens = Mock(return_value=200000)
    return cache


@pytest.fixture
def mock_auth_manager():
    return Mock()


class TestAnthropicUsageFixes:
    @pytest.mark.asyncio
    async def test_streaming_emits_kiro_input_tokens_and_captures_float_credits(
        self, mock_response, mock_model_cache, mock_auth_manager
    ):
        async def mock_parse_kiro_stream(*args, **kwargs):
            yield KiroEvent(type="content", content="Hello world")
            yield KiroEvent(type="usage", usage=0.0425)
            yield KiroEvent(type="context_usage", context_usage_percentage=5.0)

        telemetry = {}
        chunks = []
        with patch("kiro.streaming_anthropic.parse_kiro_stream", mock_parse_kiro_stream):
            with patch("kiro.streaming_anthropic.parse_bracket_tool_calls", return_value=[]):
                with patch(
                    "kiro.streaming_anthropic.estimate_request_tokens",
                    return_value={"total_tokens": 123},
                ):
                    async for chunk in stream_kiro_to_anthropic(
                        mock_response,
                        "claude-sonnet-5.5",
                        mock_model_cache,
                        mock_auth_manager,
                        request_messages=[{"role": "user", "content": "hi"}],
                        telemetry_out=telemetry,
                    ):
                        chunks.append(chunk)

        events = _parse_sse_events(chunks)
        msg_start = next(e for e in events if e.get("type") == "message_start")
        msg_delta = next(e for e in events if e.get("type") == "message_delta")

        assert msg_start["message"]["usage"]["input_tokens"] == 123
        out_tokens = msg_delta["usage"]["output_tokens"]
        assert out_tokens > 0
        # 5.0% of 200000 = 10000 total -> input_tokens = 10000 - output_tokens
        assert msg_delta["usage"]["input_tokens"] == 10000 - out_tokens

        assert telemetry["credits_used"] == pytest.approx(0.0425)
        assert telemetry["context_usage_percentage"] == pytest.approx(5.0)
        assert telemetry["input_tokens"] == 10000 - out_tokens
        assert telemetry["output_tokens"] == out_tokens
        assert telemetry["input_token_source"] == "kiro_context_usage"
        assert telemetry["stop_reason"] == "end_turn"
        assert telemetry["ttft_ms"] is not None and telemetry["ttft_ms"] >= 0
        assert telemetry["tool_calls_count"] == 0
        assert telemetry["truncated"] is False

    @pytest.mark.asyncio
    async def test_streaming_omits_delta_input_tokens_when_context_usage_absent_or_zero(
        self, mock_response, mock_model_cache, mock_auth_manager
    ):
        async def mock_parse_kiro_stream(*args, **kwargs):
            yield KiroEvent(type="content", content="Hello")
            yield KiroEvent(type="context_usage", context_usage_percentage=0.0)

        telemetry = {}
        chunks = []
        with patch("kiro.streaming_anthropic.parse_kiro_stream", mock_parse_kiro_stream):
            with patch("kiro.streaming_anthropic.parse_bracket_tool_calls", return_value=[]):
                with patch(
                    "kiro.streaming_anthropic.estimate_request_tokens",
                    return_value={"total_tokens": 55},
                ):
                    async for chunk in stream_kiro_to_anthropic(
                        mock_response,
                        "claude-sonnet-5.5",
                        mock_model_cache,
                        mock_auth_manager,
                        request_messages=[{"role": "user", "content": "hi"}],
                        telemetry_out=telemetry,
                    ):
                        chunks.append(chunk)

        events = _parse_sse_events(chunks)
        msg_delta = next(e for e in events if e.get("type") == "message_delta")
        assert "input_tokens" not in msg_delta["usage"]
        assert telemetry["input_tokens"] == 55
        assert telemetry["input_token_source"] == "estimate"

    @pytest.mark.asyncio
    async def test_non_streaming_populates_telemetry_with_float_credits(
        self, mock_response, mock_model_cache, mock_auth_manager
    ):
        mock_result = StreamResult(
            content="Done",
            thinking_content="",
            tool_calls=[],
            usage=0.015,
            context_usage_percentage=2.5,
        )
        telemetry = {}
        with patch(
            "kiro.streaming_anthropic.collect_stream_to_result",
            new=AsyncMock(return_value=mock_result),
        ):
            response = await collect_anthropic_response(
                mock_response,
                "claude-opus-5.5",
                mock_model_cache,
                mock_auth_manager,
                telemetry_out=telemetry,
            )

        out_tokens = response["usage"]["output_tokens"]
        assert response["usage"]["input_tokens"] == 5000 - out_tokens
        assert telemetry["credits_used"] == pytest.approx(0.015)
        assert telemetry["context_usage_percentage"] == pytest.approx(2.5)
        assert telemetry["input_token_source"] == "kiro_context_usage"
        assert telemetry["stop_reason"] == "end_turn"


class TestKiroMeteringEventParser:
    def test_parses_real_kiro_metering_event_with_unit_prefix(self):
        parser = AwsEventStreamParser()
        raw = (
            b'{"content":"OK"}'
            b'{"contextUsagePercentage":0.1899}'
            b'{"unit":"credit","unitPlural":"credits","usage":0.0048927403648424544}'
        )
        events = parser.feed(raw)
        usage_events = [e for e in events if e["type"] == "usage"]
        assert len(usage_events) == 1
        assert usage_events[0]["data"] == pytest.approx(0.0048927403648424544)
        ctx_events = [e for e in events if e["type"] == "context_usage"]
        assert len(ctx_events) == 1
        assert ctx_events[0]["data"] == pytest.approx(0.1899)


class TestOpenAIAndResponsesUsageFixes:
    @pytest.mark.asyncio
    async def test_openai_streaming_populates_telemetry_out(
        self, mock_response, mock_model_cache, mock_auth_manager
    ):
        async def mock_parse_kiro_stream(*args, **kwargs):
            yield KiroEvent(type="content", content="Reply")
            yield KiroEvent(type="usage", usage=0.031)
            yield KiroEvent(type="context_usage", context_usage_percentage=1.0)

        telemetry = {}
        chunks = []
        with patch("kiro.streaming_openai.parse_kiro_stream", mock_parse_kiro_stream):
            with patch("kiro.streaming_openai.parse_bracket_tool_calls", return_value=[]):
                async for chunk in stream_kiro_to_openai_internal(
                    Mock(),
                    mock_response,
                    "claude-sonnet-5.5",
                    mock_model_cache,
                    mock_auth_manager,
                    telemetry_out=telemetry,
                ):
                    chunks.append(chunk)

        events = _parse_sse_events(chunks)
        final_usage = next(e["usage"] for e in events if "usage" in e)
        assert final_usage["credits_used"] == pytest.approx(0.031)
        assert telemetry["credits_used"] == pytest.approx(0.031)
        assert telemetry["context_usage_percentage"] == pytest.approx(1.0)
        assert telemetry["total_tokens"] == 2000
        assert telemetry["input_token_source"] == "kiro_context_usage"
        assert telemetry["ttft_ms"] is not None and telemetry["ttft_ms"] >= 0

    @pytest.mark.asyncio
    async def test_responses_streaming_attaches_usage_on_completed(self):
        async def chat_stream():
            yield 'data: {"model":"claude-sonnet-5.5","choices":[{"delta":{"content":"Hi"}}]}\n\n'
            yield (
                'data: {"model":"claude-sonnet-5.5","choices":[{"delta":{},"finish_reason":"stop"}],'
                '"usage":{"prompt_tokens":420,"completion_tokens":12,"total_tokens":432,"credits_used":0.02}}\n\n'
            )
            yield "data: [DONE]\n\n"

        persisted = {}

        async def on_complete(response, assistant_message):
            persisted["response"] = response

        events = [
            json.loads(line.removeprefix("data: "))
            async for chunk in chat_stream_to_responses(
                chat_stream(), "resp_usage", "claude-sonnet-5.5", on_complete=on_complete
            )
            for line in chunk.splitlines()
            if line.startswith("data: ")
        ]

        completed = events[-1]
        assert completed["type"] == "response.completed"
        assert completed["response"]["usage"] == {
            "input_tokens": 420,
            "output_tokens": 12,
            "total_tokens": 432,
        }
        assert persisted["response"]["usage"] == completed["response"]["usage"]

    @pytest.mark.asyncio
    async def test_responses_streaming_omits_usage_when_absent(self):
        async def chat_stream():
            yield 'data: {"model":"claude-sonnet-5.5","choices":[{"delta":{"content":"Hi"}}]}\n\n'
            yield "data: [DONE]\n\n"

        events = [
            json.loads(line.removeprefix("data: "))
            async for chunk in chat_stream_to_responses(
                chat_stream(), "resp_no_usage", "claude-sonnet-5.5"
            )
            for line in chunk.splitlines()
            if line.startswith("data: ")
        ]

        assert "usage" not in events[-1]["response"]


class TestGatewayTelemetryModule:
    def test_infer_client_from_headers(self):
        from kiro.telemetry import infer_client

        assert infer_client({"user-agent": "claude-cli/2.1.0 (external, cli)"}) == "claude-cli"
        assert infer_client({"user-agent": "codex_cli_rs/0.174.0"}) == "codex"
        assert infer_client({"user-agent": "pi-ai/1.9.0", "x-app": "pi"}) == "pi"
        assert infer_client({"user-agent": "Anthropic/JS 0.55.0"}) == "anthropic-sdk"
        assert infer_client({"user-agent": "curl/8.7.1"}) == "curl"
        assert infer_client({"x-kiro-client": "my-eval"}) == "my-eval"
        assert infer_client({}) == "unknown"

    def test_record_usage_writes_jsonl_and_is_fail_open(self, tmp_path):
        from kiro.telemetry import UsageEvent, write_usage_jsonl

        log_path = tmp_path / "usage.jsonl"
        ev = UsageEvent(
            endpoint="/v1/messages",
            client="claude-cli",
            model="claude-sonnet-5.5",
            stream=True,
            status_code=200,
            input_tokens=1500,
            output_tokens=120,
            total_tokens=1620,
            input_token_source="kiro_context_usage",
            context_usage_percentage=0.81,
            credits_used=0.018,
            ttft_ms=412.5,
            duration_ms=1280.4,
            tool_calls_count=1,
            stop_reason="tool_use",
            truncated=False,
        )

        assert write_usage_jsonl(ev, str(log_path)) is True
        lines = log_path.read_text(encoding="utf-8").strip().splitlines()
        assert len(lines) == 1
        row = json.loads(lines[0])
        assert row["endpoint"] == "/v1/messages"
        assert row["client"] == "claude-cli"
        assert row["model"] == "claude-sonnet-5.5"
        assert row["credits_used"] == pytest.approx(0.018)
        assert row["context_usage_percentage"] == pytest.approx(0.81)
        assert row["ttft_ms"] == pytest.approx(412.5)
        assert row["duration_ms"] == pytest.approx(1280.4)
        assert row["tool_calls_count"] == 1
        assert row["timestamp"]

        # Fail-open on unwritable path (directory as file path)
        assert write_usage_jsonl(ev, str(tmp_path)) is False

    def test_build_langfuse_batch_includes_credits_and_tokens(self):
        from kiro.telemetry import UsageEvent, build_langfuse_batch

        ev = UsageEvent(
            endpoint="/v1/responses",
            client="codex",
            model="claude-sonnet-5.5",
            stream=True,
            status_code=200,
            input_tokens=800,
            output_tokens=50,
            total_tokens=850,
            input_token_source="kiro_context_usage",
            context_usage_percentage=0.425,
            credits_used=0.011,
            ttft_ms=300.0,
            duration_ms=950.0,
            stop_reason="stop",
        )
        batch = build_langfuse_batch(ev)
        assert len(batch) == 2
        trace_ev, gen_ev = batch[0], batch[1]
        assert trace_ev["type"] == "trace-create"
        assert gen_ev["type"] == "generation-create"
        assert trace_ev["body"]["id"] == gen_ev["body"]["traceId"]
        assert "kiro-gateway" in trace_ev["body"]["tags"]
        assert "client:codex" in trace_ev["body"]["tags"]
        assert gen_ev["body"]["model"] == "kiro/claude-sonnet-5.5"
        assert gen_ev["body"]["usage"]["input"] == 800
        assert gen_ev["body"]["usage"]["output"] == 50
        assert gen_ev["body"]["metadata"]["input_tokens"] == 800
        assert gen_ev["body"]["metadata"]["output_tokens"] == 50
        assert gen_ev["body"]["metadata"]["total_tokens"] == 850
        assert gen_ev["body"]["metadata"]["credits_used"] == pytest.approx(0.011)
        assert gen_ev["body"]["metadata"]["ttft_ms"] == pytest.approx(300.0)
        assert gen_ev["body"]["metadata"]["context_usage_percentage"] == pytest.approx(0.425)
        assert gen_ev["body"]["startTime"] < gen_ev["body"]["endTime"]
        assert gen_ev["body"]["startTime"] < gen_ev["body"]["completionStartTime"] <= gen_ev["body"]["endTime"]

    @pytest.mark.asyncio
    async def test_emit_langfuse_skips_excluded_clients_and_fails_open(self):
        import httpx
        from kiro.telemetry import UsageEvent, emit_langfuse

        ev = UsageEvent(
            endpoint="/v1/messages",
            client="pi",
            model="claude-sonnet-5.5",
            stream=True,
            status_code=200,
        )
        # Skip list prevents duplicate tracing for clients that already trace natively
        mock_client = AsyncMock()
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)
        with patch("kiro.telemetry.httpx.AsyncClient", return_value=mock_client):
            sent = await emit_langfuse(
                ev,
                host="http://localhost:3000",
                public_key="pk-lf-test",
                secret_key="sk-lf-test",
                skip_clients={"pi"},
            )
            assert sent is False
            mock_client.post.assert_not_called()

        # Connection failure fails open without raising
        ev2 = UsageEvent(
            endpoint="/v1/messages",
            client="claude-cli",
            model="claude-sonnet-5.5",
            stream=True,
            status_code=200,
        )
        mock_client.post = AsyncMock(side_effect=httpx.ConnectError("connection refused"))
        with patch("kiro.telemetry.httpx.AsyncClient", return_value=mock_client):
            sent2 = await emit_langfuse(
                ev2,
                host="http://127.0.0.1:9",
                public_key="pk-lf-test",
                secret_key="sk-lf-test",
                skip_clients=set(),
                timeout=0.2,
            )
            assert sent2 is False

        # Successful ingestion returns True and posts Basic auth + batch payload
        ok_resp = Mock(status_code=207)
        mock_client.post = AsyncMock(return_value=ok_resp)
        with patch("kiro.telemetry.httpx.AsyncClient", return_value=mock_client):
            sent3 = await emit_langfuse(
                ev2,
                host="http://localhost:3000",
                public_key="pk-lf-test",
                secret_key="sk-lf-test",
                skip_clients=set(),
            )
            assert sent3 is True
            call_args = mock_client.post.call_args
            assert call_args.args[0] == "http://localhost:3000/api/public/ingestion"
            assert call_args.kwargs["headers"]["Authorization"].startswith("Basic ")
            assert len(call_args.kwargs["json"]["batch"]) == 2


class TestOneMillionContextAndStoreCap:
    def test_config_defaults_for_1m_context_and_responses_store(self):
        from kiro.config import (
            DEFAULT_MAX_INPUT_TOKENS,
            RESPONSES_STORE_MAX_BYTES,
            RESPONSES_STORE_MAX_ENTRIES,
            RESPONSES_STORE_TTL_SECONDS,
        )

        assert DEFAULT_MAX_INPUT_TOKENS == 1_000_000
        assert RESPONSES_STORE_MAX_ENTRIES == 500
        assert RESPONSES_STORE_TTL_SECONDS == 259200
        assert RESPONSES_STORE_MAX_BYTES == 256 * 1024 * 1024

    def test_responses_store_enforces_max_total_bytes_while_keeping_latest(self):
        store = ResponseStateStore(max_entries=500, ttl_seconds=259200, max_total_bytes=600)
        msg_big = [ChatMessage(role="user", content="x" * 250)]

        store.put("resp_1", "claude-sonnet-5.5", msg_big)
        store.put("resp_2", "claude-sonnet-5.5", msg_big)
        store.put("resp_3", "claude-sonnet-5.5", msg_big)

        # resp_1 evicted by byte cap; latest entries retained
        assert store.get("resp_1") is None
        assert store.get("resp_3") is not None

        # Even a single snapshot larger than max_total_bytes is retained (never self-evicts)
        huge = [ChatMessage(role="user", content="y" * 2000)]
        store.put("resp_huge", "claude-sonnet-5.5", huge)
        assert store.get("resp_huge") is not None
        assert store.get("resp_3") is None
