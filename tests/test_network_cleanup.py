"""Closed cleanup tolerance; all other later reports decide again."""
import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("cleanup_boundary", Path(__file__).with_name("test_network_boundary.py"))
boundary = importlib.util.module_from_spec(spec)
spec.loader.exec_module(boundary)
network, httpx = boundary.network, boundary.httpx
EXPECTED = {"http11.response_closed." + suffix for suffix in ("started", "complete", "failed")}


@pytest.mark.asyncio
async def test_cleanup_list_is_exact():
    assert network.CLEANUP_EVENTS == EXPECTED


@pytest.mark.asyncio
@pytest.mark.parametrize("event", sorted(EXPECTED))
async def test_cleanup_only_never_counts_as_report(event):
    with network.observe_response():
        req = httpx.Request("GET", "http://127.0.0.1:9")
        await network.trace_request(req)
        report = RuntimeError("cleanup exception")
        await req.extensions["trace"](event, {"exception": report})
        record = network._response_state.get()["requests"][req]
        assert record["last"] is None and record["failure"] is None
        error = httpx.ConnectError("mapped"); error.__cause__ = report
        assert not network.can_promote(error)


@pytest.mark.asyncio
@pytest.mark.parametrize("event", sorted(EXPECTED))
async def test_cleanup_preserves_report_exception_identity(event):
    with network.observe_response():
        req = httpx.Request("GET", "http://127.0.0.1:9")
        await network.trace_request(req)
        report = RuntimeError("pre-answer")
        trace = req.extensions["trace"]
        await trace("http11.receive_response_headers.failed", {"exception": report})
        await trace(event, {"exception": RuntimeError("cleanup")})
        error = httpx.ReadError("mapped"); error.__cause__ = report
        assert network.can_promote(error)


@pytest.mark.asyncio
@pytest.mark.parametrize("event", ["http11.send_request_headers.started", "connection.retry.started",
    "connection.connect_tcp.started", "connection.close.complete", "http11.receive_response_headers.started",
    "http11.receive_response_headers.complete", "http11.receive_response_body.started",
    "http11.receive_response_body.complete", "http11.receive_response_body.failed"])
async def test_every_other_later_event_invalidates_failure(event):
    with network.observe_response():
        req = httpx.Request("GET", "http://127.0.0.1:9")
        await network.trace_request(req)
        report = RuntimeError("pre-answer")
        trace = req.extensions["trace"]
        await trace("connection.connect_tcp.failed", {"exception": report})
        error = httpx.ConnectError("mapped"); error.__cause__ = report
        assert network.can_promote(error)
        await trace(event, {"exception": RuntimeError("later event")})
        for cleanup in sorted(EXPECTED):
            await trace(cleanup, {})
        assert not network.can_promote(error)


@pytest.mark.asyncio
async def test_prior_final_head_on_same_record_blocks_later_header_failure():
    # A redirect or HTTP-core connection retry can reuse trace state. Even if
    # a later header read fails, completed final headers can never be erased.
    with network.observe_response():
        req = httpx.Request("GET", "http://127.0.0.1:9")
        await network.trace_request(req)
        report = RuntimeError("later hop")
        trace = req.extensions["trace"]
        await trace("http11.receive_response_headers.complete", {})
        await trace("http11.receive_response_headers.failed", {"exception": report})
        for cleanup in sorted(EXPECTED):
            await trace(cleanup, {})
        error = httpx.ReadError("mapped"); error.__cause__ = report
        assert not network.can_promote(error)
