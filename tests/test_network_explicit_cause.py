"""Explicit causes attribute failures; Python's incidental context does not."""
import importlib.util
from contextlib import AsyncExitStack, asynccontextmanager
from pathlib import Path

import pytest
from amplifier_core import llm_errors as errors

spec = importlib.util.spec_from_file_location("automatic_context_boundary", Path(__file__).with_name("test_network_boundary.py"))
boundary = importlib.util.module_from_spec(spec)
spec.loader.exec_module(boundary)
matrix, httpx, network = boundary.matrix, boundary.httpx, boundary.network
local_only_sockets = matrix.local_only_sockets


@asynccontextmanager
async def automatic_context_provider(streaming):
    async with AsyncExitStack() as stack:
        refused = await stack.enter_async_context(matrix.endpoint("refused"))
        reply = b"HTTP/1.1 200 OK\r\nContent-Length: 7\r\n\r\npartial"
        url, counts = await stack.enter_async_context(boundary.local_response(reply))
        main, fallback = httpx.AsyncClient(), httpx.AsyncClient()
        stack.push_async_callback(fallback.aclose)
        counts.update(probes=0, deliveries=0)
        async def middleware(req):
            if req.url.path.endswith("/probe"):
                return
            try:
                counts["probes"] += 1
                await main.get(refused + "/probe")
            except httpx.HTTPError:
                # Neither callback nor this hook assigns a cause/context or
                # removes/changes a hook or trace callable. Python adds context.
                await fallback.post(url + "/generation", json={"input": "local fake generation"})
        async def after(response):
            assert await response.aread() == b"partial"
            counts["deliveries"] += 1
            raise httpx.ReadError("fallback response processing failed", request=response.request)
        main.event_hooks["request"].append(middleware)
        fallback.event_hooks["response"].append(after)
        p = await stack.enter_async_context(boundary.supplied_client(main, streaming, url))
        yield p, counts


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True])
async def test_automatic_context_never_attributes_auxiliary_failure(streaming):
    async with automatic_context_provider(streaming) as (p, counts):
        with pytest.raises(errors.LLMError) as caught:
            await p.complete(matrix.request())
        assert type(caught.value) is errors.LLMError
        assert counts == {"sends": 1, "probes": 1, "deliveries": 1}
        full = network.exception_chain(caught.value)
        causal = network.explicit_cause_chain(caught.value)
        assert any(isinstance(e, httpx.ConnectError) for e in full)
        assert not any(isinstance(e, httpx.ConnectError) for e in causal)


@pytest.mark.asyncio
async def test_context_only_report_cannot_authorize_failure():
    with network.observe_response():
        req = httpx.Request("GET", "http://127.0.0.1:9")
        await network.trace_request(req)
        report = RuntimeError("transport failure")
        await req.extensions["trace"]("connection.connect_tcp.failed", {"exception": report})
        error = httpx.ReadError("caller failure")
        error.__context__ = report
        assert not network.can_promote(error)
        error.__cause__ = report
        assert network.can_promote(error)


@pytest.mark.asyncio
async def test_explicit_cause_walk_rejects_cycles_and_more_than_64_objects():
    report = RuntimeError("report")
    error = report
    for _ in range(63):
        outer = RuntimeError("outer"); outer.__cause__ = error; error = outer
    assert len(network.explicit_cause_chain(error)) == 64
    outer = RuntimeError("65th"); outer.__cause__ = error
    with pytest.raises(ValueError):
        network.explicit_cause_chain(outer)
    cycle = RuntimeError("cycle"); cycle.__cause__ = cycle
    with pytest.raises(ValueError):
        network.explicit_cause_chain(cycle)
    with network.observe_response():
        req = httpx.Request("GET", "http://127.0.0.1:9")
        await network.trace_request(req)
        await req.extensions["trace"]("connection.connect_tcp.failed", {"exception": report})
        assert not network.can_promote(outer)
        assert not network.can_promote(cycle)
