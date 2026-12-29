"""Offline real-SDK physical count/send and read-only indexed media contracts."""

import asyncio
import copy
import gc
import json
import traceback
import weakref
from types import SimpleNamespace

import httpx
import openai
import pytest
from amplifier_core.llm_errors import InvalidRequestError
from amplifier_core.message_models import (
    ChatRequest,
    ImageBlock,
    Message,
    TextBlock,
    ToolCallBlock,
    ToolSpec,
)
from amplifier_core.utils.retry import RetryConfig

from amplifier_module_provider_openai import OpenAIProvider, _token_count

KEY = "experimental.media.v1"
MODEL = "gpt-6.1-sol"
PIXELS = "cHJpdmF0ZS1pbWFnZS1ieXRlcw=="


def request(*, marked=True):
    return ChatRequest(model=MODEL, messages=[
        Message(role="user", content="Inspect"),
        Message(role="assistant", content=[ToolCallBlock(id="read-1", name="read_file", input={})]),
        Message(role="tool", tool_call_id="read-1", name="read_file", content=[
            TextBlock(text="before"), ImageBlock(source={
                "type": "base64", "media_type": "image/png", "data": PIXELS,
            }), TextBlock(text="after"),
        ], metadata={KEY: {"refs": [{"mime": "image/png"}]}} if marked else None),
    ])


def completed():
    return {
        "id": "resp-fixture", "object": "response", "created_at": 1,
        "model": MODEL, "status": "completed", "output": [{
            "type": "message", "id": "msg-fixture", "role": "assistant",
            "status": "completed",
            "content": [{"type": "output_text", "text": "OK", "annotations": []}],
        }], "usage": {"input_tokens": 12, "output_tokens": 1, "total_tokens": 13},
    }


class Capability:
    enabled = True

    def __init__(self, private):
        self.private = weakref.ref(private)
        self.allowed = True
        self.calls = []
        self.result = {"valid": True}

    def validate(self, value, *, purpose, request_options=None):
        self.calls.append((value is self.private(), purpose, copy.deepcopy(request_options)))
        if value is not self.private() or not self.allowed:
            raise ValueError("private pixels must not escape")
        return self.result


def fixture(private, *, streaming=False, hook=None, replies=None, http_mode="legacy", default_model=MODEL):
    cap = Capability(private)
    wires, events = [], []

    async def transport(req):
        body = json.loads(req.content)
        wires.append((req.url.path, body, dict(req.headers)))
        assert cap.allowed, "revoked media reached actual HTTP transport"
        if replies:
            response = replies.pop(0)
            if callable(response):
                return response(req)
            return response
        if req.url.path.endswith("input_tokens"):
            return httpx.Response(200, json={"input_tokens": 12})
        if body.get("stream"):
            a = {"type": "response.created", "response": {**completed(), "output": []}, "sequence_number": 0}
            b = {"type": "response.completed", "response": completed(), "sequence_number": 1}
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, text=(
                f"event: response.created\ndata: {json.dumps(a)}\n\n"
                f"event: response.completed\ndata: {json.dumps(b)}\n\n"
            ))
        return httpx.Response(200, json=completed())

    # Exercise both explicit injection families AND the actual SDK-owned
    # default. Only the network boundary is mocked, never SDK serialization.
    if http_mode in {"sdk-injected", "sdk-default"}:
        import httpx2

        legacy_transport = transport

        async def default_transport(req):
            response = await legacy_transport(req)
            return httpx2.Response(
                response.status_code, headers=dict(response.headers), content=await response.aread(),
            )

        mock_transport = httpx2.MockTransport(default_transport)
        if http_mode == "sdk-default":
            sdk = openai.AsyncOpenAI(
                api_key="offline-fixture", max_retries=0,
                base_url="https://api.openai.com/v1",
                organization="offline-org", project="offline-project",
            )
            http = sdk._client
            assert type(http) is openai._base_client.AsyncHttpxClientWrapper
            # Preserve the real default wrapper, pools, routing and send path.
            # Stub every selected pool (including environment proxy mounts) so
            # this test cannot contact the network.
            for pool in [http._transport, *http._mounts.values()]:
                if pool is not None:
                    pool.handle_async_request = mock_transport.handle_async_request
            http.event_hooks["request"] = [hook] if hook else []
        else:
            http = openai.DefaultAsyncHttpxClient(
                transport=mock_transport, trust_env=False,
                event_hooks={"request": [hook] if hook else []},
            )
    else:
        assert http_mode == "legacy"
        http = httpx.AsyncClient(transport=httpx.MockTransport(transport), trust_env=False,
                                 event_hooks={"request": [hook] if hook else []})
    if http_mode != "sdk-default":
        sdk = openai.AsyncOpenAI(api_key="offline-fixture", max_retries=0, http_client=http)
    p = OpenAIProvider(client=sdk, config={
        **({"default_model": default_model} if default_model is not None else {}),
        "use_streaming": streaming, "raw": True, "max_retries": 0,
    })

    async def emit(name, data):
        events.append((name, copy.deepcopy(data)))

    coordinator = SimpleNamespace(cap=cap, hooks=SimpleNamespace(emit=emit))
    coordinator.get_capability = lambda key: coordinator.cap if key == KEY else None
    p.coordinator = coordinator
    return p, cap, wires, events


def facts(p, req, *, model=MODEL, **kwargs):
    return p.get_media_request_support_for_request(request=req, model=model, **kwargs)


def test_indexed_support_is_readonly_and_needs_no_client_capability_or_pixels():
    p = OpenAIProvider(api_key=None, config={"default_model": MODEL})
    req = request()
    req.messages[2].content = [TextBlock(text="[Session image digest]")]
    before = req.model_dump()
    assert facts(p, req) == {"v": 2, "positions": [
        {"message_index": 0, "role": "user"}, {"message_index": 2, "role": "tool"},
    ], "mime_types": ["image/png", "image/jpeg", "image/webp"]}
    assert req.model_dump() == before and p._client is None
    first = facts(p, req)
    first["positions"].clear()
    assert len(facts(p, req)["positions"]) == 2


def test_indexed_support_uses_effective_model_not_provider_default():
    p, req = OpenAIProvider(api_key=None), request()
    p.default_model = "gpt-6.1-sol"
    req.model = "gpt-4.1"
    assert len(facts(p, req, model="gpt-4.1")["positions"]) == 2
    assert not facts(p, req)["positions"]
    options = {"model": "gpt-4.1-mini"}
    assert len(facts(p, req, model="gpt-4.1-mini", request_options=options)["positions"]) == 2
    assert not facts(p, req, model="gpt-4.1", request_options=options)["positions"]
    req.model = "unknown-deployment"
    assert not facts(p, req, model=req.model)["positions"]


@pytest.mark.parametrize("suffix", ["//", "?query=1", "#fragment", ";parameter"])
def test_indexed_support_requires_canonical_endpoint(suffix):
    p, req = OpenAIProvider(api_key=None), request()
    p.base_url = "https://api.openai.com/v1" + suffix
    assert not facts(p, req)["positions"]
    assert p._client is None


def test_indexed_support_does_not_claim_gif_without_animation_facts():
    p, req = OpenAIProvider(api_key=None), request()
    req.messages[0].content = [ImageBlock(source={
        "type": "base64", "media_type": "image/gif", "data": PIXELS,
    })]
    result = facts(p, req)
    assert not result["positions"]
    assert "image/gif" not in result["mime_types"]


@pytest.mark.parametrize("bad", ["orphan", "duplicate", "wrong", "following", "dual-conflict", "native", "model", "proxy"])
def test_indexed_support_refuses_ambiguous_opaque_or_unqualified_request(bad):
    p, req = OpenAIProvider(api_key=None, config={"default_model": MODEL}), request()
    if bad == "orphan":
        req.messages.pop(1)
    elif bad == "duplicate":
        req.messages.append(req.messages[2].model_copy(deep=True))
    elif bad == "wrong":
        req.messages[2].tool_call_id = "other"
    elif bad == "following":
        req.messages[1:3] = reversed(req.messages[1:3])
    elif bad == "dual-conflict":
        req.messages[1].tool_calls = [{"id": "read-1", "name": "other", "arguments": {}}]
    elif bad == "native":
        req.messages[1].metadata = {"openai:output_items": [{"type": "computer_call", "call_id": "read-1"}]}
    elif bad == "model":
        req.model = "unknown-deployment"
    elif bad == "proxy":
        p.base_url = "https://proxy.invalid/v1"
    assert facts(p, req)["positions"] == []
    assert p._client is None


def test_indexed_overlay_indices_and_equivalent_dual_core_calls():
    req, p = request(), OpenAIProvider(api_key=None, config={"default_model": MODEL})
    req.messages.insert(0, Message(role="system", content="overlay"))
    req.messages[2].tool_calls = [{"id": "read-1", "name": "read_file", "arguments": "{}"}]
    assert facts(p, req)["positions"] == [
        {"message_index": 1, "role": "user"}, {"message_index": 3, "role": "tool"},
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("default_model,selected", [
    (None, MODEL),
    (None, "gpt-6.2-astra"),
    ("gpt-6.2-astra", "gpt-6.2-sol"),
    (MODEL, "gpt-6.2-sol"),
])
async def test_model_union_rejects_facts_for_a_model_other_than_effective(default_model, selected):
    config = {"default_model": default_model} if default_model is not None else {}
    p = OpenAIProvider(api_key=None, config=config)
    req = request()
    req.model = selected
    before = req.model_dump()
    options = {"model": "unknown-deployment"}
    assert p.default_model == (default_model or "gpt-6.2-sol")
    assert p.get_media_request_support_for_request(
        request=req, model=selected, request_options=options,
    ) == {"v": 2, "positions": [], "mime_types": ["image/png", "image/jpeg", "image/webp"]}
    with pytest.raises(InvalidRequestError):
        p.request_budget(req, context_estimate=1, request_options=options)
    with pytest.raises(InvalidRequestError):
        await p.complete(req, request_options=options)
    assert p._client is None and req.model_dump() == before


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("http_mode", ["legacy", "sdk-injected", "sdk-default"])
async def test_fresh_model_unmarked_images_keep_both_sdk_transports(streaming, http_mode):
    req = request(marked=False)
    req.model = "gpt-6.2-sol"
    req.reasoning_effort = "medium"
    p, cap, wires, events = fixture(
        req, streaming=streaming, http_mode=http_mode, default_model=None,
    )
    before = req.model_dump()
    try:
        assert p.default_model == "gpt-6.2-sol"
        assert p.get_media_request_support_for_request(
            request=req, model=req.model,
        )["positions"] == [
            {"message_index": 0, "role": "user"}, {"message_index": 2, "role": "tool"},
        ]
        decision = await p.request_budget(req, context_estimate=4)
        response = await p.complete(req)
        assert response.content[0].text == "OK"
        assert decision["measurement"]["kind"] == "provider_count"
        assert [path for path, _, _ in wires] == [
            "/v1/responses/input_tokens", "/v1/responses/input_tokens", "/v1/responses",
        ]
        assert all(body["model"] == "gpt-6.2-sol" for _, body, _ in wires)
        assert all(body["input"] == wires[0][1]["input"] for _, body, _ in wires)
        assert wires[-1][1]["reasoning"]["effort"] == "medium"
        output = wires[-1][1]["input"][-1]
        assert output["type"] == "function_call_output" and output["call_id"] == "read-1"
        assert output["output"][1]["image_url"] == "data:image/png;base64," + PIXELS
        assert req.model_dump() == before and PIXELS not in json.dumps(events)
        assert cap.calls == []
    finally:
        await p.client.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("http_mode", ["legacy", "sdk-injected", "sdk-default"])
@pytest.mark.parametrize("model", [
    "gpt-4.1", "gpt-5", "gpt-5-2025-08-07", "gpt-6.2-astra", "gpt-6.2-sol",
])
async def test_exact_private_request_budget_count_and_send_same_pixels(streaming, http_mode, model, caplog):
    req = request()
    req.model = model
    req.messages[0].content = [TextBlock(text="Inspect"), ImageBlock(source={
        "type": "base64", "media_type": "image/webp", "data": PIXELS,
    })]
    p, cap, wires, events = fixture(req, streaming=streaming, http_mode=http_mode)
    before = req.model_dump()
    try:
        assert facts(p, req, model=model)["positions"] == [
            {"message_index": 0, "role": "user"}, {"message_index": 2, "role": "tool"},
        ]
        decision = await p.request_budget(req, context_estimate=4)
        assert decision["measurement"]["kind"] == "provider_count"
        result = await p.complete(req)
        assert result.content[0].text == "OK"
        assert [w[0] for w in wires] == [
            "/v1/responses/input_tokens", "/v1/responses/input_tokens", "/v1/responses",
        ]
        assert wires[0][1]["input"] == wires[1][1]["input"] == wires[2][1]["input"]
        assert all(w[1]["model"] == model for w in wires)
        user = wires[-1][1]["input"][0]
        assert user["role"] == "user"
        assert user["content"] == [
            {"type": "input_text", "text": "Inspect"},
            {"type": "input_image", "image_url": "data:image/webp;base64," + PIXELS},
        ]
        call = wires[-1][1]["input"][-2]
        assert call == {
            "type": "function_call", "call_id": "read-1", "name": "read_file", "arguments": "{}",
        }
        output = wires[-1][1]["input"][-1]
        tail = {"type": "input_text", "text": "after"}
        if model in {"gpt-6.2-astra", "gpt-6.2-sol"}:
            tail["prompt_cache_breakpoint"] = {"mode": "explicit"}
        assert output == {
            "type": "function_call_output", "call_id": "read-1", "output": [
                {"type": "input_text", "text": "before"},
                {"type": "input_image", "image_url": "data:image/png;base64," + PIXELS},
                tail,
            ],
        }
        assert all(same for same, _, _ in cap.calls)
        assert {purpose for _, purpose, _ in cap.calls} == {"provider-count", "provider-send"}
        assert req.model_dump() == before and PIXELS not in json.dumps(events) + caplog.text
        assert not p.client.is_closed()
    finally:
        await p.client.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("where", ["count", "send"])
@pytest.mark.parametrize("http_mode", ["legacy", "sdk-injected", "sdk-default"])
async def test_revocation_during_awaited_http_hook_precedes_physical_transport(where, http_mode):
    req = request()

    async def hook(wire):
        if wire.url.path.endswith("input_tokens") == (where == "count"):
            await asyncio.sleep(0)
            cap.allowed = False

    p, cap, wires, events = fixture(req, hook=hook, http_mode=http_mode)
    try:
        with pytest.raises(InvalidRequestError):
            await p.complete(req)
        assert len(wires) == (0 if where == "count" else 1)
        assert PIXELS not in json.dumps(events)
    finally:
        await p.client.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("mutation", ["capability", "enabled", "coordinator", "key", "project", "endpoint", "client", "model", "options", "wire"])
@pytest.mark.parametrize("http_mode", ["legacy", "sdk-injected", "sdk-default"])
async def test_changes_after_count_before_send_refuse(mutation, http_mode):
    req = request()
    options = {"reasoning": {"effort": "low"}}
    p, cap, wires, _ = fixture(req, http_mode=http_mode)
    original_emit = p.coordinator.hooks.emit

    async def emit(name, data):
        await original_emit(name, data)
        if name != "llm:request":
            return
        if mutation == "capability":
            p.coordinator.cap = Capability(req)
        elif mutation == "enabled":
            cap.enabled = False
        elif mutation == "coordinator":
            p.coordinator = SimpleNamespace(get_capability=lambda _: cap)
        elif mutation == "key":
            p.client.api_key = "changed"
        elif mutation == "project":
            p.client.project = "changed"
        elif mutation == "endpoint":
            p.client.base_url = "https://elsewhere.invalid/v1"
        elif mutation == "client":
            p._client = p.client.with_options(max_retries=0)
        elif mutation == "model":
            p.default_model = "unknown"
        elif mutation == "options":
            options["reasoning"]["effort"] = "high"
        else:
            req.messages[0].content = "changed"

    p.coordinator.hooks.emit = emit
    try:
        with pytest.raises(InvalidRequestError):
            await p.complete(req, request_options=options)
        assert len(wires) == 1
    finally:
        await p.client.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("result", [True, {"valid": 1}, {"valid": False}, None])
async def test_invalid_capability_success_is_never_truthy_admission(result):
    req = request()
    p, cap, wires, _ = fixture(req)
    cap.result = result
    try:
        with pytest.raises(InvalidRequestError):
            await p.complete(req)
        assert not wires
    finally:
        await p.client.close()


@pytest.mark.asyncio
async def test_copied_marker_missing_capability_and_unmarked_traffic():
    req = request()
    p, _, wires, _ = fixture(req)
    try:
        with pytest.raises(InvalidRequestError):
            await p.complete(req.model_copy(deep=True))
        p.coordinator.cap = None
        with pytest.raises(InvalidRequestError):
            await p.complete(req)
        assert not wires
        await p.complete(request(marked=False))
        assert len(wires) == 2
    finally:
        await p.client.close()


@pytest.mark.asyncio
async def test_count_retry_backoff_revocation_is_not_count_failure_or_retry(monkeypatch):
    req = request()
    replies = [httpx.Response(503, json={"error": {"message": "temporary"}})]
    p, cap, wires, _ = fixture(req, replies=replies)

    async def sleep(_):
        cap.allowed = False

    monkeypatch.setattr(_token_count.asyncio, "sleep", sleep)
    try:
        with pytest.raises(InvalidRequestError) as caught:
            await p.request_budget(req, context_estimate=1)
        assert caught.value.retryable is False and len(wires) == 1
    finally:
        await p.client.close()


@pytest.mark.asyncio
async def test_generation_retry_observer_revokes_before_next_count():
    req = request()
    p, cap, wires, _ = fixture(req, replies=[
        httpx.Response(200, json={"input_tokens": 12}),
        httpx.Response(429, json={"error": {"message": "limited"}}),
    ])
    p._retry_config = RetryConfig(max_retries=1, initial_delay=0, max_delay=0)
    original = p.coordinator.hooks.emit

    async def emit(name, data):
        await original(name, data)
        if name == "provider:retry":
            cap.allowed = False

    p.coordinator.hooks.emit = emit
    try:
        with pytest.raises(InvalidRequestError):
            await p.complete(req)
        assert len(wires) == 2
    finally:
        await p.client.close()


@pytest.mark.asyncio
async def test_guarded_binding_does_not_retain_private_pixels_after_collection():
    req = request()
    p, _cap, _, _ = fixture(req)
    try:
        await p.request_budget(req, context_estimate=1)
        ref = weakref.ref(req)
        del req
        gc.collect()
        assert ref() is None and p._media_request_bindings == {}
    finally:
        await p.client.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("http_mode", ["legacy", "sdk-injected", "sdk-default"])
async def test_cold_count_and_generation_bind_one_legitimate_client(monkeypatch, http_mode):
    req = request()
    p, cap, wires, _ = fixture(req, http_mode=http_mode)
    sdk = p._client
    p._client = None
    p._api_key = "offline-fixture"
    made = []

    def construct(**kwargs):
        made.append(kwargs["api_key"])
        return sdk

    monkeypatch.setattr("amplifier_module_provider_openai.AsyncOpenAI", construct)
    try:
        await p.request_budget(req, context_estimate=1)
        await p.complete(req)
        assert p._client is sdk and made == ["offline-fixture"]
        assert len(wires) == 3 and all(same for same, _, _ in cap.calls)
    finally:
        await sdk.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("http_mode", ["sdk-injected", "sdk-default"])
@pytest.mark.parametrize("proxy", [False, True])
async def test_default_sdk_family_transport_identity_change_refuses(monkeypatch, http_mode, proxy):
    import httpx2

    for name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY",
                 "http_proxy", "https_proxy", "all_proxy", "no_proxy"):
        monkeypatch.delenv(name, raising=False)
    if proxy:
        monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:9")
    req = request()
    p, _, wires, _ = fixture(req, http_mode=http_mode)
    original_emit = p.coordinator.hooks.emit
    http = p.client._client
    url = type(http.base_url)("https://api.openai.com/v1/responses")
    original_transport = http._transport_for_url(url)
    original_default = http._transport
    original_mounts = dict(http._mounts)
    assert (original_transport is not original_default) == (proxy and http_mode == "sdk-default")

    async def emit(name, data):
        await original_emit(name, data)
        if name == "llm:request":
            changed = httpx2.MockTransport(lambda _: pytest.fail("changed transport reached"))
            # Change the selected route, not an unused default behind a proxy.
            if original_transport is http._transport:
                http._transport = changed
            for pattern, transport in http._mounts.items():
                if transport is original_transport:
                    http._mounts[pattern] = changed
            assert http._transport_for_url(url) is changed

    p.coordinator.hooks.emit = emit
    try:
        with pytest.raises(InvalidRequestError):
            await p.complete(req)
        assert len(wires) == 1 and wires[0][0].endswith("input_tokens")
    finally:
        http._transport = original_default
        http._mounts = original_mounts
        await p.client.close()


@pytest.mark.asyncio
async def test_count_unavailable_failure_and_async_capability_are_distinct(monkeypatch):
    req = request()
    p, cap, wires, _ = fixture(req)
    try:
        monkeypatch.setattr(p, "_provider_count_available", lambda: False)
        with pytest.raises(InvalidRequestError):
            p.request_budget(req, context_estimate=1)
        assert not wires
    finally:
        await p.client.close()
    p, cap, wires, _ = fixture(req, replies=[
        httpx.Response(400, json={"error": {"message": "image count unavailable"}}),
    ])
    try:
        with pytest.raises(_token_count.TokenCountError):
            await p.request_budget(req, context_estimate=1)
        assert len(wires) == 1
    finally:
        await p.client.close()
    p, cap, wires, _ = fixture(req)

    async def validate(*args, **kwargs):
        return {"valid": True}

    cap.validate = validate
    try:
        with pytest.raises(InvalidRequestError):
            await p.complete(req)
        assert not wires
    finally:
        await p.client.close()


@pytest.mark.asyncio
async def test_wire_stream_changed_by_awaited_hook_is_checked_not_cached_body():
    req = request()

    async def hook(wire):
        await asyncio.sleep(0)
        wire.stream = httpx.ByteStream(b'{"model":"other"}')

    p, _, wires, _ = fixture(req, hook=hook)
    try:
        with pytest.raises(InvalidRequestError):
            await p.complete(req)
        assert not wires
    finally:
        await p.client.close()


@pytest.mark.asyncio
async def test_marked_continuation_requires_new_projection_without_second_send():
    req = request()
    incomplete = {**completed(), "status": "incomplete", "output": [],
                  "incomplete_details": {"reason": "max_output_tokens"}}
    p, _, wires, _ = fixture(req, replies=[
        httpx.Response(200, json={"input_tokens": 12}), httpx.Response(200, json=incomplete),
    ])
    try:
        with pytest.raises(InvalidRequestError):
            await p.complete(req)
        assert len(wires) == 2
    finally:
        await p.client.close()


@pytest.mark.asyncio
async def test_concurrent_private_requests_keep_their_own_capability_identity():
    one, two = request(), request()
    p, cap, wires, _ = fixture(one)
    second_digest = "c2Vjb25k"
    two.messages[2].content[1].source["data"] = second_digest
    original_validate = cap.validate

    def validate(value, *, purpose, request_options=None):
        if value is two:
            return {"valid": True}
        return original_validate(value, purpose=purpose, request_options=request_options)

    cap.validate = validate
    try:
        await asyncio.gather(p.complete(one), p.complete(two))
        sends = [body for path, body, _ in wires if path.endswith("/responses")]
        assert len(sends) == 2
        assert {body["input"][-1]["output"][1]["image_url"] for body in sends} == {
            "data:image/png;base64," + PIXELS, "data:image/png;base64," + second_digest,
        }
    finally:
        await p.client.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("source", ["url", "base64"])
@pytest.mark.parametrize("names", [["computer", "inspect"], ["inspect", "computer"]])
async def test_existing_model_generator_component_keeps_later_ordinary_image_history(source, names):
    from amplifier_core.message_models import ToolResultBlock

    from tests.test_chat_image_loss import DATA, URL, image, provider

    p, wires, events = provider()
    req = ChatRequest(model=MODEL, tools=[
        ToolSpec(name=name, parameters={"type": "object", "properties": {}}) for name in names
    ], messages=[
        Message(role="assistant", content=[ToolCallBlock(id="prior", name="inspect", input={})]),
        Message(role="tool", tool_call_id="prior", content="plain"),
        Message(role="assistant", content=[ToolCallBlock(id="target", name="computer", input={"actions": []})]),
        Message(role="tool", tool_call_id="target", content=[ToolResultBlock(
            tool_call_id="target", output=[
                TextBlock(text="before").model_dump(), image(source).model_dump(), TextBlock(text="after").model_dump(),
            ],
        )]),
    ])
    before = req.model_dump()
    try:
        await p.complete(req)
        items = wires[-1][1]["input"]
        assert [item["type"] for item in items] == ["function_call", "function_call_output"] * 2
        assert items[-1]["call_id"] == "target"
        assert items[-1]["output"][1]["image_url"] == (
            URL if source == "url" else f"data:image/png;base64,{DATA}"
        )
        assert wires[0][1]["input"] == wires[1][1]["input"]
        assert req.model_dump() == before and DATA not in json.dumps(events)
    finally:
        await p.client.close()


def test_generator_component_escaped_names_are_not_hashed(monkeypatch):
    p = OpenAIProvider(api_key=None)
    p.extra_request_params = {"extra_body": {"tools": [
        {"type": "function", "name": ["escaped"]}, {"type": "function", "name": "computer"},
    ]}}

    class Reached(Exception):
        pass

    def capture(messages, **kwargs):
        assert kwargs["ordinary_names"] == (["escaped"], "computer")
        raise Reached()

    monkeypatch.setattr("amplifier_module_provider_openai.project_chat_images", capture)
    with pytest.raises(Reached):
        p._budget_params(ChatRequest(messages=[Message(role="user", content="plain")]))


@pytest.mark.asyncio
async def test_removing_marker_cannot_downgrade_already_bound_private_object():
    req = request()
    p, _, wires, _ = fixture(req)
    try:
        await p.request_budget(req, context_estimate=1)
        req.messages[2].metadata = None
        p.coordinator.cap = None
        with pytest.raises(InvalidRequestError):
            await p.complete(req)
        assert len(wires) == 1
    finally:
        await p.client.close()


@pytest.mark.parametrize("name,args", [
    ("apply_patch", {"type": "create_file", "path": "x", "diff": "+x"}),
    ("computer", {"actions": []}),
])
def test_indexed_support_never_qualifies_inferred_native_image_results(name, args):
    req, p = request(), OpenAIProvider(api_key=None, config={"default_model": MODEL})
    req.messages[1].content[0].name = name
    req.messages[1].content[0].input = args
    req.messages[2].name = name
    assert facts(p, req)["positions"] == []
    req.tools = [ToolSpec(name=name, parameters={"type": "object", "properties": {}})]
    if name == "apply_patch":
        # The existing patch converter still infers native shape despite an
        # ordinary roster; the new support API must not advertise pixels there.
        assert facts(p, req)["positions"] == []


@pytest.mark.asyncio
async def test_typed_tool_options_are_bound_consistently_with_indexed_facts():
    req = request()
    p, _, wires, _ = fixture(req)
    options = {"tools": [ToolSpec(name="read_file", parameters={"type": "object", "properties": {}})]}
    try:
        assert facts(p, req, request_options=options)["positions"]
        await p.request_budget(req, context_estimate=1, request_options=options)
        await p.complete(req, request_options=options)
        assert len(wires) == 3
    finally:
        await p.client.close()


@pytest.mark.asyncio
async def test_sdk_after_auth_preparation_await_revocation_precedes_http(monkeypatch):
    req = request()
    p, cap, wires, _ = fixture(req)
    original = openai.AsyncOpenAI._prepare_request

    async def prepare(client, wire):
        await original(client, wire)
        await asyncio.sleep(0)
        cap.allowed = False

    monkeypatch.setattr(openai.AsyncOpenAI, "_prepare_request", prepare)
    try:
        with pytest.raises(InvalidRequestError):
            await p.complete(req)
        assert not wires
    finally:
        await p.client.close()


@pytest.mark.asyncio
async def test_count_retry_and_generation_retry_each_keep_private_wire(monkeypatch):
    req = request()
    p, cap, wires, _ = fixture(req, replies=[
        httpx.Response(503, json={"error": {"message": "temporary count"}}),
        httpx.Response(200, json={"input_tokens": 12}),
        httpx.Response(429, json={"error": {"message": "temporary generation"}}),
        httpx.Response(200, json={"input_tokens": 12}),
        httpx.Response(200, json=completed()),
    ])
    p._retry_config = RetryConfig(max_retries=1, initial_delay=0, max_delay=0)

    async def sleep(_):
        return None

    monkeypatch.setattr(_token_count.asyncio, "sleep", sleep)
    try:
        await p.complete(req)
        assert len(wires) == 5
        assert all(body["input"] == wires[0][1]["input"] for _, body, _ in wires)
        assert all(same for same, _, _ in cap.calls)
    finally:
        await p.client.close()


@pytest.mark.asyncio
async def test_guarded_redirect_never_follows_or_replays():
    req = request()
    p, _, wires, _ = fixture(req, replies=[
        httpx.Response(307, headers={"location": "https://elsewhere.invalid/steal"}),
    ])
    try:
        with pytest.raises(_token_count.TokenCountError):
            await p.request_budget(req, context_estimate=1)
        assert len(wires) == 1
    finally:
        await p.client.close()


@pytest.mark.asyncio
async def test_marked_native_compaction_refuses_before_any_client_dispatch():
    req = request()
    p, _, wires, _ = fixture(req)
    try:
        with pytest.raises(InvalidRequestError):
            await p.compact_context(req)
        assert not wires
    finally:
        await p.client.close()


@pytest.mark.asyncio
async def test_existing_injected_account_cannot_change_in_first_issuer_validation():
    req = request()
    p, cap, wires, _ = fixture(req)
    original = cap.validate

    def validate(*args, **kwargs):
        p.client.api_key = "changed-in-first-validator"
        p.client.project = "changed-project"
        return original(*args, **kwargs)

    cap.validate = validate
    try:
        with pytest.raises(InvalidRequestError):
            await p.complete(req)
        assert not wires
    finally:
        await p.client.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("header", ["OpenAI-Organization", "OpenAI-Project", "Authorization"])
async def test_http_default_account_override_is_refused_not_silently_dropped(header):
    req = request()
    p, _, wires, _ = fixture(req)
    p.client._client.headers[header] = "another-account"
    try:
        with pytest.raises(InvalidRequestError):
            await p.complete(req)
        assert not wires
    finally:
        await p.client.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("family", ["legacy", "sdk-injected", "sdk-default"])
async def test_arbitrary_http_subclasses_are_not_advertised_or_bound(family):
    from amplifier_module_provider_openai._media_request import Binding

    req = request()
    p, _, wires, _ = fixture(req, http_mode=family)
    original_sdk = p.client
    original_http = original_sdk._client

    async def bypass(self, request):
        pytest.fail("custom HTTP send override reached")

    subclass = type("CustomHTTP", (type(original_http),), {"_send_single_request": bypass})
    custom = subclass(trust_env=False)
    p._client = original_sdk.with_options(http_client=custom)
    try:
        assert facts(p, req)["positions"] == []
        with pytest.raises(InvalidRequestError):
            Binding(p, req, {})
        with pytest.raises(InvalidRequestError):
            await p.complete(req)
        assert not wires
    finally:
        await p.client.close()
        await original_sdk.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True])
async def test_actual_sdk_default_error_diagnostics_do_not_expose_pixels(streaming, caplog):
    req = request()
    req.model = "gpt-5"
    p, _, wires, events = fixture(req, http_mode="sdk-default", streaming=streaming, replies=[
        httpx.Response(200, json={"input_tokens": 12}),
        httpx.Response(400, json={"error": {
            "type": "invalid_request_error", "message": f"bad image {PIXELS}",
        }}),
    ])
    try:
        with pytest.raises(InvalidRequestError) as caught:
            await p.complete(req)
        assert len(wires) == 2
        diagnostic = "".join(traceback.format_exception(caught.value)) + json.dumps(events) + caplog.text
        assert PIXELS not in diagnostic
        assert caught.value.retryable is False and caught.value.status_code == 400
    finally:
        await p.client.close()


def _apply_patch_and_read_file_request(
    *,
    op_type="update_file",
    canonical=False,
    hydrated=False,
    model=MODEL,
    include_tools=True,
):
    operation = {"type": op_type, "path": "app.py"}
    if op_type in ("create_file", "update_file"):
        operation["diff"] = "+line\n"
    patch_output = {"create_file": "A app.py", "update_file": "M app.py",
                    "delete_file": "D app.py", "rename_file": "R app.py -> new.py"}[op_type]
    patch_meta = {
        "openai:output_items": [
            {
                "type": "reasoning", "id": "rs_patch_1",
                "encrypted_content": "cipher-1", "summary": [],
            },
            {
                "type": "apply_patch_call", "id": "ap_1", "call_id": "patch-1",
                "status": "completed", "operation": copy.deepcopy(operation),
            },
        ],
    } if canonical else None
    read_meta = {
        "openai:output_items": [
            {
                "type": "function_call", "id": "fc_read_1", "call_id": "read-1",
                "name": "read_file", "arguments": "{\"file_path\":\"shot.png\"}",
                "status": "completed",
            },
        ],
    } if canonical else None
    read_content = [
        TextBlock(text="before"),
        ImageBlock(source={"type": "base64", "media_type": "image/png", "data": PIXELS}),
        TextBlock(text="after"),
    ] if hydrated else [
        TextBlock(text="before"),
        TextBlock(text="[Session image digest]"),
        TextBlock(text="after"),
    ]
    tools = [
        ToolSpec(name="apply_patch", parameters={"type": "object", "properties": {}}),
        ToolSpec(name="read_file", parameters={"type": "object", "properties": {}}),
    ] if include_tools else None
    return ChatRequest(model=model, tools=tools, messages=[
        Message(role="user", content="Edit app.py and inspect shot.png"),
        Message(
            role="assistant",
            content=[ToolCallBlock(id="patch-1", name="apply_patch", input=operation)],
            metadata=patch_meta,
        ),
        Message(role="tool", tool_call_id="patch-1", name="apply_patch", content=patch_output),
        Message(
            role="assistant",
            content=[ToolCallBlock(id="read-1", name="read_file", input={"file_path": "shot.png"})],
            metadata=read_meta,
        ),
        Message(
            role="tool",
            tool_call_id="read-1",
            name="read_file",
            content=read_content,
            metadata={KEY: {"refs": [{"mime": "image/png"}]}},
        ),
    ])


@pytest.mark.parametrize("op_type", ["create_file", "update_file", "delete_file", "rename_file"])
@pytest.mark.parametrize("canonical", [False, True])
@pytest.mark.parametrize("tracked", [False, True])
def test_indexed_support_allows_apply_patch_history_and_excludes_patch_result(
    op_type, canonical, tracked,
):
    p = OpenAIProvider(api_key=None, config={"default_model": MODEL})
    if tracked:
        p._native_call_ids.add("patch-1")
    req = _apply_patch_and_read_file_request(op_type=op_type, canonical=canonical, hydrated=False)
    before = req.model_dump()
    before_ids = set(p._native_call_ids)
    assert facts(p, req) == {
        "v": 2,
        "positions": [
            {"message_index": 0, "role": "user"},
            {"message_index": 4, "role": "tool"},
        ],
        "mime_types": ["image/png", "image/jpeg", "image/webp"],
    }
    assert req.model_dump() == before
    assert p._client is None
    assert p._native_call_ids == before_ids


@pytest.mark.parametrize("canonical", [False, True])
def test_indexed_support_interleaved_and_parallel_apply_patch_and_read_file(canonical):
    p = OpenAIProvider(api_key=None, config={"default_model": MODEL})
    # Interleaved: user -> patch-1 -> read-1 -> patch-2 -> read-2 -> user
    interleaved = ChatRequest(model=MODEL, messages=[
        Message(role="user", content="Start"),
        Message(
            role="assistant",
            content=[ToolCallBlock(
                id="patch-1", name="apply_patch",
                input={"type": "create_file", "path": "a.py", "diff": "+a\n"},
            )],
            metadata={"openai:output_items": [{
                "type": "apply_patch_call", "call_id": "patch-1", "status": "completed",
                "operation": {"type": "create_file", "path": "a.py", "diff": "+a\n"},
            }]} if canonical else None,
        ),
        Message(role="tool", tool_call_id="patch-1", name="apply_patch", content="A a.py"),
        Message(
            role="assistant",
            content=[ToolCallBlock(id="read-1", name="read_file", input={"file_path": "1.png"})],
            metadata={"openai:output_items": [{
                "type": "function_call", "call_id": "read-1",
                "name": "read_file", "arguments": "{\"file_path\":\"1.png\"}",
            }]} if canonical else None,
        ),
        Message(role="tool", tool_call_id="read-1", name="read_file", content="[Session image 1]"),
        Message(
            role="assistant",
            content=[ToolCallBlock(
                id="patch-2", name="apply_patch",
                input={"type": "update_file", "path": "a.py", "diff": "+b\n"},
            )],
            metadata={"openai:output_items": [{
                "type": "apply_patch_call", "call_id": "patch-2", "status": "completed",
                "operation": {"type": "update_file", "path": "a.py", "diff": "+b\n"},
            }]} if canonical else None,
        ),
        Message(role="tool", tool_call_id="patch-2", name="apply_patch", content="M a.py"),
        Message(
            role="assistant",
            content=[ToolCallBlock(id="read-2", name="read_file", input={"file_path": "2.png"})],
            metadata={"openai:output_items": [{
                "type": "function_call", "call_id": "read-2",
                "name": "read_file", "arguments": "{\"file_path\":\"2.png\"}",
            }]} if canonical else None,
        ),
        Message(role="tool", tool_call_id="read-2", name="read_file", content="[Session image 2]"),
        Message(role="user", content="Compare"),
    ])
    assert facts(p, interleaved)["positions"] == [
        {"message_index": 0, "role": "user"},
        {"message_index": 4, "role": "tool"},
        {"message_index": 8, "role": "tool"},
        {"message_index": 9, "role": "user"},
    ]

    # Parallel calls in one assistant turn: apply_patch + read_file together
    parallel = ChatRequest(model=MODEL, messages=[
        Message(role="user", content="Fix and inspect"),
        Message(
            role="assistant",
            content=[
                ToolCallBlock(
                    id="patch-1", name="apply_patch",
                    input={"type": "update_file", "path": "a.py", "diff": "+b\n"},
                ),
                ToolCallBlock(id="read-1", name="read_file", input={"file_path": "1.png"}),
            ],
            metadata={"openai:output_items": [
                {
                    "type": "apply_patch_call", "call_id": "patch-1", "status": "completed",
                    "operation": {"type": "update_file", "path": "a.py", "diff": "+b\n"},
                },
                {
                    "type": "function_call", "call_id": "read-1",
                    "name": "read_file", "arguments": "{\"file_path\":\"1.png\"}",
                },
            ]} if canonical else None,
        ),
        Message(role="tool", tool_call_id="patch-1", name="apply_patch", content="M a.py"),
        Message(role="tool", tool_call_id="read-1", name="read_file", content="[Session image 1]"),
    ])
    assert facts(p, parallel)["positions"] == [
        {"message_index": 0, "role": "user"},
        {"message_index": 3, "role": "tool"},
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("canonical", [False, True])
@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("model", ["gpt-6.1-sol", "gpt-6.2-astra", "gpt-5"])
async def test_apply_patch_history_with_read_file_image_count_and_send_exact_wire(
    canonical, streaming, model, caplog,
):
    prehydration = _apply_patch_and_read_file_request(
        op_type="update_file", canonical=canonical, hydrated=False, model=model,
    )
    req = _apply_patch_and_read_file_request(
        op_type="update_file", canonical=canonical, hydrated=True, model=model,
    )
    req.messages[0].content = [
        TextBlock(text="Edit app.py and inspect shot.png"),
        ImageBlock(source={"type": "base64", "media_type": "image/webp", "data": PIXELS}),
    ]
    p, cap, wires, events = fixture(req, streaming=streaming, http_mode="sdk-default")
    p._apply_patch_native = True
    before = req.model_dump()
    expected_support = facts(p, prehydration, model=model)
    assert expected_support["positions"] == [
        {"message_index": 0, "role": "user"},
        {"message_index": 4, "role": "tool"},
    ]
    # Mirror HostMediaProjection.validate_binding(): support() must stay identical
    # across count and send even after _commit_initial_assembly_state populates
    # provider._native_call_ids on a resumed session.
    original_validate = cap.validate

    def validate(value, *, purpose, request_options=None):
        assert facts(p, prehydration, model=model) == expected_support
        return original_validate(value, purpose=purpose, request_options=request_options)

    cap.validate = validate
    try:
        decision = await p.request_budget(req, context_estimate=4)
        assert decision["measurement"]["kind"] == "provider_count"
        result = await p.complete(req)
        assert result.content[0].text == "OK"
        assert "patch-1" in p._native_call_ids
        assert [w[0] for w in wires] == [
            "/v1/responses/input_tokens", "/v1/responses/input_tokens", "/v1/responses",
        ]
        assert wires[0][1]["input"] == wires[1][1]["input"] == wires[2][1]["input"]
        items = wires[-1][1]["input"]
        assert items[0] == {
            "role": "user",
            "content": [
                {"type": "input_text", "text": "Edit app.py and inspect shot.png"},
                {"type": "input_image", "image_url": "data:image/webp;base64," + PIXELS},
            ],
        }
        offset = 1
        if canonical:
            assert items[offset]["type"] == "reasoning" and items[offset]["id"] == "rs_patch_1"
            offset += 1
        assert items[offset]["type"] == "apply_patch_call" and items[offset]["call_id"] == "patch-1"
        assert items[offset]["operation"] == {"type": "update_file", "path": "app.py", "diff": "+line\n"}
        assert items[offset + 1] == {
            "type": "apply_patch_call_output",
            "call_id": "patch-1",
            "output": "M app.py",
            "status": "completed",
        }
        assert items[offset + 2]["type"] == "function_call" and items[offset + 2]["call_id"] == "read-1"
        assert items[offset + 2]["name"] == "read_file"
        tail = {"type": "input_text", "text": "after"}
        if model in {"gpt-6.1-sol", "gpt-6.2-astra"}:
            tail["prompt_cache_breakpoint"] = {"mode": "explicit"}
        assert items[offset + 3] == {
            "type": "function_call_output",
            "call_id": "read-1",
            "output": [
                {"type": "input_text", "text": "before"},
                {"type": "input_image", "image_url": "data:image/png;base64," + PIXELS},
                tail,
            ],
        }
        assert all(same for same, _, _ in cap.calls)
        assert {purpose for _, purpose, _ in cap.calls} == {"provider-count", "provider-send"}
        assert req.model_dump() == before
        assert PIXELS not in json.dumps(events) + caplog.text
    finally:
        await p.client.close()


@pytest.mark.asyncio
async def test_apply_patch_tool_result_is_never_hydrated_and_rejects_images_or_conflicts():
    p = OpenAIProvider(api_key=None, config={"default_model": MODEL})

    # 1. Prehydration marker on an apply_patch tool result: index 2 is NOT advertised.
    staged_on_patch = ChatRequest(model=MODEL, messages=[
        Message(role="user", content="Inspect"),
        Message(role="assistant", content=[
            ToolCallBlock(
                id="patch-1", name="apply_patch",
                input={"type": "create_file", "path": "x", "diff": "+x"},
            ),
        ]),
        Message(
            role="tool", tool_call_id="patch-1", name="apply_patch",
            content=[TextBlock(text="[Session image digest]")],
            metadata={KEY: {"refs": [{"mime": "image/png"}]}},
        ),
    ])
    assert facts(p, staged_on_patch)["positions"] == [{"message_index": 0, "role": "user"}]

    # 2. Image block inside an apply_patch tool result (canonical or tracked) refuses completely.
    for canonical in (False, True):
        bad_patch = _apply_patch_and_read_file_request(canonical=canonical, hydrated=False)
        bad_patch.messages[2].content = [
            TextBlock(text="M app.py"),
            ImageBlock(source={"type": "base64", "media_type": "image/png", "data": PIXELS}),
        ]
        bad_patch.messages[2].metadata = {KEY: {"refs": [{"mime": "image/png"}]}}
        assert facts(p, bad_patch)["positions"] == []
        p_live, _, wires, _ = fixture(bad_patch)
        try:
            with pytest.raises(InvalidRequestError):
                await p_live.complete(bad_patch)
            assert not wires
        finally:
            await p_live.client.close()

    # 3. Missing/empty call_id on canonical apply_patch_call fails closed.
    missing_id = _apply_patch_and_read_file_request(canonical=True, hydrated=False)
    missing_id.messages[1].metadata["openai:output_items"][1]["call_id"] = ""
    assert facts(p, missing_id)["positions"] == []

    # 4. apply_patch_call in non-assistant openai:output_items fails closed.
    wrong_role = request()
    wrong_role.messages[0].metadata = {
        "openai:output_items": [{"type": "apply_patch_call", "call_id": "p1"}],
    }
    assert facts(p, wrong_role)["positions"] == []

    # 5. Reused call_id between read_file and apply_patch_call fails closed.
    reused = ChatRequest(model=MODEL, messages=[
        Message(role="user", content="Inspect"),
        Message(
            role="assistant",
            content=[ToolCallBlock(id="dup-1", name="read_file", input={})],
            metadata={"openai:output_items": [
                {"type": "function_call", "call_id": "dup-1", "name": "read_file", "arguments": "{}"},
            ]},
        ),
        Message(role="tool", tool_call_id="dup-1", name="read_file", content="[Session image]"),
        Message(
            role="assistant",
            content=[ToolCallBlock(
                id="dup-1", name="apply_patch",
                input={"type": "create_file", "path": "x", "diff": "+x"},
            )],
            metadata={"openai:output_items": [{
                "type": "apply_patch_call", "call_id": "dup-1", "status": "completed",
                "operation": {"type": "create_file", "path": "x", "diff": "+x"},
            }]},
        ),
    ])
    assert facts(p, reused)["positions"] == []

    # 6. Unhashable non-string `type` inside apply_patch input never raises TypeError.
    unhashable = ChatRequest(model=MODEL, messages=[
        Message(role="user", content="Inspect"),
        Message(role="assistant", content=[
            ToolCallBlock(id="ap-weird", name="apply_patch", input={"type": {"nested": "dict"}}),
        ]),
        Message(role="tool", tool_call_id="ap-weird", name="apply_patch", content="ok"),
    ])
    assert facts(p, unhashable)["positions"] == [
        {"message_index": 0, "role": "user"},
        {"message_index": 2, "role": "tool"},
    ]

    # 7. Native computer history (tracked or legacy) remains fail-closed even alongside read_file.
    p_comp = OpenAIProvider(api_key=None, config={"default_model": MODEL})
    p_comp._native_call_ids.add("comp-1")
    p_comp._native_call_types["comp-1"] = "computer"
    with_comp = ChatRequest(model=MODEL, messages=[
        Message(role="user", content="Inspect"),
        Message(role="assistant", content=[ToolCallBlock(id="comp-1", name="computer", input={"actions": []})]),
        Message(role="tool", tool_call_id="comp-1", name="computer", content="ok"),
        Message(role="assistant", content=[ToolCallBlock(id="read-1", name="read_file", input={})]),
        Message(role="tool", tool_call_id="read-1", name="read_file", content="[Session image]"),
    ])
    assert facts(p_comp, with_comp)["positions"] == []
    assert facts(p, with_comp)["positions"] == []


@pytest.mark.parametrize("case", [
    "same_msg_func_then_patch",
    "same_msg_patch_then_func",
    "same_msg_dup_patch",
    "cross_msg_dup_patch",
    "cross_msg_func_then_patch",
    "cross_msg_patch_then_func",
    "cross_msg_legacy_func_then_patch",
    "cross_msg_patch_then_legacy_func",
    "malformed_patch_id_only",
])
def test_apply_patch_call_id_collisions_duplicates_and_missing_call_id_fail_closed(case):
    p = OpenAIProvider(api_key=None, config={"default_model": MODEL})
    op = {"type": "create_file", "path": "x.py", "diff": "+x\n"}
    func_item = {"type": "function_call", "call_id": "X", "name": "read_file", "arguments": "{}"}
    patch_item = {
        "type": "apply_patch_call", "id": "ap_1", "call_id": "X",
        "status": "completed", "operation": op,
    }
    tools = [
        ToolSpec(name="apply_patch", parameters={"type": "object", "properties": {}}),
        ToolSpec(name="read_file", parameters={"type": "object", "properties": {}}),
    ]

    if case == "same_msg_func_then_patch":
        msgs = [
            Message(role="user", content="Inspect"),
            Message(
                role="assistant",
                content=[
                    ToolCallBlock(id="X", name="read_file", input={}),
                    ToolCallBlock(id="X", name="apply_patch", input=op),
                ],
                metadata={"openai:output_items": [func_item, patch_item]},
            ),
            Message(role="tool", tool_call_id="X", name="apply_patch", content="A x.py"),
        ]
    elif case == "same_msg_patch_then_func":
        msgs = [
            Message(role="user", content="Inspect"),
            Message(
                role="assistant",
                content=[
                    ToolCallBlock(id="X", name="apply_patch", input=op),
                    ToolCallBlock(id="X", name="read_file", input={}),
                ],
                metadata={"openai:output_items": [patch_item, func_item]},
            ),
            Message(role="tool", tool_call_id="X", name="apply_patch", content="A x.py"),
        ]
    elif case == "same_msg_dup_patch":
        msgs = [
            Message(role="user", content="Inspect"),
            Message(
                role="assistant",
                content=[ToolCallBlock(id="X", name="apply_patch", input=op)],
                metadata={"openai:output_items": [patch_item, dict(patch_item, id="ap_2")]},
            ),
            Message(role="tool", tool_call_id="X", name="apply_patch", content="A x.py"),
        ]
    elif case == "cross_msg_dup_patch":
        msgs = [
            Message(role="user", content="Inspect"),
            Message(
                role="assistant",
                content=[ToolCallBlock(id="X", name="apply_patch", input=op)],
                metadata={"openai:output_items": [patch_item]},
            ),
            Message(role="tool", tool_call_id="X", name="apply_patch", content="A x.py"),
            Message(
                role="assistant",
                content=[ToolCallBlock(id="X", name="apply_patch", input=op)],
                metadata={"openai:output_items": [dict(patch_item, id="ap_2")]},
            ),
            Message(role="tool", tool_call_id="X", name="apply_patch", content="A x.py"),
        ]
    elif case == "cross_msg_func_then_patch":
        msgs = [
            Message(role="user", content="Inspect"),
            Message(
                role="assistant",
                content=[ToolCallBlock(id="X", name="read_file", input={})],
                metadata={"openai:output_items": [func_item]},
            ),
            Message(
                role="assistant",
                content=[ToolCallBlock(id="X", name="apply_patch", input=op)],
                metadata={"openai:output_items": [patch_item]},
            ),
            Message(role="tool", tool_call_id="X", name="apply_patch", content="A x.py"),
        ]
    elif case == "cross_msg_patch_then_func":
        msgs = [
            Message(role="user", content="Inspect"),
            Message(
                role="assistant",
                content=[ToolCallBlock(id="X", name="apply_patch", input=op)],
                metadata={"openai:output_items": [patch_item]},
            ),
            Message(role="tool", tool_call_id="X", name="apply_patch", content="A x.py"),
            Message(
                role="assistant",
                content=[ToolCallBlock(id="X", name="read_file", input={})],
                metadata={"openai:output_items": [func_item]},
            ),
        ]
    elif case == "cross_msg_legacy_func_then_patch":
        msgs = [
            Message(role="user", content="Inspect"),
            Message(role="assistant", content=[ToolCallBlock(id="X", name="read_file", input={})]),
            Message(
                role="assistant",
                content=[ToolCallBlock(id="X", name="apply_patch", input=op)],
                metadata={"openai:output_items": [patch_item]},
            ),
            Message(role="tool", tool_call_id="X", name="apply_patch", content="A x.py"),
        ]
    elif case == "cross_msg_patch_then_legacy_func":
        msgs = [
            Message(role="user", content="Inspect"),
            Message(
                role="assistant",
                content=[ToolCallBlock(id="X", name="apply_patch", input=op)],
                metadata={"openai:output_items": [patch_item]},
            ),
            Message(role="tool", tool_call_id="X", name="apply_patch", content="A x.py"),
            Message(role="assistant", content=[ToolCallBlock(id="X", name="read_file", input={})]),
        ]
    else:
        assert case == "malformed_patch_id_only"
        msgs = [
            Message(role="user", content="Inspect"),
            Message(
                role="assistant",
                content=[ToolCallBlock(id="ap_1", name="apply_patch", input=op)],
                metadata={"openai:output_items": [{
                    "type": "apply_patch_call", "id": "ap_1",
                    "status": "completed", "operation": op,
                }]},
            ),
            Message(role="tool", tool_call_id="ap_1", name="apply_patch", content="A x.py"),
        ]

    req = ChatRequest(model=MODEL, tools=tools, messages=msgs)
    assert facts(p, req) == {
        "v": 2,
        "positions": [],
        "mime_types": ["image/png", "image/jpeg", "image/webp"],
    }


def test_canonical_function_call_id_only_does_not_override_native_id_and_dual_legacy_patch_stays_valid():
    # Canonical function_call without call_id (only `id`) must not clear inherited native IDs.
    p = OpenAIProvider(api_key=None, config={"default_model": MODEL})
    p._native_call_ids.add("comp-1")
    p._native_call_types["comp-1"] = "computer"
    id_only_func = ChatRequest(model=MODEL, messages=[
        Message(role="user", content="Inspect"),
        Message(
            role="assistant",
            content=[ToolCallBlock(id="comp-1", name="read_file", input={})],
            metadata={"openai:output_items": [{
                "type": "function_call", "id": "comp-1", "name": "read_file", "arguments": "{}",
            }]},
        ),
        Message(role="tool", tool_call_id="comp-1", name="read_file", content="ok"),
    ])
    assert facts(p, id_only_func)["positions"] == []

    # Equivalent dual Core representation (tool_calls + content) for a legacy apply_patch call
    # remains valid and excludes only the patch result while keeping ordinary positions.
    p_dual = OpenAIProvider(api_key=None, config={"default_model": MODEL})
    req = _apply_patch_and_read_file_request(canonical=False, hydrated=False)
    req.messages[1].tool_calls = [{
        "id": "patch-1",
        "name": "apply_patch",
        "arguments": {"type": "update_file", "path": "app.py", "diff": "+line\n"},
    }]
    assert facts(p_dual, req)["positions"] == [
        {"message_index": 0, "role": "user"},
        {"message_index": 4, "role": "tool"},
    ]