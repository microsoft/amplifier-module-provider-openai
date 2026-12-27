import copy
import hashlib
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from amplifier_core import ChatRequest, Message, ToolSpec
from amplifier_core.llm_errors import ContextLengthError

from amplifier_module_provider_openai import OpenAIProvider
from amplifier_module_provider_openai.compaction import (
    canonical_usage,
    compacted_message,
)


def test_native_usage_has_disjoint_cache_write_tokens_and_unknown_cost():
    usage = canonical_usage(
        {
            "input_tokens": 1000,
            "output_tokens": 100,
            "total_tokens": 1100,
            "input_tokens_details": {"cached_tokens": 200, "cache_write_tokens": 300},
        }
    )
    assert usage == {
        "input_tokens": 700,
        "output_tokens": 100,
        "total_tokens": 800,
        "cache_read_tokens": 200,
        "cache_write_tokens": 300,
    }
    assert "cost_usd" not in usage


def fixture(**config):
    # A retained call's result may live inside opaque state. The returned
    # canonical window must not acquire a fabricated "missing result" item.
    window = [
        {
            "type": "message",
            "role": "user",
            "content": [{"type": "input_text", "text": "Keep fact ORBIT"}],
        },
        {
            "type": "function_call",
            "id": "fc1",
            "call_id": "c1",
            "name": "read",
            "arguments": "{}",
        },
        {"type": "compaction", "id": "cmp1", "encrypted_content": "opaque-fixture"},
        {
            "type": "message",
            "role": "user",
            "content": [{"type": "input_text", "text": "Latest correction"}],
        },
    ]
    responses = SimpleNamespace(
        input_tokens=SimpleNamespace(
            count=AsyncMock(return_value=SimpleNamespace(input_tokens=100))
        ),
        compact=AsyncMock(
            return_value=SimpleNamespace(
                output=copy.deepcopy(window),
                usage={"input_tokens": 100, "output_tokens": 20},
            )
        ),
        create=AsyncMock(),
    )
    provider = OpenAIProvider(
        api_key="test",
        client=SimpleNamespace(
            base_url="https://api.openai.com/v1/", responses=responses
        ),
        config={"default_model": "gpt-6-astra", "enable_long_context": True, **config},
    )
    return provider, responses, window


@pytest.mark.asyncio
@pytest.mark.parametrize("model", ["gpt-6-astra", "gpt-6.1-sol", "gpt-5.6"])
@pytest.mark.parametrize("output", ["COMPLETED_RESULT", [{"type": "input_text", "text": "COMPLETED_RESULT"}]])
async def test_native_window_results_survive_count_dispatch_and_second_compaction(model, output):
    provider, responses, window = fixture(
        default_model=model, use_streaming=False, max_retries=0,
    )
    window.insert(2, {"type": "function_call_output", "call_id": "c1", "output": output})
    responses.compact.return_value.output = copy.deepcopy(window)

    async def count(**params):
        # Deterministic wire-size oracle, not vendor tokenization.
        payload = {key: value for key, value in params.items() if key != "timeout"}
        return SimpleNamespace(input_tokens=len(json.dumps(payload, sort_keys=True)))

    responses.input_tokens.count.side_effect = count
    responses.create.return_value = SimpleNamespace(
        status="completed", output=[], usage=SimpleNamespace(input_tokens=100),
    )
    first = await provider.compact_context(
        ChatRequest(messages=[Message(role="user", content="Original task")])
    )
    original_carrier = copy.deepcopy(first["message"])
    tools = [ToolSpec(name="read", description="Read evidence", parameters={"type": "object", "properties": {}})]
    request = ChatRequest(
        messages=[
            Message(role="system", content="Accepted instruction: never repeat completed effects."),
            Message(**first["message"]),
            Message(role="assistant", content="", tool_calls=[
                {"id": "new-call", "name": "read", "arguments": {}},
            ]),
            Message(role="tool", tool_call_id="new-call", content="NEW_RESULT"),
            Message(role="user", content="Correction: keep the completed result."),
        ],
        tools=tools,
        max_output_tokens=1000,
    )
    original_request = request.model_dump()
    decision = await provider.request_budget(request, context_estimate=0)
    counted = responses.input_tokens.count.call_args.kwargs
    assert counted["input"][:len(window)] == window
    assert counted["model"] == model
    assert counted["instructions"] == "Accepted instruction: never repeat completed effects."
    fresh_output = next(item for item in counted["input"] if item.get("call_id") == "new-call" and item["type"] == "function_call_output")
    assert fresh_output["output"][-1]["prompt_cache_breakpoint"] == {"mode": "explicit"}
    assert decision["measurement"]["input_tokens"] == len(json.dumps(
        {key: value for key, value in counted.items() if key != "timeout"}, sort_keys=True,
    ))
    await provider.complete(request)
    sent = responses.create.call_args.kwargs
    for key in ("model", "input", "instructions", "tools"):
        assert sent[key] == counted[key]
    assert responses.create.await_count == 1
    assert request.model_dump() == original_request
    assert first["message"] == original_carrier

    # The next native operation receives the first window unchanged, including
    # results before opaque state; new suffix items remain ordinarily serialized.
    second_window = copy.deepcopy(window)
    second_window[3]["id"] = "cmp2"
    second_window.append({"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Second correction"}]})
    responses.compact.return_value.output = copy.deepcopy(second_window)
    second = await provider.compact_context(request)
    assert responses.compact.call_args.kwargs["input"][:len(window)] == window
    second_request = ChatRequest(messages=[
        Message(**second["message"]), Message(role="user", content="Continue twice"),
    ])
    await provider.request_budget(second_request, context_estimate=0)
    second_counted = responses.input_tokens.count.call_args.kwargs
    assert second_counted["input"][:len(second_window)] == second_window
    assert second["message"]["metadata"]["openai:compaction"]["output"] == second_window
    assert responses.compact.await_count == 2
    assert responses.create.await_count == 1
    print(json.dumps({
        "model": model, "output_shape": type(output).__name__,
        "first_window_sha256": hashlib.sha256(json.dumps(window, sort_keys=True).encode()).hexdigest(),
        "second_window_sha256": hashlib.sha256(json.dumps(second_window, sort_keys=True).encode()).hexdigest(),
        "first_count": decision["measurement"]["input_tokens"],
        "compact_calls": responses.compact.await_count,
        "completion_calls": responses.create.await_count,
    }, sort_keys=True))


@pytest.mark.asyncio
async def test_canonical_results_reach_real_sdk_json_and_incomplete_continuation_unchanged():
    import httpx
    from openai import AsyncOpenAI

    _, _, window = fixture()
    window.insert(2, {"type": "function_call_output", "call_id": "c1", "output": "SAME_RESULT"})
    window.append({"type": "function_call_output", "call_id": "retained", "output": [
        {"type": "input_text", "text": "RETAINED_AFTER_OPAQUE"},
    ]})
    captured = []

    async def handler(request):
        body = json.loads(request.content)
        captured.append((request.url.path, body))
        if request.url.path.endswith("/input_tokens"):
            return httpx.Response(200, json={"input_tokens": len(request.content)})
        generation = sum(path.endswith("/responses") for path, _ in captured)
        return httpx.Response(200, json={
            "id": f"resp_{generation}", "object": "response", "created_at": 1,
            "status": "incomplete" if generation == 1 else "completed",
            "incomplete_details": None, "model": "gpt-6.1-sol",
            "output": [], "usage": {"input_tokens": 100, "output_tokens": 1, "total_tokens": 101},
        })

    client = AsyncOpenAI(api_key="offline", base_url="https://api.openai.com/v1",
                         http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
                         max_retries=0)
    provider = OpenAIProvider(api_key="offline", client=client, config={
        "default_model": "gpt-6.1-sol", "use_streaming": False, "max_retries": 0,
    })
    request = ChatRequest(messages=[
        Message(**compacted_message("gpt-6.1-sol", window)),
        Message(role="assistant", content="", tool_calls=[{"id": "new", "name": "read", "arguments": {}}]),
        Message(role="tool", tool_call_id="new", content="SAME_RESULT"),
        Message(role="user", content="Continue"),
    ])
    before = request.model_dump()
    try:
        await provider.complete(request)
    finally:
        await client.close()
    generations = [body for path, body in captured if path.endswith("/responses")]
    assert len(generations) == 2
    counts = [body for path, body in captured if path.endswith("/input_tokens")]
    assert counts
    for body in [*counts, *generations]:
        assert body["input"][:len(window)] == window
        fresh = next(item for item in body["input"] if item.get("call_id") == "new" and item["type"] == "function_call_output")
        assert fresh["output"] == [{"type": "input_text", "text": "SAME_RESULT",
                                   "prompt_cache_breakpoint": {"mode": "explicit"}}]
    assert request.model_dump() == before


@pytest.mark.asyncio
async def test_compact_returns_all_canonical_items_then_passes_them_as_is():
    provider, responses, window = fixture()
    request = ChatRequest(
        messages=[
            Message(role="system", content="Stable instructions"),
            Message(role="user", content="Original task"),
        ],
        max_output_tokens=1500,
    )
    before = request.model_dump()
    result = await provider.compact_context(request)
    params = responses.compact.call_args.kwargs
    assert set(params) == {"model", "input", "instructions", "timeout"}
    assert params["timeout"].read is None
    assert params["instructions"] == "Stable instructions"
    assert request.model_dump() == before
    continuation = ChatRequest(
        messages=[
            Message(**result["message"]),
            Message(role="user", content="Continue"),
        ]
    )
    wire = provider._budget_params(continuation)["input"]
    assert wire[:-1] == window
    assert len(wire) == len(window) + 1
    assert result["usage"] == {"input_tokens": 100, "output_tokens": 20}
    wire[0]["content"][0]["text"] = "caller mutation"
    assert result["message"]["metadata"]["openai:compaction"]["output"] == window
    responses.create.assert_not_called()


@pytest.mark.asyncio
async def test_repeat_compaction_sends_previous_entire_window_and_new_messages():
    provider, responses, window = fixture()
    first = await provider.compact_context(
        ChatRequest(messages=[Message(role="user", content="Original")])
    )
    await provider.compact_context(
        ChatRequest(
            messages=[
                Message(**first["message"]),
                Message(role="user", content="New steering"),
            ]
        )
    )
    assert responses.compact.call_args.kwargs["input"][:-1] == window


@pytest.mark.asyncio
async def test_oversized_native_input_is_rejected_before_compact_dispatch():
    provider, responses, _ = fixture()
    responses.input_tokens.count.return_value = SimpleNamespace(input_tokens=2_000_000)
    with pytest.raises(ContextLengthError):
        await provider.compact_context(
            ChatRequest(messages=[Message(role="user", content="Synthetic")])
        )
    responses.compact.assert_not_awaited()


def test_model_override_applies_to_budget_and_canonical_identity():
    provider, _, window = fixture()
    request = ChatRequest(
        model="gpt-5.6-terra", messages=[Message(role="user", content="Summary")]
    )
    assert provider._budget_params(request)["model"] == "gpt-5.6-terra"
    assert (
        provider._budget_params(request, model="gpt-6-astra")["model"] == "gpt-6-astra"
    )
    wrong = ChatRequest(
        model="gpt-5.6-terra",
        messages=[Message(**compacted_message("gpt-6-astra", window))],
    )
    with pytest.raises(ValueError, match="different model"):
        provider._budget_params(wrong)


def test_proxy_does_not_inherit_native_compaction_claim():
    provider, _, _ = fixture()
    provider._client.base_url = "https://proxy.invalid/v1"
    assert provider.supports_native_compaction() is False


def test_empty_or_noncompacted_output_fails_closed():
    for window in ([], [{"type": "message", "role": "user", "content": []}]):
        with pytest.raises(ValueError):
            compacted_message("gpt-6-astra", window)


def test_native_transport_validation_rejects_missing_payload_without_changing_window():
    provider, _, window = fixture()
    carrier = compacted_message(provider.default_model, window)
    original = copy.deepcopy(carrier)
    assert provider.validate_compacted_context(carrier)
    assert carrier == original
    assert not provider.validate_compacted_context(
        {"role": "user", "content": "Placeholder", "metadata": {}}
    )


def test_validation_uses_explicit_continuation_model_without_changing_provider_default():
    provider, _, window = fixture()
    default = provider.default_model
    selected = "gpt-5.6-terra" if default != "gpt-5.6-terra" else "gpt-6-astra"
    carrier = compacted_message(selected, window)
    assert provider.validate_compacted_context(carrier, model=selected)
    with pytest.raises(ValueError, match="different model"):
        provider.validate_compacted_context(carrier)
    assert provider.default_model == default


@pytest.mark.asyncio
@pytest.mark.parametrize("source,target", [
    ("gpt-6.2-astra", "gpt-6.2-sol"), ("gpt-6.2-sol", "gpt-6.2-astra"),
])
async def test_standalone_window_rebind_requires_matching_openai_scope(source, target):
    from openai import AsyncOpenAI
    from amplifier_module_provider_openai.compaction import canonical_window

    _, _, window = fixture()
    async with (
        AsyncOpenAI(api_key="fixture", base_url="https://api.openai.com/v1", project="project-one") as sdk,
        AsyncOpenAI(api_key="fixture", base_url="https://api.openai.com/v1", project="project-two") as other,
    ):
        provider = OpenAIProvider(client=sdk)
        foreign = OpenAIProvider(client=other)
        message = compacted_message(source, window, scope=provider._standalone_compaction_scope())
        rebound = provider.rebind_compacted_context(message, source_model=source, model=target)
        assert canonical_window(rebound, target) == window
        assert canonical_window(message, source) == window
        assert provider.rebind_compacted_context(message, source_model=source, model="gpt-6.1-sol") is None
        assert foreign.rebind_compacted_context(message, source_model=source, model=target) is None
        with pytest.raises(ValueError, match="different connection"):
            foreign.validate_compacted_context(message, model=source)
        with pytest.raises(ValueError, match="different connection"):
            foreign._convert_messages([message], model=source)
        legacy = compacted_message(source, window)
        assert provider.rebind_compacted_context(legacy, source_model=source, model=target) is None

        overridden = OpenAIProvider(client=sdk.with_options(default_headers={"OpenAI-Project": "different"}))
        assert not overridden.supports_native_compaction(model=target)
        assert overridden.rebind_compacted_context(message, source_model=source, model=target) is None
        provider.extra_request_params = {"extra_body": {"model": "different"}}
        assert not provider.supports_native_compaction(model=target)
        assert provider.rebind_compacted_context(message, source_model=source, model=target) is None


@pytest.mark.asyncio
async def test_native_scope_declines_dynamic_credentials_and_default_query():
    from openai import AsyncOpenAI

    async def key_provider():
        return "fixture-refreshed"

    async with (
        AsyncOpenAI(api_key=key_provider) as rotating,
        AsyncOpenAI(workload_identity={"identity_provider_id": "identity-fixture",
                                       "service_account_id": "account-fixture",
                                       "provider": key_provider}) as federated,
        AsyncOpenAI(api_key="fixture", default_query={"route": "fixture"}) as routed,
    ):
        await rotating._refresh_api_key()
        for client in (rotating, federated, routed):
            assert client.api_key
            provider = OpenAIProvider(client=client)
            assert not provider.supports_native_compaction(model="gpt-6.2-sol")


@pytest.mark.asyncio
async def test_sdk_defaults_do_not_become_unknown_input_parameters():
    from pydantic import BaseModel

    class RetainedItem(BaseModel):
        type: str
        role: str
        content: list
        status: str | None = None
        phase: str | None = None

    raw = {
        "type": "message",
        "role": "user",
        "content": [{"type": "input_text", "text": "Fact"}],
        "status": None,
    }
    item = RetainedItem(**raw)
    assert "phase" in item.model_dump()  # SDK-invented default, rejected by API.
    provider, responses, window = fixture()
    responses.compact.return_value.output = [item, window[2]]
    result = await provider.compact_context(
        ChatRequest(messages=[Message(role="user", content="Task")])
    )
    saved = result["message"]["metadata"]["openai:compaction"]["output"]
    assert saved[0] == raw  # Retain explicit null, omit only absent SDK defaults.


@pytest.mark.asyncio
async def test_sol_upgrade_renews_only_unscoped_source_and_binds_result_to_connection():
    from openai import AsyncOpenAI
    from amplifier_module_provider_openai.compaction import KEY, canonical_window

    _, _, window = fixture()
    old, new = "gpt-6.1-sol", "gpt-6.2-sol"
    async with (
        AsyncOpenAI(api_key="fixture", base_url="https://api.openai.com/v1") as sdk,
        AsyncOpenAI(api_key="other", base_url="https://api.openai.com/v1") as other,
    ):
        provider = OpenAIProvider(client=sdk)
        foreign = OpenAIProvider(client=other)
        legacy = compacted_message(old, window)
        bound = compacted_message(old, window, scope=provider._standalone_compaction_scope())
        assert provider.rebind_compacted_context(legacy, source_model=old, model=new) is None
        assert foreign.checkpoint_renewal_request(bound, source_model=old, model=new) is None
        assert provider.checkpoint_renewal_request(legacy, source_model=old, model="gpt-6.2-astra") is None
        request = provider.checkpoint_renewal_request(legacy, source_model=old, model=new)
        assert request.model == old and request.messages[0].metadata[KEY] == legacy["metadata"][KEY]
        foreign.compact_context = AsyncMock()
        with pytest.raises(ValueError, match="Invalid source-model"):
            await foreign.renew_compacted_context(request, model=new)
        foreign.compact_context.assert_not_awaited()

        provider.compact_context = AsyncMock(return_value={"message": bound})
        result = await provider.renew_compacted_context(request, model=new)
        provider.compact_context.assert_awaited_once_with(request)
        assert canonical_window(result, new) == window
        assert provider.validate_compacted_context(result, model=new)
        with pytest.raises(ValueError, match="different connection"):
            foreign.validate_compacted_context(result, model=new)
        assert result == provider.rebind_compacted_context(bound, source_model=old, model=new)
        assert provider.rebind_compacted_context(result, source_model=new, model=old) is None
