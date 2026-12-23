"""Shared exact GPT-6.2/6.3 policy and final SDK/native wires; entirely offline."""

import copy
import json
from decimal import Decimal
from unittest.mock import AsyncMock

import httpx
import pytest
from amplifier_core import llm_errors
from amplifier_core.message_models import (
    ChatRequest,
    Message,
    ThinkingBlock,
    ToolCallBlock,
)
from openai import AsyncOpenAI

from amplifier_module_provider_openai import OpenAIProvider
from amplifier_module_provider_openai._capabilities import (
    LONG_CONTEXT_MODEL_PATTERN,
    get_capabilities,
    get_known_context_window,
    get_request_policy,
)
from amplifier_module_provider_openai._cost import compute_cost
from amplifier_module_provider_openai._model_listing import MODEL_SUPERSESSION
from amplifier_module_provider_openai.native import NativeResponsesProvider
from tests.test_native_transport import Owner, Socket, created, finished

MODELS = ("gpt-6.2-astra", "gpt-6.2-sol", "gpt-6.3-astra")
EFFORTS = ("low", "medium", "high", "xhigh", "max")


def request(**kwargs):
    return ChatRequest(messages=[Message(role="user", content="hello")], **kwargs)


def provider(model, **config):
    return OpenAIProvider(api_key="offline", config={
        "default_model": model, "max_retries": 0, "use_streaming": False,
        "base_url": "https://offline.invalid/v1", **config,
    })


@pytest.mark.parametrize("model", MODELS)
def test_exact_facts_registry_and_no_snapshot_invention(model):
    import re

    caps = get_capabilities(model)
    assert caps.family == model
    assert caps.context_window == get_known_context_window(model) == 1_050_000
    assert caps.max_input_tokens == 922_000 and caps.max_output_tokens == 128_000
    assert caps.long_context_pricing_threshold == 272_000
    assert caps.supports_reasoning and caps.supports_vision and caps.supports_streaming
    assert caps.supports_native_apply_patch and caps.supports_native_computer_use
    assert caps.default_reasoning_effort is None  # recommendation is not API default evidence
    policy = get_request_policy(model)
    assert policy.allowed_efforts == frozenset(EFFORTS)
    assert policy.cache_ttls == {"30m", "12h"}
    assert policy.supports_steering and policy.supports_async_tools
    assert policy.supports_configuration_update
    assert re.search(LONG_CONTEXT_MODEL_PATTERN.removeprefix("matches:"), model)
    assert provider(model).get_info().defaults["context_window"] == 272_000
    assert provider(model, enable_long_context=True).get_info().defaults["context_window"] == 922_000
    for unknown in (model + "-2099-01-01", model + "-preview"):
        assert get_capabilities(unknown).family == "unknown"
        assert get_request_policy(unknown).allowed_efforts is None
        assert get_known_context_window(unknown) is None
        assert compute_cost(unknown, prompt_tokens=1) is None


def test_effort_picker_advertises_literal_request_policy_independently_of_connection_defaults():
    p = provider("gpt-6.2-astra", reasoning_effort="none")
    choices = p.get_model_list_info()["request_reasoning_efforts"]
    for model in MODELS:
        assert choices[model] == list(EFFORTS)
    assert "none" in choices["gpt-6-sol"]
    assert choices["gpt-5.5-pro"] == ["medium", "high", "xhigh"]
    assert "gpt-6.2-astra-preview" not in choices
    assert all(set(efforts) == get_request_policy(model).allowed_efforts
               for model, efforts in choices.items())
    choices["gpt-6.2-astra"].clear()
    assert p.get_model_list_info()["request_reasoning_efforts"]["gpt-6.2-astra"] == list(EFFORTS)
    config = next(field for field in p.get_info().config_fields if field.id == "reasoning_effort")
    assert config.default == "none" and "none" in config.choices


def native_provider(model, **config):
    owner = Owner()
    base = provider(model, **config)
    p = NativeResponsesProvider.wrap(base, owner_getter=lambda: owner)
    p.socket = Socket()
    p._guard_assembled_params_with_provider_count = AsyncMock(return_value=None)
    return p, owner


@pytest.mark.asyncio
@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("effort", [None, "none", *EFFORTS])
@pytest.mark.parametrize("overlay", [False, True])
async def test_actual_http_sdk_wire_policy_and_omission(model, effort, overlay):
    wires = []

    def receive(req):
        assert req.url.path == "/v1/responses"
        wires.append(json.loads(req.content))
        return httpx.Response(200, json={
            "id": "r", "object": "response", "created_at": 0,
            "model": model, "status": "completed", "output": [],
        })

    options = {"model": model, "prompt_cache_options": {"ttl": "12h"}}
    if effort not in (None, "none"):
        options["reasoning"] = {"effort": effort}
    config = {"default_model": "gpt-5.4" if overlay else model,
              "reasoning_effort": effort, "use_streaming": False, "max_retries": 0}
    if overlay:
        config["extra_request_params"] = {"extra_body": options}
    else:
        config["prompt_cache_options"] = options["prompt_cache_options"]
    async with AsyncOpenAI(api_key="offline", base_url="https://offline.invalid/v1",
                           http_client=httpx.AsyncClient(
                               transport=httpx.MockTransport(receive), trust_env=False),
                           max_retries=0) as client:
        p = OpenAIProvider(client=client, config=config)
        await p.complete(request())
        assert len(wires) == 1
        wire = wires[0]
        assert wire["model"] == model
        assert wire["prompt_cache_options"] == {"ttl": "12h"}
        assert "prompt_cache_retention" not in wire
        if effort in (None, "none"):
            assert "reasoning" not in wire
        else:
            assert wire["reasoning"]["effort"] == effort
        assert wire["include"] == ["reasoning.encrypted_content"]
        assert not set(wire) & {"temperature", "top_p", "top_logprobs", "logprobs"}


@pytest.mark.asyncio
@pytest.mark.parametrize("old_pin", [False, True], ids=["model-unset", "explicit-6.1-sol"])
@pytest.mark.parametrize("source", ["config", "request", "call-effort", "call-dict"])
async def test_explicit_high_reaches_default_or_pinned_model(old_pin, source):
    wires = []
    config = {"use_streaming": False, "max_retries": 0}
    if old_pin:
        config["default_model"] = "gpt-6.1-sol"
    if source == "config":
        config["reasoning_effort"] = "high"
    req = request(**({"reasoning_effort": "high"} if source == "request" else {}))
    options = (
        {"reasoning_effort": "high"} if source == "call-effort"
        else {"reasoning": {"effort": "high"}} if source == "call-dict" else {}
    )
    before = copy.deepcopy((config, req.model_dump(), options))

    def receive(outgoing):
        wires.append(json.loads(outgoing.content))
        assert outgoing.url.path == "/v1/responses"
        return httpx.Response(200, json={
            "id": "r", "object": "response", "created_at": 0,
            "model": wires[-1]["model"], "status": "completed", "output": [],
        })

    async with AsyncOpenAI(api_key="offline", base_url="https://offline.invalid/v1",
                           http_client=httpx.AsyncClient(
                               transport=httpx.MockTransport(receive), trust_env=False),
                           max_retries=0) as client:
        p = OpenAIProvider(client=client, config=config)
        assert req.model is None and "model" not in options
        await p.complete(req, **options)
        assert len(wires) == 1
        assert wires[0]["model"] == p.default_model == ("gpt-6.1-sol" if old_pin else "gpt-6.2-sol")
        assert wires[0]["reasoning"]["effort"] == "high"
        assert (config, req.model_dump(), options) == before
        if source == "config":
            assert p.reasoning_effort == "high"


@pytest.mark.parametrize("layer", ["top", "body"])
def test_overlay_to_old_literal_none_preserves_include_normalization(layer):
    extras = {"extra_body": {
        "model": "gpt-6-sol", "reasoning": {"effort": "none"},
    }}
    target = extras if layer == "top" else extras["extra_body"]
    target["include"] = ["reasoning.encrypted_content", "file_search_call.results"]
    p = provider("gpt-6.2-sol", extra_request_params=extras)
    params = p._budget_params(request())
    effective = {**params, **params["extra_body"]}
    assert effective["include"] == ["file_search_call.results"]
    assert p.extra_request_params == extras  # assembly owns its normalization


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("overlay", [False, True])
@pytest.mark.parametrize("sentinel", [None, "none"])
def test_extended_thinking_implicit_effort_is_documented_without_coercing_explicit(model, overlay, sentinel):
    extras = {"extra_body": {"model": model}} if overlay else {}
    p = provider("gpt-5.4" if overlay else model, extra_request_params=extras,
                 reasoning_effort=sentinel)
    params = p._budget_params(request(), extended_thinking=True)
    assert params["reasoning"]["effort"] == "medium"
    explicit = p._budget_params(request(), extended_thinking=True, reasoning={"effort": "high"})
    assert explicit["reasoning"]["effort"] == "high"


@pytest.mark.asyncio
@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("transport", ["http", "native"])
@pytest.mark.parametrize("overlay", [False, True])
@pytest.mark.parametrize("invalid", [
    {"reasoning": {"effort": "none"}},
    {"reasoning": {"effort": "minimal"}},
    {"temperature": 0},
    {"top_p": 0},
    {"top_logprobs": 0},
    {"logprobs": True},
    {"include": ["reasoning.encrypted_content", "message.output_text.logprobs"]},
    {"prompt_cache_options": {"ttl": "24h"}},
])
async def test_final_invalid_fields_never_reach_any_transport(model, transport, overlay, invalid):
    values = {"model": model, **copy.deepcopy(invalid)}
    config = {"extra_request_params": {"extra_body": values} if overlay else values}
    if transport == "native":
        p, _ = native_provider("gpt-5.4" if overlay else model, **config)
    else:
        p = provider("gpt-5.4" if overlay else model, **config)
    p.client.responses.create = AsyncMock()
    with pytest.raises(llm_errors.InvalidRequestError):
        await p.complete(request())
    p.client.responses.create.assert_not_awaited()
    if transport == "native":
        assert p.socket.sent == []


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("long_context,limit", [(False, 267_904), (True, 917_904)])
@pytest.mark.parametrize("output", [1_000, 128_000])
def test_budget_keeps_independent_input_and_reserve(model, long_context, limit, output):
    p = provider(model, enable_long_context=long_context)
    params = p._budget_params(request(max_output_tokens=output))
    assert params["model"] == model
    assert p._budget_input_limit(params) == limit
    assert p.default_model == model


@pytest.mark.asyncio
@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("effort", EFFORTS)
async def test_real_sdk_count_projection_uses_exact_registry(model, effort):
    wires = []

    def receive(req):
        assert req.url.path == "/v1/responses/input_tokens"
        wires.append(json.loads(req.content))
        return httpx.Response(200, json={"input_tokens": 272_001})

    async with AsyncOpenAI(api_key="offline", base_url="https://api.openai.com/v1",
                           http_client=httpx.AsyncClient(
                               transport=httpx.MockTransport(receive), trust_env=False),
                           max_retries=0) as client:
        p = OpenAIProvider(client=client, config={"default_model": model, "max_retries": 0})
        result = await p.request_budget(request(reasoning_effort=effort), context_estimate=42)
        assert result["input_limit_tokens"] == 267_904
        assert result["context_window_tokens"] == 1_050_000
        assert result["estimated_input_tokens"] == 272_001
        assert len(wires) == 1 and wires[0]["model"] == model
        assert wires[0]["reasoning"]["effort"] == effort
        assert "prompt_cache_retention" not in wires[0]


@pytest.mark.asyncio
@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("mode", [
    {"background_options": {"completion_window": "2h"}},
    {"background_options": {"completion_window": "8h"}},
    {"multi_agent": {"enabled": True}},
])
@pytest.mark.parametrize("source", ["request", "overlay", "response"])
async def test_unpriced_beta_mode_never_reports_standard_as_exact(model, mode, source):
    from tests.test_gpt_6_1_sol import _response

    extras = mode if source == "request" else {"extra_body": mode} if source == "overlay" else {}
    p = provider(model, extra_request_params=extras)
    charged = []
    p._add_cost = charged.append
    raw = _response(model=model)
    if source == "response":
        for key, value in mode.items():
            setattr(raw, key, copy.deepcopy(value))
    p.client.responses.create = AsyncMock(return_value=raw)
    result = await p.complete(request())
    assert result.usage.input_tokens == 100
    assert result.usage.cost_usd is None
    assert charged == []


@pytest.mark.asyncio
@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("source", ["overlay", "response"])
async def test_native_unpriced_mode_keeps_complete_token_usage_but_unknown_cost(model, source):
    mode = {"background_options": {"completion_window": "2h"}}
    p, owner = native_provider(model, extra_request_params={"extra_body": mode} if source == "overlay" else {})
    end = finished("r")
    end["response"].update({
        "model": model, "service_tier": "default", "usage": {
            "input_tokens": 100, "output_tokens": 10,
            "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0},
        }, **(mode if source == "response" else {}),
    })
    p.socket.feed(created("r"), end)
    owner.messages = [{"role": "user", "content": "hello"}]
    charged = []
    p._add_cost = charged.append
    result = await p.complete(request())
    assert result.usage.input_tokens == 100 and result.usage.output_tokens == 10
    assert result.usage.cost_usd is None
    assert charged == []


@pytest.mark.parametrize("model", MODELS)
def test_explicit_nonbeta_settings_keep_known_standard_cost(model):
    from tests.test_gpt_6_1_sol import _response

    raw = _response(model=model)
    raw.background_options = {"completion_window": "soonest"}
    raw.multi_agent = {"enabled": False}
    assert provider(model)._compute_attempt_cost(raw) == (
        Decimal(".0012") if model.endswith("astra") else Decimal(".0003")
    )


@pytest.mark.parametrize("model,scale", [
    ("gpt-6.2-astra", 4), ("gpt-6.2-sol", 1), ("gpt-6.3-astra", 4),
])
@pytest.mark.parametrize("tokens,expected", [
    (272_000, "0.654"), (272_001, "1.208004"),
])
@pytest.mark.parametrize("tier,multiplier", [("default", 1), ("fast", 2), ("priority", 2)])
def test_whole_request_prices_at_boundary_all_cache_lifetimes(model, scale, tokens, expected, tier, multiplier):
    # Independent Sol oracle: 122k fresh, 100k cached, 20k 30m/30k 12h writes,
    # 20k output. At 272001 re-rate EVERYTHING: 4/.20/5/10/15, not marginal.
    actual = compute_cost(
        model, prompt_tokens=tokens, cached_tokens=100_000,
        cache_write_tokens=50_000, completion_tokens=20_000,
        cache_write_tokens_details={"ttl_30m_tokens": 20_000, "ttl_12h_tokens": 30_000},
        service_tier=tier,
    )
    assert actual == Decimal(expected) * scale * multiplier


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("tier", [None, "flex", "ultrafast", "unknown", "batch"])
def test_unknown_or_unimplemented_tier_is_not_standard(model, tier):
    assert compute_cost(model, prompt_tokens=100, service_tier=tier) is None


@pytest.mark.parametrize("model", MODELS)
def test_write_lifetime_evidence_is_required_and_old_rates_retained(model):
    assert compute_cost(model, prompt_tokens=100, cache_write_tokens=20) is None
    assert compute_cost(model, prompt_tokens=100, cache_write_tokens=20,
                        cache_write_tokens_details={"ttl_30m_tokens": 21}) is None
    assert compute_cost("gpt-6-astra", prompt_tokens=100) == Decimal(".001")
    assert compute_cost("gpt-6-sol", prompt_tokens=100) == Decimal(".0002")
    assert compute_cost("gpt-6.1-sol", prompt_tokens=100, service_tier="flex") == Decimal(".0001")


OLDER_GPT6_MODELS = ("gpt-6-astra", "gpt-6-sol", "gpt-6.1-sol")
ACTIVE_GPT6_MODELS = (
    "gpt-6-astra",
    "gpt-6.2-astra",
    "gpt-6.3-astra",
    "gpt-6-sol",
    "gpt-6.1-sol",
    "gpt-6.2-sol",
    "gpt-6.1-terra",
    "gpt-6-luna",
)
INVENTORY = [*ACTIVE_GPT6_MODELS, "gpt-6-future-preview", "gpt-5.6"]


@pytest.mark.asyncio
@pytest.mark.parametrize("selector", [None, {}, {"include": ["gpt-6*"], "hide_dated": True}])
@pytest.mark.parametrize("configured", [None, {}, {"include": ["gpt-6*"]}])
@pytest.mark.parametrize("direct", [False, True])
async def test_recommendations_are_separate_from_raw_and_custom_inventory(selector, configured, direct):
    p = provider(MODELS[1], base_url=None if direct else "https://gateway.invalid/v1",
                 model_filters=configured)
    p._fetch_model_catalog = AsyncMock(return_value=dict.fromkeys(INVENTORY))
    rows = await p.list_models(filters=selector)
    expected = set(INVENTORY)
    if selector is None and configured is None or selector and selector.get("include") == ["gpt-6*"] or (
        selector is None and configured and configured.get("include") == ["gpt-6*"]
    ):
        expected.remove("gpt-5.6")
    assert {row.id for row in rows} == expected
    readback = p.get_model_list_info()
    assert MODEL_SUPERSESSION == {}
    assert readback["default_supersession"] == {}
    readback["default_supersession"]["gpt-6-astra"] = "mutated"
    assert p.get_model_list_info()["default_supersession"] == {}


@pytest.mark.asyncio
@pytest.mark.parametrize("replacement", [None, *MODELS])
async def test_newer_versions_never_hide_older_gpt6_or_synthesize_replacement(replacement):
    p = provider("gpt-6-astra", base_url=None)
    inventory = list(OLDER_GPT6_MODELS) + ([replacement] if replacement else [])
    p._fetch_model_catalog = AsyncMock(return_value=dict.fromkeys(inventory))
    assert {row.id for row in await p.list_models()} == set(inventory)
    assert p.default_model == "gpt-6-astra"
    p._fetch_model_catalog = AsyncMock(return_value={})
    assert await p.list_models() == []


@pytest.mark.asyncio
async def test_default_list_models_returns_all_active_gpt6_versions_while_hiding_dated_and_shutdown():
    p = provider("gpt-6.2-sol", base_url=None)
    catalog = {
        **dict.fromkeys(ACTIVE_GPT6_MODELS),
        "gpt-6-astra-2026-10-01": None,
        "gpt-6.2-sol-2026-11-17": None,
        "gpt-6.3-astra-2026-12-01": None,
        "gpt-6-retired": "2020-01-01",
        "gpt-5.6": None,
        "gpt-4o": None,
    }
    p._fetch_model_catalog = AsyncMock(return_value=catalog)
    rows = await p.list_models()
    assert {row.id for row in rows} == set(ACTIVE_GPT6_MODELS)

    info = p.get_model_list_info()
    assert info["default_filters"] == {
        "include": ["gpt-6*"],
        "exclude": [],
        "hide_dated": True,
        "hide_shutdown": True,
    }
    assert info["default_supersession"] == {}
    assert {
        track["display_name"]: track["resolved_model"]
        for track in info["family_tracks"]
    } == {
        "Latest Astra": "gpt-6.3-astra",
        "Latest Sol": "gpt-6.2-sol",
        "Latest Luna": "gpt-6-luna",
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("model", MODELS)
async def test_model_switch_and_append_only_preserve_reasoning_bytes_and_order(model):
    p = provider("gpt-6-astra", reasoning_replay_scope="all")
    messages = [
        Message(role="user", content="task"),
        Message(role="assistant", content=[
            ThinkingBlock(thinking="opaque", content=[{
                "id": "rs_1", "encrypted_content": "ENC+/= preserved",
                "summary": "opaque",
            }]),
            ToolCallBlock(id="call_1", name="read", input={"path": "a"}),
        ]),
        Message(role="tool", tool_call_id="call_1", content="result"),
    ]
    before = copy.deepcopy([m.model_dump() for m in messages])
    original = p._budget_params(ChatRequest(messages=messages), model="gpt-6-astra")
    switched = p._budget_params(ChatRequest(messages=messages), model=model)
    assert switched["input"] == original["input"]
    assert next(i for i in switched["input"] if i.get("type") == "reasoning")["encrypted_content"] == "ENC+/= preserved"
    appended = p._budget_params(ChatRequest(messages=[
        *messages, Message(role="user", content="continue"),
    ]), model=model)
    assert appended["input"][:len(switched["input"])] == switched["input"]
    assert [m.model_dump() for m in messages] == before


@pytest.mark.asyncio
@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("overlay", [False, True])
@pytest.mark.parametrize("effort", ["low", "xhigh"])
async def test_native_final_wire_and_model_switch_preserve_history(model, overlay, effort):
    p, owner = native_provider("gpt-6-astra")
    socket = p.socket
    # Seed a successful old-model lineage, then switch to either new exact ID.
    for step, selected in enumerate(("gpt-6-astra", model, model)):
        if overlay:
            p.extra_request_params = {"extra_body": {
                "model": selected, "reasoning": {"effort": effort},
                "prompt_cache_options": {"ttl": "30m"},
            }}
        owner.messages.append({"role": "user", "content": f"append {step}"})
        snapshot = copy.deepcopy(owner.messages)
        socket.feed(created(f"r{step}"), finished(f"r{step}"))
        await p.complete(ChatRequest(messages=[Message(**m) for m in owner.messages]),
                         model=selected, reasoning={"effort": effort})
        wire = socket.sent[-1]
        assert wire["model"] == selected
        assert wire["reasoning"]["effort"] == effort
        assert "prompt_cache_retention" not in wire
        assert owner.messages == snapshot
        if step == 1:
            assert "previous_response_id" not in wire  # old connection cache not a transcript
            assert len(wire["input"]) == 2
        if step == 2:
            assert wire["previous_response_id"] == "r1"
    assert len(socket.sent) == 3


@pytest.mark.parametrize("model", MODELS)
def test_configuration_update_uses_bounded_efforts_and_existing_guards(model):
    from amplifier_module_provider_openai.configuration_updates import validate_request

    update = {"type": "configuration_update", "reasoning": {"effort": "medium"}}
    params = {"model": model, "reasoning": {"effort": "low"}, "input": [update]}
    assert validate_request(params) == [update]
    for effort in EFFORTS:
        item = {"type": "configuration_update", "reasoning": {"effort": effort}}
        assert validate_request({**params, "input": [item]}) == [item]
    for effort in ("none", "minimal"):
        with pytest.raises(ValueError, match="not supported"):
            validate_request({**params, "input": [{
                "type": "configuration_update", "reasoning": {"effort": effort},
            }]})
    with pytest.raises(ValueError, match="single-agent"):
        validate_request({**params, "reasoning": {"effort": "low", "mode": "pro"}})


@pytest.mark.asyncio
@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("source", ["url", "base64"])
@pytest.mark.parametrize("discounted", [False, True])
async def test_accepted_image_union_keeps_gpt62_pixels_diagnostics_and_cost_boundary(model, source, discounted):
    from amplifier_core.message_models import TextBlock

    from tests.test_chat_image_loss import DATA, URL, body, image
    from tests.test_chat_image_loss import provider as image_provider

    terminal = body()
    terminal.update(model=model, service_tier="default")
    terminal["usage"]["input_tokens_details"] = {
        "cached_tokens": 0, "cache_write_tokens": 0,
    }
    p, wires, events = image_provider(replies=[httpx.Response(200, json=terminal)])
    # Test both sides of the only merge conflict together: pricing-mode snapshot
    # and diagnostic media snapshot, without changing accepted image transport.
    if discounted:
        # SDK 3.29 exposes the new beta field through its extra_body escape.
        p.extra_request_params = {"extra_body": {
            "background_options": {"completion_window": "2h"},
        }}
    req = ChatRequest(model=model, messages=[Message(role="user", content=[
        TextBlock(text="before"), image(source), TextBlock(text="after"),
    ])])
    before = req.model_dump()
    try:
        response = await p.complete(req)
        generated = [body for path, body in wires if path == "/v1/responses"]
        assert len(generated) == 1 and generated[0]["model"] == model
        assert generated[0]["input"][0]["content"] == [
            {"type": "input_text", "text": "before"},
            {"type": "input_image", "image_url": (
                URL if source == "url" else f"data:image/png;base64,{DATA}"
            )},
            {"type": "input_text", "text": "after"},
        ]
        counts = [body for path, body in wires if path.endswith("/input_tokens")]
        if not discounted:
            assert len(counts) == 1
            assert counts[0]["input"] == generated[0]["input"]
        assert URL not in json.dumps(events) and DATA not in json.dumps(events)
        assert response.usage.input_tokens == 12
        assert response.usage.cost_usd == (
            None if discounted else
            Decimal(".000136") if model.endswith("astra") else Decimal(".000034")
        )
        assert req.model_dump() == before
    finally:
        await p.client.close()


@pytest.mark.parametrize("model", MODELS)
def test_gpt62_places_stable_system_in_first_developer_item_and_turn_scoped_in_instructions(
    model,
):
    """Per OpenAI GPT-6.2+ prompt caching docs, stable system instructions go in
    input[0] as role='developer' (cacheable), while turn-scoped system messages
    use top-level instructions (appended after input without mutating prefix)."""
    p = provider(model)
    req = ChatRequest(
        messages=[
            Message(role="system", content="Stable host guidance"),
            Message(role="user", content="Hello"),
            Message(
                role="system",
                content="Turn-scoped ephemeral state",
                metadata={"turn_scoped": True},
            ),
        ]
    )
    params, _, _ = p._assemble_initial_responses_params(req)
    assert params["input"][0] == {
        "role": "developer",
        "content": [{"type": "input_text", "text": "Stable host guidance"}],
    }
    assert params["instructions"] == "Turn-scoped ephemeral state"

    # Without turn-scoped system messages, top-level instructions is omitted.
    req_stable_only = ChatRequest(
        messages=[
            Message(role="system", content="Stable host guidance"),
            Message(role="user", content="Hello"),
        ]
    )
    params2, _, _ = p._assemble_initial_responses_params(req_stable_only)
    assert params2["input"][0]["role"] == "developer"
    assert "instructions" not in params2

    # String "false" for turn_scoped is not strictly True and stays in stable prefix;
    # consecutive turns keep byte-identical input[0].
    req_turn2 = ChatRequest(
        messages=[
            Message(role="system", content="Stable host guidance"),
            Message(role="system", content="Non-bool flag", metadata={"turn_scoped": "false"}),
            Message(role="user", content="Hello"),
            Message(role="assistant", content="Hi"),
            Message(role="user", content="Follow up"),
            Message(role="system", content="Turn 2 state", metadata={"turn_scoped": True}),
        ]
    )
    req_turn3 = ChatRequest(
        messages=[
            Message(role="system", content="Stable host guidance"),
            Message(role="system", content="Non-bool flag", metadata={"turn_scoped": "false"}),
            Message(role="user", content="Hello"),
            Message(role="assistant", content="Hi"),
            Message(role="user", content="Follow up"),
            Message(role="assistant", content="Sure"),
            Message(role="user", content="Next"),
            Message(role="system", content="Turn 3 state", metadata={"turn_scoped": True}),
        ]
    )
    p2, _, _ = p._assemble_initial_responses_params(req_turn2)
    p3, _, _ = p._assemble_initial_responses_params(req_turn3)
    assert p2["input"][0] == p3["input"][0]
    assert "Non-bool flag" in p2["input"][0]["content"][0]["text"]
    assert p2["instructions"] == "Turn 2 state"
    assert p3["instructions"] == "Turn 3 state"


def test_gpt62_native_continuation_does_not_duplicate_developer_prefix():
    """NativeResponsesProvider sends the cached developer prefix once on turn 1,
    deduplicates it across previous_response_id continuations, and resets
    lineage if stable system instructions change."""
    from amplifier_module_provider_openai.native import (
        NATIVE_REQUEST,
        NativeResponsesProvider,
    )

    p = NativeResponsesProvider.wrap(
        provider("gpt-6.3-astra"), owner_getter=lambda: None
    )
    req1 = ChatRequest(
        messages=[
            Message(role="system", content="Stable host guidance"),
            Message(role="user", content="Turn 1"),
        ]
    )
    req2 = ChatRequest(
        messages=[
            Message(role="system", content="Stable host guidance"),
            Message(role="user", content="Turn 1"),
            Message(role="assistant", content="Ack"),
            Message(role="user", content="Turn 2"),
        ]
    )
    req3_changed = ChatRequest(
        messages=[
            Message(role="system", content="Updated host guidance"),
            Message(role="user", content="Turn 1"),
            Message(role="assistant", content="Ack"),
            Message(role="user", content="Turn 2"),
        ]
    )
    def _native_msgs(req):
        return [
            *p._cached_developer_prefix_messages(req, "gpt-6.3-astra"),
            *(
                m.model_dump()
                for m in req.messages
                if m.role in {"developer", "user", "assistant", "tool"}
            ),
        ]

    token = NATIVE_REQUEST.set(p)
    try:
        items1 = p._convert_messages(_native_msgs(req1), model="gpt-6.3-astra")
        assert items1[0] == {
            "role": "developer",
            "content": [{"type": "input_text", "text": "Stable host guidance"}],
        }
        p.previous_response_id = "resp_turn_1"
        items2 = p._convert_messages(_native_msgs(req2), model="gpt-6.3-astra")
        assert p.previous_response_id == "resp_turn_1"
        assert all(item.get("role") != "developer" for item in items2)

        items3 = p._convert_messages(_native_msgs(req3_changed), model="gpt-6.3-astra")
        assert p.previous_response_id is None
        assert items3[0] == {
            "role": "developer",
            "content": [{"type": "input_text", "text": "Updated host guidance"}],
        }
    finally:
        NATIVE_REQUEST.reset(token)


def test_pre_gpt62_retains_top_level_instructions():
    """Models older than GPT-6.2 keep system messages in top-level instructions."""
    p = provider("gpt-6-astra")
    req = ChatRequest(
        messages=[
            Message(role="system", content="Stable host guidance"),
            Message(role="user", content="Hello"),
        ]
    )
    params, _, _ = p._assemble_initial_responses_params(req)
    assert params["instructions"] == "Stable host guidance"
    assert params["input"][0]["role"] == "user"