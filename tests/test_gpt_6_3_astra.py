"""GPT-6.3 incompatibilities and conservative host boundaries, without live I/O.

The shared GPT-6.2/6.3 contract suite also exercises Astra's real SDK JSON,
all fixed efforts, counts, budgets, pricing/cache lifetimes and native socket.
"""

import copy
from decimal import Decimal
from unittest.mock import AsyncMock

import pytest
from amplifier_core import llm_errors
from amplifier_core.message_models import ChatRequest, Message

from amplifier_module_provider_openai import OpenAIProvider
from amplifier_module_provider_openai._capabilities import get_capabilities
from amplifier_module_provider_openai._cost import compute_cost
from tests.test_gpt_6_2 import native_provider, provider, request

MODEL = "gpt-6.3-astra"
INVALID_OPTIONS = [
    ({"reasoning": {"effort": "high", "mode": "pro"}}, "Pro mode"),
    ({"service_tier": "ultrafast"}, "ultrafast"),
    ({"experimental": {"persistent": {"deadline": "24h"}}}, "host contract"),
    ({"experimental": {"persistent": {"deadline": "24h"}},
      "reasoning": {"effort": "high"}}, "host contract"),
    ({"reasoning": {"experimental": {"persistent": {"deadline": "24h"}}},
      "tools": [{"type": "clock"}]}, "host contract"),
    ({"reasoning": {"effort": "high", "experimental": {"persistent": {"deadline": "24h"}}}},
     "host contract"),
    ({"prompt_cache_retention": "24h"}, "prompt_cache_retention"),
    ({"prompt_cache_retention": "in_memory"}, "prompt_cache_retention"),
]


@pytest.mark.asyncio
@pytest.mark.parametrize("transport", ["http", "native"])
@pytest.mark.parametrize("overlay", [False, True])
@pytest.mark.parametrize("invalid,message", INVALID_OPTIONS)
async def test_unsupported_explicit_modes_fail_before_count_or_dispatch(transport, overlay, invalid, message):
    values = {"model": MODEL, **copy.deepcopy(invalid)}
    config = {"extra_request_params": {"extra_body": values} if overlay else values}
    if transport == "native":
        p, _ = native_provider("gpt-5.5" if overlay else MODEL, **config)
    else:
        p = provider("gpt-5.5" if overlay else MODEL, **config)
    count = p._native_input_token_count = AsyncMock()
    p.client.responses.create = AsyncMock()
    snapshot = copy.deepcopy(p.extra_request_params)
    with pytest.raises(llm_errors.InvalidRequestError, match=message):
        await p.complete(request())
    assert p.extra_request_params == snapshot
    count.assert_not_awaited()
    p.client.responses.create.assert_not_awaited()
    if transport == "native":
        assert p.socket.sent == []


@pytest.mark.parametrize("source", ["config", "call"])
@pytest.mark.parametrize("overlay", [False, True])
@pytest.mark.parametrize("retention", ["24h", "in_memory"])
def test_explicit_legacy_cache_hint_is_not_silently_dropped(source, overlay, retention):
    config = {"extra_request_params": {"extra_body": {"model": MODEL}}} if overlay else {}
    options = {"prompt_cache_retention": retention}
    p = provider("gpt-5.5" if overlay else MODEL, **config,
                 **(options if source == "config" else {}))
    with pytest.raises(llm_errors.InvalidRequestError, match="prompt_cache_retention"):
        p._budget_params(request(), **(options if source == "call" else {}))


@pytest.mark.parametrize("source", ["config", "request", "call", "dict"])
@pytest.mark.parametrize("effort", ["none", "minimal"])
def test_literal_efforts_rejected_but_config_none_stays_omission_sentinel(source, effort):
    p = provider(MODEL, **({"reasoning_effort": effort} if source == "config" else {}))
    req = request(**({"reasoning_effort": effort} if source == "request" else {}))
    options = (
        {"reasoning_effort": effort} if source == "call"
        else {"reasoning": {"effort": effort}} if source == "dict" else {}
    )
    if source == "config" and effort == "none":
        assert "reasoning" not in p._budget_params(req)
    else:
        with pytest.raises(llm_errors.InvalidRequestError, match="reasoning.effort"):
            p._budget_params(req, **options)


@pytest.mark.parametrize("old", ["gpt-5.4", "gpt-5.5", "gpt-6.2-astra"])
@pytest.mark.parametrize("tier", ["fast", "priority", "default", "auto"])
def test_final_overlay_omits_inherited_cache_default_without_changing_supported_modes(old, tier):
    p = provider(old, extra_request_params={"extra_body": {
        "model": MODEL, "service_tier": tier, "reasoning": {"mode": "standard"},
    }})
    params = p._budget_params(request())
    wire = {**params, **params["extra_body"]}
    assert wire["model"] == MODEL and wire["service_tier"] == tier
    assert wire["reasoning"] == {"mode": "standard"}
    assert "prompt_cache_retention" not in wire


@pytest.mark.parametrize("mode", [
    {"experimental": {"persistent": {"deadline": "24h"}}},
    {"reasoning": {"experimental": {"persistent": {"deadline": "24h"}}}},
    {"reasoning": {"mode": "pro"}},
    {"background_options": {"completion_window": "2h"}},
    {"multi_agent": {"enabled": True}},
])
def test_unqualified_response_modes_keep_token_counts_but_not_exact_cost(mode):
    from tests.test_gpt_6_1_sol import _response

    raw = _response(model=MODEL)
    for key, value in mode.items():
        setattr(raw, key, value)
    assert provider(MODEL)._compute_attempt_cost(raw) is None
    assert raw.usage.input_tokens == 100


@pytest.mark.parametrize("missing", ["cached_tokens", "cache_write_tokens"])
def test_missing_cache_evidence_never_becomes_zero(missing):
    from tests.test_gpt_6_1_sol import _response

    raw = _response(model=MODEL)
    delattr(raw.usage.input_tokens_details, missing)
    assert provider(MODEL)._compute_attempt_cost(raw) is None
    assert compute_cost(MODEL, prompt_tokens=100) == Decimal(".0008")


@pytest.mark.parametrize("suffix", ["-pro", "-preview", "-2099-01-01"])
def test_unknown_ids_do_not_inherit_astra_capabilities_or_prices(suffix):
    assert get_capabilities(MODEL + suffix).family == "unknown"
    assert compute_cost(MODEL + suffix, prompt_tokens=1) is None
    assert get_capabilities("gpt-6.3-sol").family == "unknown"


@pytest.mark.asyncio
async def test_same_model_compaction_is_scoped_without_inventing_cross_model_handoff():
    from tests.test_native_compaction import fixture

    p, responses, window = fixture()
    p.default_model = MODEL
    p.client.api_key = "offline"
    assert p.supports_native_compaction()
    result = await p.compact_context(request())
    state = result["message"]["metadata"]["openai:compaction"]
    assert state["model"] == MODEL and state["scope"]
    assert state["output"] == window
    assert responses.compact.call_args.kwargs["model"] == MODEL
    continuation = ChatRequest(messages=[
        Message(**result["message"]), Message(role="user", content="continue"),
    ])
    assert p._budget_params(continuation)["input"][:-1] == window
    unscoped = copy.deepcopy(result["message"])
    del unscoped["metadata"]["openai:compaction"]["scope"]
    with pytest.raises(ValueError, match="different connection"):
        p.validate_compacted_context(unscoped)
    for old in ("gpt-6.2-astra", "gpt-6.2-sol", "gpt-6-astra"):
        assert p.rebind_compacted_context(result["message"], source_model=MODEL, model=old) is None
    p.client.api_key = "another-account"
    with pytest.raises(ValueError, match="different connection"):
        p._budget_params(continuation)
    p.client.api_key = None
    assert not p.supports_native_compaction()


def test_model_default_and_generic_media_contract_are_not_widened():
    assert OpenAIProvider(api_key="offline").default_model == "gpt-6.2-sol"
    tags = get_capabilities(MODEL).capability_tags
    assert not {"audio", "video", "persistent_reasoning"}.intersection(tags)


@pytest.mark.parametrize("long_context,limit", [(False, 267_904), (True, 917_904)])
@pytest.mark.parametrize("output", [1000, 128_000])
def test_overlay_budget_uses_final_model_input_ceiling(long_context, limit, output):
    p = provider("gpt-5.4", base_url=None, enable_long_context=long_context,
                 extra_request_params={"extra_body": {"model": MODEL}})
    params = p._budget_params(request(max_output_tokens=output))
    assert params["model"] == MODEL
    assert p._budget_input_limit(params) == limit
    assert p._budget_window_metadata(params) == {"context_window_tokens": 1_050_000}


@pytest.mark.asyncio
@pytest.mark.parametrize("overlay", [False, True])
async def test_compaction_refuses_unscopable_expert_model_override_before_count(overlay):
    from tests.test_native_compaction import fixture

    p, responses, _ = fixture()
    p.extra_request_params = {"extra_body": {"model": MODEL}} if overlay else {"model": MODEL}
    with pytest.raises(NotImplementedError, match="compaction"):
        await p.compact_context(request())
    responses.input_tokens.count.assert_not_awaited()
    responses.compact.assert_not_awaited()


def test_standalone_compaction_projection_keeps_actual_sdk_overlay():
    from amplifier_module_provider_openai.compaction import operation_params

    params, updates = operation_params({
        "model": "gpt-5.4", "input": "old", "instructions": "old instructions",
        "extra_body": {"model": MODEL, "input": "final", "instructions": "final instructions"},
    }, [])
    assert params == {"model": MODEL, "input": "final", "instructions": "final instructions"}
    assert updates == []