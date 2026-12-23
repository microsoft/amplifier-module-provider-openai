"""Tests for Track-latest family glob support and family_tracks metadata."""

from __future__ import annotations

import asyncio
import json
from collections import deque
from typing import Any
from unittest.mock import AsyncMock

import httpx
import pytest
import pytest_asyncio
from amplifier_core import llm_errors as kernel_errors
from amplifier_core.message_models import ChatRequest, Message
from openai import AsyncOpenAI

import amplifier_module_provider_openai as module
from amplifier_module_provider_openai import OpenAIProvider, mount
from amplifier_module_provider_openai._capabilities import (
    get_capabilities,
    get_request_policy,
)
from amplifier_module_provider_openai._model_listing import (
    MODEL_SUPERSESSION,
    is_model_pattern,
    is_non_chat_model,
    resolve_model_pattern,
)
from amplifier_module_provider_openai._single_attempt import SingleAttemptError


def _request(text: str = "hello", **kwargs: Any) -> ChatRequest:
    return ChatRequest(messages=[Message(role="user", content=text)], **kwargs)


def _models_payload(*entries: str | tuple[str, dict[str, Any]]) -> dict[str, Any]:
    data = []
    for entry in entries:
        if isinstance(entry, tuple):
            model_id, extra = entry
        else:
            model_id, extra = entry, {}
        data.append(
            {
                "id": model_id,
                "object": "model",
                "created": 1,
                "owned_by": "openai",
                **extra,
            }
        )
    return {"object": "list", "data": data}


def _response_payload(model: str = "gpt-6.3-astra") -> dict[str, Any]:
    return {
        "id": "resp_test_1",
        "object": "response",
        "created_at": 1,
        "status": "completed",
        "model": model,
        "output": [
            {
                "id": "msg_1",
                "type": "message",
                "status": "completed",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "ok", "annotations": []}],
            }
        ],
        "usage": {
            "input_tokens": 10,
            "output_tokens": 5,
            "total_tokens": 15,
        },
    }


class _FakeCoordinator:
    def __init__(self) -> None:
        self.mounted: dict[str, dict[str, Any]] = {}
        self.contributors: list[tuple[str, str, Any]] = []
        self.capabilities: dict[str, Any] = {}
        self.config: dict[str, Any] = {}

    async def mount(self, kind: str, component: Any, *, name: str) -> None:
        self.mounted.setdefault(kind, {})[name] = component

    def register_contributor(self, channel: str, name: str, callback: Any) -> None:
        self.contributors.append((channel, name, callback))

    def register_capability(self, name: str, value: Any) -> None:
        self.capabilities[name] = value

    def get_capability(self, name: str) -> Any:
        return self.capabilities.get(name)


class _MockOpenAIWire:
    """In-process MockTransport wiring real AsyncOpenAI (/v1/models, /v1/responses, count)."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.model_requests: list[httpx.Request] = []
        self.response_requests: list[dict[str, Any]] = []
        self.count_requests: list[dict[str, Any]] = []
        self.compact_requests: list[dict[str, Any]] = []
        self.model_responses: deque[Any] = deque()
        self.response_responses: deque[Any] = deque()
        self.count_responses: deque[Any] = deque()
        self.compact_responses: deque[Any] = deque()
        self.clients: list[AsyncOpenAI] = []
        self._dropped_http_clients: list[Any] = []
        self._model_hook: Any = None

        real_async_openai = AsyncOpenAI
        wire = self

        class _WiredAsyncOpenAI(real_async_openai):
            def __new__(cls, **kwargs: Any) -> AsyncOpenAI:
                if not kwargs.get("base_url"):
                    kwargs["base_url"] = "https://api.openai.com/v1"
                existing = kwargs.pop("http_client", None)
                if existing is not None:
                    wire._dropped_http_clients.append(existing)
                kwargs["http_client"] = httpx.AsyncClient(
                    transport=httpx.MockTransport(wire._handle), trust_env=False
                )
                client = real_async_openai(**kwargs)
                wire.clients.append(client)
                return client

        monkeypatch.setattr(module, "AsyncOpenAI", _WiredAsyncOpenAI)

    @staticmethod
    def _coerce(response: Any) -> httpx.Response:
        if isinstance(response, Exception):
            raise response
        return (
            response
            if isinstance(response, httpx.Response)
            else httpx.Response(200, json=response)
        )

    async def _handle(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if request.method == "GET" and path.endswith("/models"):
            self.model_requests.append(request)
            if self._model_hook is not None:
                hooked = await self._model_hook(request)
                if hooked is not None:
                    return hooked
            if not self.model_responses:
                return httpx.Response(
                    200,
                    json=_models_payload("gpt-6.3-astra", "gpt-6.2-sol", "gpt-6-luna"),
                )
            return self._coerce(self.model_responses.popleft())
        if request.method == "POST" and path.endswith("/responses/input_tokens"):
            body = json.loads(request.content.decode("utf-8"))
            self.count_requests.append(body)
            if self.count_responses:
                return self._coerce(self.count_responses.popleft())
            return httpx.Response(200, json={"object": "response.input_tokens", "input_tokens": 42})
        if request.method == "POST" and path.endswith("/responses/compact"):
            body = json.loads(request.content.decode("utf-8"))
            self.compact_requests.append(body)
            if self.compact_responses:
                return self._coerce(self.compact_responses.popleft())
            return httpx.Response(
                200,
                json={
                    "id": "cmp_test_1",
                    "object": "response.compaction",
                    "created_at": 1,
                    "output": [
                        {
                            "id": "cmp_item_1",
                            "type": "compaction",
                            "encrypted_content": "enc_test_window",
                        }
                    ],
                    "usage": {
                        "input_tokens": 10,
                        "output_tokens": 5,
                        "total_tokens": 15,
                    },
                },
            )
        if request.method == "POST" and path.endswith("/responses"):
            body = json.loads(request.content.decode("utf-8"))
            self.response_requests.append(body)
            if self.response_responses:
                return self._coerce(self.response_responses.popleft())
            payload = _response_payload(body["model"])
            if body.get("stream") is True:
                created = {**payload, "status": "in_progress", "output": []}
                events = [
                    {"type": "response.created", "response": created, "sequence_number": 0},
                    {"type": "response.completed", "response": payload, "sequence_number": 1},
                ]
                return httpx.Response(
                    200,
                    headers={"content-type": "text/event-stream"},
                    text="".join(
                        f"event: {event['type']}\ndata: {json.dumps(event)}\n\n"
                        for event in events
                    ),
                )
            return httpx.Response(200, json=payload)
        raise AssertionError(f"Unexpected HTTP request: {request.method} {request.url}")

    def provider(
        self, model: str = "gpt-*-astra", **config: Any
    ) -> OpenAIProvider:
        return OpenAIProvider(
            api_key="test-key",
            config={
                "default_model": model,
                "use_streaming": False,
                "max_retries": 0,
                **config,
            },
        )

    async def close(self) -> None:
        for client in self.clients:
            await client.close()
        for dropped in self._dropped_http_clients:
            await dropped.aclose()


@pytest_asyncio.fixture
async def api_wire(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    wire = _MockOpenAIWire(monkeypatch)
    try:
        yield wire
    finally:
        await wire.close()


# ---------------------------------------------------------------------------
# 1. Pure pattern detection, non-chat exclusion & ranking
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "model_id,expected",
    [
        ("gpt-*-astra", True),
        ("gpt-*-sol", True),
        ("gpt-*-luna", True),
        ("gpt-6.?-astra", True),
        ("gpt-[5-7]*-astra", True),
        ("gpt-6.3-astra", False),
        ("gpt-6.2-sol", False),
        ("gpt-6-luna", False),
        ("o3-mini", False),
        ("", False),
    ],
)
def test_is_model_pattern(model_id: str, expected: bool) -> None:
    assert is_model_pattern(model_id) is expected


@pytest.mark.parametrize(
    "model_id,expected",
    [
        ("gpt-4o-audio-preview", True),
        ("gpt-6.3-astra-audio", True),
        ("gpt-4o-realtime-preview", True),
        ("gpt-image-1.5", True),
        ("gpt-4o-mini-tts", True),
        ("gpt-4o-transcribe", True),
        ("gpt-4o-search-preview", True),
        ("text-embedding-3-large", True),
        ("text-moderation-stable", True),
        ("omni-moderation-latest", True),
        ("whisper-1", True),
        ("dall-e-3", True),
        ("sora-2", True),
        # Legacy completion-only models must be excluded on direct OpenAI.
        ("gpt-3.5-turbo-instruct", True),
        ("gpt-3.5-turbo-instruct-0914", True),
        ("davinci-002", True),
        ("babbage-002", True),
        ("text-davinci-003", True),
        # Chat & deep-research models must NOT be falsely excluded (e.g. "search" in "research").
        ("gpt-6.3-astra", False),
        ("gpt-6.2-sol", False),
        ("gpt-6-luna", False),
        ("o3-deep-research", False),
        ("o4-mini-deep-research", False),
    ],
)
def test_is_non_chat_model(model_id: str, expected: bool) -> None:
    assert is_non_chat_model(model_id) is expected


@pytest.mark.parametrize(
    "pattern,candidates,expected",
    [
        # Highest (major, minor) numeric version (including multi-digit minor).
        (
            "gpt-*-astra",
            ["gpt-6-astra", "gpt-6.2-astra", "gpt-6.3-astra"],
            "gpt-6.3-astra",
        ),
        (
            "gpt-*-astra",
            ["gpt-6.3-astra", "gpt-6.10-astra", "gpt-6.2-astra"],
            "gpt-6.10-astra",
        ),
        (
            "gpt-*-astra",
            ["gpt-6.9-astra", "gpt-7-astra"],
            "gpt-7-astra",
        ),
        (
            "gpt-*-sol",
            ["gpt-5.6-sol", "gpt-6-sol", "gpt-6.1-sol", "gpt-6.2-sol"],
            "gpt-6.2-sol",
        ),
        (
            "gpt-*-luna",
            ["gpt-5.6-luna", "gpt-6-luna"],
            "gpt-6-luna",
        ),
        # Stable always beats preview/alpha/beta/exp (including higher-version previews).
        (
            "gpt-*-astra*",
            ["gpt-6.3-astra-preview", "gpt-6.3-astra"],
            "gpt-6.3-astra",
        ),
        (
            "gpt-*-astra*",
            ["gpt-6.3-astra", "gpt-6.4-astra-preview"],
            "gpt-6.3-astra",
        ),
        (
            "gpt-*-astra",
            ["gpt-6.3-astra", "gpt-6.4-preview-astra"],
            "gpt-6.3-astra",
        ),
        (
            "gpt-*-astra*",
            [
                "gpt-6.3-astra-alpha",
                "gpt-6.3-astra-beta",
                "gpt-6.3-astra-exp",
                "gpt-6.3-astra",
            ],
            "gpt-6.3-astra",
        ),
        # When only previews match, rank by highest version.
        (
            "gpt-*-astra-preview",
            ["gpt-6.3-astra-preview", "gpt-6.4-astra-preview"],
            "gpt-6.4-astra-preview",
        ),
        # Undated base alias beats dated snapshot within same version/channel.
        (
            "gpt-*-astra*",
            ["gpt-6.3-astra-2026-12-15", "gpt-6.3-astra"],
            "gpt-6.3-astra",
        ),
        # Highest date stamp wins among dated snapshots.
        (
            "gpt-*-astra*",
            ["gpt-6.3-astra-2026-11-01", "gpt-6.3-astra-2026-12-15"],
            "gpt-6.3-astra-2026-12-15",
        ),
        # Higher version dated snapshot beats lower version undated alias.
        (
            "gpt-*-astra*",
            ["gpt-6.2-astra", "gpt-6.3-astra-2026-12-15"],
            "gpt-6.3-astra-2026-12-15",
        ),
        # Non-chat/media/specialized variants are excluded even if higher version.
        (
            "gpt-*-astra*",
            [
                "gpt-6.3-astra",
                "gpt-6.5-astra-audio",
                "gpt-6.5-astra-realtime",
                "gpt-6.5-astra-image",
                "gpt-6.5-astra-tts",
                "gpt-6.5-astra-transcribe",
                "gpt-6.5-astra-search",
                "gpt-6.5-astra-embedding",
                "gpt-6.5-astra-moderation",
            ],
            "gpt-6.3-astra",
        ),
        (
            "*",
            ["whisper-1", "dall-e-3", "sora-2", "omni-moderation-latest", "gpt-6-luna"],
            "gpt-6-luna",
        ),
        # Case-insensitive matching preserves exact candidate bytes.
        (
            "GPT-*-ASTRA",
            ["gpt-6.3-astra", "gpt-6.2-sol"],
            "gpt-6.3-astra",
        ),
        # Wildcard candidates in input are ignored.
        (
            "gpt-*-astra",
            ["gpt-*-astra", "gpt-6.3-astra"],
            "gpt-6.3-astra",
        ),
        # Unmatched returns None.
        (
            "gpt-*-nonexistent",
            ["gpt-6.3-astra", "gpt-6.2-sol"],
            None,
        ),
    ],
)
def test_resolve_model_pattern_ranking(
    pattern: str, candidates: list[str], expected: str | None
) -> None:
    assert resolve_model_pattern(pattern, candidates) == expected


# ---------------------------------------------------------------------------
# 2. family_tracks metadata, custom endpoint guard & request_reasoning_efforts
# ---------------------------------------------------------------------------


def test_direct_openai_static_family_tracks_and_reasoning_efforts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    provider = OpenAIProvider()
    info = provider.get_model_list_info()

    assert info["family_tracks"] == [
        {
            "id": "gpt-*-astra",
            "family": "astra",
            "display_name": "Latest Astra",
            "resolved_model": "gpt-6.3-astra",
            "source": "static",
        },
        {
            "id": "gpt-*-sol",
            "family": "sol",
            "display_name": "Latest Sol",
            "resolved_model": "gpt-6.2-sol",
            "source": "static",
        },
        {
            "id": "gpt-*-luna",
            "family": "luna",
            "display_name": "Latest Luna",
            "resolved_model": "gpt-6-luna",
            "source": "static",
        },
    ]
    # MODEL_SUPERSESSION is empty so all active gpt-6* versions remain selectable
    # alongside family_tracks ("Track latest") options.
    assert MODEL_SUPERSESSION == {}
    assert info["default_supersession"] == {}

    # request_reasoning_efforts includes track pattern keys matching resolved models
    # AND preserves all concrete keys.
    efforts = info["request_reasoning_efforts"]
    assert efforts["gpt-*-astra"] == efforts["gpt-6.3-astra"]
    assert efforts["gpt-*-astra"] == ["low", "medium", "high", "xhigh", "max"]
    assert efforts["gpt-*-sol"] == efforts["gpt-6.2-sol"]
    assert efforts["gpt-*-sol"] == ["low", "medium", "high", "xhigh", "max"]
    assert efforts["gpt-*-luna"] == efforts["gpt-6-luna"]
    assert efforts["gpt-*-luna"] == ["none", "low", "medium", "high", "xhigh", "max"]
    assert "gpt-5.5-pro" in efforts
    assert "gpt-6.2-astra" in efforts

    # Fresh detached snapshots: mutating returned metadata never mutates provider state.
    info["family_tracks"][0]["resolved_model"] = "mutated"
    info["family_tracks"].clear()
    info["request_reasoning_efforts"]["gpt-*-astra"].clear()
    fresh = provider.get_model_list_info()
    assert len(fresh["family_tracks"]) == 3
    assert fresh["family_tracks"][0]["resolved_model"] == "gpt-6.3-astra"
    assert fresh["request_reasoning_efforts"]["gpt-*-astra"] == [
        "low",
        "medium",
        "high",
        "xhigh",
        "max",
    ]
    # Zero client creation or network I/O.
    assert provider._client is None


@pytest.mark.parametrize(
    "base_url",
    [
        "http://localhost:8080/v1",
        "http://127.0.0.1:8000/v1",
        "https://litellm.example.invalid/v1",
        "https://my-resource.openai.azure.com/openai/v1",
    ],
)
def test_custom_endpoints_return_empty_family_tracks(base_url: str) -> None:
    provider = OpenAIProvider(api_key="test", config={"base_url": base_url})
    info = provider.get_model_list_info()
    assert info["family_tracks"] == []
    assert info["default_supersession"] == {}
    assert "gpt-*-astra" not in info["request_reasoning_efforts"]
    assert "gpt-*-sol" not in info["request_reasoning_efforts"]
    assert "gpt-*-luna" not in info["request_reasoning_efforts"]
    # Concrete keys still intact.
    assert "gpt-6.3-astra" in info["request_reasoning_efforts"]


def test_non_openai_subclass_returns_empty_family_tracks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    AzureLike = type("AzureLike", (OpenAIProvider,), {"name": "azure-openai"})
    provider = AzureLike(api_key="test")
    info = provider.get_model_list_info()
    assert info["family_tracks"] == []
    assert "gpt-*-astra" not in info["request_reasoning_efforts"]


@pytest.mark.asyncio
async def test_live_list_models_updates_family_tracks_and_excludes_shutdown(
    api_wire: _MockOpenAIWire,
) -> None:
    api_wire.model_responses.append(
        _models_payload(
            ("gpt-6.5-astra", {"shutdown_date": "2020-01-01"}),  # past shutdown -> excluded
            "gpt-6.4-astra",
            "gpt-6.3-astra",
            "gpt-6.4-astra-audio",  # non-chat -> excluded
            "gpt-6.5-astra-preview",  # preview -> outranked by stable 6.4
            "gpt-6-sol",
            # No Luna model in live catalog -> omitted from family_tracks!
        )
    )
    provider = api_wire.provider("gpt-6.2-sol")

    # Even with a narrow include filter, live active catalog records ALL active non-shutdown IDs.
    listed = await provider.list_models(filters={"include": ["gpt-6-sol"]})
    assert [m.id for m in listed] == ["gpt-6-sol"]

    info = provider.get_model_list_info()
    assert info["family_tracks"] == [
        {
            "id": "gpt-*-astra",
            "family": "astra",
            "display_name": "Latest Astra",
            "resolved_model": "gpt-6.4-astra",
            "source": "live",
        },
        {
            "id": "gpt-*-sol",
            "family": "sol",
            "display_name": "Latest Sol",
            "resolved_model": "gpt-6-sol",
            "source": "live",
        },
    ]
    # Only entries with non-empty resolved_model are emitted (Luna absent).
    assert all(
        isinstance(t["resolved_model"], str) and t["resolved_model"]
        for t in info["family_tracks"]
    )
    # request_reasoning_efforts tracks live resolved model policy.
    efforts = info["request_reasoning_efforts"]
    assert efforts["gpt-*-sol"] == ["none", "low", "medium", "high", "xhigh", "max"]
    assert "gpt-*-luna" not in efforts
    # Undocumented future model gpt-6.4-astra has no invented policy.
    assert "gpt-*-astra" not in efforts


@pytest.mark.asyncio
async def test_failed_list_models_clears_stale_live_snapshot(
    api_wire: _MockOpenAIWire,
) -> None:
    api_wire.model_responses.append(_models_payload("gpt-6.4-astra"))
    api_wire.model_responses.append(httpx.ConnectError("network down"))
    provider = api_wire.provider("gpt-6.2-sol")

    await provider.list_models()
    live_info = provider.get_model_list_info()
    assert live_info["family_tracks"] == [
        {
            "id": "gpt-*-astra",
            "family": "astra",
            "display_name": "Latest Astra",
            "resolved_model": "gpt-6.4-astra",
            "source": "live",
        }
    ]

    with pytest.raises(kernel_errors.LLMError):
        await provider.list_models()

    # Stale live snapshot is cleared -> cleanly back to static source.
    fallback_info = provider.get_model_list_info()
    assert all(t["source"] == "static" for t in fallback_info["family_tracks"])
    tracks_by_id = {t["id"]: t for t in fallback_info["family_tracks"]}
    assert tracks_by_id["gpt-*-astra"]["resolved_model"] == "gpt-6.3-astra"


@pytest.mark.asyncio
async def test_custom_endpoint_still_returns_empty_family_tracks_after_live_list_models(
    api_wire: _MockOpenAIWire,
) -> None:
    api_wire.model_responses.append(_models_payload("gpt-6.3-astra", "llama-3.3-70b"))
    provider = api_wire.provider(
        "llama-3.3-70b", base_url="http://localhost:8080/v1"
    )
    await provider.list_models(filters={})
    assert provider.get_model_list_info()["family_tracks"] == []


# ---------------------------------------------------------------------------
# 3. Capabilities, policy lookups & sync get_info()
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "pattern,expected_concrete",
    [
        ("gpt-*-astra", "gpt-6.3-astra"),
        ("gpt-*-sol", "gpt-6.2-sol"),
        ("gpt-*-luna", "gpt-6-luna"),
    ],
)
def test_sync_capabilities_policy_and_get_info(
    monkeypatch: pytest.MonkeyPatch, pattern: str, expected_concrete: str
) -> None:
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    # Low-level capability/policy lookups stay exact and never reinterpret
    # unresolved patterns through OpenAI's static catalog.
    assert get_capabilities(pattern).family == "unknown"
    assert get_request_policy(pattern).allowed_efforts is None

    # Provider-level resolution on direct OpenAI resolves patterns cleanly.
    provider = OpenAIProvider(config={"default_model": pattern})
    assert provider._resolve_model_sync(pattern) == expected_concrete
    assert get_capabilities(provider._resolve_model_sync(pattern)) == get_capabilities(
        expected_concrete
    )
    assert get_request_policy(
        provider._resolve_model_sync(pattern)
    ) == get_request_policy(expected_concrete)

    info = provider.get_info()
    assert info.defaults["model"] == expected_concrete
    assert info.defaults["context_window"] == 272_000
    assert info.defaults["max_output_tokens"] == 128_000
    assert provider._client is None

    long_provider = OpenAIProvider(
        config={"default_model": pattern, "enable_long_context": True}
    )
    assert long_provider.get_info().defaults["context_window"] == 922_000


def test_unmatched_pattern_capabilities_and_policy_stay_unknown() -> None:
    assert get_capabilities("gpt-*-nonexistent").family == "unknown"
    assert get_capabilities("gpt-5.*").family == "unknown"
    assert get_request_policy("gpt-*-nonexistent").allowed_efforts is None


# ---------------------------------------------------------------------------
# 4. mount() pinning (online, offline fallback, concrete zero-overhead, unmatched)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_mount_pins_glob_default_model_from_live_catalog(
    api_wire: _MockOpenAIWire,
) -> None:
    api_wire.model_responses.append(
        _models_payload("gpt-6.3-astra", "gpt-6.4-astra", "gpt-6.2-sol")
    )
    coordinator = _FakeCoordinator()
    cleanup = await mount(
        coordinator,
        config={
            "api_key": "test-key",
            "default_model": "gpt-*-astra",
            "use_streaming": False,
            "max_retries": 0,
        },
    )
    assert cleanup is not None
    try:
        provider: OpenAIProvider = coordinator.mounted["providers"]["openai"]
        assert provider.default_model == "gpt-6.4-astra"
        assert provider._configured_default_model == "gpt-*-astra"
        assert provider.get_info().defaults["model"] == "gpt-6.4-astra"
        assert len(api_wire.model_requests) == 1

        # Subsequent completions reuse the pinned concrete model with ZERO extra /models calls.
        await provider.complete(_request())
        await provider.complete(_request())
        assert [req["model"] for req in api_wire.response_requests] == [
            "gpt-6.4-astra",
            "gpt-6.4-astra",
        ]
        assert len(api_wire.model_requests) == 1
    finally:
        await cleanup()


@pytest.mark.asyncio
async def test_mount_offline_falls_back_to_static_and_pins(
    api_wire: _MockOpenAIWire,
) -> None:
    api_wire.model_responses.append(httpx.ConnectError("offline"))
    coordinator = _FakeCoordinator()
    cleanup = await mount(
        coordinator,
        config={
            "api_key": "test-key",
            "default_model": "gpt-*-astra",
            "use_streaming": False,
            "max_retries": 0,
        },
    )
    assert cleanup is not None
    try:
        provider: OpenAIProvider = coordinator.mounted["providers"]["openai"]
        assert provider.default_model == "gpt-6.3-astra"
        assert provider.get_info().defaults["model"] == "gpt-6.3-astra"
        assert len(api_wire.model_requests) == 1

        await provider.complete(_request())
        assert [req["model"] for req in api_wire.response_requests] == ["gpt-6.3-astra"]
        assert len(api_wire.model_requests) == 1
    finally:
        await cleanup()


@pytest.mark.asyncio
async def test_mount_concrete_model_makes_zero_discovery_calls(
    api_wire: _MockOpenAIWire,
) -> None:
    coordinator = _FakeCoordinator()
    cleanup = await mount(
        coordinator,
        config={
            "api_key": "test-key",
            "default_model": "gpt-6.2-sol",
            "use_streaming": False,
            "max_retries": 0,
        },
    )
    assert cleanup is not None
    try:
        provider: OpenAIProvider = coordinator.mounted["providers"]["openai"]
        assert provider.default_model == "gpt-6.2-sol"
        assert len(api_wire.model_requests) == 0

        await provider.complete(_request())
        assert [req["model"] for req in api_wire.response_requests] == ["gpt-6.2-sol"]
        assert len(api_wire.model_requests) == 0
    finally:
        await cleanup()


@pytest.mark.asyncio
async def test_mount_unmatched_glob_succeeds_then_fails_closed_on_complete(
    api_wire: _MockOpenAIWire,
) -> None:
    api_wire.model_responses.append(_models_payload("gpt-6.3-astra"))
    coordinator = _FakeCoordinator()
    cleanup = await mount(
        coordinator,
        config={
            "api_key": "test-key",
            "default_model": "gpt-*-nonexistent",
            "use_streaming": False,
            "max_retries": 0,
        },
    )
    assert cleanup is not None
    try:
        provider: OpenAIProvider = coordinator.mounted["providers"]["openai"]
        assert provider.default_model == "gpt-*-nonexistent"
        with pytest.raises(kernel_errors.InvalidRequestError) as exc_info:
            await provider.complete(_request())
        assert exc_info.value.retryable is False
        assert exc_info.value.status_code == 400
        assert api_wire.response_requests == []
        assert api_wire.count_requests == []
    finally:
        await cleanup()


# ---------------------------------------------------------------------------
# 5. Lazy resolution on complete(), session pinning, count paths & fail-closed
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_lazy_resolution_on_complete_pins_for_session_lifetime(
    api_wire: _MockOpenAIWire,
) -> None:
    api_wire.model_responses.append(_models_payload("gpt-6.4-astra", "gpt-6.3-astra"))
    api_wire.model_responses.append(_models_payload("gpt-6.5-astra", "gpt-6.4-astra"))
    provider = api_wire.provider("gpt-*-astra")

    await provider.complete(_request())
    await provider.complete(_request())
    assert [req["model"] for req in api_wire.response_requests] == [
        "gpt-6.4-astra",
        "gpt-6.4-astra",
    ]
    assert len(api_wire.model_requests) == 1

    # Later live list_models() updates family_tracks for UI pickers, while the
    # active session stays pinned to gpt-6.4-astra for prompt-cache stability.
    await provider.list_models()
    tracks_by_id = {t["id"]: t for t in provider.get_model_list_info()["family_tracks"]}
    assert tracks_by_id["gpt-*-astra"]["resolved_model"] == "gpt-6.5-astra"

    await provider.complete(_request())
    assert api_wire.response_requests[-1]["model"] == "gpt-6.4-astra"


@pytest.mark.asyncio
async def test_per_request_glob_override_and_extra_request_params_resolve(
    api_wire: _MockOpenAIWire,
) -> None:
    api_wire.model_responses.append(
        _models_payload("gpt-6.4-astra", "gpt-6.2-sol", "gpt-6-luna")
    )
    provider = api_wire.provider("gpt-6.2-sol")

    await provider.complete(_request(), model="gpt-*-luna")
    await provider.complete(_request(model="gpt-*-astra"))
    assert [req["model"] for req in api_wire.response_requests] == [
        "gpt-6-luna",
        "gpt-6.4-astra",
    ]
    assert len(api_wire.model_requests) == 1

    # extra_request_params and extra_body model glob overrides also resolve.
    extra_provider = api_wire.provider(
        "gpt-6.2-sol",
        extra_request_params={"extra_body": {"model": "gpt-*-astra"}},
    )
    api_wire.model_responses.append(_models_payload("gpt-6.4-astra"))
    await extra_provider.complete(_request())
    assert api_wire.response_requests[-1]["model"] == "gpt-6.4-astra"


@pytest.mark.asyncio
async def test_fail_closed_when_live_discovery_has_no_match_for_pattern(
    api_wire: _MockOpenAIWire,
) -> None:
    # Live catalog succeeds but contains NO Astra model -> must NOT fabricate static gpt-6.3-astra.
    api_wire.model_responses.append(_models_payload("gpt-6.2-sol"))
    provider = api_wire.provider("gpt-*-astra")

    with pytest.raises(kernel_errors.InvalidRequestError) as exc_info:
        await provider.complete(_request())
    assert exc_info.value.retryable is False
    assert exc_info.value.status_code == 400
    assert api_wire.response_requests == []
    assert api_wire.count_requests == []


@pytest.mark.asyncio
async def test_fail_closed_when_custom_endpoint_offline_with_glob_pattern(
    api_wire: _MockOpenAIWire,
) -> None:
    api_wire.model_responses.append(httpx.ConnectError("offline"))
    provider = api_wire.provider(
        "gpt-*-astra", base_url="http://localhost:8080/v1"
    )
    with pytest.raises(kernel_errors.InvalidRequestError) as exc_info:
        await provider.complete(_request())
    assert exc_info.value.retryable is False
    assert api_wire.response_requests == []


@pytest.mark.asyncio
async def test_custom_endpoint_resolves_server_models_via_live_discovery(
    api_wire: _MockOpenAIWire,
) -> None:
    api_wire.model_responses.append(_models_payload("llama-3.1-8b", "llama-3.3-8b"))
    provider = api_wire.provider("llama-*", base_url="http://localhost:8080/v1")
    await provider.complete(_request())
    assert api_wire.response_requests[-1]["model"] == "llama-3.3-8b"
    # Still never emits OpenAI family_tracks.
    assert provider.get_model_list_info()["family_tracks"] == []


@pytest.mark.asyncio
async def test_request_budget_and_native_count_resolve_and_fail_closed(
    api_wire: _MockOpenAIWire,
) -> None:
    api_wire.model_responses.append(_models_payload("gpt-6.4-astra", "gpt-6.2-sol"))
    provider = api_wire.provider("gpt-*-astra")

    decision = provider.request_budget(_request(), context_estimate=100)
    assert asyncio.iscoroutine(decision)
    budget = await decision
    assert budget is not None
    assert api_wire.count_requests[-1]["model"] == "gpt-6.4-astra"

    # Unmatched pattern fails closed on request_budget() without calling count API.
    before_counts = len(api_wire.count_requests)
    bad_decision = provider.request_budget(
        _request(), context_estimate=100, model="gpt-*-nonexistent"
    )
    assert asyncio.iscoroutine(bad_decision)
    with pytest.raises(kernel_errors.InvalidRequestError) as exc_info:
        await bad_decision
    assert exc_info.value.retryable is False
    assert len(api_wire.count_requests) == before_counts

    # Direct _native_input_token_count() also fails closed on unmatched pattern.
    with pytest.raises(kernel_errors.InvalidRequestError) as count_exc:
        await provider._native_input_token_count(
            {"model": "gpt-*-nonexistent", "input": []}
        )
    assert count_exc.value.retryable is False
    assert len(api_wire.count_requests) == before_counts


@pytest.mark.asyncio
async def test_concrete_model_complete_and_budget_make_zero_models_calls(
    api_wire: _MockOpenAIWire,
) -> None:
    provider = api_wire.provider("gpt-6.3-astra")
    decision = provider.request_budget(_request(), context_estimate=50)
    assert asyncio.iscoroutine(decision)
    await decision
    await provider.complete(_request())

    assert api_wire.model_requests == []
    assert [req["model"] for req in api_wire.count_requests] == [
        "gpt-6.3-astra",
        "gpt-6.3-astra",
    ]
    assert [req["model"] for req in api_wire.response_requests] == ["gpt-6.3-astra"]


@pytest.mark.asyncio
async def test_cancellation_during_discovery_allows_clean_retry(
    api_wire: _MockOpenAIWire,
) -> None:
    started = asyncio.Event()
    release = asyncio.Event()
    calls = 0

    async def hook(_request: httpx.Request) -> httpx.Response | None:
        nonlocal calls
        calls += 1
        if calls == 1:
            started.set()
            await release.wait()
        return None

    api_wire._model_hook = hook
    api_wire.model_responses.append(_models_payload("gpt-6.4-astra"))
    provider = api_wire.provider("gpt-*-astra")

    task = asyncio.create_task(provider.complete(_request()))
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    # Discovery was cancelled, NOT failed — next call retries discovery cleanly.
    assert provider._pattern_discovery_attempted is False
    await provider.complete(_request())
    assert api_wire.response_requests[-1]["model"] == "gpt-6.4-astra"


@pytest.mark.asyncio
async def test_single_attempt_rejects_glob_pattern(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    provider = OpenAIProvider(api_key="test-key")
    req = ChatRequest(
        messages=[Message(role="user", content="ping")],
        model="gpt-*-astra",
        reasoning_effort="medium",
        max_output_tokens=16,
        timeout=5.0,
        stream=False,
    )
    with pytest.raises(SingleAttemptError) as exc_info:
        await provider.complete(req, single_attempt=True)
    assert exc_info.value.reason == "invalid_request"


@pytest.mark.asyncio
async def test_direct_create_response_belt_and_suspenders_blocks_wildcard(
    api_wire: _MockOpenAIWire,
) -> None:
    provider = api_wire.provider("gpt-6.3-astra")
    with pytest.raises(kernel_errors.InvalidRequestError) as exc_info:
        await provider._create_response({"model": "gpt-*-astra", "input": []})
    assert exc_info.value.retryable is False
    assert api_wire.response_requests == []


@pytest.mark.asyncio
async def test_list_models_monkeypatch_fallback_populates_live_discovery(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from amplifier_core import ModelInfo

    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    provider = OpenAIProvider(api_key="test-key", config={"default_model": "gpt-*-astra"})
    provider.list_models = AsyncMock(  # type: ignore[method-assign]
        return_value=[
            ModelInfo(
                id="gpt-6.4-astra",
                display_name="GPT 6.4 Astra",
                context_window=1_050_000,
                max_output_tokens=128_000,
                capabilities=["tools", "reasoning"],
                defaults={},
            )
        ]
    )
    resolved = await provider._resolve_model_pattern_async("gpt-*-astra")
    assert resolved == "gpt-6.4-astra"
    provider.list_models.assert_awaited_once()


@pytest.mark.asyncio
async def test_compaction_helpers_resolve_glob_patterns(
    api_wire: _MockOpenAIWire,
) -> None:
    from amplifier_module_provider_openai.compaction import compacted_message

    api_wire.model_responses.append(_models_payload("gpt-6.3-astra", "gpt-6.2-sol"))
    provider = api_wire.provider("gpt-*-astra")
    assert provider.supports_native_compaction(model="gpt-*-astra") is True

    scope = provider._standalone_compaction_scope()
    assert scope is not None
    checkpoint = compacted_message(
        "gpt-6.3-astra",
        [{"type": "compaction", "encrypted_content": "enc_1"}],
        scope=scope,
    )
    assert provider.validate_compacted_context(checkpoint, model="gpt-*-astra") is True

    # Unmatched pattern fails closed on compact_context() without calling compact API.
    with pytest.raises(kernel_errors.InvalidRequestError) as exc_info:
        await provider.compact_context(_request(model="gpt-*-nonexistent"))
    assert exc_info.value.retryable is False


@pytest.mark.asyncio
async def test_native_provider_resolves_glob_and_fails_closed(
    api_wire: _MockOpenAIWire,
) -> None:
    from amplifier_module_provider_openai.native import NativeResponsesProvider

    api_wire.model_responses.append(_models_payload("gpt-6.3-astra", "gpt-6.2-sol"))
    base = api_wire.provider("gpt-*-astra")
    native = NativeResponsesProvider.wrap(base, owner_getter=lambda: None)

    # Owner is None -> falls back to HTTP super().complete(), after resolving glob once.
    await native.complete(_request())
    assert api_wire.response_requests[-1]["model"] == "gpt-6.3-astra"

    # Unmatched glob fails closed cleanly on both complete() and request_budget().
    with pytest.raises(kernel_errors.InvalidRequestError) as exc_info:
        await native.complete(_request(model="gpt-*-nonexistent"))
    assert exc_info.value.retryable is False

    with pytest.raises(kernel_errors.InvalidRequestError) as budget_exc:
        await native.request_budget(_request(model="gpt-*-nonexistent"), context_estimate=100)
    assert budget_exc.value.retryable is False


# ---------------------------------------------------------------------------
# 6. Regression coverage from PR #173 review findings
# ---------------------------------------------------------------------------


class _FakeNativeSocket:
    def __init__(self) -> None:
        self.events: asyncio.Queue[Any] = asyncio.Queue()
        self.sent: list[dict[str, Any]] = []
        self.sent_event = asyncio.Event()

    async def send(self, value: str) -> None:
        self.sent.append(json.loads(value))
        self.sent_event.set()

    async def recv(self) -> str:
        return json.dumps(await self.events.get())

    async def close(self) -> None:
        return None


class _FakeNativeOwner:
    def __init__(self) -> None:
        from types import SimpleNamespace

        self.config: dict[str, Any] = {}
        self.pending: deque[Any] = deque()
        self.context = SimpleNamespace(
            get_messages=self._get_messages,
            add_message=self._add_message,
        )
        self.runtime = SimpleNamespace(emit=self._emit)

    async def _get_messages(self) -> list[Any]:
        return []

    async def _add_message(self, _message: Any) -> None:
        return None

    async def _emit(self, _kind: str, **_data: Any) -> None:
        return None

    def native_job(self, _identity: str) -> None:
        return None


@pytest.mark.asyncio
async def test_native_provider_concurrent_complete_with_uncached_pattern_rejects_second_and_shares_discovery(
    api_wire: _MockOpenAIWire,
) -> None:
    from amplifier_module_provider_openai.native import NativeResponsesProvider

    catalog_entered = asyncio.Event()
    release_catalog = asyncio.Event()

    async def delayed_models(_request: httpx.Request) -> httpx.Response | None:
        catalog_entered.set()
        await release_catalog.wait()
        return None

    api_wire._model_hook = delayed_models
    api_wire.model_responses.append(_models_payload("gpt-6.3-astra", "gpt-6.2-sol"))

    owner = _FakeNativeOwner()
    socket = _FakeNativeSocket()
    base = api_wire.provider("gpt-*-astra", use_streaming=True)
    native = NativeResponsesProvider.wrap(base, owner_getter=lambda: owner)
    native.socket = socket

    # Discovery state object is shared cleanly between wrapped base and native provider.
    assert native._pattern_discovery is base._pattern_discovery

    first_task = asyncio.create_task(native.complete(_request("first")))
    await catalog_entered.wait()
    # Second concurrent completion enters while the first is awaiting /models.
    second_task = asyncio.create_task(native.complete(_request("second")))
    await asyncio.sleep(0)

    # Release /models; first task claims ownership and yields waiting on socket recv.
    release_catalog.set()
    await socket.sent_event.wait()

    # Second generation must be rejected cleanly without overwriting active owner.
    with pytest.raises(kernel_errors.LLMError, match="already owns a generation") as exc_info:
        await second_task
    assert exc_info.value.retryable is False
    assert native.owner is owner
    assert len(socket.sent) == 1
    assert socket.sent[0]["model"] == "gpt-6.3-astra"

    # Complete the first generation cleanly.
    socket.events.put_nowait(
        {"type": "response.created", "response": {"id": "resp_native_1"}}
    )
    socket.events.put_nowait(
        {
            "type": "response.completed",
            "response": {
                "id": "resp_native_1",
                "model": "gpt-6.3-astra",
                "output": [
                    {
                        "id": "msg_native_1",
                        "type": "message",
                        "status": "completed",
                        "role": "assistant",
                        "content": [
                            {"type": "output_text", "text": "native-ok", "annotations": []}
                        ],
                    }
                ],
                "usage": {"input_tokens": 5, "output_tokens": 3, "total_tokens": 8},
            },
        }
    )
    first_response = await first_task
    assert first_response.content[0].text == "native-ok"
    assert len(api_wire.model_requests) == 1
    # Discovery flags updated on native are immediately visible on the wrapped base provider.
    assert base._active_models_discovered is True
    assert base._pattern_discovery_attempted is True
    assert base._resolved_model_patterns["gpt-*-astra"] == "gpt-6.3-astra"


@pytest.mark.asyncio
async def test_request_budget_unpinned_glob_on_custom_endpoint_before_discovery(
    api_wire: _MockOpenAIWire,
) -> None:
    # 1. llama-* -> llama-3.3-8b on a custom endpoint before discovery.
    api_wire.model_responses.append(_models_payload("llama-3.1-8b", "llama-3.3-8b"))
    llama_provider = api_wire.provider("llama-*", base_url="http://localhost:8080/v1")
    assert llama_provider._provider_count_available() is False

    decision = llama_provider.request_budget(_request(), context_estimate=100)
    assert asyncio.iscoroutine(decision)
    budget = await decision
    assert budget is not None
    assert llama_provider._resolved_model_patterns["llama-*"] == "llama-3.3-8b"
    assert len(api_wire.model_requests) == 1

    # Once pinned, custom-endpoint budgeting stays synchronous with zero extra /models calls.
    second_budget = llama_provider.request_budget(_request(), context_estimate=100)
    assert not asyncio.iscoroutine(second_budget)
    assert isinstance(second_budget, dict)
    assert len(api_wire.model_requests) == 1

    # 2. gpt-*-astra -> gpt-7-astra on a custom endpoint before discovery.
    api_wire.model_responses.append(_models_payload("gpt-6.3-astra", "gpt-7-astra"))
    astra_custom = api_wire.provider("gpt-*-astra", base_url="http://localhost:8080/v1")
    astra_decision = astra_custom.request_budget(_request(), context_estimate=100)
    assert asyncio.iscoroutine(astra_decision)
    astra_budget = await astra_decision
    assert astra_budget is not None
    assert astra_custom._resolved_model_patterns["gpt-*-astra"] == "gpt-7-astra"

    # 3. Concrete model on custom endpoint remains synchronous with zero /models calls.
    concrete_custom = api_wire.provider("llama-3.3-8b", base_url="http://localhost:8080/v1")
    before_models = len(api_wire.model_requests)
    concrete_budget = concrete_custom.request_budget(_request(), context_estimate=100)
    assert not asyncio.iscoroutine(concrete_budget)
    assert isinstance(concrete_budget, dict)
    assert len(api_wire.model_requests) == before_models


@pytest.mark.asyncio
async def test_custom_endpoint_preserves_literal_bracket_model_id_and_media_keywords(
    api_wire: _MockOpenAIWire,
) -> None:
    catalog = _models_payload(
        "claude-opus-4-6[1m]",
        "qwen2-audio-7b",
        "llava-image-13b",
        "llama-3.3-70b-instruct",
    )
    api_wire.model_responses.append(catalog)
    provider = api_wire.provider(
        "claude-opus-4-6[1m]", base_url="https://gateway.example.invalid/v1"
    )

    # Literal model ID containing '[' succeeds verbatim in request_budget() and complete().
    budget_awaitable = provider.request_budget(_request(), context_estimate=50)
    assert asyncio.iscoroutine(budget_awaitable)
    budget = await budget_awaitable
    assert isinstance(budget, dict)

    await provider.complete(_request())
    assert api_wire.response_requests[-1]["model"] == "claude-opus-4-6[1m]"

    # Custom endpoint does NOT apply OpenAI's non-chat keyword filter.
    await provider.complete(_request(model="qwen2-*"))
    await provider.complete(_request(model="llava-*"))
    await provider.complete(_request(model="llama-*"))
    assert [req["model"] for req in api_wire.response_requests[-3:]] == [
        "qwen2-audio-7b",
        "llava-image-13b",
        "llama-3.3-70b-instruct",
    ]
    assert len(api_wire.model_requests) == 1

    # Also succeeds via mount() with literal '[' model ID as default_model.
    api_wire.model_responses.append(catalog)
    coordinator = _FakeCoordinator()
    cleanup = await mount(
        coordinator,
        config={
            "api_key": "test-key",
            "base_url": "https://gateway.example.invalid/v1",
            "default_model": "claude-opus-4-6[1m]",
            "use_streaming": False,
            "max_retries": 0,
        },
    )
    assert cleanup is not None
    try:
        mounted: OpenAIProvider = coordinator.mounted["providers"]["openai"]
        assert mounted.default_model == "claude-opus-4-6[1m]"
        await mounted.complete(_request())
        assert api_wire.response_requests[-1]["model"] == "claude-opus-4-6[1m]"
    finally:
        await cleanup()


@pytest.mark.asyncio
async def test_custom_endpoint_and_empty_live_catalog_do_not_fabricate_astra_capabilities(
    api_wire: _MockOpenAIWire,
) -> None:
    # 1. Custom endpoint with unresolved gpt-*-astra must NOT report Astra's 272k/128k limits.
    custom = api_wire.provider(
        "gpt-*-astra",
        base_url="http://localhost:8080/v1",
        enable_long_context=True,
    )
    custom_info = custom.get_info()
    assert custom_info.defaults["model"] == "gpt-*-astra"
    assert custom_info.defaults["context_window"] == 200_000
    assert custom_info.defaults["max_output_tokens"] == 16_384
    assert get_capabilities(custom._resolve_model_sync("gpt-*-astra")).family == "unknown"
    assert get_request_policy(custom._resolve_model_sync("gpt-*-astra")).allowed_efforts is None

    # 2. Direct OpenAI with explicitly empty live catalog must NOT fabricate Astra's 272k/922k limits.
    api_wire.model_responses.append(_models_payload())
    direct = api_wire.provider("gpt-*-astra", enable_long_context=True)
    listed = await direct.list_models()
    assert listed == []
    direct_info = direct.get_info()
    assert direct_info.defaults["model"] == "gpt-*-astra"
    assert direct_info.defaults["context_window"] == 200_000
    assert direct_info.defaults["context_window"] not in (272_000, 922_000)
    assert get_capabilities(direct._resolve_model_sync("gpt-*-astra")).family == "unknown"
    assert get_request_policy(direct._resolve_model_sync("gpt-*-astra")).allowed_efforts is None


@pytest.mark.asyncio
async def test_custom_endpoint_transient_discovery_failure_is_not_latched(
    api_wire: _MockOpenAIWire,
) -> None:
    api_wire.model_responses.append(httpx.ConnectError("server starting"))
    api_wire.model_responses.append(_models_payload("llama-3.1-8b", "llama-3.3-8b"))

    provider = api_wire.provider("llama-*", base_url="http://localhost:8080/v1")

    with pytest.raises(kernel_errors.InvalidRequestError) as exc_info:
        await provider.complete(_request())
    assert exc_info.value.retryable is False
    assert provider._pattern_discovery_attempted is False
    assert len(api_wire.model_requests) == 1

    # Subsequent call retries /models and succeeds once the custom server is up.
    await provider.complete(_request())
    assert api_wire.response_requests[-1]["model"] == "llama-3.3-8b"
    assert len(api_wire.model_requests) == 2

    # Pinned after success -> no further /models requests.
    await provider.complete(_request())
    assert len(api_wire.model_requests) == 2


@pytest.mark.asyncio
async def test_direct_openai_excludes_completion_only_models_and_preserves_deep_research(
    api_wire: _MockOpenAIWire,
) -> None:
    assert (
        resolve_model_pattern(
            "gpt-*",
            ["gpt-3.5-turbo-instruct", "gpt-6.2-sol"],
        )
        == "gpt-6.2-sol"
    )
    assert (
        resolve_model_pattern(
            "*",
            ["gpt-3.5-turbo-instruct", "davinci-002", "babbage-002", "o3-deep-research"],
        )
        == "o3-deep-research"
    )
    assert (
        resolve_model_pattern("o4-*", ["o4-mini-deep-research"])
        == "o4-mini-deep-research"
    )

    api_wire.model_responses.append(
        _models_payload(
            "gpt-3.5-turbo-instruct",
            "davinci-002",
            "babbage-002",
            "o3-deep-research",
            "o4-mini-deep-research",
        )
    )
    provider = api_wire.provider("gpt-3.5-*")
    with pytest.raises(kernel_errors.InvalidRequestError) as exc_info:
        await provider.complete(_request())
    assert exc_info.value.retryable is False
    assert api_wire.response_requests == []


@pytest.mark.asyncio
async def test_empty_live_catalog_inference_fails_closed(
    api_wire: _MockOpenAIWire,
) -> None:
    api_wire.model_responses.append(_models_payload())
    provider = api_wire.provider("gpt-*-astra")

    with pytest.raises(kernel_errors.InvalidRequestError) as exc_info:
        await provider.complete(_request())
    assert exc_info.value.retryable is False
    assert exc_info.value.status_code == 400
    assert api_wire.response_requests == []
    assert api_wire.count_requests == []


@pytest.mark.asyncio
async def test_top_level_extra_request_params_model_glob_resolves(
    api_wire: _MockOpenAIWire,
) -> None:
    api_wire.model_responses.append(_models_payload("gpt-6.4-astra", "gpt-6.2-sol"))
    provider = api_wire.provider(
        "gpt-6.2-sol",
        extra_request_params={"model": "gpt-*-astra"},
    )

    budget_awaitable = provider.request_budget(_request(), context_estimate=50)
    assert asyncio.iscoroutine(budget_awaitable)
    budget = await budget_awaitable
    assert budget is not None
    assert api_wire.count_requests[-1]["model"] == "gpt-6.4-astra"

    await provider.complete(_request())
    assert api_wire.response_requests[-1]["model"] == "gpt-6.4-astra"
    assert len(api_wire.model_requests) == 1


@pytest.mark.asyncio
async def test_concurrent_first_resolution_shares_single_models_call(
    api_wire: _MockOpenAIWire,
) -> None:
    entered = asyncio.Event()
    release = asyncio.Event()

    async def slow_models(_request: httpx.Request) -> httpx.Response | None:
        entered.set()
        await release.wait()
        return None

    api_wire._model_hook = slow_models
    api_wire.model_responses.append(_models_payload("gpt-6.4-astra", "gpt-6.3-astra"))
    provider = api_wire.provider("gpt-*-astra")

    t1 = asyncio.create_task(provider.complete(_request("one")))
    await entered.wait()
    t2 = asyncio.create_task(provider.complete(_request("two")))
    await asyncio.sleep(0)
    release.set()

    await asyncio.gather(t1, t2)
    assert len(api_wire.model_requests) == 1
    assert [req["model"] for req in api_wire.response_requests] == [
        "gpt-6.4-astra",
        "gpt-6.4-astra",
    ]


@pytest.mark.asyncio
async def test_streaming_complete_with_glob_pattern_succeeds(
    api_wire: _MockOpenAIWire,
) -> None:
    api_wire.model_responses.append(_models_payload("gpt-6.4-astra", "gpt-6.2-sol"))
    provider = api_wire.provider("gpt-*-astra", use_streaming=True)

    response = await provider.complete(_request("stream please"))
    assert response.content[0].text == "ok"
    assert api_wire.response_requests[-1]["model"] == "gpt-6.4-astra"
    assert api_wire.response_requests[-1]["stream"] is True


@pytest.mark.asyncio
async def test_compact_context_with_glob_pattern_dispatches_resolved_model(
    api_wire: _MockOpenAIWire,
) -> None:
    api_wire.model_responses.append(_models_payload("gpt-6.3-astra", "gpt-6.2-sol"))
    provider = api_wire.provider("gpt-*-astra")

    result = await provider.compact_context(_request("compact this", model="gpt-*-astra"))
    assert result["kind"] == "native"
    assert len(api_wire.compact_requests) == 1
    assert api_wire.compact_requests[0]["model"] == "gpt-6.3-astra"
    assert len(api_wire.model_requests) == 1


@pytest.mark.asyncio
async def test_media_request_budget_then_complete_with_per_request_glob_preserves_binding() -> None:
    """Budgeting then completing a marked media request with request_options={'model': 'gpt-*-sol'} succeeds."""
    import inspect

    from tests.test_media_request_seams import fixture as media_fixture
    from tests.test_media_request_seams import request as media_request

    private = media_request(marked=True)

    provider, cap, wires, _ = media_fixture(
        private,
        default_model="gpt-6.3-astra",
    )
    # Seed live active catalog directly to exercise real media_fixture transport (POST-only).
    provider._pattern_discovery.active_models = ("gpt-6.1-sol", "gpt-6.3-astra")
    provider._pattern_discovery.discovered = True
    provider._pattern_discovery.attempted = True
    opts = {"model": "gpt-*-sol"}
    budget_maybe = provider.request_budget(private, context_estimate=100, request_options=opts)
    budget = await budget_maybe if inspect.isawaitable(budget_maybe) else budget_maybe
    assert budget is not None
    assert budget["estimated_input_tokens"] == 12

    response = await provider.complete(private, request_options=opts)
    assert response.content[0].text == "OK"
    assert len(cap.calls) >= 2
    assert all(call_opts == {"model": "gpt-*-sol"} for _, _, call_opts in cap.calls)
    # Verify both count and send targeted the concrete resolved model.
    count_bodies = [body for path, body, _ in wires if path.endswith("input_tokens")]
    send_bodies = [body for path, body, _ in wires if path.endswith("/responses")]
    assert count_bodies and count_bodies[-1]["model"] == "gpt-6.1-sol"
    assert send_bodies and send_bodies[-1]["model"] == "gpt-6.1-sol"
