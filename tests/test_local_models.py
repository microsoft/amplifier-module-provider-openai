"""Tests for local/custom OpenAI-compatible Responses endpoints (e.g. llama.cpp)."""

import json
import math
from types import SimpleNamespace

import httpx
import openai
import pytest
from amplifier_core.message_models import ChatRequest, ImageBlock, Message, TextBlock, ToolSpec

from amplifier_module_provider_openai import OpenAIProvider, _is_context_overflow
from amplifier_module_provider_openai._chat_images import UNAVAILABLE

LOCAL_ENDPOINT = "http://127.0.0.1:8000/v1/"
SAMPLE_IMAGE_B64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="


def _llamacpp_models_payload():
    return {
        "object": "list",
        "data": [
            {
                "id": "Qwen4-35B-A3B",
                "object": "model",
                "owned_by": "llamacpp",
                "architecture": {
                    "input_modalities": ["text", "image", "video"],
                    "output_modalities": ["text"],
                },
                "meta": {"n_ctx": 131072, "n_ctx_train": 1048576},
            }
        ],
    }


def _response_payload(model="Qwen4-35B-A3B", input_tokens=28191, output_tokens=346):
    return {
        "id": "resp-local",
        "object": "response",
        "created_at": 1,
        "model": model,
        "status": "completed",
        "output": [
            {
                "type": "message",
                "id": "msg-local",
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": "OK", "annotations": []}],
            }
        ],
        "usage": {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": input_tokens + output_tokens,
        },
    }


@pytest.mark.asyncio
async def test_local_endpoint_discovers_non_gpt6_models_and_parses_llamacpp_metadata():
    wire = []

    def handler(request):
        wire.append((request.method, request.url.path, json.loads(request.content) if request.content else None))
        if request.method == "GET" and request.url.path.endswith("/models"):
            return httpx.Response(200, json=_llamacpp_models_payload())
        return httpx.Response(200, json=_response_payload())

    sdk = openai.AsyncOpenAI(
        api_key="local-key",
        base_url=LOCAL_ENDPOINT,
        max_retries=0,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler), trust_env=False),
    )
    provider = OpenAIProvider(
        client=sdk,
        config={
            "base_url": LOCAL_ENDPOINT,
            "default_model": "Qwen4-35B-A3B",
            "use_streaming": False,
            "max_retries": 0,
        },
    )
    try:
        # Local loopback endpoints default to unfiltered "*" instead of OpenAI's "gpt-6*"
        assert provider.get_model_list_info()["default_filters"]["include"] == ["*"]

        models = await provider.list_models()
        assert [m.id for m in models] == ["Qwen4-35B-A3B"]
        assert models[0].context_window == 131072
        assert models[0].max_output_tokens == 0
        assert "vision" in models[0].capabilities

        # get_info() uses discovered n_ctx and bounded output reserve (not 200k / 128k)
        info = provider.get_info()
        assert info.defaults["context_window"] == 131072
        assert info.defaults["max_output_tokens"] == 16384

        # Request budget reflects real 131,072 window minus 16,384 output minus 4,096 margin = 110,592
        req = ChatRequest(
            messages=[
                Message(
                    role="user",
                    content=[
                        TextBlock(text="What is in this screenshot?"),
                        ImageBlock(
                            source={
                                "type": "base64",
                                "media_type": "image/png",
                                "data": SAMPLE_IMAGE_B64,
                            }
                        ),
                    ],
                )
            ]
        )
        await provider.complete(req)
        post_calls = [body for method, path, body in wire if method == "POST" and path.endswith("/responses")]
        assert len(post_calls) == 1
        sent = post_calls[0]
        # Multimodal images pass through when endpoint advertised vision
        user_blocks = sent["input"][0]["content"]
        assert any(b.get("type") == "input_image" for b in user_blocks)
        assert UNAVAILABLE not in json.dumps(user_blocks)
        # Non-standard endpoint does not send OpenAI-proprietary prompt_cache_retention by default
        assert "prompt_cache_retention" not in sent
        # Non-standard unknown model does not reserve 128,000 output tokens by default
        assert sent["max_output_tokens"] == 16384
    finally:
        await sdk.close()


@pytest.mark.asyncio
async def test_custom_endpoint_without_vision_evidence_still_omits_images_unless_configured():
    wire = []

    def handler(request):
        wire.append(json.loads(request.content))
        return httpx.Response(200, json=_response_payload())

    sdk = openai.AsyncOpenAI(
        api_key="local-key",
        base_url=LOCAL_ENDPOINT,
        max_retries=0,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler), trust_env=False),
    )
    img_req = ChatRequest(
        messages=[
            Message(
                role="user",
                content=[
                    ImageBlock(
                        source={
                            "type": "base64",
                            "media_type": "image/png",
                            "data": SAMPLE_IMAGE_B64,
                        }
                    )
                ],
            )
        ]
    )
    try:
        # Without endpoint discovery or supports_vision config, images are not guessed
        p_default = OpenAIProvider(
            client=sdk,
            config={
                "base_url": LOCAL_ENDPOINT,
                "default_model": "Qwen4-35B-A3B",
                "use_streaming": False,
                "max_retries": 0,
            },
        )
        await p_default.complete(img_req)
        assert wire[-1]["input"][0]["content"] == [{"type": "input_text", "text": UNAVAILABLE}]

        # Explicit supports_vision=True qualifies the custom endpoint without discovery
        p_vision = OpenAIProvider(
            client=sdk,
            config={
                "base_url": LOCAL_ENDPOINT,
                "default_model": "Qwen4-35B-A3B",
                "supports_vision": True,
                "use_streaming": False,
                "max_retries": 0,
            },
        )
        await p_vision.complete(img_req)
        assert wire[-1]["input"][0]["content"][0]["type"] == "input_image"
    finally:
        await sdk.close()


def test_explicit_context_window_and_calibrated_delta_estimate_for_local_model():
    provider = OpenAIProvider(
        api_key="local-key",
        config={
            "base_url": LOCAL_ENDPOINT,
            "default_model": "Qwen4-35B-A3B",
            "context_window": 131072,
            "use_streaming": False,
            "max_retries": 0,
        },
    )
    small_req = ChatRequest(messages=[Message(role="user", content="x" * 1000)])
    small_params = provider._budget_params(small_req)
    small_bytes = provider._serialized_input_bytes(small_params)
    # Calibrate at a realistic ~0.28 tokens/byte (like Qwen4 on 28,191 tokens / ~100KB)
    provider._record_budget_calibration(
        small_params,
        SimpleNamespace(status="completed", usage=SimpleNamespace(input_tokens=28191)),
    )
    provider._budget_calibration["Qwen4-35B-A3B"] = (0.28, small_bytes, 28191)

    # Simulate an 82KB minified-JS tool result added in the next iteration
    large_req = ChatRequest(
        messages=[
            Message(role="user", content="x" * 1000),
            Message(role="user", content="y" * 52_000),
        ]
    )
    decision = provider.request_budget(large_req, context_estimate=38547)
    assert decision is not None
    assert decision["input_limit_tokens"] == 131072 - 16384 - 4096
    assert decision["max_output_tokens"] == 16384
    # Delta growth uses bounded rate rather than raw 1 byte = 1 token (28191 + 52000 = 80191)
    assert decision["estimated_input_tokens"] < 28191 + 52_000
    assert decision["estimated_input_tokens"] <= decision["input_limit_tokens"]
    large_bytes = provider._serialized_input_bytes(provider._budget_params(large_req))
    assert decision["estimated_input_tokens"] >= 28191 + math.ceil((large_bytes - small_bytes) * 0.55)


def test_custom_endpoint_falls_back_from_native_apply_patch_to_function_tool(monkeypatch):
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    coordinator = SimpleNamespace(
        get_capability=lambda key: "native" if key == "apply_patch.engine" else None
    )
    apply_patch_spec = ToolSpec(
        name="apply_patch",
        description="Apply a patch",
        parameters={
            "type": "object",
            "properties": {
                "type": {"type": "string", "enum": ["create_file", "update_file", "delete_file"]},
                "path": {"type": "string"},
                "diff": {"type": "string"},
            },
            "required": ["type", "path"],
        },
    )

    local_provider = OpenAIProvider(
        api_key="local-key",
        config={"base_url": LOCAL_ENDPOINT, "default_model": "Qwen4-35B-A3B"},
        coordinator=coordinator,
    )
    local_tools = local_provider._convert_tools_from_request(
        [apply_patch_spec], model_name="Qwen4-35B-A3B"
    )
    assert len(local_tools) == 1
    assert local_tools[0]["type"] == "function"
    assert local_tools[0]["name"] == "apply_patch"

    # Two-turn replay without metadata must stay function_call / function_call_output on custom endpoints
    replay_items = local_provider._convert_messages(
        [
            {"role": "user", "content": "update foo.py"},
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "tool_call",
                        "id": "call_patch_1",
                        "name": "apply_patch",
                        "input": {"type": "update_file", "path": "foo.py", "diff": "@@ -1 +1 @@\n-a\n+b"},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call_patch_1", "content": "ok"},
        ]
    )
    assert any(item.get("type") == "function_call" and item.get("name") == "apply_patch" for item in replay_items)
    assert any(item.get("type") == "function_call_output" and item.get("call_id") == "call_patch_1" for item in replay_items)
    assert not any(item.get("type") in ("apply_patch_call", "apply_patch_call_output") for item in replay_items)

    # Standard OpenAI endpoint keeps native {"type": "apply_patch"} for supported models
    cloud_provider = OpenAIProvider(
        api_key="sk-test",
        config={"default_model": "gpt-6.1-sol"},
        coordinator=coordinator,
    )
    cloud_tools = cloud_provider._convert_tools_from_request(
        [apply_patch_spec], model_name="gpt-6.1-sol"
    )
    assert cloud_tools == [{"type": "apply_patch"}]


@pytest.mark.parametrize(
    "message",
    [
        "request (133026 tokens) exceeds the available context size (131072 tokens), try increasing it",
        "prompt exceeds the context size limit",
        "input exceeds available context",
    ],
)
def test_llamacpp_context_overflow_messages_recognized(message: str):
    assert _is_context_overflow(None, message.lower()) is True
