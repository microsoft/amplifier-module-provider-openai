"""
OpenAI provider module for Amplifier.
Integrates with OpenAI's Responses API.
"""

__all__ = ["OpenAIProvider", "mount"]

# Amplifier module metadata
__amplifier_module_type__ = "provider"

import asyncio
import base64
import binascii
import copy
import difflib
import hashlib
import inspect
import json
import logging
import math
import os
import time
import uuid
from collections import defaultdict
from collections.abc import Awaitable, Callable, Mapping
from contextlib import AsyncExitStack
from dataclasses import dataclass, field
from decimal import Decimal
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as installed_package_version
from typing import Any, ClassVar
from urllib.parse import urlparse

import httpx
import openai
from amplifier_core import (
    ConfigField,
    ModelInfo,
    ModuleCoordinator,
    ProviderInfo,
    TextContent,
    ThinkingContent,
    ToolCallContent,
)
from amplifier_core import llm_errors as kernel_errors
from amplifier_core.events import PROVIDER_RETRY
from amplifier_core.message_models import ChatRequest, ChatResponse, ToolCall
from amplifier_core.utils import redact_secrets
from amplifier_core.utils.retry import RetryConfig, retry_with_backoff
from openai import AsyncOpenAI
from pydantic import ValidationError

from ._capabilities import (
    GPT_5_6_MODELS,
    GPT_6_2_MODELS,
    GPT_6_3_MODELS,
    GPT_6_MODELS,
    LONG_CONTEXT_MODEL_PATTERN,
    get_capabilities,
    get_known_context_window,
    get_request_policy,
)
_CACHED_DEVELOPER_PREFIX_MODELS: frozenset[str] = GPT_6_2_MODELS | GPT_6_3_MODELS
from ._capabilities import (
    GPT_6_SOL_LUNA_MODELS as GPT_6_SOL_LUNA_MODELS,
)
from ._chat_images import (
    UNAVAILABLE,
    MediaRedactor,
    instruction_text,
    media_values,
)
from ._chat_images import (
    image_url as _chat_image_url,
)
from ._chat_images import (
    project_messages as project_chat_images,
)
from ._constants import (
    BACKGROUND_POLLING_STATUSES,
    BACKGROUND_STATUS_FAILED,
    DEEP_RESEARCH_MODELS,
    DEFAULT_BACKGROUND_TIMEOUT,
    DEFAULT_CLOSE_TIMEOUT,
    DEFAULT_MAX_TOKENS,
    DEFAULT_MODEL,
    DEFAULT_POLL_INTERVAL,
    DEFAULT_PROMPT_CACHE_RETENTION,
    DEFAULT_REASONING_SUMMARY,
    DEFAULT_TIMEOUT,
    DEFAULT_TRUNCATION,
    MAX_CONTINUATION_ATTEMPTS,
    METADATA_REASONING_ITEMS,
    METADATA_TOOL_CALL_NAMESPACES,
    METADATA_TOOL_SEARCH_ITEMS,
    NATIVE_TOOL_TYPES,
)
from ._cost import (
    HEALTHCARE_PRICING_MODELS,
    compute_cost,
    requires_cache_usage_evidence,
)
from ._model_listing import (
    ModelFilters,
    is_model_pattern,
    resolve_model_pattern,
    selector_schema,
)
from ._response_handling import (
    FunctionCallTruncationError,
    UnsafeContinuationError,
    convert_response,
    describe_incomplete_function_calls,
    merge_discarded_usage,
    normalized_usage,
    replay_output_items,
    response_with_output,
)
from ._response_handling import (
    field as response_field,
)
from ._tool_search import (
    DEFAULT_ALWAYS_LOADED,
    TOOL_SEARCH_MODE_NAMESPACED,
    ToolSearchConfigError,
    build_additional_tools_item,
    build_namespaced_tools,
    namespace_for_member,
    normalize_namespaces,
    validate_tool_search_mode,
    warn_unlisted_tools,
)

logger = logging.getLogger(__name__)

_MIN_NATIVE_INPUT_TOKEN_COUNT_SDK_VERSION = (2, 6, 0)

# Public family-tracking patterns advertised in get_model_list_info() for direct
# OpenAI endpoints so hosts and UIs can offer "Latest <Family>" tracks without
# hardcoding OpenAI model family names.
_FAMILY_TRACK_SPECS: tuple[tuple[str, str, str], ...] = (
    ("gpt-*-astra", "astra", "Latest Astra"),
    ("gpt-*-sol", "sol", "Latest Sol"),
    ("gpt-*-luna", "luna", "Latest Luna"),
)


@dataclass
class _PatternDiscoveryState:
    """Shared mutable pattern-discovery state across provider wrappers."""

    active_models: tuple[str, ...] = ()
    discovered: bool = False
    attempted: bool = False
    resolved_patterns: dict[str, str] = field(default_factory=dict)
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)


def _installed_openai_supports_native_input_token_count() -> bool:
    """Return whether the installed OpenAI SDK has the stable count helper."""
    try:
        reported_version = installed_package_version("openai")
    except PackageNotFoundError:
        return False
    if not isinstance(reported_version, str):
        return False
    components = reported_version.split(".")
    if len(components) != 3 or not all(
        component.isascii() and component.isdecimal() for component in components
    ):
        return False
    return (
        tuple(int(component) for component in components)
        >= _MIN_NATIVE_INPUT_TOKEN_COUNT_SDK_VERSION
    )


# ---------------------------------------------------------------------------
# Process-wide concurrency gate
# ---------------------------------------------------------------------------
# Shared across ALL OpenAIProvider instances in this process (including
# parent + delegated child sessions). Prevents blast patterns that trigger
# Cloudflare bot detection when many sessions delegate simultaneously.
# Created lazily on the first API call; keyed by event loop so that tests
# using asyncio.run() get fresh semaphores rather than inheriting stale state.

_process_semaphore: asyncio.Semaphore | None = None
_process_semaphore_loop: Any = None  # asyncio.AbstractEventLoop
_process_semaphore_max: int = 0
_active_requests: int = 0  # currently holding semaphore (executing)
_waiting_requests: int = 0  # waiting to acquire semaphore


async def _get_process_semaphore(max_concurrent: int) -> asyncio.Semaphore | None:
    """Get or create the process-wide concurrency semaphore.

    Returns ``None`` when ``max_concurrent <= 0`` (semaphore disabled).
    Recreates the semaphore when called from a different event loop so that
    unit tests using ``asyncio.run()`` always get a fresh, valid semaphore.
    """
    global _process_semaphore, _process_semaphore_loop, _process_semaphore_max
    if max_concurrent <= 0:
        return None
    current_loop = asyncio.get_running_loop()
    if (
        _process_semaphore is None
        or _process_semaphore_loop is not current_loop
        or _process_semaphore_max != max_concurrent
    ):
        _process_semaphore = asyncio.Semaphore(max_concurrent)
        _process_semaphore_loop = current_loop
        _process_semaphore_max = max_concurrent
    return _process_semaphore


class OpenAIChatResponse(ChatResponse):
    """ChatResponse with additional fields for streaming UI compatibility."""

    content_blocks: list[TextContent | ThinkingContent | ToolCallContent] | None = None
    text: str | None = None
    # Per OpenAI docs: "response.output_text is the safest way to retrieve the final answer"
    # Exposed directly for tools like deep_research that need reliable text extraction
    output_text: str | None = None


async def mount(coordinator: ModuleCoordinator, config: dict[str, Any] | None = None):
    """Mount the OpenAI provider."""
    config = config or {}

    _totals: dict = {"cost_usd": None, "has_data": False}

    def _add_cost(cost) -> None:
        if cost is not None:
            _totals["cost_usd"] = (_totals["cost_usd"] or Decimal(0)) + cost
            _totals["has_data"] = True

    # Get API key from config or environment
    api_key = config.get("api_key") or os.environ.get("OPENAI_API_KEY")

    if not api_key:
        logger.warning("No API key found for OpenAI provider")
        return None

    provider = OpenAIProvider(
        api_key=api_key, config=config, coordinator=coordinator, add_cost=_add_cost
    )
    cleanup = AsyncExitStack()
    cleanup.push_async_callback(provider.close)
    try:
        if is_model_pattern(provider.default_model):
            await provider._pin_default_model_pattern()
        await coordinator.mount("providers", provider, name="openai")

        from .images import register_image_backend

        cleanup.callback(register_image_backend(coordinator, provider, config))
        from .decisions import register_decision_backend

        cleanup.callback(register_decision_backend(coordinator, provider, config))

        coordinator.register_contributor(
            "session.cost",
            "provider-openai",
            lambda: (
                {
                    "cost_usd": str(_totals["cost_usd"])
                    if _totals["cost_usd"] is not None
                    else None
                }
                if _totals["has_data"]
                else None
            ),
        )
        coordinator.register_contributor(
            "observability.events",
            "provider-openai",
            lambda: ["provider:token_count_failed"],
        )
        logger.info("Mounted OpenAIProvider (Responses API)")
    except BaseException as error:
        try:
            await cleanup.aclose()
        except BaseException as cleanup_error:
            error.add_note(f"Provider mount rollback failed: {type(cleanup_error).__name__}")
        raise
    return cleanup.pop_all().aclose


# gpt-5.5-pro accepts only {medium, high, xhigh} (verified live API 2026-04-24).
# Catching disallowed values pre-flight gives callers a clear error instead of
# an opaque API HTTP 400.
_GPT_5_5_PRO_ALLOWED_EFFORTS = get_request_policy("gpt-5.5-pro").allowed_efforts
# Existing consumers import these names to validate their reasoning selectors.
# Keep their values sourced from the canonical policy instead of another table.
_GPT_6_ASTRA_ALLOWED_EFFORTS = get_request_policy("gpt-6-astra").allowed_efforts
_GPT_6_SOL_LUNA_ALLOWED_EFFORTS = get_request_policy("gpt-6-sol").allowed_efforts


def _validate_gpt_5_5_pro_effort(model_id: str, reasoning_param: Any) -> None:
    """Reject gpt-5.5-pro requests whose reasoning.effort is not in the allowed set.

    Runs once per request inside _build_params(). No-op for any model that does
    not start with 'gpt-5.5-pro' (so dated snapshots like
    'gpt-5.5-pro-2026-04-23' are also covered).

    Raises:
        kernel_errors.InvalidRequestError: if the resolved effort is set to a
            value the live API would reject.
    """
    if not model_id.startswith("gpt-5.5-pro"):
        return
    if reasoning_param is None:
        return
    if isinstance(reasoning_param, dict):
        effort = reasoning_param.get("effort")
    else:
        effort = reasoning_param
    if effort is None or effort in _GPT_5_5_PRO_ALLOWED_EFFORTS:
        return
    raise kernel_errors.InvalidRequestError(
        f"Model {model_id!r} requires reasoning.effort in "
        f"{{'medium', 'high', 'xhigh'}}; got {effort!r}. "
        f"gpt-5.5-pro rejects 'minimal', 'none', and 'low' "
        f"(verified against live API 2026-04-24). "
        f"Set reasoning.effort to one of the allowed values "
        f"or omit it to use the model default."
    )


def _has_unpriced_gpt_6_2_mode(value: Any) -> bool:
    """Visible beta-mode evidence must not become a precise Standard estimate."""
    from ._capabilities import GPT_6_2_MODELS, GPT_6_3_MODELS

    model = response_field(value, "model")
    if not isinstance(model, str) or model not in (
        GPT_6_2_MODELS | GPT_6_3_MODELS | HEALTHCARE_PRICING_MODELS
    ):
        return False
    if model in GPT_6_3_MODELS and (
        response_field(response_field(value, "experimental"), "persistent") is not None
        or response_field(
            response_field(response_field(value, "reasoning"), "experimental"), "persistent"
        ) is not None
        or response_field(response_field(value, "reasoning"), "mode") == "pro"
    ):
        return True
    window = response_field(response_field(value, "background_options"), "completion_window")
    if window not in (None, "soonest"):
        return True
    multi_agent = response_field(value, "multi_agent")
    return multi_agent is not None and multi_agent is not False and (
        response_field(multi_agent, "enabled") is not False
    )


def _validate_gpt_6_params(params: dict[str, Any]) -> None:
    """Reject documented-invalid fields from a final exact GPT-6 wire payload."""
    model = params.get("model")
    policy = get_request_policy(model)
    if policy.allowed_efforts is None:
        return

    reasoning = params.get("reasoning")
    if model == "gpt-6.3-astra":
        if isinstance(reasoning, dict) and reasoning.get("mode") not in (None, "standard"):
            raise kernel_errors.InvalidRequestError(
                f"Model {model!r} does not support reasoning.mode={reasoning['mode']!r}; "
                "omit mode or use 'standard'. Pro mode is not supported."
            )
        if params.get("service_tier") == "ultrafast":
            raise kernel_errors.InvalidRequestError(
                f"Model {model!r} does not support service_tier='ultrafast'; "
                "use 'fast' or omit the tier. No automatic substitution is performed."
            )
        experimental = params.get("experimental")
        reasoning_experimental = (
            reasoning.get("experimental") if isinstance(reasoning, dict) else None
        )
        if (
            isinstance(experimental, dict) and "persistent" in experimental
        ) or (
            isinstance(reasoning_experimental, dict) and "persistent" in reasoning_experimental
        ):
            raise kernel_errors.InvalidRequestError(
                "GPT-6.3 Astra reasoning.experimental.persistent is not supported by this "
                "provider's host contract. Use fixed reasoning effort instead; "
                "persistent mode requires deadline and clock-tool lifecycle support."
            )
    effort = reasoning.get("effort") if isinstance(reasoning, dict) else reasoning
    allowed_efforts = policy.allowed_efforts
    if effort is not None and (
        not isinstance(effort, str) or effort not in allowed_efforts
    ):
        raise kernel_errors.InvalidRequestError(
            f"Model {model!r} does not support reasoning.effort={effort!r}. "
            "Use 'low' for lightweight tasks, or omit reasoning.effort. "
            f"Supported efforts: {sorted(allowed_efforts)}."
        )

    # GPT-6 Sol/Luna and GPT-6.1 Terra allow sampling fields only when an explicit
    # literal `reasoning.effort="none"` is sent. Astra and GPT-6.1 Sol never
    # allow `none`.
    if model in GPT_6_MODELS and effort != "none":
        for field in ("temperature", "top_p", "top_logprobs", "logprobs"):
            if field in params and params[field] is not None:
                raise kernel_errors.InvalidRequestError(
                    f"Model {model!r} does not support {field!r} while reasoning "
                    "is active; remove it from the request or extra_request_params."
                )
            params.pop(field, None)
    elif model in GPT_6_MODELS:
        # `logprobs` remains an invalid top-level Responses field even when
        # the model explicitly disables reasoning.
        if params.get("logprobs") is not None:
            raise kernel_errors.InvalidRequestError(
                f"Model {model!r} does not support 'logprobs'; remove it from "
                "the request or extra_request_params."
            )
        params.pop("logprobs", None)

    include = params.get("include")
    if model in GPT_6_MODELS and effort == "none" and isinstance(include, (list, tuple)):
        include = [
            value for value in include if value != "reasoning.encrypted_content"
        ]
        if include:
            params["include"] = include
        else:
            params.pop("include", None)
    if (
        model in GPT_6_MODELS
        and effort != "none"
        and isinstance(include, (list, tuple))
        and "message.output_text.logprobs" in include
    ):
        raise kernel_errors.InvalidRequestError(
            f"Model {model!r} does not support "
            "'message.output_text.logprobs' in include."
        )

    options = params.get("prompt_cache_options")
    if policy.cache_ttls and options is not None:
        _validate_prompt_cache_options(options)
    if policy.cache_ttls and isinstance(options, dict) and "ttl" in options and (
        not isinstance(options["ttl"], str) or options["ttl"] not in policy.cache_ttls
    ):
        raise kernel_errors.InvalidRequestError(
            f"Model {model!r} supports only prompt_cache_options.ttl in "
            f"{sorted(policy.cache_ttls)}."
        )


# Full vocabulary of reasoning.effort values any curated model accepts.
# "minimal".."xhigh" per OpenAI docs; "max" added by gpt-5.6 (see README).
# Used for mount-time validation of the canonical `reasoning_effort` config
# key: a value outside this set can never succeed at request time, so it
# fails loud at mount instead of 400ing mid-session.
_KNOWN_REASONING_EFFORTS = frozenset(
    {"none", "minimal", "low", "medium", "high", "xhigh", "max"}
)


def _resolve_config_reasoning_effort(value: Any, model_id: str) -> str | None:
    """Validate/normalize the canonical `reasoning_effort` config key at mount.

    Returns the normalized effort string, or None when the key should not
    inject a reasoning param:
      - value is None / "" (key absent or blank)
      - value is "none" — the provisioned ConfigField default, meaning "use
        the provider/model default behavior". This deliberately does NOT emit
        reasoning={"effort": "none"}: absence must not start injecting a
        value (OpenAI's own default-medium guidance), and existing installs
        carry reasoning_effort="none" from the provisioning UI.

    Raises:
        ValueError: when the value is not a recognized effort, or when the
            default model's accepted set is known and excludes it
            (gpt-5.5-pro accepts only {medium, high, xhigh}). Failing here
            surfaces at mount — loud and immediate — instead of as an API
            HTTP 400 mid-session.
    """
    if value is None:
        return None
    normalized = str(value).strip().lower()
    if not normalized or normalized == "none":
        return None
    if normalized not in _KNOWN_REASONING_EFFORTS:
        raise ValueError(
            f"Invalid config 'reasoning_effort'={value!r} for provider-openai. "
            f"Valid values: {', '.join(sorted(_KNOWN_REASONING_EFFORTS))}. "
            f"Fix the provider config (settings.yaml / bundle config block)."
        )
    # Preserve existing mount-time behavior. All other exact-model restrictions
    # run after request overrides select the final wire model.
    allowed = (
        _GPT_5_5_PRO_ALLOWED_EFFORTS
        if model_id.startswith("gpt-5.5-pro") else None
    )
    if allowed is not None and normalized not in allowed:
        raise ValueError(
            f"Config 'reasoning_effort'={value!r} is not accepted by model "
            f"{model_id!r}: requires one of {sorted(allowed)}."
        )
    return normalized


# Vocabulary accepted by `_parse_config_bool` for plain (non-tri-state)
# boolean config keys. Deliberately tight -- true/false plus the common
# yes/no and 1/0 spellings, case-insensitive and whitespace-stripped.
# Anything outside this set is treated as a typo, not a truthy value.
_CONFIG_BOOL_TRUE_STRINGS = frozenset({"true", "1", "yes"})
_CONFIG_BOOL_FALSE_STRINGS = frozenset({"false", "0", "no"})


def _parse_config_bool(key: str, raw: Any, default: bool) -> bool:
    """Parse a boolean-ish provider-config value, tolerating string bools.

    The app-cli wizard writes `field_type="boolean"` values as the STRINGS
    "true" / "false" (not Python bools), and hand-edited YAML commonly
    quotes booleans too. Naively coercing that with `bool(raw)` -- or worse,
    assigning the raw value straight through and relying on truthiness at
    the call site -- is wrong for both: `bool("false")` and `if "false":`
    are both True, since ANY non-empty string is truthy. That silently
    inverts the operator's intent (see `enable_long_context`, where this
    exact bug would silently enable a ~2x-cost setting from a
    wizard-written string "false").

    Accepts:
      - key absent / value None / value "" -> `default`
      - real bool -> itself, unchanged
      - str in {"true", "1", "yes"} (case-insensitive, stripped) -> True
      - str in {"false", "0", "no"} (case-insensitive, stripped) -> False

    Args:
        key: The config key name, for the error message only.
        raw: The value as read from config, e.g. `self.config.get(key)`
            (NOT `self.config.get(key, default)` -- pass the default
            separately so an explicit blank/None in config still resolves
            through this function rather than bypassing it).
        default: Value to use when the key is absent, None, or "".

    Returns:
        The resolved boolean.

    Raises:
        ValueError: `raw` is not one of the accepted spellings above. This
            surfaces at mount time -- loud and immediate -- instead of
            silently doing the wrong thing for the rest of the session.
    """
    if raw is None or raw == "":
        return default
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, str):
        normalized = raw.strip().lower()
        if normalized in _CONFIG_BOOL_TRUE_STRINGS:
            return True
        if normalized in _CONFIG_BOOL_FALSE_STRINGS:
            return False
    raise ValueError(
        f"Invalid config {key!r}={raw!r} for provider-openai. "
        f"Accepted values: true/false (also 1/0, yes/no; case-insensitive, "
        f"whitespace ignored). Fix the provider config (settings.yaml / "
        f"bundle config block)."
    )


def _read_renamed_config(config: dict[str, Any], new: str, old: str) -> Any:
    """Read `new`, falling back to the deprecated `old` with one warning.

    The new key always wins when present (even when both are set) -- a
    config that has been migrated is never overridden by a stale leftover.
    The warning fires only when `old` is the value actually used, so a
    fully migrated config is silent and a config carrying both is told
    plainly which one won.
    """
    if config.get(new) not in (None, ""):
        if config.get(old) not in (None, ""):
            logger.warning(
                "[PROVIDER] Config keys '%s' (deprecated) and '%s' are BOTH "
                "set; '%s' wins. Remove '%s'.",
                old,
                new,
                new,
                old,
            )
        return config.get(new)
    if config.get(old) not in (None, ""):
        logger.warning(
            "[PROVIDER] Config key '%s' is deprecated and was renamed to "
            "'%s'. The old name still works but will be removed; rename it "
            "in your settings.yaml / bundle config block.",
            old,
            new,
        )
        return config.get(old)
    return None


# reasoning.mode selects the reasoning strategy. Verified live against gpt-5.6-sol
# 2026-07-14: mode in {"standard", "pro"} ("pro" = deeper internal reasoning, one
# final answer). Only forwarded when the caller sets it; models that do not support
# a mode (pre-5.6) reject it loudly at the API, which is the desired fail-loud.
_REASONING_MODE_ALLOWED = frozenset({"standard", "pro"})


def _validate_reasoning_mode(reasoning_param: Any) -> None:
    """Reject a reasoning.mode value the API would not accept.

    Validates the value (not model support) when present -- a clear pre-flight
    error instead of an opaque HTTP 400. No-op unless reasoning_param is a dict
    carrying a non-None 'mode'.
    """
    if not isinstance(reasoning_param, dict):
        return
    mode = reasoning_param.get("mode")
    if mode is None or mode in _REASONING_MODE_ALLOWED:
        return
    raise kernel_errors.InvalidRequestError(
        f"reasoning.mode must be one of {{'standard', 'pro'}}; got {mode!r}. "
        f"'pro' requires a GPT-5.6 model (verified against live API 2026-07-14)."
    )


# reasoning.context (GPT-5.6 "persisted reasoning") selects how much prior
# reasoning is re-rendered: "auto" (default) | "current_turn" | "all_turns".
# "current_turn" trims rendered context on long agent loops -- the documented
# mitigation for context_length_exceeded. Value-validated pre-flight; model
# support is fail-loud at the API (pre-5.6 rejects it), same stance as `mode`.
_REASONING_CONTEXT_ALLOWED = frozenset({"auto", "current_turn", "all_turns"})


def _validate_reasoning_context(reasoning_param: Any) -> None:
    """Reject a reasoning.context value the API would not accept."""
    if not isinstance(reasoning_param, dict):
        return
    context = reasoning_param.get("context")
    if context is None or context in _REASONING_CONTEXT_ALLOWED:
        return
    raise kernel_errors.InvalidRequestError(
        f"reasoning.context must be one of "
        f"{{'auto', 'current_turn', 'all_turns'}}; got {context!r}. "
        f"Persisted reasoning requires a GPT-5.6 model."
    )


# GPT-5.6 and later use prompt_cache_options instead of legacy retention.
# Exact-ID TTL eligibility is in _capabilities; unknown endpoint fields remain
# subject to authoritative API validation.
_PROMPT_CACHE_OPTIONS_MODES = frozenset({"implicit", "explicit"})

_CONTEXT_OVERFLOW_ERROR_CODES = frozenset({"context_length_exceeded"})

# Substring fallbacks. Kept for older Chat Completions wording and for
# errors that arrive without a machine-readable code. "exceeds the context
# window" is the current Responses API phrasing, which none of the legacy
# markers matched.
_CONTEXT_OVERFLOW_MESSAGE_MARKERS = (
    "context length",
    "too many tokens",
    "maximum context",
    "exceeds the context window",
    "exceeds the available context size",
    "exceeds the context size",
    "exceeds context size",
    "exceeds available context",
)

# Every input-item envelope that answers a server-side call, paired by call_id.
# Native tools REQUIRE their own envelope type -- _convert_messages emits
# apply_patch_call_output for native apply_patch calls and computer_call_output
# for computer_use calls; a generic function_call_output is not accepted for
# them. All three are real, valid pairings and must count as "provided" when
# the chain-pairing invariant is enforced.
_PAIRED_OUTPUT_ITEM_TYPES = frozenset(
    {
        "function_call_output",
        "apply_patch_call_output",
        "computer_call_output",
    }
)


def _extract_error_fields(body: object) -> tuple[str | None, str | None]:
    """Return (code, type) from an OpenAI error body, tolerating shapes."""
    if not isinstance(body, dict):
        return None, None
    err = body.get("error")
    if isinstance(err, dict):
        return err.get("code"), err.get("type")
    return body.get("code"), body.get("type")


def _is_context_overflow(err_code: str | None, raw_msg: str) -> bool:
    """True when an OpenAI error denotes context-window overflow.

    Code first -- stable. Message substrings are a fallback only.
    """
    if err_code is not None and err_code in _CONTEXT_OVERFLOW_ERROR_CODES:
        return True
    return any(m in raw_msg for m in _CONTEXT_OVERFLOW_MESSAGE_MARKERS)


def _validate_prompt_cache_options(options: Any) -> None:
    """Validate the prompt_cache_options object shape/mode enum pre-flight."""
    if not isinstance(options, dict):
        raise kernel_errors.InvalidRequestError(
            f"prompt_cache_options must be an object with 'mode'/'ttl'; "
            f"got {type(options).__name__}."
        )
    mode = options.get("mode")
    if mode is not None and mode not in _PROMPT_CACHE_OPTIONS_MODES:
        raise kernel_errors.InvalidRequestError(
            f"prompt_cache_options.mode must be one of "
            f"{{'implicit', 'explicit'}}; got {mode!r}."
        )


# text.verbosity (GPT-5.6): controls response length/detail. Opt-in; fail-loud
# on models that reject it (pre-5.6).
_TEXT_VERBOSITY_ALLOWED = frozenset({"low", "medium", "high"})


def _validate_text_verbosity(verbosity: Any) -> None:
    """Reject a text.verbosity value the API would not accept (no-op when None)."""
    if verbosity is None:
        return
    if verbosity not in _TEXT_VERBOSITY_ALLOWED:
        raise kernel_errors.InvalidRequestError(
            f"text_verbosity must be one of {{'low', 'medium', 'high'}}; "
            f"got {verbosity!r}."
        )


def _drop_unsupported_in_memory_retention(
    model_id: str,
    retention: str | None,
    *,
    warning: Callable[..., None] = logger.warning,
) -> str | None:
    """Return *retention* unless it would be rejected by the model.

    OpenAI's gpt-5.5 family (and any future model with extended-only retention)
    does NOT support `prompt_cache_retention="in_memory"` — the API returns a
    400. Rather than pass a value we know will fail, we drop the field and log
    a warning. The capability flag (set in `_capabilities.py`) is the single
    source of truth for which models support which retention values.

    Returns None when the value should be dropped. Otherwise returns *retention*
    unchanged. Models with capability flag True (the default) always pass through.

    Note: We deliberately do NOT validate `retention="24h"` against any
    model-supported list. That list (`gpt-5.5`, `gpt-5.4`, ..., `gpt-4.1`) is
    mutable and OpenAI's responsibility to enforce. Our job here is only to
    block the one combination we KNOW will hard-error.
    """
    if retention != "in_memory":
        return retention
    caps = get_capabilities(model_id)
    if caps.supports_in_memory_retention:
        return retention
    # Lead with omission -- it's the doc-correct remedy for every model in this
    # branch. On gpt-5.6-family models specifically, prompt_cache_options.ttl is
    # the documented replacement mechanism for retention control, so name it
    # explicitly rather than pointing users at '24h' as if it were the primary
    # fix. '24h' remains a legacy-compatible value the code still accepts (and
    # is in fact the provider's own default -- see DEFAULT_PROMPT_CACHE_RETENTION),
    # so it stays as the secondary alternative for callers who want it anyway.
    if "gpt-5.6" in model_id:
        remedy = (
            "Omit the prompt_cache_retention field (recommended -- gpt-5.6 "
            "controls retention via prompt_cache_options.ttl instead), or "
            "pass '24h' for the legacy-compatible alternative."
        )
    else:
        remedy = (
            "Omit the prompt_cache_retention field (recommended -- uses the "
            "model's own default), or pass '24h' for the legacy-compatible "
            "alternative."
        )
    warning(
        "[PROVIDER] Dropping prompt_cache_retention='in_memory' for model %r: "
        "model does not support 'in_memory' retention. %s",
        model_id,
        remedy,
    )
    return None


def _computer_action_to_dict(action: Any) -> dict[str, Any]:
    """Normalize one `computer_call` action entry to a plain dict.

    Actions arrive either as plain dicts (dict-format response replay) or as
    SDK objects (openai-python pydantic models on the live parsed-response
    path). Handle both without depending on a specific action class, since
    the action union has many variants (click, move, keypress, scroll,
    drag, type, wait, screenshot, ...).
    """
    if isinstance(action, dict):
        return action
    if hasattr(action, "model_dump"):
        return action.model_dump()
    if hasattr(action, "__dict__"):
        return {k: v for k, v in vars(action).items() if not k.startswith("_")}
    return {"value": action}


def _extract_computer_actions(block: Any) -> list[dict[str, Any]]:
    """Extract the actions batch from a `computer_call` response item.

    Live Responses API traffic (captured against gpt-5.6) returns a
    **batched** `actions` array on `computer_call` items, not a singular
    `action` field -- confirmed via `openai-turn0.json`/`openai-turn1.json`
    fixtures, each `{"...", "actions": [...], "call_id": "..."}`. Support a
    singular `action` field defensively too, in case an older/different
    wire shape is ever encountered, rather than silently dropping the call.
    """
    if isinstance(block, dict):
        actions = block.get("actions")
        if actions is None:
            single = block.get("action")
            actions = [single] if single is not None else []
    else:
        actions = getattr(block, "actions", None)
        if actions is None:
            single = getattr(block, "action", None)
            actions = [single] if single is not None else []
    return [_computer_action_to_dict(a) for a in actions]


def _extract_computer_screenshot_data_url(tool_content: Any) -> str:
    """Accept only bounded, validated image evidence; never coerce text/errors."""
    from ._computer_result import screenshot_data_url
    return screenshot_data_url(tool_content)


def _convert_function_tool_output_content(
    content: list[Any], model_name: str
) -> list[dict[str, str]] | None:
    """Convert canonical text/image tool content to Responses output items.

    Returns ``None`` for legacy list values. A list is rich content only when it
    contains at least one image block and every block uses the canonical text or
    base64-image vocabulary.
    """
    has_image = any(
        isinstance(block, dict) and (
            block.get("type") == "image"
            or (block.get("type") == "text" and block.get("text") in (
                # A tuple: a set would hash a "text" that is not a string.
                UNAVAILABLE, "[Image omitted: selected model does not support vision.]",
            ))
        ) for block in content
    )
    if not has_image:
        return None

    supports_vision = get_capabilities(model_name).supports_vision
    output: list[dict[str, str]] = []
    for block in content:
        if not isinstance(block, dict):
            raise TypeError(
                "function tool result image content must contain only text or image blocks"
            )

        block_type = block.get("type")
        if block_type == "text":
            text = block.get("text")
            if not isinstance(text, str):
                raise TypeError(
                    "function tool result text block must contain a string 'text' value"
                )
            output.append({"type": "input_text", "text": text})
            continue

        if block_type != "image":
            raise TypeError(
                "function tool result image content must contain only text or image blocks"
            )

        source = block.get("source")
        if isinstance(source, dict) and source.get("type") == "url" and _chat_image_url(block):
            output.append({"type": "input_image", "image_url": _chat_image_url(block)})
            continue
        if not isinstance(source, dict) or source.get("type") != "base64":
            raise ValueError(
                "function tool result image block must use a base64 image source"
            )
        media_type = source.get("media_type")
        data = source.get("data")
        if not isinstance(media_type, str) or not media_type:
            raise ValueError(
                "function tool result image block must contain a non-empty string 'media_type'"
            )
        if not isinstance(data, str) or not data:
            raise ValueError(
                "function tool result image block must contain non-empty base64 data"
            )
        try:
            base64.b64decode(data, validate=True)
        except (binascii.Error, ValueError):
            raise ValueError(
                "function tool result image block contains invalid base64 data"
            ) from None

        if supports_vision:
            output.append(
                {
                    "type": "input_image",
                    "image_url": f"data:{media_type};base64,{data}",
                }
            )
        else:
            output.append(
                {
                    "type": "input_text",
                    "text": "[Image omitted: selected model does not support vision.]",
                }
            )

    return output


async def _maybe_await(value: Any) -> Any:
    """Await *value* if it's awaitable, otherwise return it as-is.

    `client.responses.with_raw_response.create(**params)`'s return type
    varies by openai SDK internals: the installed SDK (2.8.1) returns a
    `LegacyAPIResponse` whose `.parse()` is synchronous (verified live --
    calling it either returns the parsed model directly or raises
    `pydantic.ValidationError` immediately, it is never a coroutine). Other
    SDK versions may return the newer `APIResponse`, whose `.parse()` *is*
    a coroutine. This normalizes both shapes for `_create_response` and
    `_read_raw_json_body` without depending on which one is live.
    """
    if inspect.isawaitable(value):
        return await value
    return value


async def _read_raw_json_body(raw_response: Any) -> Any:
    """Decode the JSON body of a raw SDK response, sync or async API.

    Prefers a `.json()` method if the response object has one (the newer
    `APIResponse` shape). The installed SDK's `LegacyAPIResponse` has no
    `.json()` at all (verified live) -- only a synchronous `.content`
    (bytes) property, so that's the fallback.
    """
    json_method = getattr(raw_response, "json", None)
    if callable(json_method):
        return await _maybe_await(json_method())
    return json.loads(raw_response.content)


def _params_declare_computer_tool(params: dict[str, Any]) -> bool:
    """True if this request's `tools` list declares the native `computer` tool.

    Scopes the raw-JSON fallback in `OpenAIProvider._create_response` to
    exactly the request shape that can trigger it. Every other request
    keeps calling `client.responses.create()` directly and unchanged.
    """
    tools = params.get("tools") or []
    return any(isinstance(t, dict) and t.get("type") == "computer" for t in tools)


class _RawResponseObject:
    """Minimal read-only view over a raw Responses-API JSON body.

    Exists only for the fallback path in `OpenAIProvider._create_response`:
    when the installed openai SDK's typed `Response` model rejects a real
    `computer_call` payload, callers throughout `_complete_chat_request`
    and `_convert_to_chat_response` still need `response.output`,
    `response.usage`, `response.status`, etc. to behave like the SDK's own
    parsed objects, because that code reads the response via
    `getattr`/`hasattr`, not `dict.get`.

    Only *nested dict* attributes (`usage`, `incomplete_details`, ...) are
    wrapped. List-valued attributes (`output`) are left as plain lists of
    plain dicts on purpose: `_convert_to_chat_response`'s per-block parsing
    already branches on `hasattr(block, "type")` vs. dict `block.get(...)`
    for every block type it handles -- this wrapper piggybacks on that
    existing dual-path convention rather than inventing a new one.
    """

    def __init__(self, data: dict[str, Any]) -> None:
        self._data = data

    def __getattr__(self, name: str) -> Any:
        try:
            value = self._data[name]
        except KeyError:
            raise AttributeError(name) from None
        return _RawResponseObject(value) if isinstance(value, dict) else value

    def get(self, key: str, default: Any = None) -> Any:
        value = self._data.get(key, default)
        return _RawResponseObject(value) if isinstance(value, dict) else value

    def model_dump(self) -> dict[str, Any]:
        """Return the original JSON shape expected by raw event emission."""
        return copy.deepcopy(self._data)


def _stable_message_id(
    content_parts: list[dict[str, Any]],
    status: str,
    occurrence_index: int = 0,
) -> str:
    """Deterministic ``msg_<32hex>`` derived from the item's own serialized bytes.

    ``_convert_messages`` is a deterministic serializer: the same history in
    must produce the same request out. A ``uuid4()`` minted here broke that --
    every replayed assistant text message got different bytes on every call,
    for identical input, making request serialization nondeterministic for a
    reason unrelated to anything the caller changed.

    This is a correctness property, stated on its own terms. It is also a
    prerequisite for any prefix cache to ever cover replayed history items,
    since such a cache can only read back a byte-identical prefix -- but note
    that on the deployment measured on 2026-09-01 the provider's ``input``
    items were not being read back by the cache at all (``cache_read``
    equalled the ``instructions``+``tools`` head exactly, in both the
    unstable-id and stable-id builds), so making these bytes stable produced
    **no measured cost or cache change** there (-0.6%, within run-to-run
    noise). Why byte-identical ``input`` items are not cached is a separate,
    still-open defect and is not addressed by this function.

    ``occurrence_index`` distinguishes two byte-identical assistant messages
    that both appear in the SAME serialization pass (e.g. the model produced
    the exact same text twice in one history) so they still get distinct ids
    -- it is a count of how many prior occurrences of this exact
    ``(content, status)`` pair were already seen in this pass, NOT the raw
    list index. The raw list index is unusable here: compaction rewrites the
    message list and shifts indices, which would make the same logical
    message serialize to a different id after every compaction --
    reintroducing exactly the nondeterminism this function exists to remove.
    The occurrence count only changes when an EARLIER duplicate is itself
    dropped (e.g. compacted away), which already changes the serialized bytes
    at that earlier point regardless.
    """
    payload = json.dumps(
        {"content": content_parts, "status": status, "occurrence": occurrence_index},
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return "msg_" + hashlib.sha256(payload.encode("utf-8")).hexdigest()[:32]


def _build_assistant_message_item(
    content_parts: list[dict[str, Any]],
    message_id: str | None = None,
    status: str = "completed",
    occurrence_index: int = 0,
) -> dict[str, Any]:
    """Serialize assistant content as a spec-compliant Responses API message item.

    Emits the canonical ``ResponseOutputMessage`` shape used when assistant history
    is replayed in the Responses API ``input`` array. This is the single form every
    tested backend accepts -- verified on the wire against the OpenAI Responses API,
    llama.cpp's llama-server, and vLLM 0.19:

    - ``type: "message"`` is REQUIRED by llama-server: its input-item dispatch keys
      on the literal ``type`` field, so a role-only item 400s with
      "Cannot determine type of 'item'".
    - ``id`` and ``status`` are REQUIRED by vLLM: input items validate against the
      openai SDK's ``ResponseOutputMessageParam``, which marks both required, so a
      role-only message raises ``pydantic.ValidationError``.
    - ``annotations: []`` on each ``output_text`` part mirrors OpenAI's own output
      items and is accepted by every backend.

    Real OpenAI is permissive and accepts looser forms, but this canonical form is
    the intersection all backends accept. Ref: OpenAI Responses API -- a "message"
    is a discriminated Item type alongside function_call / function_call_output /
    reasoning.

    Args:
        content_parts: Assistant output parts, each ``{"type": "output_text",
            "text": ...}``. ``annotations`` is filled in if absent.
        message_id: Preserved message id when available; a deterministic
            ``msg_<hex>`` derived from this item's own bytes (see
            ``_stable_message_id``) is synthesized otherwise, so byte-identical
            replayed history serializes to a byte-identical id on every call
            rather than a fresh random one (replayed-history ids need only be
            valid strings, not server-issued references).
        status: Completion state of the turn being replayed. Defaults to
            ``"completed"``, correct for finished history. Pass ``"incomplete"``
            when replaying a turn that was truncated (e.g. hit max_output_tokens)
            and is being continued -- claiming ``"completed"`` there contradicts
            the request being made.
        occurrence_index: Count of prior occurrences of this exact
            ``(content_parts, status)`` pair already emitted in the current
            serialization pass, used only to derive the synthesized id when
            ``message_id`` is absent -- lets two byte-identical assistant
            messages in the same history get distinct (but still stable) ids.
            Ignored entirely when ``message_id`` is given.

    Returns:
        One Responses API assistant message item.
    """
    normalized: list[dict[str, Any]] = []
    for part in content_parts:
        if isinstance(part, dict):
            normalized.append(
                {
                    "type": part.get("type", "output_text"),
                    "text": part.get("text", ""),
                    "annotations": part.get("annotations", []),
                }
            )
        else:
            normalized.append(
                {"type": "output_text", "text": str(part), "annotations": []}
            )
    return {
        "type": "message",
        "id": message_id or _stable_message_id(normalized, status, occurrence_index),
        "role": "assistant",
        "status": status,
        "content": normalized,
    }


def _decode_reasoning_state(
    block_content: Any,
) -> tuple[str | None, str | None, str | None]:
    """Decode ThinkingBlock.content -> (encrypted_content, reasoning_id, summary).

    Three on-disk shapes must all be read (transcripts persist across upgrades):

      1. NEW named:      [{"encrypted_content": ..., "id": "rs_*", "summary": ...}]
         Note sanitize_for_json also drops None VALUES from dicts, so
         "encrypted_content" may be absent entirely -- that is expected and
         unambiguous, because the surviving keys keep their meaning.
      2. OLD positional: [encrypted_content, reasoning_id]        (len == 2)
      3. OLD collapsed:  ["rs_*"]                                 (len == 1)
         sanitize_for_json dropped a None ciphertext from slot 0, sliding the
         rs_* id into it. Detected BY PREFIX -- never positionally -- so an id
         is never misread as ciphertext.

    Returns (None, None, None) when nothing usable is present.
    """
    if not block_content or not isinstance(block_content, list):
        return None, None, None

    first = block_content[0]

    # Shape 1 -- named dict
    if isinstance(first, dict):
        return (
            first.get("encrypted_content") or None,
            first.get("id") or None,
            first.get("summary") or None,
        )

    # Shape 2 -- legacy positional, intact
    if len(block_content) >= 2:
        return (block_content[0] or None, block_content[1] or None, None)

    # Shape 3 -- legacy positional, ciphertext dropped by the sanitizer.
    # Slot 0 holds the rs_* id. Prefix check ONLY: a value that is not an
    # rs_* id is not recoverable state and must not be guessed at.
    if isinstance(first, str) and first.startswith("rs_"):
        return None, first, None

    return None, None, None


# Every config key this module actually reads -- audited against mount,
# constructor and request paths, including the optional image backend.
# Removed keys live in _INERT_CONFIG_KEY_MESSAGES below.
_CONSUMED_CONFIG_KEYS: frozenset[str] = frozenset(
    {
        "base_url",
        "default_model",
        "max_output_tokens",
        "context_window",
        "supports_vision",
        "temperature",
        "reasoning",
        "reasoning_effort",
        "reasoning_summary",
        "truncation",
        "raw",
        "timeout",
        "hide_dated_models",
        "model_filters",
        "prompt_cache_key",
        "prompt_cache_retention",
        "prompt_cache_options",
        "reasoning_context",
        "safety_identifier",
        "text_verbosity",
        "reasoning_replay_scope",
        "poll_interval",
        "background_timeout",
        "priority",
        "enable_long_context",
        "use_streaming",
        "auto_continue",
        "max_retries",
        "min_retry_delay",
        "max_retry_delay",
        "retry_jitter",
        "max_concurrent_requests",
        "extra_request_params",
        "close_timeout",
        "tool_search",
        "image_generation",
        "decisions",
    }
)

# Recognized-but-inert keys. Each gets its OWN targeted warning from the loop
# in __init__ (see below), so they are excluded from the generic unknown-key
# sweep via _KNOWN_CONFIG_KEYS -- a key must never produce two warnings.
_INERT_CONFIG_KEY_MESSAGES: dict[str, str] = {
    "effort": (
        "not consumed by provider-openai and has no effect. Accepted effort "
        "keys: 'reasoning_effort' (canonical), 'reasoning' (legacy)."
    ),
    "enable_response_chaining": (
        "removed -- the provider is always stateless now "
        "(see README \u00a7Conversation state)."
    ),
    "enable_state": (
        "removed -- store is managed automatically (false, except background "
        "mode which requires true); use extra_request_params to force it."
    ),
    "enable_reasoning_context": (
        "removed -- reasoning.context is now forwarded whenever you supply "
        'it. Set the first-class key `reasoning_context = "current_turn"` '
        "(composes with reasoning_effort), or put it in the legacy "
        '`reasoning` dict, e.g. reasoning = {effort = "high", '
        'context = "current_turn"}.'
    ),
    "thinking_budget_tokens": (
        "removed -- extended_thinking still forces high reasoning effort, but "
        "no longer adjusts max_output_tokens. Set max_output_tokens directly."
    ),
    "thinking_budget_buffer": ("removed -- see thinking_budget_tokens."),
}

_RECOGNIZED_INERT_CONFIG_KEYS: frozenset[str] = (
    frozenset(_INERT_CONFIG_KEY_MESSAGES) | {"shutdown_date"}
)

# Infrastructure keys the app/kernel may place in (or alongside) a provider's
# config block that this module does not itself read. `default_model` and
# `priority` are already covered by _CONSUMED_CONFIG_KEYS above (the module
# reads both); the rest are metadata fields a settings-shaped provider entry
# carries (module/source/id) or credential material handled before this
# module ever sees a literal value (api_key, normally resolved from a
# ``${VAR}`` placeholder or the OPENAI_API_KEY environment variable).
_INFRASTRUCTURE_CONFIG_KEYS: frozenset[str] = frozenset(
    {"api_key", "id", "module", "source"}
)

# Deprecated aliases (old name -> new name lives in _read_renamed_config call
# sites). Must stay "known" or they would draw a SECOND, generic unknown-key
# warning on top of the targeted deprecation warning each already gets.
_DEPRECATED_ALIAS_CONFIG_KEYS: frozenset[str] = frozenset({"max_tokens", "filtered"})

_KNOWN_CONFIG_KEYS: frozenset[str] = (
    _CONSUMED_CONFIG_KEYS
    | _RECOGNIZED_INERT_CONFIG_KEYS
    | _DEPRECATED_ALIAS_CONFIG_KEYS
    | _INFRASTRUCTURE_CONFIG_KEYS
)


def _supports_tool_output_cache_breakpoints(model: str) -> bool:
    """Whether *model* supports automatic function-output cache breakpoints."""
    if not isinstance(model, str):
        return False
    return bool(get_request_policy(model).cache_ttls)


def _add_tool_output_cache_breakpoints(input_items: list[Any]) -> list[Any]:
    """Mark each eligible function result without mutating caller-owned input."""
    updated_items: list[Any] | None = None
    for index, item in enumerate(input_items):
        if not isinstance(item, dict) or item.get("type") != "function_call_output":
            continue
        output = item.get("output")
        if isinstance(output, str):
            updated_item = dict(item)
            updated_item["output"] = [
                {"type": "input_text", "text": output,
                 "prompt_cache_breakpoint": {"mode": "explicit"}}
            ]
        elif isinstance(output, list):
            supported_index = next(
                (i for i in range(len(output) - 1, -1, -1)
                 if isinstance(output[i], dict)
                 and output[i].get("type") == "input_text"
                 and isinstance(output[i].get("text"), str)),
                None,
            )
            if supported_index is None or "prompt_cache_breakpoint" in output[supported_index]:
                continue
            updated_output = list(output)
            updated_block = dict(updated_output[supported_index])
            updated_block["prompt_cache_breakpoint"] = {"mode": "explicit"}
            updated_output[supported_index] = updated_block
            updated_item = dict(item)
            updated_item["output"] = updated_output
        else:
            continue
        if updated_items is None:
            updated_items = list(input_items)
        updated_items[index] = updated_item
    return input_items if updated_items is None else updated_items


def _warn_unknown_config_keys(
    config: dict[str, Any], extra_known_keys: frozenset[str] = frozenset()
) -> None:
    """Warn once about config keys provider-openai does not recognize.

    Generalizes the dedicated 'effort' guard (which stays -- see
    `_RECOGNIZED_INERT_CONFIG_KEYS`) to every other key: a typo'd or stale
    option (e.g. ``promt_cache_retention``) is silently inert today, giving
    the config author no signal their setting had no effect. This surfaces
    it loudly at mount time -- one combined warning naming every offender,
    each with a nearest-valid-key suggestion (via `difflib`) when one exists
    -- instead of leaving it to be discovered as "why doesn't this do
    anything?".

    Must stay quiet on every legitimate config: `_KNOWN_CONFIG_KEYS` is the
    full set of keys this module reads, plus the recognized-inert and
    infrastructure keys documented above. No false positives are acceptable
    here -- when in doubt, a key belongs in one of those sets, not flagged.

    Args:
        config: The provider's resolved config dict.
        extra_known_keys: Additional keys a SUBCLASS declares as its own
            (see `OpenAIProvider.EXTRA_KNOWN_CONFIG_KEYS`). Merged into the
            known set for both the unknown-key filter and the did-you-mean
            suggestion pool, so a consumer's own typo still gets a useful
            suggestion pointing at its own correct key.
    """
    known_keys = _KNOWN_CONFIG_KEYS | extra_known_keys
    unknown = sorted(set(config) - known_keys)
    if not unknown:
        return
    described = []
    for key in unknown:
        match = difflib.get_close_matches(key, known_keys, n=1)
        if match:
            described.append(f"{key!r} (did you mean {match[0]!r}?)")
        else:
            described.append(repr(key))
    logger.warning(
        "[PROVIDER] Unrecognized config key(s) for provider-openai: %s. "
        "These have no effect -- likely a typo or a stale/removed option. "
        "See the module README for the full list of accepted config keys.",
        ", ".join(described),
    )


class OpenAIProvider:
    """OpenAI Responses API integration."""

    name = "openai"
    api_label = "OpenAI"

    # Extension point for subclasses (e.g. provider-azure-openai, which
    # SUBCLASSES this class and passes its own config straight through the
    # same `config` dict this constructor reads -- see mount() below).
    # `_warn_unknown_config_keys` consults this in addition to
    # `_KNOWN_CONFIG_KEYS`, so a subclass that declares its own config keys
    # here gets NO false-positive warning for them, while a genuine typo in
    # either the base or the subclass's keys still warns (with a
    # did-you-mean suggestion drawn from the merged set). Empty by default:
    # direct use of OpenAIProvider is completely unaffected.
    EXTRA_KNOWN_CONFIG_KEYS: ClassVar[frozenset[str]] = frozenset()
    _COUNT_FIELDS: ClassVar[frozenset[str]] = frozenset(
        {
            "conversation",
            "input",
            "instructions",
            "model",
            "parallel_tool_calls",
            "previous_response_id",
            "reasoning",
            "text",
            "tool_choice",
            "tools",
            "truncation",
        }
    )
    # These finalized create fields are not accepted by
    # responses.input_tokens.count, but do not change the input the model
    # tokenizes. `max_output_tokens` is reserved separately by
    # _budget_input_limit(). Any other field fails closed in
    # _native_count_params().
    _COUNT_IGNORED_CREATE_FIELDS: ClassVar[frozenset[str]] = frozenset(
        {
            "background",
            "include",
            "max_output_tokens",
            "max_tool_calls",
            "metadata",
            "moderation",
            "prompt_cache_key",
            "prompt_cache_options",
            "prompt_cache_retention",
            "safety_identifier",
            "service_tier",
            "store",
            "stream",
            "stream_options",
            "temperature",
            "top_logprobs",
            "top_p",
            "user",
        }
    )

    def get_native_computer_tool_spec(self) -> dict[str, str]:
        """Return the bare Responses API computer declaration for serialization.

        This only describes this provider's supported wire serialization. It
        does not assert that a particular endpoint or model accepts computer
        use; the Responses API remains authoritative for that capability.
        """
        return {"type": "computer"}

    def __init__(
        self,
        api_key: str | None = None,
        *,
        config: dict[str, Any] | None = None,
        coordinator: ModuleCoordinator | None = None,
        client: AsyncOpenAI | None = None,
        add_cost=None,
    ):
        """Initialize OpenAI provider with Responses API client.

        The SDK client is created lazily on first use, allowing get_info()
        to work without valid credentials.
        """
        self._api_key = api_key
        self._client: AsyncOpenAI | None = client  # Lazy init if None
        self.config = config or {}
        self.coordinator = coordinator

        # Configuration with sensible defaults (from _constants.py - single source of truth)
        self.base_url = self.config.get(
            "base_url", None
        )  # Optional custom endpoint (None = OpenAI default)
        # Live-refreshed active catalog and session-pinned glob pattern caches
        # stored in one shared mutable state object so wrapper copies
        # (e.g. NativeResponsesProvider.wrap) stay in sync.
        # Initialized before default_model/reasoning_effort validation so sync
        # helpers can resolve glob default_model values cleanly without I/O.
        self._pattern_discovery = _PatternDiscoveryState()
        self.default_model = self.config.get("default_model", DEFAULT_MODEL)
        self._configured_default_model = self.default_model
        # P5: no fixed 4096 default. None = derive per request from the
        # model's capability max_output_tokens (mirrors provider-anthropic,
        # which defaults to its capability table). An explicit config value
        # still wins. DEFAULT_MAX_TOKENS survives only as the documented
        # fallback when capability data is absent (see _resolve_max_tokens).
        self.max_output_tokens = _read_renamed_config(
            self.config, "max_output_tokens", "max_tokens"
        )
        _ctx_raw = self.config.get("context_window")
        self._configured_context_window: int | None = (
            _ctx_raw
            if type(_ctx_raw) is int and _ctx_raw > 0
            else None
        )
        self.supports_vision: bool | None = (
            _parse_config_bool(
                "supports_vision", self.config["supports_vision"], False
            )
            if "supports_vision" in self.config
            else None
        )
        self._endpoint_model_metadata: dict[str, dict[str, Any]] = {}
        self.temperature = self.config.get(
            "temperature", None
        )  # None = not sent (some models don't support it)
        self.reasoning = self.config.get(
            "reasoning", None
        )  # None = not sent (none|low|medium|high|xhigh)
        # Canonical effort config key: "reasoning_effort" (matches the
        # kernel's portable request.reasoning_effort field). Validated at
        # mount — unknown values raise here instead of 400ing mid-session.
        # Normalized to None when absent/blank/"none" (the provisioned
        # ConfigField default) so absence never injects a reasoning param.
        self.reasoning_effort = _resolve_config_reasoning_effort(
            self.config.get("reasoning_effort"),
            self._resolve_model_sync(self.default_model),
        )
        # reasoning.context (GPT-5.6 persisted reasoning): first-class config
        # key, so `context` no longer has to ride inside the LEGACY `reasoning`
        # dict -- which the canonical `reasoning_effort` key outranks, silently
        # dropping the context along with it. Validated at mount.
        #
        # Measured (t8p, gpt-5.6-terra, 2026-09-02, capture root
        # `.amplifier/evaluation/treatment-validation/20260902-t8p-reasoning-context/`):
        # on our stateless manual-replay path (`store=false`, no chaining,
        # reasoning items replayed inline in `input`) the API's effective mode
        # is `all_turns` when the field is absent, and an explicit
        # `context="current_turn"` IS honored -- response echoes
        # `reasoning.context="current_turn"`, 200 completed. So there is a real
        # knob here on exactly the path this provider uses.
        self.reasoning_context: str | None = (
            self.config.get("reasoning_context") or None
        )
        if self.reasoning_context is not None:
            _validate_reasoning_context({"context": self.reasoning_context})
        if self.reasoning_effort is not None and self.reasoning is not None:
            logger.warning(
                "[PROVIDER] Both 'reasoning_effort' and 'reasoning' are set "
                "in config; 'reasoning_effort'=%r (canonical) wins and "
                "'reasoning'=%r is ignored.",
                self.reasoning_effort,
                self.reasoning,
            )
        # Loudness guard against silently-inert config: each recognized-but-
        # removed/inert key gets its own targeted warning naming what to do
        # instead. Never a double warning: these keys are excluded from the
        # generic unknown-key sweep below via _KNOWN_CONFIG_KEYS.
        for _inert_key, _inert_msg in _INERT_CONFIG_KEY_MESSAGES.items():
            if _inert_key in self.config:
                logger.warning(
                    "[PROVIDER] Config key '%s' is %s", _inert_key, _inert_msg
                )
        # Generalized sweep: catch every OTHER unrecognized config key (e.g. a
        # typo like 'promt_cache_retention'), not just the effort family above.
        # `self.EXTRA_KNOWN_CONFIG_KEYS` resolves through the instance's
        # actual class, so a subclass (e.g. AzureOpenAIProvider) that
        # overrides the attribute gets its own keys recognized here too.
        # See `_warn_unknown_config_keys` for the full rationale.
        _warn_unknown_config_keys(self.config, self.EXTRA_KNOWN_CONFIG_KEYS)
        self.reasoning_summary = self.config.get(
            "reasoning_summary", DEFAULT_REASONING_SUMMARY
        )
        # `truncation` defaults to None (omit the field) for cache stability.
        # When the model context fills, OpenAI now returns an explicit error
        # instead of silently rewriting the prefix. Pass
        # `config={"truncation": "auto"}` to opt into the legacy auto-drop
        # behavior.
        self.truncation = self.config.get("truncation", DEFAULT_TRUNCATION)
        self.raw = _parse_config_bool(
            "raw", self.config.get("raw"), False
        )  # Include raw payload in events
        self.timeout = self.config.get("timeout", DEFAULT_TIMEOUT)
        self.hide_dated_models = _parse_config_bool(
            "hide_dated_models",
            _read_renamed_config(self.config, "hide_dated_models", "filtered"),
            True,
        )  # Legacy date-only option; never meant "all model families".
        configured_filters = self.config.get("model_filters")
        self._use_default_recommendations = configured_filters is None
        if configured_filters is not None:
            self._model_filters = ModelFilters.parse(configured_filters)
        elif self._is_local_endpoint():
            self._model_filters = ModelFilters(
                ("*",), (), hide_dated=False, hide_shutdown=False
            )
        else:
            self._model_filters = ModelFilters(
                ("gpt-6*",), (), self.hide_dated_models, hide_shutdown=True
            )

        # Prompt-caching hint parameters (Responses API top-level fields).
        # All three default to None = "don't send the field, use OpenAI's
        # model default". Per-call kwargs override the config default — same
        # pattern as `truncation`.
        #
        # prompt_cache_key: stable per-conversation (or per-tenant+system-prompt)
        #   identifier. OpenAI shards by hash of first ~256 input tokens; setting
        #   a stable key keeps subsequent requests routed to the same machine,
        #   maximizing cache hit rate. Use this instead of the `user` field for
        #   cache-routing per OpenAI's July 2025 guidance (the `user` field is
        #   retained on the API but is no longer the recommended cache signal).
        # prompt_cache_retention: "in_memory" (5–10 min) or "24h" (extended
        #   GPU-local KV storage). Defaults to "24h" so caching is stable
        #   across all models, including gpt-5.4 and below where OpenAI's
        #   server-side default is the much-shorter "in_memory". Models that
        #   reject "24h" (capability flag False) get the field dropped with a
        #   warning. Models that reject "in_memory" (gpt-5.5+) get the same
        #   treatment via the existing helper. Pass None explicitly to fall
        #   back to OpenAI's per-model default.
        # safety_identifier: abuse-tracking signal — the request-side counterpart
        #   to `prompt_cache_key`. Per-end-user value (not per-deployment), which
        #   is why it is intentionally NOT exposed via ConfigField; set it via
        #   per-call kwargs.
        # Empty strings (e.g. from UI form defaults) are coerced to None so we
        # don't send empty-string fields to OpenAI.
        self.prompt_cache_key: str | None = self.config.get("prompt_cache_key") or None
        # prompt_cache_retention defaults to "24h" so non-gpt-5.5 models get
        # extended GPU-local KV storage instead of OpenAI's per-model
        # in_memory default (5–10 min). Use `dict.get(..., DEFAULT)` so an
        # explicit `None` in config is preserved as "let OpenAI pick the
        # model default" rather than overridden. Empty string is coerced to
        # None to match the established UI-form pattern.
        if "prompt_cache_retention" in self.config:
            _retention = self.config.get("prompt_cache_retention")
        elif self._is_local_endpoint():
            _retention = None
        else:
            _retention = DEFAULT_PROMPT_CACHE_RETENTION
        self.prompt_cache_retention: str | None = _retention if _retention else None
        # prompt_cache_options (GPT-5.6): {"mode": "implicit"|"explicit", "ttl": "30m"}.
        # Keep implicit caching for requests without eligible tool results.
        # Automatic Luna/Terra boundaries do not make explicit-only caching safe
        # session-wide. Per-call overrides remain the caller's responsibility.
        self.prompt_cache_options: dict | None = (
            self.config.get("prompt_cache_options") or None
        )
        if self.prompt_cache_options is not None:
            _validate_prompt_cache_options(self.prompt_cache_options)
            if self.prompt_cache_options.get("mode") == "explicit":
                logger.warning(
                    "[PROVIDER] Configured prompt_cache_options.mode='explicit' "
                    "cannot guarantee a breakpoint on every request. Explicit mode "
                    "with zero breakpoints disables prompt "
                    "caching entirely (~10x input-cost regression). Dropping 'mode'; "
                    "implicit caching is used. 'ttl' passes through unchanged."
                )
                self.prompt_cache_options = {
                    k: v for k, v in self.prompt_cache_options.items() if k != "mode"
                } or None
        self.safety_identifier: str | None = (
            self.config.get("safety_identifier") or None
        )
        # text.verbosity (GPT-5.6): "low" | "medium" | "high". Wrapped into the
        # Responses API `text` object at request time. None = do not send.
        self.text_verbosity: str | None = self.config.get("text_verbosity") or None

        # tool_search (OPENAI-ONLY). DESIGN.md w3 §2.2(a):
        #
        #   tool_search:
        #     mode: off | namespaced     # default off
        #     namespaces: [{name, description, members}, ...]
        #     always_loaded: [bash, todo]
        #
        # "off" is the shipped behaviour and MUST stay byte-identical: the
        # namespaced branch is reached only when the flag is explicitly set, so
        # a default-config request produces the exact same `tools` array it
        # produced before this feature existed.
        # tests/test_tool_search_namespaces.py asserts that byte-identity by
        # value AND by sha256 rather than assuming it.
        #
        # "namespaced" groups the roster into namespaces with
        # `defer_loading: true` and adds `{"type": "tool_search"}`. There is
        # deliberately no "flat" mode -- see _tool_search.py for the measured
        # 1,270-vs-7,573-token reason.
        _tool_search_cfg = self.config.get("tool_search") or {}
        if not isinstance(_tool_search_cfg, dict):
            raise ToolSearchConfigError(
                "tool_search must be a mapping with a 'mode' key "
                f"(off | namespaced); got {type(_tool_search_cfg).__name__}."
            )
        self.tool_search_mode: str = validate_tool_search_mode(
            _tool_search_cfg.get("mode")
        )
        self.tool_search_namespaces = normalize_namespaces(
            _tool_search_cfg.get("namespaces")
        )
        _always = _tool_search_cfg.get("always_loaded")
        self.tool_search_always_loaded: frozenset[str] = frozenset(
            DEFAULT_ALWAYS_LOADED if _always is None else (str(t) for t in _always)
        )
        # Roster snapshot for the mid-session case. A provider instance is
        # mounted per session, so this is session-scoped state by construction.
        # None until the first namespaced request assembles a tools block.
        self._tool_search_roster: frozenset[str] | None = None
        self._tool_search_extra: dict[str, dict[str, Any]] = {}
        # Set by _convert_tools_from_request, consumed in the same request
        # assembly a few lines later. None whenever there is nothing to append.
        self._pending_additional_tools_item: dict[str, Any] | None = None
        if self.tool_search_mode == TOOL_SEARCH_MODE_NAMESPACED:
            logger.info(
                "[PROVIDER] tool_search.mode=namespaced (OpenAI-only). "
                "Namespaces: %s. Always-loaded: %s.",
                ", ".join(ns["name"] for ns in self.tool_search_namespaces),
                ", ".join(sorted(self.tool_search_always_loaded)) or "(none)",
            )

        # D2: how much prior reasoning to replay inline on stateless requests.
        #   "turn" (default) -- assistant turns since the last user message. Preserves
        #                      the in-flight tool loop (README "single turn" guidance)
        #                      at flat cost, independent of conversation length.
        #   "all"            -- every turn's reasoning. Unbounded growth; ~1,200 chars
        #                      per blob, >50% of payload by turn 4 in live probing.
        #                      This was the pre-fix behavior on the stateless path.
        #   "none"           -- no inline reasoning replay. Escape hatch only.
        # Not exposed as a ConfigField -- it is a tuning knob, not a deployment
        # decision, and the wizard is already dense. Same precedent as
        # `safety_identifier`.
        _scope = self.config.get("reasoning_replay_scope", "turn")
        if _scope not in ("turn", "all", "none"):
            logger.warning(
                "[PROVIDER] Unknown reasoning_replay_scope=%r; falling back to 'turn'. "
                "Valid: turn | all | none.",
                _scope,
            )
            _scope = "turn"
        self.reasoning_replay_scope: str = _scope

        # Deep research / background mode configuration
        self.poll_interval = self.config.get("poll_interval", DEFAULT_POLL_INTERVAL)
        self.background_timeout = self.config.get(
            "background_timeout", DEFAULT_BACKGROUND_TIMEOUT
        )

        # Ceiling on how long close() will wait for the HTTP client to shut
        # down before abandoning it. Bounds session cleanup against a wedged
        # httpx transport whose close() never returns. See close().
        self.close_timeout = float(
            self.config.get("close_timeout", DEFAULT_CLOSE_TIMEOUT)
        )

        # Provider priority for selection (lower = higher priority)
        self.priority = self.config.get("priority", 100)

        # Long context flag — when False (default), GPT-5.4 reports 272K context
        # (the pricing threshold) instead of the full 1,050K window, keeping costs
        # predictable.  Set to True to advertise the full context window.
        self.enable_long_context = _parse_config_bool(
            "enable_long_context", self.config.get("enable_long_context"), False
        )

        # Streaming flag — when True (default), uses client.responses.stream() with
        # chunked HTTP transport to prevent timeouts on large context requests.
        # This is NOT progressive token streaming to the user; it collects the complete
        # response before returning, matching what the Anthropic provider does.
        # Set to False to use the blocking create() path (useful for tests / compat).
        self.auto_continue = _parse_config_bool(
            "auto_continue", self.config.get("auto_continue", True), True
        )
        self.use_streaming = _parse_config_bool(
            "use_streaming", self.config.get("use_streaming"), True
        )

        # Retry configuration — delegates to shared retry_with_backoff() from amplifier-core.
        self._retry_config = RetryConfig(
            max_retries=int(self.config.get("max_retries", 5)),
            initial_delay=float(self.config.get("min_retry_delay", 1.0)),
            max_delay=float(self.config.get("max_retry_delay", 60.0)),
            jitter=_parse_config_bool(
                "retry_jitter", self.config.get("retry_jitter"), True
            ),
        )

        # Track tool call IDs that have been repaired with synthetic results.
        # This prevents infinite loops when the same missing tool results are
        # detected repeatedly across LLM iterations (since synthetic results
        # are injected into request.messages but not persisted to message store).
        self._repaired_tool_ids: set[str] = set()

        # Apply patch native mode detection — set during tool conversion
        self._apply_patch_native = False
        self._native_call_ids: set[str] = set()
        # Maps call_id -> native tool type ("computer", etc.) for call_ids in
        # _native_call_ids. Only populated for native types that need a
        # different result envelope than apply_patch's default
        # (apply_patch_call_output); absence of an entry means "apply_patch",
        # preserving existing behavior/tests untouched.
        self._native_call_types: dict[str, str] = {}
        self._add_cost = add_cost or (lambda cost: None)

        # Process-wide concurrency gate.
        # Limits how many API calls this process has in-flight simultaneously,
        # shared across ALL provider instances (parent + delegated child sessions).
        # This prevents blast patterns (e.g. parallel: true recipes spawning 20+
        # concurrent calls) that trigger Cloudflare bot-detection on api.openai.com.
        # Set to 0 to disable the semaphore entirely.
        self._max_concurrent_requests = int(
            self.config.get("max_concurrent_requests", 5)
        )

        # extra_request_params: the documented escape hatch for Responses API
        # parameters this provider does not model (including `store`, which
        # is otherwise managed automatically). Merged into `params` LAST, so
        # it overrides every value the provider computed -- deliberately.
        # Never a ConfigField; settings-only.
        _extra = self.config.get("extra_request_params") or {}
        if not isinstance(_extra, dict):
            # ValueError (not TypeError) is the mount-time config-validation
            # contract this module uses everywhere (mirrors _parse_config_bool
            # / _resolve_config_reasoning_effort); the wizard/tests key on it.
            raise ValueError(  # noqa: TRY004
                f"Invalid config 'extra_request_params'={_extra!r} for "
                f"provider-openai: must be a mapping of Responses API "
                f"parameter names to values (got {type(_extra).__name__}). "
                f"Fix the provider config (settings.yaml / bundle config "
                f"block)."
            )
        self.extra_request_params: dict[str, Any] = dict(_extra)
        # Keys already warned about, so a long session never repeats itself.
        # A set (not a one-shot bool) because the primary request and the
        # continuation request build different param sets -- a collision
        # that only occurs on continuation must still be reported exactly
        # once, not hidden.
        self._extra_params_warned_keys: set[str] = set()
        self._astra_legacy_retention_warned = False
        # Per-model scalar-only observations: (max raw-token/byte ratio,
        # serialized bytes, raw gross input tokens). Never retain a prompt.
        self._budget_calibration: dict[str, tuple[float, int, int]] = {}
        # Models for which this provider has already warned that a cold,
        # oversized request will be sent for authoritative API validation.
        # This stays in-memory and is bounded to one scalar model id per model.
        self._budget_uncalibrated_warned_models: set[str] = set()
        self._budget_nontext_warned_models: set[str] = set()
        from ._lifecycle import shutdown_date

        resolved_default = self._resolve_model_sync(self.default_model)
        retirement = shutdown_date(resolved_default)
        if retirement is not None and self._is_direct_openai():
            logger.warning(
                "[PROVIDER] Explicit model pin %r has OpenAI shutdown_date=%s. "
                "The pin is preserved; select a replacement explicitly.",
                resolved_default, retirement,
            )

    def _prepare_gpt_6_params(self, params: dict[str, Any]) -> None:
        """Apply exact-model final-wire rules; retain this internal call seam."""
        from ._capabilities import GPT_6_2_MODELS, GPT_6_3_MODELS

        body = params.get("extra_body")
        body_map = body if isinstance(body, dict) else {}
        for candidate_model in (params.get("model"), body_map.get("model")):
            if isinstance(candidate_model, str) and not self._is_resolved_literal_model(
                candidate_model
            ):
                raise kernel_errors.InvalidRequestError(
                    f"Model pattern {candidate_model!r} matched no available or fallback models.",
                    provider=self.name,
                    model=candidate_model,
                    status_code=400,
                    retryable=False,
                )
        if isinstance(body, dict) and any(
            isinstance(model, str) and model in GPT_6_2_MODELS | GPT_6_3_MODELS
            for model in (params.get("model"), body.get("model"))
        ):
            # The SDK overlays extra_body last. Validate that actual identity
            # and values, not a superseded pre-overlay reasoning/model pair.
            effective = {**params, **body}
            effective.pop("extra_body", None)
            self._prepare_gpt_6_params(effective)
            # Budget ceilings and compaction identity must use the model that
            # the SDK will actually submit, not the superseded connection pin.
            params["model"] = effective["model"]
            for field in ("prompt_cache_retention", "temperature", "top_p",
                          "top_logprobs", "logprobs", "include"):
                if field not in effective:
                    params.pop(field, None)
                    body.pop(field, None)
                elif field in body:
                    body[field] = effective[field]
                elif field in params:
                    params[field] = effective[field]
            return
        model = params.get("model")
        _validate_gpt_5_5_pro_effort(model, params.get("reasoning"))
        policy = get_request_policy(model)
        if model in GPT_6_3_MODELS and params.get("prompt_cache_retention") is not None:
            raise kernel_errors.InvalidRequestError(
                "GPT-6.3 Astra does not support prompt_cache_retention; remove it "
                "and use prompt_cache_options.ttl='30m' or '12h'."
            )
        legacy_retention = (
            params.pop("prompt_cache_retention", None) if policy.cache_ttls else None
        )
        if legacy_retention is not None and not self._astra_legacy_retention_warned:
            self._astra_legacy_retention_warned = True
            self._assembly_log(
                "warning",
                "[PROVIDER] Dropping prompt_cache_retention=%r for %s; "
                "it is unsupported. Use prompt_cache_options.ttl instead "
                "('30m' or '12h').",
                legacy_retention,
                model,
            )
        _validate_gpt_6_params(params)

    def _prepare_computer_images(self, params, request, **kwargs):
        from .compaction import KEY
        from .computer_images import prepare_computer_images

        source_tools = [*(request.tools or []), *(kwargs.get("tools") or [])]
        protected = any(
            any(
                item.get("type") in {"computer_call", "computer_call_output"}
                for item in (message.metadata or {}).get(KEY, {}).get("output", [])
            )
            for message in request.messages
        )
        return prepare_computer_images(
            params, source_tools, protected_computer_history=protected
        )

    def _merge_extra_request_params(self, params: dict[str, Any]) -> None:
        """Merge config `extra_request_params` into *params*, user-wins.

        This is the documented escape hatch for Responses API parameters
        this provider does not model (including `store`, which is
        otherwise managed automatically). It is applied LAST, so it
        overrides every value the provider computed -- deliberately.
        Whoever sets it owns the consequences: an unknown or malformed
        parameter is an API 400, not a provider bug.

        Clobbers are warned once per key per provider instance, naming the
        keys.
        """
        extra_params = self._resolved_extra_request_params()
        if not extra_params:
            return
        clobbered = sorted(
            k
            for k in extra_params
            if k in params and k not in self._extra_params_warned_keys
        )
        if clobbered:
            self._extra_params_warned_keys.update(clobbered)
            self._assembly_log(
                "warning",
                "[PROVIDER] extra_request_params overrides provider-computed "
                "request parameter(s): %s. This is intentional and supported -- "
                "you own the consequences (a rejected value surfaces as an API "
                "400, not a provider error).",
                ", ".join(clobbered),
            )
        # SDK timeout controls transport rather than the JSON request. Resolve
        # it separately so token counting/calibration never serializes it.
        params.update({key: value for key, value in extra_params.items()
                       if key != "timeout"})

    def _assembly_log(self, level: str, message: str, *args: Any) -> None:
        """Record assembly diagnostics when planning; otherwise log immediately."""
        records = getattr(self, "_assembly_log_records", None)
        if records is None:
            getattr(logger, level)(message, *args)
        else:
            records.append((level, message, args))

    @staticmethod
    def _emit_assembly_logs(records: list[tuple[str, str, tuple[Any, ...]]]) -> None:
        """Emit diagnostics recorded by a completed live assembly transaction."""
        for level, message, args in records:
            getattr(logger, level)(message, *args)

    @staticmethod
    def _serialized_input_bytes(params: dict[str, Any]) -> int:
        """Return a stable byte count for a fully assembled Responses payload."""
        try:
            return len(
                json.dumps(
                    params, ensure_ascii=False, sort_keys=True, separators=(",", ":")
                ).encode("utf-8")
            )
        except (TypeError, ValueError) as exc:
            raise kernel_errors.InvalidRequestError(
                "OpenAI request budget could not serialize the assembled request "
                f"({type(exc).__name__}); refusing an unchecked SDK dispatch.",
                provider="openai",
            ) from exc

    def _budget_input_limit(self, params: dict[str, Any]) -> int:
        """Return the model-specific input allowance for *params*."""
        model = params.get("model")
        if not isinstance(model, str) or not model:
            raise kernel_errors.ContextLengthError(
                "OpenAI request budget cannot determine an assembled model.",
                provider=self.name,
            )
        caps = get_capabilities(model)
        context_window, max_output_ceiling, default_output = self._effective_model_limits(
            model
        )
        # Direct SDK callers may omit an output cap. Reserve the model's full
        # advertised output capability without changing their wire parameters.
        output = params.get(
            "max_output_tokens", default_output or DEFAULT_MAX_TOKENS
        )
        if isinstance(output, bool) or not isinstance(output, int) or output < 0:
            raise kernel_errors.ContextLengthError(
                "OpenAI request budget requires a nonnegative integer max_output_tokens.",
                provider=self.name,
            )
        if max_output_ceiling and output > max_output_ceiling:
            raise kernel_errors.ContextLengthError(
                f"OpenAI max_output_tokens={output} exceeds the model output "
                f"ceiling ({max_output_ceiling}, model={model}).",
                provider=self.name,
            )
        # Total context, independent input ceiling and price threshold are
        # different constraints. Output consumes total context, not the input
        # ceiling or the standard-price threshold.
        allowance = context_window - output
        if caps.max_input_tokens is not None:
            allowance = min(allowance, caps.max_input_tokens)
        if not self.enable_long_context and caps.long_context_pricing_threshold:
            allowance = min(allowance, caps.long_context_pricing_threshold)
        allowance -= 4096
        if allowance <= 0:
            raise kernel_errors.ContextLengthError(
                "OpenAI request has no input allowance after its output reserve "
                f"(model={model}, context={context_window}, output={output}).",
                provider=self.name,
            )
        return allowance

    @staticmethod
    def _has_nontext_budget_input(params: dict[str, Any]) -> bool:
        """Identify typed media only at Responses input-content positions.

        Image/file transport bytes and model input tokens have no stable ratio.
        Do not scan arbitrary dictionaries or strings: tool schemas, arguments,
        and text quoting a data URL remain text for the local budget guard.
        """
        items = params.get("input")
        if not isinstance(items, (list, tuple)):
            return False
        for item in items:
            if not isinstance(item, dict):
                continue
            item_type = item.get("type")
            if item_type in (None, "message") and item.get("role") in (
                "user",
                "system",
                "developer",
                "assistant",
            ):
                content = item.get("content")
            elif item_type in ("function_call_output", "custom_tool_call_output"):
                content = item.get("output")
            elif item_type == "computer_call_output":
                output = item.get("output")
                if (
                    isinstance(output, dict)
                    and output.get("type") == "computer_screenshot"
                ):
                    return True
                continue
            else:
                continue
            if isinstance(content, (list, tuple)) and any(
                isinstance(block, dict)
                and block.get("type") in ("input_image", "input_file")
                for block in content
            ):
                return True
        return False

    def _estimated_input_tokens(
        self, params: dict[str, Any], *, serialized_bytes: int | None = None
    ) -> tuple[int, int]:
        """Return a text-only estimate and serialized UTF-8 bytes for *params*."""
        if serialized_bytes is None:
            serialized_bytes = self._serialized_input_bytes(params)
        model = params.get("model")
        observation = self._budget_calibration.get(model)
        if observation is None:
            return serialized_bytes, serialized_bytes
        ratio, previous_bytes, previous_gross = observation
        estimated = math.ceil(serialized_bytes * max(ratio, 0.25) * 1.10)
        if serialized_bytes > previous_bytes:
            delta_rate = max(ratio * 1.10, 0.55)
            estimated = max(
                estimated,
                previous_gross + math.ceil((serialized_bytes - previous_bytes) * delta_rate),
            )
        return estimated, serialized_bytes

    def _budget_attribution(self, params: dict[str, Any]) -> str:
        """Describe scalar component sizes without retaining or exposing payload text."""
        input_items = params.get("input")
        tools = params.get("tools")
        instruction_bytes = len(str(params.get("instructions", "")).encode("utf-8"))
        input_bytes = self._serialized_input_bytes({"input": input_items})
        tools_bytes = self._serialized_input_bytes({"tools": tools})
        input_count = len(input_items) if isinstance(input_items, list) else 1
        tools_count = len(tools) if isinstance(tools, list) else 0
        return (
            f"instruction_bytes={instruction_bytes}, input_items={input_count}, "
            f"input_bytes={input_bytes}, tools={tools_count}, tools_bytes={tools_bytes}"
        )

    @staticmethod
    def _merge_request_options(
        request_options: Mapping[str, Any] | None, kwargs: Mapping[str, Any]
    ) -> dict[str, Any]:
        """Merge Loop options beneath direct legacy keyword overrides."""
        if request_options is not None and not isinstance(request_options, Mapping):
            raise ValueError("request_options must be a mapping or None")
        merged = dict(request_options or {})
        merged.update(kwargs)
        return merged

    def _uses_standard_openai_endpoint(self) -> bool:
        """Whether this exact base-provider instance uses api.openai.com/v1."""
        # Subclasses commonly adapt Azure and proxy routes. They must opt into
        # their own proven counter rather than inheriting this API claim.
        if type(self) is not OpenAIProvider:
            return False
        return self._has_standard_openai_endpoint()

    def _has_standard_openai_endpoint(self) -> bool:
        """Check the actual route, including the native transport's client."""
        if self._client is not None:
            # An injected client is the actual dispatch path. Its endpoint is
            # therefore authoritative, even when config or the environment
            # describes a standard route. A missing client URL is unknown, so
            # fail closed rather than claim OpenAI's native counter for it.
            endpoint = getattr(self._client, "base_url", None)
            if endpoint is None:
                return False
        else:
            endpoint = self.base_url or os.environ.get("OPENAI_BASE_URL")
        if endpoint is None:
            return True
        try:
            parsed = urlparse(str(endpoint))
            return (
                parsed.scheme == "https"
                and parsed.hostname == "api.openai.com"
                and parsed.port in (None, 443)
                and parsed.username is None
                and parsed.password is None
                and parsed.path in ("/v1", "/v1/")
                and not (parsed.params or parsed.query or parsed.fragment)
            )
        except ValueError:
            return False

    def _is_local_endpoint(self) -> bool:
        """Whether this provider targets a local loopback endpoint."""
        if self._client is not None:
            endpoint = getattr(self._client, "base_url", None)
        else:
            endpoint = self.base_url or os.environ.get("OPENAI_BASE_URL")
        if endpoint is None:
            return False
        try:
            parsed = urlparse(str(endpoint))
            return (parsed.hostname or "").lower() in {"localhost", "127.0.0.1", "::1"}
        except ValueError:
            return False

    def _effective_model_limits(self, model: str) -> tuple[int, int | None, int]:
        """Return (context_window, max_output_ceiling, default_output_tokens) for *model*."""
        caps = get_capabilities(model)
        if caps.family != "unknown":
            return caps.context_window, caps.max_output_tokens, caps.max_output_tokens
        endpoint_meta = self._endpoint_model_metadata.get(model, {})
        context_window = (
            self._configured_context_window
            or endpoint_meta.get("context_window")
            or caps.context_window
        )
        endpoint_max_out = endpoint_meta.get("max_output_tokens") or None
        if endpoint_max_out:
            return context_window, endpoint_max_out, endpoint_max_out
        if not self._has_standard_openai_endpoint():
            bounded_default = min(16_384, max(1024, context_window // 4))
            return context_window, None, bounded_default
        return context_window, caps.max_output_tokens, caps.max_output_tokens

    def _chat_image_qualification(self, model: str) -> tuple[bool, bool]:
        """Return (qualified, vision_override) for chat-image projection."""
        if self.name == "openai" and self._has_standard_openai_endpoint():
            return True, False
        if self.name == "openai" and not self._has_standard_openai_endpoint():
            if self.supports_vision is True:
                return True, True
            endpoint_caps = self._endpoint_model_metadata.get(model, {}).get(
                "capabilities", []
            )
            if "vision" in endpoint_caps:
                return True, True
        return False, False

    def _is_direct_openai(self) -> bool:
        """Whether this instance targets the standard direct OpenAI endpoint."""
        return self.name == "openai" and self._has_standard_openai_endpoint()

    def _static_pattern_fallback_models(self) -> tuple[str, ...]:
        """Offline backstop of known active GPT models for direct OpenAI only."""
        if not self._is_direct_openai():
            return ()
        return tuple(sorted(GPT_6_MODELS | GPT_5_6_MODELS))

    @property
    def _discovered_active_models(self) -> tuple[str, ...]:
        return self._pattern_discovery.active_models

    @property
    def _active_models_discovered(self) -> bool:
        return self._pattern_discovery.discovered

    @property
    def _pattern_discovery_attempted(self) -> bool:
        return self._pattern_discovery.attempted

    @property
    def _resolved_model_patterns(self) -> dict[str, str]:
        return self._pattern_discovery.resolved_patterns

    @property
    def _pattern_resolution_lock(self) -> asyncio.Lock:
        return self._pattern_discovery.lock

    def _is_resolved_literal_model(self, model_id: str) -> bool:
        """Return True when ``model_id`` is a concrete ID or verified verbatim catalog ID."""
        if not is_model_pattern(model_id):
            return True
        if self._pattern_discovery.resolved_patterns.get(model_id) == model_id:
            return True
        return (
            self._pattern_discovery.discovered
            and model_id in self._pattern_discovery.active_models
        )

    def _record_discovered_catalog(self, catalog: Mapping[str, object]) -> None:
        """Store full active non-shutdown IDs from a successful catalog fetch."""
        from ._lifecycle import is_shutdown

        direct_openai = self._is_direct_openai()
        active_ids = [
            model_id
            for model_id, reported in catalog.items()
            if not (direct_openai and is_shutdown(model_id, reported=reported))
        ]
        self._pattern_discovery.active_models = tuple(active_ids)
        self._pattern_discovery.discovered = True

    def _clear_discovered_catalog(self) -> None:
        """Drop any stale live active catalog snapshot after a failed fetch."""
        self._pattern_discovery.active_models = ()
        self._pattern_discovery.discovered = False
        self._pattern_discovery.attempted = False

    def _resolve_model_sync_or_none(self, model_id: str) -> str | None:
        """Pure/synchronous glob resolution returning None when unmatched.

        Explicit concrete model IDs (and verbatim matches in the discovered live
        catalog, such as gateway IDs like ``claude-opus-4-6[1m]``) are returned
        untouched. Glob patterns consult:
          1. session-pinned pattern cache (from prior async resolution)
          2. live active models discovered by list_models() (authoritative once discovered)
          3. static offline GPT catalog (direct OpenAI only, before live discovery)
        """
        if not is_model_pattern(model_id):
            return model_id
        if (
            self._pattern_discovery.discovered
            and model_id in self._pattern_discovery.active_models
        ):
            return model_id
        cached = self._pattern_discovery.resolved_patterns.get(model_id)
        if cached is not None:
            return cached
        if self._pattern_discovery.discovered:
            if not self._pattern_discovery.active_models:
                return None
            direct_openai = self._is_direct_openai()
            return resolve_model_pattern(
                model_id,
                self._pattern_discovery.active_models,
                filter_non_chat=direct_openai,
                allow_exact_literal=not direct_openai,
            )
        static_candidates = self._static_pattern_fallback_models()
        if not static_candidates:
            return None
        return resolve_model_pattern(
            model_id,
            static_candidates,
            filter_non_chat=True,
        )

    def _resolve_model_sync(self, model_id: str) -> str:
        """Pure/synchronous resolution for glob model patterns; no network I/O."""
        resolved = self._resolve_model_sync_or_none(model_id)
        return model_id if resolved is None else resolved

    def _extra_model_override_patterns(self) -> tuple[str, ...]:
        """Collect any glob model patterns in extra_request_params / extra_body."""
        if not self.extra_request_params:
            return ()
        patterns: list[str] = []
        top_model = self.extra_request_params.get("model")
        if isinstance(top_model, str) and is_model_pattern(top_model):
            patterns.append(top_model)
        extra_body = self.extra_request_params.get("extra_body")
        if isinstance(extra_body, dict):
            body_model = extra_body.get("model")
            if (
                isinstance(body_model, str)
                and is_model_pattern(body_model)
                and body_model not in patterns
            ):
                patterns.append(body_model)
        return tuple(patterns)

    def _resolved_extra_request_params(self) -> dict[str, Any]:
        """Return extra_request_params with any model glob patterns resolved."""
        if not self.extra_request_params:
            return {}
        if not self._extra_model_override_patterns():
            return self.extra_request_params
        resolved_extra = dict(self.extra_request_params)
        top_model = resolved_extra.get("model")
        if isinstance(top_model, str) and is_model_pattern(top_model):
            resolved_extra["model"] = self._resolve_model_sync(top_model)
        extra_body = resolved_extra.get("extra_body")
        if isinstance(extra_body, dict):
            body_model = extra_body.get("model")
            if isinstance(body_model, str) and is_model_pattern(body_model):
                resolved_extra["extra_body"] = {
                    **extra_body,
                    "model": self._resolve_model_sync(body_model),
                }
        return resolved_extra

    async def _resolve_extra_model_overrides_async(
        self, *, strict: bool = True
    ) -> bool:
        """Resolve any glob patterns in extra_request_params / extra_body."""
        all_resolved = True
        for pattern in self._extra_model_override_patterns():
            resolved = await self._resolve_model_pattern_async(pattern, strict=strict)
            if resolved is None:
                all_resolved = False
        return all_resolved

    async def _warm_active_models_for_patterns(self) -> None:
        """One best-effort catalog fetch to learn live active models for glob patterns.

        Single attempt (no retries) under a short timeout so offline direct
        OpenAI sessions fall back cleanly to the static catalog. Transient
        failures on custom endpoints are not permanently latched so subsequent
        calls can retry discovery. Cancellation does not mark discovery
        attempted so a subsequent call can retry cleanly.
        """
        if self._pattern_discovery.attempted or self._pattern_discovery.discovered:
            return
        try:
            async with asyncio.timeout(10.0):
                if (
                    type(self).list_models is OpenAIProvider.list_models
                    and "list_models" not in self.__dict__
                ):
                    catalog = await self._fetch_model_catalog()
                    self._record_discovered_catalog(catalog)
                else:
                    models = await self.list_models()
                    if not self._pattern_discovery.discovered and isinstance(models, list):
                        from ._lifecycle import is_shutdown

                        direct_openai = self._is_direct_openai()
                        active_ids = [
                            m.id
                            for m in models
                            if isinstance(getattr(m, "id", None), str)
                            and m.id
                            and not (
                                direct_openai
                                and is_shutdown(
                                    m.id,
                                    reported=(getattr(m, "defaults", None) or {}).get(
                                        "shutdown_date"
                                    ),
                                )
                            )
                        ]
                        self._pattern_discovery.active_models = tuple(active_ids)
                        self._pattern_discovery.discovered = True
        except Exception as e:  # noqa: BLE001 -- best-effort discovery with static fallback
            self._clear_discovered_catalog()
            if self._is_direct_openai():
                self._pattern_discovery.attempted = True
            logger.debug(
                "[PROVIDER] Could not refresh active model catalog (%s: %s); "
                "using static fallback models when available.",
                type(e).__name__,
                e,
            )
        else:
            self._pattern_discovery.attempted = True

    async def _resolve_model_pattern_async(
        self, model_id: str, *, strict: bool = True
    ) -> str | None:
        """Resolve a glob model pattern once per provider instance and pin it.

        Concrete IDs are returned verbatim with zero extra network calls.
        Glob patterns discover active models at most once (reusing any prior
        live list_models() discovery), fall back to the static catalog on
        direct OpenAI when offline, and pin the resolved concrete ID for the
        lifetime of this provider instance.

        When ``strict=True`` (inference/count/compaction paths), raises a
        non-retryable ``kernel_errors.InvalidRequestError`` if the pattern
        matches nothing, so raw wildcards never reach the API.
        """
        if not is_model_pattern(model_id):
            return model_id
        cached = self._pattern_discovery.resolved_patterns.get(model_id)
        if cached is not None:
            return cached
        async with self._pattern_discovery.lock:
            cached = self._pattern_discovery.resolved_patterns.get(model_id)
            if cached is not None:
                return cached
            if (
                not self._pattern_discovery.discovered
                and not self._pattern_discovery.attempted
            ):
                await self._warm_active_models_for_patterns()
            resolved = self._resolve_model_sync_or_none(model_id)
            if resolved is not None:
                self._pattern_discovery.resolved_patterns[model_id] = resolved
                if resolved != model_id:
                    logger.info(
                        "[PROVIDER] Resolved model pattern %r -> %r (session-pinned)",
                        model_id,
                        resolved,
                    )
                return resolved
        if strict:
            raise kernel_errors.InvalidRequestError(
                f"Model pattern {model_id!r} matched no available or fallback models.",
                provider=self.name,
                model=model_id,
                status_code=400,
                retryable=False,
            )
        logger.warning(
            "[PROVIDER] Model pattern %r matched no available or fallback models.",
            model_id,
        )
        return None

    async def _pin_default_model_pattern(self) -> str:
        """Resolve and pin a glob ``default_model`` once (typically during mount())."""
        configured = self.default_model
        if not is_model_pattern(configured):
            return configured
        resolved = await self._resolve_model_pattern_async(configured, strict=False)
        if resolved is not None and self._is_resolved_literal_model(resolved):
            self.default_model = resolved
            self.reasoning_effort = _resolve_config_reasoning_effort(
                self.config.get("reasoning_effort"), resolved
            )
            return resolved
        return configured

    def _resolve_request_model(self, request: ChatRequest, override: str | None = None) -> str:
        raw = override or request.model or self.default_model
        return self._resolve_model_sync(raw) if isinstance(raw, str) else raw

    def _tool_output_cache_breakpoints_supported(self, model: str) -> bool:
        """Endpoint owners opt in to their proven wire/deployment capability."""
        return self._has_standard_openai_endpoint() and _supports_tool_output_cache_breakpoints(model)

    def _provider_count_available(self) -> bool:
        """Return whether this instance can honestly advertise native counting."""
        if not self._uses_standard_openai_endpoint():
            return False
        if self._client is not None:
            # An initialized injected client is the actual dispatch boundary;
            # its callable helper is more authoritative than package metadata.
            input_tokens = getattr(
                getattr(self._client, "responses", None), "input_tokens", None
            )
            return callable(getattr(input_tokens, "count", None))
        # Do not construct a client merely to inspect an optional capability.
        # The helper was introduced in the stable 2.6.0 SDK release.
        return _installed_openai_supports_native_input_token_count()

    def _native_count_params(self, params: dict[str, Any]) -> dict[str, Any] | None:
        """Project a finalized Responses payload onto the SDK count contract.

        The counter accepts only its documented input-shaping fields. Unknown
        finalized fields therefore return unavailable rather than silently
        measuring a smaller request than generation will receive.
        """
        unsupported = set(params) - self._COUNT_FIELDS - self._COUNT_IGNORED_CREATE_FIELDS
        if unsupported:
            return None
        return {key: copy.deepcopy(params[key]) for key in self._COUNT_FIELDS if key in params}

    async def _native_input_token_count(
        self, params: dict[str, Any], *, media_guard=None, allow_recovery=True,
    ) -> int | None:
        """Return a count, unavailable capability, or a safe counting failure."""
        raw_model = params.get("model")
        if isinstance(raw_model, str) and is_model_pattern(raw_model):
            resolved_model = await self._resolve_model_pattern_async(
                raw_model, strict=True
            )
            assert resolved_model is not None
            params = {**params, "model": resolved_model}
        if not self._provider_count_available():
            return None
        count_params = self._native_count_params(params)
        if count_params is None:
            return None
        # A budget probe must not initialize or otherwise mutate the live
        # generation client. When it has not been created yet, use and close a
        # short-lived equivalent SDK client for this one official operation.
        count_client = (
            media_guard.sdk_client(params, "provider-count")
            if media_guard is not None else self._client
        )
        temporary_client = count_client is None
        if count_client is None:
            count_client = AsyncOpenAI(api_key=self._api_key, base_url=self.base_url, max_retries=0)
        counter = getattr(
            getattr(getattr(count_client, "responses", None), "input_tokens", None),
            "count",
            None,
        )
        if not callable(counter):
            if temporary_client:
                await count_client.close()
            return None
        from ._token_count import TokenCountError, count_tokens

        try:
            if media_guard is not None:
                return await count_tokens(
                    count_client, count_params,
                    before_attempt=lambda: media_guard.validate(params, "provider-count"),
                )
            return await count_tokens(count_client, count_params)
        except TokenCountError as error:
            # A refresh after generation started must never invite a replay of
            # that generation, either in our retry loop or in the host.
            if not allow_recovery:
                error.retryable = False
            try:
                hooks = getattr(self.coordinator, "hooks", None)
                if hooks is not None:
                    await hooks.emit(
                        "provider:token_count_failed",
                        {
                            "provider": self.name,
                            "operation": "responses.input_tokens.count",
                            "count_failure": dict(error.count_failure),
                            "outer_retryable": error.retryable,
                        },
                    )
            except Exception:
                logger.warning("Could not emit token count failure event.")
            # Re-raise outside the observer handler so its exception (which may
            # contain private data) cannot become the count failure's context.
            raise
        finally:
            if temporary_client or media_guard is not None:
                await count_client.close()

    def _budget_decision(
        self,
        params: dict[str, Any],
        *,
        context_estimate: int,
        estimated_input_tokens: int,
        measurement: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Build the established budget envelope from one validated count."""
        allowance = self._budget_input_limit(params)
        estimated = max(0, int(estimated_input_tokens))
        if estimated <= allowance:
            target = context_estimate
        elif context_estimate <= 0:
            target = 0
        else:
            target = min(
                context_estimate - 1,
                max(1, math.floor(context_estimate * allowance / estimated) - 1),
            )
        decision: dict[str, Any] = {
            "estimated_input_tokens": estimated,
            "input_limit_tokens": int(allowance),
            "max_output_tokens": int(params["max_output_tokens"]),
            "context_token_budget": target,
        }
        if measurement is not None:
            decision["measurement"] = measurement
        decision.update(self._budget_window_metadata(params))
        return decision

    def _budget_window_metadata(self, params: dict[str, Any]) -> dict[str, int]:
        """Report exact-model facts, never reconstruct a window from allowances."""
        # This fact is independent of counting support. The native transport
        # wrapper also owns OpenAI model IDs, but uses the legacy budget branch.
        if self.name != "openai" or not self._has_standard_openai_endpoint():
            return {}
        # The SDK applies extra_body after named fields. Do not attach a window
        # to a pre-overlay budget identity that the final wire can replace.
        body = params.get("extra_body", {})
        if not isinstance(body, dict) or (
            "model" in body
            and (not isinstance(body["model"], str) or body["model"] != params["model"])
        ):
            return {}
        window = get_known_context_window(params["model"])
        return {"context_window_tokens": window} if window is not None else {}

    def _assemble_initial_responses_params_stateful(
        self, request: ChatRequest, *, restore_state: bool, **kwargs: Any
    ) -> dict[str, Any]:
        """Assemble initial Responses params against this isolated state snapshot.

        Callers that need a pure assembly transaction provide an isolated provider
        copy and set ``restore_state=False``. The retained stateful mode exists
        only for compatibility with direct internal callers during this refactor.
        """
        saved_state = (
            self._pending_additional_tools_item,
            self._tool_search_roster,
            copy.deepcopy(self._tool_search_extra),
            self._apply_patch_native,
            set(self._native_call_ids),
            dict(self._native_call_types),
            set(self._extra_params_warned_keys),
            self._astra_legacy_retention_warned,
        )
        try:
            message_list = list(request.messages)
            system_msgs = [m for m in message_list if m.role == "system"]
            developer_msgs = [m for m in message_list if m.role == "developer"]
            conversation = [
                m for m in message_list if m.role in ("user", "assistant", "tool")
            ]
            model_name = self._resolve_request_model(request, kwargs.get("model"))
            stable_system_text, instructions = self._partition_system_messages(
                system_msgs, model_name
            )
            # Route stable GPT-6.2/6.3 system text through `messages` as a
            # cached developer prefix item so stateless calls place it at
            # input[0] (cacheable per OpenAI GPT-6.2+ prompt caching docs) and
            # NativeResponsesProvider deduplicates it automatically across
            # `previous_response_id` continuations.
            prefix_msgs: list[dict[str, Any]] = (
                [
                    {
                        "role": "system",
                        "content": stable_system_text,
                        "metadata": {"_cached_developer_prefix": True},
                    }
                ]
                if stable_system_text
                else []
            )
            messages = [
                *prefix_msgs,
                *(m.model_dump() for m in developer_msgs),
                *(m.model_dump() for m in conversation),
            ]
            from .neutral_computer import ordinary_names

            history_tools = self.extra_request_params.get(
                "tools", [*(request.tools or []), *(kwargs.get("tools") or [])]
            )
            if isinstance(self.extra_request_params.get("extra_body"), dict):
                history_tools = self.extra_request_params["extra_body"].get("tools", history_tools)
            background_mode = kwargs.get("background", False)
            if (model_name in DEEP_RESEARCH_MODELS or model_name.startswith(
                ("o3-deep-research", "o4-mini-deep-research")
            )) and not (
                self.name == "openai" and self._has_standard_openai_endpoint()
            ):
                # Retired direct-OpenAI model identity must not opt users into
                # stored background work. Compatible endpoint owners retain it.
                background_mode = kwargs.get("background", True)

            params: dict[str, Any] = {
                "model": model_name,
                "input": self._convert_messages(
                    messages, model=model_name,
                    project_images=False,
                    ordinary_computer_names=frozenset(
                        name for name in ordinary_names(history_tools) if name == "computer"
                    ),
                ),
                "store": bool(background_mode),
            }
            if instructions:
                params["instructions"] = instructions
            if request.max_output_tokens:
                params["max_output_tokens"] = request.max_output_tokens
            else:
                max_tokens = kwargs.get("max_tokens", self.max_output_tokens)
                if max_tokens is None:
                    _, _, default_output = self._effective_model_limits(model_name)
                    max_tokens = (
                        default_output
                        or DEFAULT_MAX_TOKENS
                    )
                params["max_output_tokens"] = max_tokens
            if request.temperature is not None:
                params["temperature"] = request.temperature
            elif temperature := kwargs.get("temperature", self.temperature):
                params["temperature"] = temperature

            reasoning = kwargs.get("reasoning", getattr(request, "reasoning", None))
            if reasoning is None:
                effort = kwargs.get("reasoning_effort") or request.reasoning_effort
                if effort and get_capabilities(model_name).supports_reasoning:
                    reasoning = {"effort": effort, "summary": self.reasoning_summary}
                elif effort:
                    self._assembly_log(
                        "warning",
                        "[PROVIDER] Ignoring 'reasoning_effort'=%r: "
                        "model %s does not support reasoning.",
                        effort,
                        model_name,
                    )
            if reasoning is None and self.reasoning_effort is not None:
                if get_capabilities(model_name).supports_reasoning:
                    reasoning = {
                        "effort": self.reasoning_effort,
                        "summary": self.reasoning_summary,
                    }
                else:
                    self._assembly_log(
                        "warning",
                        "[PROVIDER] Ignoring config 'reasoning_effort'=%r: "
                        "model %s does not support reasoning.",
                        self.reasoning_effort,
                        model_name,
                    )
            if reasoning is None:
                reasoning = self.reasoning
            # Check the effective reasoning before its legacy projection drops
            # extension keys. SDK overrides still win, including the model.
            extras = self._resolved_extra_request_params()
            body = extras.get("extra_body") or {}
            final_model = body.get("model", extras.get("model", model_name))
            if final_model == "gpt-6.3-astra":
                _validate_gpt_6_params({
                    "model": final_model,
                    "reasoning": body.get("reasoning", extras.get("reasoning", reasoning)),
                })
            _validate_reasoning_mode(reasoning)
            _validate_reasoning_context(reasoning)
            if reasoning:
                if isinstance(reasoning, dict):
                    effort = reasoning.get("effort")
                    params["reasoning"] = {}
                    if effort is not None:
                        params["reasoning"]["effort"] = effort
                    elif model_name not in GPT_6_MODELS:
                        params["reasoning"]["effort"] = "medium"
                    params["reasoning"]["summary"] = reasoning.get(
                        "summary", self.reasoning_summary
                    )
                    for key in ("mode", "context"):
                        if reasoning.get(key) is not None:
                            params["reasoning"][key] = reasoning[key]
                else:
                    params["reasoning"] = {
                        "effort": reasoning,
                        "summary": self.reasoning_summary,
                    }

            caps = get_capabilities(model_name)
            active_effort = (
                params.get("reasoning", {}).get("effort")
                if isinstance(params.get("reasoning"), dict)
                else None
            )
            if (
                active_effort != "none"
                and (active_effort is not None or caps.supports_reasoning)
            ):
                params["include"] = kwargs.get(
                    "include", ["reasoning.encrypted_content"]
                )

            tools = list(request.tools) if request.tools else []
            native_tools = kwargs.get("tools", [])
            if native_tools:
                tools.extend(native_tools)
            if tools:
                params["tools"] = self._convert_tools_from_request(tools, model_name)
                params["tool_choice"] = kwargs.get(
                    "tool_choice",
                    request.tool_choice if request.tool_choice is not None else "auto",
                )
                if (
                    self.tool_search_mode == TOOL_SEARCH_MODE_NAMESPACED
                    and params["tool_choice"] not in ("auto", "none")
                    and not any(
                        isinstance(getattr(tool, "model_extra", None), dict)
                        and "computer_use" in tool.model_extra
                        or isinstance(tool, dict) and "computer_use" in tool
                        for tool in tools
                    )
                ):
                    self._assembly_log(
                        "warning",
                        "[PROVIDER] tool_search.mode=namespaced forces "
                        "tool_choice='auto' (requested %r): forcing a tool that "
                        "has not been discovered yet is unspecified.",
                        params["tool_choice"],
                    )
                    params["tool_choice"] = "auto"
                extra_item = self._pending_additional_tools_item
                if (
                    self.tool_search_mode == TOOL_SEARCH_MODE_NAMESPACED
                    and extra_item is not None
                ):
                    params["input"] = [*params["input"], extra_item]
                params["parallel_tool_calls"] = kwargs.get("parallel_tool_calls", True)
                if max_tool_calls := kwargs.get("max_tool_calls"):
                    params["max_tool_calls"] = max_tool_calls

            if truncation := kwargs.get("truncation", self.truncation):
                params["truncation"] = truncation
            if value := kwargs.get("prompt_cache_key", self.prompt_cache_key):
                params["prompt_cache_key"] = value
            retention = kwargs.get(
                "prompt_cache_retention", self.prompt_cache_retention
            ) or None
            # An expert SDK overlay can select Astra from an older connection.
            # Do not mistake that older model's implicit legacy hint for an
            # explicit request. Explicit config/call/extra values still fail.
            extras = self._resolved_extra_request_params()
            final_model = (extras.get("extra_body") or {}).get(
                "model", extras.get("model", model_name)
            )
            if (
                (get_request_policy(model_name).cache_ttls or final_model == "gpt-6.3-astra")
                and "prompt_cache_retention" not in self.config
                and "prompt_cache_retention" not in kwargs
            ):
                retention = None
            if not get_request_policy(model_name).cache_ttls and final_model != "gpt-6.3-astra":
                retention = _drop_unsupported_in_memory_retention(
                    model_name,
                    retention,
                    warning=lambda message, *args: self._assembly_log(
                        "warning", message, *args
                    ),
                )
            if retention is not None:
                params["prompt_cache_retention"] = retention
            if options := kwargs.get(
                "prompt_cache_options", self.prompt_cache_options
            ):
                _validate_prompt_cache_options(options)
                params["prompt_cache_options"] = options
            if safety_identifier := kwargs.get(
                "safety_identifier", self.safety_identifier
            ):
                params["safety_identifier"] = safety_identifier
            if verbosity := kwargs.get("text_verbosity", self.text_verbosity):
                _validate_text_verbosity(verbosity)
                params["text"] = {"verbosity": verbosity}
            if background_mode:
                params["background"] = True
            if kwargs.get("extended_thinking") and "reasoning" not in params:
                from ._capabilities import GPT_6_2_MODELS, GPT_6_3_MODELS

                extras = self._resolved_extra_request_params()
                final_model = (extras.get("extra_body") or {}).get(
                    "model", extras.get("model", model_name)
                )
                params["reasoning"] = {
                    "effort": kwargs.get("reasoning_effort")
                    or (
                        "medium" if final_model in GPT_6_2_MODELS | GPT_6_3_MODELS
                        else self.config.get("reasoning_effort", "high")
                    ),
                    "summary": self.reasoning_summary,
                }
            if (
                self._model_may_reason(model_name)
                and "reasoning" not in params
                and get_capabilities(model_name).default_reasoning_effort is not None
            ):
                params["reasoning"] = {"summary": "auto"}
            if context := kwargs.get("reasoning_context", self.reasoning_context):
                _validate_reasoning_context({"context": context})
                if isinstance(params.get("reasoning"), dict):
                    params["reasoning"].setdefault("context", context)
                else:
                    self._assembly_log(
                        "warning",
                        "[PROVIDER] reasoning_context=%r had no effect: this "
                        "request sends no reasoning parameter (model %s). Set "
                        "reasoning_effort as well, or drop reasoning_context.",
                        context,
                        model_name,
                    )

            configuration_history_input = copy.deepcopy(params["input"])
            self._merge_extra_request_params(params)
            # A request-level cap is an explicit caller safety boundary. Keep
            # it authoritative over provider-wide extra params so a degraded
            # context request cannot silently regain its original reserve.
            if request.max_output_tokens is not None:
                params["max_output_tokens"] = request.max_output_tokens
            from .neutral_computer import compile_request, replay_calls
            endpoint = (
                getattr(self._client, "base_url", None)
                if self._client is not None
                else self.base_url or os.environ.get("OPENAI_BASE_URL")
            )
            # Unknown injected endpoints cannot inherit native vendor support.
            if self._client is not None and endpoint is None:
                endpoint = "unknown"
            params, self._neutral_computer_context = compile_request(
                params, tools, endpoint, replay_calls(messages)
            )
            self._neutral_computer_context["observations"] = self._staged_computer_images
            if request.max_output_tokens is not None:
                params["max_output_tokens"] = request.max_output_tokens
            params = self._prepare_computer_images(params, request, **kwargs)
            self._prepare_gpt_6_params(params)
            from .configuration_updates import validate_request

            updates = validate_request(
                params, messages, original_input=configuration_history_input
            )
            if updates and not self._uses_standard_openai_endpoint():
                raise ValueError("configuration_update requires the documented OpenAI endpoint")
            if self._tool_output_cache_breakpoints_supported(params.get("model")) and isinstance(
                params.get("input"), list
            ):
                params["input"] = _add_tool_output_cache_breakpoints(params["input"])
            return copy.deepcopy(params)
        finally:
            if restore_state:
                (
                    self._pending_additional_tools_item,
                    self._tool_search_roster,
                    self._tool_search_extra,
                    self._apply_patch_native,
                    self._native_call_ids,
                    self._native_call_types,
                    self._extra_params_warned_keys,
                    self._astra_legacy_retention_warned,
                ) = saved_state

    @staticmethod
    def _partition_system_messages(
        system_msgs: list[Any], model_name: str
    ) -> tuple[str | None, str | None]:
        """Partition system messages into (cached_developer_prefix, top_level_instructions).

        On GPT-6.2/6.3, top-level ``instructions`` is appended after ``input``
        and billed uncached, so stable system messages belong at ``input[0]``
        as a ``role: "developer"`` item while ``metadata={"turn_scoped": True}``
        system messages use ``instructions``. Older models keep all system
        messages in top-level ``instructions``.
        """
        if model_name in _CACHED_DEVELOPER_PREFIX_MODELS:
            stable_system_msgs = []
            turn_scoped_system_msgs = []
            for m in system_msgs:
                meta = getattr(m, "metadata", None)
                if isinstance(meta, dict) and meta.get("turn_scoped") is True:
                    turn_scoped_system_msgs.append(m)
                else:
                    stable_system_msgs.append(m)
            stable_text = (
                "\n\n".join(
                    instruction_text(m.model_dump()["content"])
                    for m in stable_system_msgs
                )
                if stable_system_msgs
                else None
            )
            instructions = (
                "\n\n".join(
                    instruction_text(m.model_dump()["content"])
                    for m in turn_scoped_system_msgs
                )
                if turn_scoped_system_msgs
                else None
            )
            return stable_text or None, instructions or None
        instructions = (
            "\n\n".join(
                instruction_text(m.model_dump()["content"]) for m in system_msgs
            )
            if system_msgs
            else None
        )
        return None, instructions or None

    def _cached_developer_prefix_messages(
        self, request: ChatRequest, model_name: str
    ) -> list[dict[str, Any]]:
        """Build the synthetic cached developer prefix item for GPT-6.2/6.3."""
        system_msgs = [m for m in request.messages if m.role == "system"]
        stable_text, _ = self._partition_system_messages(system_msgs, model_name)
        if not stable_text:
            return []
        return [
            {
                "role": "system",
                "content": stable_text,
                "metadata": {"_cached_developer_prefix": True},
            }
        ]

    def _assemble_initial_responses_params(
        self, request: ChatRequest, **kwargs: Any
    ) -> tuple[dict[str, Any], dict[str, Any], list[tuple[str, str, tuple[Any, ...]]]]:
        """Purely plan the initial ChatRequest-to-Responses wire payload.

        The mutable conversion state is copied into a short-lived planner. Its
        prospective state and deferred diagnostics are returned separately, so
        preflight neither mutates this provider nor emits assembly warnings.
        The live path commits both only after successful planning.
        """
        planner = copy.copy(self)
        planner._pending_additional_tools_item = copy.deepcopy(
            self._pending_additional_tools_item
        )
        planner._tool_search_roster = self._tool_search_roster
        planner._tool_search_extra = copy.deepcopy(self._tool_search_extra)
        planner._apply_patch_native = self._apply_patch_native
        planner._native_call_ids = set(self._native_call_ids)
        planner._native_call_types = dict(self._native_call_types)
        planner._extra_params_warned_keys = set(self._extra_params_warned_keys)
        planner._astra_legacy_retention_warned = self._astra_legacy_retention_warned
        planner._assembly_log_records: list[tuple[str, str, tuple[Any, ...]]] = []
        planner._deferred_namespace_warnings: list[tuple[str, ...]] = []
        # Repair receipts deduplicate live events, never the request projection.
        planner._repaired_tool_ids = set()
        from amplifier_core.message_models import Message

        from .neutral_computer import ordinary_names, plan_observations, replay_calls

        originals = [m.model_dump() for m in request.messages]
        replay = replay_calls(originals)
        plan_observations(originals, replay)
        effective_model = self._resolve_request_model(request, kwargs.get("model"))
        history_model = effective_model
        extra_params = self._resolved_extra_request_params()
        effective_model = extra_params.get("model", effective_model)
        effective_model = (extra_params.get("extra_body") or {}).get("model", effective_model)
        from .compaction import KEY

        if effective_model != history_model and any(
            KEY in (message.get("metadata") or {}) for message in originals
        ):
            # Conversion would expand an opaque window using history_model
            # before the expert override changes its wire identity. Require
            # the host's explicit checkpoint handoff/rebuild instead.
            raise kernel_errors.InvalidRequestError(
                "Model-changing request overrides cannot replay compacted history; "
                "rebuild from original history or use a qualified checkpoint handoff."
            )
        history_tools = self.extra_request_params.get(
            "tools", [*(request.tools or []), *(kwargs.get("tools") or [])]
        )
        if isinstance(self.extra_request_params.get("extra_body"), dict):
            history_tools = self.extra_request_params["extra_body"].get("tools", history_tools)
        # Membership is repeated across historical calls; do not consume the
        # generator per call or require escaped roster names to be hashable.
        history_ordinary_names = tuple(ordinary_names(history_tools))
        img_qualified, img_vision_override = self._chat_image_qualification(effective_model)
        request = request.model_copy(update={"messages": [
            Message.model_validate(m) for m in project_chat_images(
                originals, model=effective_model,
                qualified=img_qualified,
                native_ids=set(self._native_call_ids) | set(replay), strict_direct=True,
                ordinary_names=history_ordinary_names,
                vision_override=img_vision_override,
            )
        ]})
        request, repairs = planner._plan_tool_repairs(request)

        params = planner._assemble_initial_responses_params_stateful(
            request, restore_state=False, **kwargs
        )
        state = {
            "repairs": repairs,
            "computer_images": planner._staged_computer_images,
            "neutral_computer_context": planner._neutral_computer_context,
            "pending_additional_tools_item": planner._pending_additional_tools_item,
            "tool_search_roster": planner._tool_search_roster,
            "tool_search_extra": planner._tool_search_extra,
            "apply_patch_native": planner._apply_patch_native,
            "native_call_ids": planner._native_call_ids,
            "native_call_types": planner._native_call_types,
            "extra_params_warned_keys": planner._extra_params_warned_keys,
            "astra_legacy_retention_warned": planner._astra_legacy_retention_warned,
            "namespace_warnings": planner._deferred_namespace_warnings,
        }
        return params, state, planner._assembly_log_records

    def _commit_initial_assembly_state(self, state: dict[str, Any]) -> None:
        """Commit the state produced by a successful live assembly transaction."""
        self._pending_additional_tools_item = state["pending_additional_tools_item"]
        self._tool_search_roster = state["tool_search_roster"]
        self._tool_search_extra = state["tool_search_extra"]
        self._apply_patch_native = state["apply_patch_native"]
        self._native_call_ids = state["native_call_ids"]
        self._native_call_types = state["native_call_types"]
        self._extra_params_warned_keys = state["extra_params_warned_keys"]
        self._astra_legacy_retention_warned = state["astra_legacy_retention_warned"]
        if state["repairs"]:
            self._repaired_tool_ids.update(
                repair["tool_call_id"] for repair in state["repairs"]["repairs"]
            )
        for unlisted in state["namespace_warnings"]:
            warn_unlisted_tools(unlisted)

    def _budget_params(self, request: ChatRequest, **kwargs: Any) -> dict[str, Any]:
        """Return the shared, side-effect-free initial Responses payload."""
        params, _, _ = self._assemble_initial_responses_params(request, **kwargs)
        return params

    def get_media_request_support_for_request(
        self, *, request: ChatRequest, model: str,
        request_options: Mapping[str, Any] | None = None,
    ) -> dict:
        """Read-only, prehydration indexed facts; never initialize a client."""
        from ._media_request import empty_support, support

        if request_options is not None and not isinstance(request_options, Mapping):
            return empty_support()
        try:
            resolved_model = (
                self._resolve_model_sync(model) if isinstance(model, str) else model
            )
            return support(self, request, resolved_model, dict(request_options or {}))
        except (TypeError, ValueError, AttributeError):
            return empty_support()

    def request_budget(
        self,
        request: ChatRequest,
        *,
        context_estimate: int,
        request_options: Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any] | Awaitable[dict[str, Any] | None] | None:
        """Return an awaitable native decision or a synchronous legacy estimate.

        The awaitable resolves to ``None`` when the optional native count is
        unsupported. Failed count operations raise a safe TokenCountError after
        bounded counting-only retries. No model generation or state mutation occurs.
        """
        if isinstance(context_estimate, bool) or not isinstance(context_estimate, int):
            # Keep the established ValueError contract for every invalid estimate.
            raise ValueError("context_estimate must be a nonnegative integer")  # noqa: TRY004
        if context_estimate < 0:
            raise ValueError("context_estimate must be a nonnegative integer")
        options = self._merge_request_options(request_options, kwargs)

        metadata = request.metadata or {}
        is_compaction_budget = (
            metadata.get("purpose") == "context-compaction"
            and isinstance(metadata.get("native_compaction_request_context"), bool)
        )
        raw_budget_model = (
            (request.model or self.default_model)
            if is_compaction_budget
            else (options.get("model") or request.model or self.default_model)
        )
        has_unpinned_model_pattern = (
            isinstance(raw_budget_model, str)
            and is_model_pattern(raw_budget_model)
            and raw_budget_model not in self._pattern_discovery.resolved_patterns
        )
        has_unpinned_extra_pattern = any(
            pattern not in self._pattern_discovery.resolved_patterns
            for pattern in self._extra_model_override_patterns()
        )
        if has_unpinned_model_pattern or has_unpinned_extra_pattern:

            async def resolve_and_budget() -> dict[str, Any] | None:
                if has_unpinned_model_pattern:
                    await self._resolve_model_pattern_async(
                        raw_budget_model, strict=True
                    )
                await self._resolve_extra_model_overrides_async(strict=True)
                result = self._request_budget_resolved(
                    request,
                    context_estimate=context_estimate,
                    options=options,
                    is_compaction_budget=is_compaction_budget,
                )
                return await result if inspect.isawaitable(result) else result

            return resolve_and_budget()

        return self._request_budget_resolved(
            request,
            context_estimate=context_estimate,
            options=options,
            is_compaction_budget=is_compaction_budget,
        )

    def _request_budget_resolved(
        self,
        request: ChatRequest,
        *,
        context_estimate: int,
        options: dict[str, Any],
        is_compaction_budget: bool,
    ) -> dict[str, Any] | Awaitable[dict[str, Any] | None] | None:
        from ._media_request import binding, marked, refused

        if is_compaction_budget:
            from .compaction import operation_params

            if marked(request) or id(request) in getattr(self, "_media_request_bindings", {}):
                raise refused()
            media_guard = None
            # Native dispatch takes its selection from the request. Keep its
            # output reservation for budgeting, outside the input-token count.
            assembled = self._budget_params(request)
            params, _ = operation_params(assembled, request.messages)
            params["max_output_tokens"] = assembled["max_output_tokens"]
        else:
            media_guard = binding(self, request, options)
            params = self._budget_params(request, **options)

        if self._provider_count_available():

            async def native_decision() -> dict[str, Any] | None:
                count = await self._native_input_token_count(
                    params, **({"media_guard": media_guard} if media_guard is not None else {})
                )
                if count is None:
                    if media_guard is not None:
                        raise refused()
                    return None
                if media_guard is not None:
                    media_guard.validate(params, "provider-count")
                return self._budget_decision(
                    params,
                    context_estimate=context_estimate,
                    estimated_input_tokens=count,
                    measurement={
                        "kind": "provider_count",
                        "source": "official.operation",
                        "input_tokens": count,
                    },
                )

            return native_decision()

        if media_guard is not None:
            raise refused()
        serialized_bytes = self._serialized_input_bytes(params)
        allowance = self._budget_input_limit(params)
        if self._has_nontext_budget_input(params):
            # No invented media cost or compaction target when native counting
            # is unavailable. Final dispatch still validates the exact request.
            return None
        estimated, _ = self._estimated_input_tokens(
            params, serialized_bytes=serialized_bytes
        )
        model = params["model"]
        if self._budget_calibration.get(model) is None and estimated > allowance:
            return None
        if estimated <= allowance:
            target = context_estimate
        elif context_estimate <= 0:
            target = 0
        else:
            target = min(
                context_estimate - 1,
                max(1, math.floor(context_estimate * allowance / estimated) - 1),
            )
        return {
            "estimated_input_tokens": max(0, int(estimated)),
            "input_limit_tokens": int(allowance),
            # Additive data for callers that can safely reduce only output
            # reservation before asking a context manager to omit more input.
            "max_output_tokens": int(params["max_output_tokens"]),
            "context_token_budget": max(0, int(target)),
            **self._budget_window_metadata(params),
        }

    def _guard_assembled_params(
        self, params: dict[str, Any], *, native_input_tokens: int | None = None
    ) -> None:
        """Fail before an SDK dispatch when the actual assembled payload is too large."""
        serialized_bytes = self._serialized_input_bytes(params)
        model = params.get("model")
        allowance = self._budget_input_limit(params)
        if native_input_tokens is not None:
            if native_input_tokens <= allowance:
                return
            raise kernel_errors.ContextLengthError(
                "OpenAI request exceeds the native input allowance before dispatch "
                f"(model={model}, input_tokens={native_input_tokens}, "
                f"input_limit_tokens={allowance}, "
                f"{self._budget_attribution(params)}).",
                provider=self.name,
            )
        if self._has_nontext_budget_input(params):
            if model not in self._budget_nontext_warned_models:
                logger.warning(
                    "[PROVIDER] Local byte budget cannot measure non-text input; "
                    "sending request for API validation and API may reject it "
                    "(model=%s, serialized_bytes=%s, input_limit_tokens=%s).",
                    model,
                    serialized_bytes,
                    allowance,
                )
                self._budget_nontext_warned_models.add(model)
            return
        estimate, _ = self._estimated_input_tokens(
            params, serialized_bytes=serialized_bytes
        )
        if estimate <= allowance:
            return
        if self._budget_calibration.get(model) is not None:
            raise kernel_errors.ContextLengthError(
                "OpenAI request exceeds the local input allowance before dispatch "
                f"(model={model}, estimated_input_tokens={estimate}, "
                f"input_limit_tokens={allowance}, serialized_bytes={serialized_bytes}, "
                f"{self._budget_attribution(params)}).",
                provider=self.name,
            )
        if model not in self._budget_uncalibrated_warned_models:
            logger.warning(
                "[PROVIDER] Local budget estimate is uncalibrated; sending request "
                "for API validation and API may reject it "
                "(model=%s, serialized_bytes=%s, input_limit_tokens=%s).",
                model,
                serialized_bytes,
                allowance,
            )
            self._budget_uncalibrated_warned_models.add(model)

    async def _guard_assembled_params_with_provider_count(
        self, params: dict[str, Any], *, media_guard=None, allow_count_recovery=True,
    ) -> int | None:
        """Apply the final-dispatch guard using a fresh native count when possible."""
        native_input_tokens = await self._native_input_token_count(
            params, **({"media_guard": media_guard} if media_guard is not None else {}),
            **({"allow_recovery": False} if not allow_count_recovery else {}),
        )
        if media_guard is not None:
            from ._media_request import refused

            if native_input_tokens is None:
                raise refused()
            media_guard.validate(params, "provider-count")
        self._guard_assembled_params(params, native_input_tokens=native_input_tokens)
        return native_input_tokens

    def _record_budget_calibration(self, params: dict[str, Any], response: Any) -> None:
        """Learn only valid raw Responses gross input usage for the dispatched params."""
        if self._has_nontext_budget_input(params):
            # Gross usage includes media tokens; it cannot calibrate text bytes.
            # Actual response usage/accounting is preserved independently.
            return
        if getattr(response, "status", None) != "completed":
            return
        usage = getattr(response, "usage", None)
        raw_input = getattr(usage, "input_tokens", None)
        if (
            isinstance(raw_input, bool)
            or not isinstance(raw_input, int)
            or raw_input <= 0
        ):
            return
        serialized_bytes = self._serialized_input_bytes(params)
        if serialized_bytes <= 0:
            return
        model = params.get("model")
        if not isinstance(model, str) or not model:
            return
        ratio = raw_input / serialized_bytes
        previous = self._budget_calibration.get(model)
        if previous is not None:
            ratio = max(previous[0], ratio)
        self._budget_calibration[model] = (
            ratio,
            serialized_bytes,
            int(raw_input),
        )

    @property
    def client(self) -> AsyncOpenAI:
        """Lazily initialize the OpenAI client on first access."""
        if self._client is None:
            if self._api_key is None:
                raise ValueError("api_key or client must be provided for API calls")
            from openai import DefaultAsyncHttpxClient

            from ._transport import configure_request

            self._client = AsyncOpenAI(
                api_key=self._api_key, base_url=self.base_url, max_retries=0,
                http_client=DefaultAsyncHttpxClient(
                    event_hooks={"request": [configure_request]},
                ),
            )
        return self._client

    @staticmethod
    def _is_cloudflare_challenge(error: openai.APIStatusError) -> bool:
        """Detect Cloudflare bot-management challenge responses.

        Cloudflare interposes HTML challenge pages (HTTP 403) that look nothing
        like real API errors.  Signals:

        1. The body did not parse as a JSON object/array. (When the SDK
           cannot parse the body as JSON it stores the RAW TEXT in
           ``error.body`` -- a str, NOT None; a parsed error is a dict/list.)
        2. The Content-Type is text/html (not application/json).
        3. The raw response text contains Cloudflare markers.

        Any combination of (1 + 2) or (1 + 3) is sufficient.  If the SDK
        successfully parsed a JSON body, this is a real API error regardless
        of other signals.
        """
        # Only a PARSED JSON body (dict/list) means a genuine, structured
        # API error. When the SDK cannot parse the body as JSON it stores the
        # RAW TEXT in ``error.body`` -- a str, NOT None -- so a "body is not
        # None" guard bails on exactly the HTML challenge pages this exists to
        # catch. Fall through for a str (or absent) body; bail only on parsed
        # JSON.
        body = getattr(error, "body", None)
        if isinstance(body, (dict, list)):
            return False

        # Inspect the raw HTTP response for HTML / Cloudflare signals
        response = getattr(error, "response", None)
        if response is None:
            return False

        content_type = getattr(response, "headers", {}).get("content-type", "").lower()
        if "text/html" in content_type:
            return True

        # Fallback: scan response text for Cloudflare markers (case-insensitive)
        text = (getattr(response, "text", "") or "").lower()
        cf_markers = (
            "just a moment",
            "cf-browser-verification",
            "cloudflare",
            "checking if the site connection is secure",
        )
        return any(marker in text for marker in cf_markers)

    def get_info(self) -> ProviderInfo:
        """Get provider metadata."""
        resolved_default = self._resolve_model_sync(self.default_model)
        caps = get_capabilities(resolved_default)
        if caps.family == "unknown":
            reported_context, _, reported_max_output = self._effective_model_limits(
                resolved_default
            )
        else:
            if self.enable_long_context and caps.long_context_pricing_threshold:
                reported_context = caps.context_window  # 1,050,000 for GPT-5.4
            else:
                reported_context = (
                    caps.long_context_pricing_threshold or caps.context_window
                )
            if caps.max_input_tokens is not None:
                reported_context = min(reported_context, caps.max_input_tokens)
            reported_max_output = caps.max_output_tokens
        provider_capabilities = [
            "streaming",
            "tools",
            "reasoning",
            "batch",
            "json_mode",
            "completion:auto_continue:v1",
        ]
        if self._uses_standard_openai_endpoint():
            provider_capabilities.extend(("prompt-cache:model-scoped", "prompt-cache:top-level-tools-prefix"))
        if self._provider_count_available():
            provider_capabilities.append("request_budget:provider_count")
        from ._single_attempt import CAPABILITY, CAPABILITY_V2, endpoint

        if endpoint(self) is not None:
            provider_capabilities.extend((CAPABILITY, CAPABILITY_V2))
        return ProviderInfo(
            id="openai",
            display_name="OpenAI",
            credential_env_vars=["OPENAI_API_KEY"],
            capabilities=provider_capabilities,
            defaults={
                "model": resolved_default,
                "max_tokens": 16384,
                "temperature": None,
                "timeout": DEFAULT_TIMEOUT,
                "context_window": reported_context,
                "max_output_tokens": reported_max_output,
            },
            config_fields=[
                ConfigField(
                    id="api_key",
                    display_name="API Key",
                    field_type="secret",
                    prompt="Enter your OpenAI API key",
                    env_var="OPENAI_API_KEY",
                ),
                ConfigField(
                    id="base_url",
                    display_name="API Base URL",
                    field_type="text",
                    prompt="API base URL",
                    env_var="OPENAI_BASE_URL",
                    required=False,
                    default="https://api.openai.com/v1",
                ),
                ConfigField(
                    id="reasoning_effort",
                    display_name="Reasoning Effort",
                    field_type="choice",
                    prompt="Reasoning effort — higher is smarter, slower, costlier",
                    choices=["none", "low", "medium", "high", "xhigh", "max"],
                    default="none",
                    required=False,
                    requires_model=True,  # Shown after model selection
                ),
                ConfigField(
                    id="enable_long_context",
                    display_name="Enable long context",
                    field_type="boolean",
                    prompt="Allow requests over 272K input tokens (\u22482\u00d7 cost)",
                    required=False,
                    default="false",
                    requires_model=True,  # NEW -- needed for show_when to see default_model
                    # Exact supported SKU sets; no speculative GPT-6 suffixes.
                    show_when={
                        "default_model": LONG_CONTEXT_MODEL_PATTERN
                    },
                ),
                # NOTE: `safety_identifier` is intentionally NOT exposed as a
                # ConfigField. It is a per-end-user signal, not a per-deployment
                # one — surfacing it in the UI invites operators to set a single
                # global value, which defeats its abuse-tracking purpose. The
                # provider still accepts it via per-call kwargs and (for tests
                # and unusual deployments) via the config dict.
                #
                # NOTE: text_verbosity, prompt_cache_key, and
                # prompt_cache_retention are settings-only now (no
                # ConfigField) -- the wizard was reduced to 4 fields. The
                # config keys still work exactly as before; only the wizard
                # prompt is gone. Set them directly in settings.yaml / the
                # bundle config block if needed.
            ],
        )

    def get_image_generation_info(self) -> dict:
        """Describe optional image setup without mounting or contacting the API."""
        from .images import image_generation_info

        return image_generation_info()

    def get_decision_info(self) -> dict:
        """Describe optional decision setup without creating a client or signing in."""
        if self.name != "openai":
            # Compatible chat providers may inherit this class while owning a
            # different API/auth route. They must opt in through their adapter.
            return {"schema_version": 1, "provider": self.name, "available": False}
        from .decisions import decision_info

        return decision_info()

    def get_image_generation_capabilities(self) -> dict:
        """Describe the optional instance-bound image operation without I/O."""
        from .image_operation import capabilities

        return capabilities(self)

    async def prepare_image_generation(self, request: dict) -> dict:
        """Prepare an image operation without generation or chat mutation."""
        from .image_operation import prepare

        return await prepare(self, request)

    async def generate_image(self, request: dict, *, plan: dict) -> dict:
        """Execute a prepared native image operation, never chat completion."""
        from .image_operation import generate

        return await generate(self, request, plan=plan)

    async def list_image_models(self) -> list[dict]:
        """Discover compatible image models without generating an image."""
        from .images import list_image_models

        return await list_image_models(self)

    async def _request_model_catalog(
        self, request: Callable[[], Awaitable[Any]], *, operation: str = "list_models"
    ) -> Any:
        """Translate catalog errors without echoing remote bodies or credentials."""
        try:
            return await request()
        except openai.RateLimitError as e:
            raise kernel_errors.RateLimitError(
                "OpenAI model catalog rate limit (HTTP 429)",
                provider=self.name,
                status_code=429,
                retryable=True,
            ) from e
        except openai.AuthenticationError as e:
            raise kernel_errors.AuthenticationError(
                "OpenAI model catalog authentication failed",
                provider=self.name,
                status_code=getattr(e, "status_code", 401),
            ) from e
        except openai.APIStatusError as e:
            status = getattr(e, "status_code", 500)
            error_msg = f"OpenAI model catalog request failed (HTTP {status})"
            if status == 403:
                if self._is_cloudflare_challenge(e):
                    logger.warning(
                        "[PROVIDER] Cloudflare challenge detected (HTTP 403 "
                        "with HTML body) on %s(). Treating as "
                        "transient%s.",
                        operation,
                        " -- will retry" if operation == "list_models" else "",
                    )
                    raise kernel_errors.ProviderUnavailableError(
                        "Cloudflare bot challenge (transient 403 with HTML "
                        "body). This typically resolves on retry.",
                        provider=self.name,
                        status_code=403,
                        retryable=True,
                    ) from e
                raise kernel_errors.AccessDeniedError(
                    error_msg,
                    provider=self.name,
                    status_code=403,
                ) from e
            if status == 404:
                raise kernel_errors.NotFoundError(
                    error_msg,
                    provider=self.name,
                    status_code=404,
                ) from e
            if status >= 500:
                raise kernel_errors.ProviderUnavailableError(
                    error_msg,
                    provider=self.name,
                    status_code=status,
                    retryable=True,
                ) from e
            raise kernel_errors.LLMError(
                error_msg,
                provider=self.name,
                status_code=status,
                retryable=False,
            ) from e
        except (openai.APIConnectionError, openai.APITimeoutError) as e:
            # Transport-level failures (DNS, connection reset, timeout) are
            # genuinely transient.
            raise kernel_errors.LLMError(
                "OpenAI model catalog transport failed",
                provider=self.name,
                retryable=True,
            ) from e
        except kernel_errors.LLMError:
            raise  # Already translated, don't double-wrap

    def _family_tracks(self) -> list[dict[str, Any]]:
        """Metadata for family-tracking model patterns without network I/O."""
        if not self._is_direct_openai():
            return []
        tracks: list[dict[str, Any]] = []
        for pattern, family, display_name in _FAMILY_TRACK_SPECS:
            if self._active_models_discovered:
                resolved = resolve_model_pattern(
                    pattern, self._discovered_active_models
                )
                source = "live"
            else:
                resolved = resolve_model_pattern(
                    pattern, self._static_pattern_fallback_models()
                )
                source = "static"
            if isinstance(resolved, str) and resolved:
                tracks.append(
                    {
                        "id": pattern,
                        "family": family,
                        "display_name": display_name,
                        "resolved_model": resolved,
                        "source": source,
                    }
                )
        return tracks

    def _effective_request_reasoning_efforts(self) -> dict[str, list[str]]:
        """Literal per-request choices for known models plus resolved family tracks."""
        from ._capabilities import request_reasoning_efforts

        efforts = request_reasoning_efforts()
        for track in self._family_tracks():
            resolved = track["resolved_model"]
            if resolved in efforts:
                efforts[track["id"]] = list(efforts[resolved])
        for candidate_pattern in (self._configured_default_model, self.default_model):
            if is_model_pattern(candidate_pattern) and candidate_pattern not in efforts:
                resolved = self._resolve_model_sync_or_none(candidate_pattern)
                if resolved is not None and resolved in efforts:
                    efforts[candidate_pattern] = list(efforts[resolved])
        return efforts

    def get_model_list_info(self) -> dict[str, Any]:
        """Describe the optional selector extension locally, without API I/O."""
        from ._model_listing import MODEL_SUPERSESSION

        direct_openai = self._is_direct_openai()
        return {
            "version": 1,
            "source": "provider-api",
            "request_reasoning_efforts": self._effective_request_reasoning_efforts(),
            "family_tracks": self._family_tracks(),
            "filters_keyword": "filters",
            "filters_schema": selector_schema(),
            "default_filters": self._model_filters.as_dict(),
            "default_supersession": (
                dict(MODEL_SUPERSESSION)
                if self._use_default_recommendations and direct_openai
                else {}
            ),
            "unfiltered": {},
            "override": "replace",
        }

    async def _fetch_model_catalog(self) -> dict[str, object]:
        """Fetch and validate one complete catalog using the original client."""
        if self._client is None and self._api_key is None:
            raise kernel_errors.AuthenticationError(
                "api_key or client must be provided for model listing",
                provider=self.name,
            )
        try:
            # Keep the bound client, including absent organization/project.
            # SDK copies reconstruct those absent fields from the environment.
            # Request-local retries leave concurrent inference settings alone.
            client = self.client
            response = await self._request_model_catalog(
                lambda: client.get(
                    "/models",
                    cast_to=httpx.Response,
                    options={
                        "max_retries": 0,
                        # Match the generated Models API; generic requests
                        # otherwise also allow admin-key authentication.
                        "security": {"bearer_auth": True},
                    },
                )
            )
            # SDK model construction is permissive. Validate original JSON so
            # absent data or coerced IDs cannot masquerade as an empty success.
            page = response.json()
            if (
                not isinstance(page, dict)
                or page.get("object") != "list"
                or not isinstance(page.get("data"), list)
            ):
                raise ValueError("Expected a model list with a data array")
            # OpenAI documents neither pagination nor native name filters.
            # Reject a partial compatible-endpoint response; never invent a
            # cursor parameter or return an incomplete catalog as success.
            if page.get("has_more", False) is not False:
                raise ValueError("Expected a complete unpaginated model catalog")
            catalog = {}
            from ._model_listing import extract_endpoint_model_metadata

            for row in page["data"]:
                model_id = row.get("id") if isinstance(row, dict) else None
                if (
                    not isinstance(model_id, str)
                    or not model_id.strip()
                    or model_id != model_id.strip()
                ):
                    raise ValueError("Expected a nonblank exact model ID")
                catalog[model_id] = row.get("shutdown_date")
                meta = extract_endpoint_model_metadata(row)
                if (
                    meta["context_window"]
                    or meta["max_output_tokens"]
                    or meta["capabilities"]
                ):
                    self._endpoint_model_metadata[model_id] = meta
                else:
                    self._endpoint_model_metadata.pop(model_id, None)
            return catalog
        except kernel_errors.LLMError:
            raise
        except (openai.APIError, ValueError, TypeError, AttributeError) as e:
            raise kernel_errors.LLMError(
                "Invalid model catalog response or client",
                provider=self.name,
                retryable=False,
            ) from e

    async def list_models(
        self, *, filters: Mapping[str, object] | None = None
    ) -> list[ModelInfo]:
        """
        List available OpenAI models.

        None uses the frozen provider defaults (gpt-6*). An explicit selector
        replaces those defaults; {} is unfiltered, including dated/non-chat IDs.
        See get_model_list_info() for the optional provider-local selector schema.
        One full API fetch is filtered locally. The query uses the same shared
        retry_with_backoff()/_retry_config machinery used by complete() on
        transient failures (5xx, timeouts, connection errors, Cloudflare
        challenges). Raises the translated kernel error once retries are
        exhausted, or immediately for non-retryable errors (401/403/404) -
        no fallback; caller handles empty lists.
        """

        # Snapshot before the first await; caller/config mutations and concurrent
        # listings cannot change this call's policy or inference configuration.
        selector = self._model_filters if filters is None else ModelFilters.parse(filters)

        async def _on_retry(attempt: int, delay: float, error: kernel_errors.LLMError):
            """Callback invoked before each retry sleep."""
            if self.coordinator and hasattr(self.coordinator, "hooks"):
                await self.coordinator.hooks.emit(
                    PROVIDER_RETRY,
                    {
                        "provider": self.name,
                        "attempt": attempt,
                        "max_retries": self._retry_config.max_retries,
                        "delay": delay,
                        "error_type": type(error).__name__,
                        "error_message": str(error),
                    },
                )

        try:
            catalog = await retry_with_backoff(
                self._fetch_model_catalog,
                self._retry_config,
                on_retry=_on_retry,
            )
        except Exception:
            self._clear_discovered_catalog()
            raise
        self._record_discovered_catalog(catalog)
        models = []

        from ._lifecycle import is_shutdown, shutdown_date

        direct_openai = self._is_direct_openai()
        # Apply lifecycle before alias suppression: an unavailable alias must
        # not hide an otherwise selected, still-available snapshot.
        available_ids = [
            model_id for model_id, reported in catalog.items()
            if not (
                direct_openai and selector.hide_shutdown
                and is_shutdown(model_id, reported=reported)
            )
        ]
        selected_ids = selector.select(available_ids)
        if filters is None and self._use_default_recommendations and direct_openai:
            from ._model_listing import MODEL_SUPERSESSION

            selected_ids = [
                model_id for model_id in selected_ids
                if MODEL_SUPERSESSION.get(model_id) not in selected_ids
            ]
        for model_id in selected_ids:
            retirement = (
                shutdown_date(model_id, catalog[model_id]) if direct_openai else None
            )
            lifecycle = {"shutdown_date": retirement} if retirement is not None else {}

            # Check if this is a deep research model
            is_deep_research = model_id in DEEP_RESEARCH_MODELS or model_id.startswith(
                ("o3-deep-research", "o4-mini-deep-research")
            )

            # Generate display name from model ID
            display_name = self._model_id_to_display_name(model_id)

            caps = get_capabilities(model_id)
            if caps.family == "unknown":
                # ModelInfo requires integers. Zero means unknown here, not an
                # inference limit. Never advertise guessed capabilities/defaults
                # for future endpoint IDs or borrow their alias's metadata.
                # Preserve explicit lightweight trait tags (e.g. gpt-4*-mini/nano).
                unknown_tags = [
                    tag for tag in caps.capability_tags if tag in {"fast", "cheap"}
                ]
                endpoint_meta = self._endpoint_model_metadata.get(model_id, {})
                reported_caps = list(unknown_tags)
                for cap in endpoint_meta.get("capabilities", []):
                    if cap not in reported_caps:
                        reported_caps.append(cap)
                models.append(
                    ModelInfo(
                        id=model_id,
                        display_name=display_name,
                        context_window=int(endpoint_meta.get("context_window", 0)),
                        max_output_tokens=int(
                            endpoint_meta.get("max_output_tokens", 0)
                        ),
                        capabilities=reported_caps,
                        defaults=lifecycle,
                    )
                )
                continue
            capabilities = list(caps.capability_tags)
            if self.enable_long_context and caps.long_context_pricing_threshold:
                reported_context = caps.context_window
            else:
                reported_context = (
                    caps.long_context_pricing_threshold or caps.context_window
                )
            if caps.max_input_tokens is not None:
                reported_context = min(reported_context, caps.max_input_tokens)
            max_output_tokens = caps.max_output_tokens
            if is_deep_research:
                defaults = {"max_tokens": 32768, "background": True}
            else:
                defaults = {"max_tokens": 16384, "reasoning_effort": "none"}
            # Preserve upstream's inert metadata channel, even for an explicit
            # unfiltered listing. Visibility does not change inference policy.
            defaults.update(lifecycle)

            models.append(
                ModelInfo(
                    id=model_id,
                    display_name=display_name,
                    context_window=reported_context,
                    max_output_tokens=max_output_tokens,
                    capabilities=capabilities,
                    defaults=defaults,
                )
            )

        # Sort alphabetically by display name
        return sorted(models, key=lambda m: m.display_name.lower())

    def _model_id_to_display_name(self, model_id: str) -> str:
        """Convert model ID to display name with proper capitalization.

        Examples:
            gpt-5.1 -> GPT 5.1
            gpt-5.1-codex -> GPT-5.1 codex
            gpt-5-mini -> GPT-5 mini
            o3-deep-research -> o3 Deep Research
            o4-mini-deep-research -> o4-mini Deep Research
        """
        # Known display name mappings
        policy_name = get_request_policy(model_id).display_name
        if policy_name is not None:
            return policy_name
        display_names = {
            "gpt-5.6-cyber": "GPT 5.6 Cyber",
            "gpt-5.5": "GPT 5.5",
            "gpt-5.5-pro": "GPT 5.5 Pro",
            "gpt-5.4": "GPT 5.4",
            "gpt-5.4-pro": "GPT 5.4 Pro",
            "gpt-5.3-codex": "GPT-5.3 codex",
            "gpt-5.2": "GPT 5.2",
            "gpt-5.2-pro": "GPT 5.2 Pro",
            "gpt-5.1": "GPT 5.1",
            "gpt-5.1-codex": "GPT-5.1 codex",
            "gpt-5-mini": "GPT-5 mini",
            "o3-deep-research": "o3 Deep Research",
            "o4-mini-deep-research": "o4-mini Deep Research",
        }

        if model_id in display_names:
            return display_names[model_id]

        # Handle deep research model variants
        if "deep-research" in model_id:
            # Extract base model (o3, o4-mini, etc.) and format nicely
            if model_id.startswith("o3-deep-research"):
                suffix = model_id.replace("o3-deep-research", "")
                return f"o3 Deep Research{suffix}"
            if model_id.startswith("o4-mini-deep-research"):
                suffix = model_id.replace("o4-mini-deep-research", "")
                return f"o4-mini Deep Research{suffix}"

        # Generate from ID: capitalize GPT, keep rest lowercase
        if model_id.startswith("gpt-"):
            parts = model_id.split("-", 1)
            if len(parts) == 2:
                return f"GPT-{parts[1]}"
        return model_id

    def _model_may_reason(self, model_name: str) -> bool:
        """Check if the model supports reasoning via capabilities lookup.

        Returns False for empty/unknown model names.
        """
        if not model_name:
            return False
        caps = get_capabilities(model_name)
        return caps.supports_reasoning

    def _build_continuation_input(
        self, original_input: list, accumulated_output: list
    ) -> list:
        """Build input for continuation call in stateless mode.

        The accumulated output is included in the next request's input to
        preserve context -- the provider is always stateless.

        Per OpenAI Responses API docs: "context += response.output" - the API
        accepts output items (reasoning, message, tool_call) directly in the
        input array for continuation.

        Args:
            original_input: The original input messages from the first call
            accumulated_output: Output items accumulated from incomplete response(s)

        Returns:
            New input array with accumulated output included for continuation
        """
        return [*copy.deepcopy(original_input), *replay_output_items(accumulated_output, continuation=True)]

    def _find_missing_tool_results(
        self, messages: list
    ) -> list[tuple[int, str, str, dict]]:
        """Find tool calls without matching results.

        Scans conversation for assistant tool calls and validates each has
        a corresponding tool result message. Returns missing tuples including
        the index of the assistant message containing each tool_use block.

        Excludes tool call IDs that have already been repaired with synthetic
        results to prevent infinite detection loops.

        Returns:
            List of (msg_idx, call_id, tool_name, tool_arguments) tuples for unpaired calls
        """
        tool_calls: dict[
            str, tuple[int, str, dict]
        ] = {}  # {call_id: (msg_idx, name, args)}
        tool_results: set[str] = set()  # {call_id}

        for idx, msg in enumerate(messages):
            # Check assistant messages for ToolCallBlock in content
            if msg.role == "assistant" and isinstance(msg.content, list):
                for block in msg.content:
                    if hasattr(block, "type") and block.type == "tool_call":
                        tool_calls[block.id] = (idx, block.name, block.input)

            # Check tool messages for tool_call_id
            elif (
                msg.role == "tool" and hasattr(msg, "tool_call_id") and msg.tool_call_id
            ):
                tool_results.add(msg.tool_call_id)

        # Exclude IDs that have already been repaired to prevent infinite loops
        return [
            (msg_idx, call_id, name, args)
            for call_id, (msg_idx, name, args) in tool_calls.items()
            if call_id not in tool_results and call_id not in self._repaired_tool_ids
        ]

    def _create_synthetic_result(self, call_id: str, tool_name: str):
        """Create synthetic error result for missing tool response.

        This is a BACKUP for when tool results go missing AFTER execution.
        The orchestrator should handle tool execution errors at runtime,
        so this should only trigger on context/parsing bugs.
        """
        from amplifier_core.message_models import Message

        return Message(
            role="tool",
            content=(
                f"[SYSTEM ERROR: Tool result missing from conversation history]\n\n"
                f"Tool: {tool_name}\n"
                f"Call ID: {call_id}\n\n"
                f"This indicates the tool result was lost after execution.\n"
                f"Likely causes: context compaction bug, message parsing error, or state corruption.\n\n"
                f"The tool may have executed successfully, but the result was lost.\n"
                f"Please acknowledge this error and offer to retry the operation."
            ),
            tool_call_id=call_id,
            name=tool_name,
        )

    def supports_native_compaction(self, *, model: str | None = None) -> bool:
        """Only claim the official endpoint contract, never an inherited proxy."""
        from .compaction import SCOPED_MODELS

        target = self._resolve_model_sync(model or self.default_model)
        if target in SCOPED_MODELS and self._standalone_compaction_scope() is None:
            return False
        return self._uses_standard_openai_endpoint() and callable(getattr(self.client.responses, "compact", None))

    def validate_compacted_context(
        self, message: dict[str, Any], *, model: str | None = None
    ) -> bool:
        """Validate opaque transport for the effective continuation model."""
        target = self._resolve_model_sync(model or self.default_model)
        return self._compacted_window(message, target) is not None

    def _compacted_window(self, message, model):
        from .compaction import KEY, canonical_window, matches_scope

        state = (message.get("metadata") or {}).get(KEY)
        if isinstance(state, dict) and ("scope" in state or model == "gpt-6.3-astra"):
            if not matches_scope(state, self._standalone_compaction_scope()):
                raise ValueError("Native compacted context belongs to a different connection")
        return canonical_window(message, model)

    def _standalone_compaction_scope(self):
        if not self._uses_standard_openai_endpoint():
            return None
        from hmac import digest

        client = self.client
        key = getattr(client, "api_key", None)
        if (not isinstance(key, str) or not key
                or getattr(client, "workload_identity", None) is not None
                or getattr(client, "_api_key_provider", None) is not None):
            # A workload identity has a shared SDK placeholder. A callable key
            # may change between checking the checkpoint and physical dispatch.
            return None
        # Expert wire overrides can make SDK identity or prefix differ from the
        # actual request. Those routes use the ordinary portable handoff.
        wire_options = {"model", "input", "instructions", "previous_response_id",
                        "conversation", "extra_headers", "extra_query"}
        extras = self.extra_request_params
        body = extras.get("extra_body", {})
        http = getattr(client, "_client", None)
        configured_headers = [*getattr(client, "_custom_headers", {}), *getattr(http, "headers", {})]
        if (getattr(http, "auth", None) is not None
                or getattr(client, "_custom_query", None) or getattr(http, "params", None)
                or {"authorization", "openai-project", "openai-organization"}.intersection(map(str.lower, configured_headers))
                or not isinstance(body, dict) or wire_options.intersection(extras) or wire_options.intersection(body)):
            return None
        # Bind replay to the exact credential, API route, organization and project.
        # Only the domain-separated digest is stored with the window.
        scope = json.dumps(["openai:standalone-compaction:v1", str(client.base_url),
                            getattr(client, "organization", None), getattr(client, "project", None)]).encode()
        return digest(key.encode(), scope, "sha256").hex()

    def rebind_compacted_context(self, message, *, source_model, model):
        from .compaction import rebind_window

        source_target = self._resolve_model_sync(source_model)
        target = self._resolve_model_sync(model)
        return rebind_window(message, source_target, target, self._standalone_compaction_scope())

    def checkpoint_renewal_request(self, message, *, source_model, model):
        """Plan source-model reissuance of a legacy standalone Sol window."""
        from amplifier_core.message_models import Message
        from .compaction import KEY, SOL_UPGRADE, canonical_window

        source_target = self._resolve_model_sync(source_model)
        target = self._resolve_model_sync(model)
        state = (message.get("metadata") or {}).get(KEY)
        if (source_target, target) != SOL_UPGRADE or not isinstance(state, dict) or "scope" in state:
            return None
        scope = self._standalone_compaction_scope()
        if scope is None:
            return None
        canonical_window(message, source_target)
        return ChatRequest(
            model=source_target,
            messages=[Message(**message)],
            max_output_tokens=get_capabilities(source_target).max_output_tokens,
            metadata={"openai:renewal_scope": scope},
        )

    async def renew_compacted_context(self, request, *, model):
        """Send the complete old window to its original model through normal native compaction."""
        if len(request.messages) != 1:
            raise ValueError("Checkpoint renewal requires one complete source window")
        if isinstance(model, str) and is_model_pattern(model):
            model = await self._resolve_model_pattern_async(model, strict=True)
            assert model is not None
        source = request.model
        if isinstance(source, str) and is_model_pattern(source):
            source = await self._resolve_model_pattern_async(source, strict=True)
            assert source is not None
            request = request.model_copy(update={"model": source})
        message = request.messages[0].model_dump(exclude_none=True)
        scope = self._standalone_compaction_scope()
        if (not scope
                or self.checkpoint_renewal_request(message, source_model=source, model=model) != request):
            raise ValueError("Invalid source-model checkpoint renewal")
        result = await self.compact_context(request)
        if self._standalone_compaction_scope() != scope:
            raise ValueError("Connection changed during source-model checkpoint renewal")
        rebound = self.rebind_compacted_context(result["message"], source_model=source, model=model)
        if rebound is None:
            raise ValueError("Renewed checkpoint is unavailable on the selected connection")
        return rebound

    async def compact_context(self, request: ChatRequest) -> dict[str, Any]:
        """Compact a bounded window and retain every returned canonical item.

        No tools are executed, no original messages are changed, and no server
        conversation is created. Hosts persist this derived checkpoint alongside
        (never in place of) canonical history.
        """
        from ._media_request import marked, refused
        from .compaction import (
            SCOPED_MODELS,
            SOL_UPGRADE,
            canonical_usage,
            compacted_message,
            operation_params,
            submit_compaction,
        )

        if marked(request) or id(request) in getattr(self, "_media_request_bindings", {}):
            # Compaction changes the fitted transcript and has no generic
            # image-projection lifetime; require the host to prepare a new one.
            raise refused()
        raw_model = request.model or self.default_model
        if isinstance(raw_model, str) and is_model_pattern(raw_model):
            resolved_model = await self._resolve_model_pattern_async(
                raw_model, strict=True
            )
            assert resolved_model is not None
            request = request.model_copy(update={"model": resolved_model})
        await self._resolve_extra_model_overrides_async(strict=True)
        if not self.supports_native_compaction(model=request.model or self.default_model):
            raise NotImplementedError("This endpoint does not advertise native Responses compaction")
        assembled = self._budget_params(request)
        params, updates = operation_params(assembled, request.messages)
        if not self.supports_native_compaction(model=params["model"]):
            raise NotImplementedError(
                "This model/connection does not advertise native Responses compaction"
            )
        input_tokens = await self._guard_assembled_params_with_provider_count(
            {**params, "max_output_tokens": assembled["max_output_tokens"]}
        )
        if updates:
            return await self._compact_configuration_updates(request, params, updates, input_tokens)
        client = self.client
        if isinstance(client, AsyncOpenAI):
            client = client.with_options(max_retries=0)
        response = await submit_compaction(
            client.responses.compact, params,
            timeout=self._transport_timeout(self._request_timeout(request)),
        )
        # SDK output models can invent unset fields (e.g. phase=None on a
        # retained user message), which are illegal when replayed as input.
        # exclude_unset preserves exactly the fields actually returned, including
        # explicit null values, instead of normalizing the canonical window.
        output = [item.model_dump(mode="json", exclude_unset=True, warnings=False) if hasattr(item, "model_dump")
                  else copy.deepcopy(item) for item in response.output]
        usage = getattr(response, "usage", None)
        if hasattr(usage, "model_dump"):
            usage = usage.model_dump()
        scoped_model = params["model"] in SCOPED_MODELS or params["model"] == SOL_UPGRADE[0]
        scope = self._standalone_compaction_scope() if scoped_model else None
        return {"kind": "native", "message": compacted_message(params["model"], output, scope=scope),
                "usage": canonical_usage(usage), "input_tokens": input_tokens}

    async def _compact_configuration_updates(self, request, params, updates, input_tokens):
        """One explicit Responses trigger; never retry or strip update history."""
        from ._response_handling import response_items
        from .compaction import (
            SCOPED_MODELS,
            SOL_UPGRADE,
            canonical_usage,
            submit_compaction,
        )
        from .configuration_updates import compacted_update_message

        # This separate operation has no retry/fallback path: a transport error
        # can mean submission happened. The caller must reconcile before retrying.
        client = self.client.with_options(max_retries=0)
        response = await submit_compaction(
            client.responses.create, params,
            timeout=self._transport_timeout(self._request_timeout(request)),
        )
        if getattr(response, "status", None) != "completed":
            raise ValueError("Explicit Responses compaction did not complete")
        output = response_items(response.output)
        usage = getattr(response, "usage", None)
        if hasattr(usage, "model_dump"):
            usage = usage.model_dump()
        scoped_model = params["model"] in SCOPED_MODELS or params["model"] == SOL_UPGRADE[0]
        scope = self._standalone_compaction_scope() if scoped_model else None
        return {
            "kind": "native",
            "message": compacted_update_message(
                params["model"], output, updates,
                request_effort=(params.get("reasoning") or {}).get("effort"),
                scope=scope,
            ),
            "usage": canonical_usage(usage),
            "input_tokens": input_tokens,
        }

    async def complete(
        self,
        request: ChatRequest,
        *,
        request_options: Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> ChatResponse:
        """Generate completion using Responses API.

        Args:
            request: Typed chat request with messages, tools, config
            **kwargs: Provider-specific options (override request fields)

        Returns:
            ChatResponse with content blocks, tool calls, usage
        """
        kwargs = self._merge_request_options(request_options, kwargs)
        from ._media_request import binding

        if not kwargs.get("single_attempt"):
            raw_model = kwargs.get("model") or request.model or self.default_model
            if isinstance(raw_model, str) and is_model_pattern(raw_model):
                await self._resolve_model_pattern_async(raw_model, strict=True)
            await self._resolve_extra_model_overrides_async(strict=True)

        media_guard = binding(self, request, kwargs)

        if "single_attempt" in kwargs or "single_attempt_version" in kwargs:
            from ._single_attempt import SingleAttemptError, complete

            version_given = "single_attempt_version" in kwargs
            version = kwargs.pop("single_attempt_version", 1)
            single_attempt = kwargs.pop("single_attempt", False)
            if type(single_attempt) is not bool:
                raise SingleAttemptError("invalid_options")
            if (type(version) is not int or version not in (1, 2)
                    or (version_given and not single_attempt)):
                raise SingleAttemptError("invalid_options")
            if single_attempt:
                return await complete(self, request, kwargs, version=version)

        # This controls output continuation, not elapsed time. Bounded callers
        # must be able to receive an incomplete result without paying for repeated
        # full-input requests. Do not replace this with a completion deadline.
        auto_continue = kwargs.get("auto_continue", self.auto_continue)
        if type(auto_continue) is not bool:
            raise ValueError("auto_continue must be a boolean")

        return await self._complete_chat_request(request, _media_guard=media_guard, **kwargs)

    def _plan_tool_repairs(self, request: ChatRequest):
        """Validate originals first; repair only an isolated request copy."""
        from .neutral_computer import plan_observations, replay_calls

        original = [m.model_dump() for m in request.messages]
        replay = replay_calls(original)
        plan_observations(original, replay)
        request = request.model_copy(deep=True)
        missing = self._find_missing_tool_results(request.messages)
        pending = set()
        for index, identity, _, _ in missing:
            output = (request.messages[index].metadata or {}).get("openai:output_items")
            if not isinstance(output, list):
                continue
            candidates = [
                item for item in output if isinstance(item, dict)
                and item.get("call_id") == identity
                and item.get("type") in {"function_call", "custom_tool_call"}
            ]
            # The native owner qualifies the complete exact original item.
            # Neither legacy content nor async/public metadata can opt out of
            # repair or canonical pairing. Wrong-type/injected results must
            # reach the ordinary wire guard instead of gaining an exception.
            has_result = any(
                message.role == "tool" and message.tool_call_id == identity
                or any(
                    isinstance(item, dict) and item.get("call_id") == identity
                    and item.get("type") in {
                        "function_call_output", "custom_tool_call_output",
                        "apply_patch_call_output", "computer_call_output",
                    }
                    for item in (
                        (message.metadata or {}).get("openai:output_items")
                        if isinstance(
                            (message.metadata or {}).get("openai:output_items"), list
                        ) else []
                    )
                )
                for message in request.messages
            )
            if (
                len(candidates) == 1 and not has_result
                and self._canonical_pending_async_call(candidates[0])
            ):
                pending.add((index, identity))
        missing = [
            entry for entry in missing if (entry[0], entry[1]) not in pending
        ]
        event_data = None
        if any(
            "openai:output_items" in (request.messages[index].metadata or {})
            for index, _, _, _ in missing
        ):
            raise kernel_errors.InvalidRequestError(
                "Canonical response call is missing its real result; original "
                "history is preserved and no result was synthesized.",
                provider=self.name, retryable=False,
            )
        if missing:
            self._assembly_log(
                "warning",
                f"[PROVIDER] OpenAI: Detected {len(missing)} missing tool result(s). "
                f"Injecting synthetic errors. This indicates a bug in context management. "
                f"Tool IDs: {[call_id for _, call_id, _, _ in missing]}"
            )

            # Group missing calls by the assistant message index that contains them.
            # Insert synthetics right after each assistant message (not at the end),
            # so ordering requirements are satisfied even when user messages follow.
            by_msg_idx: dict[int, list[tuple[str, str]]] = defaultdict(list)
            for msg_idx, call_id, tool_name, _ in missing:
                by_msg_idx[msg_idx].append((call_id, tool_name))

            synthetic_assistant_count = 0

            # Process in REVERSE index order so earlier insertions don't shift later indices
            for msg_idx in sorted(by_msg_idx.keys(), reverse=True):
                synthetics = []
                for call_id, tool_name in by_msg_idx[msg_idx]:
                    synthetics.append(self._create_synthetic_result(call_id, tool_name))

                insert_pos = msg_idx + 1
                for i, synthetic in enumerate(synthetics):
                    request.messages.insert(insert_pos + i, synthetic)

                # FM3: If a real user message follows the inserted synthetics, also insert
                # a synthetic assistant response to close the interrupted turn.
                next_pos = insert_pos + len(synthetics)
                if next_pos < len(request.messages):
                    next_msg = request.messages[next_pos]
                    is_real_user = (
                        next_msg.role == "user"
                        and not getattr(next_msg, "tool_call_id", None)
                        and not (
                            isinstance(next_msg.content, str)
                            # Prefix match (no closing bracket): covers both
                            # `<system-reminder source="...">` (per-source)
                            # and the `<system-reminders>` (plural) envelope.
                            # Same prefix rule as the separately-shipping
                            # amplifier-foundation `is_real_user_message` fix
                            # -- kept identical so the two never drift apart.
                            and next_msg.content.strip().startswith("<system-reminder")
                        )
                    )
                    if is_real_user:
                        from amplifier_core.message_models import Message

                        synthetic_assistant = Message(
                            role="assistant",
                            content=(
                                "The previous tool calls were interrupted due to a session error. "
                                "This was automatically repaired."
                            ),
                        )
                        request.messages.insert(next_pos, synthetic_assistant)
                        synthetic_assistant_count += 1

            event_data = {
                    "provider": self.name,
                    "repair_count": len(missing),
                    "repairs": [
                        {"tool_call_id": call_id, "tool_name": tool_name}
                        for _, call_id, tool_name, _ in missing
                    ],
                    # Both sites this provider repairs from emit the same
                    # event name, so each states which one it is. Set
                    # explicitly on BOTH: if only one site carried the key, a
                    # consumer would have to read its ABSENCE as "the other
                    # site" — an implicit convention nobody declared.
                    "repair_site": "message_level",
            }
            if synthetic_assistant_count > 0:
                event_data["synthetic_assistant_count"] = synthetic_assistant_count
        return request, event_data

    def parse_tool_calls(self, response: ChatResponse) -> list[ToolCall]:
        """
        Parse tool calls from ChatResponse.

        Args:
            response: Typed chat response

        Returns:
            List of tool calls from the response
        """
        if not response.tool_calls:
            return []
        return response.tool_calls

    def _request_timeout(self, request, *, background=False):
        # An explicitly supplied None also overrides a configured deadline.
        if "timeout" in getattr(request, "model_fields_set", ()):
            return request.timeout
        if "timeout" in self.extra_request_params:
            return self.extra_request_params["timeout"]
        return self.background_timeout if background else self.timeout

    @staticmethod
    def _transport_timeout(timeout):
        # SDK defaults otherwise stop a healthy, quiet model after ten minutes.
        # Bound connection/pool acquisition, not the model's time to respond.
        if isinstance(timeout, openai.Timeout):
            return timeout
        return openai.Timeout(timeout, connect=5.0, pool=5.0)

    async def _create_response(
        self, params: dict[str, Any], *, native_input_tokens: int | None = None,
        timeout=openai.NOT_GIVEN, media_guard=None, _dispatch_client=None,
    ) -> Any:
        """Call `client.responses.create(**params)`.

        For computer-use requests, parses from the raw JSON body instead of
        the SDK's typed model.

        Why: OpenAI's GA `computer_call` response omits `pending_safety_checks`
        entirely. Every openai-python release checked -- 2.8.1 (installed) and
        2.52.0 (latest) -- declares it a required field with no default on
        `ResponseComputerToolCall`, so `client.responses.create()`'s automatic
        parsing raises `pydantic.ValidationError` on a real live response,
        independent of anything this provider does (see PR #58 for the version
        evidence). `provider-anthropic` already uses `with_raw_response` on its
        non-streaming path (for headers); this follows the same precedent to
        read the body before the SDK's typed model gets a chance to reject it.

        Scoped to requests that declare the `computer` tool via
        `_params_declare_computer_tool`: every other request keeps calling
        `client.responses.create()` directly, unchanged, so this fallback
        cannot mask an unrelated parsing regression.

        `with_raw_response.create()` returns a `LegacyAPIResponse` on the
        installed SDK (2.8.1) whose `.parse()` is synchronous and has no
        `.json()` method at all -- verified live, not assumed from the type
        stubs (which describe the newer async `APIResponse`, not what this
        SDK version actually returns for this resource). Both `.parse()` and
        the raw-body read are handled for either shape via `_maybe_await` /
        `_read_raw_json_body` so this keeps working if the SDK's
        with_raw_response implementation changes.

        Fails loud: if the raw body itself doesn't parse as the expected
        shape, a `RuntimeError` is raised with the original `ValidationError`
        preserved as its cause -- never a silently empty/partial response.
        """
        # SDK options are not part of the Responses wire payload. Preserve the
        # documented escape hatch without duplicate timeout keyword arguments.
        params = dict(params)
        raw_extra_body = params.get("extra_body")
        extra_body_map = raw_extra_body if isinstance(raw_extra_body, dict) else {}
        for candidate_model in (params.get("model"), extra_body_map.get("model")):
            if isinstance(candidate_model, str) and not self._is_resolved_literal_model(
                candidate_model
            ):
                raise kernel_errors.InvalidRequestError(
                    f"Model pattern {candidate_model!r} matched no available or fallback models.",
                    provider=self.name,
                    model=candidate_model,
                    status_code=400,
                    retryable=False,
                )
        extra_timeout = params.pop("timeout", self.timeout)
        request_timeout = extra_timeout if timeout is openai.NOT_GIVEN else timeout
        if native_input_tokens is None:
            native_input_tokens = await self._guard_assembled_params_with_provider_count(
                params, allow_count_recovery=False,
                **({"media_guard": media_guard} if media_guard is not None else {})
            )
        else:
            self._guard_assembled_params(params, native_input_tokens=native_input_tokens)
        transport_timeout = self._transport_timeout(request_timeout)
        if media_guard is not None:
            async with media_guard.sdk_context(params, "provider-send") as client:
                return await self._create_response(
                    params, native_input_tokens=native_input_tokens,
                    timeout=request_timeout, _dispatch_client=client,
                )
        client = self.client if _dispatch_client is None else _dispatch_client
        if not _params_declare_computer_tool(params):
            return await client.responses.create(**params, timeout=transport_timeout)

        raw_response = await client.responses.with_raw_response.create(
            **params, timeout=transport_timeout
        )
        try:
            return await _maybe_await(raw_response.parse())
        except ValidationError as e:
            # ValidationError text includes rejected response values, which can
            # echo submitted image URLs/base64 before outer error sanitization.
            logger.warning(
                "[PROVIDER] %s: typed Response model rejected a computer-use "
                "response (%s). Falling back to the raw JSON body -- see "
                "PR #58 for the pending_safety_checks SDK defect this works "
                "around.",
                self.api_label,
                type(e).__name__,
            )
            try:
                body = await _read_raw_json_body(raw_response)
            except (json.JSONDecodeError, AttributeError) as json_error:
                raise RuntimeError(
                    "computer-use response fallback failed: the raw JSON "
                    "body could not be decoded either (typed-parse error: "
                    f"{e}; json-decode error: {json_error})"
                ) from json_error
            if not isinstance(body, dict) or "output" not in body:
                raise RuntimeError(
                    "computer-use response fallback failed: raw JSON body "
                    f"is missing the expected 'output' field (got: "
                    f"{type(body).__name__})"
                ) from e
            return _RawResponseObject(body)

    async def _complete_chat_request(
        self, request: ChatRequest, *, _media_guard=None, **kwargs
    ) -> ChatResponse:
        """Handle ChatRequest format with developer message conversion.

        Args:
            request: ChatRequest with messages
            **kwargs: Additional parameters

        Returns:
            ChatResponse with content blocks
        """
        logger.info(
            f"[PROVIDER] Received ChatRequest with {len(request.messages)} messages"
        )
        logger.info(f"[PROVIDER] Message roles: {[m.role for m in request.messages]}")

        raw_model = kwargs.get("model") or request.model or self.default_model
        if isinstance(raw_model, str) and is_model_pattern(raw_model):
            resolved_model = await self._resolve_model_pattern_async(
                raw_model, strict=True
            )
            assert resolved_model is not None
            kwargs = {**kwargs, "model": resolved_model}
        await self._resolve_extra_model_overrides_async(strict=True)

        params, assembly_state, assembly_logs = self._assemble_initial_responses_params(
            request, **kwargs
        )
        params.pop("timeout", None)
        # Snapshot the assembled request, including SDK overlay, rather than
        # consulting mutable config during billing. No beta pricing is inferred
        # when the server omits its requested window/mode from the response.
        unpriced_request_mode = _has_unpriced_gpt_6_2_mode({
            **params, **(params.get("extra_body") or {}),
        })
        redactor = MediaRedactor(media_values(request.model_dump()) | media_values(params))
        # Media guards can dispatch through a request-local client rather than
        # self.client; paid image tools also retain their existing no-host-replay
        # boundary. Do not infer observation for either from the text client.
        network_recovery_allowed = (
            _media_guard is None and not media_values(request.model_dump())
            and not any(tool.get("type") == "image_generation" for tool in params.get("tools", []))
        )

        message_list = list(request.messages)
        instructions = params.get("instructions")
        background_mode = bool(params.get("background"))

        # Guard the complete, final wire payload before emitting llm:request.
        # `_create_response` repeats this guard for direct continuation and
        # truncation-retry dispatches; stream() bypasses that helper.
        guard_options = {"media_guard": _media_guard} if _media_guard is not None else {}
        native_input_tokens = await self._guard_assembled_params_with_provider_count(params, **guard_options)
        repair_event = copy.deepcopy(assembly_state["repairs"])
        if repair_event:
            repair_event["repairs"] = [
                repair for repair in repair_event["repairs"]
                if repair["tool_call_id"] not in self._repaired_tool_ids
            ]
            repair_event["repair_count"] = len(repair_event["repairs"])
        self._commit_initial_assembly_state(assembly_state)
        self._emit_assembly_logs(assembly_logs)
        if repair_event and repair_event["repair_count"] and self.coordinator and hasattr(self.coordinator, "hooks"):
            await self.coordinator.hooks.emit(
                "provider:tool_sequence_repaired", repair_event
            )

        # Emit llm:request event
        if self.coordinator and hasattr(self.coordinator, "hooks"):
            request_payload: dict[str, Any] = {
                "provider": self.name,
                "model": params["model"],
                "message_count": len(message_list),
                "has_instructions": bool(instructions),
                "reasoning_enabled": params.get("reasoning") is not None,
                "background_mode": background_mode,
            }
            if self.raw:
                request_payload["raw"] = redact_secrets(redactor.copy(params))
            await self.coordinator.hooks.emit("llm:request", request_payload)

        start_time = time.time()

        # Model work has no default elapsed-time limit. Explicit caller limits
        # still apply to streaming, ordinary and background requests.
        request_timeout = self._request_timeout(request, background=background_mode)
        # SDK Timeout objects specify phase limits, not a total elapsed budget.
        effective_timeout = None if isinstance(request_timeout, openai.Timeout) else request_timeout
        poll_interval = kwargs.get("poll_interval", self.poll_interval)

        # Call provider API with shared retry_with_backoff from amplifier-core.
        # Error translation happens inside _do_complete() so that retry_with_backoff
        # sees LLMError (and checks retryable) rather than raw SDK exceptions.

        # Mutable container for rate-limit headers captured inside _do_complete.
        # Using a list-of-one so the nonlocal assignment works across retries.
        captured_rate_limit_info: dict[str, Any] = {}
        # A streaming `response.failed` terminal contains a vendor response that
        # may already have billable usage, even though the SDK subsequently
        # raises and retry_with_backoff retries. Record only those explicit
        # terminal failures: network exceptions provide no server evidence, and
        # completed/incomplete responses are recorded when returned so they
        # cannot be counted twice from both SSE and get_final_response().
        failed_stream_responses: list[Any] = []
        failed_stream_response_ids: set[int] = set()
        billed_responses: list[Any] = []
        billing_finalized = False
        billed_usage = None
        generation_attempt = 0

        def _finalize_billing(*, terminal_error=False):
            """Account confirmed usage once, including terminal conversion errors.

            Missing/unknown attempts remain unknown. Never infer their tokens or
            cost from the request's limit. Failed stream observations are
            de-duplicated at capture; each returned generation is a paid attempt
            even when a test transport reuses the same response object.
            """
            nonlocal billing_finalized, billed_usage
            if billing_finalized:
                return billed_usage
            billing_finalized = True
            observations = [*failed_stream_responses, *billed_responses]
            usages = [response_field(item, "usage") for item in observations]
            if not any(usage is not None for usage in usages):
                return None
            billed_usage = merge_discarded_usage(normalized_usage(None), usages)
            costs = [
                self._compute_attempt_cost(item)
                if response_field(item, "usage") is not None
                and isinstance(response_field(item, "model"), str)
                and not unpriced_request_mode
                else None
                for item in observations
            ]
            if costs and all(cost is not None for cost in costs):
                total = sum(costs, Decimal(0))
                billed_usage = billed_usage.model_copy(update={"cost_usd": total})
                self._add_cost(total)
            elif terminal_error:
                # The error's total stays unknown. Retain a labelled known
                # subtotal rather than dropping already confirmed spend. An
                # adapter aggregate can carry a cached partial cost even when
                # its complete cost is unknown; do not split/recount its usage.
                known_costs = [
                    cost if cost is not None else (
                        None if unpriced_request_mode else self._known_attempt_cost(item)
                    )
                    for item, cost in zip(observations, costs, strict=True)
                ]
                if any(cost is not None for cost in known_costs):
                    subtotal = sum((cost for cost in known_costs if cost is not None), Decimal(0))
                    billed_usage = billed_usage.model_copy(update={"known_cost_usd": subtotal})
                    self._add_cost(subtotal)
            return billed_usage

        def _error_billing(error):
            if not billing_finalized:
                # Optional transports can own multiple terminal generations
                # before returning (or failing) at the base response seam.
                # They supply request-owned, non-overlapping observations;
                # the base still finalizes billing exactly once.
                billed_responses.extend(self._error_response_observations(error))
            usage = _finalize_billing(terminal_error=True)
            if usage is None:
                return {}
            # Error evidence is not an executable response or success. It makes
            # known spent tokens inspectable while the original error propagates.
            error.usage = usage
            evidence = {"usage": usage.model_dump(mode="json")}
            if getattr(usage, "known_cost_usd", None) is not None:
                error.known_cost_usd = usage.known_cost_usd
                evidence["known_cost_usd"] = str(usage.known_cost_usd)
            return evidence

        def _record_failed_stream_response(response: Any) -> None:
            if response is not None and id(response) not in failed_stream_response_ids:
                failed_stream_response_ids.add(id(response))
                failed_stream_responses.append(response)

        async def _wait_for_generated_response(value: Any) -> Any:
            """Settle one generated response without starting another attempt."""
            try:
                while getattr(value, "status", None) in BACKGROUND_POLLING_STATUSES:
                    remaining = None if effective_timeout is None else max(
                        0, effective_timeout - (time.time() - start_time)
                    )
                    async with asyncio.timeout(remaining):
                        await asyncio.sleep(poll_interval)
                        value = await self.client.responses.retrieve(
                            value.id, timeout=self._transport_timeout(request_timeout)
                        )
            except (TimeoutError, openai.APIError) as error:
                raise kernel_errors.LLMError(
                    "Could not settle generated response; its outcome is unknown",
                    provider=self.name, retryable=False,
                ) from error
            if getattr(value, "status", None) in {"failed", "cancelled"}:
                billed_responses.append(value)
                raise kernel_errors.LLMError(
                    f"Generated response ended as {value.status}",
                    provider=self.name, retryable=False,
                )
            return value

        # Per-request streaming override (does NOT mutate self.use_streaming).
        # Callers like session-namer pass metadata={"stream": False} to force
        # the blocking create() path and suppress llm:stream_* events.
        _meta = getattr(request, "metadata", None)
        _use_streaming = self.use_streaming
        if isinstance(_meta, dict) and _meta.get("stream") is False:
            _use_streaming = False

        # Background mode (deep-research polling) does not produce token events;
        # disable the stream-event loop for that path.
        supports_streaming = not background_mode

        async def _do_complete():
            """Single API call attempt with SDK → kernel error translation."""
            nonlocal captured_rate_limit_info, generation_attempt

            # The initial count guarded the completed wire payload before the
            # request event. Reuse it for this first physical dispatch only.
            # retry_with_backoff invokes this coroutine again for each retry,
            # so refresh the native measurement immediately before every
            # later stream/create attempt without double-counting the first.
            attempt_native_input_tokens = native_input_tokens
            if generation_attempt:
                attempt_native_input_tokens = (
                    await self._guard_assembled_params_with_provider_count(
                        params, allow_count_recovery=False, **guard_options
                    )
                )
            generation_attempt += 1

            async def _handle_context_overflow(e: Exception, error_msg: str):
                """Raise ContextLengthError. Shared by the 400 path and the
                streaming APIError path, which surface the same underlying
                condition.

                The provider is stateless: `input` already carries the full
                local transcript and there is no server-side context to drop,
                so there is nothing a retry could shrink. Raising immediately
                fails fast instead of burning max_retries on a request that
                cannot succeed. ContextLengthError is non-retryable and is
                consumed for presentation -- the CLI renders a "Context
                Length Exceeded" panel. Compaction is the context manager's
                job, driven by its own token threshold at request-build time.
                """
                raise kernel_errors.ContextLengthError(
                    error_msg,
                    provider=self.name,
                    status_code=400,
                ) from e

            from ._transport import reset_response_observation, watch_response

            reset_response_observation()
            try:
                if network_recovery_allowed:
                    watch_response(getattr(self.client, "_client", None))
                if _use_streaming:
                    # Streaming path — chunked HTTP transport prevents timeouts on
                    # large context requests. The event loop emits contract events
                    # (llm:stream_*); get_final_response() collects the complete
                    # response afterwards so callers see no difference in return value.
                    request_id = str(uuid.uuid4())
                    seq: dict[int, int] = {}  # block_index → next seq number
                    block_types: dict[int, str] = {}  # block_index → contract type
                    partial_emitted = False
                    # Terminal response captured off the stream events. The SDK's
                    # get_final_response() only accepts a `response.completed` event,
                    # so a legitimate non-completed terminal (`response.incomplete`
                    # from max_output_tokens / content filtering) makes it raise
                    # "Didn't receive a `response.completed` event". We capture the
                    # response here so we can recover it. See amplifier-support#339.
                    final_response = None
                    hooks_available = bool(
                        self.coordinator and hasattr(self.coordinator, "hooks")
                    )
                    # Emit events only when coordinator is present AND this is not
                    # a background-mode (deep-research) polling call.
                    emit_stream_events = hooks_available and supports_streaming

                    try:
                        async with asyncio.timeout(effective_timeout):
                            stream_context = (
                                _media_guard.stream(params, self._transport_timeout(request_timeout))
                                if _media_guard is not None else self.client.responses.stream(
                                    **params, timeout=self._transport_timeout(request_timeout)
                                )
                            )
                            async with stream_context as stream:
                                if emit_stream_events:
                                    async for event in stream:
                                        et = event.type

                                        # Capture the terminal response as we stream so a
                                        # non-`completed` terminal (`response.incomplete`)
                                        # can be recovered below. This runs on the
                                        # event-emitting path (the standard streaming
                                        # case). A failed response is recorded only for
                                        # later usage accounting; it is never recovered.
                                        if et in (
                                            "response.completed",
                                            "response.incomplete",
                                        ):
                                            final_response = getattr(
                                                event, "response", None
                                            )
                                        elif et == "response.failed":
                                            _record_failed_stream_response(
                                                getattr(event, "response", None)
                                            )

                                        if et == "response.output_item.added":
                                            idx = event.output_index
                                            item_type = getattr(
                                                event.item, "type", None
                                            )
                                            block_type = {
                                                "message": "text",
                                                "reasoning": "thinking",
                                                "function_call": "tool_use",
                                            }.get(item_type, "text")
                                            block_types[idx] = block_type
                                            seq[idx] = 0
                                            payload: dict[str, Any] = {
                                                "request_id": request_id,
                                                "block_index": idx,
                                                "block_type": block_type,
                                            }
                                            if block_type == "tool_use":
                                                name = getattr(event.item, "name", None)
                                                if name:
                                                    payload["name"] = name
                                            await self.coordinator.hooks.emit(
                                                "llm:stream_block_start", payload
                                            )

                                        elif et == "response.output_text.delta":
                                            text = event.delta
                                            if text:
                                                idx = event.output_index
                                                await self.coordinator.hooks.emit(
                                                    "llm:stream_block_delta",
                                                    {
                                                        "request_id": request_id,
                                                        "block_index": idx,
                                                        "block_type": block_types.get(
                                                            idx, "text"
                                                        ),
                                                        "sequence": seq.get(idx, 0),
                                                        "text": text,
                                                    },
                                                )
                                                seq[idx] = seq.get(idx, 0) + 1
                                                partial_emitted = True

                                        elif et in (
                                            "response.reasoning_summary_text.delta",
                                            "response.reasoning_text.delta",
                                        ):
                                            text = event.delta
                                            if text:
                                                idx = event.output_index
                                                await self.coordinator.hooks.emit(
                                                    "llm:stream_block_delta",
                                                    {
                                                        "request_id": request_id,
                                                        "block_index": idx,
                                                        "block_type": block_types.get(
                                                            idx, "thinking"
                                                        ),
                                                        "sequence": seq.get(idx, 0),
                                                        "text": text,
                                                    },
                                                )
                                                seq[idx] = seq.get(idx, 0) + 1
                                                partial_emitted = True

                                        elif et == "response.output_item.done":
                                            idx = event.output_index
                                            if idx in block_types:
                                                await self.coordinator.hooks.emit(
                                                    "llm:stream_block_end",
                                                    {
                                                        "request_id": request_id,
                                                        "block_index": idx,
                                                        "block_type": block_types[idx],
                                                    },
                                                )
                                elif hasattr(stream, "__aiter__"):
                                    # The SDK still needs its terminal SSE events
                                    # consumed when no coordinator is mounted. Keep
                                    # their accounting/recovery semantics identical
                                    # without emitting stream UI events.
                                    async for event in stream:
                                        et = event.type
                                        if et in (
                                            "response.completed",
                                            "response.incomplete",
                                        ):
                                            final_response = getattr(
                                                event, "response", None
                                            )
                                        elif et == "response.failed":
                                            _record_failed_stream_response(
                                                getattr(event, "response", None)
                                            )

                                try:
                                    response = await stream.get_final_response()
                                except RuntimeError as e:
                                    # The SDK raises this when the stream ends without a
                                    # `response.completed` event — e.g. a `response.incomplete`
                                    # terminal from hitting max_output_tokens or content
                                    # filtering. Recover the response we captured off the
                                    # terminal event instead of failing the whole request.
                                    # See amplifier-support#339.
                                    if (
                                        "response.completed" not in str(e)
                                        or final_response is None
                                    ):
                                        raise
                                    response = final_response
                                    logger.warning(
                                        "[PROVIDER] %s recovered a non-`completed` "
                                        "streaming response (status=%s, model=%s): "
                                        "returning the partial response instead of "
                                        "failing. This usually means max_output_tokens "
                                        "was hit or content filtering stopped "
                                        "generation. See amplifier-support#339.",
                                        self.api_label,
                                        getattr(final_response, "status", "unknown"),
                                        params.get("model", "unknown"),
                                    )
                                # Extract rate limit headers from the underlying HTTP response.
                                # The OpenAI SDK stores it as stream._response (httpx.Response).
                                raw_http = getattr(stream, "_response", None)
                                headers = getattr(raw_http, "headers", None)
                                captured_rate_limit_info = (
                                    self._extract_rate_limit_headers(headers)
                                )
                                return response
                    except Exception as e:
                        # If a partial stream was already emitted, signal abort to
                        # consumers before re-raising for normal error translation.
                        if partial_emitted and hooks_available:
                            await self.coordinator.hooks.emit(
                                "llm:stream_aborted",
                                {
                                    "request_id": request_id,
                                    "error": {
                                        "type": type(e).__name__,
                                        "msg": redactor.error_message(e),
                                    },
                                },
                            )
                        raise
                else:
                    # Non-streaming path — preserved for tests and backward compat.
                    return await asyncio.wait_for(
                        self._create_response(
                            params, native_input_tokens=attempt_native_input_tokens,
                            timeout=request_timeout,
                            **guard_options,
                        ),
                        timeout=effective_timeout,
                    )
            except openai.RateLimitError as e:
                retry_after = None
                if hasattr(e, "response") and e.response is not None:
                    # Standard header (seconds)
                    ra_header = e.response.headers.get("retry-after")
                    if ra_header:
                        try:
                            retry_after = float(ra_header)
                        except (ValueError, TypeError):
                            pass
                    # Azure-specific fallback (milliseconds, divide by 1000)
                    # Azure OpenAI returns x-ms-retry-after-ms instead of
                    # (or in addition to) the standard retry-after header.
                    if retry_after is None:
                        ms_header = e.response.headers.get("x-ms-retry-after-ms")
                        if ms_header:
                            try:
                                retry_after = float(ms_header) / 1000.0
                            except (ValueError, TypeError):
                                pass
                # Fail-fast: if retry_after exceeds max_delay, mark non-retryable
                # so retry_with_backoff raises immediately instead of sleeping.
                retryable = True
                if (
                    retry_after is not None
                    and retry_after > self._retry_config.max_delay
                ):
                    retryable = False
                error_msg = redactor.error_message(e)
                raise kernel_errors.RateLimitError(
                    error_msg,
                    provider=self.name,
                    status_code=429,
                    retryable=retryable,
                    retry_after=retry_after,
                ) from e
            except openai.AuthenticationError as e:
                error_msg = redactor.error_message(e)
                raise kernel_errors.AuthenticationError(
                    error_msg,
                    provider=self.name,
                    status_code=getattr(e, "status_code", 401),
                ) from e
            except openai.BadRequestError as e:
                raw_msg = str(e).lower()
                body = getattr(e, "body", None)
                error_msg = redactor.error_message(e)
                err_code, _ = _extract_error_fields(body)
                if _is_context_overflow(err_code, raw_msg):
                    return await _handle_context_overflow(e, error_msg)
                elif (
                    "content filter" in raw_msg
                    or "safety" in raw_msg
                    or "blocked" in raw_msg
                ):
                    raise kernel_errors.ContentFilterError(
                        error_msg,
                        provider=self.name,
                        status_code=400,
                    ) from e
                else:
                    raise kernel_errors.InvalidRequestError(
                        error_msg,
                        provider=self.name,
                        status_code=400,
                    ) from e
            except openai.APIStatusError as e:
                status = getattr(e, "status_code", 500)
                error_msg = redactor.error_message(e)
                if status == 403:
                    if self._is_cloudflare_challenge(e):
                        logger.warning(
                            "[PROVIDER] Cloudflare challenge detected (HTTP 403 "
                            "with HTML body). Treating as transient — will retry."
                        )
                        raise kernel_errors.ProviderUnavailableError(
                            "Cloudflare bot challenge (transient 403 with HTML body). "
                            "This typically resolves on retry.",
                            provider=self.name,
                            status_code=403,
                            retryable=True,
                        ) from e
                    raise kernel_errors.AccessDeniedError(
                        error_msg,
                        provider=self.name,
                        status_code=403,
                    ) from e
                if status == 404:
                    # params can never contain "previous_response_id" -- the
                    # provider is stateless-only, so there is no chain to
                    # invalidate and retry without.
                    raise kernel_errors.NotFoundError(
                        error_msg,
                        provider=self.name,
                        status_code=404,
                    ) from e
                if status >= 500:
                    raise kernel_errors.ProviderUnavailableError(
                        error_msg,
                        provider=self.name,
                        status_code=status,
                        retryable=True,
                    ) from e
                raise kernel_errors.LLMError(
                    error_msg,
                    provider=self.name,
                    status_code=status,
                    retryable=False,
                ) from e
            except TimeoutError as e:
                raise kernel_errors.LLMTimeoutError(
                    f"Request timed out after {effective_timeout}s",
                    provider=self.name,
                    retryable=True,
                ) from e
            except kernel_errors.LLMError:
                raise  # Already translated, don't double-wrap
            except openai.APIError as e:
                # Streaming failures never reach the typed branches above. OpenAI
                # returns HTTP 200, opens the SSE stream, then delivers the failure as
                # an SSE "error" event; the SDK re-raises it as a bare openai.APIError,
                # which is the PARENT of APIStatusError and carries no status_code.
                # Before this branch existed such errors fell through to the generic
                # `except Exception` handler, which hardcodes retryable=True -- so a
                # deterministic 400 (context overflow, invalid params) was retried
                # max_retries times before surfacing.
                if isinstance(e, (openai.APIConnectionError, openai.APITimeoutError)):
                    from ._transport import can_promote, is_connection_failure

                    # Only failures before an HTTP response can be promoted.
                    # Keep configuration faults and interrupted answers on the
                    # prior path. Retryability, text and cause stay unchanged.
                    error_class = kernel_errors.LLMError
                    if network_recovery_allowed and can_promote(e):
                        if isinstance(e, openai.APITimeoutError):
                            error_class = kernel_errors.LLMTimeoutError
                        elif is_connection_failure(e):
                            error_class = kernel_errors.NetworkError
                    raise error_class(
                        str(e) or f"{type(e).__name__}: (no message)",
                        provider=self.name,
                        retryable=True,
                    ) from e
                body = getattr(e, "body", None)
                error_msg = redactor.error_message(e) or f"{type(e).__name__}: (no message)"
                err_code, err_type = _extract_error_fields(body)
                raw_msg = str(e).lower()
                if _is_context_overflow(err_code, raw_msg):
                    return await _handle_context_overflow(e, error_msg)
                if err_type == "invalid_request_error":
                    # Deterministic client error surfaced mid-stream -- retrying
                    # replays the identical request and fails identically.
                    #
                    # `type` is the only safe discriminator here. Do NOT widen this
                    # to "any error carrying a `code`": the codes documented for this
                    # API (openai.types.responses.ResponseError) are led by
                    # "server_error" and "rate_limit_exceeded", which are precisely
                    # the transient failures retries exist for. Classifying on the
                    # presence of a code would make them permanent.
                    raise kernel_errors.InvalidRequestError(
                        error_msg,
                        provider=self.name,
                        status_code=400,
                    ) from e
                # Unclassifiable -- preserve the prior conservative default.
                raise kernel_errors.LLMError(
                    error_msg,
                    provider=self.name,
                    retryable=True,
                ) from e
            except Exception as e:
                error_msg = redactor.error_message(e) or f"{type(e).__name__}: (no message)"
                raise kernel_errors.LLMError(
                    error_msg,
                    provider=self.name,
                    retryable=True,
                ) from e

        async def _on_retry(attempt: int, delay: float, error: kernel_errors.LLMError):
            """Callback invoked before each retry sleep."""
            if self.coordinator and hasattr(self.coordinator, "hooks"):
                await self.coordinator.hooks.emit(
                    PROVIDER_RETRY,
                    {
                        "provider": self.name,
                        "attempt": attempt,
                        "max_retries": self._retry_config.max_retries,
                        "delay": delay,
                        "error_type": type(error).__name__,
                        "error_message": str(error),
                    },
                )

        async def _do_complete_sanitized():
            # Preserve error class/retry/status/billing while removing exact
            # media echoes before retry observers/logging or public propagation.
            # No SDK request, response or saved replay object is redacted.
            from ._transport import observe_response

            try:
                with observe_response():
                    return await _do_complete()
            except Exception as caught:
                redactor.sanitize_error(caught)
                raise

        async def _do_complete_guarded():
            """Semaphore-gated wrapper around _do_complete with concurrency logging.

            Acquires the process-wide concurrency semaphore before each API call
            attempt so that at most ``max_concurrent_requests`` calls are in-flight
            simultaneously across all provider instances in this process.

            This is the function passed to retry_with_backoff so that:
            - the semaphore is *released* between retry attempts (during backoff sleep)
            - each fresh attempt must re-acquire before hitting the network
            """
            global _active_requests, _waiting_requests
            sem = await _get_process_semaphore(self._max_concurrent_requests)
            if sem is not None:
                _waiting_requests += 1
                async with sem:
                    _waiting_requests -= 1
                    _active_requests += 1
                    try:
                        if self.coordinator and hasattr(self.coordinator, "hooks"):
                            await self.coordinator.hooks.emit(
                                "provider:concurrency",
                                {
                                    "provider": self.name,
                                    "model": params["model"],
                                    "active_requests": _active_requests,
                                    "waiting_requests": _waiting_requests,
                                    "max_concurrent": self._max_concurrent_requests,
                                    "process_id": os.getpid(),
                                },
                            )
                        return await _do_complete_sanitized()
                    finally:
                        _active_requests -= 1
            else:
                # Semaphore disabled (max_concurrent_requests=0) — still log
                _active_requests += 1
                try:
                    if self.coordinator and hasattr(self.coordinator, "hooks"):
                        await self.coordinator.hooks.emit(
                            "provider:concurrency",
                            {
                                "provider": self.name,
                                "model": params["model"],
                                "active_requests": _active_requests,
                                "waiting_requests": _waiting_requests,
                                "max_concurrent": 0,
                                "process_id": os.getpid(),
                            },
                        )
                    return await _do_complete_sanitized()
                finally:
                    _active_requests -= 1

        try:
            response = await retry_with_backoff(
                _do_complete_guarded,
                self._retry_config,
                on_retry=_on_retry,
            )
            self._record_budget_calibration(params, response)

            elapsed_ms = int((time.time() - start_time) * 1000)

            logger.info(
                "[PROVIDER] Received response from %s API (status=%s)",
                self.api_label,
                getattr(response, "status", "unknown"),
            )

            # Handle background mode polling for long-running requests (deep research)
            # Background responses start in queued/in_progress state and need polling until completion
            if background_mode and hasattr(response, "status"):
                poll_count = 0
                response_id = getattr(response, "id", None)

                while response.status in BACKGROUND_POLLING_STATUSES:
                    poll_count += 1
                    current_status = response.status

                    # Check timeout
                    elapsed_total = time.time() - start_time
                    if effective_timeout is not None and elapsed_total >= effective_timeout:
                        raise kernel_errors.LLMTimeoutError(
                            f"Background request exceeded the configured {effective_timeout}s deadline",
                            provider=self.name, retryable=False,
                        )

                    # Emit status update event
                    if self.coordinator and hasattr(self.coordinator, "hooks"):
                        await self.coordinator.hooks.emit(
                            "provider:background_status",
                            {
                                "provider": self.name,
                                "response_id": response_id,
                                "status": current_status,
                                "poll_count": poll_count,
                                "elapsed_ms": int((time.time() - start_time) * 1000),
                            },
                        )

                    logger.info(
                        f"[PROVIDER] Background request status: {current_status} "
                        f"(poll {poll_count}, waiting {poll_interval}s)"
                    )

                    # An explicit caller deadline covers both sleeping and
                    # retrieving the existing response. Never return an unfinished
                    # response as success or start a replacement generation.
                    remaining = None if effective_timeout is None else max(
                        0, effective_timeout - (time.time() - start_time))
                    try:
                        async with asyncio.timeout(remaining):
                            await asyncio.sleep(poll_interval)
                            response = await self.client.responses.retrieve(
                                response_id, timeout=self._transport_timeout(request_timeout)
                            )
                    except TimeoutError as poll_error:
                        raise kernel_errors.LLMTimeoutError(
                            "Background response wait timed out", provider=self.name,
                            retryable=False,
                        ) from poll_error
                    except Exception as poll_error:
                        raise kernel_errors.LLMError(
                            "Could not retrieve the existing background response",
                            provider=self.name, retryable=False,
                        ) from poll_error

                elapsed_ms = int((time.time() - start_time) * 1000)
                logger.info(
                    f"[PROVIDER] Background request completed: status={response.status}, "
                    f"polls={poll_count}, elapsed={elapsed_ms}ms"
                )

                # Check for failed/cancelled status
                if response.status == BACKGROUND_STATUS_FAILED:
                    billed_responses.append(response)
                    error_msg = f"Background request failed after {poll_count} polls"
                    if hasattr(response, "error") and response.error:
                        error_msg = f"{error_msg}: {response.error}"
                    raise RuntimeError(error_msg)
                if response.status == "cancelled":
                    billed_responses.append(response)
                    raise kernel_errors.LLMError(
                        "Background response was cancelled by the provider",
                        provider=self.name, retryable=False,
                    )
                self._record_budget_calibration(params, response)

            # Handle incomplete responses via auto-continuation
            # OpenAI Responses API may return status="incomplete" with reason like "max_output_tokens"
            # We automatically continue until complete to provide seamless experience
            accumulated_output = (
                list(response.output) if hasattr(response, "output") else []
            )
            final_response = response
            continuation_count = 0
            truncation_retry_done = False
            billed_responses.append(response)
            if (
                assembly_state["neutral_computer_context"]["neutral"]
                and getattr(final_response, "status", None) == "incomplete"
                and any(
                    (item.get("type") if isinstance(item, dict) else getattr(item, "type", None))
                    in {"computer_call", "function_call", "tool_call", "apply_patch_call"}
                    for item in getattr(final_response, "output", []) or []
                )
            ):
                from .neutral_computer import incomplete_response_details, refuse

                refuse(
                    "incomplete neutral response cannot authorize continuation or tool replay",
                    "computer_use_response_invalid",
                    response_details=incomplete_response_details(final_response, params.get("max_output_tokens")),
                )

            while (
                hasattr(final_response, "status")
                and final_response.status == "incomplete"
                and response_field(response_field(final_response, "incomplete_details"), "reason") == "max_output_tokens"
                and kwargs.get("auto_continue", self.auto_continue)
                and continuation_count < MAX_CONTINUATION_ATTEMPTS
            ):
                if _media_guard is not None:
                    from ._media_request import refused

                    # New model work with a changed/continued transcript needs
                    # a fresh host projection/fit, not the old private witness.
                    raise refused()
                if assembly_state["neutral_computer_context"]["neutral"] and any(
                    (item.get("type") if isinstance(item, dict) else getattr(item, "type", None))
                    in {"computer_call", "function_call", "tool_call", "apply_patch_call"}
                    for item in getattr(final_response, "output", []) or []
                ):
                    from .neutral_computer import incomplete_response_details, refuse

                    refuse(
                        "incomplete neutral tool calls cannot be replayed by continuation",
                        "computer_use_response_invalid",
                        response_details=incomplete_response_details(final_response, params.get("max_output_tokens")),
                    )
                # P4: a response that ended INSIDE a function_call cannot be
                # resumed by continuation — arguments are not resumable, so
                # each continuation restarts and truncates again (observed
                # live: 5 fruitless continuations, then `{}`-argument calls
                # that 400'd the session). Policy: discard the truncated
                # output and RETRY the original request once with the output
                # budget raised to the model's capability cap. If we are
                # already at the cap (or the retry also truncates), fail
                # loud with a structured error naming the truncation.
                incomplete_calls = describe_incomplete_function_calls(
                    list(getattr(final_response, "output", []) or [])
                )
                if incomplete_calls:
                    # Subclasses may bind a customer deployment name to a
                    # canonical model policy. Keep that wire name unchanged,
                    # but resolve policy exactly as for initial assembly.
                    caps = get_capabilities(self._resolve_request_model(request, params["model"]))
                    cap_tokens = caps.max_output_tokens or DEFAULT_MAX_TOKENS
                    current_budget = params.get("max_output_tokens") or 0
                    call_desc = ", ".join(
                        f"{c['name']}(call_id={c['call_id'] or c['item_id']}, {c['reason']})"
                        for c in incomplete_calls
                    )
                    if not truncation_retry_done and current_budget < cap_tokens:
                        truncation_retry_done = True
                        logger.warning(
                            "[PROVIDER] Response truncated mid-function_call (%s). "
                            "Discarding truncated output and retrying with "
                            "max_output_tokens raised %s -> %s (model cap).",
                            call_desc,
                            current_budget,
                            cap_tokens,
                        )
                        if self.coordinator and hasattr(self.coordinator, "hooks"):
                            await self.coordinator.hooks.emit(
                                "provider:truncated_function_call_retry",
                                {
                                    "provider": self.name,
                                    "model": params["model"],
                                    "incomplete_calls": incomplete_calls,
                                    "previous_max_output_tokens": current_budget,
                                    "retry_max_output_tokens": cap_tokens,
                                },
                            )
                        params["max_output_tokens"] = cap_tokens
                        retry_start = time.time()
                        final_response = await asyncio.wait_for(
                            self._create_response(params, timeout=request_timeout, **guard_options),
                            timeout=effective_timeout,
                        )
                        final_response = await _wait_for_generated_response(final_response)
                        self._record_budget_calibration(params, final_response)
                        billed_responses.append(final_response)
                        elapsed_ms += int((time.time() - retry_start) * 1000)
                        # Nothing was executed from the truncated attempt;
                        # replace the accumulated output wholesale.
                        accumulated_output = (
                            list(final_response.output)
                            if hasattr(final_response, "output")
                            else []
                        )
                        continue
                    raise FunctionCallTruncationError(
                        f"Response truncated mid-function_call and cannot be "
                        f"recovered: {call_desc}. Output budget "
                        f"{current_budget} tokens"
                        + (
                            " (already at the model's max_output_tokens cap"
                            + (
                                "; a raised-budget retry was already attempted"
                                if truncation_retry_done
                                else ""
                            )
                            + ")"
                        )
                        + ". The tool call's arguments exceeded the budget; "
                        "refusing to surface a truncated call as executable.",
                        provider=self.name,
                        model=params["model"],
                    )

                continuation_count += 1

                # Extract incomplete reason for logging
                incomplete_reason = "unknown"
                if hasattr(final_response, "incomplete_details"):
                    details = final_response.incomplete_details
                    if isinstance(details, dict):
                        incomplete_reason = details.get("reason", "unknown")
                    elif hasattr(details, "reason"):
                        incomplete_reason = details.reason

                logger.info(
                    f"[PROVIDER] Response incomplete (reason: {incomplete_reason}), "
                    f"auto-continuing (response_id={final_response.id}) "
                    f"(continuation {continuation_count}/{MAX_CONTINUATION_ATTEMPTS})"
                )

                # Emit continuation event for observability
                if self.coordinator and hasattr(self.coordinator, "hooks"):
                    await self.coordinator.hooks.emit(
                        "provider:incomplete_continuation",
                        {
                            "provider": self.name,
                            "response_id": final_response.id,
                            "reason": incomplete_reason,
                            "continuation_number": continuation_count,
                            "max_attempts": MAX_CONTINUATION_ATTEMPTS,
                        },
                    )

                # Build continuation params using input-based pattern.
                # params["input"] is the full converted history; the provider
                # is always stateless.
                original_input = response_field(params.get("extra_body"), "input", params["input"])
                if not isinstance(original_input, list):
                    raise UnsafeContinuationError(
                        "Cannot losslessly auto-continue an opaque non-list input override"
                    )
                continuation_input = self._build_continuation_input(original_input, accumulated_output)

                # Reuse the final validated request, including future SDK body
                # fields and transport controls. Only input changes; do not
                # re-merge overrides which could replace the accumulated input.
                continue_params = copy.deepcopy(params)
                continue_params["input"] = continuation_input
                if isinstance(continue_params.get("extra_body"), dict) and "input" in continue_params["extra_body"]:
                    # The SDK overlays extra_body after named fields. Reuse the
                    # effective final input, not a stale pre-override history.
                    continue_params["extra_body"]["input"] = copy.deepcopy(continuation_input)
                if "tools" in params:
                    binding = assembly_state["neutral_computer_context"]["binding"]
                    continue_params["tools"] = [
                        copy.deepcopy(binding["function"])
                        if binding and tool.get("type") == "computer"
                        else copy.deepcopy(tool)
                        for tool in params["tools"]
                    ]
                if assembly_state["neutral_computer_context"]["neutral"]:
                    from .neutral_computer import compile_request, replay_calls

                    endpoint = (
                        getattr(self._client, "base_url", "unknown")
                        if self._client is not None
                        else self.base_url or os.environ.get("OPENAI_BASE_URL")
                    )
                    continue_params, continuation_context = compile_request(
                        continue_params,
                        [*(request.tools or []), *(kwargs.get("tools") or [])],
                        endpoint,
                        replay_calls([m.model_dump() for m in request.messages]),
                    )
                    assembly_state["neutral_computer_context"] = continuation_context
                    if request.max_output_tokens is not None:
                        continue_params["max_output_tokens"] = request.max_output_tokens
                continue_params = self._prepare_computer_images(
                    continue_params, request, **kwargs
                )
                self._prepare_gpt_6_params(continue_params)
                if self._tool_output_cache_breakpoints_supported(
                    continue_params.get("model")
                ) and isinstance(continue_params.get("input"), list):
                    continue_params["input"] = _add_tool_output_cache_breakpoints(
                        continue_params["input"]
                    )

                # Make continuation call
                try:
                    continue_start = time.time()
                    final_response = await asyncio.wait_for(
                        self._create_response(continue_params, timeout=request_timeout, **guard_options),
                        timeout=effective_timeout,
                    )
                    final_response = await _wait_for_generated_response(final_response)
                    self._record_budget_calibration(continue_params, final_response)
                    billed_responses.append(final_response)
                    continue_elapsed = int((time.time() - continue_start) * 1000)
                    elapsed_ms += continue_elapsed

                    # Accumulate output from continuation
                    if hasattr(final_response, "output"):
                        accumulated_output.extend(final_response.output)

                except Exception as e:
                    if isinstance(e, kernel_errors.LLMError) and not e.retryable:
                        raise
                    # A lost continuation can have generated hosted effects.
                    # Do not turn an unknown outcome into partial success or
                    # replay the initial request through the retry policy.
                    raise kernel_errors.LLMError(
                        f"Continuation {continuation_count} failed; its outcome is unknown: {e}",
                        provider=self.name, retryable=False,
                    ) from e

            # Log completion summary
            if continuation_count > 0:
                final_status = getattr(final_response, "status", "unknown")
                logger.info(
                    f"[PROVIDER] Completed after {continuation_count} continuation(s), "
                    f"final status: {final_status}, total time: {elapsed_ms}ms"
                )

            # Use the final response and accumulated output for conversion
            response = final_response

            # Convert to ChatResponse FIRST (before emitting llm:response)
            # so event usage fields come from the canonical ChatResponse
            chat_response = self._convert_to_chat_response(
                response_with_output(response, accumulated_output) if continuation_count > 0 else response,
                computer_context=assembly_state["neutral_computer_context"],
            )
            if continuation_count > 0:
                chat_response.metadata = {
                    **(chat_response.metadata or {}),
                    "openai:continuation_count": continuation_count,
                }

            from .configuration_updates import REQUEST_KEY, request_configuration

            chat_response.metadata = {
                **(chat_response.metadata or {}),
                REQUEST_KEY: request_configuration(params),
            }

            # Publish only after HTTP success and validated response conversion.
            # Counts never commit these staged, request-local observations.
            if assembly_state["computer_images"] and getattr(response, "status", None) == "completed":
                from .neutral_computer import IMAGES

                chat_response.metadata = {
                    **(chat_response.metadata or {}),
                    IMAGES: copy.deepcopy(assembly_state["computer_images"]),
                }

            # Every preceding attempt was billed, including incomplete
            # continuations and truncation retries whose output was discarded.
            # Merge raw vendor usage through the same normalization used by
            # the final response so cache writes remain counted exactly once.
            accounted_usage = _finalize_billing()
            if accounted_usage is not None:
                chat_response.usage = accounted_usage

            # Emit llm:response event using canonical usage fields from chat_response
            if self.coordinator and hasattr(self.coordinator, "hooks"):
                event_usage: dict[str, Any] = {}
                if chat_response.usage:
                    event_usage["input_tokens"] = chat_response.usage.input_tokens
                    event_usage["output_tokens"] = chat_response.usage.output_tokens
                    if chat_response.usage.cache_read_tokens is not None:
                        event_usage["cache_read_tokens"] = (
                            chat_response.usage.cache_read_tokens
                        )
                    # cache_write_tokens is REQUIRED for a consumer to reconstruct
                    # gross input. Usage.input_tokens is normalized to
                    # "fresh + cache_read" (cache_write subtracted out -- see
                    # _convert_to_chat_response), so gross input is only
                    # recoverable as input_tokens + cache_write_tokens. Omitting
                    # it here silently understated a cold turn's input to just
                    # the fresh remainder (measured: a real 45,320-token cache
                    # write serialized away to nothing, leaving "3"). Emitted
                    # whenever the provider measured it -- None only for
                    # pre-5.6 models, which never write cache and for which
                    # input_tokens is already the full gross.
                    if chat_response.usage.cache_write_tokens is not None:
                        event_usage["cache_write_tokens"] = (
                            chat_response.usage.cache_write_tokens
                        )
                    _cost_usd = getattr(chat_response.usage, "cost_usd", None)
                    event_usage["cost_usd"] = (
                        str(_cost_usd) if _cost_usd is not None else None
                    )
                response_event: dict[str, Any] = {
                    "provider": self.name,
                    "model": params["model"],
                    "usage": event_usage,
                    "status": "ok",
                    "duration_ms": elapsed_ms,
                    "continuation_count": continuation_count
                    if continuation_count > 0
                    else None,
                }
                if self.raw:
                    response_event["raw"] = redact_secrets(
                        redactor.copy(response.model_dump())
                    )
                if captured_rate_limit_info:
                    response_event["rate_limits"] = captured_rate_limit_info
                await self.coordinator.hooks.emit("llm:response", response_event)

            return chat_response

        except asyncio.CancelledError as e:
            _error_billing(e)
            raise
        except kernel_errors.LLMError as e:
            redactor.sanitize_error(e)
            error_billing = _error_billing(e)
            # Phase 2: Kernel error types — emit llm:response error event, then propagate
            elapsed_ms = int((time.time() - start_time) * 1000)
            error_msg = redactor.copy(str(e) or f"{type(e).__name__}: (no message)")
            logger.error("[PROVIDER] %s API error: %s", self.api_label, error_msg)

            if self.coordinator and hasattr(self.coordinator, "hooks"):
                await self.coordinator.hooks.emit(
                    "llm:response",
                    {
                        "status": "error",
                        "duration_ms": elapsed_ms,
                        "error": error_msg,
                        "provider": self.name,
                        "model": params["model"],
                        **error_billing,
                        **({"error_code": e.code, "response_details": e.response_details}
                           if getattr(e, "code", None) == "computer_use_response_invalid"
                           and isinstance(getattr(e, "response_details", None), dict) else {}),
                    },
                )
            raise

        except Exception as e:
            redactor.sanitize_error(e)
            error_billing = _error_billing(e)
            elapsed_ms = int((time.time() - start_time) * 1000)
            # Ensure error message is never empty
            error_msg = redactor.copy(str(e) or f"{type(e).__name__}: (no message)")
            logger.error("[PROVIDER] %s API error: %s", self.api_label, error_msg)

            # Emit error event
            if self.coordinator and hasattr(self.coordinator, "hooks"):
                await self.coordinator.hooks.emit(
                    "llm:response",
                    {
                        "status": "error",
                        "duration_ms": elapsed_ms,
                        "error": error_msg,
                        "provider": self.name,
                        "model": params["model"],
                        **error_billing,
                    },
                )
            # Re-raise with meaningful message if original was empty
            if not str(e):
                raise type(e)(error_msg) from e
            raise

    def _extract_rate_limit_headers(self, headers: Any) -> dict[str, Any]:
        """Extract rate limit information from OpenAI response headers.

        OpenAI returns rate limit headers on every response:
        - x-ratelimit-limit-requests / x-ratelimit-remaining-requests / x-ratelimit-reset-requests
        - x-ratelimit-limit-tokens  / x-ratelimit-remaining-tokens  / x-ratelimit-reset-tokens

        Args:
            headers: Response headers (dict-like object, or None)

        Returns:
            Dict with parsed rate limit values, or empty dict if unavailable.
        """
        if not headers:
            return {}

        def get_int(key: str) -> int | None:
            val = headers.get(key)
            if val is not None:
                try:
                    return int(val)
                except (ValueError, TypeError):
                    pass
            return None

        def get_str(key: str) -> str | None:
            val = headers.get(key)
            if val is not None and val != "":
                return str(val)
            return None

        info: dict[str, Any] = {}

        requests_limit = get_int("x-ratelimit-limit-requests")
        requests_remaining = get_int("x-ratelimit-remaining-requests")
        requests_reset = get_str("x-ratelimit-reset-requests")
        if requests_limit is not None:
            info["requests_limit"] = requests_limit
        if requests_remaining is not None:
            info["requests_remaining"] = requests_remaining
        if requests_reset is not None:
            info["requests_reset"] = requests_reset

        tokens_limit = get_int("x-ratelimit-limit-tokens")
        tokens_remaining = get_int("x-ratelimit-remaining-tokens")
        tokens_reset = get_str("x-ratelimit-reset-tokens")
        if tokens_limit is not None:
            info["tokens_limit"] = tokens_limit
        if tokens_remaining is not None:
            info["tokens_remaining"] = tokens_remaining
        if tokens_reset is not None:
            info["tokens_reset"] = tokens_reset

        return info

    def _canonical_pending_async_call(self, item: dict[str, Any]) -> bool:
        """Only an owning native adapter can qualify a retained pending call.

        Ordinary history, async flags and public metadata grant no exception.
        """
        return False

    def _convert_messages(
        self,
        messages: list[dict[str, Any]],
        *,
        reasoning_replay_scope: str | None = None,
        model: str | None = None,
        ordinary_computer_names: frozenset[str] = frozenset(),
        project_images: bool = True,
    ) -> list[dict[str, Any]]:
        """Convert messages to OpenAI Responses API format.

        Handles:
        - User messages: Simple text content
        - Assistant messages: Reconstructs with tool calls if present
        - Tool messages: Converts to appropriate format

        Args:
            messages: List of message dicts from ChatRequest
            reasoning_replay_scope: Overrides self.reasoning_replay_scope for
                this call ("turn" | "all" | "none"). None inherits config.
            model: Model used for this request. None inherits self.default_model.

        Returns:
            List of OpenAI-formatted message objects per Responses API spec
        """
        from .computer_history import project_failed_computer_history
        from .configuration_updates import compaction_restatement, message_item
        from .neutral_computer import CALLS, KEY, plan_observations, replay_calls

        original_replay = replay_calls(messages)
        messages, self._staged_computer_images = plan_observations(messages, original_replay)

        # An explicit ordinary roster wins over legacy name/shape inference,
        # including tracked IDs retained from a previous request.
        if ordinary_computer_names:
            for message in messages:
                content = message.get("content")
                calls = [
                    *(message.get("tool_calls") or []),
                    *(content if isinstance(content, list) else []),
                ]
                for call in calls:
                    if hasattr(call, "model_dump"):
                        call = call.model_dump()
                    if not isinstance(call, dict):
                        continue
                    identity = call.get("id") or call.get("tool_call_id")
                    neutral = (call.get("metadata") or {}).get(KEY) or (
                        (message.get("metadata") or {}).get(CALLS, {}).get(identity)
                    )
                    if call.get("name") in ordinary_computer_names and not neutral:
                        self._native_call_ids.discard(identity)
                        self._native_call_types.pop(identity, None)
        messages = project_failed_computer_history(
            messages, self._native_call_types,
            ordinary_names=ordinary_computer_names,
        )
        # The failure projector removes call blocks but retains other message
        # metadata. Originals were validated above; strip only removed call
        # provenance from this derived failure view before revalidating it.
        for message in messages:
            metadata = message.get("metadata") or {}
            if CALLS in metadata:
                ids = {
                    (b.get("id") or b.get("tool_call_id"))
                    for b in [
                        *(message.get("tool_calls") or []),
                        *(message.get("content") if isinstance(message.get("content"), list) else []),
                    ] if isinstance(b, dict)
                }
                metadata[CALLS] = {k: v for k, v in metadata[CALLS].items() if k in ids}
        current_replay = replay_calls(messages)
        if project_images:
            messages = project_chat_images(
                messages,
                model=model or self.default_model,
                qualified=self._chat_image_qualification(model or self.default_model)[0],
                native_ids=set(self._native_call_ids) | set(current_replay),
                ordinary_names=ordinary_computer_names,
                vision_override=self._chat_image_qualification(
                    model or self.default_model
                )[1],
            )
        openai_messages = []
        canonical_item_ids = set()
        canonical_response_item_ids = set()
        i = 0
        model_name = model or self.default_model

        # Occurrence counter for _stable_message_id: how many times an assistant
        # message with this exact (content, status) pair has already been emitted
        # in THIS serialization pass. Keyed on the same JSON the id is derived
        # from, so two byte-identical assistant turns in one history still get
        # distinct (but request-to-request stable) ids. Never keyed on list
        # index/position -- compaction rewrites the list and shifts indices,
        # which would reintroduce the same per-request nondeterminism the
        # content-derived id exists to remove.
        _assistant_msg_occurrence: dict[str, int] = defaultdict(int)

        # D3: bound how far back reasoning items are replayed inline. One
        # gate, computed once, applied at the single emission site below --
        # both collection sites keep appending to reasoning_items_to_add
        # unchanged, so the orphan-stripping guard's semantics are untouched.
        _scope = reasoning_replay_scope or self.reasoning_replay_scope
        if _scope == "all":
            _reasoning_cutoff = -1  # every index qualifies
        elif _scope == "none":
            _reasoning_cutoff = len(messages)  # no index qualifies
        else:  # "turn"
            # Ephemeral messages (metadata.ephemeral=True) are not turn
            # boundaries -- they are regenerated tail content injected AFTER
            # the real conversation (context-simple's compaction notice,
            # loop-streaming's per-iteration hook-status injection), not a
            # new user turn. Live post-compaction message lists always end
            # with 1-2 of these; counting them as the boundary collapses the
            # turn window to empty (cutoff lands on the last message index),
            # so EVERY post-compaction request replays zero reasoning items.
            _reasoning_cutoff = max(
                (
                    idx
                    for idx, m in enumerate(messages)
                    if m.get("role") == "user"
                    and not (m.get("metadata") or {}).get("ephemeral")
                ),
                default=-1,
            )

        while i < len(messages):
            msg = messages[i]
            update = message_item(msg)
            if update is not None:
                openai_messages.append(update)
                i += 1
                continue
            window = self._compacted_window(msg, model_name)
            if window is not None:
                # Standalone compact output is already canonical. Preserve the
                # full list byte-for-byte in JSON values, including retained
                # items before/after encrypted state; do not repair inside it.
                openai_messages.extend(window)
                canonical_item_ids.update(id(item) for item in window)
                restatement = compaction_restatement(msg)
                if restatement is not None:
                    openai_messages.append(restatement)
                i += 1
                continue
            # Replay output only for assistant messages. Consumers can derive
            # another role/content view while retaining response metadata;
            # that metadata must not replace their supplied input.
            if (
                msg.get("role") == "assistant"
                and "openai:output_items" in (msg.get("metadata") or {})
            ):
                from ._response_handling import replay_output_items

                output = []
                for item in replay_output_items(msg["metadata"]["openai:output_items"]):
                    if item.get("type") == "reasoning" and i <= _reasoning_cutoff:
                        # Apply the same configured request-view policy as
                        # metadata-less legacy turns; never edit saved items.
                        continue
                    identity = item.get("call_id")
                    if item.get("type") == "computer_call" and identity in original_replay:
                        # The failure projector can remove a validated neutral
                        # call/result pair in this derived view after a new user
                        # message. Do not resurrect it from output metadata.
                        if identity not in current_replay:
                            continue
                        record = current_replay[identity]
                        if (
                            item.get("actions") != record["vendor_actions"]
                            or item.get("pending_safety_checks")
                        ):
                            raise kernel_errors.InvalidRequestError(
                                "Canonical neutral computer item disagrees with its binding "
                                "or contains pending safety requirements",
                                provider=self.name, retryable=False,
                            )
                        # Do not mark a neutral alias as legacy native. Its real
                        # result needs neutral validation, reference retention
                        # and final model/endpoint fallback in compile_request.
                        self._native_call_ids.discard(identity)
                        self._native_call_types.pop(identity, None)
                        output.append(item)
                        continue
                    if item.get("type") in {"computer_call", "apply_patch_call"}:
                        self._native_call_ids.add(identity)
                        if item["type"] == "computer_call":
                            self._native_call_types[identity] = "computer"
                    elif item.get("type") in {"function_call", "tool_call"}:
                        # Historical calls retain their captured protocol even
                        # after tools change or legacy inference tracked the ID.
                        self._native_call_ids.discard(identity)
                        self._native_call_types.pop(identity, None)
                    output.append(item)
                openai_messages.extend(output)
                canonical_item_ids.update(id(item) for item in output)
                canonical_response_item_ids.update(id(item) for item in output)
                i += 1
                continue
            role = msg.get("role")
            content = msg.get("content", "")

            # System messages are handled via top-level `instructions`, except
            # stable GPT-6.2/6.3 prefixes routed here as a cacheable `developer`
            # item at input[0] (which NativeResponsesProvider also tracks via
            # `self.seen` so `previous_response_id` continuations never resend it).
            if role == "system":
                meta = msg.get("metadata")
                if isinstance(meta, dict) and meta.get("_cached_developer_prefix") is True:
                    text = instruction_text(content)
                    if text:
                        openai_messages.append(
                            {
                                "role": "developer",
                                "content": [{"type": "input_text", "text": text}],
                            }
                        )
                i += 1
                continue

            # Handle tool result messages - use native function_call_output format
            if role == "tool":
                while i < len(messages) and messages[i].get("role") == "tool":
                    tool_msg = messages[i]
                    tool_call_id = tool_msg.get("tool_call_id")
                    tool_content = tool_msg.get("content", "")
                    tool_name = tool_msg.get("tool_name", "unknown")

                    if tool_call_id:
                        # Use computer_call_output (with an image envelope, not
                        # a stringified blob) for native computer calls. This
                        # must be checked before the generic native-call branch
                        # below, since computer call_ids are also present in
                        # _native_call_ids but need a different result shape.
                        if tool_call_id in current_replay:
                            # The neutral compiler validates the actual screenshot
                            # and retains accompanying reference text. A legacy
                            # native image-only envelope would discard it or fail.
                            rich_output = (
                                _convert_function_tool_output_content(tool_content, model_name)
                                if isinstance(tool_content, list) else None
                            )
                            openai_messages.append({
                                "type": "function_call_output",
                                "call_id": tool_call_id,
                                "output": (
                                    rich_output if rich_output is not None
                                    else tool_content if isinstance(tool_content, str)
                                    else json.dumps(tool_content)
                                ),
                            })
                        elif self._native_call_types.get(tool_call_id) == "computer":
                            try:
                                image_url = _extract_computer_screenshot_data_url(tool_content)
                            except ValueError as exc:
                                from ._computer_result import result_kind
                                error = kernel_errors.InvalidRequestError(
                                    "Native computer result has no valid screenshot. The original tool "
                                    "result is preserved; no image was invented and no tool was replayed. "
                                    "Resolve the structured tool error or safety stop before continuing.",
                                    provider=self.name, retryable=False,
                                )
                                error.code = "computer_result_not_image"
                                error.tool_call_id = tool_call_id
                                error.result_kind = result_kind(tool_content)
                                raise error from exc
                            openai_messages.append(
                                {
                                    "type": "computer_call_output",
                                    "call_id": tool_call_id,
                                    "output": {
                                        "type": "computer_screenshot",
                                        "image_url": image_url,
                                        "detail": "original",
                                    },
                                }
                            )
                        # Use apply_patch_call_output for native apply_patch calls
                        elif tool_call_id in self._native_call_ids:
                            output_str = (
                                tool_content
                                if isinstance(tool_content, str)
                                else json.dumps(tool_content)
                            )
                            # Determine status: "failed" if content signals error, else "completed"
                            _patch_status = "completed"
                            if (
                                isinstance(tool_content, dict)
                                and tool_content.get("success") is False
                            ):
                                _patch_status = "failed"
                            elif isinstance(tool_content, str):
                                try:
                                    _parsed = json.loads(tool_content)
                                    if (
                                        isinstance(_parsed, dict)
                                        and _parsed.get("success") is False
                                    ):
                                        _patch_status = "failed"
                                except (json.JSONDecodeError, TypeError):
                                    # Not JSON — infer status from output format.
                                    # apply_patch success = git-style status lines
                                    # ("M file.py", "A new.py", "D old.py", "R a -> b").
                                    # Any other non-empty string is an error message.
                                    _first = (
                                        tool_content.split("\n", 1)[0]
                                        if tool_content
                                        else ""
                                    )
                                    if _first and _first[:2] not in (
                                        "M ",
                                        "A ",
                                        "D ",
                                        "R ",
                                    ):
                                        _patch_status = "failed"

                            openai_messages.append(
                                {
                                    "type": "apply_patch_call_output",
                                    "call_id": tool_call_id,
                                    "output": output_str,
                                    "status": _patch_status,
                                }
                            )
                        else:
                            # Standard function_call_output format
                            # Per OpenAI Responses API spec (see ai_context/openai-api-guide.txt)
                            rich_output = (
                                _convert_function_tool_output_content(
                                    tool_content, model_name
                                )
                                if isinstance(tool_content, list)
                                else None
                            )
                            output = (
                                rich_output
                                if rich_output is not None
                                else (
                                    tool_content
                                    if isinstance(tool_content, str)
                                    else json.dumps(tool_content)
                                )
                            )
                            openai_messages.append(
                                {
                                    "type": "function_call_output",
                                    "call_id": tool_call_id,
                                    "output": output,
                                }
                            )
                    else:
                        # Fallback for messages without tool_call_id (legacy/compacted messages)
                        self._assembly_log(
                            "warning",
                            f"Tool result missing tool_call_id for '{tool_name}', using text fallback. "
                            "This may reduce model accuracy for multi-tool scenarios."
                        )
                        openai_messages.append(
                            {
                                "role": "user",
                                "content": [
                                    {
                                        "type": "input_text",
                                        "text": f"[Tool: {tool_name}]\n{tool_content}",
                                    }
                                ],
                            }
                        )
                    i += 1
                continue

            # Handle assistant messages
            if role == "assistant":
                assistant_content = []
                reasoning_items_to_add = []  # Top-level reasoning items (not in message content)
                function_call_items = []  # function_call items to add as top-level
                metadata = msg.get("metadata", {})

                # Handle tool_calls field (from context storage, Anthropic-style)
                tool_calls_field = msg.get("tool_calls", [])
                for tc in tool_calls_field:
                    tc_id = tc.get("id") or tc.get("tool_call_id", "")
                    tc_name = tc.get("name", tc.get("tool", ""))
                    tc_args = tc.get("arguments") or tc.get("input", {})
                    def equivalent_block(block, identity=tc_id, name=tc_name, arguments=tc_args):
                        if not isinstance(block, dict) or block.get("type") != "tool_call":
                            return False
                        if block.get("id") != identity or block.get("name") != name:
                            return False
                        try:
                            left = json.loads(arguments) if isinstance(arguments, str) else arguments
                            right = block.get("input")
                            right = json.loads(right) if isinstance(right, str) else right
                        except ValueError:
                            return False
                        return left == right
                    if isinstance(content, list) and any(
                        equivalent_block(block) for block in content
                    ):
                        # Core permits both equivalent storage representations.
                        # They are one neutral call, not two wire executions.
                        continue
                    if isinstance(tc_args, str):
                        tc_args_str = tc_args
                    else:
                        tc_args_str = json.dumps(tc_args) if tc_args else "{}"
                    if tc_id and tc_name:
                        function_call_items.append(
                            {
                                "type": "function_call",
                                "call_id": tc_id,
                                "name": tc_name,
                                "arguments": tc_args_str,
                            }
                        )

                # Handle structured content (list of blocks)
                if isinstance(content, list):
                    for block in content:
                        # Handle dict blocks (from context storage)
                        if isinstance(block, dict):
                            block_type = block.get("type")
                            if block_type == "text":
                                assistant_content.append(
                                    {
                                        "type": "output_text",
                                        "text": block.get("text", ""),
                                    }
                                )
                            elif block_type == "tool_call":
                                # Convert tool_call block to function_call item
                                tc_id = block.get("id", "")
                                tc_name = block.get("name", "")
                                tc_input = block.get("input", {})
                                if isinstance(tc_input, str):
                                    try:
                                        tc_input = json.loads(tc_input)
                                    except (json.JSONDecodeError, TypeError):
                                        tc_input = {}
                                if not isinstance(tc_input, dict):
                                    tc_input = {}
                                if tc_id and tc_name:
                                    # Detect historical native apply_patch_call by operation shape:
                                    # native calls store {"type": <op>, "path": ..., "diff": ...}
                                    # where <op> is one of the known operation types.
                                    _native_op_types = {
                                        "update_file",
                                        "create_file",
                                        "delete_file",
                                        "rename_file",
                                    }
                                    if (
                                        tc_name == "apply_patch"
                                        and self._has_standard_openai_endpoint()
                                        and tc_input.get("type") in _native_op_types
                                    ):
                                        # Restore as native apply_patch_call so the output
                                        # is also replayed with the correct type.
                                        self._native_call_ids.add(tc_id)
                                        function_call_items.append(
                                            {
                                                "type": "apply_patch_call",
                                                "call_id": tc_id,
                                                "operation": {
                                                    k: v
                                                    for k, v in tc_input.items()
                                                    if not (
                                                        k == "diff"
                                                        and tc_input.get("type")
                                                        not in (
                                                            "create_file",
                                                            "update_file",
                                                        )
                                                    )
                                                },
                                                "status": "completed",
                                            }
                                        )
                                    elif tc_name == "computer" and tc_name not in ordinary_computer_names and not tc_input.get("version") and isinstance(
                                        tc_input.get("actions"), list
                                    ):
                                        # Detect historical native computer_call by input
                                        # shape: native calls store {"actions": [...]}
                                        # (see _extract_computer_actions). Restore as
                                        # native computer_call so the result is replayed
                                        # with computer_call_output, not function_call_output.
                                        self._native_call_ids.add(tc_id)
                                        self._native_call_types[tc_id] = "computer"
                                        function_call_items.append(
                                            {
                                                "type": "computer_call",
                                                "call_id": tc_id,
                                                "actions": tc_input.get("actions", []),
                                                "status": "completed",
                                            }
                                        )
                                    else:
                                        tc_args_str = (
                                            json.dumps(tc_input) if tc_input else "{}"
                                        )
                                        function_call_items.append(
                                            {
                                                "type": "function_call",
                                                "call_id": tc_id,
                                                "name": tc_name,
                                                "arguments": tc_args_str,
                                            }
                                        )
                            elif block_type == "thinking":
                                # Extract reasoning state for top-level insertion
                                # Reasoning items must be top-level in input, not in message content!
                                block_content = block.get("content")
                                encrypted_content, reasoning_id, stored_summary = (
                                    _decode_reasoning_state(block_content)
                                )
                                if reasoning_id:
                                    reasoning_item = {
                                        "type": "reasoning",
                                        "id": reasoning_id,
                                    }
                                    if encrypted_content:
                                        reasoning_item["encrypted_content"] = (
                                            encrypted_content
                                        )
                                    # Always include summary (required by OpenAI API).
                                    # Use thinking text when available, falling back to
                                    # the decoded stored summary, empty list otherwise.
                                    thinking_text = (
                                        block.get("thinking") or stored_summary
                                    )
                                    reasoning_item["summary"] = (
                                        [
                                            {
                                                "type": "summary_text",
                                                "text": thinking_text,
                                            }
                                        ]
                                        if thinking_text
                                        else []
                                    )
                                    reasoning_items_to_add.append(reasoning_item)
                        elif hasattr(block, "type"):
                            # Handle ContentBlock objects (TextBlock, ThinkingBlock, ToolCallBlock, etc.)
                            if block.type == "text":
                                assistant_content.append(
                                    {"type": "output_text", "text": block.text}
                                )
                            elif block.type == "tool_call":
                                # Convert ToolCallBlock to function_call item
                                tc_id = getattr(block, "id", "")
                                tc_name = getattr(block, "name", "")
                                tc_input = getattr(block, "input", {})
                                if isinstance(tc_input, str):
                                    try:
                                        tc_input = json.loads(tc_input)
                                    except (json.JSONDecodeError, TypeError):
                                        tc_input = {}
                                if not isinstance(tc_input, dict):
                                    tc_input = {}
                                if tc_id and tc_name:
                                    # Detect historical native apply_patch_call by operation shape:
                                    # native calls store {"type": <op>, "path": ..., "diff": ...}
                                    # where <op> is one of the known operation types.
                                    _native_op_types = {
                                        "update_file",
                                        "create_file",
                                        "delete_file",
                                        "rename_file",
                                    }
                                    if tc_name == "computer" and tc_name not in ordinary_computer_names and not tc_input.get("version") and isinstance(
                                        tc_input.get("actions"), list
                                    ):
                                        # Detect historical native computer_call by input
                                        # shape: native calls store {"actions": [...]}
                                        # (see _extract_computer_actions). Restore as
                                        # native computer_call so the result is replayed
                                        # with computer_call_output, not
                                        # function_call_output.
                                        self._native_call_ids.add(tc_id)
                                        self._native_call_types[tc_id] = "computer"
                                        function_call_items.append(
                                            {
                                                "type": "computer_call",
                                                "call_id": tc_id,
                                                "actions": tc_input.get("actions", []),
                                                "status": "completed",
                                            }
                                        )
                                    elif (
                                        tc_name == "apply_patch"
                                        and self._has_standard_openai_endpoint()
                                        and tc_input.get("type") in _native_op_types
                                    ):
                                        # Restore as native apply_patch_call so the output
                                        # is also replayed with the correct type.
                                        self._native_call_ids.add(tc_id)
                                        function_call_items.append(
                                            {
                                                "type": "apply_patch_call",
                                                "call_id": tc_id,
                                                "operation": {
                                                    k: v
                                                    for k, v in tc_input.items()
                                                    if not (
                                                        k == "diff"
                                                        and tc_input.get("type")
                                                        not in (
                                                            "create_file",
                                                            "update_file",
                                                        )
                                                    )
                                                },
                                                "status": "completed",
                                            }
                                        )
                                    else:
                                        tc_args_str = (
                                            json.dumps(tc_input) if tc_input else "{}"
                                        )
                                        function_call_items.append(
                                            {
                                                "type": "function_call",
                                                "call_id": tc_id,
                                                "name": tc_name,
                                                "arguments": tc_args_str,
                                            }
                                        )
                            elif block.type == "thinking":
                                # Extract reasoning state for top-level insertion
                                # Reasoning items must be top-level in input, not in message content!
                                block_content = getattr(block, "content", None)
                                encrypted_content, reasoning_id, stored_summary = (
                                    _decode_reasoning_state(block_content)
                                )

                                if (
                                    reasoning_id
                                ):  # Only include if we have a reasoning ID
                                    reasoning_item = {
                                        "type": "reasoning",
                                        "id": reasoning_id,
                                    }

                                    # Add encrypted content if available
                                    if encrypted_content:
                                        reasoning_item["encrypted_content"] = (
                                            encrypted_content
                                        )

                                    # Always include summary (required by OpenAI API).
                                    # Use thinking text when available, falling back to
                                    # the decoded stored summary, empty list otherwise.
                                    thinking_text = (
                                        getattr(block, "thinking", None)
                                        if hasattr(block, "thinking")
                                        else None
                                    ) or stored_summary
                                    reasoning_item["summary"] = (
                                        [
                                            {
                                                "type": "summary_text",
                                                "text": thinking_text,
                                            }
                                        ]
                                        if thinking_text
                                        else []
                                    )

                                    reasoning_items_to_add.append(reasoning_item)

                # Handle simple string content
                elif isinstance(content, str) and content:
                    assistant_content.append({"type": "output_text", "text": content})

                # Defensive: strip orphaned reasoning items that have no encrypted_content.
                # These occur when the model reasoned but include=[reasoning.encrypted_content]
                # was not requested — the reasoning ID exists but can't be sent back, causing 404s.
                if metadata and metadata.get(METADATA_REASONING_ITEMS):
                    # Strip PER-ITEM: a reasoning item without encrypted_content is
                    # an orphaned reference the API rejects (bare rs_* id -> 404).
                    # A turn can mix usable and orphaned reasoning items (e.g. one
                    # thinking block carried encrypted_content, another did not); an
                    # all-or-nothing check keyed on any() would keep the orphans
                    # whenever a single sibling was usable, still failing the request.
                    kept = [
                        item
                        for item in reasoning_items_to_add
                        if not (
                            isinstance(item, dict)
                            and item.get("type") == "reasoning"
                            and not item.get("encrypted_content")
                        )
                    ]
                    if len(kept) != len(reasoning_items_to_add):
                        self._assembly_log(
                            "warning",
                            "[PROVIDER] Reasoning IDs in metadata but encrypted_content unavailable. "
                            "Stripping %d orphaned reasoning reference(s) to prevent API errors. "
                            "Ensure include=[reasoning.encrypted_content] is requested for store=false.",
                            len(reasoning_items_to_add) - len(kept),
                        )
                        reasoning_items_to_add[:] = kept

                # Add reasoning items as TOP-LEVEL entries (before assistant message)
                # Per OpenAI Responses API: reasoning items must be top-level, not in message content
                # D3: bounded by reasoning_replay_scope -- only emit for assistant
                # turns after the cutoff (collection above is unaffected).
                if reasoning_items_to_add:
                    # Observability: the live capture wave could not confirm the
                    # resolved cutoff from captures alone -- this closes that gap.
                    self._assembly_log(
                        "debug",
                        "[PROVIDER] reasoning replay gate: msg_idx=%d cutoff=%d candidates=%d emit=%s",
                        i,
                        _reasoning_cutoff,
                        len(reasoning_items_to_add),
                        i > _reasoning_cutoff,
                    )
                if i > _reasoning_cutoff:
                    openai_messages.extend(reasoning_items_to_add)

                # BREAK 3, second half -- hosted tool-search items replayed
                # VERBATIM and in wire order (reasoning -> tool_search_call ->
                # tool_search_output -> function_call, as measured on the wire).
                # These are not model output; they are the record of WHICH
                # tools got loaded. Drop them and, per `TS:854`, those tools
                # cease to exist for the model AND the cache breaks forward --
                # so unlike reasoning replay they are NOT gated by
                # reasoning_replay_scope, and not gated on tool_search.mode
                # either. The API accepts them back as input items on the round
                # trip (measured, probe `bub` G2).
                if metadata:
                    for _ts_item in metadata.get(METADATA_TOOL_SEARCH_ITEMS) or []:
                        if isinstance(_ts_item, dict):
                            openai_messages.append(dict(_ts_item))

                # Only add assistant message if there's content
                if assistant_content:
                    _occ_key = json.dumps(
                        {"content": assistant_content, "status": "completed"},
                        sort_keys=True,
                        ensure_ascii=False,
                    )
                    _occ = _assistant_msg_occurrence[_occ_key]
                    _assistant_msg_occurrence[_occ_key] = _occ + 1
                    openai_messages.append(
                        _build_assistant_message_item(
                            assistant_content, occurrence_index=_occ
                        )
                    )

                # Add function_call items as TOP-LEVEL entries (after assistant message)
                # Per OpenAI Responses API: function_call items are separate from message content
                #
                # BREAK 6, second half -- MEASURED ON THE WIRE, NOT PREDICTED.
                # A `function_call` the model emitted from inside a namespace
                # must be round-tripped WITH its `namespace` field or the next
                # request is HTTP 400: "Missing namespace for function_call
                # 'glob'. It does not exist in the default namespace."
                # `ToolCall` has no namespace field, so the value comes from the
                # captured metadata; the configured table is the fallback for
                # the case metadata cannot cover (compaction dropped the
                # carrying message -- break 5 -- or the transcript predates
                # this fix). Stamped at the single emission site so every
                # branch that built a function_call item is covered.
                _ns_map = (metadata or {}).get(METADATA_TOOL_CALL_NAMESPACES) or {}
                for fc_item in function_call_items:
                    if isinstance(fc_item, dict) and not fc_item.get("namespace"):
                        _ns = _ns_map.get(fc_item.get("call_id"))
                        if not _ns and self.tool_search_mode == (
                            TOOL_SEARCH_MODE_NAMESPACED
                        ):
                            _ns = namespace_for_member(
                                str(fc_item.get("name") or ""),
                                self.tool_search_namespaces,
                            )
                        if _ns:
                            fc_item["namespace"] = _ns
                    openai_messages.append(fc_item)

                i += 1

            # Handle developer messages as XML-wrapped user messages
            elif role == "developer":
                content = instruction_text(content)
                wrapped = f"<context_file>\n{content}\n</context_file>"
                openai_messages.append(
                    {
                        "role": "user",
                        "content": [{"type": "input_text", "text": wrapped}],
                    }
                )
                i += 1

            # Handle user messages
            elif role == "user":
                # Handle structured content (list of blocks including text and images)
                if isinstance(content, list):
                    content_items = []
                    for block in content:
                        if isinstance(block, dict):
                            block_type = block.get("type")
                            if block_type == "text":
                                content_items.append(
                                    {
                                        "type": "input_text",
                                        "text": block.get("text", ""),
                                    }
                                )
                            elif block_type == "image":
                                content_items.append({
                                    "type": "input_image",
                                    "image_url": _chat_image_url(block),
                                })

                    if content_items:
                        openai_messages.append(
                            {"role": "user", "content": content_items}
                        )
                else:
                    # Simple string content
                    openai_messages.append(
                        {
                            "role": "user",
                            "content": [{"type": "input_text", "text": content}],
                        }
                    )
                i += 1
            else:
                # Unknown role - skip
                self._assembly_log("warning", f"Unknown message role: {role}")
                i += 1

        # Canonical response calls require real matching results, including
        # after a failed-computer request projection. Never let authoritative
        # metadata resurrect a call whose result was replaced by reference text.
        # Standalone compact windows stay opaque and are deliberately exempt.
        response_output_types = {
            "function_call": "function_call_output",
            "tool_call": "function_call_output",
            "custom_tool_call": "custom_tool_call_output",
            "apply_patch_call": "apply_patch_call_output",
            "computer_call": "computer_call_output",
        }
        for index, item in enumerate(openai_messages):
            expected = response_output_types.get(item.get("type"))
            if id(item) not in canonical_response_item_ids or expected is None:
                continue
            identity = item.get("call_id")
            if item.get("type") == "computer_call" and identity in current_replay:
                # This intermediate is consumed by compile_request before count
                # or dispatch, never sent as a native result on its own.
                expected = "function_call_output"
            results = [
                (result_index, result)
                for result_index, result in enumerate(openai_messages)
                if result.get("call_id") == identity and result.get("type") == expected
            ]
            any_results = any(
                result.get("call_id") == identity
                and result.get("type") in response_output_types.values()
                for result in openai_messages
            )
            if identity and not any_results and self._canonical_pending_async_call(item):
                continue
            if (
                not identity or len(results) != 1 or results[0][0] <= index
            ):
                raise kernel_errors.InvalidRequestError(
                    "Canonical response call has no unique following real result; "
                    "original history is preserved, no result was synthesized and "
                    "no failed computer call was resurrected.",
                    provider=self.name, retryable=False,
                )

        # P4 wire-path invariant: every function_call item replayed into the
        # input MUST have a paired output by call_id, or the API rejects the
        # whole request (400 "No tool output found for function call
        # <call_id>") and kills the session. The message-level repair
        # (_find_missing_tool_results) is the primary net; this is the
        # last-resort backstop at the wire format itself — if an orphan
        # slipped through, synthesize an error output rather than letting the
        # request 400.
        #
        # "Paired" is _PAIRED_OUTPUT_ITEM_TYPES, NOT function_call_output
        # alone. A native tool's result is emitted in its own envelope
        # (apply_patch_call_output / computer_call_output) above, so counting
        # only function_call_output declares a real, successful native result
        # missing and appends a fabricated "result missing" error beside it:
        # two contradictory results for one call_id.
        output_call_ids = {
            item.get("call_id")
            for item in openai_messages
            if isinstance(item, dict) and item.get("type") in _PAIRED_OUTPUT_ITEM_TYPES
        }
        repaired: list[dict[str, Any]] = []
        for item in openai_messages:
            repaired.append(item)
            if (
                isinstance(item, dict)
                and id(item) not in canonical_item_ids
                and item.get("type") == "function_call"
                and item.get("call_id")
                and item["call_id"] not in output_call_ids
            ):
                self._assembly_log(
                    "warning",
                    "[PROVIDER] Orphaned function_call %s (%s) reached the wire "
                    "path with no paired output; synthesizing an error output "
                    "to keep the request valid.",
                    item["call_id"],
                    item.get("name", "?"),
                )
                repaired.append(
                    {
                        "type": "function_call_output",
                        "call_id": item["call_id"],
                        "output": (
                            "[error] Tool execution result missing (the call was "
                            "interrupted). Synthesized to preserve conversation "
                            "validity — re-issue the tool call if still needed."
                        ),
                    }
                )
        return repaired

    def _convert_tools_from_request(
        self, tools: list, model_name: str | None = None
    ) -> list[dict[str, Any]]:
        """Convert ToolSpec objects from ChatRequest to OpenAI format.

        Handles both user-defined function tools and native OpenAI-hosted tools
        (web_search_preview, file_search, code_interpreter).

        Native tools are passed through directly when specified as dicts with
        a recognized 'type' field. User-defined tools are converted to function
        tool format.

        Args:
            tools: List of ToolSpec objects or native tool dicts
            model_name: Model actually being used for this request. Required to
                decide whether the native `{"type": "apply_patch"}` tool shape is
                safe to send (not every model supports it — see
                ModelCapabilities.supports_native_apply_patch). Falls back to
                self.default_model when omitted (e.g. existing call sites/tests).

        Returns:
            List of OpenAI-formatted tool definitions
        """
        openai_tools = []
        resolved_model = model_name or self.default_model

        # Lazy detection of native apply_patch engine via coordinator capability.
        # Once detected, the flag persists — no repeated lookups.
        if not self._apply_patch_native:
            get_capability = getattr(self.coordinator, "get_capability", None)
            engine = get_capability("apply_patch.engine") if callable(get_capability) else None
            if engine == "native":
                self._apply_patch_native = True

        for tool in tools:
            from .neutral_computer import has_intent, ordinary, validate_intent
            if has_intent(tool):
                validate_intent(tool)
                # Keep a clean function declaration until final overrides and
                # endpoint/model selection have been resolved by the compiler.
                openai_tools.append(ordinary(tool))
                continue
            if response_field(tool, "type") == "custom":
                # Custom tools have raw-text/grammar input, not JSON-schema
                # function input. Keep their actual declaration and never
                # silently convert them into a different callable contract.
                declaration = tool if isinstance(tool, dict) else tool.model_dump()
                openai_tools.append(copy.deepcopy({
                    key: value for key, value in declaration.items()
                    if key in {"type", "name", "description", "format"} and value is not None
                }))
                continue
            # Check if this is a native OpenAI tool (dict with recognized type)
            if isinstance(tool, dict):
                tool_type = tool.get("type", "")
                if tool_type in NATIVE_TOOL_TYPES:
                    # Pass through native tools directly (web_search_preview, file_search, code_interpreter)
                    openai_tools.append(tool)
                    continue
                # Fall through to handle as function tool if type is "function" or unrecognized

            # Handle ToolSpec objects (user-defined function tools)
            if hasattr(tool, "name"):
                # Native `computer` tool carried via ToolSpec extras. ToolSpec
                # is declared `extra="allow"` (amplifier_core.message_models),
                # so a tool that exposes `native_tool_spec = {"type": "computer"}`
                # (see amplifier-module-loop-streaming's native-tool-spec
                # mechanism) rides a `type="computer"` attribute onto the
                # resulting ToolSpec instance untouched. Detect it the same
                # way: an extra attribute, not a hardcoded name check.
                #
                # Unlike apply_patch, `computer` must be emitted completely
                # bare -- no name/description/parameters. Live Responses API
                # traffic confirms the tool accepts *zero* declaration fields:
                # `{"type": "computer"}` -> 200; `display_width`,
                # `display_height`, `environment`, `display_width_px` (any of
                # them, alone) -> 400 "Unknown parameter". Forwarding
                # tool.description/tool.parameters here would break the
                # request outright, so this branch discards them by
                # construction rather than by omission.
                if getattr(tool, "type", None) == "computer":
                    openai_tools.append(self.get_native_computer_tool_spec())
                    continue

                # Special handling for apply_patch with native engine — but only
                # on standard OpenAI endpoints and for models confirmed to
                # support OpenAI's native apply_patch tool type. Sending
                # {"type": "apply_patch"} to an unsupported model (e.g.
                # gpt-5-mini) or a non-OpenAI Responses server (e.g. llama.cpp)
                # causes the server to reject or skip the tool. Fall back to the
                # already-supported function-tool shape in those cases.
                if tool.name == "apply_patch" and self._apply_patch_native:
                    if (
                        self._has_standard_openai_endpoint()
                        and get_capabilities(resolved_model).supports_native_apply_patch
                    ):
                        openai_tools.append({"type": "apply_patch"})
                        continue
                    self._assembly_log(
                        "info",
                        "[PROVIDER] %s does not support native apply_patch; "
                        "falling back to function-tool mode for this request.",
                        resolved_model
                        if self._has_standard_openai_endpoint()
                        else f"Custom endpoint for {resolved_model}",
                    )

                # Responses normalizes an omitted `strict` field to strict mode,
                # which rejects otherwise-valid schemas with optional properties.
                # ToolSpec permits provider-specific extras, so preserve an explicit
                # bool opt-in/out without adding a core ToolSpec field or modifying
                # the caller's schema.
                strict = getattr(tool, "strict", False)
                openai_tools.append(
                    {
                        "type": "function",
                        "name": tool.name,
                        "description": tool.description or "",
                        "parameters": tool.parameters,
                        "strict": strict if isinstance(strict, bool) else False,
                    }
                )
            elif isinstance(tool, dict) and "name" in tool:
                # Handle dict-format function tool
                strict = tool.get("strict", False)
                openai_tools.append(
                    {
                        "type": "function",
                        "name": tool.get("name", ""),
                        "description": tool.get("description", ""),
                        "parameters": tool.get("parameters", {}),
                        "strict": strict if isinstance(strict, bool) else False,
                    }
                )

        # tool_search.mode == "off" (the default) returns here, byte-identical
        # to the shipped behaviour. The namespaced branch is strictly
        # downstream of the same conversion, so the two paths cannot drift.
        if self.tool_search_mode != TOOL_SEARCH_MODE_NAMESPACED:
            return openai_tools

        block, extra_item = self._assemble_deferred_tools(openai_tools)
        self._pending_additional_tools_item = extra_item
        return block

    def _assemble_deferred_tools(
        self, flat_tools: list[dict[str, Any]]
    ) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
        """Split a flat tool list into (namespaced tools block, additional_tools item).

        The whole point of this lever is that discovery must be an APPEND, never
        an edit of the pinned head. That applies to our own roster too: once the
        `tools` block has been assembled for a session, a tool registered
        mid-session (a mode contributing tools, a skill activating one) must NOT
        be spliced into that block -- `12v` measured that a 2.1% byte change to
        the tools array zeroes the cache outright. It goes into a developer-role
        `additional_tools` INPUT item instead (`TS:870-890`), which lands in the
        `input` array and leaves the head untouched.

        The item is emitted at the input tail on every subsequent request. That
        keeps it monotone: everything before it is an unchanged prefix, so the
        cache is preserved and only the tail region is re-written. `TS:893`'s
        contract is about not letting the item drift EARLIER (which would change
        which tools the model saw at a given point); pinning it to the tail
        never does that.

        A tool that DISAPPEARS from the roster is the one case that does force a
        block rebuild, and it is taken deliberately: continuing to advertise a
        tool the loop can no longer dispatch would let the model call something
        that does not exist. Correctness beats one cold cache rebuild, and the
        rebuild is logged by name.
        """
        present = {
            t["name"]
            for t in flat_tools
            if isinstance(t, dict) and t.get("type") == "function" and "name" in t
        }

        if self._tool_search_roster is None:
            self._tool_search_roster = frozenset(present)
        elif not self._tool_search_roster <= present:
            missing = sorted(self._tool_search_roster - present)
            self._assembly_log(
                "warning",
                "[PROVIDER] tool_search.mode=namespaced: %d tool(s) left the "
                "roster mid-session (%s). Rebuilding the tools block, which costs "
                "one cold prompt-cache rebuild -- taken deliberately so the model "
                "is never offered a tool the loop cannot dispatch.",
                len(missing),
                ", ".join(missing),
            )
            self._tool_search_roster = frozenset(present)
            self._tool_search_extra.clear()

        roster = self._tool_search_roster
        in_block = [
            t
            for t in flat_tools
            if not (
                isinstance(t, dict)
                and t.get("type") == "function"
                and t.get("name") not in roster
            )
        ]
        for t in flat_tools:
            if (
                isinstance(t, dict)
                and t.get("type") == "function"
                and t.get("name") not in roster
            ):
                self._tool_search_extra.setdefault(t["name"], t)

        block = build_namespaced_tools(
            in_block,
            self.tool_search_namespaces,
            self.tool_search_always_loaded,
            deferred_warnings=getattr(self, "_deferred_namespace_warnings", None),
        )
        extra_item = build_additional_tools_item(
            [self._tool_search_extra[n] for n in sorted(self._tool_search_extra)]
        )
        return block, extra_item

    def _error_response_observations(self, error: BaseException) -> tuple[Any, ...]:
        """Return additional request-owned response evidence on transport failure.

        The default HTTP path has no hidden generations. Adapters may return
        confirmed terminal responses plus usage-less sentinels for unresolved
        successors. Observations must belong to the current request and must
        not duplicate responses already returned to base completion. This hook
        neither dispatches work nor records costs; endpoint pricing still uses
        ``_compute_attempt_cost`` and finalization remains base-owned.
        """
        return ()

    def _known_attempt_cost(self, response: Any) -> Decimal | None:
        """Return a cached known subtotal when an adapter's total is unknown.

        Used only for terminal error accounting after ``_compute_attempt_cost``
        returns None. The default has no partial price evidence. An override
        must return a non-overlapping confirmed subtotal for this exact response,
        never reprice components, dispatch work or invoke the cost accumulator.
        Returning zero means an evidenced zero; None means no known subtotal.
        This value never becomes the complete ``Usage.cost_usd``.
        """
        return None

    def _compute_attempt_cost(self, response: Any) -> Decimal | None:
        """Return one response's token cost without mutating provider state.

        Subclasses with endpoint-specific pricing override this seam. The
        completion path aggregates every billed response exactly once after all
        attempts have completed, using the same result this base conversion
        places on its standalone response usage.
        """
        if _has_unpriced_gpt_6_2_mode(response):
            return None
        usage_obj = getattr(response, "usage", None)
        if usage_obj is None:
            return None
        input_details = getattr(usage_obj, "input_tokens_details", None)
        model = getattr(response, "model", None)
        if isinstance(model, str) and model in HEALTHCARE_PRICING_MODELS:
            if not self._has_standard_openai_endpoint():
                return None

            def reported(obj: Any, key: str) -> Any:
                # SDK defaults/coercions cannot supply absent wire evidence.
                fields_set = getattr(obj, "model_fields_set", None)
                if fields_set is not None and key not in fields_set:
                    return None
                return getattr(obj, key, None)

            split = reported(input_details, "cache_write_tokens_details")
            if isinstance(split, _RawResponseObject):
                # Raw wrappers contain only fields actually present on the wire.
                split = split.model_dump()
            elif hasattr(split, "model_dump"):
                split = split.model_dump(exclude_unset=True)
            return compute_cost(
                model,
                prompt_tokens=reported(usage_obj, "input_tokens"),
                completion_tokens=reported(usage_obj, "output_tokens"),
                cached_tokens=reported(input_details, "cached_tokens"),
                cache_write_tokens=reported(input_details, "cache_write_tokens"),
                cache_write_tokens_details=split,
                service_tier=reported(response, "service_tier"),
            )
        if getattr(response, "model", None) == "chat-latest":
            if not self._has_standard_openai_endpoint():
                return None
            # Preserve missing/null/malformed evidence before legacy zero defaults.
            # This alias does not require the newer mandatory cache-write field.
            missing = object()
            writes = getattr(input_details, "cache_write_tokens", missing)
            split = getattr(input_details, "cache_write_tokens_details", missing)
            fields_set = getattr(input_details, "model_fields_set", None)
            declared = getattr(type(input_details), "model_fields", {})
            if fields_set is not None:
                if "cache_write_tokens" in declared and "cache_write_tokens" not in fields_set:
                    writes = missing
                if "cache_write_tokens_details" in declared and "cache_write_tokens_details" not in fields_set:
                    split = missing
            if split is not missing:
                if hasattr(split, "model_dump"):
                    split = split.model_dump()
                if not isinstance(split, dict):
                    return None
            return compute_cost(
                "chat-latest",
                prompt_tokens=getattr(usage_obj, "input_tokens", None),
                completion_tokens=getattr(usage_obj, "output_tokens", None),
                cached_tokens=getattr(input_details, "cached_tokens", None),
                cache_write_tokens=0 if writes is missing else writes,
                cache_write_tokens_details=None if split is missing else split,
                service_tier=getattr(response, "service_tier", None),
            )
        if requires_cache_usage_evidence(getattr(response, "model", "")) and (
            any(
                type(getattr(input_details, key, None)) is not int
                or getattr(input_details, key) < 0
                for key in ("cached_tokens", "cache_write_tokens")
            )
            or any(
                type(getattr(usage_obj, key, None)) is not int
                or getattr(usage_obj, key) < 0
                for key in ("input_tokens", "output_tokens")
            )
        ):
            # Missing evidence is not an explicit zero: fresh input, cache
            # reads, and the two write lifetimes have different prices.
            return None
        write_details = getattr(input_details, "cache_write_tokens_details", None)
        # SDK 3.29 preserves this newer usage field as a dict. Also accept a
        # typed SDK object so a future SDK upgrade does not lose the breakdown.
        if write_details is not None and not isinstance(write_details, dict):
            write_details = {
                key: getattr(write_details, key, None)
                for key in ("ttl_30m_tokens", "ttl_12h_tokens")
            }
        return compute_cost(
            getattr(response, "model", ""),
            prompt_tokens=getattr(usage_obj, "input_tokens", 0) or 0,
            completion_tokens=getattr(usage_obj, "output_tokens", 0) or 0,
            cached_tokens=getattr(input_details, "cached_tokens", 0) or 0,
            cache_write_tokens=getattr(input_details, "cache_write_tokens", 0) or 0,
            cache_write_tokens_details=write_details,
            service_tier=getattr(response, "service_tier", None),
        )

    def _convert_to_chat_response(
        self, response: Any, *, computer_context: dict[str, Any] | None = None
    ) -> ChatResponse:
        """Instance seam for Azure/native adapters; conversion has one owner."""
        chat_response = convert_response(
            response, OpenAIChatResponse,
            native_call_ids=self._native_call_ids,
            native_call_types=self._native_call_types,
            computer_context=computer_context,
        )
        if response_field(response, "usage") is not None:
            # Pricing overrides historically receive attribute-based SDK objects.
            # Keep that seam even for the canonical wire-dict conversion path.
            cost = self._compute_attempt_cost(
                _RawResponseObject(response) if isinstance(response, dict) else response
            )
            if cost is not None:
                chat_response.usage = chat_response.usage.model_copy(update={"cost_usd": cost})
        return chat_response

    async def close(self) -> None:
        """Close the underlying OpenAI client to prevent resource leaks.

        Bounded by ``self.close_timeout`` (config key ``close_timeout``,
        default 5.0s). ``mount()``'s ``cleanup()`` awaits this directly, so
        an unbounded await here hangs Amplifier's session cleanup for the
        whole process whenever the httpx transport has a wedged connection
        and ``AsyncOpenAI.close()`` never returns.

        ``asyncio.shield`` keeps the close running to completion if the
        *enclosing* task is cancelled; ``asyncio.wait_for`` caps how long we
        wait for it. On timeout we log a WARNING naming this provider
        instance and the abandoned client, then return -- a slow close must
        never become a hung session.

        ``self._client`` is cleared before the await so the lazy-init
        property rebuilds a fresh client on next use, and so a client whose
        close raised or timed out is not left behind to be reused.
        """
        client = self._client
        if client is None:
            return
        self._client = None
        try:
            await asyncio.wait_for(
                asyncio.shield(client.close()), timeout=self.close_timeout
            )
        except TimeoutError:
            logger.warning(
                "[PROVIDER] %s: HTTP client close did not complete within "
                "%.1fs; abandoning client %r. Its transport may leak until "
                "the process exits. Raise 'close_timeout' in this provider's "
                "config if a slow close is expected.",
                self.name,
                self.close_timeout,
                client,
            )
