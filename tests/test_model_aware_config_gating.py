"""Tests for model-aware ConfigField gating and the unknown-key mount sweep.

Covers three hardening changes, all triggered by the gpt-5.6-luna defect
chain (the wizard offered `prompt_cache_retention: in_memory` for every
model, including gpt-5.6, which the request path then silently drops on
every session):

1. `enable_long_context` uses `requires_model` + `show_when`, so the wizard only
   offers it for documented exact long-context models. Legacy cache and text
   controls are settings-only, not wizard ConfigFields.
2. Legacy in-memory retention warnings retain omission as the recommended remedy
   for gpt-5.5. Exact gpt-5.6 IDs drop all legacy retention values and recommend
   prompt_cache_options.ttl with either '30m' or '12h', never '24h'.
3. A generic unknown-config-key sweep at construction time warns (once, with
   a nearest-match suggestion) about keys this provider does not recognize,
   while staying silent on every legitimate config.
"""

import asyncio
import difflib
import logging
import re
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import AsyncMock

import pytest
from amplifier_core.message_models import ChatRequest, Message

from amplifier_module_provider_openai import OpenAIProvider

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_provider(**config_overrides) -> OpenAIProvider:
    config = {"max_retries": 0, "use_streaming": False, **config_overrides}
    return OpenAIProvider(api_key="test-key", config=config)


def _simple_request() -> ChatRequest:
    return ChatRequest(messages=[Message(role="user", content="Hello")])


class _DummyResponse:
    """Minimal response stub (mirrors test_cache_params.py's DummyResponse)."""

    def __init__(self):
        self.output = [
            SimpleNamespace(
                type="message",
                content=[SimpleNamespace(type="output_text", text="Hi")],
            )
        ]
        self.usage = SimpleNamespace(input_tokens=1, output_tokens=1)
        self.status = "completed"
        self.id = "resp_test"


def _captured_params(provider: OpenAIProvider) -> Any:
    """Return the kwargs dict passed to the mocked create() call."""
    mock = cast(AsyncMock, provider.client.responses.create)
    return mock.call_args.kwargs


def _field(provider: OpenAIProvider, field_id: str):
    info = provider.get_info()
    field = next((f for f in info.config_fields if f.id == field_id), None)
    assert field is not None, f"ConfigField {field_id!r} missing from get_info()"
    return field


def _should_show_field(field: dict[str, Any], collected_config: dict[str, Any]) -> bool:
    """Local re-implementation of amplifier_app_cli's
    ``provider_config_utils._should_show_field`` -- the actual wizard
    consumer of ``ConfigField.show_when``. Copied (not imported) because
    this package does not depend on amplifier-app-cli; kept in lockstep
    with the predicate vocabulary verified against that module's source
    during this change (contains / not_contains / startswith /
    not_startswith / matches / exact, all case-insensitive).
    """
    show_when = field.get("show_when")
    if not show_when:
        return True
    for key, expected_value in show_when.items():
        actual_value = str(collected_config.get(key, "")).lower()
        expected_str = str(expected_value).lower()
        if expected_str.startswith("matches:"):
            try:
                if re.search(str(expected_value)[8:], actual_value, re.IGNORECASE) is None:
                    return False
            except re.error:
                return False
        elif expected_str.startswith("not_contains:"):
            if expected_str[13:] in actual_value:
                return False
        elif expected_str.startswith("contains:"):
            if expected_str[9:] not in actual_value:
                return False
        elif expected_str.startswith("not_startswith:"):
            if actual_value.startswith(expected_str[15:]):
                return False
        elif expected_str.startswith("startswith:"):
            if not actual_value.startswith(expected_str[11:]):
                return False
        else:
            if actual_value != expected_str:
                return False
    return True


def _field_as_dict(field) -> dict[str, Any]:
    """ConfigField is a pydantic BaseModel; the wizard consumes it as a dict."""
    return field.model_dump()


# ---------------------------------------------------------------------------
# 1a. get_info() gating metadata
# ---------------------------------------------------------------------------


class TestConfigFieldGatingMetadata:
    """enable_long_context now carries requires_model=True and a show_when
    gating it to exact documented long-context models. text_verbosity and
    prompt_cache_retention are no longer ConfigFields at all (config-surface
    V2 reduced the wizard to 4 fields) -- see test_wizard_surface.py."""

    def test_enable_long_context_requires_model_and_an_anchored_model_predicate(self):
        field = _field(_make_provider(), "enable_long_context")
        assert field.requires_model is True
        assert field.show_when is not None
        assert set(field.show_when) == {"default_model"}
        predicate = field.show_when["default_model"]
        assert predicate.startswith("matches:^")
        assert predicate.endswith("$")

    def test_untouched_fields_keep_no_gating(self):
        """Do-NOT-touch scope check: reasoning_effort keeps its existing
        requires_model=True with NO show_when (all values valid somewhere,
        per the task's explicit exclusion)."""
        provider = _make_provider()
        reasoning_effort = _field(provider, "reasoning_effort")
        assert reasoning_effort.requires_model is True
        assert reasoning_effort.show_when is None


# ---------------------------------------------------------------------------
# 1b. show_when consumer simulation -- actual show/hide behavior per model
# ---------------------------------------------------------------------------


class TestShowWhenConsumerSimulation:
    """Drive enable_long_context through the real wizard predicate logic
    (`_should_show_field`) for representative models, mirroring how
    amplifier_app_cli.provider_config_utils.configure_provider evaluates
    post-model-selection fields."""

    LONG_CONTEXT_MODELS = (
        "gpt-5.4",
        "gpt-5.4-pro",
        "gpt-5.5",
        "gpt-5.5-pro",
        "gpt-5.6",
        "gpt-5.6-sol",
        "gpt-5.6-terra",
        "gpt-5.6-luna",
        "gpt-6-astra",
        "gpt-6-sol",
        "gpt-6-luna",
        "gpt-6.1-sol",
        "gpt-6.1-terra",
    )
    OTHER_MODELS = (
        "gpt-4o",
        "gpt-5-mini",
        "gpt-5-nano",
        "gpt-5.4-mini",
        "gpt-5.4-nano",
        "gpt-5.6-mini",
        "gpt-5.6-nano",
        "gpt-5.6-terra-preview",
        "gpt-5.6-sol-2026-07-09",
        "unrecognized-model",
        "gpt-6",
        "gpt-6-terra",
        "gpt-6-sol-2099-01-01",
        "gpt-6.1-luna",
        "gpt-6.1-sol-2099-01-01",
        "gpt-6.1-terra-2099-01-01",
    )

    def _gated_fields(self, provider: OpenAIProvider) -> dict[str, dict[str, Any]]:
        info = provider.get_info()
        return {
            f.id: _field_as_dict(f)
            for f in info.config_fields
            if f.id in ("enable_long_context",)
        }

    def test_enable_long_context_shown_only_for_documented_exact_models(self):
        fields = self._gated_fields(_make_provider())
        for model in self.LONG_CONTEXT_MODELS:
            assert (
                _should_show_field(
                    fields["enable_long_context"], {"default_model": model}
                )
                is True
            ), f"enable_long_context should be shown for {model}"
        for model in self.OTHER_MODELS:
            assert (
                _should_show_field(
                    fields["enable_long_context"], {"default_model": model}
                )
                is False
            ), f"enable_long_context should be hidden for {model}"

    def test_gpt_5_6_alias_bare_form_also_gates_correctly(self):
        """README: the bare 'gpt-5.6' alias resolves to gpt-5.6-sol, but the
        wizard gates on the STRING the user selected (before resolution) --
        the exact alias must still be offered long context."""
        fields = self._gated_fields(_make_provider())
        collected = {"default_model": "gpt-5.6"}
        assert _should_show_field(fields["enable_long_context"], collected) is True


# ---------------------------------------------------------------------------
# 2. Warning text accuracy -- in_memory retention drop
# ---------------------------------------------------------------------------


class TestInMemoryDropWarningWording:
    def test_leads_with_omission_for_gpt_5_5(self, caplog):
        """For gpt-5.5 (no prompt_cache_options), the remedy must lead with
        omission and keep '24h' only as the secondary legacy-compatible
        alternative -- not the primary suggested fix.

        The drop (and its warning) happens at request time, inside
        _build_params -- NOT at construction -- so this must actually
        issue a completion call, mirroring test_cache_params.py.
        """
        caplog.set_level(logging.WARNING, logger="amplifier_module_provider_openai")
        provider = _make_provider(
            prompt_cache_retention="in_memory", default_model="gpt-5.5"
        )
        provider.client.responses.create = AsyncMock(return_value=_DummyResponse())
        asyncio.run(provider.complete(_simple_request()))

        assert "prompt_cache_retention" not in _captured_params(provider)

        warnings = [
            r.message
            for r in caplog.records
            if r.levelno == logging.WARNING
            and "Dropping prompt_cache_retention" in r.message
        ]
        assert len(warnings) == 1
        message = warnings[0]

        omit_idx = message.find("Omit")
        pass_24h_idx = message.find("pass '24h'")
        assert omit_idx != -1, f"expected 'Omit' remedy in message: {message!r}"
        assert pass_24h_idx != -1, f"expected '24h' alternative in message: {message!r}"
        assert omit_idx < pass_24h_idx, (
            f"omission must be presented before the '24h' alternative: {message!r}"
        )
        # gpt-5.5 has no prompt_cache_options -- must not be mentioned for it.
        assert "prompt_cache_options" not in message

    @pytest.mark.parametrize("model", [
        "gpt-5.6", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-5.6-luna",
    ])
    @pytest.mark.parametrize("retention", ["in_memory", "24h"])
    def test_names_prompt_cache_options_for_gpt_5_6(self, model, retention, caplog):
        """Drop either legacy value once and recommend only supported new TTLs."""
        caplog.set_level(logging.WARNING, logger="amplifier_module_provider_openai")
        provider = _make_provider(
            prompt_cache_retention=retention, default_model=model
        )
        provider.client.responses.create = AsyncMock(return_value=_DummyResponse())
        asyncio.run(provider.complete(_simple_request()))
        assert "prompt_cache_retention" not in _captured_params(provider)
        asyncio.run(provider.complete(_simple_request()))

        assert "prompt_cache_retention" not in _captured_params(provider)

        warnings = [
            r.message
            for r in caplog.records
            if r.levelno == logging.WARNING
            and "Dropping prompt_cache_retention" in r.message
        ]
        assert len(warnings) == 1
        message = warnings[0]

        assert model in message
        assert f"prompt_cache_retention={retention!r}" in message
        assert "unsupported" in message
        assert "Use prompt_cache_options.ttl instead" in message
        remedy = message.split("Use prompt_cache_options.ttl instead", 1)[1]
        assert "'30m'" in remedy and "'12h'" in remedy
        assert "24h" not in remedy

    def test_existing_gpt_5_5_regression_assertions_still_hold(self, caplog):
        """Guards the pre-existing test_cache_params.py assertions (message
        contains 'in_memory' and the model id) against wording drift."""
        caplog.set_level(logging.WARNING, logger="amplifier_module_provider_openai")
        provider = _make_provider(
            prompt_cache_retention="in_memory", default_model="gpt-5.5"
        )
        provider.client.responses.create = AsyncMock(return_value=_DummyResponse())
        asyncio.run(provider.complete(_simple_request()))

        assert "prompt_cache_retention" not in _captured_params(provider)
        assert any(
            "in_memory" in r.message and "gpt-5.5" in r.message
            for r in caplog.records
            if r.levelno == logging.WARNING
        )


# ---------------------------------------------------------------------------
# 3. Unknown-config-key sweep at construction ("mount time")
# ---------------------------------------------------------------------------

_UNKNOWN_KEY_MARKER = "Unrecognized config key"


class TestUnknownConfigKeySweep:
    def test_typo_key_warns_with_suggestion(self, caplog):
        """A typo'd key with an obvious near neighbor gets a suggestion."""
        caplog.set_level(logging.WARNING, logger="amplifier_module_provider_openai")
        _make_provider(promt_cache_retention="24h")

        matches = [
            r.message for r in caplog.records if _UNKNOWN_KEY_MARKER in r.message
        ]
        assert len(matches) == 1, f"expected exactly one sweep warning, got: {matches}"
        message = matches[0]
        assert "'promt_cache_retention'" in message
        assert "prompt_cache_retention" in message
        assert "did you mean" in message.lower()

    def test_unmatched_key_warns_without_fabricating_a_suggestion(self, caplog):
        """A key with no close match is still named, but gets no bogus
        'did you mean' guess."""
        caplog.set_level(logging.WARNING, logger="amplifier_module_provider_openai")
        _make_provider(totally_unrelated_gibberish_xyz=True)

        matches = [
            r.message for r in caplog.records if _UNKNOWN_KEY_MARKER in r.message
        ]
        assert len(matches) == 1
        message = matches[0]
        assert "'totally_unrelated_gibberish_xyz'" in message
        # difflib must not invent a suggestion for a key this far from every
        # known key -- sanity-check via the real difflib call used by the code.
        from amplifier_module_provider_openai import _KNOWN_CONFIG_KEYS

        assert (
            difflib.get_close_matches(
                "totally_unrelated_gibberish_xyz", _KNOWN_CONFIG_KEYS, n=1
            )
            == []
        )

    def test_multiple_unknown_keys_combined_into_one_warning(self, caplog):
        caplog.set_level(logging.WARNING, logger="amplifier_module_provider_openai")
        _make_provider(promt_cache_retention="24h", bogus_setting_key=1)

        matches = [
            r.message for r in caplog.records if _UNKNOWN_KEY_MARKER in r.message
        ]
        assert len(matches) == 1, "expected ONE combined warning, not one per key"
        message = matches[0]
        assert "'promt_cache_retention'" in message
        assert "'bogus_setting_key'" in message

    def test_effort_key_alone_does_not_trigger_generic_sweep(self, caplog):
        """The dedicated 'effort' guard fires; the generic sweep must NOT
        ALSO fire for the same recognized-inert key (no double warning)."""
        caplog.set_level(logging.WARNING, logger="amplifier_module_provider_openai")
        _make_provider(effort="high")

        assert any("not consumed" in r.message for r in caplog.records)
        assert not any(_UNKNOWN_KEY_MARKER in r.message for r in caplog.records)

    def test_full_legitimate_settings_shaped_config_is_silent(self, caplog):
        """A real, settings-shaped config carrying every documented key PLUS
        the infrastructure keys an app/kernel may place alongside them
        (default_model, priority, source, id, api_key) must produce NO
        unknown-key warnings whatsoever. This is the primary
        no-false-positives guarantee the sweep must uphold."""
        caplog.set_level(logging.WARNING, logger="amplifier_module_provider_openai")
        real_config = {
            # infrastructure / entry metadata that may accompany config
            "id": "openai-primary",
            "module": "provider-openai",
            "source": "~/.amplifier/settings.yaml",
            "api_key": "${OPENAI_API_KEY}",
            "priority": 10,
            # every module-consumed key, one representative value each
            "base_url": "https://api.openai.com/v1",
            "default_model": "gpt-5.6-sol",
            "max_tokens": None,
            "temperature": 0.7,
            "reasoning": None,
            "reasoning_effort": "low",
            "reasoning_summary": "detailed",
            "truncation": None,
            "enable_state": False,
            "raw": False,
            "timeout": 600.0,
            "filtered": True,
            "model_filters": {"include": ["gpt-6*"], "hide_dated": True},
            "prompt_cache_key": "",
            "prompt_cache_retention": None,
            "prompt_cache_options": None,
            "safety_identifier": None,
            "enable_response_chaining": "auto",
            "poll_interval": 5,
            "background_timeout": 3600,
            "enable_long_context": False,
            "use_streaming": True,
            "max_retries": 5,
            "min_retry_delay": 1.0,
            "max_retry_delay": 60.0,
            "retry_jitter": True,
            "max_concurrent_requests": 5,
            "thinking_budget_tokens": 0,
            "thinking_budget_buffer": 1024,
        }
        # text_verbosity / enable_reasoning_context are gpt-5.6-only, and
        # default_model above IS gpt-5.6-sol, so they're legitimate here too.
        real_config["text_verbosity"] = None
        real_config["enable_reasoning_context"] = False

        OpenAIProvider(api_key="test-key", config=real_config)

        matches = [
            r.message for r in caplog.records if _UNKNOWN_KEY_MARKER in r.message
        ]
        assert matches == [], (
            f"unexpected unknown-key warning(s) on a legitimate config: {matches}"
        )

    def test_clean_minimal_config_is_silent(self, caplog):
        """The bar case: an empty/minimal config must not warn either."""
        caplog.set_level(logging.WARNING, logger="amplifier_module_provider_openai")
        _make_provider()
        matches = [
            r.message for r in caplog.records if _UNKNOWN_KEY_MARKER in r.message
        ]
        assert matches == []


# ---------------------------------------------------------------------------
# EXTRA_KNOWN_CONFIG_KEYS: the subclass extension point
#
# Fixes the provider-azure-openai false positive: AzureOpenAIProvider
# SUBCLASSES OpenAIProvider (see amplifier-module-provider-azure-openai's
# `_create_azure_provider`) and passes its own config straight through the
# same `config` dict this constructor reads. Before this extension point,
# every legitimate azure_endpoint/api_version/use_managed_identity/etc
# config tripped the generic sweep -- valid config, false positive, exactly
# the failure mode the sweep was built to prevent.
# ---------------------------------------------------------------------------


class TestExtraKnownConfigKeysExtensionPoint:
    """A subclass declares `EXTRA_KNOWN_CONFIG_KEYS` to add its own
    recognized keys to the sweep, without altering base-class behavior."""

    @staticmethod
    def _make_subclass_provider(extra_keys, **config_overrides):
        class _ConsumerProvider(OpenAIProvider):
            EXTRA_KNOWN_CONFIG_KEYS = frozenset(extra_keys)

        config = {"max_retries": 0, "use_streaming": False, **config_overrides}
        return _ConsumerProvider(api_key="test-key", config=config)

    def test_default_is_empty_frozenset(self):
        """Direct use of OpenAIProvider (and any subclass that doesn't
        override the attribute) is completely unaffected."""
        assert OpenAIProvider.EXTRA_KNOWN_CONFIG_KEYS == frozenset()

    def test_subclass_declared_key_is_silent(self, caplog):
        """A key the subclass declares via EXTRA_KNOWN_CONFIG_KEYS never
        warns, even though the base class doesn't consume it."""
        caplog.set_level(logging.WARNING, logger="amplifier_module_provider_openai")
        self._make_subclass_provider(
            {"azure_endpoint"},
            azure_endpoint="https://example.openai.azure.com",
        )

        matches = [
            r.message for r in caplog.records if _UNKNOWN_KEY_MARKER in r.message
        ]
        assert matches == [], f"consumer-declared key should never warn: {matches}"

    def test_subclass_typo_in_own_key_still_warns_with_suggestion(self, caplog):
        """A genuine typo of the subclass's OWN declared key must still
        warn, with a did-you-mean suggestion drawn from the merged set."""
        caplog.set_level(logging.WARNING, logger="amplifier_module_provider_openai")
        self._make_subclass_provider(
            {"azure_endpoint"},
            azure_endpont="https://example.openai.azure.com",
        )

        matches = [
            r.message for r in caplog.records if _UNKNOWN_KEY_MARKER in r.message
        ]
        assert len(matches) == 1
        message = matches[0]
        assert "'azure_endpont'" in message
        assert "azure_endpoint" in message
        assert "did you mean" in message.lower()

    def test_subclass_genuine_unknown_key_still_warns(self, caplog):
        """A subclass's own unrelated typo (no close match anywhere) still
        warns without fabricating a suggestion."""
        caplog.set_level(logging.WARNING, logger="amplifier_module_provider_openai")
        self._make_subclass_provider(
            {"azure_endpoint"}, totally_bogus_azure_key_xyz=True
        )

        matches = [
            r.message for r in caplog.records if _UNKNOWN_KEY_MARKER in r.message
        ]
        assert len(matches) == 1
        assert "'totally_bogus_azure_key_xyz'" in matches[0]

    def test_direct_use_still_warns_for_subclass_only_keys(self, caplog):
        """Guard against accidentally widening the base class: a DIRECT
        OpenAIProvider instance (no subclass override) must still warn on
        keys that are only known via some other subclass's extension."""
        caplog.set_level(logging.WARNING, logger="amplifier_module_provider_openai")
        _make_provider(azure_endpoint="https://example.openai.azure.com")

        matches = [
            r.message for r in caplog.records if _UNKNOWN_KEY_MARKER in r.message
        ]
        assert len(matches) == 1
        assert "'azure_endpoint'" in matches[0]

    def test_warn_unknown_config_keys_unit_merges_extra_keys(self, caplog):
        """Unit-level check of the free function's `extra_known_keys` param
        directly, independent of any subclassing."""
        from amplifier_module_provider_openai import _warn_unknown_config_keys

        caplog.set_level(logging.WARNING, logger="amplifier_module_provider_openai")
        _warn_unknown_config_keys({"custom_key": 1}, frozenset({"custom_key"}))

        matches = [
            r.message for r in caplog.records if _UNKNOWN_KEY_MARKER in r.message
        ]
        assert matches == []


# ---------------------------------------------------------------------------
# _KNOWN_CONFIG_KEYS bookkeeping
# ---------------------------------------------------------------------------


def test_known_config_keys_has_no_accidental_overlap_gaps():
    """Sanity check on the KNOWN_KEYS bookkeeping itself: the four
    constituent sets (consumed / recognized-inert / deprecated / infrastructure) are
    non-overlapping, so the audit trail in the module stays legible."""
    from amplifier_module_provider_openai import (
        _CONSUMED_CONFIG_KEYS,
        _DEPRECATED_ALIAS_CONFIG_KEYS,
        _INFRASTRUCTURE_CONFIG_KEYS,
        _KNOWN_CONFIG_KEYS,
        _RECOGNIZED_INERT_CONFIG_KEYS,
    )

    assert _CONSUMED_CONFIG_KEYS.isdisjoint(_RECOGNIZED_INERT_CONFIG_KEYS)
    assert _CONSUMED_CONFIG_KEYS.isdisjoint(_INFRASTRUCTURE_CONFIG_KEYS)
    assert _CONSUMED_CONFIG_KEYS.isdisjoint(_DEPRECATED_ALIAS_CONFIG_KEYS)
    assert _RECOGNIZED_INERT_CONFIG_KEYS.isdisjoint(_INFRASTRUCTURE_CONFIG_KEYS)
    assert _KNOWN_CONFIG_KEYS == (
        _CONSUMED_CONFIG_KEYS
        | _RECOGNIZED_INERT_CONFIG_KEYS
        | _DEPRECATED_ALIAS_CONFIG_KEYS
        | _INFRASTRUCTURE_CONFIG_KEYS
    )
    # 35 keys: the 28 the config-surface-V2 survey counted (32 - 5 removed
    # [enable_state, enable_reasoning_context, enable_response_chaining,
    # thinking_budget_tokens, thinking_budget_buffer] + 1 added
    # [extra_request_params]), + 1 added by the reasoning.context gate fix
    # (reasoning_context), + 1 added by the bounded-close fix
    # (close_timeout -- the ceiling close() puts on the HTTP client's
    # shutdown), + 1 added by deferred tool loading (tool_search -- ONE
    # key holding the whole {mode, namespaces, always_loaded} mapping, so
    # the surface grows by one entry, not three), + 1 optional Images API
    # backend configuration object (image_generation), and 1 optional decision
    # backend configuration object (decisions), + 1 provider-local listing
    # selector object (model_filters; not a Responses API wire parameter).
    # Audited against every
    # `self.config.get(...)` call site in the constructor and request path.
    assert len(_CONSUMED_CONFIG_KEYS) == 37
    assert "auto_continue" in _CONSUMED_CONFIG_KEYS
    assert "image_generation" in _CONSUMED_CONFIG_KEYS
    assert "decisions" in _CONSUMED_CONFIG_KEYS
    assert "model_filters" in _CONSUMED_CONFIG_KEYS
    assert "context_window" in _CONSUMED_CONFIG_KEYS
    assert "supports_vision" in _CONSUMED_CONFIG_KEYS


def test_model_filters_are_consumed_locally_without_changing_chat_wire(caplog):
    """Listing policy is recognized but cannot select or constrain inference."""
    caplog.set_level(logging.WARNING, logger="amplifier_module_provider_openai")
    selector = {"include": [], "exclude": ["gpt-*"], "hide_dated": True, "hide_shutdown": True}
    provider = _make_provider(default_model="gpt-5.4", model_filters=selector)
    provider._fetch_model_catalog = AsyncMock(return_value=dict.fromkeys(["gpt-5.4", "gpt-6-sol"]))
    provider.client.responses.create = AsyncMock(return_value=_DummyResponse())

    assert provider.get_model_list_info()["default_filters"] == selector
    assert asyncio.run(provider.list_models()) == []
    asyncio.run(provider.complete(_simple_request()))

    params = _captured_params(provider)
    assert params["model"] == "gpt-5.4"
    assert "model_filters" not in params
    assert "exclude" not in params
    assert "hide_dated" not in params
    assert "hide_shutdown" not in params
    # Responses has an unrelated include parameter; it must not receive the
    # listing selector's empty include list.
    assert params.get("include") != selector["include"]
    assert not any(_UNKNOWN_KEY_MARKER in r.message for r in caplog.records)


def test_image_backend_configuration_is_consumed_without_changing_chat_wire(caplog):
    """An optional image backend must not leak its config/model into Responses."""
    provider = _make_provider(
        default_model="gpt-5.6-terra",
        image_generation={"enabled": True, "id": "images", "model": "fixture-image"},
    )
    provider.client.responses.create = AsyncMock(return_value=_DummyResponse())
    asyncio.run(provider.complete(_simple_request()))
    params = _captured_params(provider)
    assert params["model"] == "gpt-5.6-terra"
    assert "image_generation" not in params
    assert "image_generation" not in caplog.text
