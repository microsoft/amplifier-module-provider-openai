"""Tests for ModelCapabilities dataclass and get_capabilities() lookup."""

import dataclasses

import pytest

from amplifier_module_provider_openai._capabilities import (
    ModelCapabilities,
    _detect_family,
    get_capabilities,
)


class TestModelCapabilitiesDataclass:
    """Test that ModelCapabilities is a proper frozen dataclass."""

    def test_frozen(self):
        caps = get_capabilities("gpt-5.4")
        with pytest.raises(dataclasses.FrozenInstanceError):
            caps.family = "other"  # type: ignore[misc]

    def test_defaults(self):
        caps = ModelCapabilities(family="test")
        assert caps.family == "test"
        assert caps.context_window == 200_000
        assert caps.max_output_tokens == 128_000
        assert caps.supports_reasoning is False
        assert caps.default_reasoning_effort is None
        assert caps.supports_vision is True
        assert caps.supports_streaming is True
        assert caps.capability_tags == ("tools", "streaming", "json_mode")


class TestGPT54Family:
    """Test GPT-5.4 family model capabilities."""

    def test_gpt_5_4(self):
        caps = get_capabilities("gpt-5.4")
        assert caps.family == "gpt-5"
        assert caps.context_window == 1_050_000
        assert caps.max_output_tokens == 128_000
        assert caps.supports_reasoning is True
        assert caps.default_reasoning_effort is None
        assert caps.supports_vision is True
        assert caps.supports_streaming is True
        assert caps.capability_tags == (
            "tools",
            "reasoning",
            "streaming",
            "json_mode",
            "vision",
        )

    def test_gpt_5_4_pro(self):
        caps = get_capabilities("gpt-5.4-pro")
        assert caps.family == "gpt-5"
        assert caps.context_window == 1_050_000
        assert caps.max_output_tokens == 128_000
        assert caps.supports_reasoning is True
        assert caps.default_reasoning_effort is None

    def test_gpt_5_4_dated_snapshot(self):
        caps = get_capabilities("gpt-5.4-2026-03-05")
        assert caps.family == "gpt-5"
        assert caps.context_window == 1_050_000
        assert caps.max_output_tokens == 128_000
        assert caps.supports_reasoning is True


class TestGPT53CodexFamily:
    """Test GPT-5.3 codex model capabilities."""

    def test_gpt_5_3_codex(self):
        caps = get_capabilities("gpt-5.3-codex")
        assert caps.family == "gpt-5"
        assert caps.context_window == 400_000
        assert caps.max_output_tokens == 128_000
        assert caps.supports_reasoning is True
        assert caps.default_reasoning_effort is None


class TestGPT52Family:
    """Test GPT-5.2 family model capabilities."""

    def test_gpt_5_2(self):
        caps = get_capabilities("gpt-5.2")
        assert caps.family == "gpt-5"
        assert caps.context_window == 400_000
        assert caps.max_output_tokens == 128_000
        assert caps.supports_reasoning is True
        assert caps.default_reasoning_effort is None

    def test_gpt_5_2_pro(self):
        caps = get_capabilities("gpt-5.2-pro")
        assert caps.family == "gpt-5"
        assert caps.context_window == 400_000
        assert caps.max_output_tokens == 128_000
        assert caps.supports_reasoning is True
        assert caps.default_reasoning_effort is None


@pytest.mark.parametrize("model_id", ["gpt-5", "gpt-5-2025-08-07"])
def test_documented_gpt5_image_model_facts(model_id):
    # https://developers.openai.com/api/docs/models/gpt-5.md (2026-11-18)
    from amplifier_module_provider_openai._capabilities import get_known_context_window
    from amplifier_module_provider_openai._chat_images import known_vision

    caps = get_capabilities(model_id)
    assert known_vision(model_id) and caps.supports_vision
    assert "vision" in caps.capability_tags
    assert caps.context_window == get_known_context_window(model_id) == 400_000
    assert caps.max_input_tokens == 272_000
    assert caps.max_output_tokens == 128_000
    assert caps.supports_reasoning and caps.supports_streaming
    assert not caps.supports_native_apply_patch and not caps.supports_native_computer_use


class TestGPT5MiniFamily:
    """Test GPT-5-mini model capabilities."""

    @pytest.mark.parametrize("model_id", ["gpt-5-mini", "gpt-5-mini-2025-08-07"])
    def test_gpt_5_mini(self, model_id):
        # Published limits: https://developers.openai.com/api/docs/models/gpt-5-mini
        caps = get_capabilities(model_id)
        assert caps.family == "gpt-5-mini"
        assert caps.context_window == 400_000
        assert caps.max_output_tokens == 128_000
        assert caps.max_input_tokens == 272_000
        assert caps.supports_reasoning is False
        assert caps.default_reasoning_effort is None
        assert caps.supports_vision is True
        assert caps.supports_streaming is True
        assert caps.capability_tags == (
            "tools",
            "streaming",
            "json_mode",
            "vision",
            "fast",
            "cheap",
        )

    def test_gpt_5_0_mini(self):
        """The gpt-5.0-mini variant routes to the gpt-5-mini family."""
        caps = get_capabilities("gpt-5.0-mini")
        assert caps.family == "gpt-5-mini"
        assert caps.context_window == 400_000
        assert caps.max_output_tokens == 128_000
        assert caps.max_input_tokens == 272_000
        assert caps.supports_reasoning is False


class TestOSeriesFamily:
    """Test o-series model capabilities."""

    def test_o3(self):
        caps = get_capabilities("o3")
        assert caps.family == "o-series"
        assert caps.context_window == 200_000
        assert caps.max_output_tokens == 100_000
        assert caps.supports_reasoning is True
        assert caps.default_reasoning_effort == "medium"
        assert caps.supports_vision is True
        assert caps.supports_streaming is True
        assert caps.capability_tags == ("tools", "reasoning", "streaming", "vision")

    def test_o4_mini(self):
        caps = get_capabilities("o4-mini")
        assert caps.family == "o-series"
        assert caps.context_window == 200_000
        assert caps.max_output_tokens == 100_000
        assert caps.supports_reasoning is True
        assert caps.default_reasoning_effort == "medium"
        assert caps.supports_vision is True
        assert caps.supports_streaming is True

    @pytest.mark.parametrize(
        "model", ["o1-mini", "o1-preview", "o3-mini", "o3-mini-2025-01-31"]
    )
    def test_text_only_siblings_remain_nonvision(self, model):
        caps = get_capabilities(model)
        assert caps.supports_vision is False
        assert "vision" not in caps.capability_tags


class TestDeepResearchFamily:
    """Test deep research model capabilities."""

    def test_o3_deep_research(self):
        caps = get_capabilities("o3-deep-research")
        assert caps.family == "deep-research"
        assert caps.context_window == 200_000
        assert caps.max_output_tokens == 128_000
        assert caps.supports_reasoning is True
        assert caps.default_reasoning_effort is None
        assert caps.supports_vision is False
        assert caps.supports_streaming is False
        assert caps.capability_tags == ("deep_research", "web_search", "reasoning")

    def test_o4_mini_deep_research(self):
        caps = get_capabilities("o4-mini-deep-research")
        assert caps.family == "deep-research"
        assert caps.context_window == 200_000
        assert caps.max_output_tokens == 128_000
        assert caps.supports_reasoning is True
        assert caps.default_reasoning_effort is None
        assert caps.supports_vision is False
        assert caps.supports_streaming is False
        assert caps.capability_tags == ("deep_research", "web_search", "reasoning")


class TestForwardCompatibility:
    """Test forward compatibility with unknown model versions."""

    def test_unknown_gpt_5_version_assumes_latest(self):
        caps = get_capabilities("gpt-5.9-turbo")
        assert caps.family == "gpt-5"
        # Unknown gpt-5 version >= 5.4 assumes latest (5.4+) defaults
        assert caps.context_window == 1_050_000
        assert caps.max_output_tokens == 128_000
        assert caps.supports_reasoning is True
        assert caps.default_reasoning_effort is None

    def test_completely_unknown_model(self):
        caps = get_capabilities("claude-3-opus")
        assert caps.family == "unknown"
        # Conservative defaults
        assert caps.context_window == 200_000
        assert caps.max_output_tokens == 128_000
        assert caps.supports_reasoning is False


class TestModelMayReason:
    """Test supports_reasoning as replacement for old prefix hack."""

    def test_gpt_5_4_may_reason(self):
        caps = get_capabilities("gpt-5.4")
        assert caps.supports_reasoning is True

    def test_o3_may_reason(self):
        caps = get_capabilities("o3")
        assert caps.supports_reasoning is True

    def test_gpt_5_mini_does_not_reason(self):
        caps = get_capabilities("gpt-5-mini")
        assert caps.supports_reasoning is False

    def test_gpt_4_1_mini_does_not_reason(self):
        caps = get_capabilities("gpt-4.1-mini")
        assert caps.family == "unknown"
        assert caps.supports_reasoning is False


class TestLongContextPricingThreshold:
    """Test long_context_pricing_threshold field on ModelCapabilities."""

    def test_gpt54_pricing_threshold(self):
        assert get_capabilities("gpt-5.4").long_context_pricing_threshold == 272_000

    def test_gpt54_pro_pricing_threshold(self):
        assert get_capabilities("gpt-5.4-pro").long_context_pricing_threshold == 272_000

    def test_gpt52_no_pricing_threshold(self):
        assert get_capabilities("gpt-5.2").long_context_pricing_threshold is None

    def test_gpt5_mini_no_pricing_threshold(self):
        assert get_capabilities("gpt-5-mini").long_context_pricing_threshold is None

    def test_unknown_gpt5_gets_pricing_threshold(self):
        assert get_capabilities("gpt-5.99").long_context_pricing_threshold == 272_000

    def test_gpt54_context_window_is_1050000(self):
        assert get_capabilities("gpt-5.4").context_window == 1_050_000

    def test_default_long_context_pricing_threshold_is_none(self):
        caps = ModelCapabilities(family="test")
        assert caps.long_context_pricing_threshold is None


class TestDetectFamily:
    """Unit tests for the _detect_family() helper."""

    def test_gpt_5_4(self):
        assert _detect_family("gpt-5.4") == "gpt-5"

    def test_gpt_5_4_pro(self):
        assert _detect_family("gpt-5.4-pro") == "gpt-5"

    def test_gpt_5_mini(self):
        assert _detect_family("gpt-5-mini") == "gpt-5-mini"

    def test_gpt_5_0_mini(self):
        assert _detect_family("gpt-5.0-mini") == "gpt-5-mini"

    def test_gpt_5_3_codex(self):
        assert _detect_family("gpt-5.3-codex") == "gpt-5"

    def test_o3_deep_research(self):
        assert _detect_family("o3-deep-research") == "deep-research"

    def test_o4_mini_deep_research(self):
        assert _detect_family("o4-mini-deep-research") == "deep-research"

    def test_o3(self):
        assert _detect_family("o3") == "o-series"

    def test_o4_mini(self):
        assert _detect_family("o4-mini") == "o-series"

    def test_unknown_model(self):
        assert _detect_family("claude-3-opus") == "unknown"


class TestFastCheapCapabilityTags:
    """Verify fast/cheap capability tags on lightweight vs. flagship models."""

    @pytest.mark.parametrize(
        "model_id",
        [
            "gpt-6-luna",
            "gpt-5.6-luna",
            "gpt-5.6-luna-2026-07-09",
            "gpt-5.4-mini",
            "gpt-5.4-mini-2026-03-17",
            "gpt-5.4-nano",
            "gpt-5.4-nano-2026-03-17",
            "gpt-5-mini",
            "gpt-5-mini-2025-08-07",
            "gpt-5.0-mini",
            "gpt-5-nano",
            "gpt-5-nano-2025-08-07",
            "gpt-4.1-mini",
            "gpt-4.1-mini-2025-04-14",
            "gpt-4.1-nano",
            "gpt-4o-mini",
            "gpt-4o-mini-2024-07-18",
        ],
    )
    def test_lightweight_models_have_fast_and_cheap_tags(self, model_id):
        caps = get_capabilities(model_id)
        assert "fast" in caps.capability_tags
        assert "cheap" in caps.capability_tags

    @pytest.mark.parametrize(
        "model_id",
        [
            "gpt-6.3-astra",
            "gpt-6.2-astra",
            "gpt-6.2-sol",
            "gpt-6.1-sol",
            "gpt-6.1-terra",
            "gpt-6-astra",
            "gpt-6-sol",
            "gpt-5.6",
            "gpt-5.6-sol",
            "gpt-5.6-terra",
            "gpt-5.5",
            "gpt-5.5-pro",
            "gpt-5.4",
            "gpt-5.4-pro",
            "gpt-5.2",
            "gpt-5",
            "gpt-4.1",
            "gpt-4o",
            "o3",
            "o4-mini",
        ],
    )
    def test_flagship_and_non_lightweight_models_omit_fast_and_cheap_tags(self, model_id):
        caps = get_capabilities(model_id)
        assert "fast" not in caps.capability_tags
        assert "cheap" not in caps.capability_tags
