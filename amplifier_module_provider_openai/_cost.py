"""OpenAI pricing rates and cost computation.

Verification date: 2026-11-06
Source: https://developers.openai.com/api/docs/pricing.md

Documented text-model Standard rates are included.
Unknown models return None — DO NOT default to $0.00.

Usage
-----
    from amplifier_module_provider_openai._cost import compute_cost
    from decimal import Decimal

    cost = compute_cost(
        "gpt-5.4",
        prompt_tokens=1_000,
        completion_tokens=200,
        cached_tokens=100,
    )
    # Returns Decimal or None if the model is not recognised.

Notes
-----
- O-series: completion_tokens already includes reasoning_tokens (no extra handling needed).
- Cache-write cost: pre-5.6 models have no distinct write price.
  GPT-5.6 (including its Sol alias), GPT-6 (Astra/Sol/Luna), and GPT-6.1
  (Sol/Terra) bill 30m writes at 1.25x and 12h writes at 2.5x input.
  The non-overlapping usage cache_write_tokens_details buckets determine cost,
  not the requested TTL. Missing/invalid lifetime evidence leaves cost unknown.
  Counts come from usage.input_tokens_details (Responses API); the historical
  Chat Completions reader uses usage.prompt_tokens_details.
  Source: https://developers.openai.com/api/docs/guides/prompt-caching.md
  Rates: https://developers.openai.com/api/docs/pricing.md
- cached_tokens / cache_write_tokens subtraction happens INSIDE compute_cost to prevent
  call-site double-charging.
- Snapshot aliasing: the Responses API echoes back a dated snapshot id in response.model
  (e.g. "gpt-5.5-2026-04-23") rather than the alias ("gpt-5.5"). _find_rates() strips the
  YYYY-MM-DD suffix and falls back to the family alias automatically — no duplicate entries
  needed. To pin a re-priced snapshot, add an explicit dated entry; exact match wins.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from datetime import UTC, date, datetime
from decimal import Decimal

from ._capabilities import (
    GPT_6_2_MODELS,
    GPT_6_3_MODELS,
    GPT_6_MODELS,
    get_capabilities,
)

# ---------------------------------------------------------------------------
# Internal constants
# ---------------------------------------------------------------------------

_PER_M = Decimal(1_000_000)

# Pricing eligibility ONLY: never add these IDs to request/capability families.
# Specialized Healthcare rows, USD / 1M tokens, global processing.
# https://developers.openai.com/api/docs/pricing.md, checked 2026-11-25.
# Each pair is (short <=272K input, long >272K input); each row is
# (input, output, read, 30m write, 12h write). None means UNPUBLISHED.
# Promotion guaranteed "at least through December 31, 2026": the date guard
# below demands re-verification, not an invented expiry or automatic increase.
_HEALTHCARE_RATES = {
    "gpt-6.2-astra-healthcare": {
        "default": (("8", "40", ".40", "10", "20"), ("16", "60", ".80", "20", "40")),
        "fast": (("16", "80", ".80", None, None), ("32", "120", "1.60", None, None)),
    },
    "gpt-6.2-sol-healthcare": {
        "default": (("2", "10", ".10", "2.50", "5"), ("4", "15", ".20", "5", "10")),
        "fast": (("4", "20", ".20", None, None), ("8", "30", ".40", None, None)),
    },
    "gpt-6-astra-healthcare": {
        "default": (("10", "50", "1", None, None), ("20", "75", "2", None, None)),
        "fast": (("20", "100", "2", None, None), ("40", "150", "4", None, None)),
    },
    "gpt-6.1-sol-healthcare": {
        "default": (("2", "10", ".10", None, None), ("4", "15", ".20", None, None)),
        "fast": (("4", "20", ".20", None, None), ("8", "30", ".40", None, None)),
    },
}
HEALTHCARE_PRICING_MODELS = frozenset(_HEALTHCARE_RATES)

# Long-context re-rating threshold. A request whose INPUT (prompt) token count
# exceeds the model's `long_context_pricing_threshold` bills the ENTIRE request --
# input, output, cached, AND cache-write tokens -- at the long-context rates in
# _LONG_RATES (whole-request re-rating, not marginal-on-the-overage). Boundary is
# strict: a request exactly AT the threshold is still short-context (OpenAI prices
# "<=272K" short, ">272K" long). Measured on input tokens only; output tokens do
# not count toward the threshold.
#
# The threshold is NOT redefined here -- it is read per-model from the single
# source of truth, ModelCapabilities.long_context_pricing_threshold in
# _capabilities.py (272_000 for gpt-5.4/5.5/5.6 and the exact GPT-6/GPT-6.1 models;
# None for models with no split, which therefore never re-rate). Source,
# verification date, and rationale live there.

# Matches OpenAI dated-snapshot suffix: "<family>-YYYY-MM-DD".
# Used by _find_rates() to fall back from a snapshot id to the family alias.
_SNAPSHOT_RE = re.compile(r"^(?P<base>.+)-\d{4}-\d{2}-\d{2}$")

# _RATES maps model-id → {
#   "input_per_m":       Decimal,  # fresh input tokens, per 1M
#   "output_per_m":      Decimal,  # output/completion tokens, per 1M
#   "cache_read_per_m":  Decimal,  # cached input tokens, per 1M (0.00 = no discount)
#   "cache_write_per_m": Decimal,  # OPTIONAL. cache-WRITE tokens, per 1M (GPT-5.6/GPT-6).
#                                  # Omit for models with no distinct write price -- write
#                                  # tokens are then billed as ordinary input.
#   "cache_write_12h_per_m": Decimal,  # OPTIONAL. Separate 12h writes; requires lifetime evidence.
# }
#
# Rates are in USD.
# Unknown models → return None (DO NOT default to $0.00).
# Dated snapshots are handled by _find_rates() — no duplicate entries needed here.
#
_RATES: dict[str, dict[str, Decimal]] = {
    # https://developers.openai.com/api/docs/models/gpt-6.3-astra.md (2026-12-11)
    "gpt-6.3-astra": {
        "input_per_m": Decimal("8.00"),
        "output_per_m": Decimal("40.00"),
        "cache_read_per_m": Decimal("0.40"),
        "cache_write_per_m": Decimal("10.00"),
        "cache_write_12h_per_m": Decimal("20.00"),
    },
    # Exact GPT-6.2 Standard prices, checked 2026-11-17.
    "gpt-6.2-astra": {
        "input_per_m": Decimal("8.00"),
        "output_per_m": Decimal("40.00"),
        "cache_read_per_m": Decimal("0.40"),
        "cache_write_per_m": Decimal("10.00"),
        "cache_write_12h_per_m": Decimal("20.00"),
    },
    "gpt-6.2-sol": {
        "input_per_m": Decimal("2.00"),
        "output_per_m": Decimal("10.00"),
        "cache_read_per_m": Decimal("0.10"),
        "cache_write_per_m": Decimal("2.50"),
        "cache_write_12h_per_m": Decimal("5.00"),
    },
    # Exact rolling alias only; no documented write, tier, or long-context rates.
    # https://developers.openai.com/api/docs/models/chat-latest.md (2026-11-15).
    "chat-latest": {
        "input_per_m": Decimal("5.00"),
        "output_per_m": Decimal("30.00"),
        "cache_read_per_m": Decimal("0.50"),
    },
    # GPT-6 and GPT-6.1 short-context Standard pricing, per 1M tokens.
    # Source: https://developers.openai.com/api/docs/pricing
    "gpt-6-astra": {
        "input_per_m": Decimal("10.00"),
        "output_per_m": Decimal("50.00"),
        "cache_read_per_m": Decimal("1.00"),
        "cache_write_per_m": Decimal("12.50"),
        "cache_write_12h_per_m": Decimal("25.00"),
    },
    "gpt-6-sol": {
        "input_per_m": Decimal("2.00"),
        "output_per_m": Decimal("10.00"),
        "cache_read_per_m": Decimal("0.20"),
        "cache_write_per_m": Decimal("2.50"),
        "cache_write_12h_per_m": Decimal("5.00"),
    },
    "gpt-6.1-sol": {
        "input_per_m": Decimal("2.00"),
        "output_per_m": Decimal("10.00"),
        "cache_read_per_m": Decimal("0.10"),
        "cache_write_per_m": Decimal("2.50"),
        "cache_write_12h_per_m": Decimal("5.00"),
    },
    # All of these models offer two lifetimes; usage must identify the writes.
    "gpt-6.1-terra": {
        "input_per_m": Decimal("1.00"),
        "output_per_m": Decimal("5.00"),
        "cache_read_per_m": Decimal("0.05"),
        "cache_write_per_m": Decimal("1.25"),
        "cache_write_12h_per_m": Decimal("2.50"),
    },
    "gpt-6-luna": {
        "input_per_m": Decimal("0.10"),
        "output_per_m": Decimal("0.50"),
        "cache_read_per_m": Decimal("0.01"),
        "cache_write_per_m": Decimal("0.125"),
        "cache_write_12h_per_m": Decimal("0.25"),
    },
    # ------------------------------------------------------------------
    # GPT 5.6 family: Sol / Terra / Luna  (GA 2026-07-09)
    # Sol $4/$20, Terra $2/$12, Luna $0.20/$1.20 per 1M
    # (input/output, short-context, Standard tier).
    # cache_read = 0.1x input; cache_write = 1.25x input (GPT-5.6 bills writes).
    # Field verified live: usage.input_tokens_details.cache_write_tokens (Responses API).
    # Sol pricing is promotional through 2026-11-30; recheck after that date.
    # The documented bare "gpt-5.6" alias shares Sol's rates (see below).
    # The rates below are SHORT-context (<=272K input tokens). Requests whose input
    # exceeds the model's ModelCapabilities.long_context_pricing_threshold re-rate the
    # whole request at _LONG_RATES (see compute_cost).
    # ------------------------------------------------------------------
    "gpt-5.6-sol": {
        "input_per_m": Decimal("4.00"),
        "output_per_m": Decimal("20.00"),
        "cache_read_per_m": Decimal("0.40"),
        "cache_write_per_m": Decimal("5.00"),
        "cache_write_12h_per_m": Decimal("10.00"),
    },
    "gpt-5.6-terra": {
        "input_per_m": Decimal("2.00"),
        "output_per_m": Decimal("12.00"),
        "cache_read_per_m": Decimal("0.20"),
        "cache_write_per_m": Decimal("2.50"),
        "cache_write_12h_per_m": Decimal("5.00"),
    },
    "gpt-5.6-luna": {
        "input_per_m": Decimal("0.20"),
        "output_per_m": Decimal("1.20"),
        "cache_read_per_m": Decimal("0.02"),
        "cache_write_per_m": Decimal("0.25"),
        "cache_write_12h_per_m": Decimal("0.50"),
    },
    # ------------------------------------------------------------------
    # GPT 5.5 (DEFAULT)  ($5.00 / $30.00, cache_read $0.50)
    # ------------------------------------------------------------------
    "gpt-5.5": {
        "input_per_m": Decimal("5.00"),
        "output_per_m": Decimal("30.00"),
        "cache_read_per_m": Decimal("0.50"),
    },
    # ------------------------------------------------------------------
    # GPT 5.5 Pro  ($30.00 / $180.00)
    # Pro models do not support prompt caching — API never returns
    # cached tokens.  cache_read_per_m is 0.00 (dead rate, never applied).
    # Source: https://developers.openai.com/api/docs/models/gpt-5.5-pro
    # ------------------------------------------------------------------
    "gpt-5.5-pro": {
        "input_per_m": Decimal("30.00"),
        "output_per_m": Decimal("180.00"),
        "cache_read_per_m": Decimal("0.00"),
    },
    # ------------------------------------------------------------------
    # GPT 5.4 (Azure default)  ($2.50 / $15.00, cache_read $0.25)
    # ------------------------------------------------------------------
    "gpt-5.4": {
        "input_per_m": Decimal("2.50"),
        "output_per_m": Decimal("15.00"),
        "cache_read_per_m": Decimal("0.25"),
    },
    # ------------------------------------------------------------------
    # GPT 5.4 Pro  ($30.00 / $180.00)
    # Pro models do not support prompt caching — API never returns
    # cached tokens.  cache_read_per_m is 0.00 (dead rate, never applied).
    # Source: https://developers.openai.com/api/docs/models/gpt-5.4-pro
    # ------------------------------------------------------------------
    "gpt-5.4-pro": {
        "input_per_m": Decimal("30.00"),
        "output_per_m": Decimal("180.00"),
        "cache_read_per_m": Decimal("0.00"),
    },
    # Legacy text models, transcribed from Standard pricing, not inferred ratios.
    # https://developers.openai.com/api/docs/pricing.md (2026-11-06).
    "gpt-5.4-mini": {
        "input_per_m": Decimal("0.75"),
        "output_per_m": Decimal("4.50"),
        "cache_read_per_m": Decimal("0.075"),
    },
    "gpt-5.4-nano": {
        "input_per_m": Decimal("0.20"),
        "output_per_m": Decimal("1.25"),
        "cache_read_per_m": Decimal("0.02"),
    },
    "gpt-5.3-codex": {
        "input_per_m": Decimal("1.75"),
        "output_per_m": Decimal("14.00"),
        "cache_read_per_m": Decimal("0.175"),
    },
    "gpt-5.2": {
        "input_per_m": Decimal("1.75"),
        "output_per_m": Decimal("14.00"),
        "cache_read_per_m": Decimal("0.175"),
    },
    "gpt-5.2-pro": {
        "input_per_m": Decimal("21.00"),
        "output_per_m": Decimal("168.00"),
        "cache_read_per_m": Decimal("0.00"),  # Not supported; historical dead rate.
    },
    "gpt-5.1": {
        "input_per_m": Decimal("1.25"),
        "output_per_m": Decimal("10.00"),
        "cache_read_per_m": Decimal("0.125"),
    },
    # The retired model's own page retains historical pricing.
    # https://developers.openai.com/api/docs/models/gpt-5.1-codex.md
    "gpt-5.1-codex": {
        "input_per_m": Decimal("1.25"),
        "output_per_m": Decimal("10.00"),
        "cache_read_per_m": Decimal("0.125"),
    },
    "gpt-5": {
        "input_per_m": Decimal("1.25"),
        "output_per_m": Decimal("10.00"),
        "cache_read_per_m": Decimal("0.125"),
    },
    "gpt-5-mini": {
        "input_per_m": Decimal("0.25"),
        "output_per_m": Decimal("2.00"),
        "cache_read_per_m": Decimal("0.025"),
    },
    "gpt-5-nano": {
        "input_per_m": Decimal("0.05"),
        "output_per_m": Decimal("0.40"),
        "cache_read_per_m": Decimal("0.005"),
    },
    "gpt-5-pro": {
        "input_per_m": Decimal("15.00"),
        "output_per_m": Decimal("120.00"),
        "cache_read_per_m": Decimal("0.00"),
    },
    "gpt-4.1": {
        "input_per_m": Decimal("2.00"),
        "output_per_m": Decimal("8.00"),
        "cache_read_per_m": Decimal("0.50"),
    },
    "gpt-4.1-mini": {
        "input_per_m": Decimal("0.40"),
        "output_per_m": Decimal("1.60"),
        "cache_read_per_m": Decimal("0.10"),
    },
    "gpt-4o": {
        "input_per_m": Decimal("2.50"),
        "output_per_m": Decimal("10.00"),
        "cache_read_per_m": Decimal("1.25"),
    },
    "gpt-4o-mini": {
        "input_per_m": Decimal("0.15"),
        "output_per_m": Decimal("0.60"),
        "cache_read_per_m": Decimal("0.075"),
    },
    "o3-pro": {
        "input_per_m": Decimal("20.00"),
        "output_per_m": Decimal("80.00"),
        "cache_read_per_m": Decimal("0.00"),
    },
    "o3": {
        "input_per_m": Decimal("2.00"),
        "output_per_m": Decimal("8.00"),
        "cache_read_per_m": Decimal("0.50"),
    },
    # ------------------------------------------------------------------
    # o3 Deep Research  ($10.00 / $40.00, cache_read $5.00)
    # ------------------------------------------------------------------
    "o3-deep-research": {
        "input_per_m": Decimal("10.00"),
        "output_per_m": Decimal("40.00"),
        "cache_read_per_m": Decimal("5.00"),
    },
    # ------------------------------------------------------------------
    # o4-mini Deep Research  ($2.00 / $8.00, cache_read $0.275)
    # ------------------------------------------------------------------
    "o4-mini-deep-research": {
        "input_per_m": Decimal("2.00"),
        "output_per_m": Decimal("8.00"),
        "cache_read_per_m": Decimal("0.275"),
    },
}


# _LONG_RATES: GPT-5.4/5.5/5.6, GPT-6, and GPT-6.1 long-context rates, applied to the
# WHOLE request when input tokens exceed the model's
# ModelCapabilities.long_context_pricing_threshold (272K for these models). Same
# keys as _RATES entries (including separate 12h-write rates).
# Relative to short-context: input / cached / cache-write are 2x, output is 1.5x.
# GPT-5.6 absolute rates read directly off the pricing page (not derived from
# multipliers):
#   sol   input $8.00  cached $0.80  cache-write $10.00  output $30.00
#   terra input $4.00  cached $0.40  cache-write  $5.00  output $18.00
#   luna  input $0.40  cached $0.04  cache-write  $0.50  output  $1.80
# Source: https://developers.openai.com/api/docs/pricing.md (verified 2026-11-06).
_LONG_RATES: dict[str, dict[str, Decimal]] = {
    "gpt-6.3-astra": {
        "input_per_m": Decimal("16.00"),
        "output_per_m": Decimal("60.00"),
        "cache_read_per_m": Decimal("0.80"),
        "cache_write_per_m": Decimal("20.00"),
        "cache_write_12h_per_m": Decimal("40.00"),
    },
    "gpt-6.2-astra": {
        "input_per_m": Decimal("16.00"),
        "output_per_m": Decimal("60.00"),
        "cache_read_per_m": Decimal("0.80"),
        "cache_write_per_m": Decimal("20.00"),
        "cache_write_12h_per_m": Decimal("40.00"),
    },
    "gpt-6.2-sol": {
        "input_per_m": Decimal("4.00"),
        "output_per_m": Decimal("15.00"),
        "cache_read_per_m": Decimal("0.20"),
        "cache_write_per_m": Decimal("5.00"),
        "cache_write_12h_per_m": Decimal("10.00"),
    },
    # GPT-6 and GPT-6.1 long-context (>272K input) Standard pricing, per 1M tokens.
    "gpt-6-astra": {
        "input_per_m": Decimal("20.00"),
        "output_per_m": Decimal("75.00"),
        "cache_read_per_m": Decimal("2.00"),
        "cache_write_per_m": Decimal("25.00"),
        "cache_write_12h_per_m": Decimal("50.00"),
    },
    "gpt-6-sol": {
        "input_per_m": Decimal("4.00"),
        "output_per_m": Decimal("15.00"),
        "cache_read_per_m": Decimal("0.40"),
        "cache_write_per_m": Decimal("5.00"),
        "cache_write_12h_per_m": Decimal("10.00"),
    },
    "gpt-6.1-sol": {
        "input_per_m": Decimal("4.00"),
        "output_per_m": Decimal("15.00"),
        "cache_read_per_m": Decimal("0.20"),
        "cache_write_per_m": Decimal("5.00"),
        "cache_write_12h_per_m": Decimal("10.00"),
    },
    "gpt-6.1-terra": {
        "input_per_m": Decimal("2.00"),
        "output_per_m": Decimal("7.50"),
        "cache_read_per_m": Decimal("0.10"),
        "cache_write_per_m": Decimal("2.50"),
        "cache_write_12h_per_m": Decimal("5.00"),
    },
    "gpt-6-luna": {
        "input_per_m": Decimal("0.20"),
        "output_per_m": Decimal("0.75"),
        "cache_read_per_m": Decimal("0.02"),
        "cache_write_per_m": Decimal("0.25"),
        "cache_write_12h_per_m": Decimal("0.50"),
    },
    "gpt-5.6-sol": {
        "input_per_m": Decimal("8.00"),
        "output_per_m": Decimal("30.00"),
        "cache_read_per_m": Decimal("0.80"),
        "cache_write_per_m": Decimal("10.00"),
        "cache_write_12h_per_m": Decimal("20.00"),
    },
    "gpt-5.6-terra": {
        "input_per_m": Decimal("4.00"),
        "output_per_m": Decimal("18.00"),
        "cache_read_per_m": Decimal("0.40"),
        "cache_write_per_m": Decimal("5.00"),
        "cache_write_12h_per_m": Decimal("10.00"),
    },
    "gpt-5.6-luna": {
        "input_per_m": Decimal("0.40"),
        "output_per_m": Decimal("1.80"),
        "cache_read_per_m": Decimal("0.04"),
        "cache_write_per_m": Decimal("0.50"),
        "cache_write_12h_per_m": Decimal("1.00"),
    },
    "gpt-5.5": {
        "input_per_m": Decimal("10.00"),
        "output_per_m": Decimal("45.00"),
        "cache_read_per_m": Decimal("1.00"),
    },
    "gpt-5.5-pro": {
        "input_per_m": Decimal("60.00"),
        "output_per_m": Decimal("270.00"),
        "cache_read_per_m": Decimal("0.00"),
    },
    "gpt-5.4": {
        "input_per_m": Decimal("5.00"),
        "output_per_m": Decimal("22.50"),
        "cache_read_per_m": Decimal("0.50"),
    },
    "gpt-5.4-pro": {
        "input_per_m": Decimal("60.00"),
        "output_per_m": Decimal("270.00"),
        "cache_read_per_m": Decimal("0.00"),
    },
}

# https://developers.openai.com/api/docs/models/gpt-5.6-sol.md documents this alias.
_RATES["gpt-5.6"] = _RATES["gpt-5.6-sol"]
_LONG_RATES["gpt-5.6"] = _LONG_RATES["gpt-5.6-sol"]


def _find_rates(
    model: object, table: dict[str, dict[str, Decimal]] | None = None
) -> dict[str, Decimal] | None:
    """Look up pricing rates, falling back from snapshot id to family alias.

    The OpenAI Responses API echoes back the dated snapshot id in response.model
    (e.g. 'gpt-5.5-2026-04-23'), not the alias the caller configured ('gpt-5.5').
    We do a two-level lookup:

      1. Exact match — lets an individual snapshot be listed explicitly in the table
         if OpenAI ever re-prices it differently from the family.
      2. Strip the YYYY-MM-DD suffix and retry against the family alias.

    Args:
        model: model id or dated snapshot id.
        table: rate table to search. Defaults to _RATES (short-context). Pass
            _LONG_RATES to resolve long-context rates for the same model.

    Returns None (not a fabricated $0.00) when neither resolves, including
    missing or malformed vendor model evidence. Billing can run while handling
    an invalid response; it must not mask that original error.
    """
    if not isinstance(model, str) or not model:
        return None
    if table is None:
        table = _RATES
    rates = table.get(model)
    if rates is not None:
        return rates
    m = _SNAPSHOT_RE.match(model)
    if m is None:
        return None
    # GPT-6, GPT-6.1 and chat-latest have exact IDs and no dated snapshots. Do not
    # assign their current prices to invented future snapshots.
    if m.group("base") in GPT_6_MODELS or m.group("base") == "chat-latest":
        return None
    return table.get(m.group("base"))


def requires_cache_usage_evidence(model: object) -> bool:
    """Pricing-reader requirement, including retained historical snapshots.

    This is deliberately distinct from exact-ID request-feature eligibility.
    """
    rates = _find_rates(model)
    return rates is not None and "cache_write_12h_per_m" in rates


def compute_cost(
    model: object,
    *,
    prompt_tokens: int = 0,
    completion_tokens: int = 0,
    cached_tokens: int = 0,
    cache_write_tokens: int = 0,
    cache_write_tokens_details: Mapping[str, int] | None = None,
    service_tier: str | None = "default",
) -> Decimal | None:
    """Compute the token-cost estimate of an OpenAI API call in USD.

    Exact Healthcare selectors use only their specialized global Standard/Fast
    rows, checked 2026-11-25. Callers own endpoint and billing-mode qualification;
    this interface cannot price regional invoices or historical billing dates.
    After the guaranteed promotional period, return unknown until reverified
    rather than assuming expiry or inventing replacement prices.

    Args:
        model: The model ID (e.g. 'gpt-5.4') or dated snapshot id
            (e.g. 'gpt-5.4-2026-03-05') as returned by the Responses API.
        prompt_tokens: Total prompt tokens (TOTAL, includes cached AND cache-write).
            This is response.usage.prompt_tokens (Chat) / usage.input_tokens (Responses).
        completion_tokens: Completion tokens used.
        cached_tokens: Number of prompt tokens served from cache (billed at
            cache_read_per_m). usage.{prompt,input}_tokens_details.cached_tokens.
        cache_write_tokens: Number of prompt tokens written to cache this call.
            GPT-5.6/GPT-6; billed at the reported lifetime's rate, never both the
            ordinary input rate and write rate. usage.{prompt,input}_tokens_details.cache_write_tokens.
            Legacy models without a cache_write_per_m rate bill it as ordinary
            input. Unpublished Healthcare write prices instead remain unknown.
        cache_write_tokens_details: Non-overlapping ttl_30m_tokens and ttl_12h_tokens
            buckets supplied by the endpoint's usage reader.
            Their sum must equal cache_write_tokens. For GPT-5.6/GPT-6/GPT-6.1,
            writes with no trustworthy lifetime breakdown have unknown cost rather
            than being assumed to be 30m. Ignored for pre-5.6 models.
        service_tier: Actual response service tier for the GPT-6 family. Direct
            callers retain the historic Standard/default estimate. Explicit
            None or an unpriced tier returns None for GPT-6 rather than
            fabricating a Standard price.

    Returns:
        Decimal cost in USD, or None if the model is not in the pricing table.

    Note:
        cached_tokens / cache_write_tokens subtraction happens inside this function
        to prevent call-site double-charging. Callers pass the raw API fields directly.
    """
    if isinstance(model, str) and model in HEALTHCARE_PRICING_MODELS:
        # Current global token estimate, not historical billing or hosted-tool
        # fees. No regional/FedRAMP/Azure rates or other tiers are inferred.
        if not date(2026, 11, 24) <= datetime.now(UTC).date() <= date(2026, 12, 31):
            return None
        if not isinstance(service_tier, str):
            return None
        tier = "fast" if service_tier == "priority" else service_tier
        bands = _HEALTHCARE_RATES[model].get(tier)
        if bands is None or any(
            type(value) is not int or value < 0
            for value in (prompt_tokens, completion_tokens, cached_tokens, cache_write_tokens)
        ):
            return None
        if cached_tokens + cache_write_tokens > prompt_tokens:
            return None
        row = bands[int(prompt_tokens > 272_000)]
        writes_30m = writes_12h = 0
        if cache_write_tokens_details is not None:
            if (
                not isinstance(cache_write_tokens_details, Mapping)
                or set(cache_write_tokens_details) - {"ttl_30m_tokens", "ttl_12h_tokens"}
            ):
                return None
            writes_30m = cache_write_tokens_details.get("ttl_30m_tokens", 0)
            writes_12h = cache_write_tokens_details.get("ttl_12h_tokens", 0)
            if cache_write_tokens and set(cache_write_tokens_details) != {
                "ttl_30m_tokens", "ttl_12h_tokens",
            }:
                return None
            if any(type(n) is not int or n < 0 for n in (writes_30m, writes_12h)):
                return None
        if writes_30m + writes_12h != cache_write_tokens:
            return None
        if cache_write_tokens and (row[3] is None or row[4] is None):
            return None
        cost = (
            Decimal(prompt_tokens - cached_tokens - cache_write_tokens) * Decimal(row[0])
            + Decimal(completion_tokens) * Decimal(row[1])
            + Decimal(cached_tokens) * Decimal(row[2])
        )
        if cache_write_tokens:
            assert row[3] is not None and row[4] is not None
            cost += Decimal(writes_30m) * Decimal(row[3])
            cost += Decimal(writes_12h) * Decimal(row[4])
        return cost / _PER_M

    rates = _find_rates(model)
    if rates is None:
        return None

    if model == "chat-latest":
        # Standard token estimate only. Do not normalize malformed evidence or
        # import newer models' write/tier assumptions into this rolling alias.
        if (
            service_tier != "default"
            or any(
                type(value) is not int or value < 0
                for value in (
                    prompt_tokens, completion_tokens, cached_tokens, cache_write_tokens
                )
            )
            or cached_tokens > prompt_tokens
            or cache_write_tokens != 0
        ):
            return None
        # Absent breakdown or empty/recognized all-zero buckets mean no reported
        # writes, not evidence of a supported cache-write price.
        if cache_write_tokens_details is not None and (
            not isinstance(cache_write_tokens_details, Mapping)
            or set(cache_write_tokens_details) - {"ttl_30m_tokens", "ttl_12h_tokens"}
            or any(
                type(value) is not int or value != 0
                for value in cache_write_tokens_details.values()
            )
        ):
            return None
        return (
            Decimal(prompt_tokens - cached_tokens) * rates["input_per_m"]
            + Decimal(cached_tokens) * rates["cache_read_per_m"]
            + Decimal(completion_tokens) * rates["output_per_m"]
        ) / _PER_M

    # Modern write pricing needs trustworthy, non-overlapping usage counts.
    # Keep the historical pre-5.6 reader behavior (including its clamping).
    if "cache_write_12h_per_m" in rates:
        if any(
            type(value) is not int or value < 0
            for value in (
                prompt_tokens, completion_tokens, cached_tokens, cache_write_tokens
            )
        ):
            return None
        if cached_tokens + cache_write_tokens > prompt_tokens:
            return None

    if model in GPT_6_MODELS:
        if not isinstance(service_tier, str):
            return None
        tier = service_tier.lower()
        if tier == "flex":
            # No published GPT-6.2/6.3 Flex rate. Do not borrow an older discount.
            if model in GPT_6_2_MODELS | GPT_6_3_MODELS:
                return None
            tier_multiplier = Decimal("0.5")
        elif tier in {"priority", "fast"}:
            tier_multiplier = Decimal(2)
        elif tier == "default":
            tier_multiplier = Decimal(1)
        else:
            return None
    else:
        # Preserve legacy-model cost behavior; service tiers are only priced
        # for the documented GPT-6 family in this module.
        tier_multiplier = Decimal(1)

    # Long-context re-rating: when input tokens exceed the model's long-context
    # pricing threshold, the ENTIRE request (input, output, cached, cache-write)
    # bills at the long-context rates. Two independent gates:
    #   1. threshold -- read per-model from the single source of truth,
    #      ModelCapabilities.long_context_pricing_threshold (272_000 for gpt-5.4/5.5/5.6
    #      and the exact GPT-6/GPT-6.1 models; None for models with no
    #      documented split, which therefore never re-rate).
    #   2. _LONG_RATES -- documented rates, never inferred for another model
    #      merely because capability classification assigns it a threshold.
    threshold = get_capabilities(model).long_context_pricing_threshold
    if threshold is not None and prompt_tokens > threshold:
        long_rates = _find_rates(model, _LONG_RATES)
        if long_rates is not None:
            rates = long_rates

    cache_write_rate = rates.get("cache_write_per_m")
    if cache_write_rate is None:
        # Model has no distinct cache-write price: any write tokens are ordinary
        # input (pre-5.6 models never emit the field, so this is also the historical
        # path, byte-for-byte unchanged).
        fresh_input = max(0, prompt_tokens - cached_tokens)
        write_cost = Decimal(0)
    else:
        # GPT-5.6/GPT-6: cache-write tokens are a re-rated subset of prompt_tokens,
        # not an additive fee. The lifetime breakdown below determines the rate.
        fresh_input = max(0, prompt_tokens - cached_tokens - cache_write_tokens)
        write_cost = Decimal(cache_write_tokens) * cache_write_rate / _PER_M

    if "cache_write_12h_per_m" in rates:
        if cache_write_tokens_details is None:
            if cache_write_tokens:
                return None
        else:
            if not isinstance(cache_write_tokens_details, Mapping):
                return None
            if set(cache_write_tokens_details) - {"ttl_30m_tokens", "ttl_12h_tokens"}:
                return None
            writes_30m = cache_write_tokens_details.get("ttl_30m_tokens", 0)
            writes_12h = cache_write_tokens_details.get("ttl_12h_tokens", 0)
            if (
                any(
                    type(value) is not int or value < 0
                    for value in (writes_30m, writes_12h)
                )
                or writes_30m + writes_12h != cache_write_tokens
            ):
                return None
            write_cost = (
                Decimal(writes_30m) * rates["cache_write_per_m"]
                + Decimal(writes_12h) * rates["cache_write_12h_per_m"]
            ) / _PER_M

    cost = Decimal(fresh_input) * rates["input_per_m"] / _PER_M
    cost += write_cost
    cost += Decimal(completion_tokens) * rates["output_per_m"] / _PER_M
    if cached_tokens:
        cost += Decimal(cached_tokens) * rates["cache_read_per_m"] / _PER_M
    return cost * tier_multiplier
