# Amplifier OpenAI Provider Module

GPT model integration for Amplifier via OpenAI's Responses API.

## Optional Decisions capability (development candidate)

The provider can register a named `decision.backends` capability using the same
configured client, authentication, base URL, organization and project as chat.
It follows the provider-owned image capability pattern. Explicit setup is required:

```yaml
providers:
  - module: provider-openai
    config:
      default_model: gpt-6-luna
      decisions:
        enabled: true
        id: openai-ui
        model: gpt-6-luna
```

The decision model is independent of the chat model and does not inherit chat
reasoning options. Capability registration does not select it for a consumer;
UI-use or routing must explicitly bind to `openai-ui`. No second API key is needed
when the configured account/endpoint supports the Decisions API. Custom gateways
and Azure endpoints are not assumed to expose OpenAI's Decisions route.

`get_decision_info()` describes implementation support without account discovery
or inference. The backend uses `client.decisions.create`, applies bounded requests,
propagates cancellation, avoids automatic retries, and returns typed per-question
outcomes, usage and request identity. Decision usage events are separate from chat;
this spike does not fabricate a decision dollar price or add it to chat pricing.

The shared `amplifier_decisions` contract is packaged as `amplifier-lib-decisions`.
Install this provider with its `decisions` extra when using that capability. The
extra resolves the lightweight contract library from its canonical Microsoft Git
repository; it installs no model weights or inference server. Ordinary provider
startup does not import or require it. No generic decision
bundle should own this provider's credentials or wire implementation.

An account can expose independent named models with
`decisions: {enabled: true, backends: {browser: {enabled: true, model: gpt-6-luna},
computer: {enabled: true, model: gpt-6-luna}}}`. Backend IDs must be unique in a
session. Disabling a consumer selection does not disable the account or chat.

Wire reference: [OpenAI Decisions](https://developers.openai.com/api/docs/guides/decisions).

The [draft image-operation contract](contracts/image-generation.v1.md) describes
an optional provider-owned image boundary. Its promises remain proposed,
not certification of live API acceptance or every consuming host.

## Optional image-operation surface — source candidate

The current source now contains the experimental implementation in
[`image_operation.py`](amplifier_module_provider_openai/image_operation.py).
The contract remains unfrozen. Offline SDK transport tests cover preparation,
single-send execution and bounded evidence recovery; host adoption and live
account entitlement are separate qualification boundaries.

The ordinary provider exposes three optional structural methods, without
extending the required Core Provider protocol:

```python
get_image_generation_capabilities() -> dict
async prepare_image_generation(request: dict) -> dict
async generate_image(request: dict, *, plan: dict) -> dict
```

Callers must require all three methods and negotiate
`protocol: amplifier.image-operation.v1`. Capabilities inspection is local;
preparation validates a supported model/transport and binds a single-use plan
to this provider's connection without a catalogue or generation request.
Generation validates the unchanged request and binding, then consumes the plan
before dispatch. The caller owns admission, durable identity, files and recovery.

Operation requests carry `selection.model` separately from
`selection.config.image_generation: {model, transport}`. The former is the
controller for the default `responses` transport; the latter names the hosted
image model. `responses` uses a forced image tool, `max_tool_calls: 1`,
`parallel_tool_calls: false`, `store: false` and non-streaming output.
Explicit `transport: images` uses the Images API without invoking a controller.
There is no implicit transport fallback.

The nested operation override accepts only `model` and `transport`, not
`enabled`, credentials, endpoints, timeout or reasoning effort. Existing
provider-level `image_generation.enabled: false` remains a denial; an absent
setting does not require a separate image setup step for this optional surface.
The [Image backend](#image-backend) instructions below describe the retained
explicit `image.backends` registration, not a prerequisite for these methods.

Execution uses the bound SDK client with `max_retries=0` and the provider timeout,
independent of ordinary completion's retry/continuation behavior. Results retain
ordered bounded image/text outputs, requested versus observed controller/image
models, upstream IDs and reported/normalized usage. Unknown facts remain null.
Safely decoded images that miss required dimensions remain non-success evidence,
not silently resized artifacts. Malformed accompanying output cannot turn that
result into success or authorize regeneration.
There is no automatic continuation or cross-account fallback, and a spent plan
cannot be replayed after cancellation or uncertainty. This is not an upstream
exactly-once guarantee. The standard endpoint and configured connection are
checked locally; preparation separately validates model/transport support.
Capability advertisement, catalogue visibility and preparation do not prove access.

## Prerequisites

Offline provider contracts run without real credentials: their scoped fixtures
mount with a nonfunctional key and replace model listing and inference transport. Run
`uv run --all-extras pytest -q -m "not live"` for all offline checks; separately marked
inference tests require explicitly supplied live credentials.

- **Python 3.11+**
- **[UV](https://github.com/astral-sh/uv)** - Fast Python package manager

### Installing UV

```bash
# macOS/Linux/WSL
curl -LsSf https://astral.sh/uv/install.sh | sh

# Windows
powershell -c "irm https://astral.sh/uv/install.ps1 | iex"
```

## Purpose

Provides access to OpenAI's GPT-6, GPT-5, and GPT-4 models as an LLM provider for Amplifier using the Responses API for enhanced capabilities.

## Contract

**Module Type:** Provider
**Mount Point:** `providers`
**Entry Point:** `amplifier_module_provider_openai:mount`

## Supported Models

The default is `gpt-6.2-sol` (November 2026 Sol-family refresh). Explicit
`default_model` pins are preserved. Routing bundles choose their own candidates;
this provider default does not alter their tier policy.

- `gpt-6.3-astra` - Exact flagship ID, with a 1,050,000-token native window,
  922,000 maximum input and 128,000 maximum output. The input budget remains
  272,000 by default (922,000 with `enable_long_context: true`), before the
  existing 4,096-token preflight safety reserve. Fixed efforts are `low`,
  `medium`, `high`, `xhigh`, `max`; configured `reasoning_effort: none` still
  means omission, not a literal API effort. Explicit `none`/`minimal`,
  sampling/logprobs, `reasoning.mode: pro`, `service_tier: ultrafast` and legacy
  `prompt_cache_retention` fail before dispatch, including SDK `extra_body`
  overrides. Use standard mode, Fast (or omit the tier), and cache TTL `30m`/`12h`
  explicitly rather than relying on automatic substitution.
  Standard short-context input/cache-read/output prices are $8/$0.40/$40 per
  million tokens, with 30m/12h writes $10/$20. Above 272,000 input tokens the
  **whole request** uses $16/$0.80/$60 and $20/$40 writes. Fast/priority is 2x;
  unqualified tiers or missing tier/cache-write-lifetime evidence leave cost
  unknown. No model default, recommendation replacement, sibling alias or dated
  snapshot is added.
  [Model facts](https://developers.openai.com/api/docs/models/gpt-6.3-astra.md)
  and [migration](https://developers.openai.com/api/docs/guides/latest-model.md?model=gpt-6.3-astra)
  checked 2026-12-11.
- **GPT-6.3 host boundary:** existing text/image, fixed-reasoning, tools,
  native steering/async and bounded configuration-update paths reuse the
  exact-ID policies, not a blanket GPT-6 prefix assumption. This is offline
  compatibility, not live account/host qualification. Astra's new native audio
  and `video_read` API features do not establish end-to-end Amplifier media
  contracts and are not newly advertised here. New beta persistent reasoning
  (`reasoning.experimental.persistent.deadline: "24h"`, no effort and a clock tool) is
  distinct from the older `reasoning.context` replay selector; requests using
  `reasoning.experimental.persistent` are refused because this provider has no qualified
  deadline/clock-tool lifecycle contract. No automatic persistent opt-in or
  generic media adapter is added. Visible unpriced beta modes in responses
  retain token usage but leave cost unknown.

- `gpt-6.2-astra` / `gpt-6.2-sol` - Exact IDs, text/image input and text output, 1,050,000-token native window, 922,000 maximum input, 128,000 maximum output. The reported input budget remains 272,000 by default (922,000 with long context opted in); preflight keeps its existing safety reserve. Native `apply_patch`, `computer`, and tool search are supported by Responses, not Chat Completions tool calling. The [OpenAI model catalog](https://developers.openai.com/api/docs/models) lists `low`, `medium`, `high`, `xhigh`, and `max` for both models. The session setting `reasoning_effort: none` omits the parameter. An explicit wire value of `none` or `minimal` is rejected before dispatch. Sampling/logprobs parameters and `include: ["message.output_text.logprobs"]` are rejected before dispatch. No snapshots, sibling aliases, model-switch history stripping, multi-agent beta or background-discount opt-in is added.
- GPT-6.2 Standard prices per 1M input/cache-read/output tokens are $8/$0.40/$40 (Astra) and $2/$0.10/$10 (Sol); 30m/12h writes are $10/$20 and $2.50/$5. Above 272,000 input tokens the entire request uses 2x input/cache/write and 1.5x output rates. Fast is 2x; no published 6.2 Flex rate is assumed, and date-dependent Ultrafast remains unknown. Missing tier or cache-write lifetime evidence still yields unknown cost. [Official models](https://developers.openai.com/api/docs/models/gpt-6.2-astra), [migration](https://developers.openai.com/api/docs/guides/latest-model), [pricing](https://developers.openai.com/api/docs/pricing) checked 2026-11-17.
- Visible non-default `background_options.completion_window` or enabled `multi_agent` in the assembled GPT-6.2 request or response leaves cost unknown rather than labelling an undiscounted/partial Standard estimate exact. This does not enable or implement beta billing. Raw `compute_cost` still accepts only its documented token counts and service tier; callers pricing other modes must not pass them as ordinary Standard usage.
- The existing native steering, async function/custom-tool and configuration-update paths are eligible for these two exact IDs: [steering](https://developers.openai.com/api/docs/guides/steering) covers the GPT-6 family, [async compatibility](https://developers.openai.com/api/docs/guides/async-tool-calling) covers Astra and later models, and the GPT-6.2 migration links [append-only guidance](https://developers.openai.com/api/docs/guides/keep-prefix-unchanged) recommending configuration updates. The existing standard/single-agent restrictions and model-specific effort registry still apply. This is documentary eligibility, not live host/account qualification. No new protocol implementation is introduced.

- `gpt-6-astra` / `gpt-6-sol` / `gpt-6-luna` - GPT-6 exact model set. Each reports a 272,000-token input budget by default, or 922,000 with long context enabled (within its 1,050,000-token native total window), and supports a 128,000-token output limit, reasoning, vision, streaming, and native `apply_patch` and `computer` tools. Sol and Luna have an API default of `medium` reasoning and also accept literal request-level `reasoning = { effort = "none" }`; Astra does not. No bare GPT-6, unversioned Terra, or dated GPT-6 IDs are inferred.
- `gpt-6.1-sol` - Exact GPT-6.1 Sol model. It has the same reported 272,000-token standard input budget (922,000 with long context enabled), 128,000-token output limit, reasoning, vision, streaming, and native `apply_patch` and `computer` support. It accepts `low`, `medium`, `high`, `xhigh`, and `max` reasoning effort. The configured `reasoning_effort = "none"` remains an omission sentinel, but literal API `reasoning.effort = "none"` and `minimal` are invalid. No snapshots or unlisted sibling GPT-6.1 IDs are inferred.
- `gpt-6.1-terra` - Exact GPT-6.1 Terra model: text/image input, text output, streaming, function calling, structured outputs, native `apply_patch`, `computer`, and tool search. It shares the 272,000-token standard input budget (922,000 opt-in), 1,050,000-token native window, and 128,000-token output limit. Reasoning defaults to `medium`; literal API `none`, `low`, `medium`, `high`, `xhigh`, and `max` are supported, not `minimal`. It can control the optional Responses image-generation operation; this is not direct raster output from chat.
- `gpt-5.6-sol` / `gpt-5.6-terra` / `gpt-5.6-luna` - GPT-5.6 tiers; alias `gpt-5.6` → Sol. Supports `reasoning.effort="max"`, `reasoning.mode="pro"` and `prompt_cache_options.ttl` of `30m` or `12h`. Legacy retention is removed. Cache-write estimates require the response's lifetime-resolved usage, not the requested TTL.
- `gpt-5.5` - Prior-generation GPT-5 model
- `gpt-5.4` - Balanced GPT-5 model
- `gpt-5-mini` - Smaller, faster GPT-5: 400,000-token total context, 272,000-token maximum input, and 128,000-token maximum output. Preflight retains its 4,096-token safety reserve; reducing the output cap does not raise the input ceiling.
- `gpt-5-nano` - Smallest GPT-5 variant
- `chat-latest` - Exact rolling ID: 400,000-token total context, independent
  272,000-token input ceiling, and 128,000-token output ceiling. Preflight keeps
  its 4,096-token safety reserve even with reduced output. The official
  [model page](https://developers.openai.com/api/docs/models/chat-latest.md)
  (reviewed 2026-11-15) documents text/image input, text output, streaming,
  ordinary function calling, and structured outputs. Catalog metadata reports
  the input-oriented 272,000 window only when the endpoint returns the ID and
  an explicit selector includes it (`filters={}` or `include: ["chat-latest"]`);
  the default GPT-6 listing and `gpt-6.1-sol` default are unchanged. Dated siblings
  and near-miss IDs are not inferred. Exact observed `chat-latest` has a Standard
  token estimate of USD $5 input / $30 output / $0.50 cached input per million,
  with cached reads subtracted from total input (1000 input, 100 cached, 100 output
  estimates $0.00755). This is not an invoice or hosted-tool fee estimate.
  Missing/invalid input, output, cached usage or response tier, non-`default`
  tiers, reported writes, and unknown observed IDs leave `cost_usd: null`, not zero.
  Absent optional write evidence or empty/recognized all-zero lifetime buckets
  mean no reported writes; they do not establish write pricing. Valid all-zero
  counts estimate zero. Nested `extra_body.model` retains budget abstention.
  These limits and estimates are not final-candidate live qualification:
  reasoning efforts, native computer/image operations, and new cache policies
  are not qualified by it; existing request-policy defaults are unchanged.

### Healthcare pricing-only estimates

The exact observed response IDs `gpt-6.2-astra-healthcare`,
`gpt-6.2-sol-healthcare`, `gpt-6-astra-healthcare`, and
`gpt-6.1-sol-healthcare` have global USD token estimates from the specialized
Healthcare Standard/Fast tables in [official pricing](https://developers.openai.com/api/docs/pricing.md),
verified 2026-11-25. This adds no capability metadata, request eligibility,
account access, default selection, or SDK requirement.

The entire request uses long rates above 272,000 **input** tokens (not a
context-limit assertion). Actual response tier `default` selects Standard;
`fast`/its historical name `priority` select Fast. Only GPT-6.2 Standard has
published 30m/12h write rates; positive writes require both non-overlapping
reported lifetime counts. Fast writes and older Healthcare writes stay unknown.
Missing, invalid or overlapping usage, unlisted tiers, invented snapshots and
visible background-window/multi-agent pricing modes return unknown, not zero.

These estimates exclude hosted-tool fees and are not invoice totals. Provider
accounting qualifies the effective standard OpenAI endpoint only: regional,
FedRAMP, Azure and gateway endpoints return unknown rather than guessing or
stacking uplifts. Direct `compute_cost` callers own this global-only scope; its
existing signature has no endpoint or historical billing timestamp.
The promotion is guaranteed **at least through December 31, 2026**, not scheduled
to expire then. As a conservative re-verification deadline, Healthcare estimates
return unknown outside November 24–December 31, 2026 (UTC); no replacement rate
or timezone of an eventual vendor price change is inferred. Recheck the source
before extending that bound.

### Model listing and optional filters

`await provider.list_models()` remains async and returns `list[ModelInfo]`.
It is the single canonical implementation; the earlier PR141 proposal for a
separate public `discover_models()` interface is deliberately removed.
The default view now shows endpoint-returned **`gpt-6*`** IDs, including all
active, non-shutdown, non-dated `gpt-6*` versions as well as future variants and
previews, not a fixed known-model allowlist. GPT-5, o-series and deep-research
models remain usable through explicit inference selection but are not in the
default listing. No default, alias or synthetic model is added. Older active
`gpt-6*` versions (such as `gpt-6-astra`, `gpt-6.2-astra`, `gpt-6-sol`, and
`gpt-6.1-sol`) remain visible alongside newer versions and `family_tracks`
("Track latest") entries. Old pins, facts and prices remain intact.
Gateways/deployments do not inherit public-OpenAI lifecycle assumptions.

```python
await provider.list_models()                 # Frozen provider/config defaults
await provider.list_models(filters=None)     # Same as no argument
await provider.list_models(filters={})       # Truly all IDs, including snapshots/non-chat
await provider.list_models(filters={
    "include": ["gpt-6*", "gpt-5*"],
    "exclude": ["*-preview"],
    "hide_dated": True,
    "hide_shutdown": True,
})
```

An explicit selector **replaces**, rather than merges with, provider defaults.
Its omitted keys mean `include: ["*"]`, `exclude: []`, `hide_dated: false`,
`hide_shutdown: false`. Thus `{}` includes even known shutdowns returned by the API.
Patterns use case-insensitive, OS-independent Python `fnmatch` glob semantics
(`*`, `?`, `[seq]`, `[!seq]`); exact endpoint ID bytes are preserved.
Any include match qualifies; any exclude match wins; `include: []` matches none.
Invalid selectors raise `ValueError` or `TypeError` before I/O. `hide_dated` suppresses a terminal
`-YYYY-MM-DD` snapshot only when its exact corresponding undated alias is also
selected. A snapshot without that alias remains visible. Preview labels in IDs
remain visible in display names; preview status is not guessed for opaque IDs.

The settings-only `model_filters` mapping has the same replacement semantics;
`model_filters: {}` makes the configured view unfiltered. When absent/null,
defaults are `include: ["gpt-6*"]`, `exclude: []`, `hide_shutdown: true`,
and the legacy date preference.
`hide_dated_models` (default true) still controls dates only; deprecated `filtered`
is its alias, with `hide_dated_models` winning when both are set. Neither false
value means all families. The date policy is deliberately corrected to retain
unaliased snapshots. A non-null `model_filters` replaces both legacy date keys.
Config is snapshotted at construction; each call snapshots its selector before
I/O. Changing caller mappings, capability readback or legacy attributes cannot
mutate another call's filtering. Reconstruct the provider to change defaults.

For a per-turn effort picker, `get_model_list_info()["request_reasoning_efforts"]`
maps known exact model IDs to their ordered, literal request choices. A missing
entry means the provider has no documented effort policy for that ID. Connection
setup continues to use the configuration schema, where the saved value `none`
means to omit the effort parameter.

Optional local `get_model_list_info()` returns version `1`, `source: "provider-api"`, `filters_keyword`,
`filters_schema`, effective `default_filters`, `unfiltered: {}`, and
`override: "replace"`, plus a detached `default_supersession` map (currently
empty so all active `gpt-6*` versions remain selectable alongside `family_tracks`).
Consumers must inspect support before passing keywords;
this is **not** a Core protocol change or a promise about legacy/other providers.
`source` advertises fresh strict API-backed listing, not current account access;
listing failures still raise rather than becoming successful static results.
No Foundation dependency or shared transport keyword assumption is introduced.

Listing fetches one complete Models API response per attempt on the original
bound SDK client, preserving endpoint, credential, organization/project (including
absence), headers and caller transport ownership. The generated SDK's bearer-only
security policy is preserved. OpenAI documents no native name filter or pagination:
no `extra_query` filters/cursors are invented. A compatible response declaring
`has_more: true` fails rather than returning a partial catalog.
Provider retry/backoff remains in effect, with SDK retries disabled per request;
the bound client's settings are not mutated. Authentication, API/transport and
malformed-response failures raise typed errors with sanitized public diagnostics.
Cancellation propagates. Empty success remains `[]`; there is no static/cache fallback.

Known models retain existing metadata and display-name ordering. Unrecognized
endpoint IDs have `context_window: 0`, `max_output_tokens: 0`, `capabilities: []`
and `defaults: {}` (apart from a known inert `shutdown_date`): zero means
**unknown**, not a usable inference limit. They do
not inherit guessed capability/price tables from an alias. Catalog presence is
not proof of Responses compatibility or inference entitlement. Inference defaults,
explicit pins, credential ownership and capability/price tables are unchanged.

Capabilities, request eligibility and lifecycle are separate data. Exact model
policies share family defaults without inferring future GPT-6 IDs. For the public
OpenAI endpoint, `hide_shutdown: true` hides documented or API-reported shutdowns.
This is enabled in the provider default view, not in explicit selectors unless
requested. Lifecycle filtering runs before dated-alias suppression. Listing carries
a valid `shutdown_date` as inert model metadata. Explicit pins are preserved and
warned about, not silently replaced. Deprecated models still available before
their shutdown date remain discoverable. Azure deployment aliases and custom
gateway catalogs do not inherit public-OpenAI retirement policy.
See [OpenAI API deprecations](https://developers.openai.com/api/docs/deprecations.md)
and the retained [model-policy evidence](docs/evidence/model-policy-2026-11-06.txt).

## Configuration

The wizard collects four fields (`api_key`, `base_url`, `reasoning_effort`,
`enable_long_context`) plus the app's own model picker. Every other setting is
configured directly in `settings.yaml` / the bundle config block — see the
[settings-key reference](#settings-key-reference) below for the full list.

```toml
[[providers]]
module = "provider-openai"
name = "openai"
config = {
    default_model = "gpt-6.2-sol",
    reasoning_effort = "low",              # GPT-6.2: low|medium|high|xhigh|max; none = omit
    max_output_tokens = null,              # null = the model's capability max
    prompt_cache_options = { ttl = "30m" }, # exact GPT-5.6/GPT-6 models: "30m" | "12h"
    # ...see the settings-key reference table for every key
}
```

> Note: `safety_identifier` is intentionally NOT a deployment config field. It
> is a per-end-user signal (abuse tracking) and must be set per-call via
> `kwargs`.

### Settings-key reference

Every config key the provider reads. `OpenAI param` is the Responses API
parameter the key maps to, or **Amplifier-only** when it has no direct API
counterpart. `Wizard?` marks the four keys the app-cli wizard prompts for.

| Key | OpenAI param | What it does | Cost impact | Wizard? |
| --- | --- | --- | --- | --- |
| `api_key` | (auth) | OpenAI API key. Resolved from `OPENAI_API_KEY` if unset. | — | ✅ |
| `base_url` | (client) | Custom endpoint. `null` = OpenAI default. | — | ✅ |
| `default_model` | `model` | Model id used when a request doesn't pin one. | — | (picker) |
| `reasoning_effort` | `reasoning.effort` | Session-default reasoning effort (canonical key). `"none"`/unset sends nothing. Astra and GPT-6.1 Sol accept only `low`, `medium`, `high`, `xhigh`, or `max` when sent; GPT-6 Sol/Luna and GPT-6.1 Terra additionally accept literal request-level `none`. | Higher effort = more reasoning tokens, slower, costlier. | ✅ |
| `enable_long_context` | **Amplifier-only** | Changes the *reported* context window (see [Long context](#long-context)). Does not map to an API param. | **≈2× on gpt-5.6/GPT-6/GPT-6.1 Sol/Terra when input exceeds 272K** — whole-request re-rating. | ✅ |
| `max_output_tokens` | `max_output_tokens` | Output-token budget. `null` = the model capability's max. **Config key is `max_output_tokens`; the per-call kwarg is still `max_tokens`.** | Caps output length. | |
| `auto_continue` | **Amplifier-only** | **Settings-only** (not prompted). Defaults to `true`; manually set `auto_continue: false` to return partial output without continuation. Does not control input truncation. | Continuation makes extra paid generation requests. | |
| `reasoning` | `reasoning` | LEGACY effort alias. Use for the dict form (`{effort=..., mode="pro", context=...}`). `reasoning_effort` wins if both set. | See `reasoning_effort`. | |
| `reasoning_summary` | `reasoning.summary` | Reasoning verbosity: `auto`\|`concise`\|`detailed`. | `detailed` uses more output tokens. | |
| `truncation` | `truncation` | `null` (default) omits the field; API errors on overflow. `"auto"` drops oldest messages (busts cache). | `"auto"` lowers cache hit rate. | |
| `raw` | **Amplifier-only** | When `true`, includes the full (redacted) request payload in `llm:request` events. | — | |
| `timeout` | (client) | Optional model request timeout seconds; unset/null waits for completion or cancellation. Connection setup remains bounded. | — | |
| `hide_dated_models` | **Amplifier-only** | Date-only preference (default true); hides a snapshot only if its selected exact undated alias exists. Deprecated `filtered` is an alias. Ignored when `model_filters` is supplied. | — | |
| `model_filters` | **Amplifier-only** | Settings-only listing selector: `include`, `exclude`, `hide_dated`, `hide_shutdown`. Replaces defaults; `{}` is truly unfiltered. Does not affect inference. See [Model listing](#model-listing-and-optional-filters). | — | |
| `prompt_cache_key` | `prompt_cache_key` | Stable cache-routing identifier. **Settings-only** (no ConfigField). | Improves cache hit rate. | |
| `prompt_cache_retention` | `prompt_cache_retention` | Legacy `"24h"` \| `"in_memory"` \| `null`. Exact GPT-5.6/GPT-6 models remove it and warn once; use `prompt_cache_options.ttl`. Other models retain their established retention behavior. | Endpoint/model dependent. | |
| `prompt_cache_options` | `prompt_cache_options` | `{mode, ttl}`. **`mode: "explicit"` is dropped at mount** (see [Prompt caching](#prompt-caching)); exact GPT-5.6/GPT-6 models accept `ttl: "30m"` or `"12h"`. | 12h writes cost more than 30m writes; missing billing evidence is not an assumed lifetime. | |
| `reasoning_context` | `reasoning.context` | `auto`\|`current_turn`\|`all_turns`. First-class key; composes with `reasoning_effort` (the legacy `reasoning` dict does not). | `current_turn` trims rendered reasoning on long loops. | |
| `safety_identifier` | `safety_identifier` | Per-end-user abuse-tracking signal. **kwargs-only in practice**; settable via config for tests. | — | |
| `text_verbosity` | `text.verbosity` | GPT-5.6 response-length control: `low`\|`medium`\|`high`. **Settings-only now** (ConfigField removed). | — | |
| `reasoning_replay_scope` | **Amplifier-only** | Bounds inline reasoning replay: `turn` (default) \| `all` \| `none`. | `"all"` grows the payload without bound (~1,200 chars/blob). | |
| `poll_interval` | (background) | Seconds between background-mode status polls. | — | |
| `background_timeout` | (background) | Optional deadline for background (deep-research) requests; unset/null waits for completion or cancellation. | — | |
| `priority` | **Amplifier-only** | Provider selection priority (lower = higher). | — | |
| `use_streaming` | (transport) | Chunked HTTP transport (default `true`). Not progressive UI streaming. | — | |
| `max_retries` / `min_retry_delay` / `max_retry_delay` / `retry_jitter` | (retry) | Shared retry-with-backoff configuration. | — | |
| `max_concurrent_requests` | **Amplifier-only** | Process-wide in-flight concurrency gate (default 5; 0 disables). | — | |
| `extra_request_params` | **Amplifier-only (escape hatch)** | Responses API params override provider defaults; GPT-6 final compatibility checks still apply. Round-tripped by app-cli config tooling. | Depends on what you set. | |
| `tool_search` | `tools` (shape) | Mapping: `mode` (`off` default \| `namespaced`), optional `namespaces` table, optional `always_loaded`. See [Deferred tool loading](#deferred-tool-loading-tool_searchmode). | Non-default rebuilds the prompt cache once, and the model must *search* for a deferred tool. | |
| `image_generation` | Separate Images API backend | Optional object: `enabled`, unique backend `id`, explicit image `model`, optional positive finite `timeout` seconds (unset/null waits for completion or cancellation). See [Image backend](#image-backend). | Separate paid image requests; no automatic retry. | |

Model completion, streaming, native compaction, and background response polling
have no default elapsed or read deadline. User cancellation and actual transport
or provider failures still end the wait; connection and pool acquisition remain
bounded. An explicit request `timeout` (including `None`) takes precedence over
`extra_request_params.timeout`, then the provider's `timeout` or
`background_timeout`. Timeout controls stay out of the JSON request body.
HTTP transports also accept an SDK `Timeout` object for individual phase limits;
the optional WebSocket transport accepts scalar deadlines or `None`.

Provider-owned HTTP clients enable TCP keepalive, including proxy connections.
Where supported by the OS, probes start after 30 seconds of TCP inactivity,
repeat every 10 seconds, and fail after three unanswered probes. A quiet model
whose peer still acknowledges TCP remains connected; this is not a reasoning
or read deadline. Transport errors enter the existing retry policy, while
background retrieval never starts a replacement generation. Injected clients
keep their own transport policy. Physical network switching on macOS/Windows
still requires platform acceptance; a responsive proxy cannot prove that its
upstream model is healthy.

**Deprecated aliases** (still work, warn once, will be removed):

| Old key | Use instead |
| --- | --- |
| `max_tokens` | `max_output_tokens` |
| `filtered` | `hide_dated_models` |

**Removed keys** (each emits a targeted migration warning naming what to do instead):

| Removed key | Migration |
| --- | --- |
| `enable_response_chaining` | Removed — the provider is always stateless now (see [Conversation state](#conversation-state)). |
| `enable_state` | Removed — `store` is managed automatically (false, except background mode which requires true); use `extra_request_params` to force it. |
| `enable_reasoning_context` | Removed — `reasoning.context` is now forwarded whenever you supply it. Set the first-class key `reasoning_context = "current_turn"` (composes with `reasoning_effort`), or put it in the legacy `reasoning` dict, e.g. `reasoning = {effort = "high", context = "current_turn"}`. |
| `thinking_budget_tokens` | Removed — `extended_thinking` still forces high reasoning effort, but no longer adjusts `max_output_tokens`. Set `max_output_tokens` directly. |
| `thinking_budget_buffer` | Removed — see `thinking_budget_tokens`. |

### Bounded single-attempt completion

A fresh base `OpenAIProvider` using the standard OpenAI endpoint and an SDK with
native input counting advertises `completion:single_attempt:v1` and
`completion:single_attempt:v2`. A host can use v2 for an explicitly admitted
readiness check without an implicit elapsed deadline:

```python
request = ChatRequest(
    messages=[Message(role="user", content="Reply with OK.")],
    model="gpt-5.6-terra", reasoning_effort="high",
    max_output_tokens=1024, timeout=None, stream=False,
)
response = await provider.complete(
    request, request_options={"single_attempt": True, "single_attempt_version": 2},
)
```

Check the capability first: older providers may ignore an unknown request option.
Both versions require explicit model, effort, a positive output cap, and exactly
one nonblank user text message with no tools or conversation. V2 admits `timeout=None`
or an explicit finite positive deadline for count plus generation. It uses that
admitted value directly, without falling back to provider timeout configuration;
timeout overrides in `extra_request_params` remain invalid in this mode.
The original `{"single_attempt": True}` option remains v1 and requires a finite
positive timeout. An explicit version 1 selects that same contract. Unknown or
malformed selectors, or a version selector without enabled single-attempt mode,
fail before creating a client. Hosts must verify the matching capability first.
The host chooses and durably admits those values; 1,024 is an example bound, not a
guarantee that reasoning plus visible output will fit. Selected effort is never
lowered to make the check succeed.

This mode validates the final assembled input, model, effort and cap after config
extras, then uses one owned SDK client for one native count and at most one
generation. SDK retries and redirects are disabled. A failed/unavailable count
cannot fall back to local estimation. There is no streaming, background polling,
continuation, or truncated-tool retry. Incomplete, refused, empty, malformed,
wrong-model, or over-budget responses fail. An explicit timeout bounds count plus
generation; strict client closure has a separate three-second ceiling. A failed
or timed-out close cannot produce success. Existing/injected clients, custom
endpoints, subclasses and unsupported SDKs do not advertise this mode and are
refused before dispatch.

Success retains normal `ChatResponse` usage and adds `metadata["openai:single_attempt"]`
with the selected `version` (1 or 2), the admitted `model`, `reasoning_effort`, `max_output_tokens`,
`timeout_seconds`, `native_count_requests: 1`, `generation_requests: 1`,
`native_input_tokens`, `retries: 0`, `continuations: 0`, `closed: true`, and
SHA-256 hashes `input_sha256` and `request_sha256` of canonical JSON wire input
and complete generation parameters. No prompt, credential or response text is in
that receipt. V2 binds a null `timeout_seconds` when no deadline was admitted;
historical v1 receipt fields and semantics are unchanged. Explicit cancellation
still closes the owned client and never authorizes replay. Failures raise
nonretryable `SingleAttemptError` with a fixed
`reason` and no success receipt; a failure may follow a transmitted request.
The caller must retain its durable attempt and must not automatically replay it.
This option does not provide cross-call/process idempotency, a monetary budget,
or permission to retry. Ordinary completion defaults and cleanup are unchanged.

### Image backend

Image generation is disabled unless `image_generation.enabled` is exactly `true`.

Setup clients can call `get_image_generation_info()` for the optional image
configuration contract and `await list_image_models()` for compatible GPT Image
models returned by this connection's account catalog. Discovery uses the saved
endpoint and credential; it does not generate an image or change configuration.
Catalog visibility does not verify generation entitlement. Empty catalogs and
discovery errors remain explicit; no replacement model is selected automatically.
Configure it on the ordinary API provider instance whose credential and endpoint
should serve image requests; the chat model and provider selection remain separate:

```yaml
image_generation:
  enabled: true
  id: images
  model: YOUR_CHOSEN_IMAGE_MODEL
```

This settings-only object also works through a host's advanced JSON configuration
editor. Mount registers an `image.backends` capability keyed by the explicit ID;
duplicate IDs fail instead of choosing an account implicitly. Cleanup removes only
its own backend. Registration reports configured support, never verified account
entitlement, and does not add image generation to chat-model capabilities.

The backend accepts generate/edit requests from an independently mounted tool. It
returns one PNG as bytes, the provider request ID and optional reported usage.
Edit inputs are supplied as bytes. It does not read/write files, download image
URLs, install a tool, choose a different account/model or own permission policy.
Requests use the Images API with SDK retries disabled, including on timeouts and
server errors: the caller must reconcile uncertain paid outcomes before a new
request. Image timeout defaults to `None` and does not inherit the chat client's
deadline. An explicit positive finite timeout is honored, without a 600-second
ceiling. Hosts own durable receipts, input lineage, artifact verification, visual
inspection and saved output delivery. Chat-token cost accounting does not include
these separate calls.

Choose an image model supported by the account and endpoint using the current
[image generation guide](https://developers.openai.com/api/docs/guides/image-generation).
Set `image_generation.model: auto` to resolve the latest stable GPT Image model
from this account’s catalog on each new generation or edit. Numeric family
versions determine order; the full model wins over mini in the same family.
Preview models require an explicit choice. Explicit model names remain pinned.
Catalog failures stop the request; there is no account or model fallback.
`describe().model` retains the configured selector, while generation results
include the actual model used for receipt provenance.

### Unrecognized config keys

At construction, the provider warns once (with a `did you mean`-style
suggestion when a close match exists) about any config key it does not
recognize. The check is silent on every key documented above, on the
deprecated aliases and removed-but-recognized keys (which get their own
targeted warnings), and on `api_key` / `id` / `module` / `source` / `priority`
(infrastructure fields an app or kernel may place alongside a provider's
config).

**Extending the recognized set for a subclass.** A provider module that
*subclasses* `OpenAIProvider` and passes its own config straight through
(e.g. `provider-azure-openai`) can declare its own additional keys so they
don't trip this warning:

```python
from amplifier_module_provider_openai import OpenAIProvider


class MyProvider(OpenAIProvider):
    EXTRA_KNOWN_CONFIG_KEYS = frozenset({"my_custom_key", "another_key"})
```

### Reasoning Effort

The `reasoning_effort` config key (canonical — it matches the kernel's portable
`request.reasoning_effort` field) sets a session-level default reasoning effort
applied to **every** request. The legacy `reasoning` key remains a working
alias; when both are set, `reasoning_effort` wins (a warning is logged).

Precedence (highest wins):

1. `kwargs["reasoning"]` — the full dict form, per call
2. `kwargs["reasoning_effort"]` — effort string, per call
3. `request.reasoning_effort` — the kernel's portable per-request field
4. `config["reasoning_effort"]` — canonical session default (this key)
5. `config["reasoning"]` — legacy session default
6. Nothing sent — the model's own default applies

Notes:

- **`"none"` and unset both send no reasoning parameter.**
- **Config vocabulary is validated at mount** (including the retained
  `gpt-5.5-pro` restriction). Exact model policy is validated after final
  request overrides, including GPT-6.2 SDK `extra_body`, before dispatch.
  This preserves explicit old-model overrides rather than validating against
  the configured default model prematurely.
- `extended_thinking: true` with no explicit effort selects `medium` for the
  exact GPT-6.2 IDs (the highest effort established by this registry), retaining
  `high` for older models. Explicit request/config effort is never coerced.
- **Non-reasoning models are skipped with a warning**, not an error.
- Use the legacy `reasoning` key when you need the dict form to also set
  `reasoning.mode` (`{effort = "high", mode = "pro"}`) or `reasoning.context`
  (GPT-5.6 persisted reasoning) — both are forwarded ungated for an explicit
  `reasoning` dict; the caller owns the consequences.
- **For `reasoning.context`, prefer the first-class `reasoning_context` key.**
  The legacy dict is outranked by `reasoning_effort`, so an operator setting
  both had their `context` silently dropped. `reasoning_context` composes with
  whichever path built the reasoning object, and an explicit `context` inside a
  caller-supplied `reasoning` dict still wins. Measured on this provider's own
  stateless manual-replay path (`store=false`, reasoning items replayed inline):
  with no `context` field the API's effective mode is `all_turns`; an explicit
  `current_turn` is honored and echoed back (t8p, gpt-5.6-terra, 2026-09-02).
  It has no effect on a request that sends no reasoning parameter at all — the
  provider logs a warning rather than inventing one.

## Conversation state

**The provider is always stateless.** Every request carries the full converted
input and `store: false`. There is no chaining flag and no chaining code path —
`previous_response_id` is never sent.

- **The one exception:** background mode (deep research) forces `store: true`
  per-request, internally, because the Responses API requires the response to
  be retrievable for polling.
- **Encrypted reasoning replay.** `include: ["reasoning.encrypted_content"]` is
  requested whenever the model will reason; reasoning items are replayed inline,
  bounded by `reasoning_replay_scope` (default `"turn"` — assistant turns since
  the last non-ephemeral user message). See
  [Reasoning state preservation](#reasoning-state-preservation).
- **ZDR posture.** With `store: false` on every non-background request and no
  `previous_response_id` anywhere, the ZDR opt-out is now the *default and only*
  behaviour — the `enable_response_chaining = false` incantation older versions
  prescribed is obsolete and unnecessary. Operators who *want* server-side
  retention must opt in explicitly via `extra_request_params = { store = true }`.

### `reasoning_replay_scope` — bounded stateless reasoning replay

The provider re-inserts prior `ThinkingBlock` state inline on every request.
Unbounded, this grows linearly with conversation length (encrypted reasoning
blobs measured ~1,200 chars each, over 50% of the payload by turn 4 in live
probing). This key bounds how far back replay reaches:

| Value | Behavior |
| --- | --- |
| `"turn"` (default) | Replay reasoning only for assistant turns since the last non-ephemeral user message — the in-flight tool loop, per OpenAI's "single turn spans multiple API calls" guidance. Flat cost, independent of conversation length. |
| `"all"` | Replay every turn's reasoning. Unbounded growth. Escape hatch. |
| `"none"` | No inline reasoning replay. |

An unrecognized value falls back to `"turn"` with a warning.

## Prompt Caching

The provider exposes OpenAI's prompt-caching hint parameters. Defaults:
`prompt_cache_retention = "24h"` (extended GPU-local KV storage where
supported), `prompt_cache_key` unset, `truncation = null` (the field is
omitted so the cached prefix is never silently rewritten on overflow).

For exact GPT-5.6/GPT-6 models, the legacy retention field is omitted; use
`prompt_cache_options.ttl: "30m"` or `"12h"` instead.

See also: [OpenAI Cookbook — Prompt Caching 201](https://cookbook.openai.com/examples/prompt_caching_201).

### `prompt_cache_key` — cache-routing identifier

OpenAI shards Responses API traffic by hashing the first ~256 input tokens. A
stable `prompt_cache_key` keeps a logical conversation pinned to one machine
regardless of small prefix drift, and is the recommended cache signal as of
OpenAI's July 2025 guidance.

| Deployment shape | Recommended key |
| --- | --- |
| Single-user agent loop (typical Amplifier) | conversation/session ID |
| Multi-tenant with shared system prompt | `f"{tenant_id}:{system_prompt_version}"` |
| Low-volume single-session | leave unset; prefix-hash routing is sufficient |

### `prompt_cache_retention` — TTL hint

| Value | Meaning |
| --- | --- |
| `"24h"` | Extended GPU-local KV storage. Provider default. |
| `"in_memory"` | Legacy in-process cache hint. GPT-5.5 replaces it with `"24h"`; exact GPT-5.6/GPT-6 models remove legacy retention and use `prompt_cache_options`. |
| `null` | Field omitted; OpenAI picks the per-model default. |

### `prompt_cache_options` — tool-result boundaries alongside implicit caching

For the five exact GPT-6 IDs, `gpt-5.6`, and the exact GPT-5.6 Sol/Luna/Terra
tiers, the provider adds `prompt_cache_breakpoint: {mode: explicit}` to each eligible function
result. A string output becomes an `input_text` block with identical text;
structured outputs receive the marker on their last string-valued `input_text`
block. Existing markers and non-text blocks are preserved. Instructions, roles,
reasoning and native tool outputs are not rewritten.
Native transport uses the same effective-model boundaries in its compared and counted
request views; provider-returned opaque checkpoint items remain unchanged.

Automatic markers are limited to the standard OpenAI endpoint. Inherited
adapters opt in through their own endpoint/deployment policy; a model name alone
does not establish protocol support. Azure Standard and PTU have different
breakpoint support. Unknown compatible routes keep their existing request shape
and caller-supplied cache settings. The same policy applies to continuations.

These boundaries let a completed tool result remain a reusable prefix when
current observations appended after it change between requests. Fresh
observations stay in the request; no authority or stop checks are removed.
See OpenAI's [prompt caching guide](https://developers.openai.com/api/docs/guides/prompt-caching)
for the supported function-output content blocks and implicit/explicit caching.
The GPT-6 model set is shared with the provider's capability owner so newly
curated tiers cannot silently miss this cache policy. Unrecognized model names
and older models retain their existing caching behavior; this does not infer
support for arbitrary aliases or other API providers.

Implicit caching, cache keys and TTL defaults are unchanged. Configured
`mode: "explicit"` is still removed at mount with a warning, preserving `ttl`:
requests without eligible results may have no boundary, and explicit-only
caching without a boundary disables caching entirely. Per-call explicit
options remain intentional caller overrides. Boundaries permit reuse; they do
not guarantee cache hits after compaction or other prompt changes.

### `extra_request_params`

The documented escape hatch for Responses API parameters this provider does not
model (including `store`). It is a dict, **settings-only** (never a
`ConfigField`), merged into the request params **last** — after every
provider-computed key — so it overrides anything the provider set, deliberately.

**GPT-6 exception:** final compatibility checks run after this merge. Astra always
rejects sampling and log-probability fields. Sol/Luna permit `temperature`,
`top_p`, `top_logprobs`, and `message.output_text.logprobs` only with literal
request-level `reasoning.effort="none"`; top-level `logprobs` remains invalid for
Responses. Unsupported reasoning-effort and cache-TTL values fail before the SDK
call; legacy cache retention is removed.

**Tool-result cache exception:** after the final merge, automatic tool-result
boundaries also apply to caller-supplied `input`, using the effective `model`.
This can change a string output's wire representation to a block list while
preserving its text. Caller-owned objects and existing markers are not mutated.

- **User wins, loudly.** Any provider-computed key it clobbers is named in a
  one-time warning per key per provider instance. You own the consequences: an
  unknown or malformed parameter surfaces as an API 400, not a provider bug.
- **Applies to every request**, including the incomplete-continuation request.
- **The documented way to force `store: true`**:
  `extra_request_params = { store = true }`.
- Round-tripped by app-cli config tooling (see app-cli #286).

```toml
config = { extra_request_params = { store = true, seed = 42 } }
```

### Function-tool strictness

Responses normalizes an omitted function-tool `strict` field to strict mode.
To keep ordinary tool schemas best-effort (including schemas with optional
properties), this provider sends `strict: false` by default. A `ToolSpec`
carrying a boolean `strict` extra preserves that explicit raw Responses API
opt-in/out; the provider does not alter schemas or invent core fields.

## Deferred tool loading (`tool_search.mode`)

**Off by default.** `tool_search.mode: off` (the default, and what you get when
the key is absent) adds no namespace or deferred-loading behavior beyond the
standard current tool conversion, including its deliberate `strict: false`
function-tool default. Native tools remain unchanged. The namespaced branch is
only reachable when the flag is set explicitly.
`tests/test_tool_search_namespaces.py` pins the default `tools` array by value
*and* by sha256 over its serialized bytes.

`tool_search.mode: namespaced` groups the tool roster into namespaces with
`defer_loading: true` and adds `{"type": "tool_search"}`, so the model sees only
namespace names and descriptions up front and pulls in the full definitions when
it needs them. Discovered tools are appended at the **end** of the context
window, which is why this shrinks the pinned head without rewriting it.

```yaml
config:
  tool_search:
    mode: namespaced
    # optional -- defaults to the shipped table
    namespaces:
      - name: files
        description: Read, write, edit, search and list files in the workspace.
        members: [apply_patch, edit_file, glob, grep, read_file, write_file]
      - name: shell
        description: Run shell commands and manage a task checklist.
        members: [bash, todo]
    always_loaded: [bash, todo]
```

Measured on `gpt-5.6-terra` against a 14-tool, 18,458-token head
(`tool_choice: "none"`, so the block cost is exact):

| mode | tool-block tokens | head saving |
|---|---:|---:|
| `off` | 8,677 | — |
| `namespaced` (default hedge) | 1,925 | **6,752 (36.6% of head)** |
| `namespaced`, `always_loaded: []` | 1,133 | 7,544 (40.9%) |

### Things to know before turning it on

- **OpenAI only, by construction.** Everything happens below the `ChatRequest`
  seam. No other provider can observe the feature existing — which matters,
  because editing the tools array is a full cache rebuild on Anthropic.
- **Turning it on costs one cold cache rebuild**, since the tools block changes.
  One-time, not recurring.
- **The model can substitute a visible tool for a deferred one.** Measured 1 in
  20 turns: asked to read a file, the model reached for always-loaded `bash`
  instead of searching for `read_file`. Deferring `bash` too removed it in 10/10
  retries, at the cost of a search round-trip on nearly every session. **This is
  the named, unpriced quality hazard that had this feature reverted once
  (`#83`); it is what `cal`'s Phase 2 exists to measure.**
- **Loading granularity is set by the MODEL's own search arguments, not by a
  server rule** (`cal`, n=13, 0 counter-examples): `{paths:[ns]}` returns the
  whole namespace (6/6), `{paths:[ns], query:term}` returns only matches (7/7).
  Which shape the model emits is prompt-driven and the provider cannot control
  it, so expected loaded tokens is a **band [2,002 , 3,006]**, not a point.
- **`web`, `browser`, `python` and `computer` are reserved** namespace names and
  return HTTP 400. The table validator refuses them at mount.
- **`tool_choice` is forced to `"auto"`** in this mode: forcing a tool the model
  has not discovered yet has no defined behaviour.
- A tool registered **mid-session** rides a developer-role `additional_tools`
  input item at the tail rather than being spliced into the cached tools block.

### Round-tripping the hosted items is not optional

The API returns `tool_search_call` / `tool_search_output` items describing which
tools it loaded. They are captured onto `ChatResponse.metadata` under
`openai:tool_search_items` and replayed verbatim into `input` on the next
request. Drop them and every discovered tool ceases to exist for the model **and**
the cache breaks forward — silently, with no error. Capture and replay are
deliberately **not** gated on `tool_search.mode`, so a resumed session cannot
lose its loaded set because a flag was off in the new process.

## Long context

`enable_long_context` (default off) controls the **reported** context window;
it does not map to an API parameter.

- The threshold is measured on **INPUT tokens only**, at **272,000**.
- The boundary is **strict**: exactly 272,000 is short-context; `> 272,000` is
  long.
- On **gpt-5.6, the exact GPT-6 set, and exact GPT-6.1 Sol/Terra**, exceeding it re-rates the **ENTIRE request** — input, output,
  cached, and cache-write tokens — at long rates. **Whole-request, not
  marginal-on-the-overage.**
- **Models with modeled long rates:** exact GPT-5.4 and Pro, GPT-5.5 and Pro,
  GPT-5.6 tiers/alias, and the five exact GPT-6 IDs. GPT-5.4 Mini instead has a
  400K total window and independent 272K input ceiling; it does not inherit the
  flagship's 1.05M context or long-price policy.
- **What the flag does:** with it off (default), `get_info`/`list_models`
  report the 272K threshold as the context window, so unpinned sessions compact
  against the standard-priced window. With it on, they report the safe input
  budget rather than the native total window: 922,000 for exact GPT-5.6/GPT-6
  models. Model limits and preflight allowances are not live large-input qualification.

The `enable_long_context` ConfigField is derived from the same exact-model
threshold facts used by preflight, including GPT-5.4/5.5 and Pro.

## GPT-6 Astra, Sol, Luna, and GPT-6.1 Sol/Terra

Only the documented exact `gpt-6-astra`, `gpt-6-sol`, `gpt-6-luna`,
`gpt-6.1-sol`, and `gpt-6.1-terra` IDs are supported; this module does not infer
support or pricing for a bare GPT-6/GPT-6.1, unversioned GPT-6 Terra,
unlisted GPT-6.1 siblings, or hypothetical snapshots.
Astra and GPT-6.1 Sol send no default `reasoning.effort`; GPT-6.1 Sol's
API default is `medium`. GPT-6 Sol/Luna and GPT-6.1 Terra also default to `medium`. The configured `"none"` selector remains an
Amplifier omission sentinel, preserving that model default. A caller can instead
send literal API `none` with request-level `reasoning = { effort = "none" }` for
GPT-6 Sol/Luna and GPT-6.1 Terra; it removes encrypted-reasoning includes while retaining the existing
reasoning-summary construction. Per-request `reasoning_effort: "none"` and
provider config `reasoning: {effort: "none"}` also send literal API `none`;
only the top-level provider config `reasoning_effort: "none"` means omission.
`none`, `minimal`, or unknown efforts are rejected for Astra and GPT-6.1 Sol,
while `minimal` or unknown efforts are rejected for GPT-6 Sol/Luna and GPT-6.1 Terra.
Active/default reasoning rejects
`temperature`, `top_p`, `top_logprobs`, and
`include: ["message.output_text.logprobs"]` after `extra_request_params` has
performed its final merge. Top-level Responses `logprobs` is always rejected.

The provider supports `prompt_cache_options.ttl: "30m"` or `"12h"` for the exact
GPT-5.6/GPT-6 IDs; other TTLs are rejected before dispatch.
The legacy `prompt_cache_retention` field is removed from their wire payloads,
including continuation calls. The existing explicit-cache-mode safety
guard remains: requests without eligible tool results may have no breakpoint,
so session-wide explicit mode is dropped rather than disabling caching.
All curated GPT-6 models receive the tool-result boundaries described above,
alongside their existing implicit caching behavior.

### Context and token estimates

The native total context window is 1,050,000 tokens and maximum output is
128,000 tokens. The reported context window is the safe input and
compaction budget: 272,000 by default to avoid long-context pricing, or
922,000 with `enable_long_context: true`. Request preflight computes
`min(total_context - output_reserve, max_input, standard_price_input_cap)`
and subtracts 4,096 safety tokens. The price cap applies only with long context
disabled. Output is not subtracted from the independent input or pricing ceiling
again. With a 128,000 output cap, actual allowances are **267,904 standard /
917,904 long**. The billing
boundary remains strict: exactly 272,000 input tokens uses short pricing;
272,001 re-rates the whole request.

Rates are USD per million tokens in fresh input / cached input / cache writes /
output order. Astra Standard/long rates are `$10 / $1 / $12.50 / $50` and
`$20 / $2 / $25 / $75`; GPT-6 Sol rates are `$2 / $.20 / $2.50 / $10` and
`$4 / $.40 / $5 / $15`; GPT-6.1 Sol rates are `$2 / $.10 / $2.50 / $10` and
`$4 / $.20 / $5 / $15`; Luna rates are `$.10 / $.01 / $.125 / $.50` and
`$.20 / $.02 / $.25 / $.75`. Static Batch and Flex rates are half the
corresponding Standard rates; Fast rates are double. This provider does not
implement Batch transport.

Terra Standard rates, USD per million tokens:

| Input length | Fresh input | Cached input | 30m writes | 12h writes | Output |
| --- | ---: | ---: | ---: | ---: | ---: |
| ≤272,000 | $1 | $0.05 | $1.25 | $2.50 | $5 |
| >272,000 | $2 | $0.10 | $2.50 | $5 | $7.50 |

Modern cache writes use the response's
`input_tokens_details.cache_write_tokens_details.{ttl_30m_tokens,ttl_12h_tokens}`.
The non-overlapping buckets must sum to `cache_write_tokens`. Mixed lifetimes
are priced separately per attempt; missing aggregate cache counts or inconsistent lifetime evidence
makes cost unknown, not an assumed 30m price. Token usage is still reported.

Runtime GPT-6/GPT-6.1 Sol/Terra accounting uses the actual response `service_tier`: `default` is
Standard, `flex` is half, and `priority` or `fast` is double. A Fast request
may return `default` after a downgrade, which is charged at Standard instead.
Missing or unpriced tiers report no cost rather than a fabricated estimate.
Reasoning tokens are already included in output tokens; cache reads and writes
are each subtracted once from gross input. These are token-only estimates:
hosted-tool fees and regional-processing uplifts are excluded.

The optional native adapter now checks the final assembled model against the
shared exact-ID policy. Its host must still opt in, own execution and implement
the lifecycle contract. Ordinary mounting remains HTTP Responses. A host with an
Astra-only installer does not gain Terra steering merely by updating this module.
See [native transport](docs/native-responses.md).

Automatic output-limit continuation preserves ordered eligible canonical output,
including reasoning and assistant phase, instead of reconstructing text. It
refuses outstanding client tool calls rather than fabricating results or dropping
them. Only `incomplete_details.reason="max_output_tokens"` permits continuation;
content filtering and unspecified incompletion do not trigger another generation.
Canonical history retains API output fields, not SDK-local parsing annotations.
Both capture and replay remove `parsed_arguments` from function calls and `parsed`
from output-text blocks. This also makes previously saved parsed output resumable
without rewriting transcripts. Tool arguments, opaque fields and explicit API
nulls remain intact; counting and generation use the same normalized input.
`openai:output_items` replays output only on assistant messages. If a host derives
a different role/content view while retaining that metadata, the provider uses
the supplied role and content through its ordinary conversion path. Metadata
does not turn user input or tool results into assistant output. Hosts that want
native reasoning, phase and item identities replayed must retain the assistant
role; validation of those items and their real tool results remains unchanged.
Hosts needing a strict one-generation boundary should use `auto_continue: false`.
Neither the 922K input ceiling nor optional feature eligibility is a live
large-input or every-host qualification.

### Explicit effort changes and advanced experiments

Hosts can persist an operator-requested reasoning change without rewriting the
original request-level effort:

```python
from amplifier_core import Message
from amplifier_module_provider_openai.configuration_updates import (
    configuration_update_from_response,
)

# Persist response.metadata with its assistant message first.
# Append this carrier before the next user message; keep the original request effort.
update = Message(**configuration_update_from_response(response, "high"))
```

The provider records the actual final-wire baseline, including original omission
(`None`), under `openai:request_configuration`. This is not the API's echoed effort
or an autonomous reasoning policy. Version 1 accepts effort changes only in
standard single-agent mode. Model changes, prefix rewrites, automatic truncation
and automatic compaction are refused. With update history, `compact_context`
uses one explicit Responses `compaction_trigger`, preserves the opaque result and
restates the last explicit effort. It does not fall back to standalone compact or
retry an unknown submission. Original messages remain unchanged. Host selection
and persistence adoption are separate from this provider interface.

The [advanced Responses experiments](examples/openai_advanced/experiment-report.txt)
are **unmounted opt-in examples**, not production provider modes. They exercise
programmatic tools, two-stream multiplexing and hosted Multi-agent with explicit
mock transports. Run `python -m examples.openai_advanced.evaluate` to reproduce
their bounded comparison. The compact aggregation case does not demonstrate a
useful efficiency gain over the existing host programmatic tool. No live
quality, latency, cost or account-availability claim follows from those fixtures.

Terra sources: [model](https://developers.openai.com/api/docs/models/gpt-6.1-terra.md),
[latest-model guide](https://developers.openai.com/api/docs/guides/latest-model.md?model=gpt-6-astra),
[pricing](https://developers.openai.com/api/docs/pricing.md), and
[prompt caching](https://developers.openai.com/api/docs/guides/prompt-caching.md).
Offline SDK checks establish serialization and accounting, not account entitlement
or live model acceptance. SDK 3.29 already carries the required request fields
and preserves the newer cache-write breakdown; no dependency change is required.

## Debugging (`raw`)

Set `raw: true` to include the full, redacted request payload in the
`llm:request` event this provider emits. This is the only debug toggle the
module reads; there is no separate `debug` / `raw_debug` event tier.

```yaml
providers:
  - module: provider-openai
    config:
      raw: true
      default_model: gpt-6.1-sol
```

## Environment Variables

```bash
export OPENAI_API_KEY="your-api-key-here"
```

## Features

### Reasoning Summary Levels

`reasoning_summary` controls the verbosity of reasoning blocks:

- **`auto`** — Model decides appropriate detail level
- **`concise`** — Brief reasoning summaries (faster, fewer tokens)
- **`detailed`** — Verbose reasoning output (default here)

### Tool Calling

The provider detects OpenAI Responses API `function_call` / `tool_call` blocks
automatically, decodes JSON arguments, and returns standard `ToolCall` objects
to Amplifier. No extra configuration is required.

#### Tool-result images

Ordinary function tools may return an ordered list of canonical text and
base64-image or URL-image blocks. The provider sends these directly as `input_text` and
`input_image` items in the matching `function_call_output`; known
non-vision models retain the text and receive an explicit image-omitted notice.

Canonical `Message(role="tool", tool_call_id=..., name=..., content=[...])`
and image-bearing `ToolResultBlock.output` lists (or `{content: [...]}` envelopes)
use that same transport. Image results require one preceding assistant call,
matching identity and one result; ambiguous/orphan/duplicate results fail before
counting or generation. Envelope status/error fields are retained as text.
Saved history is never edited or moved into a fabricated user-image turn.

On the standard OpenAI Responses endpoint, user images (including earlier turns)
and correlated ordinary function images support canonical base64 sources and
HTTP(S) URL sources. URLs are forwarded, **never downloaded locally**.
The existing exact capability catalog and named legacy image models qualify
image input; unknown model IDs do not inherit the optimistic capability default.
Custom endpoints and Azure deployment subclasses remain unqualified here, not
declared universally text-only. Unqualified source/model/endpoint slots and
generic assistant/system/developer images become explicit same-slot unavailable
text, retaining surrounding text and allowing later plain followups. Native
computer, compacted windows and authoritative `openai:output_items` replay keep
their separate existing validation and transport.

The native counter still sees the final projected input; media is not estimated
as base64 text. Opt-in raw request/response hooks and native diagnostic traces
receive separate image-omitted copies **before their first subscriber**.
Exact submitted URL/base64 echoes are also removed from diagnostic copies and
public error chains, without redacting SDK payloads or saved replay state.
Transformed/truncated media hidden in arbitrary prose is not a promised
redaction boundary. No account entitlement or live visual-understanding result
is implied by these offline transport contracts.

Official transport references:
[image inputs](https://developers.openai.com/api/docs/guides/images-vision.md),
[function result formatting](https://developers.openai.com/api/docs/guides/function-calling.md),
and [Responses create schema](https://developers.openai.com/api/reference/resources/responses/methods/create.md).
Diagnostic-copy/echo-removal design credits the separately owned, retained
[draft #149](https://github.com/microsoft/amplifier-module-provider-openai/pull/149)
(Brian Krabach); this narrow change does not adopt its prepared-media protocol,
lifetime registry or authentication migration. Existing direct function-image
transport predates that draft ([#93](https://github.com/microsoft/amplifier-module-provider-openai/pull/93)).

#### Optional request-indexed Foundation media route (source candidate)

The synchronous, read-only provider method
`get_media_request_support_for_request(*, request, model, request_options=None)`
returns exactly `{v: 2, positions: [{message_index, role}], mime_types: [...]}`.
Positions describe the actual post-overlay **prehydration** Core request. User
slots and unambiguously correlated ordinary tool-result slots can qualify
without opening assets or constructing an SDK client. This route requires the
base provider, the canonical OpenAI Responses endpoint, and a selected model
known to support vision that matches the effective model (explicit option,
then request, then provider default). Opaque/native or input/transport
overrides and unknown routes return empty positions.

The indexed route advertises PNG, JPEG, and WebP. OpenAI also documents support
for non-animated GIF, but these facts cannot distinguish it from animated GIF
without inspecting bytes. OpenAI documents up to 512 MB total payload and
1,500 images per request; these are API-wide bounds, not per-asset or
model-specific limits inferred by the classifier.
This is implementation support, not account entitlement or host acceptance.

Requests carrying message metadata `experimental.media.v1` require the **current
actual** coordinator capability of that name. At every physical count and
generation transmission, the provider requires
`cap.validate(exact_private_request, purpose="provider-count" | "provider-send",
request_options=effective_options)` to return a synchronous dict with
`result.get("valid") is True`, with `enabled is True` and unchanged capability and
coordinator identity. No Foundation import or hydration is performed here.
Copied/unregistered/released/mutated requests fail payload-free.

A request-local binding holds the same legitimately initialized SDK connection
across cold counting and generation, including account/project/organization,
endpoint, client, configuration, options and finalized request fingerprints.
The native counter receives an explicit per-attempt callback after backoff.
A provider-owned short-lived SDK/HTTP adapter checks the actual immutable wire
body and auth/endpoint **after SDK preparation and awaited HTTP request hooks**,
before delegating to the original HTTP client's transport/pools. Shared SDK and
HTTP clients are not patched; SDK automatic retries/redirects are disabled for
these guarded transmissions. Provider retries still require a fresh count and
current validation. Dynamic/custom auth or unsupported client implementations
refuse rather than invent a late-binding guarantee.

Marked native-count unavailability is a refusal, not a text-byte media estimate.
Count failures retain their existing typed failure contract. Marked transformed
continuations and native compaction require a fresh host projection/fit and are
not silently sent under the old witness. Unmarked ordinary requests retain
their existing transport/retry contract. Inline-only traffic without the message
carrier is not claimed to have issuer registration.

The finite real-Foundation check is explicitly invoked as
`python -m pytest tests/experiments/media_request_foundation_contract.py`
after installing the independently selected Foundation media wheel in the owned
test environment; it has no source-path fallback or synthetic registration.
The ordinary provider package does not depend on Foundation. Host assembly,
installed-graph qualification and any publication remain separate.

#### Neutral computer-use v1

A neutral-enabled executor can carry provider-independent intent in the existing
`ToolSpec` extras transport. `ToolSpec.name` is its actual local alias and
`ToolSpec.parameters` is its canonical, flat action schema:

```python
native_tool_spec = {
    "type": "function",
    "computer_use": {
        "version": 1,
        "operations": ["screenshot", "mouse_move", "left_click", "key"],
        "image_space": {"width": 1280, "height": 720, "unit": "pixel"},
        "unavailable_operations": {},
    },
}
```

Dimensions must be real cached screenshot facts, not guessed display sizes.
Compilation happens after effective model, endpoint, and request overrides,
including SDK `extra_body`, are finalized. Intent and provider-local diagnostics
never go into the SDK payload. Ordinary tools named `computer` or `screenshot`
without intent remain ordinary functions.

Saved assistant output retains the original call type when the available tools
change. An ordinary `function_call` named `computer` keeps its actual function
result even after that tool is removed; its name and arguments do not turn it
into a native computer call. Missing results still reject the request.

The evidenced native subset is screenshot, mouse movement, left/right/middle
click, double-click, typing, and supported single-key chords. Coordinates remain
screenshot pixels. A native call becomes one ordered canonical batch:
`{"version": 1, "actions": [...], "capture_after": true}`, bound to the local
alias. Keys retain a single press (`repeat: 1`); pointer modifiers, unknown key
tokens, multiple ordinary keys, unknown buttons and disabled actions are refused,
never silently discarded.

Unsupported models/endpoints, unknown image dimensions, multiple ordinary
attachments, or declared operations outside that subset use the supplied ordinary
function schema. Scroll distances, drag paths and vendor wait timing have no
verified lossless native conversion here; their ordinary canonical interface
remains available. Explicit native-required choices fail instead of being relaxed.
Malformed, conflicting or nested intent is refused before SDK dispatch.

Neutral replay uses JSON-safe `openai:computer_calls` response/message metadata
and `openai:computer_use` block metadata. Both copies must agree with the canonical
call and original vendor actions. Duplicate identities cannot authorize another
execution, including after historical failure projection. Count, complete,
stream, safe output-limit continuation, and the optional native adapter use the same
binding/projection. Incomplete tool batches are not internally replayed.

Successful native observations are retained once in returned
`openai:computer_images` metadata, including on terminal assistant replies. Each
record binds the original call/actions, full validated PNG, its SHA-256 digest,
and accompanying reference text. Counts may read these records but never publish
them. Later requests reconstruct only a derived wire result for a surviving
original call and unique result whose pixels/references agree. Only the generic
recency hook's exact superseded-screenshot text transformation permits recovery
of omitted pixels; arbitrary text, files, errors, missing calls/results, conflicting
records, or lost carriers fail closed. No paths are reopened, actions replayed,
or compacted calls resurrected.

The aggregate serialized persisted-plus-new observation records are limited to
64MiB before dispatch, with unchanged per-image limits and explicit overflow
refusal (no silent eviction). Screenshot bytes now live longer in serialized
context/transcripts: this is an intentional provider-replay privacy trade-off,
not a generic tool-retention increase or new external vendor storage.
Provider restart can replay public history; removal of required records/pixels
cannot. Digests prove consistency, not cryptographic trust or resistance to
wholesale internally consistent forged transcripts.

Neutral native results require one full final PNG with validated pixel rows.
Other formats retain ordinary/legacy image handling, but are explicitly refused
as neutral native final observations until their pixel integrity can be checked.
Accompanying text
and provenance are retained as untrusted reference data; errors, multiple images,
missing pixels, and image-space mismatches cannot become success screenshots.
Providers never open screenshot paths or recapture images. Generic tool hooks
own byte projection, and the executor owns final capture, physical-coordinate
mapping, approvals, cancellation, read-only and halt guards. Nonempty vendor
safety requirements are refused because this adapter has no enforced approval
path for them; it never manufactures acknowledgement.

Legacy `{"type": "computer"}` declarations and vendor-action inputs retain their
old installed-tool conversion. They do not receive the new batch interface.
Neutral v1 requires an executor implementing that batch contract. Offline SDK/Core
tests do not establish live vendor, desktop/platform or combined installed-session
acceptance; those require separate qualification.

### Incomplete Response Auto-Continuation

When OpenAI returns `status: "incomplete"` (e.g. `max_output_tokens` reached),
the provider automatically continues generation until the response is complete
(up to `MAX_CONTINUATION_ATTEMPTS`, default 5), then returns a single merged
`ChatResponse`.

The continuation is **input-based and stateless**: the accumulated output so
far is appended to the request's own input array (as an `incomplete`-stamped
assistant message) and re-sent — there is no `previous_response_id`. Each
continuation carries the same inherited params as the primary request,
including `extra_request_params`.

Each continuation emits a `provider:incomplete_continuation` event.

> **Known limitation (pre-existing, unchanged):** `_build_continuation_input`
> carries forward only accumulated `output_text` — reasoning items and
> tool/function calls from the truncated output are not replayed into the
> continuation. The mid-`function_call` truncation case is handled earlier and
> more aggressively by the truncation-retry policy (discard + retry once at the
> model's max output budget).

### Reasoning State Preservation

The provider preserves reasoning state across conversation **steps** (each API
call within a turn, e.g. a tool loop) via **explicit, inline reasoning
re-insertion** — the only mechanism, since the provider is stateless-only.

1. **Requests encrypted content** — every reasoning-capable request includes
   `include=["reasoning.encrypted_content"]` (unconditional — live measurement
   found it cache-neutral).
2. **Stores complete reasoning state** — encrypted content and reasoning id are
   stored in `ThinkingBlock.content`.
3. **Re-inserts reasoning items** — reasoning blocks are converted back to
   OpenAI top-level `reasoning` items on subsequent requests, bounded by
   `reasoning_replay_scope`.

**`ThinkingBlock.content` encoding**: reasoning state is stored as a
single-element list containing a named dict —
`content: [{"encrypted_content": ..., "id": "rs_*", "summary": ...}]`. A named
dict survives Amplifier's transcript sanitizer (which drops `None` values)
without losing the *meaning* of what remains. The provider still reads two
legacy on-disk shapes (a 2-element positional list, and a 1-element collapsed
list detected by the `rs_*` id prefix); a legacy 1-element block whose id
cannot be paired with ciphertext is unrecoverable and is dropped with a warning.

### Context overflow

The provider is stateless: the request's `input` already carries the full local
transcript, so there is nothing a retry could shrink. A `context_length_exceeded`
400 (or the equivalent streaming error) raises `ContextLengthError`
**immediately** — no retry. Compaction is the context manager's job, driven by
its own token threshold at request-build time.

Before each SDK dispatch, the provider also applies a local, serialized-payload
estimate. A fresh provider starts conservatively at one estimated token per UTF-8
payload byte, so an initial long request or resumed session can have less usable
capacity than a provider with matched response usage. Successful Responses API
usage calibrates a model-local byte rate; it does not retain prompts and does not
turn the bootstrap estimate into a permanent high-water limit. This is an
operational guard, not an authoritative native-token tokenizer or a guarantee of
the service's context limit.

`request_budget` returns a concrete budget while that estimate is within its
allowance. For an uncalibrated model whose serialized-byte bootstrap exceeds the
allowance, it returns `None`: the local estimate cannot establish either a fit or
an overflow. A compatible context-management loop must accept `None`, and a
producer must be released only after its consumer has accepted that result. The
provider validates the final payload, then sends that cold request for
authoritative API validation and warns once per model. The API can still reject
the actual request for context overflow; this behavior never discards protected
input to make the request fit.

The byte estimate applies only to text payloads. Typed image/file content and
computer screenshots require the native count below: encoded bytes, URLs, and
file identifiers cannot establish their model token cost. If the counting
capability is unavailable, their preflight budget is `None` and the unchanged
request is sent for API validation, with a scalar-only warning once per model.
A failed native count instead raises `TokenCountError` after the bounded
count-only policy below; it does not fall back or dispatch generation. Model,
output-reservation, and serialization checks still apply. Multimodal response
usage remains in actual usage accounting but never calibrates the text byte
estimate. Data URLs or image-shaped JSON inside ordinary text, tool arguments,
or tool schemas remain subject to the text guard.

### Exact-model window evidence in request budgets

Both counted and legacy `request_budget` decisions may add
`context_window_tokens`: a positive integer containing the effective wire model's
documented **full context window**. It comes from the same exact-ID capability
registry used by request fitting, after normal model selection and final request
overrides. It is not the mounted default model's `get_info()` value, an inferred
family value, an input allowance, an output reservation, a safety margin, a
pricing threshold, or the context manager's compaction target.

For example, a selected `gpt-6-astra` reports `1_050_000`, independently of a
standard/long input allowance of `267_904`/`917_904`. Changing the request's
output reservation or `enable_long_context` does not change that model fact.
The existing budget fields and fitting policy are unchanged.

This optional evidence is emitted only for an OpenAI provider (including its
native transport wrapper) on its effective standard OpenAI endpoint and a model with an exact registry entry
(including documented aliases such as `gpt-5.6`). Unknown IDs, historical
snapshot/family guesses, custom endpoints and non-OpenAI providers omit it; absence is
unknown, never zero or a default-model substitution. A `None` budget remains
`None`, and counting failures still raise. No count, catalog or generation call
is added to obtain this metadata.

For an unfolded SDK `extra_body`, evidence is also omitted if its `model`
differs from the assembled model, is not a string, or the overlay is not an
object. An object with no `model`, or the same exact model string, does not
suppress evidence. Native paths that already fold the overlay into their budget
parameters report the known window of that folded model; fallback paths with an
unfolded conflicting overlay omit it. This metadata check does not alter the
existing fitting identity, overlay precedence, wire payload, or error behavior.

The return remains an extensible dictionary; no Core protocol change or new
dependency is required. Consumers may ignore the field. Consumers displaying it
must associate the decision with the exact request/options through their existing
budget-attribution boundary. This field does not prove that association, add
permission to execute, or guarantee live account entitlement.

### Native Responses input counts

For a direct `OpenAIProvider` on the effective standard
`https://api.openai.com/v1` route, `request_budget` uses the SDK's
`responses.input_tokens.count` operation for a native input measurement. Its
result is reported as:

```python
measurement = {
    "kind": "provider_count",
    "source": "official.operation",
    "input_tokens": C,
}
```

`C` is input-only. It is compared with the provider's input allowance, which
already reserves the selected output cap and the safety reserve; neither is
subtracted from `C`. The counter receives the finalized countable Responses
projection: model, instructions, input/history (including native replay), tools,
tool choice, parallel-tool setting, reasoning, text format, and truncation.
Create-only response settings are not sent to the counter.

The `request_budget:provider_count` capability means that `request_budget`
returns an awaitable native decision. Consumers of that capability must await
the result and distinguish unavailable measurement (`None`, including an
unprojectable finalized payload) from a failed operation (`TokenCountError`,
including a malformed count response). A failed operation never becomes a local
estimate or permission to generate. The instance capability remains advertised
in those cases.

Native counting is unavailable when the installed SDK lacks the stable helper,
its version is missing, malformed, unsupported, or pre-release, or the
provider is a subclass/custom/Azure/proxy route. Those legacy unsupported
routes retain their established synchronous estimate-based `dict` or `None`
`request_budget` result; they do not advertise
`request_budget:provider_count`.

Ordinary native counting makes at most **three count-only attempts**, with a
**30-second timeout per attempt** and SDK retries disabled. Timeouts, connection
failures, HTTP 408, transient rate limits (429), and service failures (5xx) retry
with one- then two-second backoff. Supported numeric `Retry-After` seconds or
`retry-after-ms` delays of at most ten seconds are honored without shortening
that backoff. Longer, negative, nonfinite, malformed, or date-form delays end
the operation rather than retrying early. Authentication, permission, invalid
requests/responses, and exhausted billing/quota errors stop after one attempt.
The bounded single-attempt completion mode above remains an exception: one native
count, no retries, under its separately admitted timeout contract.

The final `TokenCountError.retryable` is deliberately `False`: the count policy
has finished, so an outer generation retry must not replay generation or multiply
the count budget. Its sanitized `count_failure.retryable` describes whether the
underlying failure category is transient, not permission for another outer retry.
A later, separately requested operation can still succeed.

Mount contributes `provider:token_count_failed` through `observability.events`
under `provider-openai` so observability collectors can discover and persist it.
Each terminal count failure awaits one such event, carrying only `provider`,
`operation: "responses.input_tokens.count"`, a copy of the sanitized `count_failure`,
and `outer_retryable`. The diagnostic contains `category`, inner `retryable`,
`attempts`, and optional `httpStatus` and validated `requestId`. It contains no
model, prompt, request parameters, headers, request/response bodies, SDK exception,
or traceback. Transient failures that recover emit no terminal event. Missing
observers or ordinary observer failures do not replace the count error;
cancellation still propagates.

There is no count cache. A Context/Loop measured preflight starts one logical
count operation for its frozen candidate. Separately, generation takes one final
pre-event count for its first SDK create/stream dispatch and refreshes that count
immediately before every provider-managed physical retry. When all counts succeed,
a Context/Loop flow with `N` generation attempts makes `N + 1` logical count
operations; direct generation makes `N`. These equal physical count requests only
when each count succeeds on its first attempt. Count retries add physical count
requests; a terminal count failure prevents the next generation dispatch.
Preflight does not mutate provider state or emit completion events. A successful
final count overrides a stale serialized-byte calibration; an over-allowance count
blocks generation before its SDK create/stream request.

### Metadata Keys

The provider populates `ChatResponse.metadata` with OpenAI-specific state:

| Key | Type | Description |
| --- | --- | --- |
| `openai:response_id` | `str` | Response id (captured for support/debug correlation; never read back into a later request). |
| `openai:status` | `str` | `"completed"` or `"incomplete"`. |
| `openai:incomplete_reason` | `str` | `"max_output_tokens"` or `"content_filter"`. |
| `openai:reasoning_items` | `list[str]` | Reasoning item ids (`rs_*`) for state preservation. |
| `openai:continuation_count` | `int` | Number of auto-continuations performed (if > 0). |
| `openai:output_items` | `list[dict]` | Ordered canonical output, including original IDs, phase, namespaces and opaque reasoning. Preserve it with the assistant message; real matching client tool results remain required. |
| `openai:request_configuration` | `dict` | Narrow final-wire model/effort baseline for explicit configuration updates; `request_effort: null` means omitted. |
| `openai:tool_search_items` | `list[dict]` | Hosted `tool_search_call` / `tool_search_output` items, replayed verbatim into `input` on the next request. Dropping them makes every discovered tool cease to exist for the model **and** breaks the cache forward. |

All keys use the `openai:` prefix to prevent collisions with other providers.

### Graceful Error Recovery

Canonical `openai:output_items` history requires a unique following real result
for each client tool call. Missing or mismatched results fail before dispatch;
the provider does not fabricate evidence or resurrect a failed computer action.

For older history without canonical output metadata, if tool results are missing (context-management bugs,
parsing errors, state corruption), the provider detects the unpaired tool calls
and injects synthetic `[SYSTEM ERROR: Tool result missing]` results so the API
accepts the request and the session continues, rather than crashing.

Repairs emit a `provider:tool_sequence_repaired` event carrying `provider`,
`repair_count`, and `repairs` (a list of `{tool_call_id, tool_name}`), with
`repair_site: "message_level"`. `repair_count` counts synthesized results and
always equals `len(repairs)`. A wire-level backstop in `_convert_messages`
provides the same protection at the request-format boundary for the full
`_PAIRED_OUTPUT_ITEM_TYPES` vocabulary (function / apply_patch / computer
outputs).

## Dependencies

- `amplifier-core>=1.0.0`
- `openai>=3.29.0`

## Contributing

> [!NOTE]
> This project is not currently accepting external contributions, but we're actively working toward opening this up. We value community input and look forward to collaborating in the future. For now, feel free to fork and experiment!

Most contributions require you to agree to a
Contributor License Agreement (CLA) declaring that you have the right to, and actually do, grant us
the rights to use your contribution. For details, visit [Contributor License Agreements](https://cla.opensource.microsoft.com).

When you submit a pull request, a CLA bot will automatically determine whether you need to provide
a CLA and decorate the PR appropriately (e.g., status check, comment). Simply follow the instructions
provided by the bot. You will only need to do this once across all repos using our CLA.

This project has adopted the [Microsoft Open Source Code of Conduct](https://opensource.microsoft.com/codeofconduct/).
For more information see the [Code of Conduct FAQ](https://opensource.microsoft.com/codeofconduct/faq/) or
contact [opencode@microsoft.com](mailto:opencode@microsoft.com) with any additional questions or comments.

## Trademarks

This project may contain trademarks or logos for projects, products, or services. Authorized use of Microsoft
trademarks or logos is subject to and must follow
[Microsoft's Trademark & Brand Guidelines](https://www.microsoft.com/legal/intellectualproperty/trademarks/usage/general).
Use of Microsoft trademarks or logos in modified versions of this project must not cause confusion or imply Microsoft sponsorship.

### Optional provider-owned native transport

Hosts can opt into the `native` extra and the session-local
`NativeResponsesProvider` adapter for supported Responses WebSocket steering and
explicit opaque compaction. Ordinary provider mounting remains unchanged.
See [native transport contract and limits](docs/native-responses.md).

### Continuing after a native computer screenshot failure

A failed computer result remains a non-retryable local protocol error in its current turn (`computer_result_not_image`). After a later non-ephemeral user message, the provider builds a request-only projection: the failed native call/result pair becomes bounded, explicitly untrusted textual evidence carrying the original call identity, result kind and digest. Canonical messages are unchanged. Valid screenshot pairs and unrelated tools remain intact.

This allows a user to discuss the failure without manufacturing a screenshot or replaying the prior action. It does not grant approval, resume a computer tool, clear a durable tool/provider halt, or rewrite the original result. Hosts must mark injected reminders/observations ephemeral; they are not new user input. The native transport uses the normalized view to start a new lineage once, retaining its existing refusal to move pending steering into a rewritten context. Real user instructions still require ordinary tool authority and any separate safety-halt resolution.

### Multiple attachments with the computer tool available

OpenAI rejects multiple ordinary image inputs when its native `computer` tool
is advertised. For these requests, the provider uses the mounted computer
tool's existing function schema. Every attachment remains an image. Completed
computer action/result pairs are represented as function pairs carrying the same
call IDs, action batches, and screenshot bytes; saved messages are unchanged.
New function calls still use the same mounted executor and its safety checks.

The choice is applied before budgeting and dispatch, including host request
extras. Native WebSocket conversations start one new lineage when changing
computer transport, preserving saved history and outstanding job identities.
Pending steering cannot cross that boundary. Single-image and screenshot-only
native requests keep their existing format.

The provider does not rewrite native compaction windows containing computer
items, invent a function schema for a bare native declaration, reinterpret
unfinished/ambiguous pairs, or clear pending safety checks. Such requests fail
before dispatch with `computer_multi_image_incompatible`, preserving their
originals. Explicit caller-forced native tool choices are also retained as a
constraint. No automatic retry, image omission, or action replay is performed.

### Standalone compaction for the ordinary Responses provider

The ordinary `OpenAIProvider` now exposes optional host capabilities:
`supports_native_compaction()`, `validate_compacted_context(message)`, and
`compact_context(request)`. This is distinct from the separate WebSocket adapter.
The runtime dependency requires OpenAI SDK 2.9.0 or later, which exposes
`responses.compact`. An older retained SDK previously made native compaction
unavailable despite an up-to-date provider module. The official OpenAI endpoint
and an SDK exposing `responses.compact` are required;
compatible proxies do not inherit that claim.

The host must persist the returned `message` as derived state alongside its
original transcript. Its metadata contains the **entire canonical output window**,
including retained items before/after encrypted state. Continuation expands that
window unchanged, validates the model identity, and does not fabricate tool
results inside it. Count and fit the complete assembled window via
`request_budget`; the short carrier label is not its token count. A missing or
invalid carrier must rebuild from original history, not continue with the label.

GPT-6.3 Astra's same-model checkpoints require a current-connection binding.
No GPT-6.3 cross-model compacted-window handoff is qualified: rebuild from
original history rather than relabelling another model's opaque checkpoint.

A GPT-6.1 Sol checkpoint bound to the current OpenAI connection can continue
directly on GPT-6.2 Sol. Older checkpoints lack a connection binding. For this
upgrade, the adapter can renew the saved window once on GPT-6.1 Sol using the
original provider instance. OpenAI receives the complete checkpoint window for
renewal. The host then measures the renewed window and recent messages on
GPT-6.2 Sol. A checkpoint bound to another connection is ineligible.

`compact_context` counts input before dispatch, never executes tools, and returns
normalized usage with separate cache-write/read buckets. Native compact cost is
left unavailable when the response does not report it. Canonical SDK output uses
`exclude_unset=True` so SDK-invented defaults do not become invalid input fields.
See the [OpenAI compaction contract](https://developers.openai.com/api/docs/guides/compaction).

### Bounded output without a completion deadline

`auto_continue` defaults to `true`, preserving normal continuation of responses
that reach the output limit. It is settings-only and is not prompted by the
configuration wizard. Set `auto_continue: false` manually in provider
configuration or pass
`request_options={"auto_continue": False}` to `complete()` for a bounded output
operation. The per-call option takes precedence and never changes the mounted
provider. The option is consumed locally and is not sent to the API. An incomplete
response retains its partial content and usage, reports `finish_reason="length"`,
and is not retried with a larger output budget. Consumers must not treat that
partial response as a complete summary. The provider advertises this optional
contract as `completion:auto_continue:v1`. This option does not impose a time limit
or control input truncation (the separate `truncation` setting).
