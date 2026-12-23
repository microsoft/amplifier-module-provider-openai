"""Provider-local model selectors; no credentials, transport, or Core changes."""

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from fnmatch import fnmatchcase

# Recommendation policy only, never a capability alias or inference rewrite.
# Hide an old exact ID only when its exact successor survives the selector.
MODEL_SUPERSESSION = {
    "gpt-6-astra": "gpt-6.2-astra",
    "gpt-6-sol": "gpt-6.2-sol",
    "gpt-6.1-sol": "gpt-6.2-sol",
}

_GLOB_META = ("*", "?", "[")
_DATE_RE = re.compile(r"-(\d{4})-(\d{2})-(\d{2})$")
_PRERELEASE_RE = re.compile(r"(?:^|-)(?:preview|alpha|beta|exp)(?:$|-)")
_GPT_VERSION_RE = re.compile(
    r"^(?:gpt|chatgpt)-(\d+)(?:\.(\d+))?(?:\.(\d+))?(?:[a-z]?)(?:-|$)"
)
_O_SERIES_VERSION_RE = re.compile(r"^o(\d+)(?:\.(\d+))?(?:\.(\d+))?(?:-|$)")
_GENERIC_VERSION_RE = re.compile(r"(?:^|-)(\d+)(?:\.(\d+))?(?:\.(\d+))?(?:-|$)")
_NON_CHAT_TOKENS = frozenset(
    {
        "audio",
        "realtime",
        "image",
        "tts",
        "transcribe",
        "search",
        "embedding",
        "moderation",
        "whisper",
        "sora",
        "instruct",
        "davinci",
        "babbage",
    }
)
_NON_CHAT_PHRASE_RE = re.compile(
    r"(?:^|[-_/:])(?:dall-e|omni-moderation)(?:$|[-_/:])"
)


def is_model_pattern(model_id: str) -> bool:
    """Return True when ``model_id`` contains glob wildcard characters."""
    return isinstance(model_id, str) and any(ch in model_id for ch in _GLOB_META)


def is_non_chat_model(model_id: str) -> bool:
    """Return True for non-chat, media, or specialized OpenAI model variants."""
    if not isinstance(model_id, str) or not model_id:
        return False
    lowered = model_id.casefold()
    if _NON_CHAT_PHRASE_RE.search(lowered):
        return True
    tokens = re.split(r"[-_/:]+", lowered)
    return any(
        token in _NON_CHAT_TOKENS or token.startswith(("davinci", "babbage"))
        for token in tokens
    )


def split_snapshot(model_id: str) -> tuple[str, str]:
    """Separate a real ISO calendar date suffix (-YYYY-MM-DD), never a version."""
    match = _DATE_RE.search(model_id)
    if match is None:
        return model_id, ""
    year, month, day = (int(part) for part in match.groups())
    try:
        date(year, month, day)
    except ValueError:
        return model_id, ""
    return model_id[: match.start()], f"{year:04d}{month:02d}{day:02d}"


def is_prerelease_model(model_id: str) -> bool:
    """Return True when ``model_id`` carries a preview/alpha/beta/exp marker."""
    return bool(_PRERELEASE_RE.search(model_id.casefold()))


def parse_model_version(model_id: str) -> tuple[int, int, int]:
    """Extract numeric ``(major, minor, patch)`` version from a model ID."""
    lowered = model_id.casefold()
    for regex in (_GPT_VERSION_RE, _O_SERIES_VERSION_RE, _GENERIC_VERSION_RE):
        match = regex.search(lowered)
        if match is not None:
            return (
                int(match.group(1)),
                int(match.group(2)) if match.group(2) else 0,
                int(match.group(3)) if match.group(3) else 0,
            )
    return (0, 0, 0)


def _pattern_match_rank(model_id: str) -> tuple:
    """Deterministic ranking key for glob pattern matches.

    Prefers:
      1. stable releases over preview/alpha/beta/exp prereleases
      2. highest numeric (major, minor, patch) version
      3. undated base alias over dated snapshot (-YYYY-MM-DD)
      4. highest calendar snapshot date
      5. shorter canonical ID, then lexicographic ID for deterministic tie-breaking
    """
    lowered = model_id.casefold()
    base, snapshot = split_snapshot(lowered)
    prerelease = is_prerelease_model(base)
    version = parse_model_version(base)
    return (
        not prerelease,
        version,
        not bool(snapshot),
        snapshot,
        -len(model_id),
        model_id,
    )


def resolve_model_pattern(
    pattern: str,
    available_models: Sequence[str],
    *,
    filter_non_chat: bool = True,
    allow_exact_literal: bool = False,
) -> str | None:
    """Select the highest-ranked concrete chat model ID matching glob ``pattern``."""
    if not isinstance(pattern, str) or not pattern:
        return None
    if allow_exact_literal:
        for candidate in available_models:
            if isinstance(candidate, str) and candidate == pattern:
                return candidate
    pattern_lower = pattern.casefold()
    matches = [
        candidate
        for candidate in available_models
        if isinstance(candidate, str)
        and candidate
        and (allow_exact_literal or not is_model_pattern(candidate))
        and (not filter_non_chat or not is_non_chat_model(candidate))
        and fnmatchcase(candidate.casefold(), pattern_lower)
    ]
    if not matches:
        return None
    return max(matches, key=_pattern_match_rank)


@dataclass(frozen=True)
class ModelFilters:
    """An immutable snapshot, never a reference to caller-owned lists."""

    include: tuple[str, ...] = ("*",)
    exclude: tuple[str, ...] = ()
    hide_dated: bool = False
    hide_shutdown: bool = False

    @classmethod
    def parse(cls, value: Mapping[str, object]) -> "ModelFilters":
        if not isinstance(value, Mapping):
            raise TypeError("model filters must be a mapping")
        if set(value) - {"include", "exclude", "hide_dated", "hide_shutdown"}:
            raise ValueError("unknown model filter key")

        def patterns(key: str, default: tuple[str, ...]) -> tuple[str, ...]:
            raw = value.get(key, default)
            if not isinstance(raw, (list, tuple)) or any(
                not isinstance(pattern, str) or not pattern.strip()
                for pattern in raw
            ):
                raise ValueError(f"model filters {key} must be a list of nonblank strings")
            return tuple(raw)

        hide_dated = value.get("hide_dated", False)
        if not isinstance(hide_dated, bool):
            raise TypeError("model filters hide_dated must be a boolean")
        hide_shutdown = value.get("hide_shutdown", False)
        if not isinstance(hide_shutdown, bool):
            raise TypeError("model filters hide_shutdown must be a boolean")
        return cls(
            patterns("include", ("*",)), patterns("exclude", ()),
            hide_dated, hide_shutdown,
        )

    def select(self, ids: list[str]) -> list[str]:
        selected = {
            model_id
            for model_id in ids
            if any(fnmatchcase(model_id.casefold(), pattern.casefold()) for pattern in self.include)
            and not any(fnmatchcase(model_id.casefold(), pattern.casefold()) for pattern in self.exclude)
        }
        if self.hide_dated:
            selected = {
                model_id
                for model_id in selected
                if not (
                    (match := re.search(r"-\d{4}-\d{2}-\d{2}$", model_id))
                    and model_id[: match.start()] in selected
                )
            }
        return sorted(selected)

    def as_dict(self) -> dict:
        return {
            "include": list(self.include),
            "exclude": list(self.exclude),
            "hide_dated": self.hide_dated,
            "hide_shutdown": self.hide_shutdown,
        }


def selector_schema() -> dict:
    """Return a fresh schema, so capability inspection cannot change policy."""
    return {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "include": {
                "type": "array",
                "items": {"type": "string", "minLength": 1},
                "default": ["*"],
                "description": "Case-insensitive, OS-independent fnmatch patterns; [] includes none.",
            },
            "exclude": {
                "type": "array",
                "items": {"type": "string", "minLength": 1},
                "default": [],
                "description": "Case-insensitive, OS-independent fnmatch patterns; exclusion wins.",
            },
            "hide_dated": {
                "type": "boolean",
                "default": False,
                "description": "Hide YYYY-MM-DD suffixes only when the selected undated alias exists.",
            },
            "hide_shutdown": {
                "type": "boolean",
                "default": False,
                "description": "Hide known shutdowns on direct OpenAI only; gateways and deployments are unaffected.",
            },
        },
    }


def _positive_int(value: object) -> int | None:
    return value if type(value) is int and value > 0 else None


def extract_endpoint_model_metadata(row: Mapping[str, object]) -> dict[str, object]:
    """Extract explicit endpoint-reported limits and capabilities without guessing."""
    meta = row.get("meta")
    meta_map = meta if isinstance(meta, Mapping) else {}
    top_provider = row.get("top_provider")
    top_map = top_provider if isinstance(top_provider, Mapping) else {}
    architecture = row.get("architecture")
    arch_map = architecture if isinstance(architecture, Mapping) else {}

    context_window = (
        _positive_int(row.get("context_window"))
        or _positive_int(row.get("context_length"))
        or _positive_int(row.get("max_context_length"))
        or _positive_int(row.get("max_model_len"))
        or _positive_int(meta_map.get("n_ctx"))
        or 0
    )
    max_output_tokens = (
        _positive_int(row.get("max_output_tokens"))
        or _positive_int(row.get("max_completion_tokens"))
        or _positive_int(top_map.get("max_completion_tokens"))
        or 0
    )

    capabilities: list[str] = []
    input_modalities = arch_map.get("input_modalities")
    if isinstance(input_modalities, (list, tuple)) and any(
        isinstance(m, str) and m.lower() == "image" for m in input_modalities
    ):
        capabilities.append("vision")

    raw_caps = row.get("capabilities")
    if isinstance(raw_caps, Mapping):
        if raw_caps.get("vision") is True and "vision" not in capabilities:
            capabilities.append("vision")
        if raw_caps.get("reasoning") is True and "reasoning" not in capabilities:
            capabilities.append("reasoning")
        if raw_caps.get("tools") is True and "tools" not in capabilities:
            capabilities.append("tools")
    elif isinstance(raw_caps, (list, tuple)):
        lowered = {c.lower() for c in raw_caps if isinstance(c, str)}
        if lowered & {"vision", "multimodal"} and "vision" not in capabilities:
            capabilities.append("vision")
        if lowered & {"reasoning", "thinking"} and "reasoning" not in capabilities:
            capabilities.append("reasoning")
        if (
            lowered & {"tools", "tool_use", "function_calling"}
            and "tools" not in capabilities
        ):
            capabilities.append("tools")

    return {
        "context_window": context_window,
        "max_output_tokens": max_output_tokens,
        "capabilities": capabilities,
    }