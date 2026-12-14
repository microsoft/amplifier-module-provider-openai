"""Provider-local model selectors; no credentials, transport, or Core changes."""

import re
from collections.abc import Mapping
from dataclasses import dataclass
from fnmatch import fnmatchcase

# Recommendation policy only, never a capability alias or inference rewrite.
# Hide an old exact ID only when its exact successor survives the selector.
MODEL_SUPERSESSION = {
    "gpt-6-astra": "gpt-6.2-astra",
    "gpt-6-sol": "gpt-6.2-sol",
    "gpt-6.1-sol": "gpt-6.2-sol",
}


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