"""Optional provider-owned Responses WebSocket transport.

Hosts inject the live owner protocol and optional private diagnostic callbacks.
No host, loop, CLI or app package is imported here. Ordinary provider behavior is
unchanged unless a host explicitly wraps this instance and supplies an owner.
"""

import asyncio
import contextvars
import copy
import inspect
import json
import os
import time
import uuid
from collections import Counter
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from decimal import Decimal
from urllib.parse import urlparse

import websockets
from amplifier_core.llm_errors import InvalidRequestError, LLMError
from amplifier_core.message_models import ToolCall
from openai import NOT_GIVEN, Timeout
from websockets.protocol import State

from . import (
    OpenAIProvider,
    _add_tool_output_cache_breakpoints,
    _RawResponseObject,
)
from ._capabilities import get_request_policy
from ._model_listing import is_model_pattern
from .native_checkpoint import NativeCheckpointMixin, digest

NATIVE_REQUEST = contextvars.ContextVar("openai_native_request", default=None)
NATIVE_BUDGET = contextvars.ContextVar("openai_native_budget", default=None)
NATIVE_BILLING = contextvars.ContextVar("openai_native_billing", default=None)
_NOT_SENT_RECEIPT_TIMEOUT = 1.0  # Per cooperative sink; never a model deadline.


@dataclass(frozen=True, slots=True)
class NativeOutboundEnvelope:
    """Private local send candidate, not proof of remote receipt."""

    attempt_id: str
    kind: str
    input_id: str | None
    payload: str = field(repr=False)


@dataclass(frozen=True, slots=True)
class NativeSendAdmission:
    """Host identity and synchronous final decision after optional async prep."""

    attempt_id: str
    admit: Callable[[NativeOutboundEnvelope], bool] = field(repr=False)


@dataclass(frozen=True, slots=True)
class NativeAsyncTool:
    """Host-qualified handler for one exact wire tool, not an approval bypass.

    An optional synchronous ``owner.native_async_tools()`` returns these records.
    ``start`` receives a deep copy of the complete function/custom call item,
    including the original call_id, namespace and arguments/input. The host MUST
    persist custody before effects and enforce approvals, Stop and budgets at
    each dispatch. It exposes only the real final output via native_job(call_id)
    (result=None while running). A returned start acknowledgment is never output.
    Restored uncertain jobs must not be started again.
    """

    name: str
    start: Callable = field(repr=False)
    kind: str = "function"
    namespace: str | None = None


class NativeResponse(_RawResponseObject):
    """Aggregate public usage with immutable per-terminal pricing evidence."""

    def __init__(self, data, terminals, costs):
        super().__init__(data)
        self.native_terminals = tuple(copy.deepcopy(terminals))
        self.native_terminal_cost = (
            sum(costs, Decimal(0)) if costs and all(c is not None for c in costs)
            else None
        )
        known = [cost for cost in costs if cost is not None]
        self.native_known_terminal_cost = sum(known, Decimal(0)) if known else None


def key(message):
    return json.dumps(message, sort_keys=True, default=str)


def add_usage(total, usage):
    for name, value in usage.items():
        if isinstance(value, dict):
            add_usage(total.setdefault(name, {}), value)
        elif isinstance(value, (int, float)) and not isinstance(value, bool):
            total[name] = total.get(name, 0) + value


class NativeResponsesProvider(NativeCheckpointMixin, OpenAIProvider):
    native_bundle_live = True

    @classmethod
    def wrap(
        cls, original, *, owner_getter, trace=None, trace_context=None, lifecycle=None,
        prepare_send=None, progressive_output=False,
    ):
        if "complete" in original.__dict__:
            raise ValueError(
                "Install native transport before instance-level provider wrappers"
            )
        provider = cls.__new__(cls)
        # A session-local extension preserves the mounted driver's credentials,
        # configuration, native serializers, cost contributor and lazy client.
        provider.__dict__ = original.__dict__.copy()
        provider._observer_failure = None
        provider._close_failure = None
        provider.lifecycle = lifecycle
        provider.prepare_send = prepare_send
        if type(progressive_output) is not bool:
            raise ValueError("progressive_output must be boolean")
        provider.progressive_output = progressive_output
        # Preserve instance/endpoint pricing overrides. Not all endpoint drivers
        # implement this seam yet; absence of such an override is not qualification.
        provider._terminal_cost = original._compute_attempt_cost
        provider.__dict__.pop("_compute_attempt_cost", None)
        provider._steer_preparing = False
        provider._native_send_refused = False
        provider.owner_getter = owner_getter
        provider._native_root = provider
        provider._native_lineage_owner = None
        provider.trace = trace or (lambda *args: None)
        provider.trace_context = trace_context or (lambda *args: None)
        provider._request_messages = []
        provider._checkpoint = None
        provider._checkpoint_status = "empty"
        provider._native_busy = False
        provider.socket = None
        provider.epoch = str(uuid.uuid4())
        provider.previous_response_id = None
        provider._computer_function_lineage = False
        provider.response_id = None
        provider.owner = None
        provider.inflight = None
        provider.awaiting_successor = False
        provider.seen = Counter()
        provider.last_context = Counter()
        provider.async_calls = {}
        provider._native_observed_async_calls = {}
        provider._native_async_call_owners = {}
        provider.delivered_results = set()
        provider.pending_parent = False
        provider.full_messages = []
        provider.pending_steer = None
        provider.native_calls = {}
        provider.socket_opened_at = None
        provider.request_uncertain = False
        return provider

    def _compute_attempt_cost(self, response):
        if isinstance(response, NativeResponse):
            return response.native_terminal_cost
        return self._terminal_cost(response)

    def _known_attempt_cost(self, response):
        if isinstance(response, NativeResponse):
            return response.native_known_terminal_cost
        return None

    def _error_response_observations(self, error):
        """Return this generation's confirmed terminals, never inferred spend."""
        ledger = NATIVE_BILLING.get()
        if (
            ledger is None or ledger["provider"] is not self
            or ledger["owner"] is not self.owner or ledger["consumed"]
            or ledger["returned"]
        ):
            return ()
        ledger["consumed"] = True
        observations = list(ledger["observations"].values())
        if ledger["unresolved"]:
            # The failing/disconnected successor may have incurred unknown spend.
            # Keep confirmed tokens/subtotal, not a false known total.
            observations.append(NativeResponse({}, [], []))
        return tuple(observations)

    def _record_native_terminal_billing(self, terminal, cost):
        ledger = NATIVE_BILLING.get()
        if ledger is not None and ledger["provider"] is self and ledger["owner"] is self.owner:
            identity = terminal.get("id")
            if identity not in ledger["observations"]:
                ledger["observations"][identity] = NativeResponse(
                    copy.deepcopy(terminal), [terminal], [cost],
                )

    def _canonical_pending_async_call(self, item):
        """Private owner/job qualification; public async metadata grants nothing."""
        root = getattr(self, "_native_probe_root", self._native_root)
        active = NATIVE_REQUEST.get()
        if not (
            active is not None and getattr(active, "_native_root", None) is root
            or getattr(self, "_native_probe_owner", None) is not None
        ):
            return False
        owner = getattr(self, "_native_probe_owner", None) or root.owner
        if owner is None or root.owner_getter() is not owner:
            return False
        identity = item.get("call_id")
        if (
            item.get("type") not in {"function_call", "custom_tool_call"}
            or item.get("async") is not True or not isinstance(identity, str)
            or item.get("status", "completed") != "completed"
        ):
            return False
        original = root._native_observed_async_calls.get(identity)
        if original is not None and root._native_async_call_owners.get(identity) is not owner:
            return False
        job = owner.native_job(identity)
        if job is None or job.get("restored") and not job.get("recovered"):
            return False
        if original is None:
            # A restored provider needs exact original call provenance from the
            # durable host, not a transcript claiming its own qualification.
            retained = getattr(owner, "native_async_call", None)
            original = (
                retained(identity)
                if job.get("restored") is True and job.get("recovered") is True
                and callable(retained) else None
            )
        if original != item:
            return False
        kind = "function" if item["type"] == "function_call" else "custom"
        getter = getattr(owner, "native_async_tools", None)
        declarations = getter() if callable(getter) else ()
        if isinstance(declarations, (tuple, list)) and any(
            isinstance(d, NativeAsyncTool) and callable(d.start)
            and (d.kind, d.namespace, d.name) == (kind, item.get("namespace"), item.get("name"))
            and d.name != "computer"
            for d in declarations
        ):
            return True
        return (
            kind == "function" and not item.get("namespace")
            and item.get("name") == "delegate"
            and owner.config.get("background_delegate") is True
            and callable(getattr(owner, "start_native_job", None))
        )

    def _native_eligible(self, params):
        # Documented eligibility, not a family prefix or live account assertion.
        body = params.get("extra_body") or {}
        model = body.get("model", params.get("model"))
        return isinstance(model, str) and get_request_policy(model).supports_steering

    def _native_requires_recovery(self):
        return bool(
            self.owner or self._native_busy or self.pending_parent or self.inflight
            or self.awaiting_successor or self.request_uncertain
            or self._native_send_refused
        )

    def _native_admission_digest(self):
        return digest({
            "config": self.config, "extra_request_params": self.extra_request_params,
            "default_model": self.default_model,
        })

    def _native_job(self, identity):
        snapshot = getattr(self, "_native_job_snapshot", None)
        return snapshot.get(identity) if snapshot is not None else self.owner.native_job(identity)

    @staticmethod
    def _native_wire_params(params):
        """Expand the SDK's final JSON overlay before native count/admission."""
        params = copy.deepcopy(params)
        body = params.pop("extra_body", {})
        if not isinstance(body, dict):
            raise TypeError("Native extra_body must be an object")
        params.update(body)
        return params

    def _async_tools(self, payload, neutral_aliases):
        """Mark only exact qualified wire declarations; strip unqualified async."""
        getter = getattr(self.owner, "native_async_tools", None)
        declarations = getter() if callable(getter) else ()
        if not isinstance(declarations, (tuple, list)) or len(declarations) > 1024:
            raise ValueError("Invalid native async handler declaration")
        if declarations and not callable(getattr(self.owner, "native_job", None)):
            raise ValueError("Native async handlers require host job reconciliation")
        handlers = {}
        for declaration in declarations:
            if (
                not isinstance(declaration, NativeAsyncTool)
                or declaration.kind not in {"function", "custom"}
                or not isinstance(declaration.name, str) or not declaration.name
                or not callable(declaration.start)
                or declaration.namespace is not None
                and (not isinstance(declaration.namespace, str) or not declaration.namespace)
            ):
                raise ValueError("Invalid native async handler declaration")
            identity = declaration.kind, declaration.namespace, declaration.name
            if identity in handlers or declaration.name in neutral_aliases | {"computer"}:
                raise ValueError("Invalid or duplicate native async handler")
            handlers[identity] = declaration.start
        legacy = getattr(self.owner, "start_native_job", None)
        if self.owner.config.get("background_delegate") and callable(legacy):
            async def start_delegate(item):
                await legacy(ToolCall(
                    id=item["call_id"], name=item["name"],
                    arguments=json.loads(item["arguments"]),
                ))
            handlers.setdefault(("function", None, "delegate"), start_delegate)
        selected = {}
        # Public completion always supplies its validated model. Preserve legacy
        # direct internal calls that omit it; unknown explicit models get none.
        model = payload.get("model", self.default_model)
        eligible = isinstance(model, str) and get_request_policy(model).supports_async_tools

        def mark(tools, namespace=None):
            for tool in tools:
                if tool.get("type") == "namespace":
                    mark(tool.get("tools", []), tool.get("name"))
                elif tool.get("type") in {"function", "custom"}:
                    identity = tool["type"], namespace, tool.get("name")
                    tool.pop("async", None)
                    if (
                        eligible and identity in handlers
                        and tool.get("name") not in neutral_aliases | {"computer"}
                    ):
                        tool["async"] = True
                        selected[identity] = handlers[identity]
        mark(payload.get("tools", []))
        if (
            selected and (payload.get("multi_agent") or {}).get("enabled")
            and payload.get("parallel_tool_calls", True) is not False
        ):
            raise ValueError("Native async tools cannot combine multi-agent parallel calls")
        return selected

    async def _start_async_call(self, item, handlers, neutral_aliases):
        if item.get("name") in neutral_aliases | {"computer"}:
            from .neutral_computer import refuse
            refuse(
                "neutral computer calls cannot enter asynchronous delegation",
                "computer_use_response_invalid",
            )
        kind = {"function_call": "function", "custom_tool_call": "custom"}.get(item.get("type"))
        identity = kind, item.get("namespace"), item.get("name")
        start = handlers.get(identity)
        call_id = item.get("call_id")
        if (
            start is None or not isinstance(call_id, str) or not call_id
            or item.get("status", "completed") != "completed"
        ):
            raise ValueError("Unexpected or incomplete native async tool")
        if kind == "function":
            arguments = json.loads(item["arguments"])
            if not isinstance(arguments, dict):
                raise ValueError("Native async function arguments must be an object")
        elif not isinstance(item.get("input"), str):
            raise ValueError("Native async custom input must be text")
        previous = self.async_calls.get(call_id)
        if previous is not None:
            if previous != item:
                raise ValueError("Native async call identity changed")
            return  # A duplicate complete event never repeats an external effect.
        if len(self.async_calls) >= 1024:
            raise RuntimeError("Native asynchronous call bound exceeded")
        # Retain the original identity BEFORE awaiting the host. Unknown dispatch
        # remains unknown, not permission to start again on another provider turn.
        self.async_calls[call_id] = copy.deepcopy(item)
        self._native_observed_async_calls[call_id] = copy.deepcopy(item)
        self._native_async_call_owners[call_id] = self.owner
        getattr(self, "_native_current_async_calls", set()).add(call_id)
        await start(copy.deepcopy(item))

    async def _progress(self, event, state):
        hooks = getattr(getattr(self, "coordinator", None), "hooks", None)
        if not self.progressive_output or hooks is None:
            return
        kind = event.get("type")
        if kind not in {
            "response.output_item.added", "response.output_item.done",
            "response.output_text.delta", "response.reasoning_summary_text.delta",
            "response.reasoning_text.delta",
        }:
            return
        index = event.get("output_index")
        if type(index) is not int or index < 0 or not self.response_id:
            return
        # Successor output_index starts at zero again. Keep globally distinct
        # blocks in the same request, and provider sequence identity for dedupe.
        identity = self.response_id, event.get("sequence_number")
        if identity[1] is not None:
            if identity in state["seen"]:
                return
            state["seen"].add(identity)
        block = self.response_id, index
        if block not in state["blocks"]:
            state["blocks"][block] = len(state["blocks"])
        public_index = state["blocks"][block]
        item_type = (event.get("item") or {}).get("type")
        block_type = {
            "message": "text", "reasoning": "thinking",
            "function_call": "tool_use", "custom_tool_call": "tool_use",
        }.get(item_type, "thinking" if "reasoning" in kind else "text")
        data = {
            "request_id": state["request_id"], "block_index": public_index,
            "block_type": state["types"].get(block, block_type),
            "native_response_id": self.response_id,
        }
        if kind == "response.output_item.added":
            if block in state["types"]:
                return
            state["types"][block] = block_type
            if (event.get("item") or {}).get("name"):
                data["name"] = event["item"]["name"]
            await hooks.emit("llm:stream_block_start", data)
        elif kind == "response.output_item.done":
            if block in state["ended"]:
                return
            state["ended"].add(block)
            await hooks.emit("llm:stream_block_end", data)
        elif isinstance(event.get("delta"), str) and event["delta"]:
            data.update(sequence=state["sequence"].get(block, 0), text=event["delta"])
            state["sequence"][block] = data["sequence"] + 1
            await hooks.emit("llm:stream_block_delta", data)

    async def _emit(self, kind, **data):
        if self.lifecycle is not None:
            await self.lifecycle(kind, data)
        if self.owner is not None:
            await self.owner.runtime.emit(kind, **data)

    def _send_refused(self):
        # No callback exception text or private payload enters this error.
        return LLMError(
            "Native outbound admission refused before send; no automatic replay",
            provider=self.name, retryable=False,
        )

    async def _prepare_send_admission(self, kind, *, input_id=None):
        try:
            admission = self.prepare_send(kind, input_id=input_id)
            if inspect.isawaitable(admission):
                admission = await admission
            if (
                not isinstance(admission, NativeSendAdmission)
                or not isinstance(admission.attempt_id, str)
                or not admission.attempt_id.strip()
                or not callable(admission.admit)
            ):
                raise self._send_refused()
            return admission
        except Exception:  # noqa: BLE001 - arbitrary host failures must refuse without private error text
            raise self._send_refused() from None

    def _admit_send(self, envelope, admission, *, input_id=None):
        """Freeze once; a synchronous final check must admit these exact bytes."""
        try:
            wire = json.dumps(envelope)
            record = NativeOutboundEnvelope(
                attempt_id=admission.attempt_id, kind=envelope["type"],
                input_id=input_id, payload=wire,
            )
            decision = admission.admit(record)
            if inspect.iscoroutine(decision):
                decision.close()  # Refuse, don't schedule an async final check.
            if decision is not True:
                raise self._send_refused()
            return wire
        except Exception:  # noqa: BLE001 - never send after a failed host decision or serialization
            raise self._send_refused() from None

    def _send_receipt(self, operation, *, input_id=None, response_id=None):
        # Correlate the submitting/unsent pair even if preparation never returns
        # an attempt ID. Host attempt/owner/budget stay bound by the captured sink.
        return {
            "send_id": str(uuid.uuid4()), "operation": operation,
            "epoch": self.epoch, "response_id": response_id,
            "input_id": input_id, "attempt_id": None, "execution_replayed": False,
        }

    async def _emit_send_receipt(self, kind, receipt, sinks):
        async def deliver(sink, index):
            if index == 0:
                await sink(kind, dict(receipt))
            else:
                await sink(kind, **dict(receipt))

        for index, sink in enumerate(sinks):
            if sink is None:
                continue
            # Each captured sink gets its own copy; an observer cannot change
            # the identity delivered to the other sink or a later terminal.
            if kind != "native.not_sent":
                await deliver(sink, index)  # Initial persistence failure prevents send.
                continue
            try:
                async with asyncio.timeout(_NOT_SENT_RECEIPT_TIMEOUT):
                    await deliver(sink, index)
            except (Exception, asyncio.CancelledError):  # noqa: BLE001 - preserve original refusal/cancellation, try the other sink once
                # Missing terminal persistence is NOT a durable known-unsent
                # outcome. Existing public native_status exposes observerFailed.
                self._observer_failure = "native.not_sent"

    def _prepare_native_messages(self, messages, *, ordinary_names=frozenset()):
        from .computer_history import project_failed_computer_history

        return project_failed_computer_history(
            messages, self._native_call_types, ordinary_names=ordinary_names
        )

    def _validate_native_items(self, items):
        return items

    def _retain_legacy_failed_context(self, messages, error):
        # Observation is not conversion success or permission to replay. Counts
        # and isolated assembly planners must never advance the live lineage.
        if (
            NATIVE_REQUEST.get() is not self
            or NATIVE_BUDGET.get() is not None
            or getattr(error, "code", None) != "computer_result_not_image"
            or getattr(error, "result_kind", None) != "error"
        ):
            return
        from .neutral_computer import (
            _replay_json,
            _stored_blocks,
            json_agrees,
            neutral_screenshot,
            plan_observations,
            replay_calls,
        )

        replay = replay_calls(messages)
        messages, _ = plan_observations(messages, replay)
        identity = getattr(error, "tool_call_id", None)
        if not isinstance(identity, str) or not identity or identity in replay:
            return  # Neutral provenance/observations never gain this exception.
        # A retained type map is not evidence of an original legacy call.
        # Require one originating turn and one later result, with all supported
        # copies agreeing, before replacing the rewrite-detection baseline.
        originals = [
            (index, source, call)
            for index, message in enumerate(messages) if message.get("role") == "assistant"
            for source, call in _stored_blocks(message)
            if identity in [call.get(k) for k in ("id", "tool_call_id", "call_id")]
        ]
        results = [
            index for index, message in enumerate(messages)
            if message.get("role") == "tool" and message.get("tool_call_id") == identity
        ]
        if (
            not originals or len({i for i, _, _ in originals}) != 1
            or len({(i, source) for i, source, _ in originals}) != len(originals)
            or len(results) != 1 or results[0] <= originals[0][0]
        ):
            return
        arguments = []
        for _, source, call in originals:
            primary = call.get("id") if source == "structured" else call.get("id") or call.get("tool_call_id")
            if (
                primary != identity
                or source == "structured" and call.get("type") != "tool_call"
                or source == "structured" and ("name" not in call or "input" not in call)
                or any(call[k] != identity for k in ("id", "tool_call_id", "call_id") if k in call)
                or not any(k in call for k in ("name", "tool"))
                or any(call[k] != "computer" for k in ("name", "tool") if k in call)
                or not any(k in call for k in ("input", "arguments"))
            ):
                return
            for name in ("input", "arguments"):
                if name not in call:
                    continue
                try:
                    value = _replay_json(call[name]) if isinstance(call[name], str) else call[name]
                except InvalidRequestError:
                    return
                if not isinstance(value, dict) or value.get("version") or not isinstance(value.get("actions"), list):
                    return
                arguments.append(value)
        try:
            agrees = all(json_agrees(value, arguments[0]) for value in arguments)
        except InvalidRequestError:
            return
        if not agrees:
            return
        # The first refusal must not conceal a later invalid image. Validate
        # the remainder privately, removing only this already-established
        # failed pair: no pixels, new user turn, or successful result is invented.
        remainder = []
        for original in messages:
            if original.get("role") == "tool" and original.get("tool_call_id") == identity:
                continue
            message = copy.deepcopy(original)
            if message.get("role") == "assistant":
                for field in ("content", "tool_calls"):
                    if isinstance(message.get(field), list):
                        message[field] = [
                            block for block in message[field]
                            if not isinstance(block, dict)
                            or (block.get("id") or block.get("tool_call_id")) != identity
                        ]
            remainder.append(message)
        validator = copy.copy(self)
        validator._native_call_ids = set(self._native_call_ids) - {identity}
        validator._native_call_types = {
            k: v for k, v in self._native_call_types.items() if k != identity
        }
        try:
            for call_id, record in replay.items():
                result = next(m for m in messages if m.get("role") == "tool" and m.get("tool_call_id") == call_id)
                neutral_screenshot(
                    result.get("content"), image_space=record["binding"]["image_space"],
                )
            super(NativeResponsesProvider, validator)._convert_messages(remainder)
        except InvalidRequestError:
            return
        self.last_context = Counter(
            key(m) for m in messages
            if m.get("role") != "tool"
            and not (m.get("metadata") or {}).get("ephemeral")
        )

    @staticmethod
    def _steer_identity(event):
        identity = (event.get("steer") or {}).get("id")
        if not isinstance(identity, str) or not identity:
            raise RuntimeError("Missing steering identity")
        return identity

    def _match_steer(self, event):
        received = self._steer_identity(event)
        if self.inflight.get("accepted") and self.inflight.get("steer_id") != received:
            raise RuntimeError("Mismatched steering identity")

    async def _uncertain(self, reason):
        if not self.request_uncertain:
            return
        pending = self.inflight or self.pending_steer
        try:
            await self._emit(
                "native.outcome_unknown",
                reason=reason,
                input_id=pending["command"].id if pending else None,
                response_id=self.response_id or self.previous_response_id,
                accepted=bool(pending and pending.get("accepted")),
                execution_replayed=False,
            )
        except (Exception, asyncio.CancelledError) as exc:  # noqa: BLE001 - preserve the original non-retryable failure
            # A broken receipt sink must never escape as a generic retryable
            # transport failure. The prior submitting/running receipt remains
            # nonterminal and the host reconciles it to unknown after restart.
            self._observer_failure = type(exc).__name__
        finally:
            if self.socket:
                try:
                    await self.socket.close()
                except (Exception, asyncio.CancelledError) as exc:  # noqa: BLE001 - cleanup cannot enable replay
                    self._close_failure = type(exc).__name__
                self.socket = None

    async def request_budget(self, request, **kwargs):
        owner = self.owner_getter()
        options = self._merge_request_options(
            kwargs.get("request_options"),
            {k: v for k, v in kwargs.items() if k != "request_options"},
        )
        raw_model = options.get("model") or request.model or self.default_model
        if isinstance(raw_model, str) and is_model_pattern(raw_model):
            resolved_model = await self._resolve_model_pattern_async(
                raw_model, strict=True
            )
            assert resolved_model is not None
            options = {**options, "model": resolved_model}
            if isinstance(kwargs.get("request_options"), Mapping):
                kwargs = {
                    **kwargs,
                    "request_options": {
                        **kwargs["request_options"],
                        "model": resolved_model,
                    },
                }
            else:
                kwargs = {**kwargs, "model": resolved_model}
        await self._resolve_extra_model_overrides_async(strict=True)
        # Use the same pure final assembler as dispatch, never a parallel model
        # precedence implementation. This view neither counts nor commits state.
        plan = self._native_probe(request, options)
        params = plan[0]
        params = self._native_wire_params(params)
        canonical = None
        eligible = (
            owner is not None
            and self._native_eligible(params)
            and options.get("extended_thinking") is not False
            and (request.metadata or {}).get("stream") is not False
        )
        if eligible and self._checkpoint:
            canonical = await owner.context.get_messages()
        token = NATIVE_BUDGET.set((self, canonical, plan) if eligible else None)
        try:
            result = super().request_budget(request, **kwargs)
            return await result if inspect.isawaitable(result) else result
        finally:
            NATIVE_BUDGET.reset(token)

    def _assemble_initial_responses_params(self, request, **kwargs):
        planned = getattr(self, "_native_initial_plan", None)
        budget = NATIVE_BUDGET.get()
        if NATIVE_REQUEST.get() is self and planned is not None:
            params, state, logs = copy.deepcopy(planned)
            self._native_initial_plan = None
        elif budget is not None and budget[0] is self and len(budget) > 2:
            params, state, logs = copy.deepcopy(budget[2])
        else:
            params, state, logs = super()._assemble_initial_responses_params(
                request, **kwargs
            )
        if NATIVE_REQUEST.get() is self or budget is not None and budget[0] is self:
            params = self._native_wire_params(params)
            # The base validates ordinary API options before any SDK overlay.
            # Native dispatch/count must validate the final overlaid model too.
            validator = copy.copy(self)
            validator._assembly_log_records = []
            validator._prepare_gpt_6_params(params)
        if NATIVE_REQUEST.get() is self:
            # Refuse a validated rewrite while state is still request-local,
            # before shared COMPLETE commits fresh call maps or repair receipts.
            if self.pending_parent:
                projected = self._prepare_native_messages(
                    self._request_messages,
                    ordinary_names=frozenset(state["neutral_computer_context"].get("ordinary_names", [])),
                )
                persistent = Counter(
                    key(m) for m in projected if m.get("role") != "tool"
                    and not (m.get("metadata") or {}).get("ephemeral")
                )
                if self.last_context - persistent:
                    raise LLMError(
                        "Pending steering cannot move to a rewritten context or new connection; explicit recovery is required",
                        provider=self.name, retryable=False,
                    )
            # Retain the canonical wire view only in private planning state. The
            # public hook/budget payload is the actual full compact window.
            state = {**state, "native_full_params": copy.deepcopy(params)}
            params = self._plan_checkpoint(params, self.full_messages)
        else:
            if budget is not None and budget[0] is self and budget[1] is not None:
                params = self._plan_checkpoint(params, budget[1])
        # Checkpoint planning can supply additional native wire history. Apply
        # the same compatibility contract to the final counted/dispatched view.
        params = self._prepare_computer_images(params, request, **kwargs)
        return params, state, logs

    def _commit_initial_assembly_state(self, state):
        super()._commit_initial_assembly_state(state)
        if NATIVE_REQUEST.get() is self:
            self._native_full_params = state.get("native_full_params")
            self._native_computer_context = state["neutral_computer_context"]

    def _native_probe(self, request, options):
        planner = copy.copy(self)
        planner._native_planning = True
        planner._native_probe_root = self
        planner._native_probe_owner = self.owner_getter()
        planner.async_calls = copy.deepcopy(self.async_calls)
        for message in request.messages:
            for call in (message.metadata or {}).get("converge_native_async_calls", []):
                planner.async_calls.setdefault(call["call_id"], copy.deepcopy(call))
        return super(NativeResponsesProvider, planner)._assemble_initial_responses_params(
            request, **options
        )

    def _assert_native_ownership(self, owner):
        if self.owner is not None or self._native_busy:
            raise LLMError(
                "Native provider already owns a generation",
                provider=self.name, retryable=False,
            )
        if (
            self._native_lineage_owner is not None
            and owner is not self._native_lineage_owner
            and (self.previous_response_id or self.async_calls or self._native_requires_recovery())
        ):
            raise LLMError(
                "Native history belongs to a different owner; explicit recovery is required",
                provider=self.name, retryable=False,
            )

    async def complete(self, request, **kwargs):
        kwargs = self._merge_request_options(
            kwargs.pop("request_options", None), kwargs
        )
        owner = self.owner_getter()
        # Active/uncertain ownership must be checked BEFORE any async work or fallback.
        self._assert_native_ownership(owner)
        raw_model = kwargs.get("model") or request.model or self.default_model
        if isinstance(raw_model, str) and is_model_pattern(raw_model):
            resolved_model = await self._resolve_model_pattern_async(
                raw_model, strict=True
            )
            assert resolved_model is not None
            kwargs = {**kwargs, "model": resolved_model}
        await self._resolve_extra_model_overrides_async(strict=True)
        # Revalidate ownership and lineage after async pattern resolution so two
        # concurrent completions targeting an uncached pattern cannot both pass
        # the pre-await check and overwrite each other.
        owner = self.owner_getter()
        self._assert_native_ownership(owner)
        try:
            plan = self._native_probe(request, kwargs)
        except InvalidRequestError as exc:
            if (
                owner is not None and kwargs.get("extended_thinking") is not False
                and (request.metadata or {}).get("stream") is not False
                and self._native_eligible(self._native_wire_params({
                    "model": kwargs.get("model") or request.model or self.default_model,
                    **self.extra_request_params,
                }))
            ):
                # This is observation of the same complete-only legacy failure,
                # not dispatch, repair or relaxed computer provenance validation.
                token = NATIVE_REQUEST.set(self)
                try:
                    self._retain_legacy_failed_context(
                        [m.model_dump() for m in request.messages], exc,
                    )
                finally:
                    NATIVE_REQUEST.reset(token)
            raise
        if (
            owner is None
            or (request.metadata or {}).get("stream") is False
            or kwargs.get("extended_thinking") is False
            or not self._native_eligible(plan[0])
        ):
            if self._native_requires_recovery():
                raise LLMError(
                    "Native state cannot fall back to ordinary transport; explicit recovery is required",
                    provider=self.name, retryable=False,
                )
            token = NATIVE_REQUEST.set(None)
            try:
                return await super().complete(request, **kwargs)
            finally:
                NATIVE_REQUEST.reset(token)
        if plan[1]["repairs"]:
            raise LLMError(
                "Native tool results are missing; explicit recovery is required",
                provider=self.name, retryable=False,
            )
        self.owner = owner
        self._native_lineage_owner = owner
        self._native_initial_plan = plan
        self._native_config_digest = self._native_admission_digest()
        previous_model = getattr(self, "_last_native_model", None)
        planned_model = (plan[0].get("extra_body") or {}).get("model", plan[0].get("model"))
        self._native_wire_model = planned_model
        if previous_model is not None and previous_model != planned_model:
            if self.pending_parent or self.inflight or self.awaiting_successor:
                self.owner = None
                raise LLMError(
                    "Pending steering cannot change model; explicit recovery is required",
                    provider=self.name, retryable=False,
                )
            self._discard_checkpoint("model_changed")
            self.epoch = str(uuid.uuid4())
        self._native_full_params = None
        self._native_request_attempted = False
        self._native_current_async_calls = set()
        self._request_messages = [
            *self._cached_developer_prefix_messages(request, planned_model),
            *(
                m.model_dump()
                for m in request.messages
                if m.role in {"developer", "user", "assistant", "tool"}
            ),
        ]
        token = NATIVE_REQUEST.set(self)
        billing_token = NATIVE_BILLING.set({
            "provider": self, "owner": owner, "observations": {},
            "consumed": False, "unresolved": False, "returned": False,
        })
        request = request.model_copy(
            update={"metadata": {**(request.metadata or {}), "stream": False}}
        )
        try:
            await self._renew_idle_connection()
            # context-simple compacts the request view, not the saved history.
            # Keep original call identities/results outside that lossy view.
            getter = getattr(owner.context, "get_messages", None)
            self.full_messages = await getter() if getter else []
            for message in [
                *self.full_messages,
                *(m.model_dump() for m in request.messages),
            ]:
                for call in (message.get("metadata") or {}).get(
                    "converge_native_async_calls", []
                ):
                    self.async_calls.setdefault(call["call_id"], call)
            response = await super().complete(request, **kwargs)
            self._last_native_request = (request, copy.deepcopy(kwargs))
            self._last_native_model = self._native_wire_model
            calls = [
                copy.deepcopy(self.async_calls[identity])
                for identity in dict.fromkeys([
                    *(call.id for call in response.tool_calls or []),
                    *sorted(self._native_current_async_calls),
                ])
                if identity in self.async_calls
            ]
            response.metadata = {
                **(response.metadata or {}),
                "converge_live_epoch": self.epoch,
                "converge_native_async_calls": calls,
                "native_progressive_output": self.progressive_output,
            }
            return response
        except InvalidRequestError as exc:
            # Initial full assembly failed in an isolated planner, before the
            # live converter could observe this legitimate legacy failed turn.
            self._retain_legacy_failed_context(self._request_messages, exc)
            raise
        finally:
            NATIVE_BILLING.reset(billing_token)
            NATIVE_REQUEST.reset(token)
            self.owner = None
            self.response_id = None
            self._native_computer_context = {}
            self.__dict__.pop("_staged_computer_images", None)
            self.full_messages = []
            self._native_initial_plan = None

    def _find_missing_tool_results(self, messages):
        missing = super()._find_missing_tool_results(messages)
        if getattr(self, "_native_planning", False):
            # The probe must preserve ordinary repair behavior until eligibility
            # is known, while genuine native async calls intentionally stay open.
            return [entry for entry in missing if entry[1] not in self.async_calls]
        if NATIVE_REQUEST.get() is self or getattr(self, "_native_planning", False):
            # Native async calls are intentionally unpaired while running.
            remaining = [entry for entry in missing if entry[1] not in self.async_calls]
            if remaining:
                raise LLMError(
                    "Native tool results are missing; explicit recovery is required",
                    provider=self.name,
                    retryable=False,
                )
            return []
        return missing

    def _convert_messages(self, messages, **kwargs):
        if NATIVE_REQUEST.get() is not self:
            # The shared serializer validates and hydrates complete observation
            # history before classifying genuine failed computer results.
            return self._validate_native_items(
                super()._convert_messages(messages, **kwargs)
            )
        from .neutral_computer import (
            CALLS,
            IMAGES,
            KEY,
            neutral_screenshot,
            plan_observations,
            replay_calls,
        )

        replay = replay_calls(messages)
        messages, newly_observed = plan_observations(messages, replay)
        # Establish all call/namespace maps from the complete hydrated history.
        # A carrier-bearing delta is not a complete transcript to validate.
        serializer = copy.copy(self)
        serializer._native_call_ids = set(self._native_call_ids)
        serializer._native_call_types = dict(self._native_call_types)
        try:
            super(NativeResponsesProvider, serializer)._convert_messages(messages, **kwargs)
        except InvalidRequestError as exc:
            self._retain_legacy_failed_context(messages, exc)
            raise
        messages = serializer._prepare_native_messages(
            messages, ordinary_names=kwargs.get("ordinary_computer_names", frozenset())
        )
        for message in messages:
            for call in (message.get("metadata") or {}).get(
                "converge_native_async_calls", []
            ):
                self.async_calls.setdefault(call["call_id"], call)
        # Compare the normalized request view. The presence of an old failed or
        # superseded screenshot alone must not reset every subsequent request
        # (or let a utility call reset an active manager's lineage).
        persistent = Counter(
            key(m)
            for m in messages
            if m.get("role") != "tool"
            and not (m.get("metadata") or {}).get("ephemeral")
        )
        if self.last_context - persistent:
            # A rewritten/compacted window must become a new lineage, so dropped
            # instructions do not linger on the server. Do not discard pending
            # tool identities or accepted steering as a side effect of compaction.
            if self.pending_parent:
                raise LLMError(
                    "Pending steering cannot move to a rewritten context or new connection; explicit recovery is required",
                    provider=self.name,
                    retryable=False,
                )
            self.previous_response_id = None
            self.seen.clear()
            self.epoch = str(uuid.uuid4())
        self.last_context = persistent
        self._native_call_ids = serializer._native_call_ids
        self._native_call_types = serializer._native_call_types
        selected, occurrences = [], Counter()
        for message in messages:
            metadata = message.get("metadata") or {}
            if (
                self.previous_response_id
                and metadata.get("converge_live_epoch") == self.epoch
            ):
                continue
            call_id = message.get("tool_call_id")
            if message.get("role") == "tool" and call_id in self.async_calls:
                continue  # Reconcile from the original job/full history below.
            identity = key(message)
            if message.get("role") == "tool" and call_id in replay:
                # Present Core blocks carry optional fields that the recency
                # hydration copy need not carry. Compare the validated PNG and
                # reference semantics, so omission does not resend an old result.
                identity = key({
                    **message, "content": neutral_screenshot(
                        message.get("content"),
                        image_space=replay[call_id]["binding"]["image_space"],
                    ),
                })
            occurrences[identity] += 1
            if (
                not self.previous_response_id
                or metadata.get("ephemeral")
                or occurrences[identity] > self.seen[identity]
            ):
                selected.append(message)
        self.seen |= occurrences
        # Full-history provenance was checked before selection. Serialize only a
        # private wire projection of the hydrated delta, not its complete-history
        # annotations. Keep calls, pixels, references and unrelated metadata;
        # final neutral compilation still uses the original full replay binding.
        delta = copy.deepcopy(selected)
        for message in delta:
            metadata = message.get("metadata") or {}
            metadata.pop(IMAGES, None)
            metadata.pop(CALLS, None)
            for block in [
                *(message.get("tool_calls") or []),
                *(message.get("content") if isinstance(message.get("content"), list) else []),
            ]:
                if isinstance(block, dict):
                    (block.get("metadata") or {}).pop(KEY, None)
        try:
            items = super()._convert_messages(delta, **kwargs)
        finally:
            # A result-only delta cannot rediscover its original call. Response
            # assembly owns publication of the complete plan's new records once.
            self._staged_computer_images = newly_observed
        results = {
            m.get("tool_call_id"): m.get("content")
            for m in [*messages, *self.full_messages]
            if m.get("role") == "tool"
        }
        outstanding = {
            identity
            for identity in self.async_calls
            if identity not in self.delivered_results and (
                (job := self._native_job(identity)) is not None
                and (not job.get("restored") or job.get("recovered"))
                or job is None and results.get(identity) is not None
            )
        }

        def append_call(target, identity):
            if not self.previous_response_id:
                target.append(copy.deepcopy(self.async_calls[identity]))
            elif identity in self.delivered_results:
                return
            job = self._native_job(identity)
            result = (
                job.get("result")
                if job is not None and (not job.get("restored") or job.get("recovered"))
                else results.get(identity) if job is None else None
            )
            if result is not None:
                target.append(
                    {
                        "type": (
                            "custom_tool_call_output"
                            if self.async_calls[identity].get("type") == "custom_tool_call"
                            else "function_call_output"
                        ),
                        "call_id": identity,
                        "output": result,
                    }
                )
                self.delivered_results.add(identity)

        # Restore the native call and its actual result IN PLACE. Moving old
        # calls behind the newest user message makes historical delegations look
        # newly issued. Discard compacted receipts and synchronous repair's
        # fabricated outputs; an unfinished async call stays unpaired.
        reconciled, visible = [], set()
        for item in items:
            identity = item.get("call_id")
            if identity in self.async_calls and item.get("type") in {
                "function_call",
                "function_call_output",
                "custom_tool_call",
                "custom_tool_call_output",
            }:
                if item["type"] in {"function_call", "custom_tool_call"} and identity not in visible:
                    append_call(reconciled, identity)
                    visible.add(identity)
            else:
                reconciled.append(item)
        # Jobs omitted by compaction still need their original identities on a
        # fresh lineage, before the current direction. A continuation sends only
        # newly available real results after its new input.
        pending_history = []
        for identity in self.async_calls:
            if identity in outstanding - visible:
                append_call(
                    reconciled if self.previous_response_id else pending_history,
                    identity,
                )
        # A synchronous host wait returns status only. Deliver any ready async
        # outputs on ORIGINAL call IDs before status on another call, never
        # synthesizing completion or interpreting task handles in the provider.
        for ready in list(reconciled):
            identity = ready.get("call_id")
            if (
                ready.get("type") not in {"function_call_output", "custom_tool_call_output"}
                or identity not in self.async_calls
            ):
                continue
            output_index = reconciled.index(ready)
            original_index = next((
                i for i, item in enumerate(reconciled)
                if item.get("type") in {"function_call", "custom_tool_call"}
                and item.get("call_id") == identity
            ), -1)
            # A fresh full window may have older synchronous pairs. Never move
            # a deferred output before its own original call to pass those pairs.
            first_sync = next((
                i for i in range(original_index + 1, output_index)
                if reconciled[i].get("type") in {"function_call_output", "custom_tool_call_output"}
                and reconciled[i].get("call_id") not in self.async_calls
            ), None)
            if first_sync is not None:
                reconciled.pop(output_index)
                reconciled.insert(first_sync, ready)
        return self._validate_native_items(pending_history + reconciled)

    async def _connect(self):
        if self.socket is not None:
            return
        client = self.client
        base = str(client.base_url).rstrip("/")
        parsed = urlparse(base)
        if (
            parsed.scheme != "https"
            or parsed.netloc != "api.openai.com"
            or parsed.path.rstrip("/") != "/v1"
            or parsed.query
            or parsed.fragment
        ):
            raise RuntimeError(
                "Native Astra requires the configured official OpenAI endpoint"
            )
        headers = {
            name: value
            for name, value in {**client.auth_headers, **client.default_headers}.items()
            if isinstance(value, str)
        }
        headers.pop("Content-Type", None)
        self.socket = await websockets.connect(
            "wss://" + parsed.netloc + parsed.path + "/responses",
            additional_headers=headers,
            open_timeout=20,
            close_timeout=5,
            max_size=16 * 1024 * 1024,
        )
        self.socket_opened_at = time.monotonic()

    async def _renew_idle_connection(self):
        # Called before serialization of a NEW request. Never retry a send/recv:
        # if the previous generation ended ambiguously, its tools may have run.
        if self._native_send_refused:
            # Assembly already advanced delta/checkpoint bookkeeping. An unsent
            # candidate must not make the next request silently omit its input.
            raise LLMError(
                "Native request was not sent; explicit host recovery is required",
                provider=self.name, retryable=False,
            )
        if self.request_uncertain:
            raise LLMError(
                "Native response outcome is uncertain; no automatic replay",
                provider=self.name,
                retryable=False,
            )
        if self.socket is None:
            return
        closed = getattr(self.socket, "state", State.OPEN) != State.OPEN
        aged = (
            self.socket_opened_at is not None
            and time.monotonic() - self.socket_opened_at >= 55 * 60
        )
        if not closed and not aged:
            return
        if self.pending_parent or self.inflight or self.awaiting_successor:
            if closed:
                self.request_uncertain = True
                await self._uncertain("pending_connection_closed")
                raise LLMError(
                    "Native connection closed with pending steering; no automatic replay",
                    provider=self.name,
                    retryable=False,
                )
            return  # Pending successors belong to this socket until resolved.
        await self.socket.close()
        self.socket = None
        self.socket_opened_at = None
        # The configured driver uses store=false. The socket's response cache
        # cannot be resumed on another socket. Serialize the current full window
        # and real outstanding call identities/results, as after compaction.
        self.previous_response_id = None
        self.seen.clear()
        self.epoch = str(uuid.uuid4())
        await self._emit(
            "native.connection.renewed",
            reason="closed" if closed else "age",
            context="current_window",
            execution_replayed=False,
        )

    async def steer_live(self, command):
        if (
            not self.owner
            or not self.response_id
            or self.inflight
            or self.awaiting_successor
            or self._steer_preparing
        ):
            return False
        if self.prepare_send is not None:
            owner, socket, parent = self.owner, self.socket, self.response_id
            input_id = getattr(command, "id", None)
            if not isinstance(input_id, str) or not input_id.strip():
                raise self._send_refused()
            receipt = self._send_receipt(
                "response.steer", input_id=input_id, response_id=parent,
            )
            sinks = self.lifecycle, owner.runtime.emit
            self._steer_preparing = True
            try:
                await self._emit_send_receipt("native.submitting", receipt, sinks)
                admission = await self._prepare_send_admission(
                    "response.steer", input_id=input_id,
                )
                receipt["attempt_id"] = admission.attempt_id
                if (
                    self.owner is not owner or self.socket is not socket
                    or self.response_id != parent or self.inflight
                    or self.awaiting_successor or command.id != input_id
                ):
                    raise self._send_refused()
                wire = self._admit_send(
                    {"type": "response.steer", "previous_response_id": parent,
                     "input": owner._text(command)},
                    admission, input_id=input_id,
                )
            except BaseException as exc:
                await self._emit_send_receipt(
                    "native.not_sent",
                    {**receipt, "reason": "cancelled" if isinstance(exc, asyncio.CancelledError) else "rejected"},
                    sinks,
                )
                if not isinstance(exc, Exception):
                    raise
                raise self._send_refused() from None
            finally:
                self._steer_preparing = False
            # Preparation isn't inflight: the receive loop must be free to finish
            # the parent while preparation awaits. No await from admission to send.
            self.inflight = {"command": command, "accepted": False, "parent": parent}
            self.request_uncertain = True
            try:
                await socket.send(wire)
            except BaseException:
                await self._uncertain("steer_send")
                raise
            await self._emit("steering.sent", input_id=input_id, response_id=parent)
            return True
        self.inflight = {
            "command": command,
            "accepted": False,
            "parent": self.response_id,
        }
        try:
            await self.socket.send(
                json.dumps(
                    {
                        "type": "response.steer",
                        "previous_response_id": self.response_id,
                        "input": self.owner._text(command),
                    }
                )
            )
        except BaseException:
            await self._uncertain("steer_send")
            raise
        await self._emit(
            "steering.sent", input_id=command.id, response_id=self.response_id
        )
        return True

    async def _create_response(
        self, params, *, native_input_tokens=None, timeout=NOT_GIVEN
    ):
        if NATIVE_REQUEST.get() is not self:
            return await super()._create_response(
                params, native_input_tokens=native_input_tokens, timeout=timeout
            )
        delta_started = False
        try:
            if getattr(self, "_native_request_attempted", False):
                raise LLMError(
                    "Native transport requires an explicit next provider request; no internal replay",
                    provider=self.name,
                    retryable=False,
                )
            # Planning uses the full request without advancing connection lineage.
            # Commit native deltas only once, immediately before the actual send.
            full_params = copy.deepcopy(
                getattr(self, "_native_full_params", None) or params
            )
            context = getattr(self, "_native_computer_context", {})
            ordinary_names = frozenset(
                name for name in context.get("ordinary_names", []) if name == "computer"
            )
            ordinary = super()._convert_messages(
                self._request_messages,
                ordinary_computer_names=ordinary_names,
            )
            from .computer_images import prepare_computer_images

            alias = next(iter(context.get("declarations", {})), "computer")
            ordinary = self._compile_neutral_input(full_params, ordinary)
            function_computer = any(
                tool.get("type") == "function" and tool.get("name") == alias
                for tool in full_params.get("tools", [])
            ) and not any(
                tool.get("type") == "computer" for tool in full_params.get("tools", [])
            )
            ordinary = prepare_computer_images(
                {**full_params, "input": ordinary},
                [],
                function_lineage=function_computer,
            )["input"]
            if self._tool_output_cache_breakpoints_supported(full_params.get("model")):
                ordinary = _add_tool_output_cache_breakpoints(ordinary)
            if ordinary != full_params.get("input"):
                raise LLMError(
                    "Native transport cannot preserve this input assembly extension; use ordinary transport",
                    provider=self.name,
                    retryable=False,
                )
            if (
                self.previous_response_id
                and function_computer != self._computer_function_lineage
            ):
                if self.pending_parent:
                    raise LLMError(
                        "Pending steering cannot move to a different computer tool transport; explicit recovery is required",
                        provider=self.name,
                        retryable=False,
                    )
                # The server's native pairs cannot be mixed with multiple
                # ordinary images. Start one new lineage from the full saved
                # request view, retaining async jobs and their original IDs.
                self.previous_response_id = None
                self.seen.clear()
                self.epoch = str(uuid.uuid4())
            delta_started = True
            self._native_job_snapshot = {
                identity: copy.deepcopy(self.owner.native_job(identity))
                for identity in self.async_calls
            }
            if self.async_calls and self._checkpoint:
                if self.pending_parent:
                    raise LLMError(
                        "Pending steering cannot replace a checkpoint with async history; explicit recovery is required",
                        provider=self.name, retryable=False,
                    )
                # Applying an opaque checkpoint to the unreconciled full plan
                # can erase ready outputs after they were marked delivered.
                # Conservatively rebuild one full reconciled window instead.
                self._discard_checkpoint("async_reconciliation")
                self.epoch = str(uuid.uuid4())
            params = {
                **params, "input": self._convert_messages(
                    self._request_messages, ordinary_computer_names=ordinary_names
                )
            }
            params = {
                **params, "input": self._compile_neutral_input(full_params, params["input"])
            }
            # Follow the final model, including caller overrides. Normalize the
            # owned delta before inserting an opaque checkpoint; keep it exact.
            if self._tool_output_cache_breakpoints_supported(params.get("model")):
                params["input"] = _add_tool_output_cache_breakpoints(params["input"])
            params = self._apply_checkpoint(params, full_params)
            params = prepare_computer_images(
                params,
                [],
                function_lineage=function_computer,
                retained_function_call_ids=frozenset(
                    item["call_id"]
                    for item in ordinary
                    if item.get("type") == "function_call"
                    and item.get("name") == alias
                    and self.previous_response_id
                    and self._computer_function_lineage
                ),
            )
            # A ready deferred result can enlarge the input AFTER initial
            # preflight. Count an isolated full-window reconciliation, not just
            # the server-cache delta and never reuse the earlier smaller count.
            count_params = params
            if self.async_calls:
                counter = copy.copy(self)
                counter.previous_response_id = None
                counter.last_context = Counter()
                counter.seen = Counter()
                counter.delivered_results = set()
                counter._native_call_ids = set(self._native_call_ids)
                counter._native_call_types = dict(self._native_call_types)
                count_token = NATIVE_REQUEST.set(counter)
                try:
                    count_input = counter._convert_messages(
                        self._request_messages, ordinary_computer_names=ordinary_names,
                    )
                finally:
                    NATIVE_REQUEST.reset(count_token)
                count_input = self._compile_neutral_input(full_params, count_input)
                if self._tool_output_cache_breakpoints_supported(params.get("model")):
                    count_input = _add_tool_output_cache_breakpoints(count_input)
                count_params = self._plan_checkpoint(
                    {**full_params, "input": count_input}, self.full_messages,
                )
                # Any difference invalidates the original measurement.
                native_input_tokens = None
            if native_input_tokens is None:
                await self._guard_assembled_params_with_provider_count(count_params)
            else:
                self._guard_assembled_params(
                    params, native_input_tokens=native_input_tokens
                )
            self._native_request_attempted = True
            self._computer_function_lineage = function_computer
            response = await self._native_response(params, timeout=timeout)
            ledger = NATIVE_BILLING.get()
            if ledger is not None and ledger["provider"] is self:
                # Shared completion now owns this returned aggregate, including
                # later conversion errors. Do not also return its components.
                ledger["returned"] = True
            return response
        except asyncio.CancelledError:
            if delta_started and not self.request_uncertain:
                self._native_send_refused = True
            await self._uncertain("cancelled")
            raise
        except Exception as exc:
            # The conventional driver's generic exception handler retries.
            # Native calls may already have dispatched jobs, so explicitly use
            # the kernel's non-retryable contract even for transport failures.
            if delta_started and not self.request_uncertain:
                self._native_send_refused = True
            await self._uncertain(type(exc).__name__)
            if isinstance(exc, LLMError) and not self.request_uncertain:
                raise
            raise LLMError(
                "Native Responses stopped; outcome unknown, no automatic replay"
                if self.request_uncertain
                else "Native request rejected before send; no automatic replay",
                provider=self.name,
                retryable=False,
            ) from exc
        finally:
            self.__dict__.pop("_native_job_snapshot", None)

    def _compile_neutral_input(self, full_params, items):
        """Compile full and delta request views with the same explicit binding."""
        context = getattr(self, "_native_computer_context", {})
        if not context.get("neutral"):
            return items
        from .neutral_computer import compile_request, replay_calls

        binding = context.get("binding")
        tools = [
            copy.deepcopy(binding["function"])
            if binding and tool.get("type") == "computer" else copy.deepcopy(tool)
            for tool in full_params.get("tools", [])
        ]
        endpoint = (
            getattr(self._client, "base_url", "unknown") if self._client is not None
            else self.base_url or os.environ.get("OPENAI_BASE_URL")
        )
        params, _ = compile_request(
            {**full_params, "tools": tools, "input": items},
            [
                {**declaration["function"], "computer_use": {
                    "version": 1, "operations": declaration["operations"],
                    "image_space": declaration["image_space"],
                }}
                for declaration in context["declarations"].values()
            ],
            endpoint,
            replay_calls(self._request_messages),
        )
        return params["input"]

    async def _native_response(self, params, *, timeout=NOT_GIVEN):
        if isinstance(timeout, Timeout):
            raise TypeError(
                "Native WebSocket transport requires a scalar request deadline"
            )
        await self._connect()
        payload = copy.deepcopy(params)
        if payload.get("background") or payload.get("stream"):
            raise RuntimeError(
                "Native bundle transport does not support background polling or SSE parameters"
            )
        payload.pop("stream", None)
        # SDK transport-only options are not Responses wire fields.
        for transport_field in ("timeout", "extra_headers", "extra_query"):
            if transport_field in payload:
                raise RuntimeError(
                    "Native transport cannot preserve this per-request transport override"
                )
        extra_body = payload.pop("extra_body", {})
        payload.update(extra_body)
        if (
            NATIVE_REQUEST.get() is self and hasattr(self, "_native_config_digest")
            and (
                not self._native_eligible(payload)
                or self._native_admission_digest() != self._native_config_digest
            )
        ):
            raise self._send_refused()
        if "type" in payload or "stream_id" in payload:
            raise ValueError("Native request cannot override its control envelope")
        self._native_wire_model = payload.get("model")
        if payload.get("conversation") or payload.get("context_management"):
            raise ValueError(
                "Native steering cannot combine conversation state or automatic compaction"
            )
        if self.previous_response_id:
            payload["previous_response_id"] = self.previous_response_id
        if self.pending_parent:
            for required in self.pending_steer["required_input"]:
                identity = required.get("call_id")
                if not identity or not any(
                    m.get("role") == "tool" and m.get("tool_call_id") == identity
                    for m in self.full_messages
                ):
                    raise ValueError(
                        "Pending native steering requires the saved original tool result"
                    )
                if not any(
                    i.get("call_id") == identity
                    and i.get("type") == required.get("type")
                    for i in payload.get("input", [])
                ):
                    raise ValueError(
                        "Pending native steering continuation is missing a required input"
                    )
        neutral_aliases = set(
            getattr(self, "_native_computer_context", {}).get("declarations", {})
        )

        async_handlers = self._async_tools(payload, neutral_aliases)
        from ._chat_images import MediaRedactor, media_values

        redactor = MediaRedactor(media_values(payload))
        self.trace_context(redactor.copy(payload))
        self.trace("native.send", redactor.copy({"type": "response.create", **payload}))
        if self.prepare_send is None:
            # Preserve the existing receipt/uncertainty contract for old callers.
            self.request_uncertain = True
            await self._emit("native.submitting", execution_replayed=False)
            await self.socket.send(json.dumps({"type": "response.create", **payload}))
        else:
            owner, socket = self.owner, self.socket
            receipt = self._send_receipt(
                "response.create", response_id=self.previous_response_id,
            )
            sinks = self.lifecycle, owner.runtime.emit
            try:
                await self._emit_send_receipt("native.submitting", receipt, sinks)
                admission = await self._prepare_send_admission("response.create")
                receipt["attempt_id"] = admission.attempt_id
                if self.owner is not owner or self.socket is not socket:
                    raise self._send_refused()
                if (
                    NATIVE_REQUEST.get() is self and hasattr(self, "_native_config_digest")
                    and self._native_admission_digest() != self._native_config_digest
                ):
                    raise self._send_refused()
                wire = self._admit_send({"type": "response.create", **payload}, admission)
            except BaseException as exc:
                self._native_send_refused = True
                await self._emit_send_receipt(
                    "native.not_sent",
                    {**receipt, "reason": "cancelled" if isinstance(exc, asyncio.CancelledError) else "rejected"},
                    sinks,
                )
                if not isinstance(exc, Exception):
                    raise
                raise self._send_refused() from None
            # Linearization is local admission of this immutable send argument.
            # No intervening await; delivery can still fail or be cancelled.
            self.request_uncertain = True
            await socket.send(wire)
        await self._emit(
            "native.request",
            continuation=bool(self.previous_response_id),
            input_items=len(payload.get("input", [])),
            async_tools=sorted(".".join(filter(None, identity[1:])) for identity in async_handlers),
        )
        ledger = NATIVE_BILLING.get()
        if ledger is not None and ledger["provider"] is self:
            ledger["unresolved"] = True
        output, output_ids, totals, terminal = [], set(), {}, None
        output_bytes = 0
        event_count = 0
        terminals, costs, terminal_ids = [], [], set()
        progress = {
            "request_id": str(uuid.uuid4()), "blocks": {}, "types": {},
            "sequence": {}, "seen": set(), "ended": set(),
        }
        resumed_steer = self.pending_steer if self.pending_parent else None
        self.pending_parent = False
        self.pending_steer = None
        async with asyncio.timeout(self.timeout if timeout is NOT_GIVEN else timeout):
            while True:
                event_count += 1
                if event_count > 100_000:
                    raise RuntimeError("Native event bound exceeded")
                event = json.loads(await self.socket.recv())
                self.trace("native.receive", redactor.copy(event))
                kind = event.get("type")
                await self._progress(event, progress)
                if kind == "response.created":
                    terminal = None
                    self.response_id = event["response"]["id"]
                    if self.awaiting_successor or resumed_steer:
                        pending = self.inflight or resumed_steer
                        if self.response_id == pending.get("parent"):
                            raise RuntimeError(
                                "Steering successor must have a new response identity"
                            )
                        await self._emit(
                            "steering.applied",
                            input_id=pending["command"].id,
                            response_id=self.response_id,
                            steer_id=pending.get("steer_id"),
                        )
                        self.awaiting_successor = False
                        self.inflight = None
                        resumed_steer = None
                    await self._emit(
                        "native.response.created", response_id=self.response_id
                    )
                elif kind == "response.output_item.done":
                    item = event["item"]
                    if item.get("type") in {"function_call", "custom_tool_call"} and item.get("async"):
                        await self._start_async_call(item, async_handlers, neutral_aliases)
                elif kind == "response.steer.accepted":
                    if not self.inflight or self.inflight["accepted"]:
                        raise RuntimeError(
                            "Unmatched or duplicate steering acknowledgment"
                        )
                    self.inflight["accepted"] = True
                    self.inflight["steer_id"] = self._steer_identity(event)
                    self.awaiting_successor = True
                    command = self.inflight["command"]
                    # Record accepted direction once. The server owns delivery;
                    # the next ordinary request must not submit it a second time.
                    await self.owner.context.add_message(
                        {
                            "role": "user",
                            "content": self.owner._text(command),
                            "metadata": {
                                "converge_live_epoch": self.epoch,
                                "live_input_id": command.id,
                            },
                        }
                    )
                    await self._emit(
                        "steering.accepted",
                        input_id=command.id,
                        response_id=self.inflight["parent"],
                        steer_id=event.get("steer", {}).get("id"),
                    )
                elif kind == "response.steer.failed":
                    if not self.inflight:
                        raise RuntimeError("Unmatched steering failure")
                    self._match_steer(event)
                    command = self.inflight["command"]
                    await self._emit("steering.failed", input_id=command.id)
                    # Once acceptance is in canonical history, automatic
                    # boundary reinsertion would duplicate the same user input.
                    # Retain that original evidence and require explicit recovery.
                    if self.inflight["accepted"]:
                        raise LLMError(
                            "Accepted steering was not applied; explicit input recovery is required",
                            provider=self.name,
                            retryable=False,
                        )
                    # A definite failure before acceptance has no canonical
                    # entry yet. Only this case can enter the boundary queue.
                    self.owner.pending.append(command)
                    self.owner.steer("[loop-live inbox wake]")
                    self.inflight, self.awaiting_successor = None, False
                    if terminal:
                        break
                elif kind == "response.steer.pending":
                    if not self.inflight or not self.inflight["accepted"]:
                        raise RuntimeError("Unmatched pending steering")
                    self._match_steer(event)
                    self.awaiting_successor = False
                    self.pending_parent = True
                    self.pending_steer = {
                        **self.inflight,
                        "required_input": event.get("required_input", []),
                    }
                    await self._emit(
                        "steering.pending",
                        input_id=self.inflight["command"].id,
                        response_id=self.previous_response_id,
                    )
                    self.inflight = None
                    if terminal:
                        break
                elif kind in {"response.completed", "response.incomplete"}:
                    terminal = event["response"]
                    identity = terminal["id"]
                    if identity in terminal_ids:
                        raise RuntimeError("Duplicate native terminal response")
                    terminal_ids.add(identity)
                    # Price each original terminal at its ACTUAL model/tier/cache
                    # breakdown, before a long-context threshold can be crossed
                    # by combining unrelated responses. Missing usage is unknown.
                    usage = terminal.get("usage")
                    known_usage = isinstance(usage, dict) and all(
                        type(usage.get(k)) is int and usage[k] >= 0
                        for k in ("input_tokens", "output_tokens")
                    )
                    costs.append(
                        self._terminal_cost(_RawResponseObject(copy.deepcopy(terminal)))
                        if known_usage else None
                    )
                    self._record_native_terminal_billing(terminal, costs[-1])
                    if ledger is not None and ledger["provider"] is self:
                        # A received terminal settles this generation even if
                        # local parsing later fails. Accepted/pending steering
                        # can still have an unobserved successor.
                        ledger["unresolved"] = bool(self.inflight or self.awaiting_successor)
                    terminals.append(copy.deepcopy(terminal))
                    self.previous_response_id = terminal["id"]
                    self.response_id = None
                    if self.owner.config.get("latest_response_only"):
                        output.clear()
                        output_ids.clear()
                    output_bytes += len(json.dumps(terminal.get("output", [])).encode())
                    if output_bytes > 32 * 1024 * 1024:
                        raise RuntimeError("Native output bound exceeded")
                    for item in terminal.get("output", []):
                        if item.get("call_id"):
                            if len(self.native_calls) >= 10_000:
                                raise RuntimeError("Native call history bound exceeded")
                            self.native_calls[item["call_id"]] = item
                        identity = item.get("id") or key(item)
                        if identity not in output_ids:
                            output_ids.add(identity)
                            output.append(item)
                    usage = terminal.get("usage") or {}
                    add_usage(totals, usage)
                    if (
                        kind == "response.incomplete"
                        and (terminal.get("incomplete_details") or {}).get("reason")
                        != "steered"
                    ):
                        raise RuntimeError(
                            "Native response incomplete: "
                            + str(
                                (terminal.get("incomplete_details") or {}).get("reason")
                            )
                        )
                    if not self.inflight and not self.awaiting_successor:
                        break
                elif kind in {"response.failed", "error"}:
                    failed = event.get("response")
                    if isinstance(failed, dict) and failed.get("id"):
                        usage = failed.get("usage")
                        known_usage = isinstance(usage, dict) and all(
                            type(usage.get(k)) is int and usage[k] >= 0
                            for k in ("input_tokens", "output_tokens")
                        )
                        cost = (
                            self._terminal_cost(_RawResponseObject(copy.deepcopy(failed)))
                            if known_usage else None
                        )
                        self._record_native_terminal_billing(failed, cost)
                        if ledger is not None and ledger["provider"] is self:
                            ledger["unresolved"] = False
                    # Deliberately non-retryable: a job may already have run.
                    code = (
                        event.get("error")
                        or (event.get("response") or {}).get("error")
                        or {}
                    ).get("code", kind)
                    code = redactor.copy(code)
                    await self._emit("native.error", code=code)
                    raise RuntimeError(
                        "Native Responses failure; no automatic execution replay: "
                        + str(code)
                    )
        terminal = {**terminal, "output": output, "usage": totals}
        if ledger is not None and ledger["provider"] is self:
            ledger["unresolved"] = False
        await self._emit(
            "native.completed",
            response_id=terminal["id"],
            pending_steering=self.pending_parent,
        )
        self.request_uncertain = False
        return NativeResponse(terminal, terminals, costs)

    async def close_live(self):
        if self.request_uncertain or self.pending_parent:
            self.request_uncertain = True
            await self._uncertain("connection_closed")
        if self.socket:
            await self.socket.close()
            self.socket = None
        await super().close()
