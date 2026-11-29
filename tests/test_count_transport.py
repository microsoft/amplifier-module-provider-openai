"""Count recovery needs native transport evidence, not a callback's error type."""
import asyncio
import json
from contextlib import asynccontextmanager
from types import SimpleNamespace

import httpx2 as httpx
import openai
import pytest
from amplifier_core import ChatRequest, Message
from amplifier_core.llm_errors import LLMTimeoutError, NetworkError

from amplifier_module_provider_openai import OpenAIProvider
from amplifier_module_provider_openai import _token_count as counting

from .test_network_errors import failing_provider


@asynccontextmanager
async def endpoint(reply):
    """Read each complete HTTP request on loopback; own every server task."""
    tasks, calls = set(), []
    async def handle(reader, writer):
        task = asyncio.current_task()
        tasks.add(task)
        try:
            head = await reader.readuntil(b'\r\n\r\n')
            headers = dict(line.split(b':', 1) for line in head.split(b'\r\n')[1:] if b':' in line)
            length = int(next((v for k, v in headers.items() if k.lower() == b'content-length'), b'0'))
            body = await reader.readexactly(length)
            path = head.split(b' ')[1].decode()
            calls.append((path, body))
            result = reply(path, body, len(calls))
            if result == 'hang':
                await asyncio.Future()
            elif result is not None:
                status, payload = result
                data = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
                content_type = 'text/event-stream' if isinstance(payload, bytes) else 'application/json'
                writer.write(f'HTTP/1.1 {status} Test\r\nContent-Type: {content_type}\r\nContent-Length: {len(data)}\r\nConnection: close\r\n\r\n'.encode() + data)
                await writer.drain()
        finally:
            writer.close()
            await writer.wait_closed()
            tasks.discard(task)
    server = await asyncio.start_server(handle, '127.0.0.1', 0)
    try:
        yield f'http://127.0.0.1:{server.sockets[0].getsockname()[1]}/v1/', calls
    finally:
        server.close()
        pending = list(tasks)
        for task in pending:
            task.cancel()
        await asyncio.gather(*pending, return_exceptions=True)
        await server.wait_closed()


def provider(url, *, hooks=None, **config):
    sdk = openai.AsyncOpenAI(api_key='not-a-real-key', base_url=url, max_retries=7,
        http_client=httpx.AsyncClient(trust_env=False, event_hooks=hooks or {}))
    model = OpenAIProvider(client=sdk, api_key='not-a-real-key', config={
        'default_model': 'gpt-5-mini', 'use_streaming': False, 'max_retries': 0, **config})
    # Keep the real standard-endpoint count branch while connecting only locally.
    model._uses_standard_openai_endpoint = lambda: True
    return model, sdk


async def measure(model):
    return await model.request_budget(ChatRequest(messages=[Message(role='user', content='local test')]), context_estimate=5)


@pytest.mark.asyncio
@pytest.mark.parametrize('case,expected', [
    ('refused', NetworkError), ('closed', NetworkError), ('dns', NetworkError),
    ('tls', NetworkError), ('sdk_timeout', LLMTimeoutError),
    ('certificate', None), ('proxy', None), ('unsupported_protocol', None), ('invalid_url', None),
])
async def test_native_count_transport_matrix(case, expected, monkeypatch):
    async def sleep(delay):
        pass
    monkeypatch.setattr(asyncio, 'sleep', sleep)
    async with failing_provider(case) as model:
        model._uses_standard_openai_endpoint = lambda: True
        if case == 'invalid_url':
            # Main also lets the SDK's InvalidURL escape unchanged.
            with pytest.raises(httpx.InvalidURL):
                await measure(model)
            return
        with pytest.raises(counting.TokenCountError) as caught:
            await measure(model)
        error = caught.value
        assert type(error).__name__ == type(error).__qualname__ == 'TokenCountError'
        assert error.retryable is (expected is not None)
        if expected:
            assert isinstance(error, expected)
        else:
            assert type(error) is counting.TokenCountError
        assert error.__context__ is None and error.__cause__ is None


@pytest.mark.asyncio
@pytest.mark.parametrize('hook_phase', ['request', 'response'])
@pytest.mark.parametrize('fault', ['read', 'timeout', 'connect', 'builtin_timeout', 'runtime', 'hang'])
async def test_real_client_hook_fault_keeps_main_count_policy(hook_phase, fault, monkeypatch):
    calls = []
    async def broken(value):
        calls.append(value)
        if fault == 'hang':
            await asyncio.Future()
        cls = {'read': httpx.ReadError, 'timeout': httpx.ReadTimeout, 'connect': httpx.ConnectError,
               'builtin_timeout': TimeoutError, 'runtime': RuntimeError}[fault]
        raise cls('private caller fault')
    async def sleep(delay):
        pass
    monkeypatch.setattr(asyncio, 'sleep', sleep)
    async with endpoint(lambda *args: (200, {'input_tokens': 12})) as (url, wires):
        model, sdk = provider(url, hooks={hook_phase: [broken]})
        if fault == 'hang':
            monkeypatch.setattr(counting, 'ATTEMPT_TIMEOUT', .01)
            original_options = sdk.with_options
            def options(**kwargs):
                kwargs['timeout'] = 1  # The module's own timer must expire first.
                return original_options(**kwargs)
            monkeypatch.setattr(sdk, 'with_options', options)
        try:
            with pytest.raises(counting.TokenCountError) as caught:
                await measure(model)
            assert type(caught.value) is counting.TokenCountError
            assert caught.value.retryable is False
            assert len(calls) == (1 if fault == 'runtime' else 3)
            assert len(wires) == (0 if hook_phase == 'request' else len(calls))
            assert caught.value.__cause__ is None and caught.value.__context__ is None
        finally:
            await sdk.close()


@pytest.mark.asyncio
async def test_own_count_deadline_on_native_transport_is_recoverable(monkeypatch):
    monkeypatch.setattr(counting, 'ATTEMPT_TIMEOUT', .01)
    async def sleep(delay):
        pass
    monkeypatch.setattr(asyncio, 'sleep', sleep)
    async with endpoint(lambda *args: 'hang') as (url, wires):
        model, sdk = provider(url)
        original_options = sdk.with_options
        def options(**kwargs):
            kwargs['timeout'] = 1  # Do not let the SDK timer win this test.
            return original_options(**kwargs)
        monkeypatch.setattr(sdk, 'with_options', options)
        try:
            with pytest.raises(LLMTimeoutError) as caught:
                await measure(model)
            assert isinstance(caught.value, counting.TokenCountError)
            assert caught.value.retryable is True
            assert caught.value.count_failure == {
                'category': 'timeout', 'retryable': True, 'attempts': 3,
            }
            assert len(wires) == 3
        finally:
            await sdk.close()


@pytest.mark.asyncio
async def test_connect_timeout_below_transport_is_recoverable(monkeypatch):
    import httpcore2
    transport = httpx.AsyncHTTPTransport()
    attempts = []
    async def connect_tcp(*args, **kwargs):
        attempts.append(1)
        raise httpcore2.ConnectTimeout('local connect deadline')
    transport._pool._network_backend = SimpleNamespace(connect_tcp=connect_tcp)
    sdk = openai.AsyncOpenAI(api_key='not-a-real-key', base_url='http://127.0.0.1:9/v1/',
        http_client=httpx.AsyncClient(transport=transport), max_retries=0)
    model = OpenAIProvider(client=sdk)
    model._uses_standard_openai_endpoint = lambda: True
    async def sleep(delay):
        pass
    monkeypatch.setattr(asyncio, 'sleep', sleep)
    try:
        with pytest.raises(LLMTimeoutError) as caught:
            await measure(model)
        assert isinstance(caught.value, counting.TokenCountError) and caught.value.retryable is True
        assert len(attempts) == 3
    finally:
        await sdk.close()


@pytest.mark.asyncio
async def test_cut_tls_handshake_on_loopback_is_recoverable(monkeypatch):
    tasks = set()
    async def cut(reader, writer):
        task = asyncio.current_task()
        tasks.add(task)
        try:
            await reader.read(65536)
        finally:
            writer.close()
            await writer.wait_closed()
            tasks.discard(task)
    server = await asyncio.start_server(cut, '127.0.0.1', 0)
    url = f'https://127.0.0.1:{server.sockets[0].getsockname()[1]}/v1/'
    model, sdk = provider(url)
    async def sleep(delay):
        pass
    monkeypatch.setattr(asyncio, 'sleep', sleep)
    try:
        with pytest.raises(NetworkError) as caught:
            await measure(model)
        assert isinstance(caught.value, counting.TokenCountError) and caught.value.retryable is True
    finally:
        await sdk.close()
        server.close()
        pending = list(tasks)
        for task in pending:
            task.cancel()
        await asyncio.gather(*pending, return_exceptions=True)
        await server.wait_closed()


@pytest.mark.asyncio
@pytest.mark.parametrize('path', ['retry', 'truncation', 'continuation'])
@pytest.mark.parametrize('streaming', [False, True])
@pytest.mark.parametrize('fault', ['connection', 'timeout'])
async def test_every_post_generation_count_is_terminal(path, streaming, fault, monkeypatch):
    from .test_token_count_recovery import RecordingHooks, completed_response
    monkeypatch.setattr(counting, 'ATTEMPT_TIMEOUT', .05)
    async def sleep(delay):
        pass
    monkeypatch.setattr(asyncio, 'sleep', sleep)
    generations = []
    def reply(url_path, body, attempt):
        if url_path.endswith('/input_tokens'):
            if generations:
                return 'hang' if fault == 'timeout' else None
            return 200, {'input_tokens': 12}
        generations.append(json.loads(body))
        if path == 'retry':
            return 503, {'error': {'message': 'generation unavailable'}}
        payload = completed_response().json()
        payload.update(status='incomplete', incomplete_details={'reason': 'max_output_tokens'})
        if path == 'truncation':
            payload['output'] = [{'type': 'function_call', 'id': 'fc-local', 'call_id': 'call-local',
                'name': 'echo', 'arguments': '{"text":"cut', 'status': 'incomplete'}]
        if streaming:
            events = [{'type': 'response.created', 'response': {**payload, 'output': []}},
                      {'type': 'response.incomplete', 'response': payload}]
            return 200, ''.join('data: ' + json.dumps(event) + '\n\n' for event in events).encode()
        return 200, payload
    async with endpoint(reply) as (url, calls):
        model, sdk = provider(url, use_streaming=streaming, max_retries=5, auto_continue=True)
        sdk.max_retries = 0  # Isolate one generation from the SDK's own retries.
        hooks = RecordingHooks()
        model.coordinator = SimpleNamespace(hooks=hooks)
        try:
            request = ChatRequest(messages=[Message(role='user', content='local test')], max_output_tokens=64)
            with pytest.raises(counting.TokenCountError) as caught:
                await model.complete(request)
            assert caught.value.retryable is False
            assert isinstance(caught.value, NetworkError if fault == 'connection' else LLMTimeoutError)
            assert len(generations) == 1
            assert len([entry for entry in calls if entry[0].endswith('/input_tokens')]) == 4
            if path != 'retry':
                event = 'provider:truncated_function_call_retry' if path == 'truncation' else 'provider:incomplete_continuation'
                assert sum(name == event for name, _ in hooks.events) == 1
            failures = [data for name, data in hooks.events if name == 'provider:token_count_failed']
            assert len(failures) == 1 and failures[0]['outer_retryable'] is False
        finally:
            await sdk.close()
