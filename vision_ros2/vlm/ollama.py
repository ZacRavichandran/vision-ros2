"""Ollama vision inference; candidate selection and verification stay local."""
import base64
import contextvars
import functools
import io
import json
import http.client
import math
import socket
import threading
import time
from urllib.parse import urlsplit
from PIL import Image


def verification_schema(prompt):
    """Require association fields without supplying target class or answer values."""
    box = dict(type=['array','null'], items=dict(type='number'), minItems=4, maxItems=4)
    properties = dict(
        candidate_association=dict(type='string', enum=['one_identifiable_object', 'ambiguous', 'not_visible']), target_bbox=box,
        target_identity=dict(type='object', properties=dict(
            status=dict(type='string',enum=['supported','contradicted','unknown']), evidence=dict(type='string')),
            required=['status','evidence']),
        view_adequacy=dict(type='string',enum=['adequate','inadequate','unknown']),
        contradicted_requirement=dict(type='string'))
    if 'TEXT_REQUIREMENT=' in prompt:
        properties['readable_text'] = dict(type='string')
        properties['text_observation'] = dict(type='object', properties=dict(
            kind=dict(type='string'), status=dict(type='string',enum=['readable','unreadable','not_visible']),
            transcription=dict(type='string'), role=dict(type='string'), bbox=box),
            required=['kind','status','transcription','role','bbox'])
    if 'plate_bbox' in prompt:
        properties.update(plate_bbox=box,plate_visible=dict(type='boolean'))
    if 'SCENE_CONTEXT_LOCALIZATION_V1' in prompt:
        properties.update(
            localization_kind=dict(type='string', enum=['whole_object','object_part','unknown']),
            parent_bbox=box,
            parent_identity=dict(type='object', properties=dict(
                status=dict(type='string',enum=['supported','contradicted','unknown']),
                evidence=dict(type='string')), required=['status','evidence']),
            feature_visibility=dict(type='string',enum=['fully_visible','partial','not_visible','unknown']),
            observed_entity=dict(type='string'))
        # Establish what is visible and its parent before localizing the requested
        # feature. A projected map-patch box is not the requested feature box.
        order = ['candidate_association', 'observed_entity', 'localization_kind',
                 'parent_identity', 'parent_bbox', 'target_identity', 'target_bbox',
                 'feature_visibility', 'view_adequacy', 'contradicted_requirement']
        properties = {**{key: properties[key] for key in order},
                      **{key: value for key, value in properties.items() if key not in order}}
    # Ask for localized observations before the mission judgment. Deciding an
    # unknown verdict first can make the model suppress a legible transcription
    # merely because it is uncertain about the role or unseen object parts.
    properties.update(evidence=dict(type='string'),
        verdict=dict(type='string',enum=['satisfied','not_satisfied','unknown']))
    from ..visual_obligations import MARKER, query_contract, response_schema
    if any(line.startswith(MARKER) for line in prompt.splitlines()):
        properties.update(response_schema(query_contract(prompt)))
    return dict(type='object', properties=properties, required=list(properties))


_query_budget = contextvars.ContextVar('ollama_query_budget', default=None)


def query_budget_scope(method):
    """Per-service budget, isolated across concurrent callbacks and retries."""
    @functools.wraps(method)
    def wrapped(*args, **kwargs):
        token = _query_budget.set({})
        try:
            return method(*args, **kwargs)
        finally:
            _query_budget.reset(token)
    return wrapped


def query_deadline():
    state = _query_budget.get()
    if state is None:
        raise RuntimeError('Extended Ollama inference requires a scoped query budget')
    if 'deadline' not in state:
        state['deadline'] = time.monotonic() + 180.
    if time.monotonic() >= state['deadline']:
        raise TimeoutError('Ollama shared query budget exhausted')
    return state['deadline']


def validated_timeout(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value not in (90., 180.):
        raise ValueError('Ollama request deadline must be 90 or 180 seconds')
    return float(value)


def stream_chat(url, request, timeout_s, progress=None, absolute_deadline=None):
    """One request; bounded NDJSON, absolute socket deadline, no partial return."""
    started = time.monotonic()
    deadline = min(started + timeout_s, absolute_deadline) if absolute_deadline is not None else started + timeout_s
    endpoint = urlsplit(url)
    connection_type = http.client.HTTPSConnection if endpoint.scheme == 'https' else http.client.HTTPConnection
    connection = connection_type(endpoint.hostname, endpoint.port, timeout=timeout_s)
    timer = None
    sock = None
    def remaining():
        value = deadline - time.monotonic()
        if value <= 0:
            raise TimeoutError('Ollama total request deadline exceeded')
        return value
    def expire():
        # An inactivity timeout alone cannot bound a trickling header or line.
        try:
            sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
    def emit(**fields):
        if progress is not None:
            progress(dict(elapsed_s=time.monotonic()-started, **fields))
    try:
        connection.timeout = remaining()
        connection.connect()
        sock = connection.sock
        sock.settimeout(remaining())
        timer = threading.Timer(remaining(), expire)
        timer.daemon = True
        timer.start()
        path = endpoint.path or '/'
        if endpoint.query:
            path += '?' + endpoint.query
        connection.request('POST', path, body=json.dumps(request).encode('utf-8'),
                           headers={'Content-Type': 'application/json'})
        sock.settimeout(remaining())
        response = connection.getresponse()
        remaining()
        if response.status != 200:
            sock.settimeout(remaining())
            detail = response.read(4096)
            remaining()
            detail = detail.decode('utf-8', errors='replace')
            raise RuntimeError(f'Ollama vision HTTP {response.status}: {detail}')
        total = chunks = chars = 0
        last_progress = float('-inf')
        content = []
        while True:
            sock.settimeout(remaining())
            line = response.readline(65537)
            remaining()
            if not line:
                raise ValueError('Ollama stream ended before final response')
            total += len(line)
            if len(line) > 65536 or total > 1048576:
                raise ValueError('Ollama stream response byte limit exceeded')
            if not line.endswith(b'\n'):
                raise ValueError('Ollama stream contains an incomplete line')
            value = json.loads(line)
            if not isinstance(value, dict) or 'error' in value:
                raise ValueError('Ollama stream returned an invalid or error record')
            if type(value.get('done')) is not bool:
                raise ValueError('Ollama stream missing completion flag')
            message = value.get('message', {})
            if not isinstance(message, dict):
                raise ValueError('Ollama stream message is malformed')
            delta = message.get('content', '')
            if not isinstance(delta, str):
                raise ValueError('Ollama stream content is malformed')
            content.append(delta)
            chunks += 1
            chars += len(delta)
            fields = dict(chunks=chunks, content_chars=chars)
            if value['done']:
                if value.get('done_reason') != 'stop':
                    raise ValueError('Ollama vision did not complete its response')
                answer = ''.join(content).strip()
                if not answer:
                    raise ValueError('Ollama vision returned no final answer')
                for key in ('total_duration', 'load_duration', 'prompt_eval_count',
                            'prompt_eval_duration', 'eval_count', 'eval_duration'):
                    v = value.get(key)
                    if type(v) in (int, float) and math.isfinite(v) and v >= 0:
                        fields[key] = v
                emit(**fields)
                remaining()
                return answer
            if time.monotonic() - last_progress >= 1.:
                emit(**fields)
                last_progress = time.monotonic()
    finally:
        if timer is not None:
            timer.cancel()
        connection.close()


class OllamaVision:
    def __init__(self, model, base_url, timeout_s=90., keep_alive_s=300, progress=None):
        base_url = base_url.rstrip('/')
        if base_url.endswith('/v1'):
            base_url = base_url[:-3]
        if urlsplit(base_url).scheme not in ('http', 'https') or not urlsplit(base_url).netloc:
            raise ValueError('Ollama vision requires an explicit HTTP(S) base URL')
        self.url = base_url + '/api/chat'
        self.model_name = model
        self.timeout_s = validated_timeout(timeout_s)
        self.progress = progress
        self.keep_alive_s = keep_alive_s

    def open_query(self, prompt, image, detail_image=None, absolute_deadline=None):
        if self.timeout_s == 180.:
            # Extended direct use must supply the callback-owned shared budget.
            if absolute_deadline is None:
                absolute_deadline = query_deadline()
            if not math.isfinite(absolute_deadline) or absolute_deadline > time.monotonic() + 180.:
                raise ValueError('Invalid shared Ollama query deadline')
        images = []
        for pixels in ([image] if detail_image is None else [image, detail_image]):
            buffer = io.BytesIO()
            Image.fromarray(pixels).save(buffer, format='PNG')
            images.append(base64.b64encode(buffer.getvalue()).decode('ascii'))
        request = dict(model=self.model_name, stream=True, think=False, keep_alive=self.keep_alive_s,
            messages=[dict(role='user', content=prompt,
                           images=images)],
            options=dict(temperature=0, num_predict=4096, num_ctx=8192))
        if prompt.startswith('MISSION_VERIFICATION_'):
            request['format'] = verification_schema(prompt)
        return stream_chat(self.url, request, self.timeout_s, self.progress, absolute_deadline)
