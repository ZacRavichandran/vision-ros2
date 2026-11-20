"""Boundary tests use an inert executable, never a model or saved credentials."""
import json
import os
from pathlib import Path

import pytest
from vision_ros2 import codex_bridge as bridge


@pytest.fixture
def fake(tmp_path, monkeypatch):
    script = tmp_path / 'fake-codex'
    script.write_text('''#!/usr/bin/env python3
import json,os,sys,time
from pathlib import Path
args=sys.argv[1:]
assert '--ephemeral' in args and '--ignore-user-config' in args
assert args[args.index('--sandbox')+1]=='read-only'
assert all(f'features.{x}=false' in args for x in ['shell_tool','apps','plugins','multi_agent','view_image'])
prompt=sys.stdin.read()
assert prompt
mode=os.environ.get('FAKE_MODE','ok')
if mode=='timeout':time.sleep(4)
if mode=='exit':sys.exit(7)
final=Path(args[args.index('--output-last-message')+1])
final.write_text('' if mode=='empty' else '{"ok":true}')
if mode=='tool':print(json.dumps({'type':'item.completed','item':{'type':'command_execution'}}))
if mode=='malformed':print('not json')
if mode=='failure':print(json.dumps({'type':'turn.failed','error':{'message':'secret'}}))
if mode!='incomplete':print(json.dumps({'type':'turn.completed','usage':{'input_tokens':10,'cached_input_tokens':3,'output_tokens':2}}))
''')
    script.chmod(0o755)
    monkeypatch.setenv('BRIDGE_CODEX_BIN', str(script))
    return script


def call(**kwargs):
    return bridge.run_codex([dict(role='user', content='Return OK')],
                           model='gpt-6.1-sol', timeout_s=kwargs.pop('timeout_s', 2), **kwargs)


def test_complete_final_and_usage(fake):
    result = call()
    assert result['text'] == '{"ok":true}'
    assert result['usage']['input_tokens'] == 10
    assert result['usage']['cached_input_tokens'] == 3


@pytest.mark.parametrize('mode', ['tool','malformed','failure','incomplete','empty','exit'])
def test_fail_closed(fake, monkeypatch, mode):
    monkeypatch.setenv('FAKE_MODE', mode)
    with pytest.raises(bridge.CodexInferenceError):
        call()


def test_deadline(fake, monkeypatch):
    monkeypatch.setenv('FAKE_MODE','timeout')
    with pytest.raises(bridge.CodexInferenceError, match='deadline'):
        call(timeout_s=.15)


def test_roles_and_text_parts():
    system, prompt = bridge.format_messages([
        dict(role='system', content='A'), dict(role='developer', content='B'),
        dict(role='user', content=[dict(type='text',text='one')]),
        dict(role='assistant',content='two'),dict(role='user',content='three')])
    assert 'A\n\nB' in system
    assert '<user>\none' in prompt and '<assistant>\ntwo' in prompt
    assert prompt.endswith('Respond to the last user message.')


@pytest.mark.parametrize('messages', [[],[dict(role='user',content=[dict(type='image_url')])],
    [dict(role='tool',content='bad')],[dict(role='assistant',content='bad')]])
def test_reject_unsupported_messages(messages):
    with pytest.raises(ValueError):bridge.format_messages(messages)


def test_input_bound():
    with pytest.raises(ValueError):bridge.format_messages([dict(role='user',content='a'*bridge.MAX_INPUT)])


def test_schema_normalization_does_not_mutate():
    schema=dict(type='object',properties=dict(answer=dict(type='string')))
    result=bridge.strict_schema(schema)
    assert result['additionalProperties'] is False and result['required']==['answer']
    assert 'required' not in schema


@pytest.mark.parametrize('text', ['{"ok":true}','```json\n{"ok":true}\n```'])
def test_json_cleanup(text):
    assert json.loads(bridge.clean_json(text))==dict(ok=True)


@pytest.mark.parametrize('text', ['no answer', 'Example: {"ok":false}. Answer: {"ok":true}', 'Answer: {"ok":true}', '[]'])
def test_invalid_json(text):
    with pytest.raises(bridge.CodexInferenceError):bridge.clean_json(text)


def test_schema_and_images_forwarded(fake,tmp_path):
    image=tmp_path/'image.png';image.write_bytes(b'placeholder')
    assert call(schema=dict(type='object',properties=dict(ok=dict(type='boolean'))),
                image_paths=[image])['text']


def request(monkeypatch, body, path='/v1/chat/completions'):
    import io
    from types import SimpleNamespace
    handler=object.__new__(bridge.make_handler(model='gpt-6.1-sol',timeout_s=2))
    encoded=json.dumps(body).encode()
    handler.path=path;handler.headers={'Content-Length':str(len(encoded))}
    handler.rfile=io.BytesIO(encoded);handler.connection=SimpleNamespace(settimeout=lambda _:None)
    replies=[];handler.reply=lambda status,value:replies.append((status,value))
    handler.do_POST()
    return replies[-1]


def test_http_completion(monkeypatch):
    monkeypatch.setattr(bridge,'run_codex',lambda *a,**k:dict(text='{"ok":true}',usage=dict(input_tokens=10,output_tokens=2)))
    status,result=request(monkeypatch,dict(messages=[dict(role='user',content='OK')],response_format=dict(type='json_object')))
    assert status==200 and json.loads(result['choices'][0]['message']['content'])==dict(ok=True)
    assert result['usage']==dict(prompt_tokens=10,completion_tokens=2,total_tokens=12)


@pytest.mark.parametrize('body,path,status',[
    ({},'/bad',404),({},'/v1/chat/completions',400),
    (dict(messages=[dict(role='user',content='q')],stream=True),'/v1/chat/completions',400),
    (dict(messages=[dict(role='user',content='q')],tools=[{}]),'/v1/chat/completions',400)])
def test_http_bad_request(monkeypatch,body,path,status):
    assert request(monkeypatch,body,path)[0]==status


def test_http_failure_is_sanitized(monkeypatch):
    def fail(*a,**k):raise bridge.CodexInferenceError('secret must stay private')
    monkeypatch.setattr(bridge,'run_codex',fail)
    status,result=request(monkeypatch,dict(messages=[dict(role='user',content='q')]))
    assert status==500 and 'secret' not in json.dumps(result)


def test_already_exited_late_result_is_rejected(fake,monkeypatch):
    from types import SimpleNamespace
    clock=iter([0.,3.])
    monkeypatch.setattr(bridge,'time',SimpleNamespace(monotonic=lambda:next(clock),sleep=lambda _:None))
    from unittest.mock import Mock
    monkeypatch.setattr(bridge.subprocess,'Popen',lambda *a,**k:Mock(poll=lambda:0,returncode=0))
    with pytest.raises(bridge.CodexInferenceError,match='deadline'):
        call(timeout_s=2)


def test_invalid_response_format_returns_bad_request(monkeypatch):
    assert request(monkeypatch,dict(messages=[dict(role='user',content='q')],response_format=['json']))[0]==400
