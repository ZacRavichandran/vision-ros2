import io,json
from unittest.mock import Mock
import numpy as np
import pytest
import vision_ros2.vlm.ollama as o


def wire(monkeypatch, records, status=200, clock=None):
    response=io.BytesIO(b''.join((json.dumps(v).encode()+b'\n') if isinstance(v,dict) else v for v in records))
    response.status=status
    conn=Mock();conn.getresponse.return_value=response
    monkeypatch.setattr(o.http.client,'HTTPConnection',Mock(return_value=conn))
    if clock is not None:monkeypatch.setattr(o.time,'monotonic',lambda:clock[0])
    return conn,response


def test_actual_payload_and_completed_stream(monkeypatch):
    conn,_=wire(monkeypatch,[dict(done=False,message=dict(content='{"verdict":')),
        dict(done=True,done_reason='stop',message=dict(content='"unknown"}'),eval_count=12)])
    progress=[]
    result=o.OllamaVision('model','http://lab:11434/v1',keep_alive_s=0,progress=progress.append).open_query('MISSION_VERIFICATION_V2\nquery',np.zeros((10,20,3),np.uint8))
    assert result=='{"verdict":"unknown"}'
    data=json.loads(conn.request.call_args.kwargs['body'])
    assert conn.request.call_args.args==('POST','/api/chat')
    assert data['stream'] is True and data['think'] is False and data['keep_alive']==0
    assert data['options']==dict(temperature=0,num_predict=4096,num_ctx=8192)
    assert data['format']==o.verification_schema('MISSION_VERIFICATION_V2\nquery')
    assert data['messages'][0]['images'][0].startswith('iVBOR')
    assert progress[-1]['eval_count']==12 and progress[-1]['content_chars']==len(result)
    assert all('content' not in row and 'message' not in row for row in progress)
    conn.request.assert_called_once();conn.close.assert_called_once()

@pytest.mark.parametrize('records',[
    [dict(done=False,message=dict(content='partial'))],
    [dict(done=True,done_reason='length',message=dict(content='partial'))],
    [dict(done=True,done_reason='stop',message=dict(thinking='plausible answer'))],
    [dict(error='failed')],[b'bad json\n'],[b'{}'],[dict(done='true')],
    [dict(done=False,message=dict(content=3))],[b'x'*65537],
    [dict(done=False,message=dict(content='x'*60000))]*18])
def test_partial_malformed_oversized_never_return(monkeypatch,records):
    conn,_=wire(monkeypatch,records)
    with pytest.raises((ValueError,TypeError)):
        o.stream_chat('http://server/api/chat',{},90)
    conn.close.assert_called_once()

def test_late_complete_chunk_is_rejected(monkeypatch):
    clock=[0.];conn,response=wire(monkeypatch,[dict(done=True,done_reason='stop',message=dict(content='{}'))],clock=clock)
    original=response.readline
    class Late:
        status=200
        def readline(self,n):
            clock[0]=91
            return original(n)
    conn.getresponse.return_value=Late()
    with pytest.raises(TimeoutError):o.stream_chat('http://server/api/chat',{},90)
    conn.close.assert_called_once()

def test_absolute_timer_interrupts_blocked_header(monkeypatch):
    import threading
    released=threading.Event()
    conn=Mock();conn.sock.shutdown.side_effect=lambda *a:released.set()
    def blocked():
        assert released.wait(.5)
        raise OSError('closed at deadline')
    conn.getresponse.side_effect=blocked
    monkeypatch.setattr(o.http.client,'HTTPConnection',Mock(return_value=conn))
    with pytest.raises(OSError):o.stream_chat('http://server/api/chat',{},.02)
    conn.sock.shutdown.assert_called_once();conn.close.assert_called_once()

def test_http_error_retains_bounded_model_diagnostic(monkeypatch):
    wire(monkeypatch,[b'model failed to load: OOM '+b'x'*5000],500)
    with pytest.raises(RuntimeError,match='HTTP 500: model failed to load: OOM') as exc:
        o.stream_chat('http://server/api/chat',{},90)
    assert len(str(exc.value))==len('Ollama vision HTTP 500: ')+4096

@pytest.mark.parametrize('value',[0,91,True,float('nan'),float('inf'),'180'])
def test_invalid_timeout(value):
    with pytest.raises(ValueError):o.OllamaVision('m','http://server',timeout_s=value)

@pytest.mark.parametrize('value',[90,180])
def test_allowed_deadlines(value):assert o.OllamaVision('m','http://server',timeout_s=value).timeout_s==value

def test_verification_schema_is_mission_independent_and_requires_text_only_when_requested():
    generic=o.verification_schema('MISSION_VERIFICATION_V2\nIs the valve open?')
    assert 'target_bbox' in generic['required'] and 'text_observation' not in generic['required']
    text=o.verification_schema('MISSION_VERIFICATION_V2\nTEXT_REQUIREMENT=label')
    assert 'text_observation' in text['required']
    assert '914' not in json.dumps(text) and 'police' not in json.dumps(text)

def test_shared_deadline_does_not_reset_for_retry(monkeypatch):
    clock=[0.];monkeypatch.setattr(o.time,'monotonic',lambda:clock[0])
    @o.query_budget_scope
    def query():
        assert o.query_deadline()==180
        clock[0]=120
        assert o.query_deadline()==180
        clock[0]=180
        with pytest.raises(TimeoutError):o.query_deadline()
    query()
    with pytest.raises(RuntimeError):o.query_deadline()
    clock[0]=200
    @o.query_budget_scope
    def fresh():assert o.query_deadline()==380
    fresh()

def test_outer_deadline_rejects_second_request_before_network(monkeypatch):
    clock=[180.];conn,_=wire(monkeypatch,[],clock=clock)
    with pytest.raises(TimeoutError):o.stream_chat('http://server/api/chat',{},180,absolute_deadline=180)
    conn.connect.assert_not_called()

def test_nested_callback_budget_does_not_leak(monkeypatch):
    clock=[0.];monkeypatch.setattr(o.time,'monotonic',lambda:clock[0])
    @o.query_budget_scope
    def inner():assert o.query_deadline()==190
    @o.query_budget_scope
    def outer():
        assert o.query_deadline()==180
        clock[0]=10;inner()
        assert o.query_deadline()==180
    outer()


def test_extended_direct_client_requires_shared_budget(monkeypatch):
    client=o.OllamaVision('model','http://server',timeout_s=180)
    with pytest.raises(RuntimeError,match='scoped query budget'):
        client.open_query('q',np.zeros((2,2,3),np.uint8))
    wire(monkeypatch,[dict(done=True,done_reason='stop',message=dict(content='{}'))])
    @o.query_budget_scope
    def query():
        return client.open_query('q',np.zeros((2,2,3),np.uint8))
    assert query()=='{}'
