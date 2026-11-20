from threading import Lock
from unittest.mock import Mock, patch
import torch
from vision_ros2.vlm_node import VLMInferNode


def _node():
    node = VLMInferNode.__new__(VLMInferNode)
    node._inference_lock = Lock()
    node._cpu_fallback_on_oom = True
    node._vlm_config = ('model', '4bit', 'cuda')
    node._backend = 'local'
    node._vlm = Mock()
    node.get_logger = Mock(return_value=Mock())
    return node


def test_oom_retries_on_cpu_and_stays_there():
    node = _node()
    gpu, cpu = Mock(), Mock()
    gpu.open_query.side_effect = torch.cuda.OutOfMemoryError('full')
    cpu.open_query.return_value = 'Yes'
    node._ensure_vlm = Mock(side_effect=[gpu, cpu])
    with patch('torch.cuda.empty_cache') as clear:
        assert node._infer_serialized('query', None) == 'Yes'
    assert node._vlm_config[2] == 'cpu'
    clear.assert_called_once()


def test_non_oom_failure_is_not_retried():
    node = _node()
    node._ensure_vlm = Mock(side_effect=ValueError('bad image'))
    try:
        node._infer_serialized('query', None)
    except ValueError:
        pass
    else:
        raise AssertionError('failure hidden')
    node._ensure_vlm.assert_called_once()


def test_inference_mode_enabled():
    node = _node()
    wrapper = Mock()
    wrapper.open_query.side_effect = lambda **kw: torch.is_inference_mode_enabled()
    node._ensure_vlm = Mock(return_value=wrapper)
    assert node._infer_serialized('query', None)


def test_gpu_weights_released_after_successful_query():
    node = _node()
    node._unload_after_query = True
    node._ensure_vlm = Mock(return_value=Mock(open_query=Mock(return_value='Yes')))
    with patch('torch.cuda.empty_cache') as clear:
        assert node._infer_serialized('query', None) == 'Yes'
    assert node._vlm is None
    clear.assert_called_once()


def test_gpu_weights_released_after_failed_query():
    node = _node()
    node._unload_after_query = True
    node._ensure_vlm = Mock(side_effect=ValueError('bad image'))
    with patch('torch.cuda.empty_cache') as clear:
        try:node._infer_serialized('query', None)
        except ValueError:pass
        else:raise AssertionError('failure swallowed')
    assert node._vlm is None
    clear.assert_called_once()


def test_structured_query_and_answer_preserved(tmp_path):
    import time
    from types import SimpleNamespace
    node = _node()
    query = 'MISSION_VERIFICATION_V1\nFind a blue truck, no other colors.'
    answer = '{"verdict":"unknown","evidence":"red, blue panels"}'
    frame = __import__('numpy').zeros((8,8,3), dtype='uint8')
    node._capture_dir = str(tmp_path)
    node._capture_tf = Mock()
    node._capture_tf.lookup_transform.side_effect = RuntimeError('No test TF')
    node.get_clock = Mock(return_value=SimpleNamespace(now=lambda: SimpleNamespace(nanoseconds=10_000_000_000)))
    node._robot_book_keepers = [SimpleNamespace(_robot_name='warty', _latest_img=frame,
        _latest_frame=(frame, 10_000_000_000, time.monotonic(), 'camera'))]
    node._infer_serialized = Mock(return_value=answer)
    response = node._query_scene(SimpleNamespace(query=query, robot_name='warty'), SimpleNamespace())
    assert node._infer_serialized.call_args.args[0] == query
    assert response.answer == answer and response.success


def test_verification_requires_fresh_image_and_preserves_contract(tmp_path):
    import time
    from types import SimpleNamespace as S
    node = _node()
    node.get_clock = Mock(return_value=S(now=lambda:S(nanoseconds=10_000_000_000)))
    frame = __import__('numpy').zeros((8,8,3), dtype='uint8')
    node._capture_dir = str(tmp_path)
    node._capture_tf = Mock()
    node._capture_tf.lookup_transform.side_effect = RuntimeError('No test TF')
    book = S(_robot_name='warty', _latest_img=frame,
             _latest_frame=(frame, 1_000_000_000, time.monotonic(), 'camera'))
    node._robot_book_keepers = [book]
    node._infer_serialized = Mock(return_value='{"visibility":"unknown"}')
    query='MISSION_VERIFICATION_V1\nReturn JSON.'
    result=node._query_scene(S(query=query,robot_name='warty'), S())
    assert not result.success
    node._infer_serialized.assert_not_called()
    book._latest_frame=(frame,10_000_000_000,time.monotonic(), 'camera')
    assert node._query_scene(S(query=query,robot_name='warty'), S()).success
    assert node._infer_serialized.call_args.args==(query,frame)


def test_qwen_token_limit_is_unknown_unless_eos():
    from vision_ros2.vlm.vlm import Qwen25VL
    from types import SimpleNamespace as S
    adapter = Qwen25VL.__new__(Qwen25VL)
    adapter.device, adapter.profile = 'cpu', False
    adapter.processor = Mock(return_value={'input_ids': torch.tensor([[1, 2]])})
    adapter.processor.batch_decode.return_value = ['complete']
    adapter.model = Mock(generation_config=S(eos_token_id=[99]))
    with patch('vision_ros2.vlm.vlm._move_inputs', side_effect=lambda inputs, device: inputs):
        adapter.model.generate.return_value = torch.ones((1, 386), dtype=torch.long)
        try:
            adapter.infer('MISSION_VERIFICATION_V1\n', None)
        except ValueError as exc:
            assert 'unknown' in str(exc)
        else:
            raise AssertionError('Truncated generation accepted')
        adapter.model.generate.return_value[0, -1] = 99
        assert adapter.infer('MISSION_VERIFICATION_V1\n', None) == 'complete'


def test_removed_exploration_requests_do_not_invoke_vlm():
    from types import SimpleNamespace as S
    node = _node()
    node._infer_serialized = Mock()
    for query in ['SCENE_OBSERVATION_V1\nReturn JSON.', 'LOCALIZE_CUE_V1\n{}']:
        response = node._query_scene(S(query=query, robot_name='warty'), S())
        assert not response.success
        assert 'removed' in response.answer
    node._infer_serialized.assert_not_called()


def test_candidate_verification_uses_registered_depth_and_trusted_metadata(tmp_path):
    import json
    import time
    import numpy as np
    from types import SimpleNamespace as S
    node=_node();node._capture_dir=str(tmp_path)
    node.get_clock=Mock(return_value=S(now=lambda:S(nanoseconds=10_000_000_000)))
    header=S(frame_id='camera',stamp=S(sec=10,nanosec=0))
    rgb=np.full((20,20,3),200,dtype=np.uint8)
    depth=S(header=header,width=20,height=20,step=80,encoding='32FC1',
            is_bigendian=False,data=np.ones((20,20),dtype='<f4').tobytes())
    info=S(header=header,width=20,height=20,k=[10.,0.,10.,0.,10.,10.,0.,0.,1.])
    book=S(_robot_name='warty',_latest_img=rgb,
           _latest_frame=(rgb,10_000_000_000,time.monotonic(),'camera'),
           _latest_depth=depth,_camera_info=info)
    node._robot_book_keepers=[book]
    node._capture_tf=Mock()
    node._capture_tf.lookup_transform.return_value=S(header=S(frame_id='odom'),transform=S(
        translation=S(x=0.,y=0.,z=0.),rotation=S(x=0.,y=0.,z=0.,w=1.)))
    node._infer_serialized=Mock(return_value=json.dumps(dict(verdict='satisfied',grounding={'candidate_id':999})))
    spec=dict(object_id=7,frame_id='odom',support_xy=[[0.,0.]],resolution=1.)
    request=S(robot_name='warty',query='MISSION_VERIFICATION_V2\nCANDIDATE_JSON='+json.dumps(spec))
    response=node._query_scene(request,S())
    assert response.success
    assert json.loads(response.answer)['grounding']['candidate_id']==7
    assert node._infer_serialized.call_args.args[1].shape[:2]==(15,15)
    assert json.loads(response.answer)['verdict']=='unknown'  # No localized target supplied.
    assert 'CANDIDATE_JSON=' not in node._infer_serialized.call_args.args[0]
    node._infer_serialized.reset_mock()
    book._latest_depth=None
    response=node._query_scene(request,S())
    assert not response.success and 'Candidate grounding unavailable' in response.answer
    node._infer_serialized.assert_not_called()


def test_vehicle_query_preserves_rgb_context_and_rejects_unlocalized_plate(tmp_path):
    import json,time,numpy as np
    from types import SimpleNamespace as S
    node=_node();node._capture_dir=str(tmp_path)
    node.get_clock=Mock(return_value=S(now=lambda:S(nanoseconds=10_000_000_000)))
    header=S(frame_id='camera',stamp=S(sec=10,nanosec=0))
    rgb=np.full((30,30,3),150,np.uint8);mask=np.zeros((30,30),bool);mask[2:28,2:28]=True
    depth=S(header=header,width=30,height=30,step=120,encoding='32FC1',
            is_bigendian=False,data=np.ones((30,30),dtype='<f4').tobytes())
    info=S(header=header,width=30,height=30,k=[10.,0.,15.,0.,10.,15.,0.,0.,1.])
    node._robot_book_keepers=[S(_robot_name='warty',_latest_img=rgb,
        _latest_frame=(rgb,10_000_000_000,time.monotonic(),'camera'),_latest_depth=depth,_camera_info=info)]
    node._capture_tf=Mock()
    node._capture_tf.lookup_transform.return_value=S(header=S(frame_id='odom'),transform=S(
        translation=S(x=0.,y=0.,z=0.),rotation=S(x=0.,y=0.,z=0.,w=1.)))
    node._instance_segmenter=lambda image:[dict(mask=mask,label='car',confidence=.9,bbox=[2,2,28,28])]
    node._infer_serialized=Mock(return_value=json.dumps(dict(verdict='satisfied',candidate_match=True,
        view_adequacy='adequate',readable_text='ABC123',evidence='a plate',plate_visible=False)))
    spec=dict(object_id=7,frame_id='odom',support_xy=[[0.,0.]],resolution=1.,vehicle_required=True)
    request=S(robot_name='warty',query='MISSION_VERIFICATION_V2\nREQUIRE_PLATE_VIEW=true\nREQUIRE_READABLE_TEXT=true\nCANDIDATE_JSON='+json.dumps(spec))
    response=node._query_scene(request,S())
    answer=json.loads(response.answer)
    assert response.success and answer['verdict']=='unknown'
    assert answer['grounding']['method']=='segmented_vehicle_registered_depth'
    assert node._infer_serialized.call_args.args[1].shape[:2]==(30,30)
    assert np.array_equal(node._infer_serialized.call_args.args[1],rgb)


def test_focused_text_uses_localization_then_two_unprimed_agreeing_reads(tmp_path):
    import json
    import numpy as np
    from copy import deepcopy
    node=_node();node._backend='ollama'
    image=np.zeros((100,200,3),np.uint8);mask=np.ones((100,200),bool)
    initial=dict(candidate_match=True,target_bbox=[0,0,1,1],view_adequacy='adequate',
        target_identity=dict(status='supported',evidence='generator'),verdict='unknown',
        text_observation=dict(kind='requested_text',status='unreadable',transcription='',role='unknown',bbox=[.4,.4,.6,.6]))
    read=deepcopy(initial);read.update(verdict='satisfied',readable_text='ZX-73')
    read['text_observation'].update(status='readable',transcription='ZX-73',role='unit_identifier')
    node._infer_serialized=Mock(side_effect=[json.dumps(read),json.dumps(read)])
    capture=(tmp_path/'capture',{})
    result=node._verify_text_reading(initial,'MISSION_VERIFICATION_V2\nTEXT_REQUIREMENT=requested_text',image,mask,1,capture)
    assert result['verdict']=='satisfied' and result['text_consistency']['status']=='agreed'
    assert node._infer_serialized.call_count==2
    for call in node._infer_serialized.call_args_list:
        assert 'ZX-73' not in call.args[0]
        assert call.args[1] is image and 'detail_image' in call.kwargs
    assert (tmp_path/'capture_text_detail.png').is_file()
    assert 'text_detail_check' in capture[1] and 'text_consistency_check' in capture[1]
    # A disagreeing read cannot win because it is more favorable.
    wrong=deepcopy(read);wrong['text_observation']['transcription']='ZX-78'
    node._infer_serialized=Mock(side_effect=[json.dumps(read),json.dumps(wrong)])
    assert node._verify_text_reading(initial,'q',image,mask,1,None)['verdict']=='unknown'
    # A failed focus read is not retried until a positive answer appears.
    node._infer_serialized=Mock(return_value=json.dumps(initial))
    assert node._verify_text_reading(initial,'q',image,mask,1,None)['verdict']=='unknown'
    assert node._infer_serialized.call_count==1
    node._infer_serialized=Mock(side_effect=RuntimeError('server unavailable'))
    assert node._verify_text_reading(initial,'q',image,mask,1,None)['verdict']=='unknown'


def test_ollama_context_and_detail_are_separate_exact_images(monkeypatch):
    import base64,io,json
    import numpy as np
    from PIL import Image
    from vision_ros2.vlm.ollama import OllamaVision
    context=np.full((15,20,3),17,np.uint8);detail=np.full((8,12,3),209,np.uint8)
    class Response(io.BytesIO):
        pass
    def request(url,payload,timeout,progress,absolute_deadline=None):
        images=payload['messages'][0]['images']
        assert len(images)==2
        for encoded,expected in zip(images,[context,detail]):
            assert np.array_equal(np.asarray(Image.open(io.BytesIO(base64.b64decode(encoded)))),expected)
        assert payload['options']['temperature']==0
        return '{}'
    monkeypatch.setattr('vision_ros2.vlm.ollama.stream_chat',request)
    assert OllamaVision('model','http://server').open_query('q',context,detail)=='{}'
