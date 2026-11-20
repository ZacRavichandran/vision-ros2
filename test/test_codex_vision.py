"""Fake bridge only: these tests never invoke a CLI, model or network."""
import sys
from pathlib import Path
from threading import Lock
from types import SimpleNamespace
from unittest.mock import Mock,patch
import numpy as np
import pytest
from PIL import Image
from vision_ros2.vlm.codex_cli import CodexVision
from vision_ros2.vlm.ollama import verification_schema


def install_bridge(monkeypatch, callback):
    bridge=Mock(side_effect=callback)
    monkeypatch.setitem(sys.modules,'vision_ros2.codex_bridge',SimpleNamespace(run_codex=bridge))
    return bridge


def test_exact_context_detail_schema_and_model(monkeypatch):
    image=np.arange(18*21*3,dtype=np.uint8).reshape(18,21,3)[:,::2,:]
    detail=np.full((4,7,3),[17,83,209],dtype=np.uint8)
    before=image.copy();paths=[]
    prompt='MISSION_VERIFICATION_V2\nSCENE_CONTEXT_LOCALIZATION_V1\nObserve the requested feature.'
    def fake(messages,*,model,timeout_s,schema,image_paths):
        assert messages==[dict(role='user',content=prompt)]
        assert model=='gpt-6-astra' and timeout_s==90
        assert schema==verification_schema(prompt)
        paths.extend(image_paths)
        for path,original in zip(image_paths,[image,detail]):
            with Image.open(path) as decoded:
                assert decoded.mode=='RGB'
                assert np.array_equal(np.asarray(decoded),original)
        assert len(image_paths)==2
        assert Path(image_paths[0]).parent.stat().st_mode & 0o077 == 0
        return dict(text=' {"verdict":"unknown"} ',usage={},model=model)
    bridge=install_bridge(monkeypatch,fake)
    assert CodexVision('gpt-6-astra').open_query(prompt,image,detail)=='{"verdict":"unknown"}'
    bridge.assert_called_once();assert np.array_equal(image,before)
    assert all(not Path(path).exists() for path in paths)

@pytest.mark.parametrize('error',[TimeoutError('timeout'),ValueError('incomplete'),RuntimeError('tools forbidden')])
def test_bridge_failure_never_retries_or_leaks_temp_images(monkeypatch,error):
    paths=[]
    def fake(*a,**kw):paths.extend(kw['image_paths']);raise error
    bridge=install_bridge(monkeypatch,fake)
    with pytest.raises(type(error),match=str(error)):
        CodexVision('gpt-6-astra').open_query('q',np.zeros((3,4,3),np.uint8))
    bridge.assert_called_once();assert all(not Path(p).exists() for p in paths)

@pytest.mark.parametrize('result',[None,{},dict(text=''),dict(text='  '),dict(text=3)])
def test_no_completed_text_rejected(monkeypatch,result):
    bridge=install_bridge(monkeypatch,lambda *a,**k:result)
    with pytest.raises(ValueError):CodexVision('gpt-6-astra').open_query('q',np.zeros((3,4,3),np.uint8))
    bridge.assert_called_once()

@pytest.mark.parametrize('image',[None,np.zeros((2,2,3),float),np.zeros((2,2),np.uint8),
    np.zeros((0,2,3),np.uint8),np.zeros((2,2,4),np.uint8)])
def test_invalid_pixels_fail_before_bridge(monkeypatch,image):
    bridge=install_bridge(monkeypatch,lambda *a,**k:None)
    with pytest.raises(ValueError):CodexVision('gpt-6-astra').open_query('q',image)
    bridge.assert_not_called()

@pytest.mark.parametrize('timeout',[0,-1,91,180,True,'90',float('nan'),float('inf')])
def test_timeout_cannot_extend_existing_request_budget(timeout):
    with pytest.raises(ValueError):CodexVision('gpt-6-astra',timeout_s=timeout)


def test_generic_single_image_has_no_verification_schema(monkeypatch):
    bridge=install_bridge(monkeypatch,lambda *a,**k:dict(text='unknown'))
    assert CodexVision('gpt-6-astra',30).open_query('Describe',np.zeros((2,2,3),np.uint8))=='unknown'
    assert bridge.call_args.kwargs['schema'] is None
    assert len(bridge.call_args.kwargs['image_paths'])==1
    assert bridge.call_args.kwargs['timeout_s']==30


def test_node_codex_has_no_local_model_or_gpu_path(monkeypatch):
    from vision_ros2.vlm_node import VLMInferNode
    node=VLMInferNode.__new__(VLMInferNode)
    node._backend='codex';node._codex_timeout_s=90.;node._vlm=None
    node._vlm_config=('gpt-6-astra','4bit','cuda')
    node._vlm_lock=Lock();node._inference_lock=Lock();node._cpu_threads=2
    node._unload_after_query=True;node.get_logger=Mock(return_value=Mock())
    bridge=install_bridge(monkeypatch,lambda *a,**k:dict(text='{"verdict":"unknown"}'))
    with patch('vision_ros2.vlm_node.VLMWrapper',side_effect=AssertionError('local model')), \
         patch('torch.inference_mode',side_effect=AssertionError('torch context')), \
         patch('torch.cuda.empty_cache',side_effect=AssertionError('GPU cleanup')):
        assert node._infer_serialized('q',np.zeros((2,2,3),np.uint8))=='{"verdict":"unknown"}'
    assert isinstance(node._vlm,CodexVision)
    assert node._vlm.model_name=='gpt-6-astra';bridge.assert_called_once()


def test_ros_shutdown_registers_and_runs_owned_cli_cleanup(monkeypatch):
    import vision_ros2.vlm_node as module
    import vision_ros2.codex_bridge as bridge_module
    node=Mock();node._backend='codex'
    cleanup=Mock()
    monkeypatch.setattr(bridge_module,'stop_owned_calls',cleanup)
    monkeypatch.setattr(module,'VLMInferNode',lambda:node)
    monkeypatch.setattr(module.rclpy,'init',Mock())
    monkeypatch.setattr(module.rclpy,'ok',lambda:False)
    executor=Mock();executor.spin.side_effect=KeyboardInterrupt
    monkeypatch.setattr(module,'SingleThreadedExecutor',lambda:executor)
    with pytest.raises(KeyboardInterrupt):module.main()
    node.context.on_shutdown.assert_called_once_with(cleanup)
    cleanup.assert_called_once()
    node.destroy_node.assert_called_once()
